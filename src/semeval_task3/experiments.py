"""Nested word validation. All selection callbacks see training words only."""
from pathlib import Path
from collections import Counter
from itertools import groupby
import numpy as np
from .data import key
from .splits import make_folds,inner_folds,check_folds,ordered,validate_oof
from .evaluation import ReferenceScorer,word_f1
from .induction import cluster
from .decisions import median_threshold, threshold_for


def prediction_rows(rows,labels):
    if len(rows)!=len(labels): raise ValueError('Prediction length mismatch')
    return [{'word':r['word'],'sentence_id':r['sentence_id'],'label':label} for r,label in zip(rows,labels)]


def choose_threshold(rows,probabilities,grid,scorer=None):
    probabilities = np.asarray(probabilities, dtype=float)
    if probabilities.shape != (len(rows),) or not np.isfinite(probabilities).all(): raise ValueError('Invalid probabilities')
    if grid is None:
        if not rows:
            raise ValueError('Threshold selection requires validation rows')
        if scorer is None or type(scorer) is ReferenceScorer:
            return _raw_threshold(rows, probabilities)
        values = np.unique(probabilities)[::-1]
        grid = [float(np.nextafter(values[0], np.inf)),
                *(_midpoint(a,b) for a,b in zip(values, values[1:])), float(values[-1])]
    best = None
    for threshold in grid:
        pred = prediction_rows(rows,(probabilities>=threshold).astype(int).tolist())
        score = scorer.score(rows,None,pred).get('mean_word_f1_subtask2') if scorer else float(np.mean(list(word_f1(rows,pred).values())))
        if score is None or not np.isfinite(score): continue
        if best is None or score>best[1]+1e-12: best=(threshold,score)
    if best is None: raise ValueError('No defined Subtask 2 selection score')
    return best


def _midpoint(upper, lower):
    middle = upper/2 + lower/2
    return float(middle if middle > lower else upper)


def apply_decision(policy, rows, values):
    """Apply a serialized decision policy to one word's scores."""
    values = np.asarray(values, dtype=float)
    if policy is None:
        raise ValueError('Missing decision policy')
    if 'policy' in policy:
        wrapper = policy
        policy = wrapper.get('policy')
        if policy is None:
            policy = {'threshold': wrapper.get('threshold')}
    if policy is None:
        raise ValueError('Missing decision policy')
    if 'rule' not in policy:
        threshold = policy.get('threshold')
        if threshold is None:
            raise ValueError('Decision policy has neither a rule nor a threshold')
        return (values >= threshold).astype(int).tolist()
    rule = policy['rule']
    if rule == 'global':
        return (values >= policy['threshold']).astype(int).tolist()
    if rule not in ('quantile', 'otsu', 'gmm', 'zscore'):
        raise ValueError(f'Unknown decision rule: {rule}')
    labels = np.zeros(len(rows), dtype=int)
    groups = {}
    for index, row in enumerate(rows):
        groups.setdefault(row['word'], []).append(index)
    fallback = policy.get('fallback')
    for indices in groups.values():
        word_values = values[indices]
        if rule == 'zscore':
            spread = float(np.std(word_values))
            threshold = float(np.mean(word_values) + policy['z'] * spread) if spread else None
        else:
            threshold = threshold_for(rule, word_values, policy)
        if threshold is None:
            threshold = fallback if fallback is not None else median_threshold(word_values)
        labels[indices] = (word_values >= threshold).astype(int)
    return labels.tolist()


def _policy_score(rows, values, policy, scorer):
    labels = apply_decision(policy, rows, values)
    if scorer is None:
        return float(np.mean(list(word_f1(rows, prediction_rows(rows, labels)).values())))
    score = scorer.score(rows, None, prediction_rows(rows, labels)).get('mean_word_f1_subtask2')
    return score if score is not None and np.isfinite(score) else -np.inf


def choose_policy(rows, values, scorer=None, names=('global',), quantiles=(0.2, 0.25, 0.3, 0.35, 0.4, 0.5)):
    """Choose a global or per-word threshold rule using only these rows."""
    values = np.asarray(values, dtype=float)
    if values.shape != (len(rows),) or not np.isfinite(values).all():
        raise ValueError('Invalid decision scores')
    threshold, global_score = choose_threshold(rows, values, None, scorer=scorer)
    policies = []
    if 'global' in names:
        policies.append(dict(rule='global', threshold=threshold))
    if 'quantile' in names:
        for quantile in quantiles:
            policies.append(dict(rule='quantile', quantile=float(quantile), fallback=threshold))
    for rule in ('otsu', 'gmm'):
        if rule in names:
            policies.append(dict(rule=rule, fallback=threshold))
    if 'zscore' in names:
        for z in (-0.5, 0.0, 0.25, 0.5, 0.75, 1.0):
            policies.append(dict(rule='zscore', z=float(z), fallback=threshold))
    best, best_score = None, -np.inf
    for policy in policies:
        score = _policy_score(rows, values, policy, scorer)
        if score > best_score:
            best, best_score = policy, score
    if best is None:
        raise ValueError('No decision policy produced a finite score')
    if best['rule'] == 'global' and best.get('threshold') == threshold:
        best_score = global_score
    return dict(best, inner_score=float(best_score))


def _raw_threshold(rows, scores):
    # Sweep tied scores together, updating only the words that gain predictions.
    gold = Counter(row['word'] for row in rows if row['label2'] == 1)
    words = len({row['word'] for row in rows})
    predicted, hits = Counter(), Counter()
    score_sum, best = 0., (float(np.nextafter(scores.max(), np.inf)), 0.)
    ranked = np.argsort(-scores, kind='stable')
    groups = iter(groupby(ranked, key=lambda index: scores[index]))
    value, group = next(groups)
    while True:
        for index in group:
            word = rows[index]['word']
            previous = gold[word] + predicted[word]
            score_sum -= 2*hits[word]/previous if previous else 0.
            predicted[word] += 1
            hits[word] += rows[index]['label2']
            score_sum += 2*hits[word]/(previous+1)
        lower, remaining = next(groups, (None, None))
        score = score_sum/words
        if score > best[1]+1e-12:
            best = (float(value) if lower is None else _midpoint(value, lower), score)
        if lower is None:
            return best
        value, group = lower, remaining


def nested_oof(ds,select,predict,folds=None,on_fold=None):
    folds = folds or make_folds(ds.words)
    check_folds(ds.words,folds)
    predictions,selected = [],[]
    for fold in folds:
        train,valid = ds.select(fold['train']),ds.select(fold['valid'])
        choice = select(train,inner_folds(train.words))
        pred = predict(train,valid.unlabeled(),choice,fold['id'])
        validate_oof(valid.rows,pred)
        predictions += pred; selected.append({'fold':fold['id'],'train_words':train.words,'valid_words':valid.words,'choice':choice})
        if on_fold: on_fold(fold,pred,choice)
    return ordered(ds.rows,predictions),selected


def induce(ds,matrices,config):
    result = []
    for w in ds.words:
        rows = [r for r in ds.rows if r['word']==w]
        matrix = matrices[w]
        threshold = config.get('threshold')
        if config.get('mode') == 'quantile_distance' and len(matrix) > 1:
            distances = 1 - matrix[np.triu_indices(len(matrix), 1)]
            threshold = float(np.quantile(distances, config['quantile']))
        labels = cluster(matrix,threshold,method=config.get('method','average'),
                         overlap=config.get('overlap'),k=config.get('k'),
                         min_clusters=config.get('min_clusters'))
        result += prediction_rows(rows,labels)
    return ordered(ds.rows,result)


def by_word_matrices(rows,vectors):
    from .induction import cosine
    return {w:cosine(vectors[[i for i,r in enumerate(rows) if r['word']==w]]) for w in sorted({r['word'] for r in rows})}
