"""Continuous-score exports and word-level Subtask 2 diagnostics."""
from collections import defaultdict

import numpy as np
from sklearn.metrics import f1_score

from .splits import ordered


def score_rows(rows, fold, logits, probabilities, decision_scores, threshold):
    values = [np.asarray(series, dtype=float) for series in (logits, probabilities, decision_scores)]
    if any(series.shape != (len(rows),) or not np.isfinite(series).all() for series in values):
        raise ValueError('Invalid or unaligned Subtask 2 scores')
    return [dict(word=row['word'], sentence_id=row['sentence_id'], fold=fold,
                 raw_logit=float(raw), calibrated_probability=float(prob),
                 decision_score=float(score), label=int(score >= threshold))
            for row, raw, prob, score in zip(rows, *values)]


def _average_precision(gold, values):
    positive = int(gold.sum())
    if positive in (0, len(gold)):
        return None
    order = np.argsort(-values, kind='stable')
    sorted_values = values[order]
    ends = np.r_[np.flatnonzero(sorted_values[:-1] != sorted_values[1:]), len(gold)-1]
    hits = np.cumsum(gold[order])[ends]
    return float(np.dot(np.diff(hits, prepend=0) / positive, hits / (ends+1)))


def _distribution(values, gold):
    result = {}
    for label in (0, 1):
        group = values[gold == label]
        result[str(label)] = None if not len(group) else dict(zip(
            ('min', 'q25', 'median', 'q75', 'max'), np.quantile(group, [0, .25, .5, .75, 1]).tolist()))
    return result


def score_diagnostics(rows, scores):
    groups = defaultdict(list)
    for row, score in zip(rows, ordered(rows, scores)):
        groups[row['word']].append((row['label2'], score))
    words = {}
    for word, entries in sorted(groups.items()):
        gold = np.asarray([label for label, _ in entries])
        pred = np.asarray([row['label'] for _, row in entries])
        raw = np.asarray([row['raw_logit'] for _, row in entries]) if all('raw_logit' in row for _,row in entries) else None
        calibrated = np.asarray([row['calibrated_probability'] for _, row in entries])
        tn, fp, fn, tp = np.bincount(2*gold+pred, minlength=4).tolist()
        errors = []
        if np.all(pred == 0): errors.append('all_negative')
        if np.all(pred == 1): errors.append('all_positive')
        if tp == 0 and tp+fn: errors.append('zero_positive_recall')
        if tn == 0 and tn+fp: errors.append('zero_negative_recall')
        words[word] = {'n': len(gold), 'tp': tp, 'fp': fp, 'fn': fn, 'tn': tn,
                       'positive_count': tp+fn, 'negative_count': tn+fp,
                       'positive_ratio': (tp+fn)/len(gold), 'error_types': errors,
                       'precision': tp/(tp+fp) if tp+fp else 0.,
                       'recall': tp/(tp+fn) if tp+fn else 0.,
                       'f1': 2*tp/(2*tp+fp+fn) if 2*tp+fp+fn else 0.,
                       'macro_f1': float(f1_score(gold, pred, average='macro', zero_division=0)),
                       'predicted_positive_rate': (tp+fp)/len(gold),
                       'raw_ap': _average_precision(gold, raw) if raw is not None else None,
                       'calibrated_ap': _average_precision(gold, calibrated),
                       'raw_by_gold': _distribution(raw, gold) if raw is not None else None,
                       'calibrated_by_gold': _distribution(calibrated, gold)}
    report = {'samples': len(rows), 'per_word': words,
              'mean_word_f1': float(np.mean([v['f1'] for v in words.values()])) if words else None,
              'mean_word_macro_f1': float(np.mean([v['macro_f1'] for v in words.values()])) if words else None}
    for metric in ('raw_ap', 'calibrated_ap'):
        values = [v[metric] for v in words.values() if v[metric] is not None]
        report['mean_word_'+metric] = float(np.mean(values)) if values else None
        report[metric+'_words'] = len(values)
    return report
