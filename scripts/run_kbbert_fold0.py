"""Run a single KB-BERT outer fold and compare it with the saved XLM-R fold."""
import argparse
from pathlib import Path
import sys
from time import monotonic

if __name__ == '__main__':
    sys.path.insert(0, '/content/semeval_task3_followup/src')

import numpy as np

from semeval_task3.data import load_dataset, read_jsonl
from semeval_task3.encoding import pin_model
from semeval_task3.induction import apply_calibration
from semeval_task3.pipeline import ClassifierSelector, dataset_hash, get_scorer, source_hash
from semeval_task3.runtime import atomic_json, fingerprint, load_json, require_colab_gpu
from semeval_task3.s2_metrics import score_diagnostics, score_rows
from semeval_task3.splits import inner_folds, ordered


def calibrated_fold_scores(valid, directory, threshold, fold_index=0):
    scores = ordered(valid.rows, read_jsonl(directory/'continuous_scores/calibrated'/f'fold-{fold_index}.jsonl'))
    for row in scores:
        probability = row['calibrated_probability']
        if row['fold'] != fold_index or not 0 <= probability <= 1 or row['label'] != int(probability >= threshold):
            raise ValueError(f'Invalid calibrated prediction for fold {fold_index} in {directory}')
    return scores


def scored_fold(valid, scores, scorer):
    labels = [{k: r[k] for k in ('word','sentence_id','label')} for r in scores]
    report = score_diagnostics(valid.rows, scores)
    report['scorer_f1'] = scorer.score(valid.rows, None, labels)['mean_word_f1_subtask2']
    return report


def fold_diagnostics(valid, directory, scorer, threshold, fold_index=0):
    return scored_fold(valid, calibrated_fold_scores(valid, directory, threshold, fold_index), scorer)


def balanced_threshold(rows, probabilities):
    """Maximize word-macro balanced accuracy using inner labels only."""
    probabilities = np.asarray(probabilities, dtype=float)
    if probabilities.shape != (len(rows),) or not np.all((probabilities >= 0) & (probabilities <= 1)) or not len(rows):
        raise ValueError('Invalid inner validation probabilities')
    words = np.asarray([r['word'] for r in rows])
    gold = np.asarray([r['label2'] for r in rows])
    values, groups = np.unique(probabilities, return_inverse=True)
    gains = np.zeros(len(values))
    covered = []
    for word in sorted(set(words)):
        positive = (words == word) & (gold == 1)
        negative = (words == word) & (gold == 0)
        if not positive.any() or not negative.any():
            continue
        covered.append(word)
        np.add.at(gains, groups[positive], 0.5/positive.sum())
        np.add.at(gains, groups[negative], -0.5/negative.sum())
    if not covered:
        raise ValueError('Balanced accuracy requires inner validation words with both labels')
    accuracies = 0.5 + np.r_[0.0, np.cumsum(gains[::-1])]/len(covered)
    idx = int(np.flatnonzero(accuracies >= accuracies.max()-1e-12)[0])
    if idx == 0:
        threshold = np.nextafter(values[-1], np.inf)
    elif idx == len(values):
        threshold = values[0]
    else:
        lower, upper = values[-idx-1], values[-idx]
        threshold = max((lower+upper)/2, np.nextafter(lower, upper))
    return float(threshold), float(accuracies[idx]), covered


def mean_word_balanced_accuracy(report):
    words = report['per_word'].values()
    values = [(v['tp']/(v['tp']+v['fn'])+v['tn']/(v['tn']+v['fp']))/2 for v in words
              if v['tp']+v['fn'] and v['tn']+v['fp']]
    return float(np.mean(values)) if values else None


def run_threshold_check(project, output, fold_index=0):
    """Compare two thresholds with the saved KB-BERT predictions and no training."""
    original = load_json(output/f'kbbert-fold{fold_index}.json')
    protocol = load_json(output/'protocol.json')
    dataset = load_dataset(project/'dev/SV', labels=True)
    folds = load_json(project/'splits/SV/word_folds.json')['folds']
    if (protocol != original['protocol'] or protocol['fold'] != fold_index or protocol['data_hash'] != dataset_hash(dataset)
            or protocol['split_hash'] != fingerprint(folds) or protocol['source_hash'] != source_hash()):
        raise ValueError('Use the matching KB-BERT fold outputs and project')
    fold, = [f for f in folds if f['id'] == fold_index]
    train, valid = dataset.select(fold['train']), dataset.select(fold['valid'])
    scorer = get_scorer({})
    if protocol['scorer'] != {'status':scorer.status, 'version':scorer.version}:
        raise ValueError('The saved model did not use the expected reference scorer')
    choice = load_json(output/'selection.json')
    inner = load_json(output/'models'/f'selection-{fingerprint(train.words)[:12]}.json')
    if choice != original['kbbert_selection'] or choice != inner['selected']:
        raise ValueError('The inner scores do not match the saved KB-BERT selection')
    calibration = choice['members'][0]['calibration']
    inner_rows = ordered(train.rows, inner['inner_oof'])
    inner_probs = [r['probabilities'][0] for r in inner_rows]
    np.testing.assert_allclose(inner_probs, apply_calibration([r['raw_logit'] for r in inner_rows], calibration),
                               rtol=0, atol=1e-12)
    cutoff, inner_bacc, words = balanced_threshold(train.rows, inner_probs)

    outer = calibrated_fold_scores(valid, output, choice['threshold'], fold_index)
    probabilities = [r['calibrated_probability'] for r in outer]
    logits = [r['raw_logit'] for r in outer]
    np.testing.assert_allclose(probabilities, apply_calibration(logits, calibration), rtol=0, atol=1e-12)
    old = scored_fold(valid, outer, scorer)
    for word, metrics in old['per_word'].items():
        if any(metrics[key] != original['kbbert']['per_word'][word][key] for key in ('tp','fp','fn','tn')):
            raise ValueError('Saved scores do not reproduce the KB-BERT report')
    new = scored_fold(valid, score_rows(valid.rows, fold_index, logits, probabilities, probabilities, cutoff), scorer)
    for report in (old, new):
        report['mean_word_balanced_accuracy'] = mean_word_balanced_accuracy(report)
    path = output/f'kbbert-fold{fold_index}-threshold.json'
    atomic_json(path, {'protocol':protocol, 'original_threshold':choice['threshold'], 'balanced_threshold':cutoff,
                       'inner_samples':len(train.rows), 'inner_words':words, 'inner_balanced_accuracy':inner_bacc,
                       'xlmr':original['xlmr'], 'original':old,'balanced':new})
    print({'original_f1':old['scorer_f1'],'balanced_threshold_f1':new['scorer_f1'],'threshold':cutoff}, flush=True)
    return path


def run(project, reference, output, fold_index=0):
    if output.resolve().is_relative_to(reference.resolve()):
        raise ValueError('Use an output directory outside the XLM-R reference run')
    manifest = load_json(reference/'manifest.json')
    config = manifest['config']
    classification = config['classification']
    if (manifest['status'] != 'complete' or manifest['purpose'] != 'oof' or config['experiment_id'] != 'S2-01'
            or classification['balancing'] != ['none'] or classification['decision_rule'] != 'calibrated'
            or not classification.get('score_followup') or not classification.get('lora')):
        raise ValueError('Expected the complete ordinary-BCE XLM-R follow-up experiment')

    dataset = load_dataset(project/'dev/SV', labels=True)
    folds = load_json(project/'splits/SV/word_folds.json')['folds']
    if manifest['data_hash'] != dataset_hash(dataset) or manifest['split_hash'] != fingerprint(folds):
        raise ValueError('Development data or fold identities differ from the reference experiment')
    if load_json(reference/'source.json')['sha256'] != source_hash():
        raise ValueError('Use the same follow-up project package as the XLM-R experiment')
    scorer = get_scorer(config)
    if manifest['scorer'] != {'status':scorer.status,'version':scorer.version}:
        raise ValueError('Scorer differs from the reference experiment')

    fold, = [f for f in folds if f['id'] == fold_index]
    train, valid = dataset.select(fold['train']), dataset.select(fold['valid'])
    reference_choice, = [f['choice'] for f in load_json(reference/'selections.json') if f['fold'] == fold_index]
    xlmr = fold_diagnostics(valid, reference, scorer, reference_choice['threshold'], fold_index)
    expected = load_json(reference/'score_comparison.json')['policies']['calibrated']['folds'][str(fold_index)]
    if not np.isclose(xlmr['scorer_f1'], expected, rtol=0, atol=1e-12):
        raise ValueError('XLM-R fold scores do not reproduce the original result')

    env = require_colab_gpu()
    if env['packages'] != manifest['environment']['packages']:
        differences = {name: {'reference': manifest['environment']['packages'].get(name),
                              'current': env['packages'].get(name)}
                       for name in env['packages'].keys() | manifest['environment']['packages'].keys()
                       if env['packages'].get(name) != manifest['environment']['packages'].get(name)}
        raise ValueError(f'Colab dependencies differ from the XLM-R reference: {differences}')

    lock_path = output/'model_lock.json'
    first_fold_lock = output.parent/'kbbert-fold0/model_lock.json'
    lock = next((load_json(p) for p in (lock_path, first_fold_lock) if p.is_file()), {})
    model = pin_model(config['models']['kb_bert'], lock)
    protocol = {'reference_run':manifest['run_id'],'fold':fold_index,'train_words':train.words,'valid_words':valid.words,
                'seed':config['seed'],'classification':classification,'models':{'S2-01':manifest['models']['xlmr_base'],
                                                                                'S2-03':model},
                'data_hash':manifest['data_hash'],'split_hash':manifest['split_hash'],
                'scorer':manifest['scorer'],'source_hash':source_hash(),'packages':env['packages']}
    protocol_path = output/'protocol.json'
    if protocol_path.is_file() and load_json(protocol_path) != protocol:
        raise ValueError('Existing output belongs to a different fold protocol')
    atomic_json(protocol_path, protocol)
    atomic_json(lock_path, lock)

    report_path = output/f'kbbert-fold{fold_index}.json'
    print(f"Fold {fold_index} holds out {valid.words} with {len(valid.rows)} samples", flush=True)
    if report_path.is_file():
        report = load_json(report_path)
        if report['protocol'] != protocol:
            raise ValueError('Existing report belongs to a different fold protocol')
        return report_path

    started = monotonic()
    selector = ClassifierSelector([model], classification, output/'models', seed=config['seed'], scorer=scorer)
    choice = selector.select(train, inner_folds(train.words))
    atomic_json(output/'selection.json', choice)
    print(f"Refitting KB-BERT fold {fold_index} for {choice['members'][0]['epochs']} epochs", flush=True)
    selector.predict(train, valid.unlabeled(), choice, fold_index)
    kbbert = fold_diagnostics(valid, output, scorer, choice['threshold'], fold_index)
    metrics = ('f1','raw_ap','calibrated_ap','fp','fn')
    deltas = {word: {k: kbbert['per_word'][word][k]-xlmr['per_word'][word][k] for k in metrics}
              for word in valid.words}
    atomic_json(report_path, {'protocol':protocol,'xlmr':xlmr,'kbbert':kbbert,'kbbert_selection':choice,
                             'per_word_delta':deltas,'elapsed_seconds_this_session':monotonic()-started})
    print({name: {'f1': values['scorer_f1'], 'ap': values['mean_word_calibrated_ap']}
           for name,values in [('xlmr',xlmr),('kbbert',kbbert)]}, flush=True)
    return report_path


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    for arg in ('project','output'):
        parser.add_argument(f'--{arg}', type=Path, required=True)
    parser.add_argument('--reference', type=Path)
    parser.add_argument('--fold-index', type=int, choices=range(5), default=0)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument('--threshold-check', action='store_true')
    mode.add_argument('--train-and-check', action='store_true')
    args = parser.parse_args()
    if args.threshold_check:
        print(run_threshold_check(args.project,args.output,args.fold_index))
    else:
        if args.reference is None:
            parser.error('--reference is required for training')
        print(run(args.project,args.reference,args.output,args.fold_index))
        if args.train_and_check:
            print(run_threshold_check(args.project,args.output,args.fold_index))
