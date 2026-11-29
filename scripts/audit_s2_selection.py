"""Compare F1 selection with score ranking on saved Subtask 2 inner histories."""
import argparse
from collections import defaultdict
from pathlib import Path
from sys import path


if __name__ == '__main__':
    path.insert(0, str(Path('/content/semeval_task3_followup/src')))

import numpy as np

from semeval_task3.artifacts import write_jsonl
from semeval_task3.data import load_dataset, read_jsonl
from semeval_task3.experiments import choose_threshold
from semeval_task3.induction import apply_calibration, calibrate
from semeval_task3.pipeline import dataset_hash, source_hash
from semeval_task3.runtime import atomic_json, fingerprint, load_json, require_colab_gpu
from semeval_task3.s2_metrics import score_diagnostics, score_rows
from semeval_task3.splits import inner_folds, ordered
from semeval_task3.training import CrossEncoder, completed_history, definition_examples, training_identity


def cached_inner_trials(training, spec, setting, model_dir, manifest):
    rows, histories, missing = [], [], []
    packages = manifest['environment']['packages']
    seed = manifest['config']['seed']
    for inner in inner_folds(training.words):
        train, valid = training.select(inner['train']), training.select(inner['valid'])
        rows.extend(valid.rows)
        folder = fingerprint({'train': train.words, 'valid': valid.words, 'spec': spec, 'setting': setting})[:16]
        directory = model_dir/'inner'/folder
        identity = training_identity(definition_examples(train, setting['balance']), spec, setting,
                                     setting['max_epochs'], seed, definition_examples(valid))
        try:
            history = completed_history(directory, {**identity, 'packages': packages})
        except (OSError, ValueError, KeyError) as error:
            missing.append({'lr': setting['learning_rate'], 'words': valid.words, 'reason': str(error)})
            continue
        if not history:
            missing.append({'lr': setting['learning_rate'], 'words': valid.words, 'reason': 'missing finished.json history'})
            continue
        for epoch in history.values():
            if len(epoch['logits']) != len(valid.rows):
                raise ValueError(f'Inner score count does not match validation words: {directory}')
        histories.append(history)
    return rows, histories, missing


def audit_fold(dataset, fold, saved_choice, model_dir, manifest):
    """Rebuild candidate metrics from inner validation words and their cached logits."""
    member, = saved_choice['members']
    spec, selected_setting = member['spec'], member['config']
    training = dataset.select(fold['train'])
    trials = []
    missing = []
    for lr in selected_setting['learning_rates']:
        setting = {**selected_setting, 'learning_rate': lr}
        rows, histories, unavailable = cached_inner_trials(training, spec, setting, model_dir, manifest)
        missing.extend(unavailable)
        if unavailable:
            continue
        for epoch in sorted(set.intersection(*(set(h) for h in histories)), key=int):
            raw = np.concatenate([h[epoch]['logits'] for h in histories])
            calibration = calibrate(raw, [r['label2'] for r in rows])
            probabilities = apply_calibration(raw, calibration)
            threshold, f1 = choose_threshold(rows, probabilities, setting['threshold_grid'])
            report = score_diagnostics(rows, score_rows(rows, fold['id'], raw, probabilities, probabilities, threshold))
            trials.append({'lr': lr, 'epoch': int(epoch), 'inner_f1': f1,
                           'calibration': calibration, 'threshold': threshold,
                           'raw_ap': report['mean_word_raw_ap'], 'calibrated_ap': report['mean_word_calibrated_ap'],
                           'predicted_positive_rate': sum(w['tp']+w['fp'] for w in report['per_word'].values())/len(rows)})
    available = [t for t in trials if t['raw_ap'] is not None]
    return {'fold': fold['id'], 'selected_lr': selected_setting['learning_rate'], 'selected_epoch': member['epochs'],
            'selected': next((t for t in trials if t['lr'] == selected_setting['learning_rate']
                              and t['epoch'] == member['epochs']), None),
            'best_available_raw_ap': max(available, key=lambda t: t['raw_ap'], default=None),
            'candidates': trials, 'unavailable_histories': missing}


def audit_run(run, dataset, folds):
    manifest = load_json(run/'manifest.json')
    if manifest['data_hash'] != dataset_hash(dataset) or manifest['split_hash'] != fingerprint(folds):
        raise ValueError(f'Data or split identity differs for {run}')
    cfg = manifest['config']
    if (cfg['experiment_id'] != 'S2-01' or cfg['classification']['decision_rule'] != 'calibrated'
            or len(cfg['classification']['balancing']) != 1 or manifest['scorer']['version'] != 'ref-v1'):
        raise ValueError(f'Expected a completed S2-01 weights run using ref-v1: {run}')
    if manifest['status'] != 'complete' or load_json(run/'source.json')['sha256'] != source_hash():
        raise ValueError(f'Use the completed run and the matching follow-up project source: {run}')
    choices = {row['fold']: row['choice'] for row in load_json(run/'selections.json')}
    return {'run_id': manifest['run_id'], 'balance': cfg['classification']['balancing'][0],
            'folds': [audit_fold(dataset, f, choices[f['id']], run/'models', manifest) for f in folds]}


def pilot_settings(report):
    if report['balance'] != 'none':
        raise ValueError('The AP selection pilot uses the ordinary BCE run')
    changed = {}
    for fold in report['folds']:
        selected, best = fold['selected'], fold['best_available_raw_ap']
        if fold['unavailable_histories'] or selected is None or best is None:
            raise ValueError(f"Incomplete inner search history in outer fold {fold['fold']}")
        if best['raw_ap'] > selected['raw_ap']+1e-12:
            changed[fold['fold']] = best
    return changed


def run_ap_pilot(run, dataset, folds, output):
    """Refit only changed outer models while keeping the calibration and F1 policy."""
    if output.resolve().is_relative_to(run.resolve()):
        raise ValueError('Choose a separate pilot output directory')
    report = audit_run(run, dataset, folds)
    changed = pilot_settings(report)
    manifest = load_json(run/'manifest.json')
    seed = manifest['config']['seed']
    choices = {row['fold']: row['choice'] for row in load_json(run/'selections.json')}
    original = {}
    for fold in folds:
        index = fold['id']
        valid = dataset.select(fold['valid'])
        original[index] = ordered(valid.rows, read_jsonl(run/'continuous_scores/calibrated'/f'fold-{index}.jsonl'))
    original_scores = [row for fold in folds for row in original[fold['id']]]
    original_report = score_diagnostics(dataset.rows, original_scores)
    saved_f1 = load_json(run/'metrics.json')['mean_word_f1_subtask2']
    if not np.isclose(original_report['mean_word_f1'], saved_f1, rtol=0, atol=1e-12):
        raise ValueError('Original fold scores do not reproduce the saved F1')
    if changed and require_colab_gpu()['packages'] != manifest['environment']['packages']:
        raise ValueError('Restore the same dependency versions as the original weights experiment')
    updated = []
    fold_reports = []
    for fold in folds:
        index = fold['id']
        train, valid = dataset.select(fold['train']), dataset.select(fold['valid'])
        records = original[index]
        candidate = changed.get(index)
        if candidate:
            member, = choices[index]['members']
            setting = {**member['config'], 'learning_rate': candidate['lr']}
            directory = output/'models'/f'refit-{index}'
            print(f"Refitting fold {index}: lr={candidate['lr']}, epochs={candidate['epoch']}", flush=True)
            model = CrossEncoder(member['spec'], setting, seed)
            try:
                model.fit(definition_examples(train, setting['balance']), directory, candidate['epoch'], seed)
                logits = model.predict(definition_examples(valid.unlabeled()))
            finally:
                model.close()
            p = apply_calibration(logits, candidate['calibration'])
            records = score_rows(valid.rows, index, logits, p, p, candidate['threshold'])
        write_jsonl(output/'scores'/f'fold-{index}.jsonl', records)
        updated.extend(records)
        fold_reports.append({'fold': index, 'ap_choice': candidate,
                             'original': score_diagnostics(valid.rows, original[index]),
                             'pilot': score_diagnostics(valid.rows, records)})
    return {'run_id': report['run_id'], 'scorer': manifest['scorer'], 'refit_folds': sorted(changed),
            'original': original_report, 'pilot': score_diagnostics(dataset.rows, updated), 'folds': fold_reports}


def word_percentiles(rows, scores):
    """Give equal scores equal ranks within each word, using only scores and word IDs."""
    scores = np.asarray(scores, dtype=float)
    if scores.shape != (len(rows),) or not np.isfinite(scores).all():
        raise ValueError('Expected one finite score per example')
    groups = defaultdict(list)
    for i, row in enumerate(rows):
        groups[row['word']].append(i)
    ranks = np.empty_like(scores)
    for indexes in groups.values():
        _, inverse, counts = np.unique(scores[indexes], return_inverse=True, return_counts=True)
        ranks[indexes] = ((counts.cumsum()-counts/2)/len(indexes))[inverse]
    return ranks


def compare_rank_cutoff(index, inner_rows, inner_probabilities, outer_rows, outer_scores):
    inner_ranks = word_percentiles(inner_rows, inner_probabilities)
    cutoff, inner_f1 = choose_threshold(inner_rows, inner_ranks, None)
    records = ordered(outer_rows, outer_scores)
    raw = [row['raw_logit'] for row in records]
    probabilities = [row['calibrated_probability'] for row in records]
    outer_ranks = word_percentiles(outer_rows, probabilities)
    ranked = score_rows(outer_rows, index, raw, probabilities, outer_ranks, cutoff)
    return {'rank_threshold': cutoff, 'inner_rank_f1': inner_f1, 'inner_samples': len(inner_rows),
            'inner_predicted_positive_rate': float(np.mean(inner_ranks >= cutoff)),
            'pilot': score_diagnostics(outer_rows, records),
            'within_word_rank': score_diagnostics(outer_rows, ranked)}


def run_rank_check(run, dataset, folds, pilot_dir):
    pilot = load_json(pilot_dir/'ap-pilot.json')
    manifest = load_json(run/'manifest.json')
    if (pilot['run_id'] != manifest['run_id'] or 0 not in pilot['refit_folds']
            or manifest['data_hash'] != dataset_hash(dataset) or manifest['split_hash'] != fingerprint(folds)
            or load_json(run/'source.json')['sha256'] != source_hash()):
        raise ValueError('Expected the matching AP pilot, original run, project and development split')
    fold, = [f for f in folds if f['id'] == 0]
    saved, = [f for f in pilot['folds'] if f['fold'] == 0]
    choice, = [f['choice'] for f in load_json(run/'selections.json') if f['fold'] == 0]
    member, = choice['members']
    candidate = saved['ap_choice']
    setting = {**member['config'], 'learning_rate': candidate['lr']}
    inner_rows, histories, missing = cached_inner_trials(dataset.select(fold['train']), member['spec'], setting,
                                                         run/'models', manifest)
    epoch = str(candidate['epoch'])
    if missing or any(epoch not in history for history in histories):
        raise ValueError(f'Cannot read complete inner logits for AP pilot fold 0 epoch {epoch}: {missing}')
    raw_inner = np.concatenate([h[epoch]['logits'] for h in histories])
    probabilities = apply_calibration(raw_inner, candidate['calibration'])
    outer_scores = read_jsonl(pilot_dir/'scores/fold-0.jsonl')
    raw_outer = [r['raw_logit'] for r in outer_scores]
    np.testing.assert_allclose([r['calibrated_probability'] for r in outer_scores],
                               apply_calibration(raw_outer, candidate['calibration']), rtol=0, atol=1e-12)
    outer_rows = dataset.select(fold['valid']).rows
    result = compare_rank_cutoff(fold['id'], inner_rows, probabilities, outer_rows, outer_scores)
    for metric in ('mean_word_f1', 'mean_word_calibrated_ap'):
        if not np.isclose(result['pilot'][metric], saved['pilot'][metric], rtol=0, atol=1e-12):
            raise ValueError('Saved outer predictions do not reproduce the AP pilot report')
    return {'run_id': pilot['run_id'], 'fold': 0, 'ap_choice': candidate, **result}


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data', type=Path, required=True)
    parser.add_argument('--splits', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument('--ap-pilot', action='store_true')
    mode.add_argument('--rank-check', type=Path, metavar='PILOT_DIR')
    parser.add_argument('runs', type=Path, nargs='+')
    args = parser.parse_args()
    dataset = load_dataset(args.data, labels=True)
    folds = load_json(args.splits)['folds']
    if args.rank_check:
        if len(args.runs) != 1:
            parser.error('--rank-check requires one original ordinary BCE run')
        result = run_rank_check(args.runs[0], dataset, folds, args.rank_check)
        atomic_json(args.output, result)
        print({name: result[name]['mean_word_f1'] for name in ('pilot', 'within_word_rank')}, flush=True)
    elif args.ap_pilot:
        if len(args.runs) != 1:
            parser.error('--ap-pilot requires one ordinary BCE run')
        result = run_ap_pilot(args.runs[0], dataset, folds, args.output.parent)
        atomic_json(args.output, result)
        print({name: result[name]['mean_word_f1'] for name in ('original','pilot')}, flush=True)
    else:
        reports = [audit_run(run, dataset, folds) for run in args.runs]
        atomic_json(args.output, reports)
        for report in reports:
            print(report['balance'], [(f['fold'], len(f['candidates']), len(f['unavailable_histories']))
                                     for f in report['folds']])
    print(args.output)
