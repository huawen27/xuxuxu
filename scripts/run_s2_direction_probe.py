"""Measure KB-BERT's score direction during the first epoch of the BCE study."""

import argparse
from collections import defaultdict
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from semeval_task3.data import Dataset, key, load_dataset
from semeval_task3.induction import calibrate
from semeval_task3.pipeline import dataset_hash, source_hash
from semeval_task3.runtime import atomic_json, file_hash, fingerprint, load_json, require_colab_gpu
from semeval_task3.s2_metrics import _average_precision
from semeval_task3.s2_synthetic import reviewed_pairs
from semeval_task3.splits import check_folds, inner_folds
from semeval_task3.training import CrossEncoder, _epoch_batches, _training_units, definition_examples, make_training_examples


STAGES = ('initial', 'early', 'epoch_1')


def summarize(scores):
    groups = defaultdict(list)
    for row in scores:
        groups[row['word']].append(row)
    per_word = {}
    for word, rows in sorted(groups.items()):
        labels = np.array([r['label2'] for r in rows], dtype=int)
        logits = np.array([r['logit'] for r in rows], dtype=float)
        pos, neg = logits[labels == 1], logits[labels == 0]
        per_word[word] = {
            'positive_count': len(pos), 'negative_count': len(neg),
            'raw_ap': _average_precision(labels, logits),
            'reversed_ap': _average_precision(labels, -logits),
            'mean_positive_minus_negative': float(pos.mean() - neg.mean()) if len(pos) and len(neg) else None,
        }
    averages = {}
    for metric in ('raw_ap', 'reversed_ap', 'mean_positive_minus_negative'):
        values = [m[metric] for m in per_word.values() if m[metric] is not None]
        averages[f'mean_word_{metric}'] = float(np.mean(values)) if values else None
    labels = [r['label2'] for r in scores]
    return {'samples': len(scores), **averages,
            'calibration': calibrate([r['logit'] for r in scores], labels) if len(set(labels)) == 2 else None,
            'per_word': per_word}


def probe_split(train, valid, examples, model_spec, config, seed, early_steps, directory):
    seen_rows = defaultdict(list)
    for row in sorted(train.rows, key=key):
        seen_rows[row['word'], row['label2']].append(row)
    seen = Dataset([row for rows in seen_rows.values() for row in rows[:8]], train.definitions)
    datasets = {'seen': seen, 'heldout': valid}
    inputs = {name: definition_examples(ds.unlabeled()) for name, ds in datasets.items()}
    units = _training_units(examples)
    epoch_end = sum(1 for _ in _epoch_batches(units, config.get('effective_batch_size', 16), seed, 0))
    if not 0 < early_steps < epoch_end:
        raise ValueError(f'Early snapshot must be between step 0 and epoch 1 end ({epoch_end} steps).')

    model = CrossEncoder(model_spec, config, seed)
    snapshots = {}
    try:
        for stage, steps in zip(STAGES, (0, early_steps, epoch_end)):
            if steps:
                status = model.fit(examples, directory, config['max_epochs'], seed,
                                   stop_after_steps=steps, keep_model=False)
                if status.get('interrupted_step') != steps:
                    raise ValueError(f'Unexpected training step at {stage}: {status}')
            snapshot = {'step': steps}
            for name, ds in datasets.items():
                snapshot[name] = [dict(word=r['word'], sentence_id=r['sentence_id'], label2=r['label2'], logit=float(v))
                                  for r, v in zip(ds.rows, model.predict(inputs[name]), strict=True)]
            snapshots[stage] = snapshot
            summary = summarize(snapshot['heldout'])
            print(f"{stage} at step {steps}, held-out raw AP {summary['mean_word_raw_ap']}", flush=True)
    finally:
        model.close()
    return snapshots


def run_probe(project, study, output, outer_fold, early_steps):
    env = require_colab_gpu()
    dataset = load_dataset(project/'dev/SV', labels=True)
    folds = load_json(project/'splits/SV/word_folds.json')['folds']
    check_folds(dataset.words, folds)
    outer = next(f for f in folds if f['id'] == outer_fold)
    reference = study/'runs'/f'fold-{outer_fold}'
    original = load_json(reference/'protocol.json')
    result = load_json(reference/'A/result.json')
    if (original['split_hash'] != fingerprint(folds) or original['data_hash'] != dataset_hash(dataset)
            or set(original['train_words']) != set(outer['train']) or original['source_hash'] != source_hash()):
        raise ValueError('Study reference and probe package data, source or folds differ.')
    selection = result['selection']
    config = {**original['training'], 'loss': 'bce', 'learning_rate': selection['learning_rate']}
    seed = original['seed']
    protocol = {'outer_fold': outer_fold, 'outer_excluded_words': outer['valid'], 'early_steps': early_steps,
                'reference_study': str(study), 'reference_protocol': fingerprint(original),
                'reference_a': selection, 'training': config, 'model': original['model'], 'seed': seed,
                'reference_packages': original['packages'], 'runtime': env, 'script_hash': file_hash(__file__)}
    protocol_path = output/'protocol.json'
    if protocol_path.is_file() and load_json(protocol_path) != protocol:
        raise ValueError('Probe settings or environment changed. Use a different probe output directory.')
    atomic_json(protocol_path, protocol)

    inner_results = []
    for split, recorded in zip(inner_folds(outer['train']), original['inner_synthetic'], strict=True):
        train, valid = dataset.select(split['train']), dataset.select(split['valid'])
        pairs = reviewed_pairs(train, study/'synthetic')
        if (recorded['synthetic_hash'] != fingerprint(pairs) or recorded['train_words'] != train.words
                or recorded['validation_words'] != valid.words):
            raise ValueError('A-arm inner split or approved synthetic repeat budget differs from the reference.')
        path = output/f"inner-{split['id']}.json"
        if path.is_file():
            snapshots = load_json(path)
            print(f"Inner split {split['id']} already complete", flush=True)
        else:
            print(f"Inner split {split['id']}, held-out words {valid.words}", flush=True)
            examples = make_training_examples(train, pairs, False, seed)
            with TemporaryDirectory(prefix='s2-direction-probe-') as temp:
                snapshots = probe_split(train, valid, examples, original['model'], config, seed, early_steps, Path(temp))
            atomic_json(path, snapshots)
        inner_results.append({'fold': split['id'], 'train_words': train.words, 'heldout_words': valid.words,
                              'snapshots': snapshots})

    pooled = {}
    for stage in STAGES:
        for result in inner_results:
            snapshot = result['snapshots'][stage]
            snapshot['metrics'] = {name: summarize(snapshot[name]) for name in ('seen', 'heldout')}
        heldout = [row for result in inner_results for row in result['snapshots'][stage]['heldout']]
        if sorted(map(key, heldout)) != sorted(map(key, dataset.select(outer['train']).rows)):
            raise ValueError('Pooled predictions must cover the outer training set exactly once.')
        pooled[stage] = summarize(heldout)

    report = output/'kbbert-direction-probe.json'
    atomic_json(report, {'protocol': protocol, 'pooled_inner_heldout': pooled, 'inner': inner_results})
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--project', required=True, type=Path)
    parser.add_argument('--study', required=True, type=Path)
    parser.add_argument('--output', required=True, type=Path)
    parser.add_argument('--outer-fold', default=0, type=int, choices=range(5))
    parser.add_argument('--early-steps', default=10, type=int)
    print(run_probe(**vars(parser.parse_args())), flush=True)


if __name__ == '__main__':
    main()
