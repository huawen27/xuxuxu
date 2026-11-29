"""Generate, review, train and report the Swedish Subtask 2 ablation."""
import argparse
from collections import Counter
from pathlib import Path
from time import monotonic
from zipfile import ZIP_DEFLATED, ZipFile

import numpy as np

from semeval_task3.artifacts import write_jsonl
from semeval_task3.data import load_dataset, read_jsonl
from semeval_task3.encoding import pin_model
from semeval_task3.experiments import choose_threshold
from semeval_task3.induction import apply_calibration, calibrate
from semeval_task3.pipeline import dataset_hash, source_hash
from semeval_task3.runtime import atomic_json, atomic_write, file_hash, fingerprint, load_json, require_colab_gpu
from semeval_task3.s2_metrics import score_diagnostics, score_rows
from semeval_task3.s2_synthetic import (export_review_csv, generate_for_training, import_review_csv,
                                        refill_source, reviewed_pairs)
from semeval_task3.splits import check_folds, inner_folds, ordered
from semeval_task3.training import (CrossEncoder, completed_history, definition_examples,
                                   make_training_examples, training_identity)


SEED = 42
MODEL = {'name': 'KBLab/bert-base-swedish-cased', 'revision': 'ce7c3424687f042f1320e0528293d492c82918c4'}
GENERATOR = 'Qwen/Qwen3-4B-Instruct-2507'
LOSSES = {'A': 'bce', 'B': 'pairwise', 'C': 'focal', 'D': 'bce'}


def fit_model(arm, train, valid, synthetic, spec, config, learning_rate, epochs, directory):
    examples = make_training_examples(train, synthetic, arm == 'D', SEED)
    validation = definition_examples(valid.unlabeled())
    training_config = {**config, 'learning_rate': learning_rate, 'loss': LOSSES[arm]}
    config_path = directory/'fit.json'
    previous = load_json(config_path) if config_path.is_file() else None
    manifest = {'train_words': train.words, 'validation_words': valid.words, 'config': training_config,
                'epochs': epochs, 'model': spec,
                'examples_per_epoch': dict(Counter(e['provenance'] for e in examples)),
                'rows': [{'word': e['word'], 'sentence_id': e['left']['sentence_id'],
                          'provenance': e['provenance'], 'pair_id': e.get('pair_id')} for e in examples]}
    if previous and previous['input'] != manifest:
        raise ValueError(f'Fit inputs changed for {directory}')
    inner = directory.name.startswith('inner-')
    started = monotonic()
    history = completed_history(directory, training_identity(examples, spec, training_config, epochs, SEED, validation)) if inner else None
    if history is None:
        model = CrossEncoder(spec, training_config, SEED)
        try:
            if inner:
                targets = np.asarray([row['label2'] for row in valid.rows])

                def negative_validation_loss(logits):
                    return -float(np.mean(np.logaddexp(0, logits)-targets*logits))

                history = model.fit(examples, directory, epochs, SEED, validation=validation,
                                    metric=negative_validation_loss, keep_model=False)
            else:
                model.fit(examples, directory, epochs, SEED)
                result = model.predict(validation)
        finally:
            model.close()
    if inner:
        result = {int(epoch): values['logits'] for epoch, values in history.items()}
    finished = load_json(directory/'finished.json')
    if config.get('retry_amp_overflow') and finished.get('optimizer_steps') != finished['step']:
        raise ValueError(f'Processed batches and optimizer updates differ for {directory}')
    elapsed = monotonic()-started
    if previous:
        elapsed += previous['recorded_seconds']
    atomic_json(config_path, {'input': manifest, 'steps': finished['step'],
                              'optimizer_steps': finished.get('optimizer_steps'), 'recorded_seconds': elapsed,
                              'examples_across_epochs': {k: n*epochs for k,n in manifest['examples_per_epoch'].items()}})
    return result


def select_candidate(arm, inner, spec, config, directory, anchor=None):
    """Fit validation calibration and select on real inner words."""
    rows = [row for _, valid, _ in inner for row in valid.rows]
    targets = [row['label2'] for row in rows]
    trials = []
    learning_rates = [anchor['learning_rate']] if anchor else config['learning_rates']
    epochs = anchor['epoch'] if anchor else config['max_epochs']
    for lr in learning_rates:
        histories = [fit_model(arm, train, valid, pairs, spec, config, lr, epochs,
                               directory/f'inner-{index}-lr-{lr:g}')
                     for index,(train,valid,pairs) in enumerate(inner)]
        for epoch in ([epochs] if anchor else range(1, epochs+1)):
            raw = np.concatenate([h[epoch] for h in histories])
            calibration = calibrate(raw, targets)
            probabilities = apply_calibration(raw, calibration)
            threshold, _ = choose_threshold(rows, probabilities, None)
            report = score_diagnostics(rows, score_rows(rows, -1, raw, probabilities, probabilities, threshold))
            trials.append({'learning_rate': lr, 'epoch': epoch, 'calibration': calibration, 'threshold': threshold,
                           'inner_f1': report['mean_word_f1'], 'inner_ap': report['mean_word_calibrated_ap'],
                           'inner_raw_ap': report['mean_word_raw_ap']})
    best = max(trials, key=lambda t: (round(t['inner_f1'], 12), t['inner_ap'] if t['inner_ap'] is not None else -1,
                                      -t['epoch'], -t['learning_rate']))
    atomic_json(directory/'selection.json', {'selected': best, 'trials': trials})
    return best


def load_study(project):
    dataset = load_dataset(project/'dev/SV', labels=True)
    folds = load_json(project/'splits/SV/word_folds.json')['folds']
    check_folds(dataset.words, folds)
    return dataset, folds


def generate(dataset, folds, study, model, *, source_study=None, review_csv=None):
    synthetic = study/'synthetic'
    refill = None
    if source_study is not None:
        if study.resolve() == source_study.resolve():
            raise ValueError('Refill requires a separate output study from the original generation.')
        if review_csv is None:
            review_csv = source_study/'synthetic-review-approved.csv'
        if not review_csv.is_file():
            raise FileNotFoundError(f'Missing previous decisions: {review_csv}')
        refill = refill_source(source_study/'synthetic', review_csv)
        missing = sorted({word for fold in folds for word in fold['train']} - refill.keys())
        if missing:
            raise ValueError(f'Missing original generation for these training words: {missing}')
        saved_review = study/'refill-source-review.csv'
        if saved_review.is_file():
            if review_csv.resolve() != saved_review.resolve() and refill != refill_source(source_study/'synthetic', saved_review):
                raise ValueError('Previous decisions changed. Use a new refill study for the revised review.')
        else:
            payload = review_csv.read_bytes()
            atomic_write(saved_review, lambda handle: handle.write(payload))
    require_colab_gpu()
    lock_path = study/'generator-lock.json'
    lock = load_json(lock_path) if lock_path.is_file() else {}
    spec = pin_model({'name': model, 'revision': 'main'}, lock)
    atomic_json(lock_path, lock)
    words = {word for fold in folds for word in fold['train']}
    print(f'Generating for {len(words)} training words across outer folds {[fold["id"] for fold in folds]}', flush=True)
    generate_for_training(dataset.select(words), synthetic, spec['name'], spec['revision'], SEED, refill=refill)
    print(export_review_csv(synthetic, study/'synthetic-review.csv'), flush=True)


def train_study(dataset, folds, study, config, arms, split_hash):
    env = require_colab_gpu()
    source = source_hash()
    runner_hash = file_hash(Path(__file__))
    for fold in folds:
        index = fold['id']
        train, valid = dataset.select(fold['train']), dataset.select(fold['valid'])
        synthetic = study/'synthetic'
        pairs = reviewed_pairs(train, synthetic)
        inner = []
        for part in inner_folds(train.words):
            inner_train, inner_valid = train.select(part['train']), train.select(part['valid'])
            inner.append((inner_train, inner_valid, reviewed_pairs(inner_train, synthetic)))
        directory = study/'runs'/f'fold-{index}'
        protocol = {'fold': index, 'train_words': train.words, 'valid_words': valid.words, 'seed': SEED,
                    'source_hash': source, 'runner_hash': runner_hash,
                    'data_hash': dataset_hash(dataset), 'split_hash': split_hash,
                    'model': MODEL, 'training': config, 'packages': env['packages'],
                    'synthetic_hash': fingerprint(pairs), 'synthetic_pairs': {w:len(p) for w,p in pairs.items()},
                    'inner_synthetic': [{'train_words': tr.words, 'validation_words': va.words,
                                         'synthetic_hash': fingerprint(syn)} for tr,va,syn in inner],
                    'scorer': {'status': 'reference/unverified', 'version': 'ref-v1'}}
        path = directory/'protocol.json'
        if path.is_file() and load_json(path) != protocol:
            raise ValueError('Study inputs changed. Use a new study name for this run.')
        atomic_json(path, protocol)
        anchor = None
        for arm in arms:
            output = directory/arm
            complete = output/'result.json'
            if complete.is_file() and (output/'scores.jsonl').is_file():
                result = load_json(complete)
                if arm == 'A': anchor = result['selection']
                print(f'Fold {index} arm {arm} already complete', flush=True)
                continue
            if arm == 'D' and anchor is None:
                anchor_path = directory/'A/result.json'
                if not anchor_path.is_file():
                    raise ValueError('Run arm A for this fold before arm D')
                anchor = load_json(anchor_path)['selection']
            print(f'Fold {index} arm {arm}, validating {valid.words}', flush=True)
            selected = select_candidate(arm, inner, MODEL, config, output, anchor if arm == 'D' else None)
            if arm == 'A': anchor = selected
            logits = fit_model(arm, train, valid, pairs, MODEL, config, selected['learning_rate'],
                               selected['epoch'], output/'refit')
            probabilities = apply_calibration(logits, selected['calibration'])
            scores = score_rows(valid.rows, index, logits, probabilities, probabilities, selected['threshold'])
            write_jsonl(output/'scores.jsonl', scores)
            fit = load_json(output/'refit/fit.json')
            if arm == 'D':
                reference = load_json(directory/'A/refit/fit.json')
                if (fit['steps'] != reference['steps'] or fit['optimizer_steps'] != reference['optimizer_steps'] or
                        sum(fit['examples_across_epochs'].values()) !=
                        sum(reference['examples_across_epochs'].values())):
                    raise ValueError('Real-only and synthetic training budgets differ')
            diagnostics = score_diagnostics(valid.rows, scores)
            atomic_json(complete, {'arm': arm,'selection': selected,'metrics':diagnostics,
                                   'outer_steps':fit['steps'], 'optimizer_steps':fit['optimizer_steps'],
                                   'outer_samples':fit['examples_across_epochs']})
            print(f"Fold {index} arm {arm} F1 = {diagnostics['mean_word_f1']:.4f}", flush=True)


def report_study(dataset, folds, study):
    directories = [study/'runs'/f"fold-{f['id']}" for f in folds]
    results = {}
    for arm in LOSSES:
        grouped, complete_folds = [], []
        for fold, directory in zip(folds, directories):
            if not (directory/arm/'result.json').is_file():
                continue
            valid = dataset.select(fold['valid'])
            scores = ordered(valid.rows, read_jsonl(directory/arm/'scores.jsonl'))
            result = load_json(directory/arm/'result.json')
            actual = score_diagnostics(valid.rows, scores)
            if not np.isclose(actual['mean_word_f1'], result['metrics']['mean_word_f1'], rtol=0, atol=1e-12):
                raise ValueError(f'Saved F1 differs for fold {fold["id"]} arm {arm}')
            grouped += scores
            complete_folds.append(fold)
        if complete_folds:
            subset = dataset.select([word for f in complete_folds for word in f['valid']])
            results[arm] = {'folds': [f['id'] for f in complete_folds], 'metrics':score_diagnostics(subset.rows, grouped)}
    anchor = results.get('A')
    for arm, result in results.items():
        if arm != 'A' and anchor and result['folds'] == anchor['folds']:
            result['per_word_difference_from_A'] = {
                w: {k: m[k]-anchor['metrics']['per_word'][w][k] for k in ('f1','calibrated_ap','fp','fn')}
                for w,m in result['metrics']['per_word'].items()}
    summary = study/'comparison.json'
    atomic_json(summary, {'requested_folds':[f['id'] for f in folds], 'arms':results})

    def archive(file):
        with ZipFile(file, 'w', ZIP_DEFLATED) as bundle:
            bundle.write(summary,summary.name)
            synthetic = study/'synthetic'
            provenance = [study/'synthetic-review.csv', study/'synthetic-review-approved.csv',
                          study/'refill-source-review.csv', study/'generator-lock.json',
                          *sorted(synthetic.rglob('*.json')), *sorted(synthetic.rglob('*.jsonl'))]
            for path in provenance:
                if path.is_file(): bundle.write(path,path.relative_to(study).as_posix())
            for directory in directories:
                for filename in ('protocol.json','selection.json','result.json','fit.json','model_manifest.json','scores.jsonl'):
                    for path in sorted(directory.rglob(filename)):
                        bundle.write(path,path.relative_to(study).as_posix())

    atomic_write(study/'sv-loss-study-analysis.zip', archive)
    print({a: {'folds':v['folds'], 'f1':v['metrics']['mean_word_f1']} for a,v in results.items()}, flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('stage', choices=['generate','refill','review','train','report'])
    parser.add_argument('--project', required=True, type=Path)
    parser.add_argument('--study', required=True, type=Path)
    parser.add_argument('--folds', nargs='+', type=int, choices=range(5), default=[0,1])
    parser.add_argument('--arms', nargs='+', choices=LOSSES, default=list(LOSSES))
    parser.add_argument('--generator', default=GENERATOR)
    parser.add_argument('--source-study', type=Path)
    parser.add_argument('--review-csv', type=Path)
    args = parser.parse_args()
    dataset, folds = load_study(args.project)
    selected = [f for f in folds if f['id'] in args.folds]
    if args.stage == 'generate':
        generate(dataset, selected, args.study, args.generator)
    elif args.stage == 'refill':
        if args.source_study is None: parser.error('--source-study is required in refill stage')
        generate(dataset, selected, args.study, args.generator, source_study=args.source_study,
                 review_csv=args.review_csv)
    elif args.stage == 'review':
        if args.review_csv is None: parser.error('--review-csv is required in review stage')
        print(import_review_csv(args.study/'synthetic', args.review_csv), flush=True)
        payload = args.review_csv.read_bytes()
        atomic_write(args.study/'synthetic-review-approved.csv', lambda file:file.write(payload))
    elif args.stage == 'train':
        config = load_json(args.project/'configs/sv.yaml')['classification']
        config.update(lora=True, max_epochs=3, early_stopping_patience=3, learning_rates=[1e-5, 2e-5],
                      pairwise_weight=0.2, focal_gamma=2.0, retry_amp_overflow=True)
        train_study(dataset, selected, args.study, config, [a for a in LOSSES if a in args.arms], fingerprint(folds))
        report_study(dataset, selected, args.study)
    else:
        report_study(dataset, selected, args.study)


if __name__ == '__main__':
    main()
