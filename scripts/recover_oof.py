"""Recover S2-01 OOF results from surviving Colab artifacts."""
import argparse
import sys
from pathlib import Path
from unittest.mock import patch
from uuid import uuid4
from zipfile import ZIP_DEFLATED, ZipFile

sys.path.insert(0, '/content/semeval_task3/src')

from semeval_task3.artifacts import validate_predictions, write_jsonl
from semeval_task3.data import load_dataset, read_jsonl
from semeval_task3.experiments import prediction_rows
from semeval_task3.induction import apply_calibration
from semeval_task3.pipeline import ClassifierSelector, _diagnostics, dataset_hash, get_scorer, source_hash
from semeval_task3.runtime import atomic_json, environment, fingerprint, load_json, Run
from semeval_task3.splits import check_folds, inner_folds
from semeval_task3.training import CrossEncoder, definition_examples


def recovery_history_loader(source_models, recovery_models, original_packages):
    """Reuse logits validated against the environment in which they were produced."""
    def load(directory, identity):
        directory = Path(directory)
        path = directory / 'finished.json'
        original = source_models / directory.relative_to(recovery_models) / path.name
        current_hash = fingerprint(identity)
        original_hash = fingerprint({**identity, 'packages': original_packages})
        for candidate in (path, original):
            if not candidate.is_file():
                continue
            try:
                record = load_json(candidate)
                expected = (current_hash, original_hash) if candidate == path else (original_hash,)
                if record['identity'] in expected and isinstance(record['history'], dict) and record['history']:
                    if candidate != path:
                        atomic_json(path, record)
                    print(f'Inner {directory.name}: reused validated history', flush=True)
                    return record['history']
            except (KeyError, TypeError, ValueError) as exc:
                print(f'Inner {directory.name}: unreadable history {candidate}: {exc}', flush=True)
            if candidate == path:
                archived = path.with_name(f'finished.unverified-{uuid4().hex}.json')
                path.rename(archived)
        if path.exists() or original.exists():
            print(f'Inner {directory.name}: history does not match original or current identity, retraining', flush=True)
        return None

    return load


def recover_folds(dataset, folds, source, output, rebuild):
    """Validate each saved fold before reuse and persist reconstructed folds individually."""
    check_folds(dataset.words, folds)
    combined = []
    for fold in folds:
        index = fold['id']
        train = dataset.select(fold['train'])
        valid = dataset.select(fold['valid']).unlabeled()
        relative_path = Path('oof_predictions') / f'fold-{index}.jsonl'
        predictions = None
        for directory in (output, source):
            candidate = directory / relative_path
            if candidate.is_file():
                try:
                    predictions = validate_predictions(valid.rows, read_jsonl(candidate), 2)
                except (KeyError, ValueError, TypeError) as exc:
                    print(f'Fold {index}: unusable {candidate}: {exc}', flush=True)
                    continue
                print(f'Fold {index}: reused {len(predictions)} saved predictions', flush=True)
                break
        if predictions is None:
            predictions = validate_predictions(valid.rows, rebuild(index, train, valid), 2)
        write_jsonl(output / relative_path, predictions)
        combined.extend(predictions)
    return validate_predictions(dataset.rows, combined, 2)


def recover(source, output):
    source, output = Path(source).resolve(), Path(output).resolve()
    if output.is_relative_to(source) or source.is_relative_to(output):
        raise ValueError('Choose a separate recovery directory')
    manifest = load_json(source / 'manifest.json')
    config = manifest['config']
    if manifest['purpose'] != 'oof' or config['experiment_id'] != 'S2-01':
        raise ValueError('This recovery script supports S2-01 OOF runs')
    if manifest['config_hash'] != fingerprint(config):
        raise ValueError('Run configuration checksum mismatch')
    if load_json(source / 'source.json')['sha256'] != source_hash():
        raise ValueError('Open the original LoRA notebook with the matching project ZIP')
    dataset = load_dataset(config['data_dir'], labels=True)
    base = Path(config['persistent_dir'])
    folds = load_json(base / 'splits' / config['language'] / 'word_folds.json')['folds']
    if dataset_hash(dataset) != manifest['data_hash'] or fingerprint(folds) != manifest['split_hash']:
        raise ValueError('Development data or fold assignments differ from the original run')
    scorer = get_scorer(config)
    if manifest['scorer'] != {'status': scorer.status, 'version': scorer.version}:
        raise ValueError('Scorer differs from the original run')

    identity = {k: manifest[k] for k in ('run_id', 'config_hash', 'data_hash', 'split_hash', 'scorer')}
    identity['source_hash'] = source_hash()
    identity_path = output / 'recovery.json'
    if identity_path.exists():
        if load_json(identity_path) != identity:
            raise ValueError('Recovery directory belongs to another run')
    else:
        if output.exists() and any(output.iterdir()):
            raise ValueError('Recovery directory already contains other data')
        atomic_json(identity_path, identity)

    source_models = source / 'models'
    recovery_models = output / 'models'
    histories = sorted((source_models / 'inner').glob('*/finished.json'))
    print(f'Found {len(histories)} saved inner records. Matching records will be reused.', flush=True)
    original_packages = manifest.get('environment', {}).get('packages', {})
    current_packages = environment()['packages']
    for name in sorted(original_packages.keys() | current_packages.keys()):
        if original_packages.get(name) != current_packages.get(name):
            print(f'Package {name}: original={original_packages.get(name)}, current={current_packages.get(name)}', flush=True)
    load_history = recovery_history_loader(source_models, recovery_models, original_packages)

    spec = manifest['models']['xlmr_base']
    selector = ClassifierSelector([spec], config['classification'], recovery_models, config['seed'], scorer=scorer)

    def rebuild(index, train, valid):
        selection_paths = [
            output / 'selections' / f'fold-{index}.json',
            source / 'selections' / f'fold-{index}.json',
            source_models / f'refit-{index}.json',
            source_models / f'selection-{fingerprint(train.words)[:12]}.json',
        ]
        choice = None
        for path in selection_paths:
            if path.is_file():
                saved = load_json(path)
                choice = saved.get('selected', saved.get('choice', saved))
                break
        if choice is None:
            print(f'Fold {index}: reconstructing selection from saved inner records and missing training', flush=True)
            with patch('semeval_task3.pipeline.completed_history', load_history):
                choice = selector.select(train, inner_folds(train.words))
        member, = choice['members']
        if member['spec'] != spec or choice['weights'] != [1.0]:
            raise ValueError(f'Unexpected saved model selection in fold {index}')
        atomic_json(output / 'selections' / f'fold-{index}.json', choice)
        model_dir = source_models / f'refit-{index}' / '0'
        if all((model_dir / name).is_file() for name in ('weights.pt', 'model_manifest.json')):
            print(f'Fold {index}: regenerating predictions from saved weights', flush=True)
            model = CrossEncoder(spec, member['config'], config['seed'], restore_dir=model_dir)
            try:
                probabilities = apply_calibration(model.predict(definition_examples(valid)), member['calibration'])
            finally:
                model.close()
            predictions = prediction_rows(valid.rows, (probabilities >= choice['threshold']).astype(int).tolist())
        else:
            print(f'Fold {index}: rebuilding missing outer model', flush=True)
            predictions = selector.predict(train, valid, choice, index)
        return predictions

    predictions = recover_folds(dataset, folds, source, output, rebuild)
    write_jsonl(output / 'oof_predictions/all.jsonl', predictions)
    metrics = _diagnostics(dataset, predictions, 2, Run(output), scorer)
    archive = output / f'{manifest["run_id"]}-analysis.zip'
    with ZipFile(archive, 'w', ZIP_DEFLATED) as bundle:
        bundle.write(source / 'manifest.json', 'source_manifest.json')
        for name in ('recovery.json', 'metrics.json', 'per_word_metrics.csv', 'errors.jsonl', 'oof_predictions/all.jsonl'):
            bundle.write(output / name, name)
        for directory in (source, output):
            for path in sorted((directory / 'selections').glob('fold-*.json')):
                if directory == source and (output / 'selections' / path.name).exists():
                    continue
                bundle.write(path, f'selections/{path.name}')
    print(f'Recovered {len(predictions)} predictions. F1 = {metrics["mean_word_f1_subtask2"]:.4f}', flush=True)
    print(f'Analysis archive: {archive}', flush=True)
    return archive


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('source')
    parser.add_argument('output')
    args = parser.parse_args()
    recover(args.source, args.output)
