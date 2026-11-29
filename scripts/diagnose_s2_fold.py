"""Analyze the original S2-01 fold without changing its model or run artifacts."""
import argparse
import json
from pathlib import Path
from zipfile import ZipFile

from semeval_task3.artifacts import validate_predictions, write_jsonl
from semeval_task3.data import key, load_dataset, read_jsonl
from semeval_task3.induction import apply_calibration
from semeval_task3.pipeline import dataset_hash, source_hash
from semeval_task3.runtime import atomic_json, environment, fingerprint, load_json
from semeval_task3.splits import inner_folds, ordered
from semeval_task3.training import CrossEncoder, definition_examples, training_identity


def inner_logits(train, member, seed, packages, roots):
    setting, spec, epoch = member['config'], member['spec'], str(member['epochs'])
    scores = {}
    for fold in inner_folds(train.words):
        training, validation = train.select(fold['train']), train.select(fold['valid'])
        name = fingerprint({'train': training.words, 'valid': validation.words, 'spec': spec, 'setting': setting})[:16]
        identity = training_identity(definition_examples(training, setting['balance']), spec, setting,
                                     setting.get('max_epochs', 8), seed, definition_examples(validation))
        expected = {fingerprint(identity), fingerprint({**identity, 'packages': packages})}
        for root in roots:
            path = root / 'inner' / name / 'finished.json'
            if path.is_file():
                try:
                    record = load_json(path)
                except (OSError, ValueError) as error:
                    print(f'Cannot read inner history {path}: {error}',flush=True)
                    continue
                values = record.get('history', {}).get(epoch, {}).get('logits', [])
                if record.get('identity') in expected and len(values) == len(validation.rows):
                    scores.update((key(row), value) for row, value in zip(validation.rows, values))
                    break
        else:
            return None
    return [scores[key(row)] for row in train.rows]


def diagnose(source, recovery, data, splits, output, inner_only=False, refit_outer=False):
    # PYTHONPATH puts the legacy package first. Only the new metric module is added.
    import semeval_task3
    semeval_task3.__path__.append(str(Path(__file__).resolve().parents[1] / 'src/semeval_task3'))
    from semeval_task3.s2_metrics import score_diagnostics, score_rows

    archive_path = recovery/f'{source.name}-analysis.zip'
    archived = {}
    if archive_path.is_file():
        with ZipFile(archive_path) as archive:
            archived = {name: archive.read(name).decode('utf-8-sig') for name in
                        ('source_manifest.json','recovery.json','selections/fold-0.json','oof_predictions/all.jsonl')
                        if name in archive.namelist()}
    if not (source/'manifest.json').is_file() and 'source_manifest.json' not in archived:
        raise FileNotFoundError(f'Expected {source / "manifest.json"} or {archive_path}')
    manifest = load_json(source/'manifest.json') if (source/'manifest.json').is_file() else json.loads(archived['source_manifest.json'])
    cfg = manifest['config']
    if manifest['purpose'] != 'oof' or cfg['experiment_id'] != 'S2-01' or not cfg['classification'].get('lora'):
        raise ValueError('Expected the original LoRA S2-01 OOF run')
    recovery_identity = json.loads(archived['recovery.json']) if 'recovery.json' in archived else {}
    if recovery_identity and any(recovery_identity[k] != manifest[k] for k in ('run_id','config_hash','data_hash','split_hash','scorer')):
        raise ValueError('Recovery archive belongs to a different run')
    prior_source = load_json(source/'source.json')['sha256'] if (source/'source.json').is_file() else recovery_identity.get('source_hash')
    if manifest['run_id'] != source.name or manifest['config_hash'] != fingerprint(cfg) or prior_source != source_hash():
        raise ValueError('Manifest or original LoRA source hash mismatch')
    dataset = load_dataset(data, labels=True)
    folds = load_json(splits)['folds']
    if dataset_hash(dataset) != manifest['data_hash'] or fingerprint(folds) != manifest['split_hash']:
        raise ValueError('Development data or word folds differ from the original run')
    if any(output.resolve().is_relative_to(p.resolve()) for p in (source, recovery)):
        raise ValueError('Choose a diagnostics directory outside the original and recovered runs')

    fold, = [fold for fold in folds if fold['id'] == 0]
    train, valid = dataset.select(fold['train']), dataset.select(fold['valid'])
    if valid.words != ['kvinna', 'motiv'] or len(valid.rows) != 581:
        raise ValueError('Expected fold 0 to contain 581 rows for kvinna and motiv')
    models = [source/'models', recovery/'models']
    selection_name = 'selection-'+fingerprint(train.words)[:12]+'.json'
    traces = [load_json(root/selection_name) for root in models if (root/selection_name).is_file()]
    paths = [source/'selections/fold-0.json', source/'models/refit-0.json', recovery/'selections/fold-0.json']
    choices = [load_json(path) for path in paths if path.is_file()]+traces
    if not choices and 'selections/fold-0.json' in archived:
        choices.append(json.loads(archived['selections/fold-0.json']))
    if not choices:
        raise FileNotFoundError('Fold 0 selection is missing. Copy selections/fold-0.json from the recovery analysis ZIP.')
    choice = choices[0].get('selected', choices[0].get('choice', choices[0]))
    member, = choice['members']
    if member['spec'] != manifest['models']['xlmr_base'] or choice['weights'] != [1.0]:
        raise ValueError('Selected model differs from the original pinned XLM-R Base')

    threshold = choice['threshold']
    packages = manifest['environment']['packages']
    logits = inner_logits(train, member, cfg['seed'], packages, models)
    report = {'run_id': manifest['run_id'], 'fold': 0, 'threshold': threshold, 'calibration': member['calibration'],
              'diagnostic_environment': environment(), 'scorer': manifest['scorer']}
    if logits is not None:
        probabilities = apply_calibration(logits, member['calibration'])
        inner = score_rows(train.rows, 0, logits, probabilities, probabilities, threshold)
        write_jsonl(output/'inner_scores.jsonl', inner)
        report['inner'] = score_diagnostics(train.rows, inner)
    else:
        traced = next((trace['inner_oof'] for trace in traces
                       if trace.get('selected') == choice and trace.get('inner_oof')), None)
        if traced:
            probabilities = [row['probabilities'][0] for row in ordered(train.rows, traced)]
            inner = score_rows(train.rows, 0, probabilities, probabilities, probabilities, threshold)
            for row in inner: row.pop('raw_logit')
            write_jsonl(output/'inner_calibrated_scores.jsonl', inner)
        report['inner'] = score_diagnostics(train.rows, inner) if traced else {}
        report['inner'].update(raw_available=False, calibrated_exported=traced is not None)
    atomic_json(output/'fold-0-diagnostics.json', report)
    if inner_only:
        return report

    source_weights = None if refit_outer else next((d/'refit-0/0' for d in models
                           if all((d/'refit-0/0'/name).is_file() for name in ('weights.pt','model_manifest.json'))), None)
    if source_weights:
        expected = load_json(source_weights/'model_manifest.json')['packages']
        if expected != environment()['packages']:
            report['outer_blocked'] = {'reason':'original_weight_environment_mismatch', 'expected_packages':expected}
            atomic_json(output/'fold-0-diagnostics.json', report)
            return report
    print('Restoring fold 0 weights' if source_weights else 'Training only the missing fold 0 outer model', flush=True)
    model = CrossEncoder(member['spec'], member['config'], cfg['seed'], restore_dir=source_weights)
    try:
        if source_weights is None:
            model.fit(definition_examples(train, member['config']['balance']), output/'refit-0', member['epochs'], cfg['seed'])
        logits = model.predict(definition_examples(valid.unlabeled()))
    finally:
        model.close()
    probabilities = apply_calibration(logits, member['calibration'])
    outer = score_rows(valid.rows, 0, logits, probabilities, probabilities, threshold)
    write_jsonl(output/'fold-0-scores.jsonl', outer)
    report['outer'] = score_diagnostics(valid.rows, outer)
    report['outer_weights'] = 'restored' if source_weights else 'refit'
    report['replay'] = {'available': False}
    references = (source/'oof_predictions/fold-0.jsonl', recovery/'oof_predictions/fold-0.jsonl')
    for path in references:
        if path.is_file():
            try:
                prior = validate_predictions(valid.rows, read_jsonl(path), 2)
            except ValueError as error:
                print(f'Cannot use {path} for replay verification: {error}', flush=True)
                continue
            changed = sum(a['label'] != b['label'] for a,b in zip(prior, outer))
            report['replay'] = {'available': True, 'compared': len(prior), 'changed': changed, 'reference': str(path)}
            break
    if not report['replay']['available'] and 'oof_predictions/all.jsonl' in archived:
        prior = validate_predictions(valid.rows,[row for row in map(json.loads,archived['oof_predictions/all.jsonl'].splitlines())
                                                 if row['word'] in valid.words],2)
        changed = sum(a['label'] != b['label'] for a,b in zip(prior,outer))
        report['replay'] = {'available':True,'compared':len(prior),'changed':changed,'reference':str(archive_path)}
    report['replay']['verified'] = source_weights is not None and report['replay'].get('changed') == 0
    atomic_json(output/'fold-0-diagnostics.json', report)
    return report


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ('source', 'recovery', 'data', 'splits', 'output'):
        parser.add_argument(name, type=Path)
    parser.add_argument('--inner-only', action='store_true')
    parser.add_argument('--refit-outer', action='store_true')
    result = diagnose(**vars(parser.parse_args()))
    if 'outer' in result:
        print({k: v for k,v in result['outer'].items() if k != 'per_word'}, flush=True)
        print(result['replay'], flush=True)
        if result['outer_weights']=='restored' and not result['replay']['verified']:
            print('Original prediction replay was not verified; inspect the diagnostics before changing the model.',flush=True)
    elif 'outer_blocked' in result:
        print('Original weight environment differs. Inner diagnostics saved. Set REFIT_OUTER=True to rebuild only fold 0.',flush=True)
