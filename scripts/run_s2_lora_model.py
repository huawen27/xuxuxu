"""Train one Swedish Subtask 2 LoRA candidate on all five word folds."""

import argparse
from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile

from semeval_task3.artifacts import write_jsonl
from semeval_task3.data import load_dataset, read_jsonl
from semeval_task3.encoding import pin_model
from semeval_task3.experiments import apply_decision
from semeval_task3.pipeline import ClassifierSelector, dataset_hash, get_scorer, source_hash
from semeval_task3.runtime import atomic_json, atomic_write, file_hash, fingerprint, load_json, require_colab_gpu
from semeval_task3.s2_metrics import score_diagnostics
from semeval_task3.splits import check_folds, inner_folds, ordered


MODELS = {
    'minilmv2-nli': {'name': 'MoritzLaurer/multilingual-MiniLMv2-L6-mnli-xnli', 'revision': 'main', 'nli': True},
    'megatron-bert-sv-nli': {'name': 'KBLab/megatron-bert-large-swedish-cased-165-zero-shot', 'revision': 'main', 'nli': True},
    'xlm-roberta-large': {'name': 'FacebookAI/xlm-roberta-large', 'revision': 'main'},
}


def fit_resources(models_dir):
    fits = [load_json(p)['resources'] for p in sorted(models_dir.rglob('finished.json'))]
    return {
        'completed_fits': len(fits),
        'total_fit_seconds': sum(v['fit_seconds'] for v in fits),
        'peak_allocated_bytes': max((v['peak_allocated_bytes'] for v in fits), default=0),
        'checkpoint_peak_bytes': max((v['checkpoint_peak_bytes'] for v in fits), default=0),
        'saved_adapter_weights_bytes': sum(v['weights_bytes'] for v in fits),
    }


def run_folds(dataset, folds, settings, output, scorer):
    fold_results, combined = {}, []
    for fold in folds:
        index = fold['id']
        train, valid = dataset.select(fold['train']), dataset.select(fold['valid'])
        directory = output/f'fold-{index}'
        done = directory/'result.json'
        if done.is_file():
            print(f'Fold {index} already complete', flush=True)
            result = load_json(done)
        else:
            print(f'Fold {index} of {len(folds)}: held-out words {valid.words}', flush=True)
            selector = ClassifierSelector([settings['model']], settings['config'], directory/'models',
                                          seed=settings['seed'], scorer=scorer)
            choice = selector.select(train, inner_folds(train.words))
            selector.predict(train, valid.unlabeled(), choice, index)
            result = {'heldout_words': valid.words, 'selection': choice}
        scores = ordered(valid.rows, read_jsonl(directory/'continuous_scores/calibrated'/f'fold-{index}.jsonl'))
        expected = apply_decision(result['selection'], valid.rows,
                                  [r['decision_score'] for r in scores])
        if any(r['fold'] != index or r['label'] != int(label)
               for r, label in zip(scores, expected)):
            raise ValueError(f'Invalid saved predictions or decision policy for fold {index}')
        result['metrics'] = score_diagnostics(valid.rows, scores)
        if not done.is_file():
            atomic_json(done, result)
            print(f"Fold {index} mean word F1 = {result['metrics']['mean_word_f1']:.4f}", flush=True)
        fold_results[str(index)] = result
        combined.extend(scores)

    scores = ordered(dataset.rows, combined)
    metrics = score_diagnostics(dataset.rows, scores)
    official = scorer.score(dataset.rows, None, [
        dict(word=r['word'], sentence_id=r['sentence_id'], label=r['label']) for r in scores])
    resources = [fit_resources(output/f"fold-{f['id']}"/'models') for f in folds]
    summary = {'protocol': settings, 'scorer': {'status': scorer.status, 'version': scorer.version},
               'metrics': metrics, 'official_metrics': official, 'folds': fold_results, 'resources': {
                   'completed_fits': sum(r['completed_fits'] for r in resources),
                   'total_fit_seconds': sum(r['total_fit_seconds'] for r in resources),
                   'peak_allocated_bytes': max(r['peak_allocated_bytes'] for r in resources),
                   'checkpoint_peak_bytes': max(r['checkpoint_peak_bytes'] for r in resources),
                   'saved_adapter_weights_bytes': sum(r['saved_adapter_weights_bytes'] for r in resources),
                   'by_fold': dict(zip(fold_results, resources, strict=True)),
               }}
    atomic_json(output/'summary.json', summary)
    write_jsonl(output/'oof_scores.jsonl', scores)
    name = settings.get('candidate', 'sv-subtask2')
    if settings.get('variant'):
        name += '-' + settings['variant']
    archive = output/f'{name}-analysis.zip'

    def bundle(handle):
        files = [output/'summary.json', output/'oof_scores.jsonl', *sorted(output.glob('fold-*/result.json')),
                 *sorted(output.glob('fold-*/models/selection-*.json'))]
        with ZipFile(handle, 'w', ZIP_DEFLATED) as zip_file:
            for path in files:
                zip_file.write(path, path.relative_to(output).as_posix())

    atomic_write(archive, bundle)
    print(f"All folds complete. Mean word F1 = {metrics['mean_word_f1']:.4f}\n{archive}", flush=True)
    return archive


def run(project, output, candidate, seed, epochs, learning_rates, ema_decay=None, llrd_decay=None, baseline_lock=None):
    if ema_decay is not None and llrd_decay is not None:
        raise ValueError('Select either EMA or LLRD')
    if ema_decay is not None and not 0 < ema_decay < 1:
        raise ValueError('EMA decay must be between 0 and 1 (exclusive)')
    if llrd_decay is not None and not 0 < llrd_decay <= 1:
        raise ValueError('LLRD decay must be greater than 0 and at most 1')
    variant = 'ema' if ema_decay is not None else 'llrd' if llrd_decay is not None else None
    if variant and candidate != 'xlm-roberta-large':
        raise ValueError('EMA and LLRD notebooks are configured for XLM-RoBERTa Large')
    env = require_colab_gpu()
    dataset = load_dataset(project/'dev/SV', labels=True)
    split = load_json(project/'splits/SV/word_folds.json')
    folds = split['folds']
    check_folds(dataset.words, folds)
    if [f['id'] for f in folds] != list(range(5)) or split['words'] != dataset.words:
        raise ValueError('Expected the five fixed Swedish word folds')
    if epochs < 1 or not learning_rates or any(not 0 < lr < 1 for lr in learning_rates):
        raise ValueError('Epochs and learning rates must be positive')

    lock_path = output/'model_lock.json'
    if lock_path.is_file():
        lock = load_json(lock_path)
    elif baseline_lock is not None and baseline_lock.is_file():
        lock = load_json(baseline_lock)
    else:
        lock = {}
    model = pin_model(MODELS[candidate], lock)
    full_config = load_json(project/'configs/sv.yaml')
    scorer_config = full_config.get('official_scorer')
    scorer = get_scorer(full_config)
    config = full_config['classification']
    config.update(lora=True, loss='bce', amp_precision='fp16', retry_amp_overflow=True,
                  verify_classifier_grad=True, record_fit_resources=True,
                  definition_prefix='Det markerade ordet används i betydelsen: ',
                  learning_rates=learning_rates, max_epochs=epochs, early_stopping_patience=epochs,
                  balancing=['none'], score_followup=True, decision_rule='calibrated', threshold_grid=None)
    settings = {'candidate': candidate, 'model': model, 'seed': seed, 'config': config,
                'official_scorer': scorer_config,
                'scorer': {'status': scorer.status, 'version': scorer.version},
                'data_hash': dataset_hash(dataset), 'split_hash': fingerprint(folds),
                'source_hash': source_hash(), 'runner_hash': file_hash(__file__),
                'packages': env['packages'], 'gpu': env['gpu']}
    if variant:
        settings['variant'] = variant
        config[f'{variant}_decay'] = ema_decay if variant == 'ema' else llrd_decay
    path = output/'protocol.json'
    if path.is_file() and load_json(path) != settings:
        raise ValueError('Saved experiment settings differ. Restore the original settings or choose a different RUN_NAME.')
    atomic_json(lock_path, lock)
    atomic_json(path, settings)
    print(f'{candidate}: {len(dataset.rows)} rows across {len(folds)} folds, GPU {env["gpu"]}, outputs {output}', flush=True)
    return run_folds(dataset, folds, settings, output, scorer)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--project', required=True, type=Path)
    parser.add_argument('--output', required=True, type=Path)
    parser.add_argument('--candidate', required=True, choices=MODELS)
    parser.add_argument('--seed', type=int, default=42)
    parser.add_argument('--epochs', type=int, default=4)
    parser.add_argument('--learning-rates', nargs='+', type=float, default=[2e-5, 1e-4])
    variants = parser.add_mutually_exclusive_group()
    variants.add_argument('--ema-decay', type=float)
    variants.add_argument('--llrd-decay', type=float)
    parser.add_argument('--baseline-lock', type=Path)
    run(**vars(parser.parse_args()))


if __name__ == '__main__':
    main()
