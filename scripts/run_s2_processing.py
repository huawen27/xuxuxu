"""Audit and ablate per-word imbalance handling; new-word validation is primary."""
import argparse
import csv
import io
from collections import Counter
from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile

from semeval_task3.artifacts import write_jsonl
from semeval_task3.data import key, load_dataset, read_jsonl
from semeval_task3.encoding import pin_model
from semeval_task3.experiments import apply_decision
from semeval_task3.pipeline import ClassifierSelector, dataset_hash, get_scorer, source_hash
from semeval_task3.runtime import atomic_json, atomic_write, file_hash, fingerprint, load_json, require_colab_gpu
from semeval_task3.s2_metrics import score_diagnostics
from semeval_task3.splits import (check_folds, fold_datasets, inner_folds, ordered,
                                 stratified_sample_folds)
from semeval_task3.training import definition_examples


MODELS = {
    'xlm-roberta-large': {'name': 'FacebookAI/xlm-roberta-large',
                          'revision': 'c23d21b0620b635a76227c604d44e43a9f0ee389'},
}
ARMS = {
    'A': dict(balancing=['none'], definition_first=False, target_dropout=0.),
    'B': dict(balancing=['word_class_sqrt'], definition_first=True, target_dropout=0.),
    'C': dict(balancing=['word_class_sqrt'], definition_first=True, target_dropout=.3),
    'D': dict(balancing=['word_class_sqrt'], definition_first=True, target_dropout=.3,
              loss='pairwise', pairwise_weight=.5),
}


def make_outer_folds(dataset, project, protocol):
    if protocol == 'word_label':
        return stratified_sample_folds(dataset.rows, n=5, seed=42)
    if protocol != 'word_grouped':
        raise ValueError('Unknown evaluation protocol')
    folds = load_json(project/'splits/SV/word_folds.json')['folds']
    check_folds(dataset.words, folds)
    return folds


def inner_parts(train, settings):
    if settings['protocol'] == 'word_label':
        return stratified_sample_folds(train.rows, n=settings['inner_folds'], seed=42)
    return inner_folds(train.words, n=settings['inner_folds'])


def minority_requests(train):
    """Only training rows enter rewrite requests; generated data still needs review."""
    counts = Counter((r['word'], r['label2']) for r in train.rows)
    return [dict(word=r['word'], label=r['label2'], source_key=list(key(r)),
                 text=r['text'], start=r['start'], end=r['end'], definition=train.definitions[r['word']],
                 bucket_count=counts[r['word'], r['label2']], requested_rewrites=2,
                 instruction='Rewrite the Swedish context twice. Preserve the marked target surface form, '
                             'its precise sense and the binary relationship to the definition. Change only '
                             'nonessential surrounding wording. Return text, target form, start and end. '
                             'Human sense and span review is required before training.')
            for r in train.rows if counts[r['word'], r['label2']] < 20]


def audit(dataset, project, output):
    weights = definition_examples(dataset, 'word_class_sqrt')
    per_word = {}
    for word in dataset.words:
        examples = [e for e in weights if e['word'] == word]
        positive = sum(e['target'] for e in examples)
        per_word[word] = dict(n=len(examples), positive=positive, negative=len(examples)-positive,
                              positive_ratio=positive/len(examples),
                              weight_by_label={str(e['target']): e['weight'] for e in examples})
    sample = load_dataset(project/'input_data_development') if (project/'input_data_development').is_dir() else None
    contexts = Counter((r['word'], r['text'], r['start'], r['end']) for r in dataset.rows)
    report = dict(samples=len(dataset.rows), words=dataset.words, positives=sum(r['label2'] for r in dataset.rows),
                  per_word=per_word, primary_protocol='word_grouped', threshold_policy='inner_oof_global',
                  duplicate_context_groups=sum(n > 1 for n in contexts.values()),
                  sample_duplicate_policy='same_fold_same_bucket_swaps',
                  official_data_description='40 Swedish target words plus 10 development words',
                  official_source='https://www.changeiskey.org/event/2027-semeval/',
                  sample_input=None if sample is None else dict(words=sample.words, n=len(sample.rows),
                      overlap=len(set(map(key, sample.rows)) & set(map(key, dataset.rows)))),
                  known_span_limit='Five skär spans are known to point to other text. Original offsets retained.')
    atomic_json(output/'data_audit.json', report)
    for protocol in ('word_grouped', 'word_label'):
        folds = make_outer_folds(dataset, project, protocol)
        parts = []
        for fold in folds:
            train, valid = fold_datasets(dataset, fold)
            settings = dict(protocol=protocol, inner_folds=4)
            for part in inner_parts(train, settings):
                fold_datasets(train, part)
            counts = Counter((r['word'], r['label2']) for r in valid.rows)
            parts.append(dict(id=fold['id'], train_n=len(train.rows), valid_n=len(valid.rows),
                              train_words=train.words, valid_words=valid.words,
                              valid_word_label_counts=[dict(word=w, label=y, n=n) for (w,y),n in sorted(counts.items())]))
            write_jsonl(output/'augmentation_requests'/protocol/f'fold-{fold["id"]}-refit.jsonl', minority_requests(train))
            for part in inner_parts(train, settings):
                inner_train, _ = fold_datasets(train, part)
                write_jsonl(output/'augmentation_requests'/protocol/f'fold-{fold["id"]}-inner-{part["id"]}.jsonl',
                            minority_requests(inner_train))
        atomic_json(output/f'{protocol}_folds.json', dict(data_hash=dataset_hash(dataset), folds=folds, summary=parts))
    print('word | n | positive | negative | positive_ratio | W(1) | W(0)', flush=True)
    for word, item in per_word.items():
        print(f"{word} | {item['n']} | {item['positive']} | {item['negative']} | "
              f"{item['positive_ratio']:.3f} | {item['weight_by_label'].get('1', 0):.3f} | "
              f"{item['weight_by_label'].get('0', 0):.3f}", flush=True)
    print(output/'data_audit.json', flush=True)
    return report


def diagnostic_csv(metrics):
    stream = io.StringIO(newline='')
    writer = csv.writer(stream)
    writer.writerow(['word', 'n', 'positive_count', 'negative_count', 'positive_ratio', 'precision',
                     'recall', 'f1', 'macro_f1', 'tp', 'fp', 'fn', 'tn', 'error_types'])
    for word, item in metrics['per_word'].items():
        writer.writerow([word, *(item[k] for k in ('n', 'positive_count', 'negative_count', 'positive_ratio',
                         'precision', 'recall', 'f1', 'macro_f1', 'tp', 'fp', 'fn', 'tn')),
                         ';'.join(item['error_types'])])
    return stream.getvalue().encode('utf-8-sig')


def run_folds(dataset, folds, settings, output, report_only=False):
    """Thresholds are fixed from inner OOF before each outer usage is predicted."""
    scorer = get_scorer({'official_scorer': settings.get('official_scorer')})
    combined, results = [], []
    for fold in folds:
        train, valid = fold_datasets(dataset, fold)
        directory = output/f'fold-{fold["id"]}'
        done = directory/'result.json'
        rule = settings['decision_rule']
        score_path = directory/'continuous_scores'/rule/f'fold-{fold["id"]}.jsonl'
        if done.is_file():
            result = load_json(done)
        else:
            if report_only:
                raise ValueError(f'Fold {fold["id"]} incomplete; cannot report complete OOF')
            print(f"{settings['protocol']} arm {settings['arm']} fold {fold['id']}: "
                  f'{len(train.rows)} train / {len(valid.rows)} validation', flush=True)
            selector = ClassifierSelector([settings['model']], settings['config'], directory/'models',
                                          seed=settings['seed'], scorer=scorer)
            choice = selector.select(train, inner_parts(train, settings))
            selector.predict(train, valid.unlabeled(), choice, fold['id'])
            result = dict(fold=fold['id'], selection=choice)
        scores = ordered(valid.rows, read_jsonl(score_path))
        expected = apply_decision(result['selection'], valid.rows,
                                  [r['decision_score'] for r in scores])
        if any(r['fold'] != fold['id'] or r['label'] != int(label)
               for r, label in zip(scores, expected)):
            raise ValueError('Saved fold scores do not match the selected decision policy')
        result['metrics'] = score_diagnostics(valid.rows, scores)
        atomic_json(done, result)
        combined.extend(scores)
        results.append(result)
    scores = ordered(dataset.rows, combined)
    metrics = score_diagnostics(dataset.rows, scores)
    official = scorer.score(dataset.rows, None, [
        dict(word=r['word'], sentence_id=r['sentence_id'], label=r['label']) for r in scores])
    summary = dict(protocol=settings, scorer=dict(status=scorer.status, version=scorer.version),
                   metrics=metrics, official_metrics=official, folds=results,
                   evaluation_scope='unseen_words' if settings['protocol'] == 'word_grouped' else 'seen_words_new_contexts')
    atomic_json(output/'summary.json', summary)
    write_jsonl(output/'oof_scores.jsonl', scores)
    atomic_write(output/'per_word_metrics.csv', lambda handle: handle.write(diagnostic_csv(metrics)))
    for word, item in metrics['per_word'].items():
        print(f"{word}: n={item['n']} pos={item['positive_ratio']:.3f} "
              f"P={item['precision']:.3f} R={item['recall']:.3f} F1={item['f1']:.3f} "
              f"FP={item['fp']} FN={item['fn']} {';'.join(item['error_types'])}", flush=True)
    archive = output/'sv-processing-analysis.zip'
    def bundle(handle):
        with ZipFile(handle, 'w', ZIP_DEFLATED) as zip_file:
            paths = [output/'summary.json', output/'oof_scores.jsonl', output/'per_word_metrics.csv',
                     *output.glob('protocol.json'), *output.glob('fold-*/result.json'),
                     *output.glob('fold-*/models/selection-*.json'),
                     *output.glob('fold-*/continuous_scores/*/*.jsonl')]
            for path in sorted(paths):
                zip_file.write(path, path.relative_to(output).as_posix())
    atomic_write(archive, bundle)
    print(f"OOF mean word F1={metrics['mean_word_f1']:.4f}; "
          f"official subtask2 macro-F1={official['mean_word_f1_subtask2']}; {archive}", flush=True)
    return archive


def run(project, output, stage='audit', protocol='word_grouped', arm='C', candidate='xlm-roberta-large',
        seed=42, epochs=4, learning_rates=None, decision_rule='calibrated', init_adapter=None):
    dataset = load_dataset(project/'dev/SV', labels=True)
    shared_lock_path = output/'model_lock.json'
    output = output/protocol/arm
    if stage == 'audit':
        return audit(dataset, project, output)
    folds = make_outer_folds(dataset, project, protocol)
    if stage == 'report':
        settings = load_json(output/'protocol.json')
        if settings['data_hash'] != dataset_hash(dataset) or settings['split_hash'] != fingerprint(folds):
            raise ValueError('Report data or fold identity differs from training')
        return run_folds(dataset, folds, settings, output, report_only=True)
    env = require_colab_gpu()
    if epochs < 1 or not learning_rates or any(not 0 < lr < 1 for lr in learning_rates):
        raise ValueError('Positive epochs and learning rates are required')
    lock_path = output/'model_lock.json'
    lock = load_json(shared_lock_path) if shared_lock_path.is_file() else {}
    if lock_path.is_file():
        previous_lock = load_json(lock_path)
        if any(k in lock and lock[k] != v for k, v in previous_lock.items()):
            raise ValueError('Model revisions differ from the shared experiment lock')
        lock.update(previous_lock)
    model = pin_model(MODELS[candidate], lock)
    full_config = load_json(project/'configs/sv.yaml')
    scorer_config = full_config.get('official_scorer')
    scorer = get_scorer(full_config)
    config = full_config['classification']
    config.update(ARMS[arm], lora=True, loss=ARMS[arm].get('loss', 'bce'),
                  pairwise_weight=ARMS[arm].get('pairwise_weight', .2),
                  init_adapter=str(init_adapter) if init_adapter else None,
                  amp_precision='fp16', retry_amp_overflow=True,
                  verify_classifier_grad=True, record_fit_resources=True,
                  definition_prefix='Det markerade ordet används i betydelsen: ',
                  learning_rates=learning_rates, max_epochs=epochs, early_stopping_patience=epochs,
                  score_followup=True, decision_rule=decision_rule, threshold_grid=None)
    settings = dict(model=model, candidate=candidate, config=config, seed=seed, arm=arm, protocol=protocol,
                    inner_folds=4, decision_rule=decision_rule, split_seed=42,
                    official_scorer=scorer_config, scorer=dict(status=scorer.status, version=scorer.version),
                    threshold_policy='global_from_inner_oof_only',
                    data_hash=dataset_hash(dataset), split_hash=fingerprint(folds),
                    source_hash=source_hash(), runner_hash=file_hash(__file__), packages=env['packages'])
    if (project/'base_experiment.json').is_file():
        settings['base_experiment'] = load_json(project/'base_experiment.json')
    path = output/'protocol.json'
    if path.is_file() and load_json(path) != settings:
        raise ValueError('Experiment identity changed; use a new output directory')
    atomic_json(lock_path, lock)
    atomic_json(shared_lock_path, lock)
    atomic_json(path, settings)
    return run_folds(dataset, folds, settings, output)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('stage', choices=['audit', 'train', 'report'], nargs='?', default='audit')
    parser.add_argument('--project', type=Path, default=Path(__file__).resolve().parents[1])
    parser.add_argument('--output', type=Path, default=Path('outputs/sv_subtask2_processing'))
    parser.add_argument('--protocol', choices=['word_grouped', 'word_label'], default='word_grouped')
    parser.add_argument('--arm', choices=ARMS, default='C')
    parser.add_argument('--candidate', choices=MODELS, default='xlm-roberta-large')
    parser.add_argument('--seed', type=int, default=42)
    parser.add_argument('--epochs', type=int, default=4)
    parser.add_argument('--learning-rates', type=float, nargs='+', default=[2e-5, 1e-4])
    parser.add_argument('--decision-rule', choices=['raw', 'calibrated'], default='calibrated')
    parser.add_argument('--init-adapter', type=Path)
    run(**vars(parser.parse_args()))


if __name__ == '__main__':
    main()
