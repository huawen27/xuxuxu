import copy
import importlib.util
import math
import tempfile
import unittest
from collections import Counter
from contextlib import nullcontext
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np

from semeval_task3 import encoding, splits, training
from semeval_task3.data import Dataset, key, load_dataset
from semeval_task3.s2_metrics import score_diagnostics, score_rows
from test_learning import CharacterTokenizer


ROOT = Path(__file__).resolve().parents[1]


class ProcessingTests(unittest.TestCase):
    def test_notebook_is_based_on_recorded_xlm_source_and_model_revision(self):
        import json
        from zipfile import ZipFile
        path = ROOT/'scripts/build_s2_processing.py'
        spec = importlib.util.spec_from_file_location('processing_builder_test', path)
        builder = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(builder)
        notebook = builder.make_notebook()
        scope = {}
        config = next(c for c in notebook['cells'] if c.get('metadata', {}).get('tags') == ['experiment_config'])
        source = ''.join(config['source'])
        # Configuration must be inspectable without creating the Colab filesystem.
        exec(source.split('PROJECT =')[0], scope)
        self.assertEqual(scope['CANDIDATE'], 'xlm-roberta-large')
        self.assertEqual(scope['DECISION_RULE'], 'calibrated')
        self.assertEqual(scope['LEARNING_RATES'], [2e-5, 1e-4])
        provenance = notebook['metadata']['base_experiment']
        with ZipFile(ROOT/'结果分析/xlm-roberta-large-analysis.zip') as archive:
            original = json.loads(archive.read('summary.json'))['protocol']
        self.assertEqual(provenance['source_hash'], original['source_hash'])
        self.assertEqual(provenance['model'], original['model'])
        sources = {c['metadata']['source_file']: ''.join(c['source']).split('\n', 1)[1]
                   for c in notebook['cells'] if 'source_file' in c.get('metadata', {})}
        self.assertNotIn('training_variants', sources['src/semeval_task3/training.py'])
        self.assertNotIn('ema_decay', sources['src/semeval_task3/training.py'])
        with ZipFile(ROOT/'dist/semeval_task3_sv_lora_models_v2.zip') as archive:
            original_modules = {name for name in archive.namelist() if name.startswith('src/') and name.endswith('.py')}
            self.assertEqual({name for name in sources if name.startswith('src/')}, original_modules)
            for name in original_modules - set(provenance['modified_modules']):
                self.assertEqual(sources[name], archive.read(name).decode('utf-8'))
        runner = sources['scripts/run_s2_processing.py']
        self.assertIn(original['model']['revision'], runner)

    def test_prediction_never_masks_even_when_training_dropout_is_one(self):
        class Values:
            def float(self): return self
            def cpu(self): return self
            def tolist(self): return [.75]
        class Model:
            def eval(self): pass
            def __call__(self, **batch):
                text = ''.join(map(chr, batch['features'][0]['input_ids']))
                self_test.assertIn('<t>TARGET</t>', text)
                self_test.assertNotIn('[MASK]', text)
                return SimpleNamespace(logits=Values())
        self_test = self
        row = dict(word='w', sentence_id='1', text='left TARGET right', start=5, end=11)
        example = dict(word='w', left=row, right='DEFINITION', target=0)
        encoder = training.CrossEncoder.__new__(training.CrossEncoder)
        encoder.config = dict(target_dropout=1., definition_first=True, max_length=64)
        encoder.tokenizer = CharacterTokenizer()
        encoder.dtype = 'test'
        encoder.model = Model()
        encoder._batch = lambda features: dict(features=features)
        encoder._match_logits = lambda values: values
        fake_torch = SimpleNamespace(inference_mode=nullcontext, autocast=lambda *a, **k: nullcontext(),
                                     cuda=SimpleNamespace(OutOfMemoryError=MemoryError))
        with patch.dict('sys.modules', {'torch': fake_torch}):
            self.assertEqual(encoder.predict([example]).tolist(), [.75])

    def test_sample_inner_fits_with_same_words_have_distinct_cache_identities(self):
        self.assertTrue(hasattr(splits, 'stratified_sample_folds'))
        from semeval_task3.pipeline import ClassifierSelector
        from semeval_task3.runtime import atomic_json, fingerprint
        rows = [dict(word=w, sentence_id=f'{w}-{i}', label2=i % 2, text=f'{w} {i}', start=0, end=1)
                for w in 'ab' for i in range(20)]
        ds = Dataset(rows, {w: 'D' for w in 'ab'})
        directories = []
        def history(directory, identity):
            directories.append(directory)
            result = {'1': {'logits': [2*e['target']-1 for e in identity['validation']]}}
            atomic_json(directory/'finished.json', {'identity': fingerprint(identity), 'history': result})
            return result
        with tempfile.TemporaryDirectory() as temp, patch('semeval_task3.pipeline.completed_history', side_effect=history):
            config = dict(learning_rates=[1e-5], balancing=['word_class_sqrt'], max_epochs=1,
                          score_followup=True, decision_rule='raw', threshold_grid=None)
            selector = ClassifierSelector([{'name': 'test'}], config, Path(temp))
            choice = selector.select(ds, splits.stratified_sample_folds(rows, n=2))
        self.assertEqual(len(set(directories)), 2)
        self.assertEqual(choice['inner_score'], 1.)

    def test_processing_runner_covers_oof_and_resume_without_outer_labels(self):
        path = ROOT/'scripts/run_s2_processing.py'
        self.assertTrue(path.is_file())
        spec = importlib.util.spec_from_file_location('processing_runner_test', path)
        runner = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(runner)
        from semeval_task3.artifacts import write_jsonl
        from semeval_task3.runtime import load_json
        rows = [dict(word=w, sentence_id=f'{w}-{i}', label2=i % 2, text=f'{w} {i}', start=0, end=1)
                for w in 'ab' for i in range(20)]
        ds = Dataset(rows, {w: 'D' for w in 'ab'})
        seen = []
        class Selector:
            def __init__(self, models, config, directory, seed, scorer=None, **kwargs):
                self.directory = directory
                self.scorer = scorer
            def select(self, train, parts):
                for part in parts:
                    a, b = splits.fold_datasets(train, part)
                    self_keys = set(map(key, a.rows+b.rows))
                    assert self_keys == set(map(key, train.rows))
                return dict(threshold=0., alternatives={'raw': {'threshold': 0.}})
            def predict(self, train, valid, choice, fold):
                assert all('label2' not in r for r in valid.rows)
                assert not set(map(key, train.rows)) & set(map(key, valid.rows))
                seen.append(fold)
                logits = [2*int(r['sentence_id'].split('-')[-1]) % 4-1 for r in valid.rows]
                scores = score_rows(valid.rows, fold, logits, [float(x > 0) for x in logits], logits, 0.)
                write_jsonl(self.directory.parent/'continuous_scores/raw'/f'fold-{fold}.jsonl', scores)
        with tempfile.TemporaryDirectory() as temp, patch.object(runner, 'ClassifierSelector', Selector):
            settings = dict(model={}, config={}, seed=42, protocol='word_label', inner_folds=2,
                            decision_rule='raw', arm='C')
            folds = splits.stratified_sample_folds(rows, n=2)
            runner.run_folds(ds, folds, settings, Path(temp))
            runner.run_folds(ds, folds, settings, Path(temp))
            result = load_json(Path(temp)/'summary.json')
            self.assertEqual(seen, [0, 1])
            self.assertEqual(result['metrics']['mean_word_f1'], 1.)
            self.assertEqual(result['metrics']['samples'], 40)
            self.assertTrue((Path(temp)/'per_word_metrics.csv').is_file())

    def test_real_word_label_folds_keep_every_bucket_and_cover_each_row_once(self):
        self.assertTrue(hasattr(splits, 'stratified_sample_folds'))
        ds = load_dataset(ROOT/'dev/SV', labels=True)
        folds = splits.stratified_sample_folds(ds.rows, n=5, seed=42)
        self.assertEqual(folds, splits.stratified_sample_folds(ds.rows, n=5, seed=42))
        seen, buckets = [], []
        for fold in folds:
            tr, va = splits.fold_datasets(ds, fold)
            self.assertFalse(set(map(key, tr.rows)) & set(map(key, va.rows)))
            signature = lambda r: (r['word'], r['text'], r['start'], r['end'])
            self.assertFalse(set(map(signature, tr.rows)) & set(map(signature, va.rows)))
            self.assertEqual(tr.words, ds.words)
            self.assertEqual(va.words, ds.words)
            buckets.append(Counter((r['word'], r['label2']) for r in va.rows))
            seen += list(map(key, va.rows))
            for part in splits.stratified_sample_folds(tr.rows, n=4):
                inner_train, inner_valid = splits.fold_datasets(tr, part)
                self.assertFalse(set(map(key, va.rows)) & set(map(key, inner_train.rows + inner_valid.rows)))
        self.assertEqual(Counter(seen), Counter(map(key, ds.rows)))
        self.assertEqual(len(buckets[0]), 20)
        for bucket in buckets[0]:
            self.assertLessEqual(max(b[bucket] for b in buckets)-min(b[bucket] for b in buckets), 1)

    def test_too_small_bucket_is_rejected(self):
        self.assertTrue(hasattr(splits, 'stratified_sample_folds'))
        rows = [dict(word='w', sentence_id=str(i), label2=int(i == 0)) for i in range(20)]
        with self.assertRaisesRegex(ValueError, 'bucket'):
            splits.stratified_sample_folds(rows, 5)

    def test_duplicate_context_with_conflicting_labels_stays_together_or_fails_explicitly(self):
        rows = [dict(word='w', sentence_id=str(i), label2=i % 2,
                     text='same' if i < 2 else f'unique {i}', start=0, end=1) for i in range(12)]
        ds = Dataset(rows, {'w': 'D'})
        for fold in splits.stratified_sample_folds(rows, n=3):
            train, valid = splits.fold_datasets(ds, fold)
            signature = lambda r: (r['word'], r['text'], r['start'], r['end'])
            self.assertFalse(set(map(signature, train.rows)) & set(map(signature, valid.rows)))
            self.assertEqual(Counter(r['label2'] for r in valid.rows), {0: 2, 1: 2})
        impossible = [dict(r, text='all identical') for r in rows]
        with self.assertRaisesRegex(ValueError, 'duplicate contexts'):
            splits.stratified_sample_folds(impossible, n=3)

    def test_smoothed_weights_use_only_this_training_subset(self):
        ds = Dataset([dict(word='w', label2=y) for y in [1]*9+[0]], {'w': 'D'})
        examples = training.definition_examples(ds, 'word_class_sqrt')
        self.assertAlmostEqual(examples[0]['weight'], math.sqrt(10/18))
        self.assertAlmostEqual(examples[-1]['weight'], math.sqrt(10/2))
        small = Dataset(ds.rows[-2:], ds.definitions)
        self.assertEqual([e['weight'] for e in training.definition_examples(small, 'word_class_sqrt')], [1, 1])

    def test_definition_first_preserves_target_and_pair_budget(self):
        row = dict(text='x'*200+'TARGET'+'y'*200, start=200, end=206)
        tok = CharacterTokenizer()
        features = encoding.pair_inputs(row, 'DEFINITION', tok, max_length=64, definition_first=True)
        self.assertEqual(features['input_ids'][:12], [1]+list(map(ord, 'DEFINITION'))+[2])
        self.assertIn('<t>TARGET</t>', ''.join(map(chr, features['input_ids'])))
        self.assertLessEqual(len(features['input_ids']), 64)
        self.assertEqual({len(v) for v in features.values()}, {len(features['input_ids'])})

    def test_mask_only_changes_annotated_span_without_mutating_original(self):
        self.assertTrue(hasattr(encoding, 'mask_target'))
        row = dict(word='target', sentence_id='id', text='target then target', start=12, end=18)
        original = copy.deepcopy(row)
        masked = encoding.mask_target(row, '[MASK]')
        self.assertEqual(masked['text'], 'target then [MASK]')
        self.assertEqual(masked['text'][masked['start']:masked['end']], '[MASK]')
        self.assertEqual(row, original)
        self.assertIn('<t>[MASK]</t>', encoding.target_window(masked, CharacterTokenizer(), 40))

    def test_dropout_is_reproducible_by_epoch_and_key_and_never_changes_rng(self):
        self.assertTrue(hasattr(training, 'epoch_target_features'))
        examples = [{'left': dict(word='w', sentence_id=str(i))} for i in range(1000)]
        plain, masked = list(range(1000)), list(range(1000, 2000))
        state = np.random.get_state()
        first = training.epoch_target_features(examples, plain, masked, .3, 42, 0)
        self.assertEqual(first, training.epoch_target_features(examples, plain, masked, .3, 42, 0))
        self.assertNotEqual(first, training.epoch_target_features(examples, plain, masked, .3, 42, 1))
        self.assertTrue(250 < sum(v >= 1000 for v in first) < 350)
        self.assertEqual(plain, training.epoch_target_features(examples, plain, masked, 0, 42, 0))
        self.assertEqual(masked, training.epoch_target_features(examples, plain, masked, 1, 42, 0))
        self.assertTrue(np.array_equal(state[1], np.random.get_state()[1]))

    def test_diagnostics_include_prevalence_and_degenerate_prediction(self):
        rows = [dict(word='w', sentence_id=str(i), label2=y) for i, y in enumerate([0, 0, 1])]
        scores = score_rows(rows, 0, [-1]*3, [.1]*3, [.1]*3, .5)
        report = score_diagnostics(rows, scores)['per_word']['w']
        self.assertEqual(report.get('positive_count'), 1)
        self.assertAlmostEqual(report.get('positive_ratio', -1), 1/3)
        self.assertIn('all_negative', report.get('error_types', []))


if __name__ == '__main__':
    unittest.main()
