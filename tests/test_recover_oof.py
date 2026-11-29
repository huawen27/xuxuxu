import importlib.util
import tempfile
import unittest
from pathlib import Path

from semeval_task3.artifacts import write_jsonl
from semeval_task3.data import Dataset
from semeval_task3.runtime import atomic_json, fingerprint, load_json


spec = importlib.util.spec_from_file_location('recover_oof', Path(__file__).resolve().parents[1] / 'scripts/recover_oof.py')
recovery = importlib.util.module_from_spec(spec)
spec.loader.exec_module(recovery)


class OofRecoveryTests(unittest.TestCase):
    def test_reuses_history_bound_to_original_package_versions(self):
        with tempfile.TemporaryDirectory() as tmp:
            source, output = Path(tmp) / 'original', Path(tmp) / 'recovery'
            directory = output / 'inner' / 'fold'
            original = {'examples': ['same'], 'packages': {'numpy': 'old'}}
            current = {**original, 'packages': {'numpy': 'new'}}
            record = {'identity': fingerprint(original), 'history': {'1': {'logits': [0.2]}}}
            atomic_json(source / 'inner/fold/finished.json', record)
            loader = recovery.recovery_history_loader(source, output, original['packages'])
            self.assertEqual(loader(directory, current), record['history'])
            self.assertEqual(load_json(directory / 'finished.json'), record)

    def test_unverified_record_does_not_block_missing_trial_retraining(self):
        with tempfile.TemporaryDirectory() as tmp:
            source, output = Path(tmp) / 'original', Path(tmp) / 'recovery'
            directory = output / 'inner' / 'fold'
            record = {'identity': fingerprint({'examples': ['different'], 'packages': {}}), 'history': {}}
            atomic_json(source / 'inner/fold/finished.json', record)
            atomic_json(directory / 'finished.json', record)
            loader = recovery.recovery_history_loader(source, output, {})
            self.assertIsNone(loader(directory, {'examples': ['expected'], 'packages': {}}))
            self.assertFalse((directory / 'finished.json').exists())
            self.assertEqual(load_json(source / 'inner/fold/finished.json'), record)
            self.assertEqual(len(list(directory.glob('finished.unverified-*.json'))), 1)

    def test_saved_predictions_skip_training_for_that_fold(self):
        data = Dataset([dict(word=w, sentence_id=w, label2=1) for w in 'ab'], {})
        folds = [dict(id=i, train=[t], valid=[v]) for i, (t, v) in enumerate(('ba', 'ab'))]
        with tempfile.TemporaryDirectory() as tmp:
            source, output = Path(tmp) / 'source', Path(tmp) / 'output'
            write_jsonl(source / 'oof_predictions/fold-0.jsonl', [dict(word='a', sentence_id='a', label=1)])
            write_jsonl(source / 'oof_predictions/fold-1.jsonl', [dict(word='b', sentence_id='wrong', label=1)])
            invalid = (source / 'oof_predictions/fold-1.jsonl').read_bytes()
            calls = []

            def rebuild(fold, train, valid):
                calls.append(fold)
                self.assertNotIn('label2', valid.rows[0])
                return [dict(word='b', sentence_id='b', label=0)]

            predictions = recovery.recover_folds(data, folds, source, output, rebuild)
            self.assertEqual(calls, [1])
            self.assertEqual([p['label'] for p in predictions], [1, 0])
            self.assertEqual((source / 'oof_predictions/fold-1.jsonl').read_bytes(), invalid)
            recovery.recover_folds(data, folds, source, output, rebuild)
            self.assertEqual(calls, [1])
