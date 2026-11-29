import importlib.util
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from semeval_task3 import training
from semeval_task3.evaluation import ReferenceScorer


ROOT = Path(__file__).resolve().parents[1]


class ModelNotebookTests(unittest.TestCase):
    @unittest.skipUnless(importlib.util.find_spec('torch'), 'NLI logit checks require PyTorch')
    def test_nli_preserves_native_head_and_combines_non_entailment_logits(self):
        import torch
        from unittest.mock import Mock

        native = Mock()
        native.config = SimpleNamespace(num_labels=3, id2label={0: 'CONTRADICTION', 1: 'ENTAILMENT', 2: 'NEUTRAL'})
        native.get_input_embeddings.return_value = SimpleNamespace(weight=torch.zeros(4, 2))
        native.return_value.logits = torch.tensor([[1., 3., 2.], [5., 2., -1.]], requires_grad=True)
        loader = Mock(return_value=native)
        tokenizer = Mock()
        tokenizer.__len__ = Mock(return_value=4)
        transformers = SimpleNamespace(AutoTokenizer=SimpleNamespace(from_pretrained=Mock(return_value=tokenizer)),
                                       AutoModelForSequenceClassification=SimpleNamespace(from_pretrained=loader))
        with patch.dict('sys.modules', {'transformers': transformers}), \
                patch.object(training, 'require_colab_gpu', return_value={'vram_gb': 15}), \
                patch.object(training, 'seed_all'):
            encoder = training.CrossEncoder({'name': 'test/nli', 'revision': 'revision', 'nli': True},
                                            {'amp_precision': 'fp16'})
        self.assertNotIn('num_labels', loader.call_args.kwargs)
        self.assertEqual(encoder.dtype, torch.float16)
        scores = encoder._match_logits(native.return_value.logits)
        expected = torch.softmax(native.return_value.logits, dim=-1)[:, 1]
        torch.testing.assert_close(scores.sigmoid(), expected)
        scores.sum().backward()
        self.assertTrue(torch.isfinite(native.return_value.logits.grad).all())
        self.assertEqual(tuple(scores.shape), (2,))

    def test_five_fold_resume_runs_each_holdout_once(self):
        from semeval_task3.artifacts import write_jsonl
        from semeval_task3.data import Dataset
        from semeval_task3.runtime import load_json
        from semeval_task3.splits import make_folds

        path = ROOT/'scripts/run_s2_lora_model.py'
        spec = importlib.util.spec_from_file_location('run_s2_lora_model_test', path)
        runner = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(runner)
        words = list('abcdefghij')
        rows = [dict(word=w, sentence_id=f'{w}{label}', label2=label, text=w, start=0, end=1)
                for w in words for label in (0, 1)]
        ds = Dataset(rows, {w: 'definition' for w in words})
        calls = []

        class Selector:
            def __init__(self, models, config, directory, seed, scorer):
                self.directory = directory

            def select(self, train, folds):
                assert all(set(f['train'] + f['valid']) == set(train.words) for f in folds)
                return {'threshold': 0.5, 'alternatives': {'calibrated': {'threshold': 0.5}}}

            def predict(self, train, valid, choice, fold):
                assert not (set(train.words) & set(valid.words))
                assert all('label2' not in row for row in valid.rows)
                calls.append(fold)
                scored = []
                for row in valid.rows:
                    label = int(row['sentence_id'][-1])
                    score = 0.75 if label else 0.25
                    scored.append(dict(word=row['word'], sentence_id=row['sentence_id'], label=label,
                                       fold=fold, raw_logit=float(label), calibrated_probability=score,
                                       decision_score=score))
                write_jsonl(self.directory.parent/'continuous_scores'/'calibrated'/f'fold-{fold}.jsonl', scored)
                return scored

        with tempfile.TemporaryDirectory() as temp, patch.object(runner, 'ClassifierSelector', Selector):
            output = Path(temp)
            settings = {'config': {'lora': True}, 'model': {}, 'seed': 42}
            folds = make_folds(words)
            scorer = ReferenceScorer()
            archive = runner.run_folds(ds, folds, settings, output, scorer)
            self.assertEqual(runner.run_folds(ds, folds, settings, output, scorer), archive)
            self.assertEqual(calls, list(range(5)))
            self.assertEqual(load_json(output/'summary.json')['metrics']['samples'], 20)
            self.assertEqual(load_json(output/'summary.json')['metrics']['mean_word_f1'], 1.)
            self.assertTrue(archive.is_file())
