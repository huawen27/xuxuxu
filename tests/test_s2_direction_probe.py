import importlib.util
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from semeval_task3.data import Dataset
from semeval_task3.training import make_training_examples


SCRIPT = Path(__file__).resolve().parents[1] / 'scripts/run_s2_direction_probe.py'


class DirectionProbeTests(unittest.TestCase):
    def test_snapshots_keep_schedule_and_score_the_same_unlabeled_rows(self):
        spec = importlib.util.spec_from_file_location('direction_probe', SCRIPT)
        probe = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(probe)
        rows = [dict(word=w, sentence_id=f'{w}{i}', label2=i % 2, text=f'{w} {i}',
                     start=0, end=1, period_label='example') for w in ('a', 'b') for i in range(12)]
        dataset = Dataset(rows, {'a': 'a definition', 'b': 'b definition'})
        train, valid = dataset.select(['a']), dataset.select(['b'])
        config = {'max_epochs': 3, 'effective_batch_size': 4}
        examples = make_training_examples(train, {}, False, 42)
        fits, evaluations = [], []

        class Encoder:
            step = 0

            def __init__(self, spec, config, seed):
                self.config = config

            def fit(self, examples, directory, epochs, seed, *, stop_after_steps, keep_model):
                fits.append((epochs, self.config['max_epochs'], stop_after_steps, keep_model))
                self.step = stop_after_steps
                return {'interrupted_step': self.step}

            def predict(self, examples):
                evaluations.append(tuple(row['left']['sentence_id'] for row in examples))
                if any('label2' in row['left'] for row in examples):
                    raise AssertionError('Diagnostic inference must receive unlabeled rows')
                return [(-1 if self.step == 0 else 1) * (2 * int(row['left']['sentence_id'][1:]) % 4 - 1)
                        for row in examples]

            def close(self):
                pass

        with tempfile.TemporaryDirectory() as temp, patch.object(probe, 'CrossEncoder', Encoder):
            snapshots = probe.probe_split(train, valid, examples, {}, config, 42, 2, Path(temp))
        self.assertEqual(fits, [(3, 3, 2, False), (3, 3, 3, False)])
        self.assertEqual(evaluations, evaluations[:2] * 3)
        self.assertEqual(set(snapshots), {'initial', 'early', 'epoch_1'})
        self.assertEqual([snapshots[k]['step'] for k in snapshots], [0, 2, 3])
        self.assertEqual({row['word'] for row in snapshots['epoch_1']['heldout']}, {'b'})
        initial = probe.summarize(snapshots['initial']['heldout'])
        after = probe.summarize(snapshots['epoch_1']['heldout'])
        self.assertLess(initial['mean_word_raw_ap'], initial['mean_word_reversed_ap'])
        self.assertEqual(after['mean_word_raw_ap'], 1.)
        self.assertLess(initial['calibration']['a'], 0.)
        self.assertGreater(after['calibration']['a'], 0.)
