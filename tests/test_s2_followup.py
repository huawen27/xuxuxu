import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import numpy as np

from semeval_task3.data import Dataset, read_jsonl
from semeval_task3.experiments import choose_threshold
from semeval_task3.runtime import atomic_json, fingerprint
from semeval_task3.training import definition_examples


class FollowupTests(unittest.TestCase):
    def test_word_diagnostics_detect_reversed_ranking_and_align_rows(self):
        from semeval_task3.s2_metrics import score_diagnostics, score_rows

        rows = [dict(word='a', sentence_id=str(i), label2=gold)
                for i, gold in enumerate([0, 1, 1, 0])]
        scores = score_rows(rows, 0, [-2, 2, 1, -1], [.9, .1, .2, .8], [.9, .1, .2, .8], .5)
        report = score_diagnostics(rows, list(reversed(scores)))
        word = report['per_word']['a']
        self.assertEqual(word['raw_ap'], 1)
        self.assertAlmostEqual(word['calibrated_ap'], (1/3 + 2/4)/2)
        self.assertEqual((word['tp'], word['fp'], word['fn'], word['tn']), (0, 2, 2, 0))
        self.assertEqual(word['raw_by_gold']['1']['min'], 1)
        with self.assertRaises(ValueError):
            score_diagnostics(rows, scores[:-1])

    def test_raw_threshold_uses_midpoints_and_higher_cutoff_on_tie(self):
        rows = [dict(word='a', sentence_id=str(i), label2=gold)
                for i, gold in enumerate([1, 0, 0, 1])]
        # At 3.5 and below the minimum the positive F1 is 2/3.
        self.assertEqual(choose_threshold(rows, [4, 3, 2, 1], None), (3.5, 2/3))
        self.assertEqual(choose_threshold(rows, [4, 4, 2, 1], None), (1.0, 2/3))

    def test_within_word_class_balance_preserves_total_weight(self):
        rows = [dict(word=word, label2=label) for word, label in
                [('a', 0), ('a', 0), ('a', 0), ('a', 1), ('b', 1), ('b', 1)]]
        dataset = Dataset(rows, {'a': 'a', 'b': 'b'})
        weights = [e['weight'] for e in definition_examples(dataset, 'word_class')]
        self.assertEqual(weights, [2/3, 2/3, 2/3, 2, 1, 1])

    def test_selector_compares_both_thresholds_on_the_same_inner_scores(self):
        from semeval_task3.pipeline import ClassifierSelector

        rows = [dict(word=w, sentence_id=str(g), label2=g) for w in 'abcd' for g in (0, 1)]
        data = Dataset(rows, {w: w for w in 'abcd'})
        folds = [dict(train=list('abcd'.replace(w, '')), valid=[w]) for w in 'abcd']
        history = {'1': {'logits': [-2, 2]}}

        def finished(directory, identity):
            atomic_json(directory/'finished.json', {'identity': fingerprint(identity), 'history': history})
            return history

        with TemporaryDirectory() as directory, patch('semeval_task3.pipeline.completed_history', side_effect=finished):
            config = {'learning_rates': [1e-5], 'balancing': ['none'], 'threshold_grid': [.5],
                      'score_followup': True, 'decision_rule': 'raw'}
            selector = ClassifierSelector([{'name': 'example'}], config, Path(directory))
            choice = selector.select(data, folds)
            self.assertEqual(choice['threshold'], 0)
            self.assertEqual(choice['alternatives']['raw'], {'threshold': 0, 'inner_score': 1})
            self.assertEqual(choice['alternatives']['calibrated'], {'threshold': .5, 'inner_score': 1})

    def test_outer_prediction_exports_two_decisions_from_one_inference(self):
        from semeval_task3.pipeline import ClassifierSelector

        train = Dataset([dict(word='a', sentence_id='0', label2=1)], {'a':'A'})
        valid = Dataset([dict(word='b', sentence_id=str(i)) for i in (0,1)], {'b':'B'})

        class ExampleEncoder:
            predictions = 0

            def __init__(self, spec, config, seed):
                pass

            def fit(self, examples, directory, epochs, seed):
                pass

            def predict(self, examples):
                ExampleEncoder.predictions += 1
                return np.array([-2., 2.])

            def close(self):
                pass

        choice = {'members':[{'spec':{},'config':{'balance':'none'},'epochs':1,'calibration':{'a':-1.,'b':0.}}],
                  'weights':[1.],'decision_rule':'raw','threshold':0.,
                  'alternatives':{'raw':{'threshold':0.},'calibrated':{'threshold':.5}}}
        with TemporaryDirectory() as directory, patch('semeval_task3.pipeline.CrossEncoder', ExampleEncoder):
            base = Path(directory)
            selector = ClassifierSelector([{}],{'score_followup':True,'decision_rule':'raw'},base/'models')
            predictions = selector.predict(train, valid, choice, 0)
            raw = read_jsonl(base/'continuous_scores/raw/fold-0.jsonl')
            calibrated = read_jsonl(base/'continuous_scores/calibrated/fold-0.jsonl')
            self.assertEqual(ExampleEncoder.predictions,1)
            self.assertEqual([r['label'] for r in predictions],[r['label'] for r in raw])
            self.assertEqual([r['label'] for r in calibrated],[1,0])


if __name__ == '__main__':
    unittest.main()
