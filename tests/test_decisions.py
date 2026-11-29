import unittest

import numpy as np

from semeval_task3.decisions import gmm_threshold, otsu_threshold, quantile_threshold
from semeval_task3.evaluation import ReferenceScorer
from semeval_task3.experiments import apply_decision, choose_policy


def rows_for(word, count, positive_from):
    return [dict(word=word, sentence_id=f'{word}-{i}', label2=int(i >= positive_from))
            for i in range(count)]


class DecisionTests(unittest.TestCase):
    def test_quantile_threshold(self):
        self.assertEqual(quantile_threshold([1, 2, 3, 4], 0.5), 3.0)
        self.assertEqual(quantile_threshold([1, 2, 3, 4], 1.0), 1.0)

    def test_otsu_threshold_separates_bimodal_scores(self):
        values = np.r_[np.linspace(0, 0.9, 50), np.linspace(10, 10.9, 50)]
        self.assertAlmostEqual(otsu_threshold(values), (0.9 + 10) / 2)

    def test_gmm_threshold_separates_bimodal_scores(self):
        values = np.r_[np.linspace(0, 0.9, 50), np.linspace(10, 10.9, 50)]
        threshold = gmm_threshold(values)
        self.assertIsNotNone(threshold)
        self.assertTrue(1 < threshold < 10)

    def test_apply_decision_is_per_word(self):
        rows = rows_for('a', 40, 20) + rows_for('b', 40, 20)
        values = np.r_[np.linspace(0, 0.95, 20), np.linspace(1, 1.95, 20),
                       np.linspace(10, 10.95, 20), np.linspace(11, 11.95, 20)]
        labels = apply_decision(dict(rule='quantile', quantile=0.5, fallback=0.0), rows, values)
        self.assertEqual(sum(labels[:40]), 20)
        self.assertEqual(sum(labels[40:]), 20)

    def test_apply_decision_unwraps_selection(self):
        rows = rows_for('a', 4, 2)
        wrapped = {'policy': {'rule': 'global', 'threshold': 0.5}, 'threshold': 0.5, 'members': []}
        self.assertEqual(apply_decision(wrapped, rows, [0.1, 0.2, 0.8, 0.9]), [0, 0, 1, 1])
        self.assertEqual(apply_decision({'threshold': 0.5}, rows, [0.1, 0.2, 0.8, 0.9]), [0, 0, 1, 1])

    def test_apply_decision_keeps_legacy_threshold(self):
        rows = rows_for('a', 4, 2)
        labels = apply_decision(dict(threshold=0.5), rows, [0.1, 0.2, 0.8, 0.9])
        self.assertEqual(labels, [0, 0, 1, 1])

    def test_choose_policy_prefers_per_word_rule(self):
        rows = rows_for('a', 40, 20) + rows_for('b', 40, 20)
        values = np.r_[np.linspace(0, 0.95, 20), np.linspace(1, 1.95, 20),
                       np.linspace(10, 10.95, 20), np.linspace(11, 11.95, 20)]
        policy = choose_policy(rows, values, ReferenceScorer(),
                               names=('global', 'quantile', 'otsu', 'gmm'))
        self.assertIn(policy['rule'], ('quantile', 'otsu', 'gmm'))
        self.assertAlmostEqual(policy['inner_score'], 1.0)


if __name__ == '__main__':
    unittest.main()