import unittest
from types import SimpleNamespace

import numpy as np

from semeval_task3.experiments import induce


def block_matrix(n=6, within=1.0, across=0.0):
    matrix = np.full((n, n), across)
    half = n // 2
    matrix[:half, :half] = within
    matrix[half:, half:] = within
    np.fill_diagonal(matrix, 1.0)
    return matrix


class InductionModeTests(unittest.TestCase):
    def dataset(self, words):
        rows = [dict(word=word, sentence_id=f'{word}-{index}')
                for word in words for index in range(6)]
        return SimpleNamespace(rows=rows, words=words)

    def test_absolute_threshold_does_not_adapt_to_word_scale(self):
        ds = self.dataset(['a', 'b'])
        matrices = {'a': block_matrix(within=0.9, across=0.8),
                    'b': block_matrix(within=0.4, across=0.3)}
        predictions = induce(ds, matrices, {'threshold': 0.15, 'mode': 'absolute'})
        clusters = {word: len({tuple(row['label']) for row in predictions if row['word'] == word})
                    for word in ('a', 'b')}
        self.assertEqual(clusters['a'], 2)
        self.assertEqual(clusters['b'], 6)

    def test_min_clusters_splits_single_cluster(self):
        from semeval_task3.induction import cluster
        matrix = block_matrix(within=0.9, across=0.8)
        merged = {tuple(labels) for labels in cluster(matrix, 0.5)}
        forced = {tuple(labels) for labels in cluster(matrix, 0.5, min_clusters=2)}
        self.assertEqual(len(merged), 1)
        self.assertEqual(len(forced), 2)
        for method in ('complete', 'single'):
            forced = {tuple(labels) for labels in cluster(matrix, 0.5, method=method,
                                                          min_clusters=2)}
            self.assertEqual(len(forced), 2, method)

    def test_stability_recovers_three_blocks(self):
        from semeval_task3.induction import _stability_groups
        matrix = np.full((9, 9), 0.05)
        for start in (0, 3, 6):
            matrix[start:start + 3, start:start + 3] = 0.9
        self.assertEqual(len(_stability_groups(matrix)), 3)

    def test_complete_and_single_linkage_recover_blocks(self):
        from semeval_task3.induction import cluster
        matrix = np.full((9, 9), 0.05)
        for start in (0, 3, 6):
            matrix[start:start + 3, start:start + 3] = 0.9
        for method in ('complete', 'single'):
            groups = {tuple(labels) for labels in cluster(matrix, 0.15, method=method)}
            self.assertEqual(len(groups), 3, method)

    def test_kclusters_controls_cluster_count(self):
        from semeval_task3.induction import cluster
        matrix = np.full((9, 9), 0.05)
        for start in (0, 3, 6):
            matrix[start:start + 3, start:start + 3] = 0.9
        count = lambda k: len({tuple(labels) for labels in cluster(matrix, None, method='kclusters', k=k)})
        self.assertEqual(count(3), 3)
        self.assertLessEqual(count(2), 2)

    def test_relative_overlap_only_adds_near_ties(self):
        from semeval_task3.induction import cluster
        matrix = block_matrix(within=0.9, across=0.8)
        near = cluster(matrix, 0.15, overlap={'mode': 'relative', 'margin': 0.25})
        strict = cluster(matrix, 0.15, overlap={'mode': 'relative', 'margin': 0.05})
        self.assertTrue(all(len(labels) >= 2 for labels in near))
        self.assertTrue(all(len(labels) == 1 for labels in strict))
        absolute = cluster(matrix, 0.15, overlap=0.75)
        self.assertTrue(all(len(labels) >= 2 for labels in absolute))

    def test_silhouette_chooses_cluster_count(self):
        ds = self.dataset(['a', 'b'])
        matrices = {'a': block_matrix(within=0.9, across=0.1),
                    'b': block_matrix(within=0.9, across=0.1)}
        predictions = induce(ds, matrices, {'threshold': None, 'mode': 'silhouette',
                                            'method': 'silhouette'})
        clusters = {word: len({tuple(row['label']) for row in predictions if row['word'] == word})
                    for word in ('a', 'b')}
        self.assertEqual(clusters['a'], 2)
        self.assertEqual(clusters['b'], 2)

    def test_silhouette_recovers_three_blocks(self):
        from semeval_task3.induction import _silhouette_groups
        matrix = np.full((9, 9), 0.05)
        for start in (0, 3, 6):
            matrix[start:start + 3, start:start + 3] = 0.9
        self.assertEqual(len(_silhouette_groups(matrix)), 3)

    def test_quantile_threshold_adapts_per_word(self):
        ds = self.dataset(['a', 'b'])
        matrices = {'a': block_matrix(within=0.9, across=0.8),
                    'b': block_matrix(within=0.4, across=0.3)}
        predictions = induce(ds, matrices, {'quantile': 0.2, 'mode': 'quantile_distance',
                                            'threshold': None})
        clusters = {word: len({tuple(row['label']) for row in predictions if row['word'] == word})
                    for word in ('a', 'b')}
        self.assertEqual(clusters['a'], 2)
        self.assertEqual(clusters['b'], 2)


if __name__ == '__main__':
    unittest.main()