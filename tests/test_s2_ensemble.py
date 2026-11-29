import unittest

import numpy as np

from semeval_task3.s2_ensemble import combine_labels, top_quantile_labels


def rows(count=20):
    return [dict(word=word, sentence_id=f'{word}-{i}', text='x', start=0, end=1)
            for word in ('a', 'b') for i in range(count)]


class EnsembleTests(unittest.TestCase):
    def test_top_quantile_is_per_word(self):
        items = rows()
        scores = np.r_[np.arange(20), np.arange(20) + 100]
        predictions = top_quantile_labels(items, scores, 0.5)
        self.assertEqual(sum(row['label'] for row in predictions[:20]), 10)
        self.assertEqual(sum(row['label'] for row in predictions[20:]), 10)

    def test_combine_is_per_word(self):
        items = rows()
        instruct = np.r_[np.arange(20), np.arange(20) + 100]
        synthetic = np.r_[np.arange(20)[::-1], np.arange(20)[::-1] + 100]
        predictions = combine_labels(items, instruct, synthetic, 0.7, 0.5)
        self.assertEqual(sum(row['label'] for row in predictions[:20]), 10)
        self.assertEqual(sum(row['label'] for row in predictions[20:]), 10)


if __name__ == '__main__':
    unittest.main()
