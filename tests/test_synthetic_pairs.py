import random
import unittest

from scripts.prepare_synthetic import examples, locate, word_pairs


def row(word, sense, text, start, end):
    return dict(word=word, sense_id=sense, sentence_id=f'{word}-{sense}', text=text,
                start=start, end=end, pos='NN', year=1900)


class SyntheticPairTests(unittest.TestCase):
    def test_locate_exact_and_inflected(self):
        text = 'They administered the drug.'
        self.assertEqual(locate(text, 'administer'), (5, 15))
        self.assertEqual(locate('The drug was administered.', 'administer'), (13, 23))

    def test_word_pairs_balance_and_targets(self):
        rows = [row('w', 's1', f'First sense {i}', 0, 5) for i in range(4)]
        rows += [row('w', 's2', f'Second sense {i}', 0, 6) for i in range(4)]
        positives, negatives = word_pairs('w', rows, 5, 5, random.Random(0))
        self.assertLessEqual(len(positives), 5)
        self.assertEqual(len(negatives), 5)
        built = examples('w', positives, negatives)
        self.assertEqual(sum(item['target'] for item in built), len(positives))
        self.assertTrue(all(item['left']['text'] and item['right']['text'] for item in built))


if __name__ == '__main__':
    unittest.main()
