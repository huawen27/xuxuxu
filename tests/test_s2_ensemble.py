import unittest
import warnings

import numpy as np

from semeval_task3.s2_ensemble import (_prompt_tokens, combine_labels, gguf_chat_prompt,
                                       gguf_scores, top_quantile_labels, validate_gguf_mode)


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

    def test_gguf_prompt_modes(self):
        row = dict(word='kvinna', sentence_id='k-0', text='En kvinna gick hem.',
                   start=3, end=9)
        minimal = gguf_chat_prompt(row, 'vuxen person')
        self.assertIn('Does the sentence use the word in this sense? Answer yes or no.',
                      minimal)
        swedish = gguf_chat_prompt(row, 'vuxen person', lang='sv', answer='ja_nej')
        self.assertIn('Svara bara ja eller nej.', swedish)
        rating = gguf_chat_prompt(row, 'vuxen person', answer='rating')
        self.assertIn('Answer with one digit.', rating)

    def test_gguf_mode_validation(self):
        validate_gguf_mode('en', 'yesno')
        validate_gguf_mode('sv', 'ja_nej')
        with self.assertRaises(ValueError):
            validate_gguf_mode('sv', 'yesno')
        with self.assertRaises(ValueError):
            validate_gguf_mode('en', 'ja_nej')
        with self.assertRaises(ValueError):
            gguf_scores('missing.gguf', [], {}, limit=0)

    def test_prompt_truncation_preserves_assistant_turn(self):
        class FakeLlama:
            def tokenize(self, data, add_bos=False, special=False):
                return [90, 91, 92] if data.startswith(b'<|im_end|>') else list(range(600))

        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter('always')
            tokens = _prompt_tokens(FakeLlama(), 'prompt', 512)
        self.assertEqual(len(tokens), 512)
        self.assertEqual(tokens[-3:], [90, 91, 92])
        self.assertTrue(caught)

        with warnings.catch_warnings(record=True) as caught:
            short = _prompt_tokens(FakeLlama(), 'prompt', 700)
        self.assertEqual(len(short), 600)
        self.assertFalse(caught)


if __name__ == '__main__':
    unittest.main()
