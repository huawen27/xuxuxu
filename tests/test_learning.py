import unittest
import importlib.util
import numpy as np
from semeval_task3.data import Dataset
from semeval_task3.encoding import target_window, pair_inputs, lexeme_inputs
from semeval_task3.training import sample_pairs, definition_examples, schedule_steps
from semeval_task3.experiments import nested_oof, choose_threshold


class CharacterTokenizer:
    """No network: each character is a token. Exercises exact truncation boundaries."""
    model_input_names = ['input_ids','attention_mask','token_type_ids']
    def encode(self,text,add_special_tokens=False): return [ord(c) for c in text]
    def num_special_tokens_to_add(self,pair=False): return 3 if pair else 2
    def build_inputs_with_special_tokens(self,a,b=None): return [1]+a+[2]+([] if b is None else b+[2])
    def create_token_type_ids_from_sequences(self,a,b=None): return [0]*(len(a)+2)+([] if b is None else [1]*(len(b)+1))


class LearningTests(unittest.TestCase):
    @unittest.skipUnless(importlib.util.find_spec('transformers') and importlib.util.find_spec('tokenizers'),
                         'Fast-tokenizer regression check requires Transformers and tokenizers')
    def test_generic_fast_pair_keeps_special_tokens_and_segment_lengths_aligned(self):
        from tokenizers import Tokenizer, models, pre_tokenizers, processors
        from transformers import PreTrainedTokenizerFast

        backend = Tokenizer(models.WordLevel(
            {'[UNK]': 0, '[CLS]': 1, '[SEP]': 2, '[PAD]': 3, 'ord': 4, 'mening': 5, 'definition': 6},
            unk_token='[UNK]'))
        backend.pre_tokenizer = pre_tokenizers.Whitespace()
        backend.post_processor = processors.TemplateProcessing(
            single='[CLS] $A [SEP]', pair='[CLS] $A [SEP] $B:1 [SEP]:1',
            special_tokens=[('[CLS]', 1), ('[SEP]', 2)])
        tokenizer = PreTrainedTokenizerFast(tokenizer_object=backend, unk_token='[UNK]',
                                           pad_token='[PAD]', cls_token='[CLS]', sep_token='[SEP]')
        tokenizer.add_special_tokens({'additional_special_tokens': ['<t>', '</t>']})
        row = dict(text='en ord i en mening', start=3, end=6)
        expected = dict(tokenizer('en <t>ord</t> i en mening', 'definition'))
        self.assertEqual(pair_inputs(row, 'definition', tokenizer), expected)
        self.assertEqual(pair_inputs(row, 'definition', tokenizer, definition_first=True),
                         dict(tokenizer('definition', 'en <t>ord</t> i en mening')))
        long_row = dict(text='mening '*100+'ord'+' mening'*100, start=700, end=703)
        for second in ('definition '*100, row):
            for definition_first in (False, True):
                actual = pair_inputs(long_row, second, tokenizer, max_length=32, definition_first=definition_first)
                self.assertLessEqual(len(actual['input_ids']), 32)
                self.assertEqual({len(value) for value in actual.values()}, {len(actual['input_ids'])})
                self.assertEqual(actual['input_ids'][0], tokenizer.cls_token_id)
                self.assertEqual(actual['input_ids'].count(tokenizer.sep_token_id), 2)
                decoded = tokenizer.decode(actual['input_ids'])
                self.assertIn('<t> ord </t>', decoded)
                self.assertIn(1, actual['token_type_ids'])

    def test_selected_epoch_keeps_inner_scheduler_horizon(self):
        self.assertEqual(schedule_steps(32,16,2,{'max_epochs':8}),16)
        self.assertEqual(schedule_steps(32,16,8,{'max_epochs':8}),16)
    def test_target_survives_long_context_and_definition_pair_budget(self):
        row = dict(word='lemma',sentence_id='x',text='a'*300+'TARGET'+'b'*300,start=300,end=306)
        tok = CharacterTokenizer()
        text = target_window(row,tok,30)
        self.assertIn('<t>TARGET</t>',text)
        self.assertLessEqual(len(text),30)
        inputs = pair_inputs(row,'d'*500,tok,64)
        self.assertLessEqual(len(inputs['input_ids']),64)
        self.assertIn('TARGET',''.join(chr(i) for i in inputs['input_ids']))
        with self.assertRaises(ValueError): target_window(row,tok,8)

    def test_lexeme_segment_encoding_keeps_both_markers_and_target(self):
        tok=CharacterTokenizer()
        row=dict(text='L'*500+'XYZ'+'R'*500,start=500,end=503)
        features=lexeme_inputs(row,tok,32)
        content=''.join(chr(i) for i in features['input_ids'][1:-1])
        self.assertIn('<t>XYZ</t>',content)
        self.assertEqual(len(features['input_ids']),32)

    def test_pair_supervision_is_word_local_and_soft(self):
        rows = [dict(word=w,sentence_id=str(i),text='x',start=0,end=1,period_label=str(i%2),label1=l,label2=i%2) for w in ['a','b'] for i,l in enumerate([[1,2],[2,3],[4]])]
        pairs = sample_pairs(rows,max_per_word=20,seed=42)
        self.assertEqual(len(pairs),6)
        self.assertTrue(all(p['left']['word']==p['right']['word'] for p in pairs))
        self.assertIn(1/3,[p['target'] for p in pairs])
        examples = definition_examples(Dataset(rows,{'a':'D','b':'E'}))
        self.assertEqual(len(examples),6)
        self.assertTrue(all(e['weight'] == 1 for e in examples))

    def test_nested_driver_never_supplies_outer_labels_to_selection(self):
        rows = [dict(word=str(i),sentence_id='1',label2=i%2) for i in range(10)]
        ds = Dataset(rows,{})
        calls = []
        def select(train,folds):
            calls.append(set(train.words))
            self.assertEqual(len(train.words),8)
            return {'threshold':.5}
        def predict(train,valid,config,fold):
            self.assertTrue(all('label2' not in r for r in valid.rows))
            self.assertFalse(set(train.words)&set(valid.words))
            return [dict(word=r['word'],sentence_id='1',label=1) for r in valid.rows]
        predictions,selection = nested_oof(ds,select,predict)
        self.assertEqual(len(predictions),10)
        self.assertEqual(len(calls),5)
        self.assertEqual(choose_threshold(rows,[.1,.9]*5,[.2,.5,.8])[0],.2)


if __name__ == '__main__': unittest.main()
