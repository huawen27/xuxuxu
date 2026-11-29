import json
import tempfile
import unittest
from pathlib import Path

from semeval_task3.data import load_dataset, audit, target_view, key
from semeval_task3.splits import make_folds, inner_folds, validate_oof

ROOT = Path(__file__).resolve().parents[1]


class DataTests(unittest.TestCase):
    def test_real_data_merge_and_subset(self):
        ds = load_dataset(ROOT / 'dev/SV', labels=True)
        small = load_dataset(ROOT / 'input_data_development')
        report = audit(ds, small)
        self.assertEqual((report['usages'], report['words'], report['periods'], report['multi_label']), (1983, 10, 10, 262))
        self.assertEqual(report['subset_overlap'], 581)
        self.assertEqual(sum(r['label2'] for r in ds.rows), 705)
        self.assertIsInstance(small.rows[0]['start'], int)
        self.assertIn('<t>kvinnor</t>', target_view(ds.rows[0]))

    def test_duplicate_missing_and_invalid_span_stop(self):
        with tempfile.TemporaryDirectory() as td:
            p = Path(td)
            (p/'definitions.jsonl').write_text('{"word":"a","definition":"def"}\n', encoding='utf8')
            row = {'word':'a','sentence_id':'1','text':'a','start':'0','end':'1','period_label':'1'}
            (p/'usages.jsonl').write_text(json.dumps(row)+'\n'+json.dumps(row)+'\n', encoding='utf8')
            with self.assertRaises(ValueError): load_dataset(p)
            row['end'] = 2
            (p/'usages.jsonl').write_text(json.dumps(row)+'\n', encoding='utf8')
            with self.assertRaises(ValueError): load_dataset(p)

    def test_word_groups_and_oof_cannot_leak_or_omit(self):
        ds = load_dataset(ROOT/'dev/SV', labels=True)
        folds = make_folds(ds.words)
        self.assertEqual([len(f['valid']) for f in folds], [2]*5)
        for outer in folds:
            self.assertFalse(set(outer['train']) & set(outer['valid']))
            for inner in inner_folds(outer['train']):
                self.assertFalse(set(inner['train']+inner['valid']) & set(outer['valid']))
        preds = [{'word':r['word'],'sentence_id':r['sentence_id'],'label':[0]} for r in ds.rows]
        validate_oof(ds.rows, preds)
        with self.assertRaises(ValueError): validate_oof(ds.rows, preds[:-1])
        with self.assertRaises(ValueError): validate_oof(ds.rows, preds+[preds[0]])


if __name__ == '__main__': unittest.main()
