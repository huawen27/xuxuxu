import json
import unittest
import warnings
from pathlib import Path

from semeval_task3.evaluation import OfficialScorer
from semeval_task3.official_adapter import score
from semeval_task3.s2_metrics import score_diagnostics

ROOT = Path(__file__).resolve().parents[1]
ADAPTER = ROOT / 'src' / 'semeval_task3' / 'official_adapter.py'
PACKAGE = ROOT / 'third_party' / 'semeval2027_task3_official' / 'official_package.pkg'
ALIGNMENT = ROOT / 'configs' / 'official_alignment.json'


def load(name):
    return [json.loads(line) for line in (ROOT / 'dev' / 'SV' / name).read_text(encoding='utf-8').splitlines()
            if line.strip()]


def dev_rows():
    one = {(r['word'], r['sentence_id']): r for r in load('subtask1.jsonl')}
    two = {(r['word'], r['sentence_id']): r for r in load('subtask2.jsonl')}
    rows = []
    for usage in load('usages.jsonl'):
        usage_key = (usage['word'], usage['sentence_id'])
        rows.append(dict(word=usage['word'], sentence_id=usage['sentence_id'],
                         period_label=usage['period_label'],
                         label1=one[usage_key]['label'], label2=two[usage_key]['label']))
    return rows


def predictions(rows, first, second):
    return ([dict(word=r['word'], sentence_id=r['sentence_id'], label=first(r)) for r in rows],
            [dict(word=r['word'], sentence_id=r['sentence_id'], label=second(r)) for r in rows])


class OfficialMetricTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.rows = dev_rows()

    def test_oracle_matches_official_cli(self):
        first, second = predictions(self.rows, lambda r: list(r['label1']), lambda r: r['label2'])
        result = score(self.rows, first, second)
        self.assertAlmostEqual(result['bcubed_f1'], 1.0)
        self.assertAlmostEqual(result['spearman_1b'], 1.0)
        self.assertAlmostEqual(result['mean_word_f1_subtask2'], 1.0)

    def test_constant_predictions_match_official_cli(self):
        with warnings.catch_warnings():
            warnings.simplefilter('ignore')
            first, second = predictions(self.rows, lambda r: [0], lambda r: 1)
            result = score(self.rows, first, second)
            self.assertAlmostEqual(result['bcubed_f1'], 0.7563415432223628)
            self.assertEqual(result['spearman_1b'], 0)
            self.assertAlmostEqual(result['mean_word_f1_subtask2'], 0.23581479994186685)
            first, second = predictions(self.rows, lambda r: [0], lambda r: 0)
            result = score(self.rows, first, second)
            self.assertAlmostEqual(result['mean_word_f1_subtask2'], 0.36125429577178153)

    def test_sense_id_renaming_is_invariant(self):
        renamed = lambda r: [100 + label for label in r['label1']]
        first, second = predictions(self.rows, renamed, lambda r: r['label2'])
        result = score(self.rows, first, second)
        self.assertAlmostEqual(result['bcubed_f1'], 1.0)
        self.assertAlmostEqual(result['spearman_1b'], 1.0)

    def test_adapter_rejects_missing_prediction(self):
        first, second = predictions(self.rows, lambda r: list(r['label1']), lambda r: r['label2'])
        with self.assertRaises(ValueError):
            score(self.rows, first, second[:-1])

    def test_official_scorer_alignment_and_score(self):
        scorer = OfficialScorer(adapter=str(ADAPTER), package=str(PACKAGE),
                                version='official-2027-task3', alignment=str(ALIGNMENT))
        self.assertEqual(scorer.status, 'official/aligned')
        first, second = predictions(self.rows, lambda r: list(r['label1']), lambda r: r['label2'])
        result = scorer.score(self.rows, first, second)
        self.assertEqual(result['scorer_status'], 'official/aligned')
        self.assertAlmostEqual(result['mean_word_f1_subtask2'], 1.0)

    def test_report_uses_official_macro_f1(self):
        rows = [dict(word='w', sentence_id=str(i), label2=int(i < 5), label=1) for i in range(10)]
        scores = [dict(word='w', sentence_id=str(i), fold=0, raw_logit=0., calibrated_probability=1.,
                       decision_score=1., label=1) for i in range(10)]
        report = score_diagnostics(rows, scores)
        self.assertAlmostEqual(report['per_word']['w']['macro_f1'], 2 * 5 / 15 / 2)
        self.assertAlmostEqual(report['mean_word_macro_f1'], 2 * 5 / 15 / 2)


if __name__ == '__main__':
    unittest.main()