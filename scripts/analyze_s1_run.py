"""Per-word diagnostics for a Subtask 1 run (official BCubed + JSD).

    PYTHONPATH=src python -X utf8 scripts/analyze_s1_run.py kaggle/outputs/s1-01/results/S1-01

Uses the dev gold labels in ``dev/SV/subtask1.jsonl`` and the run's
``oof_predictions/all.jsonl``.
"""
import argparse
import json
from collections import Counter, defaultdict
from pathlib import Path

import bcubed
from scipy.spatial.distance import jensenshannon

ROOT = Path(__file__).resolve().parents[1]


def read_jsonl(path):
    return [json.loads(line) for line in Path(path).read_text(encoding='utf-8').splitlines() if line.strip()]


def jsd(counts_gold, counts_pred, word):
    periods = sorted({period for period in counts_gold[word]} |
                     {period for period in counts_pred[word]})
    labels = sorted({label for period in periods for label in counts_gold[word][period]} |
                    {label for period in periods for label in counts_pred[word][period]})
    distances = []
    for previous, current in zip(periods, periods[1:]):
        gold_a = [counts_gold[word][previous].get(label, 0.) for label in labels]
        gold_b = [counts_gold[word][current].get(label, 0.) for label in labels]
        pred_a = [counts_pred[word][previous].get(label, 0.) for label in labels]
        pred_b = [counts_pred[word][current].get(label, 0.) for label in labels]
        if sum(gold_a) < 10 or sum(gold_b) < 10:
            continue
        distances.append((previous, current,
                          float(jensenshannon(gold_a, gold_b, base=2.)),
                          float(jensenshannon(pred_a, pred_b, base=2.))))
    return distances


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('run', type=Path)
    parser.add_argument('--gold', type=Path, default=ROOT / 'dev' / 'SV')
    args = parser.parse_args()

    gold = {f"{row['word']};{row['sentence_id']}": row
            for row in read_jsonl(args.gold / 'subtask1.jsonl')}
    predictions = {f"{row['word']};{row['sentence_id']}": row
                   for row in read_jsonl(args.run / 'oof_predictions' / 'all.jsonl')}
    missing = set(gold) ^ set(predictions)
    if missing:
        raise ValueError(f'Key mismatch, e.g. {sorted(missing)[0]}')

    by_word = defaultdict(list)
    for key, row in gold.items():
        by_word[row['word']].append(key)
    counts_gold = defaultdict(lambda: defaultdict(Counter))
    counts_pred = defaultdict(lambda: defaultdict(Counter))
    for key, row in gold.items():
        prediction = predictions[key]
        for label in row['label']:
            counts_gold[row['word']][row['period_label']][label] += 1 / len(row['label'])
        for label in prediction['label']:
            counts_pred[row['word']][row['period_label']][label] += 1 / len(prediction['label'])

    report = {}
    total = 0.0
    for word, keys in sorted(by_word.items()):
        gold_sets = {index: set(gold[key]['label']) for index, key in enumerate(keys)}
        pred_sets = {index: set(predictions[key]['label']) for index, key in enumerate(keys)}
        precision = bcubed.precision(pred_sets, gold_sets)
        recall = bcubed.recall(pred_sets, gold_sets)
        fscore = bcubed.fscore(precision, recall)
        total += fscore
        gold_senses = len({label for key in keys for label in gold[key]['label']})
        pred_senses = len({label for key in keys for label in predictions[key]['label']})
        distances = jsd(counts_gold, counts_pred, word)
        report[word] = dict(
            n=len(keys), gold_senses=gold_senses, predicted_senses=pred_senses,
            precision=float(precision), recall=float(recall), bcubed_f1=float(fscore),
            multilabel_gold=sum(len(gold[key]['label']) > 1 for key in keys),
            multilabel_pred=sum(len(predictions[key]['label']) > 1 for key in keys),
            period_pairs=[dict(previous=a, current=b, gold_jsd=g, predicted_jsd=p)
                          for a, b, g, p in distances],
        )
    print(f"words={len(report)} mean BCubed F1={total / len(report):.6f} "
          f"(gold {args.run}/metrics.json is authoritative)")
    print(f"{'word':10s} {'n':>4s} {'gold':>4s} {'pred':>4s} {'P':>6s} {'R':>6s} {'F':>6s} "
          f"{'mlG':>4s} {'mlP':>4s} {'JSDerr':>7s}")
    for word, item in report.items():
        error = ([abs(pair['gold_jsd'] - pair['predicted_jsd']) for pair in item['period_pairs']] or [0.])
        print(f"{word:10s} {item['n']:4d} {item['gold_senses']:4d} {item['predicted_senses']:4d} "
              f"{item['precision']:6.3f} {item['recall']:6.3f} {item['bcubed_f1']:6.3f} "
              f"{item['multilabel_gold']:4d} {item['multilabel_pred']:4d} "
              f"{sum(error) / len(error):7.3f}")
    output = args.run / 'per_word_bcubed.json'
    output.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding='utf-8')
    print(f'\n{output}')


if __name__ == '__main__':
    main()