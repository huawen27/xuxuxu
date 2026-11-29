"""Re-score saved Subtask 2 OOF predictions with the official metric.

The saved labels were selected with the old binary-F1 objective.  This script
reports (a) the official per-word macro-F1 of the saved decisions and (b) the
best single global threshold on the saved scores.  (b) is an optimistic
development diagnostic, not a valid model-selection result: threshold choice
must come from inner OOF during training.

    PYTHONPATH=src python -X utf8 scripts/rescore_official.py 结果分析/*.zip
"""
import argparse
import csv
import io
import json
import zipfile
from collections import defaultdict
from pathlib import Path

import numpy as np
from sklearn.metrics import f1_score

from semeval_task3.evaluation import OfficialScorer

ROOT = Path(__file__).resolve().parents[1]
ADAPTER = ROOT / 'src' / 'semeval_task3' / 'official_adapter.py'
PACKAGE = ROOT / 'third_party' / 'semeval2027_task3_official' / 'official_package.pkg'
ALIGNMENT = ROOT / 'configs' / 'official_alignment.json'


def gold_labels():
    labels = {}
    for line in (ROOT / 'dev' / 'SV' / 'subtask2.jsonl').read_text(encoding='utf-8').splitlines():
        if line.strip():
            row = json.loads(line)
            labels[(row['word'], row['sentence_id'])] = int(row['label'])
    return labels


def read_scores(path):
    rows = []
    with zipfile.ZipFile(path) as archive:
        names = [n for n in archive.namelist() if n.endswith('oof_scores.jsonl')]
        if not names:
            names = sorted(n for n in archive.namelist()
                           if '/continuous_scores/' in n and n.endswith('.jsonl')
                           and '/calibrated/' in n)
        for name in names:
            for line in archive.read(name).decode('utf-8').splitlines():
                if line.strip():
                    rows.append(json.loads(line))
    return rows


def word_scores(gold, rows, labels):
    grouped = defaultdict(list)
    for row, label in zip(rows, labels):
        grouped[row['word']].append((gold[(row['word'], row['sentence_id'])], int(label)))
    return {word: float(f1_score([g for g, _ in pairs], [p for _, p in pairs],
                                 average='macro', zero_division=0))
            for word, pairs in grouped.items()}


def metrics(gold, rows, labels):
    per_word = word_scores(gold, rows, labels)
    return float(np.mean(list(per_word.values()))), per_word


def binary_f1(gold, rows, labels):
    grouped = defaultdict(list)
    for row, label in zip(rows, labels):
        grouped[row['word']].append((gold[(row['word'], row['sentence_id'])], int(label)))
    scores = {}
    for word, pairs in grouped.items():
        tp = sum(g == 1 and p == 1 for g, p in pairs)
        denominator = sum(g + p for g, p in pairs)
        scores[word] = 2 * tp / denominator if denominator else 0.0
    return float(np.mean(list(scores.values())))


def threshold_sweep(gold, rows):
    values = np.asarray([row['decision_score'] for row in rows], dtype=float)
    gold_values = np.asarray([gold[(row['word'], row['sentence_id'])] for row in rows])
    unique = np.unique(values)[::-1]
    candidates = np.asarray([float(np.nextafter(unique[0], np.inf))] +
                            [float(upper / 2 + lower / 2) for upper, lower in zip(unique, unique[1:])] +
                            [float(unique[-1])])
    matrix, positive_rates = [], []
    for word in sorted({row['word'] for row in rows}):
        mask = np.asarray([row['word'] == word for row in rows])
        scores, labels = values[mask], gold_values[mask]
        order = np.argsort(scores)
        ascending, ordered_gold = scores[order], labels[order]
        positives = int(labels.sum())
        negatives = len(labels) - positives
        cumulative = np.r_[0, np.cumsum(ordered_gold)]
        predicted_positive = len(labels) - np.searchsorted(ascending, candidates, side='left')
        true_positive = positives - cumulative[len(labels) - predicted_positive]
        false_positive = predicted_positive - true_positive
        false_negative = positives - true_positive
        true_negative = negatives - false_positive
        f1_positive = np.divide(2 * true_positive, 2 * true_positive + false_positive + false_negative,
                                out=np.zeros_like(candidates), where=(2 * true_positive + false_positive + false_negative) > 0)
        f1_negative = np.divide(2 * true_negative, 2 * true_negative + false_negative + false_positive,
                                out=np.zeros_like(candidates), where=(2 * true_negative + false_negative + false_positive) > 0)
        present_positive = ((positives > 0) | (predicted_positive > 0)).astype(float)
        present_negative = ((negatives > 0) | (len(labels) - predicted_positive > 0)).astype(float)
        macro = (f1_positive * present_positive + f1_negative * present_negative) / \
                (present_positive + present_negative)
        matrix.append(macro)
        positive_rates.append(predicted_positive / len(labels))
    matrix = np.asarray(matrix)
    positive_rates = np.asarray(positive_rates)
    means = matrix.mean(axis=0)
    best = int(np.argmax(means))
    return float(means[best]), float(candidates[best]), dict(
        per_word={word: float(matrix[i, best]) for i, word in enumerate(sorted({row['word'] for row in rows}))},
        predicted_positive_rate={word: float(positive_rates[i, best])
                                 for i, word in enumerate(sorted({row['word'] for row in rows}))})


def summarize(path, gold, scorer):
    rows = read_scores(path)
    missing = [r for r in rows if (r['word'], r['sentence_id']) not in gold]
    if missing:
        raise ValueError(f'{path}: {len(missing)} rows are not in the dev gold file')
    for row in rows:
        row['label2'] = gold[(row['word'], row['sentence_id'])]
    saved = [row['label'] for row in rows]
    official, per_word = metrics(gold, rows, saved)
    predicted, best_threshold, best_detail = threshold_sweep(gold, rows)
    best_labels = [(row['decision_score'] >= best_threshold) for row in rows]
    prediction_rows = [dict(word=row['word'], sentence_id=row['sentence_id'], label=int(label))
                       for row, label in zip(rows, best_labels)]
    checked = scorer.score(rows, None, prediction_rows)['mean_word_f1_subtask2']
    if abs(checked - predicted) > 1e-9:
        raise ValueError(f'{path}: fast threshold metric disagrees with official scorer')
    positive_rate = best_detail['predicted_positive_rate']
    constants = {}
    for constant in (0, 1):
        value, _ = metrics(gold, rows, [constant] * len(rows))
        constants[str(constant)] = value
    return dict(
        file=path.name,
        samples=len(rows),
        saved_labels={
            'official_macro_f1': official,
            'binary_f1': binary_f1(gold, rows, saved),
            'per_word': per_word,
        },
        best_global_threshold={
            'threshold': best_threshold,
            'official_macro_f1': predicted,
            'per_word': best_detail['per_word'],
            'predicted_positive_rate': positive_rate,
            'note': 'Optimistic OOF diagnostic only; not a valid selection result.',
        },
        constant_baselines=constants,
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('archives', nargs='+', type=Path)
    parser.add_argument('--output', type=Path, default=ROOT / 'reports' / 'SV' / 'official_rescore')
    args = parser.parse_args()
    scorer = OfficialScorer(adapter=str(ADAPTER), package=str(PACKAGE),
                            version='official-2027-task3', alignment=str(ALIGNMENT))
    if scorer.status != 'official/aligned':
        raise ValueError('Official scorer is not aligned')
    gold = gold_labels()
    results = [summarize(path, gold, scorer) for path in args.archives]
    args.output.mkdir(parents=True, exist_ok=True)
    payload = dict(
        scorer=dict(status=scorer.status, version=scorer.version),
        metric='per-word macro F1 (mean of class-0 and class-1 F1), macro over words',
        results=results,
    )
    (args.output / 'summary.json').write_text(json.dumps(payload, indent=2, ensure_ascii=False),
                                              encoding='utf-8')
    stream = io.StringIO(newline='')
    writer = csv.writer(stream)
    writer.writerow(['file', 'saved_official_macro_f1', 'saved_binary_f1',
                     'best_threshold', 'best_official_macro_f1', 'all_negative_baseline'])
    for item in results:
        writer.writerow([item['file'],
                         item['saved_labels']['official_macro_f1'],
                         item['saved_labels']['binary_f1'],
                         item['best_global_threshold']['threshold'],
                         item['best_global_threshold']['official_macro_f1'],
                         item['constant_baselines']['0']])
    (args.output / 'summary.csv').write_text(stream.getvalue(), encoding='utf-8-sig')
    print(stream.getvalue(), flush=True)


if __name__ == '__main__':
    main()