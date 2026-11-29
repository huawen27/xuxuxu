"""Zero-shot evaluation of the synthetic English pair model on Swedish dev.

Two diagnostics:

* Subtask 2: score every (usage, definition) pair.  Reports the official
  per-word macro-F1 at a fixed 30% quantile, at Otsu, at the oracle global
  threshold, and at the per-word oracle threshold.
* Subtask 1: sample same-sense / different-sense Swedish usage pairs from the
  gold labels and report pair accuracy/AUC.

    PYTHONPATH=src python -X utf8 scripts/evaluate_synthetic_on_sv.py \
        --model outputs/synthetic_pair --output reports/SV/synthetic_eval.json
"""
import argparse
import json
import random
from collections import defaultdict
from pathlib import Path

import numpy as np
from sklearn.metrics import f1_score, roc_auc_score

from semeval_task3.decisions import otsu_threshold, quantile_threshold
from semeval_task3.training import CrossEncoder

ROOT = Path(__file__).resolve().parents[1]


def read_jsonl(path):
    return [json.loads(line) for line in Path(path).read_text(encoding='utf-8').splitlines() if line.strip()]


def macro_f1(rows, labels):
    groups = defaultdict(list)
    for row, label in zip(rows, labels):
        groups[row['word']].append((row['label2'], int(label)))
    scores = {word: f1_score([g for g, _ in pairs], [p for _, p in pairs],
                             average='macro', zero_division=0)
              for word, pairs in groups.items()}
    return float(np.mean(list(scores.values()))), scores


def threshold_sweep(rows, scores):
    unique = np.unique(scores)[::-1]
    candidates = np.asarray([float(np.nextafter(unique[0], np.inf))] +
                            [float(a / 2 + b / 2) for a, b in zip(unique, unique[1:])] +
                            [float(unique[-1])])
    best = (-1., None)
    for threshold in candidates:
        value, _ = macro_f1(rows, scores >= threshold)
        if value > best[0]:
            best = (value, float(threshold))
    return best


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--model', type=Path, required=True)
    parser.add_argument('--data', type=Path, default=ROOT / 'dev' / 'SV')
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--seed', type=int, default=42)
    parser.add_argument('--pair-per-class', type=int, default=100)
    args = parser.parse_args()

    manifest = json.loads((args.model / 'model_manifest.json').read_text(encoding='utf-8'))
    import torch
    model = CrossEncoder(manifest['spec'], manifest['config'], args.seed)
    model._load_model_state(torch.load(args.model / 'weights.pt', map_location='cpu', weights_only=True))
    try:
        usages = read_jsonl(args.data / 'usages.jsonl')
        definitions = {row['word']: row['definition'] for row in read_jsonl(args.data / 'definitions.jsonl')}
        labels = {(row['word'], row['sentence_id']): int(row['label'])
                  for row in read_jsonl(args.data / 'subtask2.jsonl')}
        s1 = {(row['word'], row['sentence_id']): row for row in read_jsonl(args.data / 'subtask1.jsonl')}

        rows = [dict(word=row['word'], sentence_id=row['sentence_id'],
                     label2=labels[(row['word'], row['sentence_id'])]) for row in usages]
        task2_examples = [dict(word=row['word'], left={k: v for k, v in row.items() if k != 'definition'},
                               right=definitions[row['word']], target=0, weight=1.)
                          for row in usages]
        task2_scores = np.asarray(model.predict(task2_examples))

        task1_rng = random.Random(args.seed)
        by_word_senses = defaultdict(lambda: defaultdict(list))
        for row in usages:
            by_word_senses[row['word']][tuple(s1[(row['word'], row['sentence_id'])]['label'])].append(row)
        task1_examples, task1_targets = [], []
        for word, senses in sorted(by_word_senses.items()):
            keys = [key for key, values in senses.items() if len(values) >= 2]
            if len(keys) < 2:
                continue
            for _ in range(args.pair_per_class):
                first, second = task1_rng.sample(keys, 2)
                left, right = task1_rng.sample(senses[first], 1)[0], task1_rng.sample(senses[second], 1)[0]
                task1_examples.append(dict(word=word, left=left, right=right, target=0, weight=1.))
                task1_targets.append(0)
                left, right = task1_rng.sample(senses[first], 2)
                task1_examples.append(dict(word=word, left=left, right=right, target=1, weight=1.))
                task1_targets.append(1)
        task1_scores = np.asarray(model.predict(task1_examples)) if task1_examples else np.array([])
    finally:
        model.close()

    per_word_fixed, per_word_otsu = {}, {}
    for word in sorted({row['word'] for row in rows}):
        indices = [i for i, row in enumerate(rows) if row['word'] == word]
        values = task2_scores[indices]
        subset = [rows[i] for i in indices]
        for name, threshold in (('quantile_0.3', quantile_threshold(values, .3)),
                                ('otsu', otsu_threshold(values))):
            if threshold is None:
                threshold = float(np.median(values))
            value, _ = macro_f1(subset, values >= threshold)
            (per_word_fixed if name == 'quantile_0.3' else per_word_otsu)[word] = value
    global_best, global_threshold = threshold_sweep(rows, task2_scores)
    per_word_oracle = {}
    for word in sorted({row['word'] for row in rows}):
        indices = [i for i, row in enumerate(rows) if row['word'] == word]
        values = task2_scores[indices]
        subset = [rows[i] for i in indices]
        per_word_oracle[word] = threshold_sweep(subset, values)[0]

    report = dict(
        model=str(args.model),
        subtask2=dict(
            scores=[dict(word=row['word'], sentence_id=row['sentence_id'],
                         score=float(score), label2=int(row['label2']))
                    for row, score in zip(rows, task2_scores)],
            fixed_quantile_0_3=float(np.mean(list(per_word_fixed.values()))),
            otsu=float(np.mean(list(per_word_otsu.values()))),
            global_oracle=global_best,
            global_oracle_threshold=global_threshold,
            per_word_oracle=float(np.mean(list(per_word_oracle.values()))),
            per_word=dict(quantile_0_3=per_word_fixed, otsu=per_word_otsu, oracle=per_word_oracle),
        ),
        subtask1_pairs=dict(
            pairs=len(task1_examples),
            positive_rate=float(np.mean(task1_targets)) if task1_targets else None,
            accuracy=float(np.mean((task1_scores >= 0) == np.asarray(task1_targets)))
            if task1_targets else None,
            auc=float(roc_auc_score(task1_targets, task1_scores)) if task1_targets else None,
        ),
    )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding='utf-8')
    print(json.dumps(report, indent=2)[:2000])


if __name__ == '__main__':
    main()