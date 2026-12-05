"""Score Swedish Subtask 2 usages with a GGUF instruction model via llama.cpp.

The model is asked whether a marked usage expresses the definition; the yes/no
logit difference (or the expected 1-5 rating) is used as the score.  Prompt
construction and llama.cpp scoring live in ``semeval_task3.s2_ensemble`` so the
evaluation and final-export paths share one implementation.

    PYTHONPATH=src python -X utf8 scripts/instruct_gguf.py \
        --model /path/to/qwen2.5-32b-instruct-q4_k_m.gguf \
        --data dev/SV --output reports/SV/instruct32b_eval.json \
        --scores reports/SV/instruct32b_scores.jsonl
"""
import argparse
import json
from collections import defaultdict
from pathlib import Path

import numpy as np
from sklearn.metrics import f1_score

from semeval_task3.decisions import (otsu_threshold, quantile_threshold,
                                     transformed_otsu_threshold)
from semeval_task3.s2_ensemble import gguf_scores, validate_gguf_mode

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
    return float(np.mean(list(scores.values())))


def threshold_sweep(rows, scores):
    unique = np.unique(scores)[::-1]
    candidates = np.asarray([float(np.nextafter(unique[0], np.inf))] +
                            [float(a / 2 + b / 2) for a, b in zip(unique, unique[1:])] +
                            [float(unique[-1])])
    best = (-1., None)
    for threshold in candidates:
        value = macro_f1(rows, scores >= threshold)
        if value > best[0]:
            best = (value, float(threshold))
    return best


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--model', type=Path, required=True)
    parser.add_argument('--data', type=Path, default=ROOT / 'dev' / 'SV')
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--scores', type=Path, required=True)
    parser.add_argument('--max-length', type=int, default=512)
    parser.add_argument('--n-gpu-layers', type=int, default=-1)
    parser.add_argument('--quantile', type=float, default=0.3)
    parser.add_argument('--lang', choices=['en', 'sv'], default='en')
    parser.add_argument('--answer', choices=['yesno', 'ja_nej', 'rating'], default='yesno')
    parser.add_argument('--limit', type=int, default=None)
    parser.add_argument('--otsu-exponent', type=float, default=0.6)
    args = parser.parse_args()

    if args.limit is not None and args.limit < 1:
        parser.error('--limit must be a positive integer')
    try:
        validate_gguf_mode(args.lang, args.answer)
    except ValueError as error:
        parser.error(str(error))

    usages = read_jsonl(args.data / 'usages.jsonl')
    definitions = {row['word']: row['definition']
                   for row in read_jsonl(args.data / 'definitions.jsonl')}
    labels = {(row['word'], row['sentence_id']): int(row['label'])
              for row in read_jsonl(args.data / 'subtask2.jsonl')}
    rows = [dict(word=row['word'], sentence_id=row['sentence_id'],
                 label2=labels[(row['word'], row['sentence_id'])]) for row in usages]
    if args.limit is not None:
        usages, rows = usages[:args.limit], rows[:args.limit]

    scores = gguf_scores(args.model, usages, definitions, max_length=args.max_length,
                         n_gpu_layers=args.n_gpu_layers, prompt_style='minimal',
                         lang=args.lang, answer=args.answer)

    args.scores.parent.mkdir(parents=True, exist_ok=True)
    with args.scores.open('w', encoding='utf-8') as handle:
        for row, score in zip(rows, scores):
            handle.write(json.dumps(dict(word=row['word'], sentence_id=row['sentence_id'],
                                         score=float(score), label2=int(row['label2']))) + '\n')

    scores = np.asarray(scores)
    by_word = defaultdict(list)
    for index, row in enumerate(rows):
        by_word[row['word']].append(index)
    per_rule = {'quantile': {}, 'otsu': {}, 'power': {}}
    for word, indices in sorted(by_word.items()):
        indices = np.asarray(indices)
        values = scores[indices]
        subset = [rows[index] for index in indices]
        for name, threshold in (('quantile', quantile_threshold(values, args.quantile)),
                                ('otsu', otsu_threshold(values)),
                                ('power', transformed_otsu_threshold(
                                    values, args.otsu_exponent))):
            if threshold is None:
                threshold = float(np.median(values))
            per_rule[name][word] = macro_f1(subset, values >= threshold)

    per_word_oracle = {}
    for word, indices in sorted(by_word.items()):
        indices = np.asarray(indices)
        values = scores[indices]
        subset = [rows[index] for index in indices]
        per_word_oracle[word] = threshold_sweep(subset, values)[0]

    global_best, global_threshold = threshold_sweep(rows, scores)
    report = dict(
        model=str(args.model), records=len(rows),
        lang=args.lang, answer=args.answer,
        fixed_quantile=float(np.mean(list(per_rule['quantile'].values()))),
        otsu=float(np.mean(list(per_rule['otsu'].values()))),
        otsu_power=float(np.mean(list(per_rule['power'].values()))),
        otsu_exponent=args.otsu_exponent,
        global_oracle=global_best, global_oracle_threshold=global_threshold,
        per_word_oracle=float(np.mean(list(per_word_oracle.values()))),
        per_word=dict(quantile=per_rule['quantile'], otsu=per_rule['otsu'],
                      power=per_rule['power'], oracle=per_word_oracle),
    )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding='utf-8')
    print({key: report[key] for key in
           ('records', 'fixed_quantile', 'otsu', 'otsu_power', 'global_oracle',
            'per_word_oracle')})


if __name__ == '__main__':
    main()