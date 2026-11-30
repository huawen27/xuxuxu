"""Score Swedish Subtask 2 usages with a GGUF instruction model via llama.cpp.

The model is asked (minimal prompt) whether a marked usage expresses the
definition; the yes/no logit difference is used as the score.  This avoids the
torch/transformers dependency of the AWQ path.

    PYTHONPATH=src python -X utf8 scripts/instruct_gguf.py \
        --model /root/autodl-tmp/models/qwen2.5-32b-gguf/qwen2.5-32b-instruct-q4_k_m-00001-of-00005.gguf \
        --data dev/SV --output reports/SV/instruct32b_eval.json \
        --scores reports/SV/instruct32b_scores.jsonl
"""
import argparse
import json
from collections import defaultdict
from pathlib import Path

import numpy as np
from sklearn.metrics import f1_score

from semeval_task3.decisions import otsu_threshold, quantile_threshold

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


def marked_text(row):
    text = row['text']
    start, end = int(row['start']), int(row['end'])
    if not 0 <= start < end <= len(text):
        return text
    return text[:start] + '[[' + text[start:end] + ']]' + text[end:]


def first_ids(llama, words):
    result = set()
    for word in words:
        ids = llama.tokenize(word.encode('utf-8'), add_bos=False, special=False)
        if ids:
            result.add(ids[0])
    return sorted(result)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--model', type=Path, required=True)
    parser.add_argument('--data', type=Path, default=ROOT / 'dev' / 'SV')
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--scores', type=Path, required=True)
    parser.add_argument('--max-length', type=int, default=512)
    parser.add_argument('--n-gpu-layers', type=int, default=-1)
    parser.add_argument('--quantile', type=float, default=0.3)
    args = parser.parse_args()

    from llama_cpp import Llama
    usages = read_jsonl(args.data / 'usages.jsonl')
    definitions = {row['word']: row['definition'] for row in read_jsonl(args.data / 'definitions.jsonl')}
    labels = {(row['word'], row['sentence_id']): int(row['label'])
              for row in read_jsonl(args.data / 'subtask2.jsonl')}
    rows = [dict(word=row['word'], sentence_id=row['sentence_id'],
                 label2=labels[(row['word'], row['sentence_id'])]) for row in usages]

    llama = Llama(model_path=str(args.model), n_ctx=args.max_length,
                  n_gpu_layers=args.n_gpu_layers, logits_all=True, verbose=False)
    yes_ids = first_ids(llama, ['yes', 'Yes', ' yes', ' Yes'])
    no_ids = first_ids(llama, ['no', 'No', ' no', ' No'])
    print('yes ids', yes_ids, 'no ids', no_ids, flush=True)

    scores = []
    for index, row in enumerate(usages):
        definition = definitions[row['word']]
        prompt = (f"<|im_start|>system\nYou are a careful Swedish lexicographer. "
                  f"Answer only yes or no.<|im_end|>\n"
                  f"<|im_start|>user\n"
                  f"Sentence: {marked_text(row)}\n"
                  f"Definition of {row['word']}: {definition}\n"
                  f"Does the sentence use the word in this sense? Answer yes or no.<|im_end|>\n"
                  f"<|im_start|>assistant\n")
        tokens = llama.tokenize(prompt.encode('utf-8'), add_bos=False, special=True)[:args.max_length]
        llama.reset()
        llama.eval(tokens)
        scores_array = llama.scores
        if getattr(scores_array, 'ndim', 1) > 1:
            logits = np.asarray(scores_array[llama.n_tokens - 1], dtype=float)
        else:
            logits = np.asarray(scores_array[-1], dtype=float)
        score = float(np.logaddexp.reduce(logits[yes_ids]) - np.logaddexp.reduce(logits[no_ids]))
        scores.append(score)
        if (index + 1) % 25 == 0:
            print(f'{index + 1}/{len(usages)}', flush=True)
    llama.close()

    args.scores.parent.mkdir(parents=True, exist_ok=True)
    with args.scores.open('w', encoding='utf-8') as handle:
        for row, score in zip(rows, scores):
            handle.write(json.dumps(dict(word=row['word'], sentence_id=row['sentence_id'],
                                         score=float(score), label2=int(row['label2']))) + '\n')

    scores = np.asarray(scores)
    per_quantile, per_otsu = {}, {}
    for word in sorted({row['word'] for row in rows}):
        indices = [index for index, row in enumerate(rows) if row['word'] == word]
        values = scores[indices]
        subset = [rows[index] for index in indices]
        for name, threshold in (('quantile', quantile_threshold(values, args.quantile)),
                                ('otsu', otsu_threshold(values))):
            if threshold is None:
                threshold = float(np.median(values))
            value = macro_f1(subset, values >= threshold)
            (per_quantile if name == 'quantile' else per_otsu)[word] = value
    global_best, global_threshold = threshold_sweep(rows, scores)
    per_word_oracle = {}
    for word in sorted({row['word'] for row in rows}):
        indices = [index for index, row in enumerate(rows) if row['word'] == word]
        values = scores[indices]
        subset = [rows[index] for index in indices]
        per_word_oracle[word] = threshold_sweep(subset, values)[0]

    report = dict(
        model=str(args.model), records=len(rows),
        fixed_quantile=float(np.mean(list(per_quantile.values()))),
        otsu=float(np.mean(list(per_otsu.values()))),
        global_oracle=global_best, global_oracle_threshold=global_threshold,
        per_word_oracle=float(np.mean(list(per_word_oracle.values()))),
        per_word=dict(quantile=per_quantile, otsu=per_otsu, oracle=per_word_oracle),
    )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding='utf-8')
    print({key: report[key] for key in
           ('records', 'fixed_quantile', 'otsu', 'global_oracle', 'per_word_oracle')})


if __name__ == '__main__':
    main()