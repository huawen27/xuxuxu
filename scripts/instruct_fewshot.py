"""14B instruct few-shot scoring for Swedish Subtask 2.

For each target word, prompts contain a few labelled examples from *other*
words (never the target word itself), then the target usage.  The yes/no logit
difference is scored and each word is thresholded with Otsu.

    PYTHONPATH=src python -X utf8 scripts/instruct_fewshot.py \
        --model /root/autodl-tmp/models/qwen2.5-14b --data dev/SV \
        --output reports/SV/fewshot_eval.json --scores reports/SV/fewshot_scores.jsonl
"""
import argparse
import json
import random
from collections import defaultdict
from pathlib import Path

import numpy as np
from sklearn.metrics import f1_score

from semeval_task3.decisions import otsu_threshold, quantile_threshold

ROOT = Path(__file__).resolve().parents[1]


def read_jsonl(path):
    return [json.loads(line) for line in Path(path).read_text(encoding='utf-8').splitlines() if line.strip()]


def marked_text(row):
    text = row['text']
    start, end = int(row['start']), int(row['end'])
    if not 0 <= start < end <= len(text):
        return text
    return text[:start] + '[[' + text[start:end] + ']]' + text[end:]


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
    parser.add_argument('--model', default='Qwen/Qwen2.5-14B-Instruct')
    parser.add_argument('--data', type=Path, default=ROOT / 'dev' / 'SV')
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--scores', type=Path, required=True)
    parser.add_argument('--max-length', type=int, default=1024)
    parser.add_argument('--batch-size', type=int, default=2)
    parser.add_argument('--shots', type=int, default=1, help='examples per class')
    parser.add_argument('--quantile', type=float, default=0.3)
    parser.add_argument('--seed', type=int, default=42)
    args = parser.parse_args()

    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig

    usages = read_jsonl(args.data / 'usages.jsonl')
    definitions = {row['word']: row['definition'] for row in read_jsonl(args.data / 'definitions.jsonl')}
    labels = {(row['word'], row['sentence_id']): int(row['label'])
              for row in read_jsonl(args.data / 'subtask2.jsonl')}
    rows = [dict(word=row['word'], sentence_id=row['sentence_id'],
                 label2=labels[(row['word'], row['sentence_id'])]) for row in usages]
    by_word = defaultdict(list)
    for index, row in enumerate(usages):
        by_word[row['word']].append(index)

    rng = random.Random(args.seed)
    example_rows = {}
    for word in sorted(by_word):
        others = [row for row in usages if row['word'] != word]
        positive = [row for row in others if labels[(row['word'], row['sentence_id'])] == 1]
        negative = [row for row in others if labels[(row['word'], row['sentence_id'])] == 0]
        rng.shuffle(positive); rng.shuffle(negative)
        example_rows[word] = ([row for row in positive[:args.shots]] +
                              [row for row in negative[:args.shots]])

    tokenizer = AutoTokenizer.from_pretrained(args.model)
    tokenizer.padding_side = 'left'
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    quantization = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type='nf4',
                                      bnb_4bit_compute_dtype=torch.float16,
                                      bnb_4bit_use_double_quant=True)
    model = AutoModelForCausalLM.from_pretrained(args.model, quantization_config=quantization,
                                                 device_map='auto', torch_dtype=torch.float16)
    model.eval()

    def ids(words):
        result = set()
        for word in words:
            tokens = tokenizer.encode(word, add_special_tokens=False)
            if tokens:
                result.add(tokens[0])
        return sorted(result)

    yes_ids = ids(['yes', 'Yes', ' yes', ' Yes'])
    no_ids = ids(['no', 'No', ' no', ' No'])
    device = next(model.parameters()).device

    scores = np.zeros(len(usages), dtype=float)
    for word in sorted(by_word):
        block = []
        for example in example_rows[word]:
            answer = 'yes' if labels[(example['word'], example['sentence_id'])] == 1 else 'no'
            block.append(f"Sentence: {marked_text(example)}\n"
                         f"Definition of {example['word']}: {definitions[example['word']]}\n"
                         f"Answer: {answer}")
        prefix = ('Examples:\n' + '\n\n'.join(block) + '\n\nNow decide:\n') if block else ''
        indices = by_word[word]
        prompts = []
        for index in indices:
            row = usages[index]
            question = (prefix +
                        f"Sentence: {marked_text(row)}\n"
                        f"Definition of {word}: {definitions[word]}\n"
                        'Does the sentence use the word in this sense? Answer yes or no.')
            messages = [
                {'role': 'system', 'content': 'You are a careful Swedish lexicographer. Answer only yes or no.'},
                {'role': 'user', 'content': question},
            ]
            prompts.append(tokenizer.apply_chat_template(messages, tokenize=False,
                                                         add_generation_prompt=True))
        for start in range(0, len(prompts), args.batch_size):
            batch = tokenizer(prompts[start:start + args.batch_size], return_tensors='pt',
                              padding=True, truncation=True, max_length=args.max_length)
            batch = {key: value.to(device) for key, value in batch.items()}
            with torch.inference_mode():
                logits = model(**batch).logits[:, -1, :].float()
            yes = torch.logsumexp(logits[:, yes_ids], dim=-1)
            no = torch.logsumexp(logits[:, no_ids], dim=-1)
            scores[indices[start:start + len(yes)]] = (yes - no).cpu().numpy()
        print(f'{word}: {len(indices)} scored', flush=True)

    args.scores.parent.mkdir(parents=True, exist_ok=True)
    with args.scores.open('w', encoding='utf-8') as handle:
        for row, score in zip(rows, scores):
            handle.write(json.dumps(dict(word=row['word'], sentence_id=row['sentence_id'],
                                         score=float(score), label2=int(row['label2']))) + '\n')

    per_quantile, per_otsu = {}, {}
    for word in sorted(by_word):
        indices = np.asarray(by_word[word])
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
    for word in sorted(by_word):
        indices = np.asarray(by_word[word])
        values = scores[indices]
        subset = [rows[index] for index in indices]
        per_word_oracle[word] = threshold_sweep(subset, values)[0]

    report = dict(model=args.model, shots=args.shots, records=len(rows),
                  fixed_quantile=float(np.mean(list(per_quantile.values()))),
                  otsu=float(np.mean(list(per_otsu.values()))),
                  global_oracle=global_best, global_oracle_threshold=global_threshold,
                  per_word_oracle=float(np.mean(list(per_word_oracle.values()))),
                  per_word=dict(quantile=per_quantile, otsu=per_otsu, oracle=per_word_oracle))
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding='utf-8')
    print({key: report[key] for key in
           ('shots', 'records', 'fixed_quantile', 'otsu', 'global_oracle', 'per_word_oracle')})


if __name__ == '__main__':
    main()