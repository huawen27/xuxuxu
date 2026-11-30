"""Zero-shot instruct-model scoring for Swedish Subtask 2.

For every (usage, definition) pair the model is asked whether the marked usage
expresses the definition; the yes/no logit difference is used as the score.
Reports the official per-word macro-F1 at a fixed quantile, Otsu, a global
oracle threshold and per-word oracle thresholds.

    PYTHONPATH=src python -X utf8 scripts/instruct_s2.py \
        --model Qwen/Qwen2.5-3B-Instruct --data dev/SV \
        --output reports/SV/instruct_eval.json --scores reports/SV/instruct_scores.jsonl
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


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--model', default='Qwen/Qwen2.5-3B-Instruct')
    parser.add_argument('--data', type=Path, default=ROOT / 'dev' / 'SV')
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--scores', type=Path, required=True)
    parser.add_argument('--max-length', type=int, default=512)
    parser.add_argument('--batch-size', type=int, default=8)
    parser.add_argument('--quantile', type=float, default=0.3)
    parser.add_argument('--prompt-style', default='direct',
                        choices=['direct', 'definition_first', 'minimal'])
    parser.add_argument('--load-mode', default='bnb', choices=['bnb', 'awq'])
    args = parser.parse_args()

    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig

    usages = read_jsonl(args.data / 'usages.jsonl')
    definitions = {row['word']: row['definition'] for row in read_jsonl(args.data / 'definitions.jsonl')}
    labels = {(row['word'], row['sentence_id']): int(row['label'])
              for row in read_jsonl(args.data / 'subtask2.jsonl')}
    rows = [dict(word=row['word'], sentence_id=row['sentence_id'],
                 label2=labels[(row['word'], row['sentence_id'])]) for row in usages]

    tokenizer = AutoTokenizer.from_pretrained(args.model)
    tokenizer.padding_side = 'left'
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    if args.load_mode == 'awq':
        model = AutoModelForCausalLM.from_pretrained(args.model, device_map='auto',
                                                     torch_dtype=torch.float16)
    else:
        quantization = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type='nf4',
                                          bnb_4bit_compute_dtype=torch.float16,
                                          bnb_4bit_use_double_quant=True)
        model = AutoModelForCausalLM.from_pretrained(args.model, quantization_config=quantization,
                                                     device_map='auto', torch_dtype=torch.float16)
    model.eval()

    def first_ids(words):
        result = set()
        for word in words:
            ids = tokenizer.encode(word, add_special_tokens=False)
            if ids:
                result.add(ids[0])
        return sorted(result)

    yes_ids = first_ids(['yes', 'Yes', ' yes', ' Yes'])
    no_ids = first_ids(['no', 'No', ' no', ' No'])
    print('yes token ids', yes_ids, 'no token ids', no_ids)

    prompts = []
    for row in usages:
        marked = marked_text(row)
        definition = definitions[row['word']]
        if args.prompt_style == 'definition_first':
            question = (f"Definition: {definition}\n"
                        f"Target word: {row['word']}\n"
                        f"Sentence: {marked}\n"
                        'Is the target word (marked with [[...]]) used in the sense given by the definition? '
                        'Answer yes or no.')
        elif args.prompt_style == 'minimal':
            question = (f"Sentence: {marked}\n"
                        f"Definition of {row['word']}: {definition}\n"
                        'Does the sentence use the word in this sense? Answer yes or no.')
        else:
            question = (f"Target word: {row['word']}\n"
                        f"Definition: {definition}\n"
                        f"Sentence: {marked}\n"
                        'Does the use of the target word (marked with [[...]]) express the definition? '
                        'Answer yes or no.')
        messages = [
            {'role': 'system', 'content': 'You are a careful Swedish lexicographer. Answer only yes or no.'},
            {'role': 'user', 'content': question},
        ]
        prompts.append(tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True))

    device = next(model.parameters()).device
    scores = np.zeros(len(prompts), dtype=float)
    for start in range(0, len(prompts), args.batch_size):
        batch = tokenizer(prompts[start:start + args.batch_size], return_tensors='pt',
                          padding=True, truncation=True, max_length=args.max_length)
        batch = {key: value.to(device) for key, value in batch.items()}
        with torch.inference_mode():
            logits = model(**batch).logits[:, -1, :].float()
        yes = torch.logsumexp(logits[:, yes_ids], dim=-1)
        no = torch.logsumexp(logits[:, no_ids], dim=-1)
        scores[start:start + len(yes)] = (yes - no).cpu().numpy()
        print(f'{start + len(yes)}/{len(prompts)}', flush=True)
    model = None

    args.scores.parent.mkdir(parents=True, exist_ok=True)
    with args.scores.open('w', encoding='utf-8') as handle:
        for row, score in zip(rows, scores):
            handle.write(json.dumps(dict(word=row['word'], sentence_id=row['sentence_id'],
                                         score=float(score), label2=int(row['label2']))) + '\n')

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
        model=args.model,
        records=len(rows),
        fixed_quantile=float(np.mean(list(per_quantile.values()))),
        otsu=float(np.mean(list(per_otsu.values()))),
        global_oracle=global_best,
        global_oracle_threshold=global_threshold,
        per_word_oracle=float(np.mean(list(per_word_oracle.values()))),
        per_word=dict(quantile=per_quantile, otsu=per_otsu, oracle=per_word_oracle),
    )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding='utf-8')
    print(json.dumps({key: report[key] for key in
                      ('records', 'fixed_quantile', 'otsu', 'global_oracle', 'per_word_oracle')}, indent=2))


if __name__ == '__main__':
    main()