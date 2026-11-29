"""Export Subtask 2 with the 7B instruct + synthetic-large score ensemble.

Each word's two score vectors are z-normalised, combined as
``w * instruct + (1-w) * synthetic``, and the top ``--quantile`` fraction is
predicted positive.  With gold labels the official S2 metric is reported.

    PYTHONPATH=src python -X utf8 scripts/export_ensemble_s2.py \
        --data dev/SV --output outputs/ensemble_s2 --gold dev --validate
"""
import argparse
import gc
import json
import subprocess
import sys
import zipfile
from collections import defaultdict
from pathlib import Path

import numpy as np
from sklearn.metrics import f1_score

from semeval_task3.decisions import quantile_threshold
from semeval_task3.training import CrossEncoder

ROOT = Path(__file__).resolve().parents[1]


def read_jsonl(path):
    return [json.loads(line) for line in Path(path).read_text(encoding='utf-8').splitlines() if line.strip()]


def marked_text(row):
    text = row['text']
    start, end = int(row['start']), int(row['end'])
    if not 0 <= start < end <= len(text):
        return text
    return text[:start] + '[[' + text[start:end] + ']]' + text[end:]


def instruct_scores(model_name, usages, definitions, max_length, batch_size):
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig
    tokenizer = AutoTokenizer.from_pretrained(model_name)
    tokenizer.padding_side = 'left'
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    quantization = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type='nf4',
                                      bnb_4bit_compute_dtype=torch.float16,
                                      bnb_4bit_use_double_quant=True)
    model = AutoModelForCausalLM.from_pretrained(model_name, quantization_config=quantization,
                                                 device_map='auto', torch_dtype=torch.float16)
    model.eval()

    def ids(words):
        result = set()
        for word in words:
            tokens = tokenizer.encode(word, add_special_tokens=False)
            if tokens:
                result.add(tokens[0])
        return sorted(result)

    yes_ids, no_ids = ids(['yes', 'Yes', ' yes', ' Yes']), ids(['no', 'No', ' no', ' No'])
    prompts = []
    for row in usages:
        messages = [
            {'role': 'system', 'content': 'You are a careful Swedish lexicographer. Answer only yes or no.'},
            {'role': 'user', 'content': (
                f"Target word: {row['word']}\n"
                f"Definition: {definitions[row['word']]}\n"
                f"Sentence: {marked_text(row)}\n"
                'Does the use of the target word (marked with [[...]]) express the definition? '
                'Answer yes or no.')},
        ]
        prompts.append(tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True))
    device = next(model.parameters()).device
    scores = np.zeros(len(prompts), dtype=float)
    for start in range(0, len(prompts), batch_size):
        batch = tokenizer(prompts[start:start + batch_size], return_tensors='pt',
                          padding=True, truncation=True, max_length=max_length)
        batch = {key: value.to(device) for key, value in batch.items()}
        with torch.inference_mode():
            logits = model(**batch).logits[:, -1, :].float()
        yes = torch.logsumexp(logits[:, yes_ids], dim=-1)
        no = torch.logsumexp(logits[:, no_ids], dim=-1)
        scores[start:start + len(yes)] = (yes - no).cpu().numpy()
        print(f'instruct {start + len(yes)}/{len(prompts)}', flush=True)
    del model, tokenizer
    torch.cuda.empty_cache(); gc.collect()
    return scores


def synthetic_scores(model_dir, usages, definitions):
    import torch
    manifest = json.loads((Path(model_dir) / 'model_manifest.json').read_text(encoding='utf-8'))
    model = CrossEncoder(manifest['spec'], manifest['config'], 42)
    model._load_model_state(torch.load(Path(model_dir) / 'weights.pt', map_location='cpu', weights_only=True))
    try:
        examples = [dict(word=row['word'],
                         left={key: value for key, value in row.items() if key != 'definition'},
                         right=definitions[row['word']], target=0, weight=1.)
                    for row in usages]
        return np.asarray(model.predict(examples))
    finally:
        model.close()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data', type=Path, default=ROOT / 'dev' / 'SV')
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--instruct-model', default='Qwen/Qwen2.5-7B-Instruct')
    parser.add_argument('--synthetic-model', type=Path, default=ROOT / 'models' / 'synthetic_pair_large')
    parser.add_argument('--weight-instruct', type=float, default=0.7)
    parser.add_argument('--quantile', type=float, default=0.3)
    parser.add_argument('--max-length', type=int, default=512)
    parser.add_argument('--batch-size', type=int, default=4)
    parser.add_argument('--language', default='SV')
    parser.add_argument('--gold', type=Path)
    parser.add_argument('--validate', action='store_true')
    args = parser.parse_args()

    usages = read_jsonl(args.data / 'usages.jsonl')
    definitions = {row['word']: row['definition'] for row in read_jsonl(args.data / 'definitions.jsonl')}
    instruct = instruct_scores(args.instruct_model, usages, definitions,
                               args.max_length, args.batch_size)
    synthetic = synthetic_scores(args.synthetic_model, usages, definitions)

    by_word = defaultdict(list)
    for index, row in enumerate(usages):
        by_word[row['word']].append(index)
    labels = np.zeros(len(usages), dtype=int)
    for indices in by_word.values():
        indices = np.asarray(indices)
        vi, vs = instruct[indices], synthetic[indices]
        zi = (vi - vi.mean()) / (vi.std() or 1.)
        zs = (vs - vs.mean()) / (vs.std() or 1.)
        combined = args.weight_instruct * zi + (1 - args.weight_instruct) * zs
        count = max(1, min(len(indices), int(round(args.quantile * len(indices)))))
        labels[indices[np.argsort(combined)[-count:]]] = 1

    args.output.mkdir(parents=True, exist_ok=True)
    prediction = args.output / f'{args.language}_subtask2.jsonl'
    with prediction.open('w', encoding='utf-8') as handle:
        for row, label in zip(usages, labels):
            handle.write(json.dumps({'word': row['word'], 'sentence_id': row['sentence_id'],
                                     'label': int(label)}, ensure_ascii=False) + '\n')
    print(f'{prediction} ({len(usages)} rows, {int(labels.sum())} positive)')

    if args.validate:
        gold_root = args.gold or ROOT / 'dev'
        gold = {f"{row['word']};{row['sentence_id']}": int(row['label'])
                for row in read_jsonl(gold_root / 'SV' / 'subtask2.jsonl')}
        grouped = defaultdict(list)
        for row, label in zip(usages, labels):
            grouped[row['word']].append((gold[f"{row['word']};{row['sentence_id']}"], int(label)))
        score = float(np.mean([
            f1_score([g for g, _ in pairs], [p for _, p in pairs], average='macro', zero_division=0)
            for pairs in grouped.values()]))
        submission = args.output / 'validation.zip'
        with zipfile.ZipFile(submission, 'w') as bundle:
            bundle.writestr(f'{args.language}_subtask1.jsonl',
                            '\n'.join(json.dumps({'word': row['word'], 'sentence_id': row['sentence_id'],
                                                  'label': [0]}) for row in usages))
            bundle.writestr(f'{args.language}_subtask2.jsonl', prediction.read_text(encoding='utf-8'))
        results = args.output / 'official_results.json'
        official = ROOT / 'third_party' / 'semeval2027_task3_official'
        subprocess.run([sys.executable, '-X', 'utf8', str(official / 'evaluation.py'),
                        str(submission), str(gold_root), '-o', str(results)],
                       cwd=official, check=True, capture_output=True, text=True)
        report = json.loads(results.read_text(encoding='utf-8'))
        print('official S2', report['results']['subtask2']['SV'], 'direct', score)


if __name__ == '__main__':
    main()