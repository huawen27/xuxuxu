"""Inference helpers for the instruction-model + synthetic Subtask 2 ensemble."""
import gc
import json
from collections import defaultdict

import numpy as np


def marked_text(row):
    text = row['text']
    start, end = int(row['start']), int(row['end'])
    if not 0 <= start < end <= len(text):
        return text
    return text[:start] + '[[' + text[start:end] + ']]' + text[end:]


def instruct_scores(model_name, usages, definitions, max_length=512, batch_size=4, load_mode='bnb', prompt_style='direct'):
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig
    tokenizer = AutoTokenizer.from_pretrained(model_name)
    tokenizer.padding_side = 'left'
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    if load_mode == 'awq':
        model = AutoModelForCausalLM.from_pretrained(model_name, device_map='auto',
                                                     torch_dtype=torch.float16)
    else:
        quantization = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type='nf4',
                                          bnb_4bit_compute_dtype=torch.float16,
                                          bnb_4bit_use_double_quant=True)
        model = AutoModelForCausalLM.from_pretrained(model_name, quantization_config=quantization,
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
    prompts = []
    for row in usages:
        marked = marked_text(row)
        definition = definitions[row['word']]
        if prompt_style == 'minimal':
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
    from .training import CrossEncoder
    manifest = json.loads((model_dir / 'model_manifest.json').read_text(encoding='utf-8'))
    model = CrossEncoder(manifest['spec'], manifest['config'], 42)
    model._load_model_state(torch.load(model_dir / 'weights.pt', map_location='cpu',
                                       weights_only=True))
    try:
        examples = [dict(word=row['word'],
                         left={key: value for key, value in row.items() if key != 'definition'},
                         right=definitions[row['word']], target=0, weight=1.)
                    for row in usages]
        return np.asarray(model.predict(examples))
    finally:
        model.close()


def otsu_labels(usages, scores):
    from .decisions import otsu_threshold
    by_word = defaultdict(list)
    for index, row in enumerate(usages):
        by_word[row['word']].append(index)
    labels = np.zeros(len(usages), dtype=int)
    for indices in by_word.values():
        indices = np.asarray(indices)
        values = scores[indices]
        threshold = otsu_threshold(values)
        if threshold is None:
            threshold = float(np.median(values))
        labels[indices] = (values >= threshold).astype(int)
    return [dict(word=row['word'], sentence_id=row['sentence_id'], label=int(label))
            for row, label in zip(usages, labels)]


def top_quantile_labels(usages, scores, quantile):
    by_word = defaultdict(list)
    for index, row in enumerate(usages):
        by_word[row['word']].append(index)
    labels = np.zeros(len(usages), dtype=int)
    for indices in by_word.values():
        indices = np.asarray(indices)
        count = max(1, min(len(indices), int(round(quantile * len(indices)))))
        labels[indices[np.argsort(scores[indices])[-count:]]] = 1
    return [dict(word=row['word'], sentence_id=row['sentence_id'], label=int(label))
            for row, label in zip(usages, labels)]


def combine_labels(usages, instruct, synthetic, weight_instruct, quantile):
    by_word = defaultdict(list)
    for index, row in enumerate(usages):
        by_word[row['word']].append(index)
    labels = np.zeros(len(usages), dtype=int)
    for indices in by_word.values():
        indices = np.asarray(indices)
        left, right = instruct[indices], synthetic[indices]
        z_left = (left - left.mean()) / (left.std() or 1.)
        z_right = (right - right.mean()) / (right.std() or 1.)
        combined = weight_instruct * z_left + (1 - weight_instruct) * z_right
        count = max(1, min(len(indices), int(round(quantile * len(indices)))))
        labels[indices[np.argsort(combined)[-count:]]] = 1
    return [dict(word=row['word'], sentence_id=row['sentence_id'], label=int(label))
            for row, label in zip(usages, labels)]