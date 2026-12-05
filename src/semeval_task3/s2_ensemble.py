"""Inference helpers for the instruction-model + synthetic Subtask 2 ensemble."""
import gc
import json
import warnings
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


GGUF_MODES = {('en', 'yesno'), ('en', 'rating'), ('sv', 'ja_nej'), ('sv', 'rating')}
GGUF_ASSISTANT_SUFFIX = b'<|im_end|>\n<|im_start|>assistant\n'


def validate_gguf_mode(lang, answer):
    if (lang, answer) not in GGUF_MODES:
        supported = ', '.join(f'{language}+{mode}' for language, mode in sorted(GGUF_MODES))
        raise ValueError(f'Unsupported GGUF prompt/answer combination: lang={lang!r}, '
                         f'answer={answer!r}; supported: {supported}')


def gguf_chat_prompt(row, definition, prompt_style='minimal', lang='en', answer='yesno'):
    validate_gguf_mode(lang, answer)
    marked = marked_text(row)
    if lang == 'sv' and answer == 'rating':
        system = 'Du är en noggrann svensk lexikograf. Svara med en siffra från 1 till 5.'
        question = (f"Mening: {marked}\n"
                    f"Definition av {row['word']}: {definition}\n"
                    'På en skala från 1 till 5, hur väl används ordet i denna betydelse i meningen? '
                    '1 = inte denna betydelse, 5 = tydligt denna betydelse. Svara med en siffra.')
    elif lang == 'sv':
        system = 'Du är en noggrann svensk lexikograf. Svara bara ja eller nej.'
        question = (f"Mening: {marked}\n"
                    f"Definition av {row['word']}: {definition}\n"
                    'Används ordet i denna betydelse i meningen? Svara ja eller nej.')
    elif answer == 'rating':
        system = 'You are a careful Swedish lexicographer. Answer with a single digit from 1 to 5.'
        question = (f"Sentence: {marked}\n"
                    f"Definition of {row['word']}: {definition}\n"
                    'On a scale from 1 to 5, how well does the sentence use the word in this sense? '
                    '1 = not this sense, 5 = clearly this sense. Answer with one digit.')
    elif prompt_style == 'minimal':
        system = 'You are a careful Swedish lexicographer. Answer only yes or no.'
        question = (f"Sentence: {marked}\n"
                    f"Definition of {row['word']}: {definition}\n"
                    'Does the sentence use the word in this sense? Answer yes or no.')
    else:
        system = 'You are a careful Swedish lexicographer. Answer only yes or no.'
        question = (f"Target word: {row['word']}\n"
                    f"Definition: {definition}\n"
                    f"Sentence: {marked}\n"
                    'Does the use of the target word (marked with [[...]]) express the definition? '
                    'Answer yes or no.')
    return (f'<|im_start|>system\n{system}<|im_end|>\n'
            f'<|im_start|>user\n{question}<|im_end|>\n'
            '<|im_start|>assistant\n')


def _last_ids(llama, words):
    result = set()
    for word in words:
        ids = llama.tokenize(word.encode('utf-8'), add_bos=False, special=False)
        if ids:
            result.add(ids[-1])
    return sorted(result)


def _prompt_tokens(llama, prompt, max_length):
    tokens = list(llama.tokenize(prompt.encode('utf-8'), add_bos=False, special=True))
    if len(tokens) <= max_length:
        return tokens
    suffix = llama.tokenize(GGUF_ASSISTANT_SUFFIX, add_bos=False, special=True)
    keep = max(0, max_length - len(suffix))
    warnings.warn(f'GGUF prompt truncated from {len(tokens)} to {max_length} tokens; '
                  'the assistant turn is preserved', stacklevel=2)
    return (tokens[:keep] + suffix)[:max_length]


def _answer_ids(llama, answer):
    if answer == 'rating':
        return 'rating', {digit: _last_ids(llama, [str(digit), f' {digit}'])
                          for digit in range(1, 6)}
    if answer == 'ja_nej':
        return 'binary', (_last_ids(llama, ['ja', 'Ja', ' ja', ' Ja']),
                          _last_ids(llama, ['nej', 'Nej', ' nej', ' Nej']))
    return 'binary', (_last_ids(llama, ['yes', 'Yes', ' yes', ' Yes']),
                      _last_ids(llama, ['no', 'No', ' no', ' No']))


def gguf_scores(model_path, usages, definitions, max_length=512, n_gpu_layers=-1,
                prompt_style='minimal', lang='en', answer='yesno', limit=None):
    """Score usages with a GGUF model via llama.cpp.

    ``answer='yesno'``/``'ja_nej'`` return the yes/no log-odds difference;
    ``answer='rating'`` returns the expected 1-5 digit rating.
    """
    validate_gguf_mode(lang, answer)
    if limit is not None:
        if limit < 1:
            raise ValueError('limit must be a positive integer')
        usages = usages[:limit]

    from llama_cpp import Llama
    llama = Llama(model_path=str(model_path), n_ctx=max_length,
                  n_gpu_layers=n_gpu_layers, logits_all=True, verbose=False)
    kind, answer_ids = _answer_ids(llama, answer)
    if kind == 'rating':
        flat_ids = sorted({index for ids in answer_ids.values() for index in ids})
        positions = {digit: [flat_ids.index(index) for index in ids]
                     for digit, ids in answer_ids.items()}
    else:
        yes_ids, no_ids = answer_ids
        selected_ids = yes_ids + no_ids
    print(f'gguf {answer} ids {answer_ids}', flush=True)
    scores = np.zeros(len(usages), dtype=float)
    try:
        for index, row in enumerate(usages):
            prompt = gguf_chat_prompt(row, definitions[row['word']], prompt_style, lang, answer)
            tokens = _prompt_tokens(llama, prompt, max_length)
            llama.reset()
            llama.eval(tokens)
            logits_array = llama.scores
            if getattr(logits_array, 'ndim', 1) > 1:
                logits = logits_array[llama.n_tokens - 1]
            else:
                logits = logits_array[-1]
            if kind == 'rating':
                values = np.asarray(logits[flat_ids], dtype=float)
                probs = np.exp(values - values.max())
                probs /= probs.sum()
                scores[index] = sum(digit * probs[positions[digit]].sum()
                                    for digit in range(1, 6))
            else:
                values = np.asarray(logits[selected_ids], dtype=float)
                yes_values, no_values = values[:len(yes_ids)], values[len(yes_ids):]
                scores[index] = float(np.logaddexp.reduce(yes_values)
                                      - np.logaddexp.reduce(no_values))
            if (index + 1) % 25 == 0:
                print(f'gguf {index + 1}/{len(usages)}', flush=True)
    finally:
        llama.close()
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


def otsu_labels(usages, scores, exponent=None):
    from .decisions import otsu_threshold, transformed_otsu_threshold
    by_word = defaultdict(list)
    for index, row in enumerate(usages):
        by_word[row['word']].append(index)
    labels = np.zeros(len(usages), dtype=int)
    for indices in by_word.values():
        indices = np.asarray(indices)
        values = scores[indices]
        threshold = (transformed_otsu_threshold(values, exponent)
                     if exponent is not None else otsu_threshold(values))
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