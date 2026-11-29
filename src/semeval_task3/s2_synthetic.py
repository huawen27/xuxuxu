"""Word-scoped Swedish Subtask 2 generation, review, and training input."""

import csv
import io
import json
import random
import re
import unicodedata
from collections import Counter
from pathlib import Path

from .data import key
from .runtime import atomic_json, atomic_write, fingerprint, load_json, require_colab_gpu


PROMPT_VERSION = 1
REVIEW_VERSION = 1
MAX_ACCEPTED_PER_WORD = 6
REQUESTS_PER_WORD = 3
PAIRS_PER_REQUEST = 4
REFILL_REQUESTS = 6
REFILL_TARGET = 3
EXAMPLES_PER_LABEL = 3
GENERATION_PARAMETERS = {'max_new_tokens': 1200, 'temperature': .75, 'top_p': .9, 'top_k': 20,
                         'do_sample': True}
SOURCE_FIELDS = ('word', 'sentence_id', 'text', 'label2', 'start', 'end', 'period_label')
SIDES = ('positive', 'negative')
REVIEW_COLUMNS = ('candidate_id', 'word', 'definition', 'decision', *(
    f'{side}_{field}' for side in SIDES for field in ('text', 'form', 'start', 'end')
))


def _path(directory, stage, word):
    return Path(directory) / stage / f'{fingerprint(word)}.json'


def _source(row):
    return {field: row[field] for field in SOURCE_FIELDS}


def _source_index(rows):
    return {row['sentence_id']: fingerprint(_source(row)) for row in sorted(rows, key=key)}


def _examples(rows, seed):
    groups = {0: [], 1: []}
    for row in sorted(rows, key=key):
        label = row.get('label2')
        if type(label) is not int or label not in groups:
            raise ValueError(f'Invalid training source label for {key(row)}')
        groups[label].append(_source(row))
    if not all(groups.values()):
        return []
    rng = random.Random(seed)
    return [row for group in groups.values() for row in rng.sample(group, min(EXAMPLES_PER_LABEL, len(group)))]


def _forms(word, rows):
    surfaces = {word, *(r['text'][r['start']:r['end']] for r in rows)}
    return sorted({surface.casefold() for surface in surfaces
                   if re.fullmatch(r'[^\W\d_]+(?:[-’\'][^\W\d_]+)*', surface)})


def _prompt(word, definition, examples, forms, *, refill=False):
    sources = [dict(label=r['label2'], period=r['period_label'], text=r['text'],
                    form=r['text'][r['start']:r['end']]) for r in examples]
    payload = {'ord': word, 'betydelse': definition, 'ordformer': forms, 'träningsexempel': sources}
    if refill:
        return (
            'Skriv exakt ett par korta, självständiga och idiomatiska svenska meningar. '
            'I positive används ordet i den angivna betydelsen, som i exemplen med etikett 1. '
            'I negative används ordet i en tydligt annan etablerad betydelse eller användning, '
            'som i exemplen med etikett 0. Byt situation och formulering jämfört med exemplen. '
            'Välj samma ordform i båda meningarna. Den ska fungera grammatiskt och förekomma '
            'exakt en gång per mening. Skriv som i en vanlig svensk text, utan att förklara orden. '
            'Om du inte kan skriva båda meningarna, svara []. Svara enbart med en JSON-lista: '
            '[{"positive":{"text":"...","form":"..."},"negative":{"text":"...","form":"..."}}].\n\n'
            + json.dumps(payload, ensure_ascii=False)
        )
    return (
        f'Skriv {PAIRS_PER_REQUEST} nya par naturliga svenska meningar. Använd ordet i den angivna '
        'betydelsen i varje positiv mening (positive) och i en annan etablerad betydelse i varje '
        'svår negativ mening (negative). Exemplen med etikett 1 visar den angivna betydelsen. '
        'Exemplen med etikett 0 visar andra användningar. Kopiera inte exemplen och skapa inga '
        'källhänvisningar. Variera situation och meningsbyggnad. Håll stil och längd likartade '
        'inom varje par. Undvik metakommentarer om ord eller betydelser. Använd en ordform ur '
        'listan exakt en gång som ett fristående ord i varje mening. Fältet form ska vara det '
        'exakta ordet som står i meningen, inklusive eventuell stor bokstav. Svara enbart med '
        'en JSON-lista med detta format: '
        '[{"positive":{"text":"...","form":"..."},"negative":{"text":"...","form":"..."}}].\n\n'
        + json.dumps(payload, ensure_ascii=False)
    )


def _load_generator(model_name, revision):
    resources = require_colab_gpu()
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(model_name, revision=revision)
    model = AutoModelForCausalLM.from_pretrained(model_name, revision=revision, torch_dtype=torch.float16,
                                                 device_map={'': 'cuda:0'}).eval()

    def generate(prompt, seed):
        torch.manual_seed(seed)
        chat = tokenizer.apply_chat_template([{'role': 'user', 'content': prompt}],
                                             tokenize=False, add_generation_prompt=True)
        inputs = tokenizer(chat, return_tensors='pt', add_special_tokens=False).to(model.device)
        with torch.inference_mode():
            tokens = model.generate(**inputs, **GENERATION_PARAMETERS)
        return tokenizer.decode(tokens[0, inputs.input_ids.shape[-1]:], skip_special_tokens=True)

    return generate, {**resources, 'precision': 'fp16', 'batch_size': 1}


def _parse(response):
    response = response.strip()
    fenced = re.fullmatch(r'```(?:json)?\s*(.*?)\s*```', response, flags=re.DOTALL | re.IGNORECASE)
    if fenced:
        response = fenced[1]
    parsed = json.loads(response)
    if not isinstance(parsed, list):
        raise ValueError('Expected a list of generated pairs')
    return parsed


def _sentence(sentence, forms):
    if not isinstance(sentence, dict):
        return None
    text, form = sentence.get('text'), sentence.get('form')
    if (not isinstance(text, str) or not isinstance(form, str) or not text or not form
            or text != text.strip() or not 12 <= len(text) <= 500
            or any(char in text for char in '\t\r\n') or text[0] in '=+-@'
            or form.casefold() not in forms):
        return None
    occurrences = list(re.finditer(rf'(?<![\w-]){re.escape(form)}(?![\w-])', text, flags=re.IGNORECASE))
    if len(occurrences) != 1 or occurrences[0][0] != form:
        return None
    start, end = occurrences[0].span()
    return {'text': text, 'form': form, 'start': start, 'end': end}


def _text_signature(text):
    normalized = ' '.join(re.findall(r'[^\W_]+', unicodedata.normalize('NFKC', text).casefold()))
    return normalized, {normalized[i:i + 3] for i in range(max(0, len(normalized) - 2))}


def _near_duplicate(signature, references):
    text, trigrams = signature
    for other, other_trigrams in references:
        if text == other:
            return True
        total = len(trigrams) + len(other_trigrams)
        if total and 2 * min(len(trigrams), len(other_trigrams)) >= .9 * total:
            if 2 * len(trigrams & other_trigrams) >= .9 * total:
                return True
    return False


def _pair_signatures(pair, references):
    positive, negative = [_text_signature(pair[side]['text']) for side in SIDES]
    if (_near_duplicate(positive, references) or _near_duplicate(negative, references)
            or _near_duplicate(positive, [negative])):
        return None
    return positive, negative


def _generate_word(generate, prompt, forms, references, word, seed, settings):
    records = []
    counts = Counter()
    for request in range(settings['requests_per_word']):
        request_seed = (seed + request) % (2 ** 32)
        response = generate(prompt, request_seed)
        record = {'seed': request_seed, 'response': response, 'checks': []}
        records.append(record)
        try:
            proposals = _parse(response)
        except ValueError:
            counts['invalid_responses'] += 1
            continue
        for index, proposal in enumerate(proposals):
            counts['generated'] += 1
            pair = {side: _sentence(proposal.get(side), forms) for side in SIDES} if isinstance(proposal, dict) else {}
            signatures = _pair_signatures(pair, references) if pair and all(pair.values()) else None
            if index >= settings['pairs_per_request']:
                reason = 'request_limit'
            elif not pair or not all(pair.values()):
                reason = 'invalid_sentence_or_span'
            elif settings['prompt_version'] == 2 and pair['positive']['form'].casefold() != pair['negative']['form'].casefold():
                reason = 'different_target_forms'
            elif signatures is None:
                reason = 'near_duplicate'
            else:
                references.extend(signatures)
                candidate_id = 'syn-' + fingerprint([word, pair])
                counts['candidates'] += 1
                record['checks'].append({'candidate_id': candidate_id, **pair})
                continue
            counts[reason] += 1
            record['checks'].append({'reason': reason})
    return records, dict(counts)


def _verify_fit_source(manifest, word, definition, rows):
    sources = _source_index(rows)
    if (manifest['word'] != word or manifest['definition'] != definition
            or not manifest['source_rows'].items() <= sources.items()
            or any(sources.get(row['sentence_id']) != fingerprint(row) for row in manifest['examples'])):
        raise ValueError(f'Synthetic source or definition is outside this training fit for {word!r}')


def generate_for_training(dataset, directory: Path, model_name: str, revision: str, seed: int, *, refill=None):
    """Generate only the supplied fit's words, reusing completed per-word caches."""
    if not model_name or not re.fullmatch(r'[0-9a-f]{40}', revision):
        raise ValueError('Synthetic generator requires a model name and pinned 40-character revision')
    settings = {'model': model_name, 'revision': revision, 'seed': seed, 'prompt_version': PROMPT_VERSION,
                'parameters': GENERATION_PARAMETERS, 'requests_per_word': REQUESTS_PER_WORD,
                'pairs_per_request': PAIRS_PER_REQUEST}
    if refill is not None:
        settings.update(prompt_version=2, requests_per_word=REFILL_REQUESTS, pairs_per_request=1,
                        accepted_target=REFILL_TARGET)
    generator = None
    summary = {}
    for word in dataset.words:
        rows = [row for row in dataset.rows if row['word'] == word]
        definition = dataset.definitions[word]
        previous = {}
        carried = []
        origin = {}
        if refill is not None:
            previous_manifest, decisions = refill[word]
            _verify_fit_source(previous_manifest, word, definition, rows)
            previous = _candidates(previous_manifest)
            carried = [item for candidate_id, item in previous.items() if decisions[candidate_id] == 'accept']
            origin = {'refill_from': {'raw_id': fingerprint(previous_manifest),
                                      'review_id': fingerprint(decisions),
                                      'accepted_ids': [item['candidate_id'] for item in carried]}}
        path = _path(directory, 'raw', word)
        if path.exists():
            manifest = load_json(path)
            _verify_fit_source(manifest, word, definition, rows)
            if manifest['settings'] != settings or manifest.get('refill_from') != origin.get('refill_from'):
                raise ValueError(f'Synthetic generation settings changed for {word!r}. Use a new cache.')
        else:
            seed_scope = [seed, word] if refill is None else [seed, word, settings['prompt_version']]
            word_seed = int(fingerprint(seed_scope)[:8], 16)
            examples = _examples(rows, word_seed)
            forms = _forms(word, rows)
            manifest = {'word': word, 'definition': definition, 'settings': settings,
                        'source_rows': _source_index(rows), 'examples': examples, 'forms': forms,
                        'requests': [], 'counts': {}, 'resources': None, **origin}
            if refill is not None:
                print(f'{word}: {len(carried)} previously accepted; generating up to '
                      f'{REFILL_REQUESTS if len(carried) < REFILL_TARGET else 0} new pairs', flush=True)
            if len(carried) >= REFILL_TARGET:
                manifest['skip_reason'] = 'accepted_target_met'
            elif examples and forms:
                if generator is None:
                    generator, resources = _load_generator(model_name, revision)
                prompt = _prompt(word, definition, examples, forms, refill=refill is not None)
                references = [_text_signature(row['text']) for row in rows]
                references.extend(_text_signature(item[side]['text']) for item in previous.values() for side in SIDES)
                records, counts = _generate_word(generator, prompt, forms, references, word, word_seed, settings)
                manifest.update(requests=records, counts=counts, resources=resources, prompt=prompt)
            else:
                manifest['skip_reason'] = 'missing_binary_classes_or_target_forms'
            if carried:
                manifest['requests'].insert(0, {'checks': carried, 'raw_id': origin['refill_from']['raw_id']})
            atomic_json(path, manifest)
        summary[word] = manifest['counts']
    return summary


def _candidates(manifest):
    return {item['candidate_id']: item for request in manifest['requests'] for item in request['checks']
            if 'candidate_id' in item}


def _review_rows(directory):
    manifests = {}
    rows = {}
    for path in sorted((Path(directory) / 'raw').glob('*.json')):
        manifest = load_json(path)
        word = manifest['word']
        if path != _path(directory, 'raw', word):
            raise ValueError(f'Inconsistent raw file for {word!r}')
        manifests[word] = manifest
    for word, manifest in sorted(manifests.items()):
        for candidate_id, candidate in _candidates(manifest).items():
            row = {'candidate_id': candidate_id, 'word': word, 'definition': manifest['definition']}
            row.update({f'{side}_{field}': str(value) for side in SIDES for field, value in candidate[side].items()})
            rows[candidate_id] = row
    return manifests, rows


def _review_record(manifest, decisions):
    counts = Counter(decisions.values())
    return {'version': REVIEW_VERSION, 'word': manifest['word'], 'raw_id': fingerprint(manifest),
            'decisions': decisions, 'counts': {'generated': manifest['counts'].get('generated', 0),
            'candidates': len(decisions), 'accepted': counts['accept'], 'rejected': counts['reject'],
            'retained': min(counts['accept'], MAX_ACCEPTED_PER_WORD)}}


def _read_reviewed(directory, manifest, required):
    word = manifest['word']
    path = _path(directory, 'reviewed', word)
    if not path.exists():
        if required:
            raise ValueError(f'Missing completed synthetic review for {word!r}. Import the reviewed CSV.')
        return {}
    record = load_json(path)
    decisions = record.get('decisions', {})
    if (set(decisions) != set(_candidates(manifest)) or not set(decisions.values()) <= {'accept', 'reject'}
            or record != _review_record(manifest, decisions)):
        raise ValueError(f'Invalid or stale synthetic review for {word!r}')
    return decisions


def _audit_counts(manifests, decisions):
    counts = Counter({'words': len(manifests), 'generated': 0, 'candidates': 0, 'accepted': 0,
                      'rejected': 0, 'pending': 0, 'retained': 0})
    for word, manifest in manifests.items():
        word_counts = Counter(_review_record(manifest, decisions[word])['counts'])
        candidates = len(_candidates(manifest))
        word_counts['candidates'] = candidates
        word_counts['pending'] = candidates - len(decisions[word])
        counts.update(word_counts)
    return dict(counts)


def export_review_csv(directory: Path, csv_path: Path) -> dict[str, int]:
    """Export one UTF-8 CSV and prefill decisions already imported for these candidates."""
    manifests, rows = _review_rows(directory)
    decisions = {word: _read_reviewed(directory, manifest, required=False) or
                 dict.fromkeys(manifest.get('refill_from', {}).get('accepted_ids', []), 'accept')
                 for word, manifest in manifests.items()}
    content = io.StringIO(newline='')
    writer = csv.DictWriter(content, fieldnames=REVIEW_COLUMNS, quoting=csv.QUOTE_ALL)
    writer.writeheader()
    for candidate_id, row in rows.items():
        writer.writerow({**row, 'decision': decisions[row['word']].get(candidate_id, '')})
    atomic_write(csv_path, lambda handle: handle.write(content.getvalue().encode('utf-8-sig')))
    return _audit_counts(manifests, decisions)


def _read_review_csv(directory, csv_path):
    manifests, rows = _review_rows(directory)
    decisions = {word: {} for word in manifests}
    seen = set()
    with Path(csv_path).open(encoding='utf-8-sig', newline='') as handle:
        reader = csv.DictReader(handle)
        if sorted(reader.fieldnames or []) != sorted(REVIEW_COLUMNS):
            raise ValueError('Invalid synthetic review CSV columns')
        for row in reader:
            decision = (row.pop('decision') or '').strip().lower()
            candidate_id = row['candidate_id']
            if candidate_id in seen or row != rows.get(candidate_id):
                raise ValueError(f'Invalid immutable synthetic candidate fields: {candidate_id!r}')
            if decision not in {'accept', 'reject'}:
                raise ValueError(f'Expected an accept or reject decision for {candidate_id!r}')
            seen.add(candidate_id)
            decisions[row['word']][candidate_id] = decision
    if seen != set(rows):
        raise ValueError('Synthetic review CSV must include every exported candidate')
    return manifests, decisions


def refill_source(directory, csv_path):
    manifests, decisions = _read_review_csv(directory, csv_path)
    return {word: (manifest, decisions[word]) for word, manifest in manifests.items()}


def import_review_csv(directory: Path, csv_path: Path) -> dict[str, int]:
    """Require an explicit accept or reject for each candidate and record reviews by word."""
    manifests, decisions = _read_review_csv(directory, csv_path)
    for word, manifest in manifests.items():
        atomic_json(_path(directory, 'reviewed', word), _review_record(manifest, decisions[word]))
    return _audit_counts(manifests, decisions)


def _training_pair(candidate, word, forms, raw_id):
    candidate_id = candidate['candidate_id']
    sentences = {side: candidate[side] for side in SIDES}
    if candidate_id != 'syn-' + fingerprint([word, sentences]):
        raise ValueError(f'Synthetic candidate identity mismatch: {candidate_id}')
    result = []
    for side, label in zip(SIDES, (1, 0)):
        sentence = sentences[side]
        if _sentence(sentence, forms) != sentence:
            raise ValueError(f'Invalid synthetic target span in {candidate_id}')
        result.append({**sentence, 'word': word, 'label2': label, 'period_label': 'synthetic',
                       'sentence_id': f'{candidate_id}-{label}',
                       'provenance': {'candidate_id': candidate_id, 'raw_id': raw_id}})
    return tuple(result)


def reviewed_pairs(dataset, directory: Path) -> dict[str, list[tuple[dict, dict]]]:
    """Read and recheck completed records for the current fitting words only."""
    references = [_text_signature(row['text']) for row in dataset.rows]
    result = {}
    for word in dataset.words:
        path = _path(directory, 'raw', word)
        if not path.exists():
            raise ValueError(f'Missing synthetic candidates for fitting word {word!r}. Generate and review first.')
        manifest = load_json(path)
        rows = [row for row in dataset.rows if row['word'] == word]
        _verify_fit_source(manifest, word, dataset.definitions[word], rows)
        decisions = _read_reviewed(directory, manifest, required=True)
        raw_id = fingerprint(manifest)
        forms = _forms(word, rows)
        result[word] = []
        for candidate_id, candidate in _candidates(manifest).items():
            if decisions[candidate_id] == 'accept':
                pair = _training_pair(candidate, word, forms, raw_id)
                signatures = _pair_signatures(candidate, references)
                if signatures and len(result[word]) < MAX_ACCEPTED_PER_WORD:
                    references.extend(signatures)
                    result[word].append(pair)
    return result
