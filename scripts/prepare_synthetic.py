"""Build same-sense / different-sense pairs from the synthetic English data.

The synthetic release has no definitions, so it is used as a cross-lingual
sense-matching signal: pairs of usages from the same sense are positives, pairs
from different senses are negatives.  Target spans are repaired by locating the
lemma in the sentence; rows whose target cannot be located are dropped.

    PYTHONPATH=src python -X utf8 scripts/prepare_synthetic.py \
        --sentences data/synthetic/sentences.pkg \
        --output data/synthetic/pairs --pos-per-word 20 --neg-per-word 20
"""
import argparse
import json
import random
import re
import zipfile
from collections import defaultdict
from pathlib import Path


def read_jsonl(archive, name):
    return [json.loads(line) for line in archive.read(name).decode('utf-8').splitlines() if line.strip()]


def locate(text, lemma):
    lowered = text.lower()
    target = lemma.lower()
    index = lowered.find(target)
    if index >= 0:
        return index, index + len(target)
    for match in re.finditer(r"[A-Za-z']+", text):
        token = match.group().lower()
        if len(token) >= 4 and (token.startswith(target[:4]) or target.startswith(token[:4])):
            return match.start(), match.end()
    return None


def usable_rows(word, rows):
    seen = set()
    result = []
    for index, row in enumerate(rows):
        text = row['text']
        if text in seen:
            continue
        span = locate(text, row['lemma'])
        if span is None:
            continue
        seen.add(text)
        result.append(dict(word=word, sentence_id=f"{word}-{row['sense_id']}-{index}",
                           text=text, start=span[0], end=span[1], pos=row.get('pos'),
                           year=row.get('year'), sense_id=row['sense_id']))
    return result


def word_pairs(word, rows, positives, negatives, rng, per_sense=8):
    by_sense = defaultdict(list)
    for row in rows:
        by_sense[row['sense_id']].append(row)
    by_sense = {sense: items for sense, items in by_sense.items() if len(items) >= 2}
    if len(by_sense) < 2:
        return [], []
    positive_pairs = []
    for sense, items in by_sense.items():
        for _ in range(min(per_sense, len(items))):
            left, right = rng.sample(items, 2)
            positive_pairs.append((left, right))
    negative_pairs = []
    senses = sorted(by_sense)
    for _ in range(positives):
        first, second = rng.sample(senses, 2)
        negative_pairs.append((rng.choice(by_sense[first]), rng.choice(by_sense[second])))
    rng.shuffle(positive_pairs)
    rng.shuffle(negative_pairs)
    positive_pairs = positive_pairs[:positives]
    negative_pairs = negative_pairs[:negatives]
    return positive_pairs, negative_pairs


def examples(word, positive_pairs, negative_pairs):
    result = []
    for target, pairs in ((1, positive_pairs), (0, negative_pairs)):
        for left, right in pairs:
            result.append(dict(word=word, left={k: v for k, v in left.items() if k != 'sense_id'},
                               right={k: v for k, v in right.items() if k != 'sense_id'},
                               target=target, weight=1.0, provenance='synthetic_en'))
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--sentences', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--pos-per-word', type=int, default=20)
    parser.add_argument('--neg-per-word', type=int, default=20)
    parser.add_argument('--per-sense', type=int, default=8)
    parser.add_argument('--valid-fraction', type=float, default=0.1)
    parser.add_argument('--seed', type=int, default=42)
    parser.add_argument('--limit-words', type=int)
    args = parser.parse_args()

    archive = zipfile.ZipFile(args.sentences)
    names = sorted(name for name in archive.namelist() if name.endswith('.jsonl'))
    if args.limit_words:
        names = names[:args.limit_words]
    rng = random.Random(args.seed)
    words = [name.split('/')[-1][:-6] for name in names]
    rng.shuffle(words)
    valid_words = set(words[:max(1, int(round(len(words) * args.valid_fraction)))])
    train, valid = [], []
    stats = dict(words=len(names), dropped_rows=0, words_without_pairs=0, senses=0)
    for name in names:
        word = name.split('/')[-1][:-6]
        rows = usable_rows(word, read_jsonl(archive, name))
        if not rows:
            stats['words_without_pairs'] += 1
            continue
        stats['senses'] += len({row['sense_id'] for row in rows})
        pairs, negatives = word_pairs(word, rows, args.pos_per_word, args.neg_per_word,
                                      rng, args.per_sense)
        built = examples(word, pairs, negatives)
        if not built:
            stats['words_without_pairs'] += 1
            continue
        (valid if word in valid_words else train).extend(built)
    args.output.mkdir(parents=True, exist_ok=True)
    for split, items in (('train', train), ('valid', valid)):
        path = args.output / f'pairs_{split}.jsonl'
        with path.open('w', encoding='utf-8') as handle:
            for item in items:
                handle.write(json.dumps(item, ensure_ascii=False) + '\n')
        print(f'{path}: {len(items)} pairs')
    stats.update(train_pairs=len(train), valid_pairs=len(valid),
                 valid_words=len(valid_words), seed=args.seed,
                 pos_per_word=args.pos_per_word, neg_per_word=args.neg_per_word)
    (args.output / 'stats.json').write_text(json.dumps(stats, indent=2), encoding='utf-8')
    print(json.dumps(stats, indent=2))


if __name__ == '__main__':
    main()