"""Persisted word grouping, independent of model seeds."""
import random
from collections import Counter, defaultdict
from .data import key


def stratified_sample_folds(rows, n=5, seed=42):
    """Closed-vocabulary diagnostic: stratify usages by (word, label2)."""
    from sklearn.model_selection import StratifiedKFold
    if n < 2 or not rows:
        raise ValueError('At least two folds and nonempty labeled rows are required')
    if len(set(map(key, rows))) != len(rows):
        raise ValueError('Duplicate usage keys in sample folds')
    if any(type(r.get('label2')) is not int or r['label2'] not in (0, 1) for r in rows):
        raise ValueError('Sample stratification requires binary label2')
    buckets = Counter((r['word'], r['label2']) for r in rows)
    small = {str(k): count for k, count in buckets.items() if count < n}
    if small:
        raise ValueError(f'Word-label bucket smaller than {n} folds: {small}')
    codes = {bucket: i for i, bucket in enumerate(sorted(buckets))}
    strata = [codes[(r['word'], r['label2'])] for r in rows]
    splitter = StratifiedKFold(n_splits=n, shuffle=True, random_state=seed)
    assignments = [None]*len(rows)
    for i, (_, valid) in enumerate(splitter.split(range(len(rows)), strata)):
        for index in valid:
            assignments[index] = i
    # The same model input may have different sentence IDs. Co-locate these by
    # swapping singleton contexts from the same bucket; exact bucket sizes stay
    # unchanged. Reject unsatisfiable repairs instead of silently leaking text.
    contexts = defaultdict(list)
    for index, row in enumerate(rows):
        signature = ((row['word'], row['text'], row['start'], row['end'])
                     if all(k in row for k in ('text', 'start', 'end')) else key(row))
        contexts[signature].append(index)
    duplicates = sorted((g for g in contexts.values() if len(g) > 1), key=lambda g: (-len(g), g[0]))
    protected = {i for group in duplicates for i in group}
    for group in duplicates:
        if len({assignments[i] for i in group}) == 1:
            continue
        for anchor in sorted(range(n), key=lambda f: (-sum(assignments[i] == f for i in group), f)):
            moving = [i for i in group if assignments[i] != anchor]
            available = defaultdict(list)
            for i, bucket in enumerate(strata):
                if assignments[i] == anchor and i not in protected:
                    available[bucket].append(i)
            needed = Counter(strata[i] for i in moving)
            if any(len(available[bucket]) < count for bucket, count in needed.items()):
                continue
            for i in moving:
                partner = available[strata[i]].pop()
                assignments[partner], assignments[i] = assignments[i], anchor
            break
        else:
            raise ValueError('Cannot co-locate duplicate contexts while preserving word-label bucket sizes; '
                             'reduce folds or use word-grouped validation')
    return [dict(id=i, unit='sample', train=[j for j, f in enumerate(assignments) if f != i],
                 valid=[j for j, f in enumerate(assignments) if f == i]) for i in range(n)]


def fold_datasets(dataset, fold):
    """Resolve word folds or sample indices relative to this dataset only."""
    if fold.get('unit', 'word') == 'word':
        return dataset.select(fold['train']), dataset.select(fold['valid'])
    if fold['unit'] != 'sample':
        raise ValueError('Unknown fold unit')
    from .data import Dataset
    indices = fold['train'] + fold['valid']
    if (any(type(i) is not int for i in indices)
            or Counter(indices) != Counter(range(len(dataset.rows)))
            or not fold['train'] or not fold['valid']):
        raise ValueError('Invalid sample fold coverage or overlapping indices')
    def subset(chosen):
        rows = [dataset.rows[i] for i in chosen]
        words = {r['word'] for r in rows}
        return Dataset(rows, {w: d for w, d in dataset.definitions.items() if w in words})
    return subset(fold['train']), subset(fold['valid'])


def make_folds(words, n=5, seed=42):
    words = sorted(set(words))
    if n < 2 or len(words) < n:
        raise ValueError('Not enough distinct words for grouped validation')
    shuffled = words.copy()
    random.Random(seed).shuffle(shuffled)
    return [{'id':i,'train':[w for w in words if w not in shuffled[i::n]],'valid':sorted(shuffled[i::n])} for i in range(n)]


def inner_folds(train_words, n=4):
    return make_folds(train_words,n=n,seed=42)


def check_folds(words, folds):
    expected = set(words)
    seen = []
    for f in folds:
        tr, va = set(f['train']), set(f['valid'])
        if tr & va or tr | va != expected or not tr or not va:
            raise ValueError('Invalid grouped fold')
        seen += f['valid']
    if Counter(seen) != Counter(words):
        raise ValueError('Fold coverage mismatch')


def validate_oof(rows, predictions):
    expected, actual = Counter(map(key,rows)), Counter(map(key,predictions))
    if any(v != 1 for v in expected.values()) or expected != actual:
        raise ValueError('OOF/prediction keys must cover each input exactly once')


def ordered(rows, predictions):
    validate_oof(rows,predictions)
    lookup = {key(r):r for r in predictions}
    return [lookup[key(r)] for r in rows]
