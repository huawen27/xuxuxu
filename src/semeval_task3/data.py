"""Strict, ordered, read-only data ingestion."""
import json
from collections import Counter, defaultdict
from dataclasses import dataclass
from pathlib import Path


def key(row):
    return row['word'], row['sentence_id']


def read_jsonl(path):
    with Path(path).open(encoding='utf-8-sig') as handle:
        return [json.loads(line) for line in handle if line.strip()]


def unique(rows):
    result = {}
    for row in rows:
        k = key(row)
        if k in result:
            raise ValueError(f'Duplicate key: {k}')
        result[k] = row
    return result


def target_view(row, opening='<t>', closing='</t>'):
    text, start, end = row['text'], int(row['start']), int(row['end'])
    if not 0 <= start < end <= len(text):
        raise ValueError(f'Invalid target span: {key(row)}')
    return text[:start] + opening + text[start:end] + closing + text[end:]


@dataclass
class Dataset:
    rows: list
    definitions: dict

    @property
    def words(self):
        return sorted({r['word'] for r in self.rows})

    def select(self, words):
        words = set(words)
        return Dataset([r for r in self.rows if r['word'] in words], {w:d for w,d in self.definitions.items() if w in words})

    def unlabeled(self):
        return Dataset([{k:v for k,v in r.items() if k not in ('label1','label2','label')} for r in self.rows], dict(self.definitions))


def load_dataset(directory, labels=False):
    p = Path(directory)
    rows = read_jsonl(p/'usages.jsonl')
    if not rows:
        raise ValueError('Empty input')
    unique(rows)
    definitions = {}
    for r in read_jsonl(p/'definitions.jsonl'):
        if r['word'] in definitions or not r['definition'].strip():
            raise ValueError('Duplicate/empty definition')
        definitions[r['word']] = r['definition']
    for r in rows:
        if any(type(r.get(f)) is not str or not r[f] for f in ('word','sentence_id','text','period_label')):
            raise ValueError(f'Missing text/key/period: {r}')
        for field in ('start','end'):
            value = r[field]
            if type(value) is bool or (type(value) is not int and not (isinstance(value,str) and value.isdecimal())):
                raise ValueError('Positions must be integers or decimal strings')
            r[field] = int(value)
        target_view(r)
        if r['word'] not in definitions:
            raise ValueError(f'Missing definition: {r["word"]}')
    if labels:
        for task in (1,2):
            lookup = unique(read_jsonl(p/f'subtask{task}.jsonl'))
            if set(lookup) != set(unique(rows)):
                raise ValueError(f'Label key coverage mismatch: subtask{task}')
            for r in rows:
                gold = lookup[key(r)]
                if 'period_label' in gold and gold['period_label'] != r['period_label']:
                    raise ValueError('Label period mismatch')
                label = gold['label']
                if task == 1:
                    if not isinstance(label,list) or not label or any(type(x) is not int for x in label) or len(set(label)) != len(label):
                        raise ValueError('Invalid sense labels')
                elif type(label) is not int or label not in (0,1):
                    raise ValueError('Invalid binary label')
                r[f'label{task}'] = label
    return Dataset(rows, definitions)


def audit(ds, subset=None):
    periods = sorted({r['period_label'] for r in ds.rows})
    counts = Counter((r['word'],r['period_label']) for r in ds.rows)
    duplicates = defaultdict(list)
    fragments = Counter()
    for r in ds.rows:
        duplicates[r['text']].append(list(key(r)))
        fragments[r['text'][r['start']:r['end']]] += 1
    report = {'usages':len(ds.rows),'words':len(ds.words),'periods':len(periods),
              'definitions':len(ds.definitions),'multi_label':sum(len(r.get('label1',[]))>1 for r in ds.rows),
              'period_order':periods,'target_fragments':dict(fragments),
              'duplicate_texts':[v for v in duplicates.values() if len(v)>1],
              'by_word':{w:{'count':sum(counts[w,p] for p in periods),
                            'positive_ratio':sum(r.get('label2',0) for r in ds.rows if r['word']==w)/sum(counts[w,p] for p in periods),
                            'period_counts':{p:counts.get((w,p)) for p in periods}} for w in ds.words}}
    if subset:
        parent = unique(ds.rows)
        if not set(unique(subset.rows)) <= set(parent):
            raise ValueError('Small input contains unknown keys')
        fields = ('text','start','end','period_label')
        if any(any(r[f] != parent[key(r)][f] for f in fields) for r in subset.rows):
            raise ValueError('Same key has inconsistent usage')
        report['subset_overlap'] = len(subset.rows)
    return report
