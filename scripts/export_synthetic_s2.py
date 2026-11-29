"""Export Subtask 2 predictions with the synthetic cross-lingual pair model.

For every usage the model scores (usage, target definition); each word keeps the
top ``--quantile`` fraction (default 0.3, the best fixed rule on dev).  The
script writes ``{LANG}_subtask2.jsonl`` and can validate it with the official
evaluator when gold labels are available.

    PYTHONPATH=src python -X utf8 scripts/export_synthetic_s2.py \
        --model models/synthetic_pair_large --data dev/SV \
        --output outputs/submission_synthetic --validate
"""
import argparse
import json
import subprocess
import sys
import zipfile
from collections import defaultdict
from pathlib import Path

import numpy as np

from semeval_task3.training import CrossEncoder

ROOT = Path(__file__).resolve().parents[1]


def read_jsonl(path):
    return [json.loads(line) for line in Path(path).read_text(encoding='utf-8').splitlines() if line.strip()]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--model', type=Path, required=True)
    parser.add_argument('--data', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--language', default='SV')
    parser.add_argument('--quantile', type=float, default=0.3)
    parser.add_argument('--validate', action='store_true')
    parser.add_argument('--gold', type=Path)
    args = parser.parse_args()

    manifest = json.loads((args.model / 'model_manifest.json').read_text(encoding='utf-8'))
    import torch
    model = CrossEncoder(manifest['spec'], manifest['config'], 42)
    model._load_model_state(torch.load(args.model / 'weights.pt', map_location='cpu', weights_only=True))
    try:
        defs = {row['word']: row['definition'] for row in read_jsonl(args.data / 'definitions.jsonl')}
        usages = read_jsonl(args.data / 'usages.jsonl')
        examples = [dict(word=row['word'],
                         left={key: value for key, value in row.items() if key != 'definitions'},
                         right=defs[row['word']], target=0, weight=1.)
                    for row in usages]
        scores = np.asarray(model.predict(examples))
    finally:
        model.close()

    by_word = defaultdict(list)
    for index, row in enumerate(usages):
        by_word[row['word']].append(index)
    labels = np.zeros(len(usages), dtype=int)
    for indices in by_word.values():
        indices = np.asarray(indices)
        count = max(1, min(len(indices), int(round(args.quantile * len(indices)))))
        labels[indices[np.argsort(scores[indices])[-count:]]] = 1

    args.output.mkdir(parents=True, exist_ok=True)
    prediction_path = args.output / f'{args.language}_subtask2.jsonl'
    with prediction_path.open('w', encoding='utf-8') as handle:
        for row, label in zip(usages, labels):
            handle.write(json.dumps({'word': row['word'], 'sentence_id': row['sentence_id'],
                                     'label': int(label)}, ensure_ascii=False) + '\n')
    archive = args.output / f'{args.language}_subtask2.zip'
    with zipfile.ZipFile(archive, 'w') as bundle:
        bundle.write(prediction_path, prediction_path.name)
    print(f'{prediction_path} ({len(usages)} rows, {int(labels.sum())} positive)')
    print(archive)

    if args.validate:
        gold_root = args.gold or ROOT / 'dev'
        results = args.output / 'official_results.json'
        submission = args.output / 'validation.zip'
        with zipfile.ZipFile(submission, 'w') as bundle:
            bundle.writestr(f'{args.language}_subtask1.jsonl',
                            '\n'.join(json.dumps({'word': row['word'], 'sentence_id': row['sentence_id'],
                                                  'label': [0]}) for row in usages))
            bundle.writestr(f'{args.language}_subtask2.jsonl', prediction_path.read_text(encoding='utf-8'))
        official = ROOT / 'third_party' / 'semeval2027_task3_official'
        subprocess.run([sys.executable, '-X', 'utf8', str(official / 'evaluation.py'),
                        str(submission), str(gold_root), '-o', str(results)],
                       cwd=official, check=True, capture_output=True, text=True)
        report = json.loads(results.read_text(encoding='utf-8'))
        print(json.dumps(report['results']['subtask2'], indent=2))


if __name__ == '__main__':
    main()