"""Build the persisted word-grouped outer folds for a dataset directory.

    PYTHONPATH=src python -X utf8 scripts/build_word_folds.py --data dev/SV --output splits/SV/word_folds.json

Run this after replacing the 10-word dev data with the full 40-word Swedish
training set.  The S2 processing runner reads ``splits/SV/word_folds.json`` and
rejects folds that do not cover exactly the dataset words.
"""
import argparse
import json
from pathlib import Path

from semeval_task3.data import load_dataset
from semeval_task3.splits import check_folds, make_folds


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--folds', type=int, default=5)
    parser.add_argument('--seed', type=int, default=42)
    args = parser.parse_args()
    dataset = load_dataset(args.data, labels=True)
    folds = make_folds(dataset.words, n=args.folds, seed=args.seed)
    check_folds(dataset.words, folds)
    payload = dict(words=sorted(dataset.words), seed=args.seed, folds=folds)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(payload, indent=2), encoding='utf-8')
    print(f'{len(dataset.words)} words, {args.folds} folds -> {args.output}')
    for fold in folds:
        print(f"  fold {fold['id']}: valid={fold['valid']}")


if __name__ == '__main__':
    main()