"""Summarize a Subtask 2 analysis ZIP downloaded from Kaggle.

    PYTHONPATH=src python -X utf8 scripts/analyze_s2_run.py kaggle/outputs/s2-armc/results/sv-processing-analysis.zip

Prints the official score, per-word diagnostics, and the decision policy chosen
for each outer fold.  Works for both the new official-scorer runs and older
reference-scorer runs (the latter are labelled).
"""
import argparse
import json
import zipfile
from collections import Counter
from pathlib import Path


def read_json(archive, name):
    return json.loads(archive.read(name).decode('utf-8'))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('archive', type=Path)
    parser.add_argument('--json', type=Path)
    args = parser.parse_args()

    with zipfile.ZipFile(args.archive) as archive:
        names = archive.namelist()
        summary = read_json(archive, 'summary.json') if 'summary.json' in names else {}
        fold_files = sorted(name for name in names
                            if name.startswith('fold-') and name.endswith('/result.json'))
        folds = [read_json(archive, name) for name in fold_files]

    metrics = summary.get('metrics', {})
    official = summary.get('official_metrics') or {}
    scorer = summary.get('scorer', {})
    per_word = metrics.get('per_word', {})
    rules = []
    for fold in folds:
        selection = fold.get('selection', {})
        policy = selection.get('policy') or {'rule': 'global', 'threshold': selection.get('threshold')}
        rules.append(dict(fold=fold.get('fold'), rule=policy.get('rule'),
                          quantile=policy.get('quantile'), threshold=policy.get('threshold'),
                          inner_score=policy.get('inner_score', selection.get('inner_score'))))

    report = dict(
        archive=args.archive.name,
        scorer=scorer,
        evaluation_scope=summary.get('evaluation_scope'),
        official_subtask2_macro_f1=official.get('mean_word_f1_subtask2'),
        binary_f1=metrics.get('mean_word_f1'),
        macro_f1_reported=metrics.get('mean_word_macro_f1'),
        per_word={word: {key: item.get(key) for key in
                         ('n', 'positive_ratio', 'precision', 'recall', 'f1', 'macro_f1',
                          'predicted_positive_rate', 'raw_ap', 'calibrated_ap', 'error_types')}
                  for word, item in per_word.items()},
        fold_policies=rules,
        policy_counts=dict(Counter(item['rule'] for item in rules)),
    )
    print(f"scorer: {scorer.get('status')} {scorer.get('version')}")
    print(f"official subtask2 macro-F1: {report['official_subtask2_macro_f1']}")
    print(f"binary F1 (legacy): {report['binary_f1']}")
    print(f"scope: {report['evaluation_scope']}")
    print(f"policies: {report['policy_counts']}")
    print()
    print(f"{'word':10s} {'n':>4s} {'pos':>5s} {'macroF1':>7s} {'ppred':>6s} {'AP':>6s}  errors")
    def number(value, width, digits=3):
        return f"{'n/a':>{width}s}" if value is None else f"{value:{width}.{digits}f}"

    for word, item in report['per_word'].items():
        print(f"{word:10s} {item['n']:4d} {item['positive_ratio']:5.3f} "
              f"{number(item['macro_f1'], 7)} {number(item['predicted_positive_rate'], 6)} "
              f"{number(item['raw_ap'], 6)}  {';'.join(item['error_types'] or [])}")
    if args.json:
        args.json.parent.mkdir(parents=True, exist_ok=True)
        args.json.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding='utf-8')
        print(f'\n{args.json}')


if __name__ == '__main__':
    main()