"""Offline simulation of the per-word decision policy on a saved analysis ZIP.

The old runs saved inner-OOF probabilities per outer fold.  This script chooses
a policy on those training-word scores with the official metric exactly as
``choose_policy`` does during training, applies it to the outer-fold scores,
and reports the resulting official score.  It approximates what the new
training run should produce without retraining.

    PYTHONPATH=src python -X utf8 scripts/simulate_policy.py 结果分析/sv-processing-analysis.zip
"""
import argparse
import json
import zipfile
from collections import defaultdict
from pathlib import Path

from sklearn.metrics import f1_score

from semeval_task3.evaluation import OfficialScorer
from semeval_task3.experiments import apply_decision, choose_policy

ROOT = Path(__file__).resolve().parents[1]
ADAPTER = ROOT / 'src' / 'semeval_task3' / 'official_adapter.py'
PACKAGE = ROOT / 'third_party' / 'semeval2027_task3_official' / 'official_package.pkg'
ALIGNMENT = ROOT / 'configs' / 'official_alignment.json'


def gold_labels(path):
    labels = {}
    for line in (path / 'subtask2.jsonl').read_text(encoding='utf-8').splitlines():
        if line.strip():
            row = json.loads(line)
            labels[(row['word'], row['sentence_id'])] = int(row['label'])
    return labels


def official(gold, rows):
    per_word = defaultdict(list)
    for row in rows:
        per_word[row['word']].append((gold[(row['word'], row['sentence_id'])], int(row['label'])))
    scores = {word: f1_score([g for g, _ in pairs], [p for _, p in pairs],
                             average='macro', zero_division=0)
              for word, pairs in per_word.items()}
    return float(sum(scores.values()) / len(scores)), scores


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('archive', type=Path)
    parser.add_argument('--value', choices=['probability', 'logit'], default='probability')
    parser.add_argument('--gold', type=Path, default=ROOT / 'dev' / 'SV')
    parser.add_argument('--output', type=Path)
    args = parser.parse_args()
    gold = gold_labels(args.gold)
    scorer = OfficialScorer(adapter=str(ADAPTER), package=str(PACKAGE),
                            version='official-2027-task3', alignment=str(ALIGNMENT))
    if scorer.status != 'official/aligned':
        raise ValueError('Scorer is not aligned')

    predicted = []
    folds = []
    with zipfile.ZipFile(args.archive) as archive:
        names = archive.namelist()
        for fold in range(5):
            selection = [name for name in names
                         if name.startswith(f'fold-{fold}/models/selection-')]
            scores_name = f'fold-{fold}/continuous_scores/calibrated/fold-{fold}.jsonl'
            if not selection or scores_name not in names:
                raise ValueError(f'fold {fold} is incomplete')
            selection = json.loads(archive.read(selection[0]))
            inner = selection['inner_oof']
            inner_rows = [dict(word=row['word'], sentence_id=row['sentence_id'],
                               label2=gold[(row['word'], row['sentence_id'])],
                               value=(row['raw_logit'] if args.value == 'logit'
                                      else row['probabilities'][0]))
                          for row in inner]
            policy = choose_policy(inner_rows, [row['value'] for row in inner_rows], scorer,
                                   names=('global', 'quantile', 'otsu', 'gmm'))
            outer_rows = [json.loads(line) for line in
                          archive.read(scores_name).decode('utf-8').splitlines() if line.strip()]
            for row in outer_rows:
                row['label2'] = gold[(row['word'], row['sentence_id'])]
                row['value'] = row['raw_logit'] if args.value == 'logit' else row['decision_score']
            labels = apply_decision(policy, outer_rows, [row['value'] for row in outer_rows])
            for row, label in zip(outer_rows, labels):
                predicted.append(dict(word=row['word'], sentence_id=row['sentence_id'],
                                      label=int(label)))
            folds.append(dict(fold=fold, policy=policy,
                              official=official(gold, [dict(row, label=label)
                                                       for row, label in zip(outer_rows, labels)])[0]))

    score, per_word = official(gold, predicted)
    payload = dict(archive=args.archive.name, value=args.value, folds=folds,
                   official_macro_f1=score, per_word=per_word)
    print(f'simulated official subtask2 macro-F1: {score:.4f}')
    for item in folds:
        policy = item['policy']
        print(f"  fold {item['fold']}: {policy['rule']} q={policy.get('quantile')} "
              f"threshold={policy.get('threshold')} inner={item['policy']['inner_score']:.4f} "
              f"outer={item['official']:.4f}")
    print('per word:', {word: round(value, 3) for word, value in sorted(per_word.items())})
    if args.output:
        args.output.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding='utf-8')
        print(args.output)


if __name__ == '__main__':
    main()