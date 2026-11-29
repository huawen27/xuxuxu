"""Fine-tune an XLM-R cross-encoder on synthetic English sense pairs.

    PYTHONPATH=src python -X utf8 scripts/train_synthetic_pairs.py \
        --pairs data/synthetic/pairs --output outputs/synthetic_pair \
        --model xlm-roberta-base --epochs 2

The saved directory can be passed as ``induction.pair_pretrained`` for S1-04/05
(zero-shot cross-lingual pair scoring) or as ``restore_dir`` for S2.
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np
from sklearn.metrics import roc_auc_score

from semeval_task3.runtime import atomic_json, environment, file_hash
from semeval_task3.training import CrossEncoder

MODELS = {
    'xlm-roberta-base': {'name': 'FacebookAI/xlm-roberta-base', 'revision': 'main'},
    'xlm-roberta-large': {'name': 'FacebookAI/xlm-roberta-large',
                          'revision': 'c23d21b0620b635a76227c604d44e43a9f0ee389'},
}


def read_pairs(path, limit=None):
    examples = []
    with Path(path).open(encoding='utf-8') as handle:
        for line in handle:
            if line.strip():
                examples.append(json.loads(line))
                if limit and len(examples) >= limit:
                    break
    return examples


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--pairs', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--model', choices=MODELS, default='xlm-roberta-base')
    parser.add_argument('--epochs', type=int, default=2)
    parser.add_argument('--learning-rate', type=float, default=2e-5)
    parser.add_argument('--max-length', type=int, default=256)
    parser.add_argument('--seed', type=int, default=42)
    parser.add_argument('--limit-train', type=int)
    parser.add_argument('--limit-valid', type=int)
    args = parser.parse_args()

    train = read_pairs(args.pairs / 'pairs_train.jsonl', args.limit_train)
    valid = read_pairs(args.pairs / 'pairs_valid.jsonl', args.limit_valid)
    if not train or not valid:
        raise SystemExit('Empty synthetic pair split')
    targets = np.asarray([example['target'] for example in valid])

    def metric(logits):
        pred = np.asarray(logits) >= 0
        accuracy = float((pred == targets).mean())
        try:
            auc = float(roc_auc_score(targets, logits))
        except ValueError:
            auc = 0.5
        return accuracy + 0.001 * auc

    spec = MODELS[args.model]
    config = dict(lora=True, loss='bce', amp_precision='fp16', retry_amp_overflow=True,
                  verify_classifier_grad=True, record_fit_resources=True,
                  max_length=args.max_length, learning_rate=args.learning_rate,
                  weight_decay=.01, max_epochs=args.epochs, early_stopping_patience=2,
                  effective_batch_size=16, micro_batch_size=4)
    args.output.mkdir(parents=True, exist_ok=True)
    model = CrossEncoder(spec, config, args.seed)
    try:
        history = model.fit(train, args.output, args.epochs, args.seed,
                            validation=valid, metric=metric, keep_model=True)
        logits = np.asarray(model.predict(valid))
    finally:
        model.close()
    pred = logits >= 0
    payload = dict(
        model=spec, config=config, seed=args.seed, epochs=args.epochs,
        train_pairs=len(train), valid_pairs=len(valid),
        accuracy=float((pred == targets).mean()),
        auc=float(roc_auc_score(targets, logits)) if len(set(targets)) > 1 else None,
        positive_rate=float(targets.mean()),
        history=history,
        environment=environment(),
        pairs_stats=(args.pairs / 'stats.json').read_text(encoding='utf-8')
        if (args.pairs / 'stats.json').exists() else None,
        source_hashes={'runner': file_hash(Path(__file__))},
    )
    atomic_json(args.output / 'synthetic_manifest.json', payload)
    print(json.dumps({key: payload[key] for key in
                      ('train_pairs', 'valid_pairs', 'accuracy', 'auc', 'positive_rate')}, indent=2))
    print(args.output)


if __name__ == '__main__':
    main()