"""Build the final SV submission from an S1 final refit and the synthetic S2 model.

    PYTHONPATH=src python -X utf8 scripts/run_final_export.py \
        --s1-experiment S1-02 --input dev/SV --output outputs/final_submission --validate

The S1 side runs a fresh OOF experiment (needed to bind a final refit), refits on
all dev words and predicts the requested input.  The S2 side scores each usage
against its word's definition with the synthetic cross-lingual pair model and
keeps the top ``--quantile`` fraction per word.
"""
import argparse
import json
import subprocess
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

from semeval_task3.artifacts import export_submission
from semeval_task3.pipeline import predict_final, refit, run_experiment, smoke
from semeval_task3.runtime import load_json
from semeval_task3.s2_ensemble import (combine_labels, gguf_scores, instruct_scores, otsu_labels,
                                       synthetic_scores, top_quantile_labels)
from semeval_task3.training import CrossEncoder

ROOT = Path(__file__).resolve().parents[1]


def read_jsonl(path):
    return [json.loads(line) for line in Path(path).read_text(encoding='utf-8').splitlines() if line.strip()]


def synthetic_predictions(model_dir, usages, definitions, quantile):
    manifest = json.loads((Path(model_dir) / 'model_manifest.json').read_text(encoding='utf-8'))
    import torch
    model = CrossEncoder(manifest['spec'], manifest['config'], 42)
    model._load_model_state(torch.load(Path(model_dir) / 'weights.pt', map_location='cpu', weights_only=True))
    try:
        examples = [dict(word=row['word'],
                         left={key: value for key, value in row.items() if key != 'definition'},
                         right=definitions[row['word']], target=0, weight=1.)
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
        count = max(1, min(len(indices), int(round(quantile * len(indices)))))
        labels[indices[np.argsort(scores[indices])[-count:]]] = 1
    return [dict(word=row['word'], sentence_id=row['sentence_id'], label=int(label))
            for row, label in zip(usages, labels)]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--s1-experiment', default='S1-02')
    parser.add_argument('--input', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--s2-model', type=Path, default=ROOT / 'models' / 'synthetic_pair_large')
    parser.add_argument('--quantile', type=float, default=0.3)
    parser.add_argument('--s2-mode', choices=['synthetic', 'ensemble', 'instruct', 'gguf'],
                        default='synthetic')
    parser.add_argument('--prompt-style', choices=['direct', 'minimal'], default='minimal')
    parser.add_argument('--threshold-rule', choices=['quantile', 'otsu'], default='quantile')
    parser.add_argument('--otsu-exponent', type=float, default=None,
                        help='Otsu on sign-preserving power scores (e.g. 0.6)')
    parser.add_argument('--instruct-model', default='Qwen/Qwen2.5-7B-Instruct')
    parser.add_argument('--gguf-model', type=Path,
                        help='GGUF file for --s2-mode gguf (llama.cpp)')
    parser.add_argument('--n-gpu-layers', type=int, default=-1)
    parser.add_argument('--weight-instruct', type=float, default=0.7)
    parser.add_argument('--objective', default=None,
                        choices=['bcubed_f1', 'spearman_1b', 'combined'])
    parser.add_argument('--weight-1b', type=float, default=None)
    parser.add_argument('--language', default='SV')
    parser.add_argument('--validate', action='store_true')
    parser.add_argument('--gold', type=Path)
    args = parser.parse_args()
    if args.otsu_exponent is not None and args.threshold_rule != 'otsu':
        parser.error('--otsu-exponent requires --threshold-rule otsu')
    if args.otsu_exponent is not None and args.s2_mode not in ('gguf', 'instruct'):
        parser.error('--otsu-exponent requires --s2-mode gguf or instruct')

    project = ROOT
    config = json.loads((project / 'configs' / 'sv.yaml').read_text(encoding='utf-8'))
    config.update(data_dir=str(project / 'dev' / 'SV'),
                  subset_dir=str(project / 'input_data_development'),
                  persistent_dir=str(args.output / 'runs'),
                  cache_dir=str(args.output / 'cache'))
    if args.objective:
        config['induction']['objective'] = args.objective
    if args.weight_1b is not None:
        config['induction']['combination_weights'] = dict(bcubed_f1=1 - args.weight_1b,
                                                          spearman_1b=args.weight_1b)
    if args.s1_experiment not in ('S1-00',):
        smoke(config)
    oof = Path(run_experiment(config, args.s1_experiment))
    final = refit(config, experiment_id=args.s1_experiment, selected_run=oof)
    incoming, pred1 = predict_final(final, args.input)

    definitions = {row['word']: row['definition']
                   for row in read_jsonl(Path(args.input) / 'definitions.jsonl')}
    if args.s2_mode == 'gguf':
        if args.gguf_model is None:
            parser.error('--s2-mode gguf requires --gguf-model')
        scores = gguf_scores(args.gguf_model, incoming.rows, definitions,
                             prompt_style=args.prompt_style,
                             n_gpu_layers=args.n_gpu_layers)
    elif args.s2_mode == 'instruct':
        scores = instruct_scores(args.instruct_model, incoming.rows, definitions,
                                 prompt_style=args.prompt_style)
    elif args.s2_mode == 'ensemble':
        instruct = instruct_scores(args.instruct_model, incoming.rows, definitions)
        synthetic = synthetic_scores(Path(args.s2_model), incoming.rows, definitions)
        pred2 = combine_labels(incoming.rows, instruct, synthetic,
                               args.weight_instruct, args.quantile)
    else:
        synthetic = synthetic_scores(Path(args.s2_model), incoming.rows, definitions)
        pred2 = top_quantile_labels(incoming.rows, synthetic, args.quantile)
    if args.s2_mode in ('gguf', 'instruct'):
        pred2 = (otsu_labels(incoming.rows, scores, args.otsu_exponent)
                 if args.threshold_rule == 'otsu'
                 else top_quantile_labels(incoming.rows, scores, args.quantile))
    archive = export_submission(incoming.rows, pred1, pred2, args.output, args.language)
    print(archive)
    effective_rule = args.threshold_rule if args.s2_mode in ('gguf', 'instruct') else 'quantile'
    summary = dict(s1_experiment=args.s1_experiment, s1_run=str(oof), s1_final=str(final),
                   s2_mode=args.s2_mode, s2_model=str(args.s2_model),
                   s2_instruct_model=args.instruct_model if args.s2_mode in ('ensemble', 'instruct') else None,
                   s2_gguf_model=str(args.gguf_model) if args.s2_mode == 'gguf' else None,
                   s2_n_gpu_layers=args.n_gpu_layers if args.s2_mode == 'gguf' else None,
                   s2_prompt_style=args.prompt_style if args.s2_mode in ('gguf', 'instruct') else None,
                   s2_threshold_rule=effective_rule,
                   s2_otsu_exponent=args.otsu_exponent if effective_rule == 'otsu' else None,
                   s2_weight_instruct=args.weight_instruct if args.s2_mode == 'ensemble' else None,
                   s2_quantile=args.quantile, rows=len(incoming.rows), archive=str(archive))
    (Path(args.output) / 'final_manifest.json').write_text(json.dumps(summary, indent=2), encoding='utf-8')

    if args.validate:
        gold = Path(args.gold or project / 'dev').resolve()
        results = (Path(args.output) / 'official_results.json').resolve()
        official = project / 'third_party' / 'semeval2027_task3_official'
        subprocess.run([sys.executable, '-X', 'utf8', str(official / 'evaluation.py'),
                        str(Path(archive).resolve()), str(gold), '-o', str(results)],
                       cwd=official, check=True, capture_output=True, text=True)
        print(json.dumps(json.loads(results.read_text(encoding='utf-8'))['results'], indent=2))


if __name__ == '__main__':
    main()