"""Generate a Kaggle script kernel for one experiment.

    python kaggle/build_kernel.py --name s2-armB --task s2 --arm B --epochs 4
    python kaggle/build_kernel.py --name s1-01 --task s1 --experiment-id S1-01

The generated directory is pushed with ``kaggle/run_kernel.py``.
"""
import argparse
import json
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
BUILD = ROOT / 'kaggle' / 'build' / 'kernels'
DATASET_ID = 'wenhua1996/semeval-task3-sv'
USERNAME = DATASET_ID.split('/')[0]


TEMPLATE = '''\
import json
import os
import shutil
import subprocess
import sys
import traceback
from pathlib import Path

PARAMS = {params}

CANDIDATES = [Path('/kaggle/input/datasets/wenhua1996/semeval-task3-sv'),
              Path('/kaggle/input/semeval-task3-sv')]
DATASET = next((path for path in CANDIDATES if path.is_dir()), None)
if DATASET is None:
    raise RuntimeError('Dataset not mounted: ' + repr(sorted(str(p) for p in Path('/kaggle/input').rglob('*')[:20])))
INPUT = DATASET / 'project' if (DATASET / 'project' / 'src').is_dir() else DATASET
PROJECT = DATASET
OUTPUT_ROOT = Path('/kaggle/temp/outputs')
RESULTS = Path('/kaggle/working/results')


def run_command(command, log):
    command = [str(item) for item in command]
    log.write('$ ' + ' '.join(command) + '\\n')
    log.flush()
    environment = dict(os.environ)
    environment['PYTHONPATH'] = str(PROJECT / 'src') + os.pathsep + os.environ.get('PYTHONPATH', '')
    process = subprocess.Popen(command, cwd=PROJECT, env=environment, stdout=subprocess.PIPE,
                               stderr=subprocess.STDOUT, text=True, bufsize=1)
    for line in process.stdout:
        sys.stdout.write(line)
        sys.stdout.flush()
        log.write(line)
        log.flush()
    code = process.wait()
    if code:
        raise RuntimeError('Command failed with exit code %d: %s' % (code, command))


def prepare():
    RESULTS.mkdir(parents=True, exist_ok=True)
    OUTPUT_ROOT.mkdir(parents=True, exist_ok=True)
    os.chdir(PROJECT)
    os.environ.setdefault('HF_HOME', '/kaggle/temp/hf')
    os.environ.setdefault('TOKENIZERS_PARALLELISM', 'false')
    os.environ.setdefault('KAGGLE_KERNEL_RUN_TYPE', 'Batch')


def run_s2(log, stage='train'):
    base = OUTPUT_ROOT / 'sv_subtask2'
    command = [sys.executable, '-X', 'utf8', 'scripts/run_s2_processing.py', stage,
               '--project', PROJECT, '--output', base,
               '--protocol', PARAMS['protocol'], '--arm', PARAMS['arm'],
               '--candidate', PARAMS['candidate'], '--seed', PARAMS['seed'],
               '--epochs', PARAMS['epochs'],
               '--learning-rates', *PARAMS['learning_rates'],
               '--decision-rule', PARAMS['decision_rule']]
    if PARAMS.get('init_adapter'):
        command += ['--init-adapter', PARAMS['init_adapter']]
    run_command(command, log)
    target = base / PARAMS['protocol'] / PARAMS['arm']
    archive = target / 'sv-processing-analysis.zip'
    if archive.exists():
        shutil.copy2(archive, RESULTS / archive.name)
    audit = target / 'data_audit.json'
    if audit.exists():
        shutil.copy2(audit, RESULTS / audit.name)


def run_s2_model(log):
    base = OUTPUT_ROOT / 'sv_subtask2'
    command = [sys.executable, '-X', 'utf8', 'scripts/run_s2_lora_model.py',
               '--project', PROJECT, '--output', base / PARAMS['candidate'],
               '--candidate', PARAMS['candidate'], '--seed', PARAMS['seed'],
               '--epochs', PARAMS['epochs'],
               '--learning-rates', *PARAMS['learning_rates']]
    run_command(command, log)
    archive = base / PARAMS['candidate'] / (PARAMS['candidate'] + '-analysis.zip')
    if archive.exists():
        shutil.copy2(archive, RESULTS / archive.name)


def run_syn_pair(log):
    pairs = Path('/kaggle/temp/synthetic_pairs')
    model = Path('/kaggle/temp/synthetic_pair')
    run_command([sys.executable, '-X', 'utf8', 'scripts/prepare_synthetic.py',
                 '--sentences', PROJECT / 'data' / 'synthetic' / 'sentences.pkg',
                 '--output', pairs, '--pos-per-word', '20', '--neg-per-word', '20'], log)
    run_command([sys.executable, '-X', 'utf8', 'scripts/train_synthetic_pairs.py',
                 '--pairs', pairs, '--output', model,
                 '--model', PARAMS['model'], '--epochs', PARAMS['epochs']], log)
    run_command([sys.executable, '-X', 'utf8', 'scripts/evaluate_synthetic_on_sv.py',
                 '--model', model, '--data', PROJECT / 'dev' / 'SV',
                 '--output', RESULTS / 'synthetic_sv_eval.json'], log)
    shutil.copytree(model, RESULTS / 'synthetic_pair', dirs_exist_ok=True)
    shutil.copy2(pairs / 'stats.json', RESULTS / 'synthetic_pairs_stats.json')


def run_syn_eval(log):
    run_command([sys.executable, '-X', 'utf8', 'scripts/evaluate_synthetic_on_sv.py',
                 '--model', PROJECT / 'models' / PARAMS['model'],
                 '--data', PROJECT / 'dev' / 'SV',
                 '--output', RESULTS / 'synthetic_sv_eval.json'], log)


def run_syn_export(log):
    run_command([sys.executable, '-X', 'utf8', 'scripts/export_synthetic_s2.py',
                 '--model', PROJECT / 'models' / PARAMS['model'],
                 '--data', PROJECT / 'dev' / 'SV',
                 '--output', RESULTS / 'synthetic_submission', '--validate'], log)


def run_final(log):
    command = [sys.executable, '-X', 'utf8', 'scripts/run_final_export.py',
               '--s1-experiment', PARAMS['experiment_id'],
               '--input', PROJECT / 'dev' / 'SV',
               '--output', RESULTS / 'final_submission', '--validate']
    if PARAMS.get('objective'):
        command += ['--objective', PARAMS['objective']]
    if PARAMS.get('kclusters_only'):
        config['induction']['thresholds'] = []
        config['induction']['quantile_thresholds'] = []
        config['induction']['methods'] = []
    if PARAMS.get('pair_pretrained'):
        config['induction']['pair_pretrained'] = PARAMS['pair_pretrained']
    if PARAMS.get('split_singletons'):
        config['induction']['split_singletons'] = True
    if PARAMS.get('min_clusters') is not None:
        config['induction']['min_clusters'] = int(PARAMS['min_clusters'])
    if PARAMS.get('weight_1b') is not None:
        command += ['--weight-1b', str(PARAMS['weight_1b'])]
    run_command(command, log)


def run_instruct(log):
    packages = ['accelerate>=0.33']
    packages += ['gptqmodel>=2.0'] if PARAMS.get('load_mode') == 'awq' else ['bitsandbytes>=0.43']
    run_command([sys.executable, '-m', 'pip', 'install', '-q', *packages], log)
    run_command([sys.executable, '-X', 'utf8', 'scripts/instruct_s2.py',
                 '--model', PARAMS['model'], '--data', PROJECT / 'dev' / 'SV',
                 '--output', RESULTS / 'instruct_sv_eval.json',
                 '--scores', RESULTS / 'instruct_scores.jsonl',
                 '--max-length', PARAMS['max_length'],
                 '--batch-size', PARAMS['batch_size'],
                 '--prompt-style', PARAMS['prompt_style'],
                 '--load-mode', PARAMS['load_mode']], log)


def run_ensemble_s2(log):
    run_command([sys.executable, '-m', 'pip', 'install', '-q',
                 'bitsandbytes>=0.43', 'accelerate>=0.33'], log)
    run_command([sys.executable, '-X', 'utf8', 'scripts/export_ensemble_s2.py',
                 '--data', PROJECT / 'dev' / 'SV',
                 '--output', RESULTS / 'ensemble_submission',
                 '--instruct-model', PARAMS['model'],
                 '--synthetic-model', PROJECT / 'models' / 'synthetic_pair_large',
                 '--weight-instruct', PARAMS['weight_instruct'],
                 '--gold', PROJECT / 'dev', '--validate'], log)


def run_s1(log):
    sys.path.insert(0, str(PROJECT / 'src'))
    from semeval_task3.pipeline import run_experiment, smoke
    config = json.loads((PROJECT / 'configs' / 'sv.yaml').read_text(encoding='utf-8'))
    config.update(data_dir=str(PROJECT / 'dev' / 'SV'),
                  subset_dir=str(PROJECT / 'input_data_development'),
                  persistent_dir=str(OUTPUT_ROOT),
                  cache_dir=str(OUTPUT_ROOT / 'cache'),
                  run_frozen_baselines=True,
                  selected_experiments=[PARAMS['experiment_id']])
    if PARAMS.get('objective'):
        config['induction']['objective'] = PARAMS['objective']
    if PARAMS.get('kclusters_only'):
        config['induction']['thresholds'] = []
        config['induction']['quantile_thresholds'] = []
        config['induction']['methods'] = []
    if PARAMS.get('pair_pretrained'):
        config['induction']['pair_pretrained'] = PARAMS['pair_pretrained']
    if PARAMS.get('split_singletons'):
        config['induction']['split_singletons'] = True
    if PARAMS.get('min_clusters') is not None:
        config['induction']['min_clusters'] = int(PARAMS['min_clusters'])
    if PARAMS.get('weight_1b') is not None:
        weight = float(PARAMS['weight_1b'])
        config['induction']['combination_weights'] = dict(bcubed_f1=1 - weight, spearman_1b=weight)
    if PARAMS.get('smoke', True):
        smoke(config)
    path = Path(run_experiment(config, PARAMS['experiment_id'], seed=PARAMS['seed']))
    target = RESULTS / PARAMS['experiment_id']
    target.mkdir(exist_ok=True)
    for name in ('metrics.json', 'per_word_metrics.csv', 'errors.jsonl', 'cluster_summary.json',
                 'period_distributions.json', 'diagnostic_adjacent_jsd.json', 'manifest.json'):
        source = path / name
        if source.exists():
            shutil.copy2(source, target / name)
    for name in ('oof_predictions', 'selections'):
        source = path / name
        if source.exists():
            shutil.copytree(source, target / name, dirs_exist_ok=True)


def main():
    prepare()
    with (RESULTS / 'run.log').open('w', encoding='utf-8') as log:
        try:
            log.write(json.dumps(PARAMS, indent=2) + '\\n')
            run_command([sys.executable, '-m', 'pip', 'install', '-q',
                         'bcubed>=1.5,<2', 'peft>=0.14,<0.19'], log)
            if PARAMS['task'] == 's2':
                run_s2(log)
            elif PARAMS['task'] == 's2-model':
                run_s2_model(log)
            elif PARAMS['task'] == 's2-audit':
                run_s2(log, 'audit')
            elif PARAMS['task'] == 'syn-pair':
                run_syn_pair(log)
            elif PARAMS['task'] == 'syn-eval':
                run_syn_eval(log)
            elif PARAMS['task'] == 'syn-export':
                run_syn_export(log)
            elif PARAMS['task'] == 'final':
                run_final(log)
            elif PARAMS['task'] == 'instruct-s2':
                run_instruct(log)
            elif PARAMS['task'] == 'ensemble-s2':
                run_ensemble_s2(log)
            else:
                run_s1(log)
            (RESULTS / 'SUCCESS').write_text('ok', encoding='utf-8')
        except Exception:
            text = traceback.format_exc()
            print(text)
            (RESULTS / 'FAILED.txt').write_text(text, encoding='utf-8')
            log.write(text)
            log.flush()
            raise
    print('RESULTS', sorted(item.name for item in RESULTS.iterdir()))


if __name__ == '__main__':
    main()
'''


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--name', required=True)
    parser.add_argument('--task', choices=['s1', 's2', 's2-audit', 's2-model', 'syn-pair', 'syn-eval', 'syn-export', 'final', 'instruct-s2', 'ensemble-s2'], required=True)
    parser.add_argument('--experiment-id', default='S1-01')
    parser.add_argument('--arm', default='B', choices=['A', 'B', 'C', 'D'])
    parser.add_argument('--candidate', default='xlm-roberta-large')
    parser.add_argument('--model', default='xlm-roberta-base')
    parser.add_argument('--protocol', default='word_grouped', choices=['word_grouped', 'word_label'])
    parser.add_argument('--epochs', type=int, default=4)
    parser.add_argument('--learning-rates', nargs='+', type=float, default=[2e-5, 1e-4])
    parser.add_argument('--decision-rule', default='calibrated', choices=['raw', 'calibrated'])
    parser.add_argument('--seed', type=int, default=42)
    parser.add_argument('--init-adapter', default=None)
    parser.add_argument('--objective', default=None,
                        choices=['bcubed_f1', 'spearman_1b', 'combined'])
    parser.add_argument('--weight-1b', type=float, default=None)
    parser.add_argument('--min-clusters', type=int, default=None)
    parser.add_argument('--split-singletons', action='store_true')
    parser.add_argument('--pair-pretrained', default=None)
    parser.add_argument('--kclusters-only', action='store_true')
    parser.add_argument('--weight-instruct', type=float, default=0.7)
    parser.add_argument('--prompt-style', default='direct',
                        choices=['direct', 'definition_first', 'minimal'])
    parser.add_argument('--load-mode', default='bnb', choices=['bnb', 'awq'])
    parser.add_argument('--s2-mode', default=None, choices=['synthetic', 'ensemble'])
    parser.add_argument('--instruct-model', default='Qwen/Qwen2.5-7B-Instruct')
    parser.add_argument('--max-length', type=int, default=512)
    parser.add_argument('--batch-size', type=int, default=8)
    parser.add_argument('--no-smoke', action='store_true')
    args = parser.parse_args()

    name = args.name.lower()
    if not re.fullmatch(r'[a-z0-9][a-z0-9-]{0,40}', name):
        raise SystemExit('Kernel name must be lowercase letters, digits or hyphens')
    if args.task == 'ensemble-s2':
        params = dict(task='ensemble-s2', model=args.model,
                      weight_instruct=args.weight_instruct)
        experiment = 'ensemble-s2'
    elif args.task == 'instruct-s2':
        params = dict(task='instruct-s2', model=args.model,
                      max_length=args.max_length, batch_size=args.batch_size,
                      prompt_style=args.prompt_style, load_mode=args.load_mode)
        experiment = 'instruct-s2'
    elif args.task == 'final':
        params = dict(task='final', experiment_id=args.experiment_id,
                      objective=args.objective, weight_1b=args.weight_1b,
                      s2_mode=args.s2_mode, instruct_model=args.instruct_model,
                      weight_instruct=args.weight_instruct)
        experiment = 'final-' + args.experiment_id
    elif args.task == 'syn-export':
        params = dict(task='syn-export', model=args.model)
        experiment = 'syn-export'
    elif args.task == 'syn-eval':
        params = dict(task='syn-eval', model=args.model)
        experiment = 'syn-eval'
    elif args.task == 'syn-pair':
        params = dict(task='syn-pair', model=args.model, epochs=args.epochs)
        experiment = 'synthetic-pair'
    elif args.task == 's2-model':
        params = dict(task='s2-model', candidate=args.candidate, epochs=args.epochs,
                      learning_rates=[str(x) for x in args.learning_rates], seed=args.seed)
        experiment = args.candidate
    elif args.task == 's2-audit':
        params = dict(task='s2-audit', arm=args.arm, candidate=args.candidate,
                      protocol=args.protocol, epochs=args.epochs,
                      learning_rates=[str(x) for x in args.learning_rates],
                      decision_rule=args.decision_rule, seed=args.seed)
        experiment = f'audit-{args.arm}'
    elif args.task == 's2':
        params = dict(task='s2', arm=args.arm, candidate=args.candidate,
                      protocol=args.protocol, epochs=args.epochs,
                      learning_rates=[str(x) for x in args.learning_rates],
                      decision_rule=args.decision_rule, seed=args.seed,
                      init_adapter=args.init_adapter)
        experiment = f'{args.arm}-{args.candidate}'
    else:
        params = dict(task='s1', experiment_id=args.experiment_id, seed=args.seed,
                      smoke=not args.no_smoke, objective=args.objective, weight_1b=args.weight_1b,
                      min_clusters=args.min_clusters, split_singletons=args.split_singletons,
                      pair_pretrained=args.pair_pretrained, kclusters_only=args.kclusters_only)
        experiment = args.experiment_id

    directory = BUILD / name
    directory.mkdir(parents=True, exist_ok=True)
    (directory / 'run.py').write_text(TEMPLATE.format(params=repr(params)), encoding='utf-8')
    metadata = {
        'id': f'{USERNAME}/semeval-sv-{name}',
        'title': f'SemEval SV {name}',
        'code_file': 'run.py',
        'language': 'python',
        'kernel_type': 'script',
        'is_private': True,
        'enable_gpu': True,
        'enable_internet': True,
        'dataset_sources': [DATASET_ID],
        'competition_sources': [],
        'kernel_sources': [],
        'model_sources': [],
    }
    (directory / 'kernel-metadata.json').write_text(json.dumps(metadata, indent=2), encoding='utf-8')
    print(json.dumps({'name': name, 'kernel_id': metadata['id'], 'params': params}, indent=2))


if __name__ == '__main__':
    main()