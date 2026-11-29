"""Run the metric-driven Swedish Subtask 2 stages in Colab."""
import argparse
import copy
from pathlib import Path
from time import monotonic
from zipfile import ZIP_DEFLATED, ZipFile

import numpy as np

from semeval_task3.encoding import pin_model
from semeval_task3.induction import apply_calibration
from semeval_task3.pipeline import dataset_hash, prepare, run_experiment, source_hash, summarize_seeds
from semeval_task3.runtime import atomic_json, atomic_write, environment, fingerprint, load_json, require_colab_gpu
from semeval_task3.s2_metrics import score_diagnostics, score_rows
from semeval_task3.training import CrossEncoder, definition_examples


MODELS = {'S2-01': 'xlmr_base', 'S2-03': 'kb_bert'}


def probe(config, dataset, folds, model, env):
    """Verify the actual candidate can update both its head and adapter on Colab."""
    from semeval_task3.data import Dataset
    base = Path(config['persistent_dir'])
    identity = {'source_hash': source_hash(), 'data_hash': dataset_hash(dataset),
                'config': config['classification'], 'packages': env['packages'], 'model': model}
    output = base/'checks'/fingerprint(identity)[:16]
    report_path = output/'probe.json'
    if report_path.is_file():
        return load_json(report_path)
    train = dataset.select(folds[0]['train'])
    rows = [r for label in (0,1) for r in [r for r in train.rows if r['label2']==label][:8]]
    if len(rows)!=16:
        raise ValueError('Probe needs eight examples of each label in the outer training words')
    small = Dataset(rows, train.definitions)
    examples = definition_examples(small)
    cfg = {**config['classification'], 'learning_rate': 2e-4, 'balance': 'none',
           'effective_batch_size': 8, 'micro_batch_size': 2, 'max_epochs': 12, 'verify_classifier_grad': True}

    started = monotonic()
    encoder = CrossEncoder(model,cfg,42)
    try:
        ids = encoder.tokenize(examples)
        for marker in ('<t>','</t>'):
            token = encoder.tokenizer.convert_tokens_to_ids(marker)
            if any(token not in item['input_ids'] for item in ids):
                raise RuntimeError(f'Missing target marker {marker} in probe inputs')
        before = encoder.predict(examples)
        encoder.fit(examples,output/'model',epochs=12,seed=42)
        after = encoder.predict(examples)
    finally:
        encoder.close()
    model_manifest = load_json(output/'model/model_manifest.json')
    if not model_manifest.get('classifier_grad_verified'):
        raise RuntimeError('The classifier head received no finite nonzero gradient')
    if not model_manifest.get('lora_grad_verified'):
        raise RuntimeError('The LoRA adapter received no verified gradient')
    gold = np.asarray([r['label2'] for r in rows])
    loss = lambda z: float(np.mean(np.logaddexp(0,z) - gold*z))
    def gap(z): return float(z[gold==1].mean()-z[gold==0].mean())
    probabilities = apply_calibration(after, {'a':1., 'b':0.})
    metrics = score_diagnostics(rows, score_rows(rows,0,after,probabilities,after,0.))
    report = {**identity,'environment':env,'lora':True,'classifier_gradient_verified':True,
              'loss_before':loss(before),'loss_after':loss(after),
              'logit_gap_before':gap(before),'logit_gap_after':gap(after),
              'probe_passed':loss(after)<loss(before) and gap(after)>max(0.,gap(before)),
              'positive_mean_logit':float(after[gold==1].mean()),'negative_mean_logit':float(after[gold==0].mean()),
              'elapsed_seconds':monotonic()-started,'metrics':metrics}
    atomic_json(report_path,report)
    return report


def run_candidate(config, experiment_id, seed):
    base = Path(config['persistent_dir'])
    expected = fingerprint({**config,'experiment_id':experiment_id,'seed':seed})
    for path in sorted((base/'runs/SV').glob('*/manifest.json'), reverse=True):
        saved = load_json(path)
        if saved['config_hash'] != expected or saved['purpose'] != 'oof':
            continue
        source = path.parent/'source.json'
        if source.is_file() and load_json(source)['sha256'] != source_hash():
            continue
        if saved['status']=='complete':
            paths = [path.parent/'score_comparison.json',path.parent/'oof_predictions/all.jsonl',
                     *(path.parent/'continuous_scores'/name/f'fold-{i}.jsonl'
                       for name in ('calibrated','raw') for i in range(config['outer_folds']))]
            if all(p.is_file() for p in paths) and saved['environment']['packages']==environment()['packages']:
                return path.parent
            continue
        if saved['environment']['packages'] == environment()['packages']:
            return run_experiment(config,experiment_id,seed,resume_run=path.parent)
    return run_experiment(config,experiment_id,seed)


def report_results(base):
    entries = []
    for path in sorted((base/'runs/SV').glob('*/score_comparison.json')):
        manifest = load_json(path.parent/'manifest.json')
        if manifest['status'] != 'complete':
            continue
        comparison = load_json(path)
        cfg = manifest['config']
        protocol = {**cfg['classification']}
        protocol.pop('balancing')
        entries.append({'run_id':manifest['run_id'],'experiment_id':cfg['experiment_id'],
                        'seed':cfg['seed'],'balance':cfg['classification']['balancing'][0],
                        'data_hash':manifest['data_hash'],'split_hash':manifest['split_hash'],'scorer':manifest['scorer'],
                        'packages':manifest['environment']['packages'],
                        'source_hash':load_json(path.parent/'source.json')['sha256'],'selection_protocol':protocol,
                        **comparison})
    groups = {}
    for row in entries:
        protocol = {k:row[k] for k in ('data_hash','split_hash','scorer','packages','source_hash','selection_protocol')}
        group = groups.setdefault(fingerprint(protocol),{'protocol':protocol,'seed_42':[],'additional_seeds':[]})
        group['seed_42' if row['seed']==42 else 'additional_seeds'].append(row)
    for group in groups.values():
        candidates = group['seed_42']
        candidates.sort(key=lambda row: row['policies'][row['decision_rule']]['scorer_f1'],reverse=True)
        group['word_differences'] = []
        for row in candidates:
            anchors = [candidate for candidate in candidates if candidate['experiment_id']=='S2-01'
                       and (candidate['balance']==row['balance'] if row['experiment_id']=='S2-03' else candidate['balance']=='none')]
            if not anchors or row['run_id']==anchors[0]['run_id']:
                continue
            anchor = anchors[0]
            old = anchor['policies'][anchor['decision_rule']]['per_word']
            new = row['policies'][row['decision_rule']]['per_word']
            group['word_differences'].append({'candidate':row['run_id'],'comparison':anchor['run_id'],
                'per_word':{w:{metric:new[w][metric]-old[w][metric] for metric in ('f1','fp','fn')} for w in old}})
    atomic_json(base/'comparison.json', list(groups.values()))
    summarize_seeds(base/'runs',base/'seed_summary.json')
    def export(file):
        with ZipFile(file,'w',ZIP_DEFLATED) as archive:
            for name in ('comparison.json','seed_summary.json'):
                archive.write(base/name,name)
            for entry in entries:
                run = base/'runs/SV'/entry['run_id']
                for name in ('manifest.json','metrics.json','score_comparison.json','selections.json','per_word_metrics.csv'):
                    if (run/name).is_file(): archive.write(run/name, f"runs/{entry['run_id']}/{name}")
                for path in sorted((run/'continuous_scores').rglob('fold-*.jsonl')):
                    archive.write(path, f"runs/{entry['run_id']}/{path.relative_to(run).as_posix()}")
    atomic_write(base/'followup-analysis.zip',export)
    for row in entries:
        print(row['experiment_id'],row['balance'],row['seed'],
              {name: round(scores['scorer_f1'],4) for name,scores in row['policies'].items()},row['run_id'],flush=True)
    print(base/'comparison.json',flush=True)


def run(stage, project, base, rule, balance, finalists, original_run):
    if stage=='report':
        report_results(base)
        return
    env = require_colab_gpu()
    config = load_json(project/'configs/sv.yaml')
    config.update(data_dir=str(project/'dev/SV'),subset_dir=None,persistent_dir=str(base),cache_dir=str(base/'cache'))
    config['classification'].update(lora=True,score_followup=True,decision_rule=rule,balancing=[balance])
    split_path = base/'splits/SV/word_folds.json'
    fixed = load_json(project/'splits/SV/word_folds.json')
    if split_path.is_file() and load_json(split_path)!=fixed:
        raise ValueError('Follow-up word folds differ from the project word folds')
    if not split_path.is_file(): atomic_json(split_path,fixed)
    dataset, folds, _ = prepare(config)
    if original_run:
        original = load_json(original_run/'manifest.json')
        if dataset_hash(dataset)!=original['data_hash'] or fingerprint(folds)!=original['split_hash']:
            raise ValueError('Follow-up data or folds differ from the original run')
        config['models']['xlmr_base'] = original['models']['xlmr_base']
    weights = [('S2-01','none',42),('S2-01','word_class',42)]
    encoders = [(model,balance,42) for model in MODELS]
    final = [(model,balance,seed) for model in finalists for seed in (42,17,2026)]
    jobs = {'check':[('S2-01',balance,42)], 'weights':weights, 'encoders':encoders, 'finalists':final}[stage]
    lock_path = base/'model_lock.json'
    lock = load_json(lock_path) if lock_path.is_file() else {}
    pending = []
    for experiment, weighting, seed in jobs:
        candidate = copy.deepcopy(config)
        name = MODELS[experiment]
        candidate['models'][name] = pin_model(candidate['models'][name],lock)
        atomic_json(lock_path,lock)
        candidate['classification']['balancing'] = [weighting]
        result = probe(candidate,dataset,folds,candidate['models'][name],env)
        atomic_json(base/'reports/SV/smoke_success_lora.json',result)
        print('Probe', experiment, {k:result[k] for k in ('loss_before','loss_after','logit_gap_before','logit_gap_after','probe_passed')},flush=True)
        if stage!='check':
            if not result['probe_passed']:
                raise RuntimeError(f'{experiment} probe did not improve loss and positive/negative score separation. Review the probe before running five folds.')
            pending.append((candidate,experiment,seed))
    for candidate,experiment,seed in pending:
        print(run_candidate(candidate,experiment,seed),flush=True)
    report_results(base)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('stage',choices=['check','weights','encoders','finalists','report'])
    parser.add_argument('project',type=Path)
    parser.add_argument('base',type=Path)
    parser.add_argument('--rule',choices=['raw','calibrated'],default='raw')
    parser.add_argument('--balance',choices=['none','word_class'],default='none')
    parser.add_argument('--finalists',nargs='+',choices=MODELS,default=['S2-01','S2-03'])
    parser.add_argument('--original-run',type=Path)
    run(**vars(parser.parse_args()))
