"""Strict submission schemas and immutable candidate references."""
import csv
import json
import zipfile
import os
import time
import uuid
from contextlib import contextmanager
from pathlib import Path
from .runtime import atomic_json,atomic_write,load_json
from .splits import ordered

METRICS = ['bcubed_f1','spearman_1b','mean_word_f1_subtask2']
TABLE_COLUMNS = ['experiment_id','model_revision','config_hash','split_hash','seed','scorer_status','scorer_version']+METRICS+['run_id','artifact_path']


def validate_predictions(rows,predictions,task):
    result = ordered(rows,predictions)
    for r in result:
        label = r['label']
        if task == 1:
            valid = isinstance(label,list) and bool(label) and all(type(x) is int for x in label) and len(label)==len(set(label))
        else: valid = type(label) is int and label in (0,1)
        if not valid: raise ValueError(f'Invalid subtask{task} label: {label}')
    return [{f:r[f] for f in ('word','sentence_id','label')} for r in result]


def write_jsonl(path,rows):
    content = ''.join(json.dumps(r,ensure_ascii=False,allow_nan=False)+'\n' for r in rows).encode('utf8')
    atomic_write(path,lambda f:f.write(content))


def export_submission(rows,pred1,pred2,directory,language='SV'):
    # Validate both before mutating output.
    one,two = validate_predictions(rows,pred1,1),validate_predictions(rows,pred2,2)
    directory = Path(directory); directory.mkdir(parents=True,exist_ok=True)
    paths = [directory/f'{language}_subtask{i}.jsonl' for i in (1,2)]
    for p,data in zip(paths,(one,two)): write_jsonl(p,data)
    archive = directory/f'{language}_submission.zip'
    def write(f):
        with zipfile.ZipFile(f,'w',zipfile.ZIP_DEFLATED) as z:
            for p in paths: z.write(p,p.name)
    atomic_write(archive,write)
    return archive


@contextmanager
def _registry_lock(directory):
    directory.mkdir(parents=True,exist_ok=True)
    path=directory/'.registry.lock'; owner=uuid.uuid4().hex
    deadline=time.monotonic()+20
    while True:
        try:
            fd=os.open(path,os.O_CREAT|os.O_EXCL|os.O_WRONLY)
            with os.fdopen(fd,'w',encoding='utf8') as f: f.write(owner)
            break
        except FileExistsError:
            try:
                if time.time()-path.stat().st_mtime>120: path.unlink(); continue
            except FileNotFoundError: continue
            if time.monotonic()>deadline: raise RuntimeError('Registry busy; completed candidates are durable. Retry resume/report after the writer finishes (stale leases expire after 120 seconds).')
            time.sleep(.1)
    try: yield
    finally:
        try:
            if path.read_text(encoding='utf8')==owner: path.unlink()
        except FileNotFoundError: pass


def register(root,run_path,metrics):
    run_path = Path(run_path).resolve()
    manifest = load_json(run_path/'manifest.json')
    if manifest['status']!='complete' or manifest['purpose']!='oof': raise ValueError('Only complete OOF runs may enter registry')
    if load_json(run_path/'metrics.json') != metrics: raise ValueError('Registry metrics must match saved run')
    status,version = metrics['scorer_status'].replace('/','_'),metrics['scorer_version']
    # Different data/split protocols cannot compete even with identical scorer names.
    directory = Path(root)/manifest['language']/status/version
    path = directory/'best.json'
    group = manifest['data_hash']+':'+manifest['split_hash']
    ident = manifest['run_id']
    candidate={'path':str(run_path),'metrics':{k:metrics.get(k) for k in METRICS},'protocol':group}
    with _registry_lock(directory):
        atomic_json(directory/'candidates'/f'{ident}.json',candidate)
        records={'candidates':{p.stem:load_json(p) for p in (directory/'candidates').glob('*.json')},'best':{},'pareto':[]}
        for protocol in sorted({v['protocol'] for v in records['candidates'].values()}):
            candidates={k:v for k,v in records['candidates'].items() if v['protocol']==protocol}
            records['best'][protocol]={m:max((k for k,v in candidates.items() if v['metrics'][m] is not None),key=lambda k:candidates[k]['metrics'][m],default=None) for m in METRICS}
        def dominates(a,b):
            shared = [m for m in METRICS if a[m] is not None and b[m] is not None]
            return bool(shared) and all(a[m]>=b[m] for m in shared) and any(a[m]>b[m] for m in shared) and {m for m in METRICS if a[m] is not None}=={m for m in METRICS if b[m] is not None}
        records['pareto']=[k for k,v in records['candidates'].items() if not any(other['protocol']==v['protocol'] and dominates(other['metrics'],v['metrics']) for other in records['candidates'].values())]
        atomic_json(path,records)
    return path


def result_table(root,destination):
    rows = []
    for path in sorted(Path(root).glob('*/*/manifest.json')):
        m = load_json(path)
        if m['status']!='complete' or m['purpose']!='oof': continue
        metrics = load_json(path.parent/'metrics.json'); config = m['config']
        register(Path(root).parent/'registry',path.parent,metrics)
        rows.append({**{k:metrics.get(k) for k in METRICS+['scorer_status','scorer_version']},'experiment_id':config.get('experiment_id'),
                     'model_revision':json.dumps(m.get('models',{}),ensure_ascii=False),'config_hash':m['config_hash'],'split_hash':m['split_hash'],
                     'seed':config.get('seed'),'run_id':m['run_id'],'artifact_path':str(path.parent)})
    Path(destination).parent.mkdir(parents=True,exist_ok=True)
    with Path(destination).open('w',encoding='utf8',newline='') as f:
        writer = csv.DictWriter(f,fieldnames=TABLE_COLUMNS); writer.writeheader(); writer.writerows(rows)
    return rows
