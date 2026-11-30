"""Persistent identities and atomic updates; no torch import on CPU paths."""
import hashlib
import importlib.metadata
import json
import os
import platform
import random
import tempfile
import uuid
from datetime import datetime, timezone
from pathlib import Path
import numpy as np

SCHEMA = 1


def fingerprint(value):
    return hashlib.sha256(json.dumps(value,sort_keys=True,ensure_ascii=False,allow_nan=False,separators=(',',':')).encode()).hexdigest()


def file_hash(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as f:
        for chunk in iter(lambda:f.read(1024*1024), b''):
            h.update(chunk)
    return h.hexdigest()


def text_hash(path):
    data = Path(path).read_text(encoding='utf-8').replace(chr(13)+chr(10), chr(10)).replace(chr(13), chr(10))
    return hashlib.sha256(data.encode('utf-8')).hexdigest()


def load_json(path):
    return json.loads(Path(path).read_text(encoding='utf-8-sig'))


def atomic_write(path, writer):
    path = Path(path)
    path.parent.mkdir(parents=True,exist_ok=True)
    fd, name = tempfile.mkstemp(prefix='.'+path.name,dir=path.parent)
    try:
        with os.fdopen(fd,'wb') as f:
            writer(f)
            f.flush()
            os.fsync(f.fileno())
        os.replace(name,path)
    finally:
        if os.path.exists(name): os.unlink(name)


def atomic_json(path, value):
    payload = json.dumps(value,ensure_ascii=False,indent=2,allow_nan=False).encode('utf8')
    atomic_write(path,lambda f:f.write(payload))


def environment(gpu=False):
    versions = {}
    for name in ('torch','transformers','sentence-transformers','numpy','scipy','scikit-learn','peft'):
        try: versions[name] = importlib.metadata.version(name)
        except importlib.metadata.PackageNotFoundError: pass
    result = {'python':platform.python_version(),'platform':platform.platform(),'packages':versions}
    if gpu:
        import torch
        if not torch.cuda.is_available():
            raise RuntimeError('CUDA GPU required. In Colab select Runtime → Change runtime type → GPU.')
        result.update(gpu=torch.cuda.get_device_name(),vram_gb=round(torch.cuda.get_device_properties(0).total_memory/2**30,2),cuda=torch.version.cuda,
                      precision='bf16' if torch.cuda.is_bf16_supported() else 'fp16')
    return result


def require_colab_gpu():
    hosted = (os.environ.get('COLAB_RELEASE_TAG') or os.environ.get('COLAB_GPU')
              or os.environ.get('KAGGLE_KERNEL_RUN_TYPE')
              or os.environ.get('SEMEVAL_HOSTED_GPU'))
    if not hosted:
        raise RuntimeError('Model execution is restricted to hosted Colab/Kaggle GPUs; '
                           'local model execution is disabled.')
    return environment(gpu=True)


def seed_all(seed):
    import torch
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


class ArrayCache:
    def __init__(self,path): self.path = Path(path)

    def get(self,identity):
        path = self.path/(fingerprint(identity)+'.npz')
        if not path.exists(): return None
        with np.load(path,allow_pickle=False) as archive:
            if str(archive['identity']) != fingerprint(identity): raise ValueError('Cache identity mismatch')
            return archive['values']

    def put(self,identity,values):
        values = np.asarray(values)
        if not np.isfinite(values).all(): raise ValueError('Non-finite cache values')
        atomic_write(self.path/(fingerprint(identity)+'.npz'),lambda f:np.savez_compressed(f,identity=fingerprint(identity),values=values))


class Run:
    def __init__(self,path): self.path = Path(path)

    @classmethod
    def create(cls,root,language,config,data_hash,split_hash,purpose='oof'):
        if not language.isalnum(): raise ValueError('Invalid language')
        ident = datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%SZ')+'-'+fingerprint(config)[:8]+'-'+uuid.uuid4().hex[:6]
        run = cls(Path(root)/language/ident)
        run.path.mkdir(parents=True,exist_ok=False)
        atomic_json(run.path/'manifest.json',{'schema':SCHEMA,'run_id':ident,'language':language,'config':config,'config_hash':fingerprint(config),
                  'data_hash':data_hash,'split_hash':split_hash,'purpose':purpose,'status':'running','environment':environment()})
        atomic_json(run.path/'config.json',config)
        return run

    def complete(self,metrics):
        atomic_json(self.path/'metrics.json',metrics)
        manifest = load_json(self.path/'manifest.json')
        manifest['status'] = 'complete'
        atomic_json(self.path/'manifest.json',manifest)


def save_checkpoint(directory,payload,identity):
    """Only load your own checkpoints. Pointer is committed after a full file write."""
    import torch
    directory = Path(directory)
    previous=load_json(directory/'latest.json')['file'] if (directory/'latest.json').exists() else None
    name = f'step-{payload["step"]:08d}-{uuid.uuid4().hex[:8]}.pt'
    atomic_write(directory/name,lambda f:torch.save({'identity':fingerprint(identity),'payload':payload},f))
    atomic_json(directory/'latest.json',{'file':name,'identity':fingerprint(identity),'sha256':file_hash(directory/name)})
    retire_checkpoints(directory,{name,previous} if previous else {name})
    return directory/name


def retire_checkpoints(directory,keep):
    """After committing latest, retain latest and previous without following links."""
    root=Path(directory).resolve()
    if any(Path(name).name!=name or '/' in name or '\\' in name for name in keep): raise ValueError('Invalid checkpoint basename')
    for path in root.glob('step-*.pt'):
        if path.name not in keep:
            if path.is_symlink() or path.resolve().parent!=root: raise ValueError('Unsafe checkpoint path')
            path.unlink()


def load_checkpoint(directory,identity):
    import torch
    directory = Path(directory)
    pointer = load_json(directory/'latest.json')
    if pointer['identity'] != fingerprint(identity): raise ValueError('Incompatible resume configuration/data/model revision')
    path = directory/pointer['file']
    if path.parent.resolve() != directory.resolve() or file_hash(path) != pointer['sha256']:
        raise ValueError('Checkpoint path or checksum invalid')
    state = torch.load(path,map_location='cpu',weights_only=False)
    if state['identity'] != fingerprint(identity): raise ValueError('Checkpoint identity mismatch')
    return state['payload']
