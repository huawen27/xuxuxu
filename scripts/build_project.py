"""Package only explicitly selected project artifacts, never data/weights/secrets."""
import hashlib
import json
import zipfile
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]

if __name__=='__main__':
    paths=[]
    for folder in ('src','configs','scripts','tests','docs','splits'):
        paths += [p for p in (ROOT/folder).rglob('*') if p.is_file() and '__pycache__' not in p.parts and p.suffix not in ('.pyc','.pt','.safetensors')]
    paths += [ROOT/name for name in ('README.md','notebooks/task3.ipynb','requirements-colab.txt','pyproject.toml','.gitignore')]
    paths += [p for name in ('data_audit.json','scorer_manifest.json','verification.json') if (p:=ROOT/'reports/SV'/name).exists()]
    manifest={str(p.relative_to(ROOT)).replace('\\','/'):hashlib.sha256(p.read_bytes()).hexdigest() for p in sorted(set(paths))}
    output=ROOT/'dist'; output.mkdir(exist_ok=True)
    archive=output/'semeval_task3_lora.zip'
    with zipfile.ZipFile(archive,'w',zipfile.ZIP_DEFLATED) as z:
        for name in manifest: z.write(ROOT/name,name)
        z.writestr('package_manifest.json',json.dumps(manifest,ensure_ascii=False,indent=2))
    digest=hashlib.sha256(archive.read_bytes()).hexdigest()
    (output/'SHA256SUMS-lora.txt').write_text(digest+'  '+archive.name+'\n',encoding='utf8')
    print(json.dumps({'archive':str(archive),'files':len(manifest),'bytes':archive.stat().st_size,'sha256':digest}))
