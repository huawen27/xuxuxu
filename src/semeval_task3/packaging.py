"""Portable ZIP extraction with destination containment."""
import stat
import zipfile
import hashlib
import json
import os
import uuid
from pathlib import Path,PurePosixPath


def safe_extract(archive,directory):
    root=Path(directory).resolve()
    with zipfile.ZipFile(archive) as z:
        for info in z.infolist():
            name=info.filename.replace('\\','/')
            if PurePosixPath(name).is_absolute() or ':' in name or stat.S_ISLNK(info.external_attr>>16):
                raise ValueError('Unsafe archive member')
            target=(root/name).resolve()
            if not target.is_relative_to(root): raise ValueError('Archive escapes destination')
        root.mkdir(parents=True,exist_ok=True)
        z.extractall(root)
    return root


def extract_versioned(archive,directory):
    """Stage complete archive versions; retain the previous tree for recovery."""
    archive=Path(archive).resolve(); root=Path(directory).resolve()
    digest=hashlib.sha256(archive.read_bytes()).hexdigest()
    marker=root/'.archive-identity.json'
    if marker.exists():
        record=json.loads(marker.read_text(encoding='utf8'))
        if record['archive_sha256']==digest and all((root/name).is_file() and hashlib.sha256((root/name).read_bytes()).hexdigest()==sha for name,sha in record['files'].items()):
            return root
    root.parent.mkdir(parents=True,exist_ok=True)
    staging=root.parent/(root.name+'.staging-'+uuid.uuid4().hex)
    safe_extract(archive,staging)
    files={str(p.relative_to(staging)).replace('\\','/'):hashlib.sha256(p.read_bytes()).hexdigest() for p in staging.rglob('*') if p.is_file()}
    (staging/'.archive-identity.json').write_text(json.dumps({'archive_sha256':digest,'files':files}),encoding='utf8')
    backup=None
    if root.exists():
        backup=root.parent/(root.name+'.previous-'+uuid.uuid4().hex)
        if backup.resolve().parent!=root.parent or staging.resolve().parent!=root.parent: raise ValueError('Staging escaped target parent')
        os.replace(root,backup)
    try: os.replace(staging,root)
    except BaseException:
        if backup and not root.exists(): os.replace(backup,root)
        raise
    return root
