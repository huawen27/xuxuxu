"""Build the private Kaggle dataset containing this project and the SV dev data.

    python kaggle/package_dataset.py
    python kaggle/run_kernel.py build-dataset [--update]

The dataset root is ``kaggle/build/dataset`` with ``project/`` inside it, so a
kernel finds the code at ``/kaggle/input/semeval-task3-sv/project``.
"""
import json
import shutil
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
BUILD = ROOT / 'kaggle' / 'build' / 'dataset'
DATASET_ID = 'wenhua1996/semeval-task3-sv'
INCLUDE = ['src', 'configs', 'scripts', 'third_party', 'dev', 'input_data_development',
           'splits', 'data', 'models', 'pyproject.toml', 'requirements-colab.txt', 'README-local.md']
IGNORE = shutil.ignore_patterns('__pycache__', '*.pyc', '.pytest_cache')


def build():
    if BUILD.exists():
        shutil.rmtree(BUILD)
    project = BUILD / 'project'
    project.mkdir(parents=True)
    for name in INCLUDE:
        source = ROOT / name
        if not source.exists():
            continue
        target = project / name
        if source.is_dir():
            shutil.copytree(source, target, ignore=IGNORE)
        else:
            shutil.copy2(source, target)
    (BUILD / 'dataset-metadata.json').write_text(json.dumps({
        'title': 'SemEval 2027 Task 3 SV project',
        'id': DATASET_ID,
        'licenses': [{'name': 'other'}],
    }, indent=2), encoding='utf-8')
    files = sum(1 for path in BUILD.rglob('*') if path.is_file())
    size = sum(path.stat().st_size for path in BUILD.rglob('*') if path.is_file())
    print(f'{BUILD} ({files} files, {size / 1024:.0f} KiB)')
    return BUILD


if __name__ == '__main__':
    build()