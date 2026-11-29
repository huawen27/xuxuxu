"""Drive the Kaggle dataset and kernels from the command line.

    python kaggle/run_kernel.py build-dataset [--update]
    python kaggle/run_kernel.py push --name s2-armB
    python kaggle/run_kernel.py status --name s2-armB
    python kaggle/run_kernel.py fetch --name s2-armB
    python kaggle/run_kernel.py all --name s2-armB [--update-dataset] [--timeout 43200]

Outputs are downloaded to ``kaggle/outputs/<name>``.
"""
import argparse
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DATASET_ID = 'wenhua1996/semeval-task3-sv'
USERNAME = DATASET_ID.split('/')[0]
DATASET_DIR = ROOT / 'kaggle' / 'build' / 'dataset'
KERNEL_BUILD = ROOT / 'kaggle' / 'build' / 'kernels'
OUTPUT_DIR = ROOT / 'kaggle' / 'outputs'


def kaggle(*args, check=True):
    command = [sys.executable, '-m', 'kaggle', *args]
    print('$', ' '.join(command), flush=True)
    result = subprocess.run(command, cwd=ROOT, text=True, encoding='utf-8', errors='replace', capture_output=True)
    if result.stdout:
        print(result.stdout, end='', flush=True)
    if result.stderr:
        print(result.stderr, end='', file=sys.stderr, flush=True)
    if check and result.returncode:
        raise SystemExit(f'kaggle exited with {result.returncode}')
    return result


def dataset_exists():
    return kaggle('datasets', 'files', DATASET_ID, check=False).returncode == 0


def build_dataset(update=False):
    subprocess.run([sys.executable, str(ROOT / 'kaggle' / 'package_dataset.py')],
                   cwd=ROOT, check=True)
    if dataset_exists():
        if not update:
            print(f'dataset {DATASET_ID} already exists; pass --update to version it')
            return
        kaggle('datasets', 'version', '-p', str(DATASET_DIR), '--dir-mode', 'zip',
               '-m', time.strftime('project %Y-%m-%d %H:%M'))
    else:
        kaggle('datasets', 'create', '-p', str(DATASET_DIR), '--dir-mode', 'zip')
    for _ in range(60):
        if dataset_exists():
            return
        time.sleep(10)
    raise SystemExit('dataset did not become available')


def kernel_id(name):
    return f'{USERNAME}/semeval-sv-{name.lower()}'


def kernel_dir(name):
    path = KERNEL_BUILD / name.lower()
    if not (path / 'kernel-metadata.json').is_file():
        raise SystemExit(f'missing {path}; run kaggle/build_kernel.py first')
    return path


def push(name):
    kaggle('kernels', 'push', '-p', str(kernel_dir(name)))


def status(name):
    result = kaggle('kernels', 'status', kernel_id(name), check=False)
    text = ((result.stdout or '') + (result.stderr or '')).strip()
    for token in ('COMPLETE', 'ERROR', 'CANCEL', 'RUNNING', 'QUEUED'):
        if token in text.upper():
            return token
    return 'UNKNOWN'


def fetch(name):
    target = OUTPUT_DIR / name.lower()
    if target.exists():
        import shutil
        shutil.rmtree(target)
    target.mkdir(parents=True, exist_ok=True)
    kaggle('kernels', 'output', kernel_id(name), '-p', str(target), check=False)
    print(f'outputs: {target}')


def wait(name, interval=60, timeout=12 * 3600):
    started = time.time()
    while True:
        current = status(name)
        print(f'[{time.strftime("%H:%M:%S")}] {name}: {current}', flush=True)
        if current in ('COMPLETE', 'ERROR', 'CANCEL'):
            return current
        if time.time() - started > timeout:
            raise SystemExit(f'timed out after {timeout}s')
        time.sleep(interval)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest='command', required=True)
    build = sub.add_parser('build-dataset')
    build.add_argument('--update', action='store_true')
    for name in ('push', 'status', 'fetch'):
        command = sub.add_parser(name)
        command.add_argument('--name', required=True)
    wait_command = sub.add_parser('wait')
    wait_command.add_argument('--name', required=True)
    wait_command.add_argument('--interval', type=int, default=30)
    wait_command.add_argument('--timeout', type=int, default=12 * 3600)
    all_command = sub.add_parser('all')
    all_command.add_argument('--name', required=True)
    all_command.add_argument('--update-dataset', action='store_true')
    all_command.add_argument('--interval', type=int, default=60)
    all_command.add_argument('--timeout', type=int, default=12 * 3600)
    sub.add_parser('quota')
    args = parser.parse_args()

    if args.command == 'build-dataset':
        build_dataset(args.update)
    elif args.command == 'push':
        push(args.name)
    elif args.command == 'status':
        print(status(args.name))
    elif args.command == 'fetch':
        fetch(args.name)
    elif args.command == 'wait':
        print(wait(args.name, args.interval, args.timeout))
    elif args.command == 'quota':
        kaggle('quota')
    elif args.command == 'all':
        if args.update_dataset or not dataset_exists():
            build_dataset(update=args.update_dataset)
        push(args.name)
        result = wait(args.name, args.interval, args.timeout)
        fetch(args.name)
        if result != 'COMPLETE':
            raise SystemExit(f'kernel finished with {result}')


if __name__ == '__main__':
    main()