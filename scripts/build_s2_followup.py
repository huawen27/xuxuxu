"""Build the Colab follow-up entry and bundle the exact original LoRA sources."""
import hashlib
import json
import textwrap
import zipfile
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
LEGACY_SHA = '081041fd2aab47703f1eb848562b9d0f4340e64caf8f722a14f09ebbb1f09e34'


def cell(kind, content):
    result = {'cell_type':kind,'metadata':{},'source':textwrap.dedent(content).strip().splitlines(keepends=True)}
    if kind=='code': result.update(execution_count=None,outputs=[])
    return result


def build():
    notebook = {'nbformat':4,'nbformat_minor':4,
                'metadata':{'kernelspec':{'name':'python3','display_name':'Python 3','language':'python'},
                            'accelerator':'GPU'},
                'cells':[
        cell('markdown', '''
        # 瑞典语 Subtask 2 · 指标驱动的后续实验

        在 Colab 选择 GPU。首次只运行 `diagnose`，复用原运行第 0 折权重并导出连续分数。运行时会复用 Google Drive `semeval_task3/packages` 中的 `dev.zip`，缺少时会提示上传。

        诊断后使用 `check` 做小样本检查，`weights` 比较两种损失权重，`encoders` 比较 XLM-R Base 与 KB-BERT，`finalists` 复验指定模型。`report` 汇总已有完整运行。阶段一次只运行一个。

        `DECISION_RULE` 控制内层选参和正式二值预测。每个完整运行还会保存两种判分方法在同一组折外分数上的对照。编码器对照开始前将 `BALANCE` 设为已选中的训练权重。复验沿用同一个 `DECISION_RULE` 和 `BALANCE`。
        '''),
        cell('code', '''
        from pathlib import Path
        import json, os, subprocess, sys, zipimport, zipfile
        from google.colab import drive, files

        STAGE = 'diagnose'
        INNER_ONLY = False   # 仅检查保存的内层分数时改为 True，可选 CPU
        REFIT_OUTER = False  # 原权重无法恢复时，显式补训第 0 折外层模型
        DECISION_RULE = 'raw' # 'raw' 或 'calibrated'，完成诊断后再确定
        BALANCE = 'none'      # 'none' 或 'word_class'
        FINALISTS = ['S2-01', 'S2-03']
        RUN_ID = '20261114T013526Z-8ac32d82-e7d853'
        drive.mount('/content/drive')
        DRIVE = Path('/content/drive/MyDrive/semeval_task3')
        SOURCE = DRIVE / 'runs' / 'SV' / RUN_ID
        RECOVERY = DRIVE / 'recovery' / RUN_ID
        OUTPUT = DRIVE / 'sv_subtask2_followup'
        PROJECT = Path('/content/semeval_task3_followup')
        '''),
        cell('code', '''
        package_store = DRIVE / 'packages'
        package_store.mkdir(parents=True, exist_ok=True)
        package = package_store / 'semeval_task3_sv_followup.zip'
        data_zip = package_store / 'dev.zip'
        if not package.is_file() or not data_zip.is_file():
            wanted = {p.name:p for p in (package, data_zip) if not p.is_file()}
            print('请上传', ', '.join(wanted))
            for name, payload in files.upload().items():
                if name in wanted:
                    wanted[name].write_bytes(payload)
        if not package.is_file() or not data_zip.is_file():
            raise FileNotFoundError('需要项目 ZIP 与 dev.zip，请按提示上传原文件名。')
        scope = {'__name__':'task3_bootstrap'}
        loader = zipimport.zipimporter(str(package) + '/src/semeval_task3')
        exec(loader.get_code('packaging'), scope)
        scope['extract_versioned'](package, PROJECT)
        scope['extract_versioned'](data_zip, PROJECT/'dev')
        if STAGE != 'report' and not (STAGE == 'diagnose' and INNER_ONLY):
            rules = []
            if STAGE == 'diagnose' and not REFIT_OUTER:
                if (SOURCE/'manifest.json').is_file():
                    manifest = json.loads((SOURCE/'manifest.json').read_text(encoding='utf-8'))
                else:
                    with zipfile.ZipFile(RECOVERY/f'{RUN_ID}-analysis.zip') as archive:
                        manifest = json.loads(archive.read('source_manifest.json'))
                rules = [f'{name}=={version}' for name,version in manifest['environment']['packages'].items() if name != 'torch']
            subprocess.run([sys.executable, '-m', 'pip', 'install', '-r', str(PROJECT/'requirements-colab.txt'), *rules],check=True)
        '''),
        cell('code', '''
        env = {**os.environ, 'PYTHONPATH':str(PROJECT/'src')}
        diagnosis = OUTPUT/'diagnostics'/RUN_ID
        if INNER_ONLY: diagnosis = diagnosis/'inner-only'
        elif REFIT_OUTER: diagnosis = diagnosis/'refit'
        if STAGE == 'diagnose':
            env['PYTHONPATH'] = str(PROJECT/'legacy/src')
            args = [PROJECT/'scripts/diagnose_s2_fold.py', SOURCE, RECOVERY, PROJECT/'dev/SV',
                    PROJECT/'splits/SV/word_folds.json', diagnosis]
            if INNER_ONLY:
                args.append('--inner-only')
            elif REFIT_OUTER:
                args.append('--refit-outer')
        else:
            args = [PROJECT/'scripts/run_s2_followup.py', STAGE, PROJECT, OUTPUT/'experiments',
                    '--rule', DECISION_RULE, '--balance', BALANCE, '--finalists', *FINALISTS]
            if (SOURCE/'manifest.json').is_file():
                args.extend(['--original-run', SOURCE])
        with subprocess.Popen([sys.executable, '-u', *map(str,args)], cwd=PROJECT, env=env,
                              stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True) as job:
            for line in job.stdout:
                print(line, end='', flush=True)
            if job.wait():
                raise RuntimeError('Colab 阶段提前退出，具体错误见上方日志。')
        if STAGE == 'diagnose':
            report = json.loads((diagnosis/'fold-0-diagnostics.json').read_text(encoding='utf-8'))
            names = ['fold-0-diagnostics.json']
            if 'outer' in report: names.append('fold-0-scores.jsonl')
            if report['inner'].get('calibrated_exported'): names.append('inner_calibrated_scores.jsonl')
            elif 'mean_word_raw_ap' in report['inner']: names.append('inner_scores.jsonl')
            bundle = diagnosis/'fold-0-diagnostics.zip'
            with zipfile.ZipFile(bundle, 'w', zipfile.ZIP_DEFLATED) as archive:
                for name in names:
                    archive.write(diagnosis/name, name)
            print('诊断包', bundle, flush=True)
            files.download(str(bundle))
        elif STAGE == 'report':
            files.download(str(OUTPUT/'experiments/followup-analysis.zip'))
        '''),
    ]}
    dist = ROOT/'dist'
    notebook_path = ROOT/'notebooks/sv_subtask2_followup.ipynb'
    notebook_path.parent.mkdir(parents=True, exist_ok=True)
    archive_path = dist/'semeval_task3_sv_followup.zip'
    with zipfile.ZipFile(dist/'semeval_task3_lora.zip') as old:
        legacy = {name:old.read(name) for name in old.namelist()
                  if name.startswith('src/semeval_task3/') and name.endswith('.py')}
    hashes = {Path(name).name:hashlib.sha256(value).hexdigest() for name,value in legacy.items()}
    packed = json.dumps(hashes,sort_keys=True,separators=(',',':')).encode()
    if hashlib.sha256(packed).hexdigest() != LEGACY_SHA:
        raise ValueError('Original LoRA source archive no longer matches the recovered run')
    paths = [*sorted((ROOT/'src/semeval_task3').glob('*.py')), ROOT/'configs/sv.yaml',
             ROOT/'splits/SV/word_folds.json', ROOT/'requirements-colab.txt',
             ROOT/'scripts/diagnose_s2_fold.py', ROOT/'scripts/run_s2_followup.py']
    with zipfile.ZipFile(archive_path, 'w', zipfile.ZIP_DEFLATED) as archive:
        for path in paths: archive.write(path, path.relative_to(ROOT).as_posix())
        for name,value in legacy.items(): archive.writestr('legacy/'+name,value)
    notebook_path.write_text(json.dumps(notebook,ensure_ascii=False,indent=1)+'\n',encoding='utf-8')
    print(notebook_path, archive_path, sep='\n')


if __name__=='__main__':
    build()
