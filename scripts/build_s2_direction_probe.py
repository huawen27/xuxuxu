"""Package the direction probe with the exact modules used by the loss study."""

import json
from zipfile import ZIP_DEFLATED, ZipFile

from build_s2_loss_study import ROOT, cell


def build():
    package = ROOT/'dist/semeval_task3_sv_direction_probe.zip'
    reference = ROOT/'dist/semeval_task3_sv_loss_study_refill.zip'
    runner = 'scripts/run_s2_direction_probe.py'
    with ZipFile(reference) as base, ZipFile(package, 'w', ZIP_DEFLATED) as archive:
        for name in base.namelist():
            archive.writestr(name, base.read(name))
        archive.write(ROOT/runner, runner)

    cells = [
        cell('markdown', '''
        # 瑞典语 Subtask 2 KB-BERT 分数方向诊断

        连接 T4 GPU 并运行全部单元。默认在 `pilot-01-refill` 的外层第 0 折训练词中，按原有四个内层折复用 A 组的训练设置。每折记录初始化、训练 10 步和首个 epoch 结束时的分数。评估涵盖内层留出词与固定的一小组训练样本。外层留出词不参与本次诊断。

        输出包含逐词原始 AP、分数反向后的 AP、正负样本平均 logit 差及校准斜率。运行结果写入 Drive，结束时下载 `kbbert-direction-probe.json`。断线后用同一配置重跑，已经写完的内层折会被跳过。
        '''),
        cell('code', '''
        import os
        import subprocess
        import sys
        import zipimport
        from pathlib import Path
        from google.colab import drive, files

        STUDY = 'pilot-01-refill'
        OUTER_FOLD = 0
        EARLY_STEPS = 10
        drive.mount('/content/drive')
        BASE = Path('/content/drive/MyDrive/semeval_task3')
        study = BASE/'sv_subtask2_loss_study'/STUDY
        if not (study/'runs'/f'fold-{OUTER_FOLD}'/'A'/'result.json').is_file():
            raise FileNotFoundError('请挂载保存原实验结果的同一个 Drive，并确认对应折的 A 组已完成。')

        packages = BASE/'packages'
        packages.mkdir(parents=True, exist_ok=True)
        package = packages/'semeval_task3_sv_direction_probe.zip'
        data = packages/'dev.zip'
        missing = {path.name: path for path in (package, data) if not path.is_file()}
        if missing:
            print('请上传这些文件', ', '.join(missing))
            for name, content in files.upload().items():
                if name in missing:
                    missing[name].write_bytes(content)
        if not package.is_file() or not data.is_file():
            raise FileNotFoundError('需要诊断项目包和 dev.zip，请按提示上传。')

        project = Path('/content/semeval_task3_direction_probe')
        loader = zipimport.zipimporter(str(package)+'/src/semeval_task3')
        scope = {'__name__': 'task3_bootstrap'}
        exec(loader.get_code('packaging'), scope)
        scope['extract_versioned'](package, project)
        scope['extract_versioned'](data, project/'dev')
        '''),
        cell('code', '''
        import torch

        if not torch.cuda.is_available():
            raise RuntimeError('请在 Colab 选择运行时 → 更改运行时类型 → T4 GPU，再运行全部单元。')
        subprocess.run([sys.executable, '-m', 'pip', 'install', '-q',
                        '-r', str(project/'requirements-colab.txt'),
                        'transformers==4.57.6', 'peft==0.18.1'], check=True)
        output = study/'probes'/f'direction-fold-{OUTER_FOLD}'
        command = [sys.executable, '-u', str(project/'scripts/run_s2_direction_probe.py'),
                   '--project', str(project), '--study', str(study), '--output', str(output),
                   '--outer-fold', str(OUTER_FOLD), '--early-steps', str(EARLY_STEPS)]
        subprocess.run(command, cwd=project, env={**os.environ, 'PYTHONPATH': str(project/'src')}, check=True)
        files.download(str(output/'kbbert-direction-probe.json'))
        '''),
    ]
    notebook = {'nbformat': 4, 'nbformat_minor': 4, 'cells': cells,
                'metadata': {'accelerator': 'GPU', 'kernelspec': {
                    'name': 'python3', 'display_name': 'Python 3', 'language': 'python'}}}
    path = ROOT/'notebooks/sv_subtask2_direction_probe.ipynb'
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(notebook, ensure_ascii=False, indent=1)+'\n', encoding='utf-8')
    print(path, package, sep='\n')


if __name__ == '__main__':
    build()
