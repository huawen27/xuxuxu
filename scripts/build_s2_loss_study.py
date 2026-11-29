"""Build the separate Colab notebook and project package for the loss study."""
import json
from pathlib import Path
from textwrap import dedent
from zipfile import ZIP_DEFLATED, ZipFile


ROOT = Path(__file__).resolve().parents[1]


def cell(kind, source):
    result = {'cell_type':kind, 'metadata':{}, 'source':dedent(source).strip().splitlines(keepends=True)}
    if kind == 'code':
        result.update(execution_count=None, outputs=[])
    return result


def build():
    cells = [
        cell('markdown', '''
        # 瑞典语 Subtask 2 损失与合成数据对照

        首轮使用 KB-BERT + LoRA，跑外层第 0、1 折和各自的四个内层折。A 是普通 BCE，B 加入同词排序损失，C 使用 Focal Loss，D 在与 A 匹配的训练预算下加入人工审核过的合成句对。

        已完成第一轮生成时，保持 `STAGE = 'refill'`，运行全部单元，并按提示上传第一轮审核后的 CSV。原有候选保存在 `pilot-01`，补生成候选及新审核表写入 `pilot-01-refill`。生成和训练需要 Colab GPU，审核导入和报告可以用 CPU。每阶段修改配置单元的 `STAGE`，再运行所有代码单元。`refill` 可跳过已完成的词，`train` 可续训。`report` 从 Drive 的已有结果生成 ZIP。
        '''),
        cell('code', '''
        import os
        from pathlib import Path
        import subprocess
        import sys
        import zipimport
        from google.colab import drive, files

        STAGE = 'refill'  # generate, refill, review, train, report
        STUDY = 'pilot-01-refill'
        SOURCE_STUDY = 'pilot-01'
        FOLDS = [0, 1]
        ARMS = ['A', 'B', 'C', 'D']
        GENERATOR = 'Qwen/Qwen3-4B-Instruct-2507'
        for name in (STUDY, SOURCE_STUDY):
            assert Path(name).name == name and name not in ('', '.', '..')

        drive.mount('/content/drive')
        BASE = Path('/content/drive/MyDrive/semeval_task3')
        STUDIES = BASE/'sv_subtask2_loss_study'
        OUTPUT = STUDIES/STUDY
        PROJECT = Path('/content/semeval_task3_loss_study')
        PACKAGES = BASE/'packages'
        PACKAGES.mkdir(parents=True, exist_ok=True)
        package = PACKAGES/'semeval_task3_sv_loss_study_refill.zip'
        data = PACKAGES/'dev.zip'
        missing = {p.name:p for p in (package, data) if not p.is_file()}
        if missing:
            print('请上传这些文件', ', '.join(missing))
            for name, contents in files.upload().items():
                if name in missing:
                    missing[name].write_bytes(contents)
        if not package.is_file() or not data.is_file():
            raise FileNotFoundError('需要项目包和 dev.zip，请按提示上传。')
        loader = zipimport.zipimporter(str(package)+'/src/semeval_task3')
        scope = {'__name__':'task3_bootstrap'}
        exec(loader.get_code('packaging'), scope)
        scope['extract_versioned'](package, PROJECT)
        scope['extract_versioned'](data, PROJECT/'dev')
        '''),
        cell('markdown', '''
        `refill` 或 `generate` 完成后会下载 `synthetic-review.csv`。补生成时，上一轮通过的句对已填为 `accept`。逐对查看待审核的正句、负句及其词形，只编辑 `decision` 列。填写 `accept` 或 `reject` 并保存为 UTF-8 CSV。`review` 会提示上传审核后的 CSV。导入完成后可启动 `train`。

        如需把入选方案从两折扩展到五折，保持 `STUDY` 与生成模型一致，将 `FOLDS` 设为 `[0,1,2,3,4]`。`ARMS` 填 `A` 和要验证的方案。每折独立读取允许的训练词和已审核句对。
        '''),
        cell('code', '''
        if STAGE in ('generate', 'refill', 'train'):
            dependencies = ['transformers==4.57.6', 'peft==0.18.1']
            if STAGE in ('generate', 'refill'):
                dependencies.append('accelerate>=1,<2')
            subprocess.run([sys.executable, '-m', 'pip', 'install', '-q',
                            '-r', str(PROJECT/'requirements-colab.txt'), *dependencies], check=True)
        command = [sys.executable, '-u', str(PROJECT/'scripts/run_s2_loss_study.py'), STAGE,
                   '--project', str(PROJECT), '--study', str(OUTPUT),
                   '--folds', *map(str,FOLDS), '--arms', *ARMS, '--generator', GENERATOR]
        review_path = None
        if STAGE == 'refill':
            source = STUDIES/SOURCE_STUDY
            command.extend(['--source-study', str(source)])
            review_path = next((path for path in (OUTPUT/'refill-source-review.csv',
                               source/'synthetic-review-approved.csv') if path.is_file()), None)
        if STAGE == 'review' or (STAGE == 'refill' and review_path is None):
            print('请上传第一轮的 synthetic-review-reviewed.csv' if STAGE == 'refill'
                  else '请上传本轮补生成审核完成的 synthetic-review.csv')
            reviewed, = files.upload().values()
            review_path = Path('/content/semeval-reviewed-pairs.csv')
            review_path.write_bytes(reviewed)
        if review_path is not None:
            command.extend(['--review-csv', str(review_path)])
        env = {**os.environ, 'PYTHONPATH':str(PROJECT/'src')}
        with subprocess.Popen(command, cwd=PROJECT, env=env, stdout=subprocess.PIPE,
                              stderr=subprocess.STDOUT, text=True) as job:
            for line in job.stdout:
                print(line, end='', flush=True)
            if job.wait() != 0:
                raise RuntimeError('运行失败，具体错误见上方输出。')
        if STAGE in ('generate', 'refill'):
            files.download(str(OUTPUT/'synthetic-review.csv'))
        elif STAGE in ('train', 'report'):
            files.download(str(OUTPUT/'sv-loss-study-analysis.zip'))
        '''),
    ]
    notebook = {'nbformat':4,'nbformat_minor':4,'metadata':{'accelerator':'GPU',
                'kernelspec':{'name':'python3','display_name':'Python 3','language':'python'}},'cells':cells}
    notebook_path = ROOT/'notebooks/sv_subtask2_loss_study_refill.ipynb'
    notebook_path.parent.mkdir(parents=True, exist_ok=True)
    package = ROOT/'dist/semeval_task3_sv_loss_study_refill.zip'
    paths = [*sorted((ROOT/'src/semeval_task3').glob('*.py')), ROOT/'configs/sv.yaml',
             ROOT/'splits/SV/word_folds.json', ROOT/'requirements-colab.txt', ROOT/'scripts/run_s2_loss_study.py']
    with ZipFile(package, 'w', ZIP_DEFLATED) as archive:
        for path in paths:
            archive.write(path, path.relative_to(ROOT).as_posix())
    notebook_path.write_text(json.dumps(notebook,ensure_ascii=False,indent=1)+'\n',encoding='utf-8')
    print(notebook_path, package, sep='\n')


if __name__ == '__main__':
    build()
