"""Build a self-contained, editable Colab notebook and matching CLI source ZIP."""
import hashlib
import json
from pathlib import Path
from textwrap import dedent
from zipfile import ZIP_DEFLATED, ZipFile


ROOT = Path(__file__).resolve().parents[1]
PROJECT = '/content/semeval_task3_processing'


def experiment_sources():
    """Apply only the recorded processing delta to the completed XLM snapshot."""
    patch = json.loads((ROOT/'configs/xlm_roberta_large_processing_patch.json').read_text(encoding='utf-8'))
    archive_path = ROOT/patch['base_archive']
    digest = lambda data: hashlib.sha256(data).hexdigest()
    if digest(archive_path.read_bytes()) != patch['base_archive_sha256']:
        raise ValueError('Base XLM source archive changed')
    with ZipFile(archive_path) as archive:
        sources = {name: archive.read(name).decode('utf-8') for name in archive.namelist()}
    with ZipFile(ROOT/'结果分析/xlm-roberta-large-analysis.zip') as archive:
        protocol = json.loads(archive.read('summary.json'))['protocol']
    modules = {Path(name).name: digest(source.encode('utf-8')) for name, source in sources.items()
               if name.startswith('src/') and name.endswith('.py')}
    source_hash = digest(json.dumps(modules, sort_keys=True, ensure_ascii=False,
                                   separators=(',', ':')).encode('utf-8'))
    runner_hash = digest(sources['scripts/run_s2_lora_model.py'].encode('utf-8'))
    if source_hash != protocol['source_hash'] or source_hash != patch['base_source_hash'] or runner_hash != protocol['runner_hash']:
        raise ValueError('Base source does not match the completed XLM experiment')
    for name, changes in patch['files'].items():
        original = sources[name]
        if digest(original.encode('utf-8')) != changes['base_sha256']:
            raise ValueError(f'Processing patch base mismatch: {name}')
        lines = original.splitlines(keepends=True)
        for change in reversed(changes['changes']):
            start, old = change['start'], change['old']
            if lines[start:start+len(old)] != old:
                raise ValueError(f'Processing patch context mismatch: {name}')
            lines[start:start+len(old)] = change['new']
        sources[name] = ''.join(lines)
        if digest(sources[name].encode('utf-8')) != changes['result_sha256']:
            raise ValueError(f'Processing patch result mismatch: {name}')
    sources['scripts/run_s2_processing.py'] = (ROOT/'scripts/run_s2_processing.py').read_text(encoding='utf-8')
    provenance = dict(notebook='notebooks/sv_subtask2_xlm_roberta_large_lora.ipynb',
                      source_archive=patch['base_archive'], archive_sha256=patch['base_archive_sha256'],
                      source_hash=source_hash, runner_hash=runner_hash, model=protocol['model'],
                      original_config=protocol['config'], modified_modules=sorted(patch['files']),
                      patch_sha256=digest((ROOT/'configs/xlm_roberta_large_processing_patch.json').read_bytes()))
    sources['base_experiment.json'] = json.dumps(provenance, ensure_ascii=False, indent=2)+'\n'
    return sources, provenance


def cell(kind, source, **metadata):
    result = dict(cell_type=kind, metadata=metadata, source=source.splitlines(keepends=True))
    if kind == 'code':
        result.update(execution_count=None, outputs=[])
    return result


def code(source):
    return cell('code', dedent(source).strip()+'\n')


def make_notebook():
    sources, provenance = experiment_sources()
    cells = [cell('markdown', dedent('''
        # 瑞典语 Subtask 2 · XLM-R Large + LoRA · 词内偏斜与上下文处理

        基底是已完成的 `sv_subtask2_xlm_roberta_large_lora.ipynb` 对应冻结源码，经过其结果记录的 source_hash/runner_hash 核验，再应用数据处理补丁。
        沿用原 XLM-R Large revision `c23d21b0620b635a76227c604d44e43a9f0ee389`、LoRA、seed=42、学习率与校准规则。本版训练循环保留原 XLM 版本，不含 EMA/LLRD 扩展。

        官方瑞典语数据为 40 个目标词，另加 10 个开发词。因此默认 `word_grouped`：固定外层五折，每折留出两词，训练词内四折选择模型、轮数和全局阈值。
        `word_label` 是按词×标签分层的辅助实验，只衡量已见词的新语境，分数不能直接与按词留出比较。原始数据、历史 Notebook 和结果不覆盖。
        完全相同的标记语境始终放在同一折，通过同桶单例交换保持分层数量。

        A：原上下文优先输入 + 普通 BCE；B：释义优先 + 词内平方根逆频率权重；C：B + 训练期 30% 目标词遮蔽。
        验证与测试不遮蔽。已有 `<t>...</t>` 即目标边界标记。阈值只从内层 OOF 选定；不用外层标签调阈值，也不用词级先验。

        先保持 `STAGE='audit'` 运行全部单元查看真实分布。之后选 GPU，将 `STAGE='train'`，可先设置 `ARMS=['A']`，再运行 B/C，或依次运行全部三组。每组完整五折需要 45 次拟合（两个学习率×四内折+一次外层，共五折）。
        源码完整展示在下方，可以编辑。修改代码或实验参数后使用新的 `RUN_NAME`，不要覆盖旧实验的恢复目录。
        ''').strip()+'\n'), code('''
        from pathlib import Path
        STAGE = 'audit'  # audit, train, report
        RUN_NAME = 'xlmr-processing-v1'
        PROTOCOL = 'word_grouped'  # word_label 只作闭集辅助对照
        ARMS = ['C']  # 比较时依次运行 A、B、C
        CANDIDATE = 'xlm-roberta-large'
        SEED = 42
        MAX_EPOCHS = 4
        LEARNING_RATES = [2e-5, 1e-4]
        DECISION_RULE = 'calibrated'  # 沿用原 XLM；raw 可另开 RUN_NAME 对照
        assert STAGE in ('audit', 'train', 'report')
        assert PROTOCOL in ('word_grouped', 'word_label')
        assert ARMS and set(ARMS) <= {'A', 'B', 'C'}
        assert Path(RUN_NAME).name == RUN_NAME and RUN_NAME not in ('', '.', '..')
        PROJECT = Path('/content/semeval_task3_processing')
        for name in ('src/semeval_task3', 'scripts', 'configs', 'splits/SV'):
            (PROJECT/name).mkdir(parents=True, exist_ok=True)
        '''), cell('markdown', '## 完整数据、编码和训练源码\n\n训练权重在每次拟合内重新计算。遮蔽由 seed、epoch 与样本键确定，检查点恢复和 OOM 重试保持一致。\n')]
    cells[1]['metadata']['tags'] = ['experiment_config']
    for relative, source in sorted(sources.items()):
        if relative.startswith('src/') and relative.endswith('.py') or relative == 'scripts/run_s2_processing.py':
            cells.append(cell('code', f'%%writefile {PROJECT}/{relative}\n'+source, source_file=relative))
    config_lines = []
    for relative in ('configs/sv.yaml', 'splits/SV/word_folds.json', 'requirements-colab.txt', 'base_experiment.json'):
        config_lines.append(f'(PROJECT/{relative!r}).write_text({sources[relative]!r}, encoding="utf-8")')
    cells.extend([cell('markdown', '## 配置与依赖\n'), code('\n'.join(config_lines)), code('''
        import subprocess
        import sys
        if STAGE == 'train':
            subprocess.run([sys.executable, '-m', 'pip', 'install', '-q', '-r',
                            str(PROJECT/'requirements-colab.txt'), 'transformers==4.57.6', 'peft==0.18.1'], check=True)
        else:
            subprocess.run([sys.executable, '-m', 'pip', 'install', '-q',
                            'numpy>=1.26,<3', 'scikit-learn>=1.5,<2'], check=True)
        '''), cell('markdown', '## Drive 与数据\n\n首次上传原始 `dev.zip`；以后复用 Drive 中的文件。可选将 `input_data_development.zip` 放在 packages 目录核对示例输入重合情况。\n'), code('''
        import os
        from google.colab import drive, files
        drive.mount('/content/drive')
        BASE = Path('/content/drive/MyDrive/semeval_task3')
        PACKAGES = BASE/'packages'
        PACKAGES.mkdir(parents=True, exist_ok=True)
        data = PACKAGES/'dev.zip'
        if not data.is_file():
            print('请上传原始 dev.zip')
            for name, content in files.upload().items():
                if name == 'dev.zip':
                    data.write_bytes(content)
        if not data.is_file():
            raise FileNotFoundError('需要 dev.zip')
        sys.path.insert(0, str(PROJECT/'src'))
        for name in list(sys.modules):
            if name == 'semeval_task3' or name.startswith('semeval_task3.'):
                del sys.modules[name]
        from semeval_task3.packaging import extract_versioned
        extract_versioned(data, PROJECT/'dev')
        sample = PACKAGES/'input_data_development.zip'
        if sample.is_file():
            extract_versioned(sample, PROJECT/'input_data_development')
        OUTPUT = BASE/'sv_subtask2_processing'/RUN_NAME
        OUTPUT.mkdir(parents=True, exist_ok=True)
        '''), cell('markdown', '## 审计、训练或恢复\n\n`audit` 无需 GPU。`train` 自动跳过已完成外折，并恢复未完成拟合。训练日志持续打印并追加保存至 Drive。模型 revision 在本次 RUN_NAME 的三组间共用。\n'), code('''
        for arm in (ARMS[:1] if STAGE == 'audit' else ARMS):
            target = OUTPUT/PROTOCOL/arm
            target.mkdir(parents=True, exist_ok=True)
            command = [sys.executable, '-u', str(PROJECT/'scripts/run_s2_processing.py'), STAGE,
                       '--project', str(PROJECT), '--output', str(OUTPUT), '--protocol', PROTOCOL,
                       '--arm', arm, '--candidate', CANDIDATE, '--seed', str(SEED),
                       '--epochs', str(MAX_EPOCHS), '--learning-rates', *map(str, LEARNING_RATES),
                       '--decision-rule', DECISION_RULE]
            with (target/'training.log').open('a', encoding='utf-8') as log:
                with subprocess.Popen(command, cwd=PROJECT, env={**os.environ, 'PYTHONPATH': str(PROJECT/'src')},
                                      stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True) as job:
                    for line in job.stdout:
                        print(line, end='', flush=True)
                        log.write(line)
                        log.flush()
                    if job.wait() != 0:
                        raise RuntimeError(f'{arm} 运行失败，见日志 {target / "training.log"}')
        '''), cell('markdown', dedent('''
        ## 逐词结果与导出

        每个词显示样本数、正例占比、P/R/F1、FP/FN、全猜正/负诊断。OOF 按原始键严格覆盖全部 1983 条，不平均各折 F1。
        增强候选只在各训练子集的 `(词,标签)<20` 桶内提出，每条建议改写两次，位于审计目录 `augmentation_requests/`；尚未生成或审核的文本不会进入训练。
        已知 5 条 skär 原始目标位置异常保留并记录；此实验尚未修正或量化其影响。
        ''').strip()+'\n'), code('''
        import json
        import pandas as pd
        from IPython.display import display
        if STAGE == 'audit':
            target = OUTPUT/PROTOCOL/ARMS[0]
            report = json.loads((target/'data_audit.json').read_text(encoding='utf-8'))
            display(pd.DataFrame.from_dict(report['per_word'], orient='index'))
            print('主验证协议:', report['primary_protocol'])
            print('示例输入重合:', report['sample_input'])
            files.download(str(target/'data_audit.json'))
        else:
            for arm in ARMS:
                target = OUTPUT/PROTOCOL/arm
                summary = json.loads((target/'summary.json').read_text(encoding='utf-8'))
                print(arm, summary['evaluation_scope'], '逐词平均 F1:', summary['metrics']['mean_word_f1'])
                display(pd.read_csv(target/'per_word_metrics.csv'))
                files.download(str(target/'sv-processing-analysis.zip'))
        ''')])
    return dict(nbformat=4, nbformat_minor=4, metadata=dict(accelerator='GPU', base_experiment=provenance,
                kernelspec=dict(name='python3', display_name='Python 3', language='python')), cells=cells)


def build():
    notebook = ROOT/'notebooks/sv_subtask2_xlm_roberta_large_processing.ipynb'
    notebook.parent.mkdir(parents=True, exist_ok=True)
    notebook.write_text(json.dumps(make_notebook(), ensure_ascii=False, indent=1)+'\n', encoding='utf-8')
    (ROOT/'notebooks/sv_subtask2_processing.ipynb').write_bytes(notebook.read_bytes())
    package = ROOT/'dist/semeval_task3_sv_processing.zip'
    package.parent.mkdir(parents=True, exist_ok=True)
    sources, _ = experiment_sources()
    with ZipFile(package, 'w', ZIP_DEFLATED) as archive:
        for relative, source in sorted(sources.items()):
            archive.writestr(relative, source.encode('utf-8'))
    print(notebook, package, sep='\n')


if __name__ == '__main__':
    build()
