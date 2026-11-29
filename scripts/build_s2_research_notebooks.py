"""Expand the five completed experiments into editable research notebooks."""

import ast
import hashlib
import json
from pathlib import Path
from textwrap import dedent
from zipfile import ZipFile


ROOT = Path(__file__).resolve().parents[1]
NOTEBOOKS = {
    'minilmv2-nli': ('MiniLMv2-NLI + LoRA', 'semeval_task3_sv_lora_models.zip', 'five-fold-v1'),
    'megatron-bert-sv-nli': ('瑞典语 Megatron-BERT-NLI + LoRA', 'semeval_task3_sv_lora_models_v2.zip', 'five-fold-v2'),
    'xlm-roberta-large': ('XLM-R Large + LoRA', 'semeval_task3_sv_lora_models_v2.zip', 'five-fold-v2'),
    'xlm-roberta-large-ema': ('XLM-R Large + LoRA + EMA', 'semeval_task3_sv_xlmr_lora_variants.zip', 'five-fold-v2'),
    'xlm-roberta-large-llrd': ('XLM-R Large + LoRA + LLRD', 'semeval_task3_sv_xlmr_lora_variants.zip', 'five-fold-v2'),
}


def cell(kind, source, **metadata):
    result = {'cell_type': kind, 'metadata': metadata, 'source': source.splitlines(keepends=True)}
    if kind == 'code':
        result.update(execution_count=None, outputs=[])
    return result


def code(source, **metadata):
    return cell('code', dedent(source).strip()+'\n', **metadata)


def make_notebook(experiment):
    title, package, default_run = NOTEBOOKS[experiment]
    candidate = 'xlm-roberta-large' if experiment.endswith(('-ema', '-llrd')) else experiment
    variant = experiment.rsplit('-', 1)[-1] if candidate != experiment else None
    with ZipFile(ROOT/'dist'/package) as archive:
        sources = {name: archive.read(name).decode('utf-8') for name in archive.namelist()}
    expected_hashes = {name: hashlib.sha256(text.encode()).hexdigest() for name, text in sources.items()}
    module_hashes = {Path(name).name: value for name, value in expected_hashes.items()
                     if name.startswith('src/semeval_task3/') and name.endswith('.py')}
    source_hash = hashlib.sha256(json.dumps(module_hashes, sort_keys=True, ensure_ascii=False,
                                            separators=(',', ':')).encode()).hexdigest()
    with ZipFile(ROOT/'结果分析'/f'{experiment}-analysis.zip') as archive:
        reference = json.loads(archive.read('summary.json'))['protocol']
    if reference['source_hash'] != source_hash or reference['runner_hash'] != expected_hashes['scripts/run_s2_lora_model.py']:
        raise ValueError(f'Archived source differs from the completed {experiment} experiment')

    cells, chunks, used = [], {}, {}

    def markdown(text):
        cells.append(cell('markdown', dedent(text).strip()+'\n'))

    def show_source(name, start=0, end=None):
        lines = sources[name].splitlines(keepends=True)
        end = len(lines) if end is None else end
        if start == end:
            return
        filename = f'.notebook-source-{sum(map(len, chunks.values())):03d}.txt'
        chunks.setdefault(name, []).append((start, filename))
        used.setdefault(name, []).append((start, end))
        cells.append(cell('code', f'%%writefile {{project}}/{filename}\n'+''.join(lines[start:end]),
                          source_file=name, source_start=start, source_end=end))

    def definition_line(name, definition):
        return next(node.lineno-1 for node in ast.parse(sources[name]).body if getattr(node, 'name', None) == definition)

    markdown(f'''
        # 瑞典语 Subtask 2 · {title}

        本实验对 10 个开发词、1,983 条真实用例进行外层五折评估，用内层四折选择学习率、epoch、校准器和阈值。主指标是逐词平均 F1，AP 和误判数量用于诊断。

        **默认 `MODE = 'analysis'`，读取已经跑完的结果并展示周报指标。** 需要继续训练或开展新实验时，改成 `MODE = 'train'`。首次使用需要挂载同一个 Google Drive，数据使用已有 `dev.zip`。

        核心源码直接呈现在下面的代码单元中。`%%writefile` 将可编辑的源码保存为临时片段，随后按原顺序组装成 Python 模块。训练采用这些模块，以便实时显示日志并保存检查点。

        本份源码对应已完成结果记录的 `{source_hash[:12]}` 版本。MiniLM 使用其已完成实验的早期版本，其余各份采用各自结果对应的版本。
    ''')
    markdown('## 1. 实验配置\n\n`RUN_NAME = None` 会寻找同版本、同参数的已有实验。新实验可以填写新的目录名。')
    config = f'''
        MODE = 'analysis'  # analysis 或 train
        CANDIDATE = {candidate!r}
        VARIANT = {variant!r}
        DECAY = {reference['config'].get('ema_decay', reference['config'].get('llrd_decay'))!r}
        RUN_NAME = None
        DEFAULT_RUN_NAME = {default_run!r}
        SEED = 42
        MAX_EPOCHS = 4
        LEARNING_RATES = [2e-5, 1e-4]
        EXPERIMENT_NAME = {experiment!r}
        MODEL_NAME = {reference['model']['name']!r}
        MODEL_REVISION = {reference['model']['revision']!r}
        EXPECTED_SOURCE_HASH = {source_hash!r}
    '''
    cells.append(code(config, tags=['experiment_config']))

    markdown('## 2. 环境与依赖\n\n创建 Colab 临时代码目录。训练使用 T4、FP16、Transformers 4.57.6 和 PEFT 0.18.1。')
    bootstrap_index = len(cells)
    cells.append(code('pass'))
    show_source('requirements-colab.txt')
    show_source('src/semeval_task3/packaging.py')
    show_source('src/semeval_task3/__init__.py')
    cells.append(code('''
        materialize_sources(['requirements-colab.txt', 'src/semeval_task3/packaging.py', 'src/semeval_task3/__init__.py'])
        subprocess.run([sys.executable, '-m', 'pip', 'install', '-q',
                        '-r', str(project/'requirements-colab.txt'),
                        'transformers==4.57.6', 'peft==0.18.1'], check=True)
        if MODE == 'train':
            import torch
            if not torch.cuda.is_available():
                raise RuntimeError('请在 Colab 选择 T4 GPU 后重新运行。')
            print('训练 GPU', torch.cuda.get_device_name(0))
    '''))

    markdown('## 3. Google Drive 与数据路径\n\n数据包保存在 Drive。模型记录、检查点、日志和分析结果都写入各实验自己的持久目录。')
    cells.append(code('''
        from google.colab import drive, files
        drive.mount('/content/drive')
        BASE = Path('/content/drive/MyDrive/semeval_task3')
        data_archive = BASE/'packages/dev.zip'
        if not data_archive.is_file():
            print('请上传 dev.zip')
            uploaded = files.upload()
            data_archive.parent.mkdir(parents=True, exist_ok=True)
            data_archive.write_bytes(uploaded['dev.zip'])
        sys.path.insert(0, str(project/'src'))
        from semeval_task3.packaging import extract_versioned
        extract_versioned(data_archive, project/'dev')
    '''))

    markdown('## 4. 数据读取、对齐与统计\n\n按 `(word, sentence_id)` 合并句子、释义和标签。训练使用 Subtask 2 的 `label2`。保留每个词的样本量和正负比例，便于解释最终 F1。')
    show_source('src/semeval_task3/data.py')
    cells.append(code('''
        materialize_sources(['src/semeval_task3/data.py'])
        import pandas as pd
        from semeval_task3.data import load_dataset
        dataset = load_dataset(project/'dev/SV', labels=True)
        data_statistics = pd.DataFrame([
            {'word': word, 'samples': len(rows),
             'positive': sum(r['label2'] for r in rows),
             'negative': sum(1-r['label2'] for r in rows),
             'positive_rate': sum(r['label2'] for r in rows)/len(rows)}
            for word in dataset.words
            for rows in [[r for r in dataset.rows if r['word'] == word]]
        ]).set_index('word')
        display(data_statistics)
    '''))

    markdown('## 5. 外层五折与内层四折\n\n外层每折留出两个完整目标词。内层选参只使用该折的训练词。两个学习率各训练四个内层模型，再拟合一个外层模型，五折共 45 次拟合。')
    show_source('splits/SV/word_folds.json')
    show_source('src/semeval_task3/splits.py')
    cells.append(code('''
        materialize_sources(['splits/SV/word_folds.json', 'src/semeval_task3/splits.py'])
        from semeval_task3.splits import check_folds
        folds = json.loads((project/'splits/SV/word_folds.json').read_text(encoding='utf-8'))['folds']
        check_folds(dataset.words, folds)
        display(pd.DataFrame([{'fold': f['id'], 'train_words': f['train'],
                               'heldout_words': f['valid']} for f in folds]))
    '''))

    markdown('## 6. 目标词标记、句对编码与长度限制\n\n根据字符位置加入 `<t>` 和 `</t>`，围绕目标词截取上下文，与目标释义组成句对。最大长度、批次大小等设置保存在配置文件中。')
    show_source('configs/sv.yaml')
    show_source('src/semeval_task3/encoding.py')

    training = 'src/semeval_task3/training.py'
    tree = ast.parse(sources[training])
    encoder = next(node for node in tree.body if isinstance(node, ast.ClassDef) and node.name == 'CrossEncoder')
    fit = next(node for node in encoder.body if getattr(node, 'name', None) == 'fit')
    markdown('## 7. 模型加载、LoRA 与预测\n\n下面展示模型加载、权重保存和预测。NLI 模型保留原分类头，将蕴含与其余类别的差转成匹配分数。LoRA 使用 `r=8`、`alpha=16`、`dropout=0.05`，接入 query 和 value 层。')
    if 'src/semeval_task3/training_variants.py' in sources:
        markdown('EMA 在成功更新后维护可训练参数的平均值，验证和最终预测使用平均参数。LLRD 按编码层深度设置学习率。下面两段是对应实现，具体启用方式由本份配置决定。')
        show_source('src/semeval_task3/training_variants.py')
    show_source(training, encoder.lineno-1, fit.lineno-1)

    markdown('## 8. 损失函数、优化器与训练循环\n\n以下先展示训练辅助函数，再展示 `CrossEncoder.fit` 及资源释放方法。训练使用 BCE、AdamW、线性 warmup 与学习率衰减，并检查 LoRA 和分类头梯度。')
    show_source(training, 0, encoder.lineno-1)
    show_source(training, fit.lineno-1)

    markdown('## 9. 检查点、恢复标识与日志\n\n检查点包含模型、优化器、调度器、混合精度状态和随机数状态，每 50 步和每个 epoch 结束时保存。配置、数据、代码和依赖版本共同确定恢复标识。训练日志实时显示，并定期同步到 Drive。')
    show_source('src/semeval_task3/runtime.py')
    cells.append(code('''
        from collections import deque
        from time import monotonic
        import shutil

        def sync_log(local_log, destination):
            try:
                shutil.copyfile(local_log, destination)
            except OSError as error:
                print('日志同步失败，Colab 本地日志保存在', local_log, str(error))

        def show_progress(output):
            completed = sorted(output.glob('fold-*/result.json'))
            histories = sorted(output.glob('fold-*/models/**/finished.json'))
            print('已完成外层折', [p.parent.name for p in completed])
            print('已保存训练记录数', len(histories))
            for pointer in sorted(output.glob('fold-*/models/**/checkpoints/latest.json')):
                record = json.loads(pointer.read_text(encoding='utf-8'))
                print('当前检查点', pointer.parent, record['file'])
    '''))

    markdown('## 10. 校准、阈值、评价与内层选参\n\n校准器和阈值由内层留出预测确定。逐词平均 F1 用于选参，AP、混淆计数和预测正类比例用于分析。`ClassifierSelector` 负责内层搜索和外层重新拟合。')
    for name in ('induction.py', 'evaluation.py', 'experiments.py', 's2_metrics.py'):
        show_source('src/semeval_task3/'+name)
    pipeline = 'src/semeval_task3/pipeline.py'
    selector_start = definition_line(pipeline, 'ClassifierSelector')
    selector_end = definition_line(pipeline, '_frozen_signals')
    show_source(pipeline, selector_start, selector_end)

    markdown('### 公共模块与版本兼容代码\n\n下面保留原项目的公共函数，以逐字重建已完成实验使用的模块。它们也用于源码指纹和恢复检查。当前实验调用上面的 Subtask 2 分类流程。')
    for name in sources:
        lines = sources[name].splitlines(keepends=True)
        position = 0
        for start, end in sorted(used.get(name, [])):
            if position < start:
                show_source(name, position, start)
            position = end
        if position < len(lines):
            show_source(name, position)

    parts = {name: [filename for _, filename in sorted(items)] for name, items in chunks.items()}
    source_newlines = {name: text.endswith('\n') for name, text in sources.items()}
    cells[bootstrap_index] = code(dedent('''
        import hashlib
        import json
        import os
        import subprocess
        import sys
        from pathlib import Path

        if MODE not in ('analysis', 'train'):
            raise ValueError('MODE 请选择 analysis 或 train')
        project = Path('/content')/f'semeval_research_{EXPERIMENT_NAME}'
        project.mkdir(parents=True, exist_ok=True)
    ''')+f'\nSOURCE_PARTS = {json.dumps(parts, ensure_ascii=False, indent=2)}\n'
        +f'SOURCE_ENDS_WITH_NEWLINE = {source_newlines!r}\n'+'''
def materialize_sources(names):
    for name in names:
        path = project/name
        path.parent.mkdir(parents=True, exist_ok=True)
        contents = b''.join((project/fragment).read_bytes().replace(b'\\r\\n', b'\\n')
                            for fragment in SOURCE_PARTS[name])
        if not SOURCE_ENDS_WITH_NEWLINE[name] and contents.endswith(b'\\n'):
            contents = contents[:-1]
        path.write_bytes(contents)
''', tags=['source_setup'])
    cells.append(code('''
        materialize_sources(SOURCE_PARTS)
    '''+f'\nEXPECTED_FILES = {json.dumps(expected_hashes, ensure_ascii=False, indent=2)}\n'+'''
changed_files = [name for name, expected in EXPECTED_FILES.items()
                 if hashlib.sha256((project/name).read_bytes()).hexdigest() != expected]
print('已编辑的源码文件', changed_files)
''', tags=['source_integrity']))

    markdown('## 11. 启动完整实验或读取已有结果\n\n默认寻找同代码版本、同种子、同学习率和轮数设置的已有目录。`analysis` 直接读结果，`train` 会复用完成记录并恢复检查点。修改实验方法时，可填写新的 `RUN_NAME` 保存新结果。')
    cells.append(code('''
        runs = BASE/'sv_subtask2_lora_models'
        experiment_root = runs/EXPERIMENT_NAME
        matching = []
        for path in experiment_root.glob(f'*/seed-{SEED}/protocol.json'):
            saved = json.loads(path.read_text(encoding='utf-8'))
            config = saved['config']
            if (saved['source_hash'] == EXPECTED_SOURCE_HASH and saved['seed'] == SEED
                    and config['max_epochs'] == MAX_EPOCHS and config['learning_rates'] == LEARNING_RATES
                    and saved.get('variant') == VARIANT
                    and (VARIANT is None or config[f'{VARIANT}_decay'] == DECAY)):
                matching.append(path)
        if RUN_NAME is None:
            if matching:
                RUN_NAME = max(matching, key=lambda p: p.stat().st_mtime).parent.parent.name
            else:
                RUN_NAME = DEFAULT_RUN_NAME
        if not RUN_NAME or RUN_NAME in ('.', '..') or Path(RUN_NAME).name != RUN_NAME:
            raise ValueError('RUN_NAME 必须是一个目录名')
        output = experiment_root/RUN_NAME/f'seed-{SEED}'
        output.mkdir(parents=True, exist_ok=True)
        print('本次模式', MODE, '实验目录', output)
        show_progress(output)

        if MODE == 'train':
            lock = output/'model_lock.json'
            if not lock.is_file():
                lock.write_text(json.dumps({MODEL_NAME+'@main': MODEL_REVISION}), encoding='utf-8')
            command = [sys.executable, '-u', str(project/'scripts/run_s2_lora_model.py'),
                       '--project', str(project), '--output', str(output), '--candidate', CANDIDATE,
                       '--seed', str(SEED), '--epochs', str(MAX_EPOCHS),
                       '--learning-rates', *map(str, LEARNING_RATES)]
            if VARIANT is not None:
                command.extend([f'--{VARIANT}-decay', str(DECAY)])
            local_log = project/'training.log'
            tail = deque(maxlen=60)
            try:
                with local_log.open('w', encoding='utf-8') as log:
                    with subprocess.Popen(command, cwd=project,
                                          env={**os.environ, 'PYTHONPATH': str(project/'src')},
                                          stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                                          text=True, encoding='utf-8', errors='replace') as job:
                        last_sync = monotonic()
                        for line in job.stdout:
                            log.write(line)
                            log.flush()
                            tail.append(line)
                            print(line, end='', flush=True)
                            if monotonic()-last_sync >= 60:
                                sync_log(local_log, output/'training.log')
                                last_sync = monotonic()
                        return_code = job.wait()
            finally:
                if local_log.is_file():
                    sync_log(local_log, output/'training.log')
            if return_code:
                raise RuntimeError('训练失败，末尾日志如下\\n'+''.join(tail))
    '''))

    markdown('## 12. 汇总指标、逐词表现与资源开销\n\n读取原有分析结果，查看 F1、AP、误判数量和资源统计。分析包可以在当前单元按提示上传。')
    cells.append(code('''
        from zipfile import ZipFile
        archive_path = output/f'{EXPERIMENT_NAME}-analysis.zip'
        summary_path = output/'summary.json'
        if summary_path.is_file():
            summary = json.loads(summary_path.read_text(encoding='utf-8'))
        else:
            if not archive_path.is_file():
                print('请上传已有分析包', archive_path.name)
                uploaded = files.upload()
                with ZipFile(__import__('io').BytesIO(uploaded[archive_path.name])) as archive:
                    summary = json.loads(archive.read('summary.json'))
                if (summary['protocol']['candidate'] != CANDIDATE
                        or summary['protocol'].get('variant') != VARIANT):
                    raise ValueError('上传的结果包与当前模型或改进方法不一致')
                archive_path.write_bytes(uploaded[archive_path.name])
            else:
                with ZipFile(archive_path) as archive:
                    summary = json.loads(archive.read('summary.json'))
        from semeval_task3.pipeline import dataset_hash
        saved_protocol = summary['protocol']
        if (saved_protocol['candidate'] != CANDIDATE or saved_protocol.get('variant') != VARIANT
                or saved_protocol['seed'] != SEED or saved_protocol['data_hash'] != dataset_hash(dataset)):
            raise ValueError('结果包的模型、方法、种子或数据与当前配置不一致')
        print('评分器', summary['scorer'])
        print('结果对应源码版本', saved_protocol['source_hash'])
        display(pd.DataFrame([{k: v for k, v in summary['metrics'].items() if k != 'per_word'}]))
        per_word = pd.DataFrame.from_dict(summary['metrics']['per_word'], orient='index')
        display(per_word[['n', 'f1', 'raw_ap', 'calibrated_ap', 'precision', 'recall',
                          'tp', 'fp', 'fn', 'tn', 'predicted_positive_rate']])
        selections = []
        for fold, saved in summary['folds'].items():
            member, = saved['selection']['members']
            selections.append({'fold': fold, 'words': saved['heldout_words'],
                               'learning_rate': member['config']['learning_rate'], 'epochs': member['epochs'],
                               'threshold': saved['selection']['threshold'],
                               'calibration_slope': member['calibration']['a'],
                               'f1': saved['metrics']['mean_word_f1']})
        display(pd.DataFrame(selections))
        display(pd.DataFrame([{k: v for k, v in summary['resources'].items() if k != 'by_fold'}]))
        weekly_summary = {
            'experiment': EXPERIMENT_NAME,
            'word_mean_f1': summary['metrics']['mean_word_f1'],
            'word_mean_raw_ap': summary['metrics']['mean_word_raw_ap'],
            'word_mean_calibrated_ap': summary['metrics']['mean_word_calibrated_ap'],
            'false_positives': int(per_word['fp'].sum()),
            'false_negatives': int(per_word['fn'].sum()),
            'fit_hours': summary['resources']['total_fit_seconds']/3600,
            'peak_allocated_gib': summary['resources']['peak_allocated_bytes']/2**30,
        }
        display(pd.DataFrame([weekly_summary]))
    '''))
    cells.append(code('''
        import matplotlib.pyplot as plt
        figure, axes = plt.subplots(1, 2, figsize=(14, 4))
        per_word[['f1', 'raw_ap', 'calibrated_ap']].plot.bar(ax=axes[0])
        axes[0].set_ylabel('Score')
        axes[0].set_ylim(0, 1)
        per_word[['fp', 'fn']].plot.bar(ax=axes[1])
        axes[1].set_ylabel('Samples')
        figure.suptitle(EXPERIMENT_NAME)
        figure.tight_layout()
        plt.show()
    '''))
    markdown('## 13. 导出与周报记录\n\n分析包保存配置、逐条留出预测、选参过程和指标。周报可以同时记录逐词平均 F1、AP、误判数量、拟合耗时，以及单种子和参考评分器的评价范围。')
    cells.append(code('''
        print('分析包', archive_path)
        if archive_path.is_file():
            files.download(str(archive_path))
        else:
            print('当前目录尚无完整分析包，可通过 train 模式完成剩余五折后导出。')
    '''))
    return {'nbformat': 4, 'nbformat_minor': 4, 'metadata': {
        'accelerator': 'GPU', 'kernelspec': {'name': 'python3', 'display_name': 'Python 3', 'language': 'python'}},
        'cells': cells}


def build(candidates=None):
    for experiment in NOTEBOOKS if candidates is None else candidates:
        stem = 'xlm_roberta_large_lora_'+experiment.rsplit('-', 1)[-1] if experiment.endswith(('-ema', '-llrd')) else experiment.replace('-', '_')+'_lora'
        path = ROOT/'notebooks'/f'sv_subtask2_{stem}.ipynb'
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(make_notebook(experiment), ensure_ascii=False, indent=1)+'\n', encoding='utf-8')
        print(path)


if __name__ == '__main__':
    build()
