"""Generate the Chinese entry notebook; all code cells are ordinary Python."""
import json
import textwrap
from pathlib import Path

ROOT=Path(__file__).resolve().parents[1]
cells=[]


def md(text):
    cells.append({'cell_type':'markdown','metadata':{},'source':textwrap.dedent(text).strip().splitlines(keepends=True)})


def code(text):
    cells.append({'cell_type':'code','metadata':{},'source':textwrap.dedent(text).strip().splitlines(keepends=True),'execution_count':None,'outputs':[]})


md('''
# SemEval-2027 Task 3 · 瑞典语双任务实验

本 Notebook 从新 Colab 会话准备项目、数据和 Drive 输出。默认 `validate` 只检查数据，不下载模型、不训练。
所有模型下载、表示抽取、训练和推理限于 Colab CUDA GPU。本地可执行 CPU 数据与格式检查。

**交付时状态：CPU 路径已检查；Colab GPU 尚未实际运行；没有训练成绩或模型权重。**
官方评分包/提交验证器仍待取得。参考结果标为 `reference/unverified`，1b 留空，不能据此认定正式最佳。
先上传项目 ZIP、`dev.zip`，建议同时上传 `input_data_development.zip`。首次依次运行全部单元格。
''')
code('''
from pathlib import Path
import os, sys, json, importlib.util, shutil, zipfile, stat, subprocess
try:
    from google.colab import drive, files
    IN_COLAB = True
except ImportError:
    IN_COLAB = False

# 每次只改这里：validate → smoke → experiments；resume/refit/export/rescore 见后文。
MODE = 'validate'
USE_LORA = True   # 训练 LoRA 适配器与分类头
PROJECT_DIR = Path('/content/semeval_task3') if IN_COLAB else Path.cwd()
DRIVE_BASE = Path('/content/drive/MyDrive/semeval_task3') if IN_COLAB else PROJECT_DIR / 'outputs'
if 'TASK3_TEST_PERSISTENT_DIR' in globals(): DRIVE_BASE = Path(TASK3_TEST_PERSISTENT_DIR)
PROJECT_ZIP = ''  # 可填 Drive 中项目 ZIP 的绝对路径；留空时复用 packages/ 或上传
DATA_ZIP = ''     # dev.zip，内部是 SV/ 目录
INPUT_ZIP = ''    # input_data_development.zip，内部直接是 usages.jsonl / definitions.jsonl

EXPERIMENT_IDS = ['S1-00', 'S1-01', 'S1-02', 'S2-00', 'S2-01']
ACTIVE_SEEDS = [42]  # 入选训练方案再改成 [42,17,2026]，完整保留三个种子的结果
RUN_FROZEN_BASELINES = False
RUN_SUBTASK1_TRAINING = False
RUN_SUBTASK2_TRAINING = False
RUN_ENSEMBLES = False
RESUME_RUN = ''
REFIT_SOURCE_RUN = ''  # 已选中的完整 OOF 运行目录，自动继承方法配置与固定模型提交 ID
REFIT_SEED = 42
EXPORT_S1_RUN = ''
EXPORT_S2_RUN = ''
INPUT_DIRECTORY = ''  # 空值使用小输入目录；可填任何瑞典语输入包的解压目录
OFFICIAL_SCORER = None  # {'adapter': '/.../adapter.py', 'package': '/.../official.zip', 'version': 'v1', 'alignment': '/.../alignment.json'}
RESCORE_RUN = ''
print({'mode': MODE, 'colab': IN_COLAB, 'project': str(PROJECT_DIR), 'persistent': str(DRIVE_BASE)})
''')
md('''
## 1. 挂载与解压

在 Colab 菜单选择 GPU。上传时可一次选择三个 ZIP。原有 `dev.zip` 的正确解压位置是项目的 `dev/`，小输入 ZIP 解压到 `input_data_development/`。
上传包保存到 Drive 的 `packages/`，后续会话自动复用。更新项目时把 `PROJECT_ZIP` 指向新包，并重启运行时。
''')
code('''
if IN_COLAB:
    drive.mount('/content/drive')
    package_store = DRIVE_BASE / 'packages'
    package_store.mkdir(parents=True, exist_ok=True)
    defaults = [package_store/'semeval_task3_lora.zip', package_store/'dev.zip', package_store/'input_data_development.zip']
    explicit_paths = [p for p,default in zip((PROJECT_ZIP, DATA_ZIP, INPUT_ZIP), defaults) if p and Path(p) != default]
    for p in explicit_paths:
        if not Path(p).is_file(): raise FileNotFoundError('指定的 ZIP 不存在: '+p)
    PROJECT_ZIP = PROJECT_ZIP or str(defaults[0])
    DATA_ZIP = DATA_ZIP or str(package_store / 'dev.zip')
    INPUT_ZIP = INPUT_ZIP or str(package_store / 'input_data_development.zip')
    need_data = not (PROJECT_DIR / 'dev/SV/usages.jsonl').exists()
    if not Path(PROJECT_ZIP).is_file() or (need_data and not Path(DATA_ZIP).is_file()):
        print('请上传 semeval_task3_lora.zip。如 Drive 中还没有数据包，同时选 dev.zip 和 input_data_development.zip。')
        uploaded = files.upload()
        for name, payload in uploaded.items():
            if Path(name).name != name or not name.endswith('.zip'): raise ValueError('仅接受 ZIP 文件名')
            (package_store / name).write_bytes(payload)
        del uploaded
    if Path(PROJECT_ZIP).is_file():
        # Load the stdlib-only bootstrap helper from the selected project ZIP.
        import zipimport
        bootstrap_scope = {'__name__':'task3_bootstrap'}
        loader = zipimport.zipimporter(str(Path(PROJECT_ZIP)) + '/src/semeval_task3')
        exec(loader.get_code('packaging'), bootstrap_scope)
        prior_inode = PROJECT_DIR.stat().st_ino if PROJECT_DIR.exists() else None
        bootstrap_scope['extract_versioned'](PROJECT_ZIP, PROJECT_DIR)
        if prior_inode is not None and prior_inode != PROJECT_DIR.stat().st_ino and any(k.startswith('semeval_task3') for k in sys.modules):
            raise RuntimeError('项目包已更新，请重启 Python 运行时后从头运行，避免复用旧模块')
sys.path.insert(0, str(PROJECT_DIR / 'src'))
from semeval_task3.packaging import extract_versioned
if IN_COLAB:
    if Path(DATA_ZIP).is_file(): extract_versioned(DATA_ZIP, PROJECT_DIR / 'dev')
    if Path(INPUT_ZIP).is_file(): extract_versioned(INPUT_ZIP, PROJECT_DIR / 'input_data_development')
os.chdir(PROJECT_DIR)
assert (PROJECT_DIR / 'dev/SV/usages.jsonl').is_file(), '未找到开发数据，请检查 dev.zip 解压位置'
''')
md('''
## 2. 环境与配置

保留 Colab 自带的 PyTorch；其余依赖采用兼容版本范围，成功 smoke 后保存当次完整 `pip freeze`。
当前依赖范围尚未经实际 Colab 验证，不能称为已验证锁文件。模型第一次使用时把 revision 解析为固定提交 ID。
''')
code('''
if IN_COLAB:
    subprocess.run([sys.executable, '-m', 'pip', 'install', '-q', '-r', str(PROJECT_DIR/'requirements-colab.txt')], check=True)
    subprocess.run([sys.executable, '-m', 'pip', 'install', '-q', '--no-deps', '-e', str(PROJECT_DIR)], check=True)
from semeval_task3.runtime import environment, atomic_json, load_json, require_colab_gpu
from semeval_task3.pipeline import prepare, smoke, run_selected, run_experiment, refit, export_final, summarize_seeds, plot_run, rescore_run
from semeval_task3.artifacts import result_table
CONFIG = json.loads((PROJECT_DIR/'configs/sv.yaml').read_text(encoding='utf8'))  # JSON 是合法 YAML 子集
CONFIG['classification']['lora'] = USE_LORA
CONFIG.update(mode=MODE, data_dir=str(PROJECT_DIR/'dev/SV'),
              subset_dir=str(PROJECT_DIR/'input_data_development') if (PROJECT_DIR/'input_data_development/usages.jsonl').exists() else None,
              persistent_dir=str(DRIVE_BASE), cache_dir=str(DRIVE_BASE/'cache'),
              selected_experiments=EXPERIMENT_IDS, active_seeds=ACTIVE_SEEDS,
              run_smoke=MODE=='smoke', run_frozen_baselines=RUN_FROZEN_BASELINES,
              run_subtask1_training=RUN_SUBTASK1_TRAINING, run_subtask2_training=RUN_SUBTASK2_TRAINING,
              run_ensembles=RUN_ENSEMBLES, official_scorer=OFFICIAL_SCORER)
env = environment()
if MODE in ('smoke','experiments','resume','refit','export'): env = require_colab_gpu()
atomic_json(DRIVE_BASE/'reports/SV/environment.json', env)
if IN_COLAB:
    frozen = subprocess.check_output([sys.executable,'-m','pip','freeze'], text=True)
    (DRIVE_BASE/'reports/SV/environment-requirements.txt').write_text(frozen, encoding='utf8')
print(json.dumps(env, ensure_ascii=False, indent=2))
''')
md('''
## 3. 数据审计与固定划分

预期 1,983 个用例、10 个词、10 个时期、262 个多标签用例；小输入的 581 条全部与开发集重合。
不把小输入当独立验证集。外层五折、每折两个整词；内层四折。缺失时期保留空白。
''')
code('''
DATASET, FOLDS, audit_report = prepare(CONFIG)
print({k:audit_report.get(k) for k in ['usages','words','periods','definitions','multi_label','subset_overlap','sampling_count_file']})
print(json.dumps(FOLDS, ensure_ascii=False, indent=2))
print('评分器:', load_json(DRIVE_BASE/'reports/SV/scorer_manifest.json'))
print('审计/划分:', DRIVE_BASE/'reports/SV/data_audit.json', DRIVE_BASE/'splits/SV/word_folds.json')
''')
md('''
## 4. GPU 小规模检查与恢复

设置 `MODE='smoke'` 和 `USE_LORA=True` 后从头运行。小规模训练在第 1 步保存，创建全新训练对象恢复至第 4 步，再重载 LoRA 权重核对预测。
输出的 `checkpoint_bytes` 是续训文件大小，`weights_bytes` 是推理权重文件大小。通过后启动 `S2-01`，继续使用 `USE_LORA=True`。
''')
code('''
SMOKE_RESULT = None
if MODE == 'smoke':
    SMOKE_RESULT = smoke(CONFIG)
    print(json.dumps(SMOKE_RESULT, ensure_ascii=False, indent=2))
else:
    print('未启动 smoke；当前为', MODE)
''')
md('''
## 5. 逐项运行实验

设置 `MODE='experiments'` 并开启对应开关。初次只用种子 42，先跑基础模型。

| ID | 内容 | 开关 |
|---|---|---|
| S1-00/01/02、S2-00 | 单簇、XL-LEXEME、XL-DURel、恒正/恒负参照 | RUN_FROZEN_BASELINES |
| S1-03/04 | 重叠归属、用例对判别 | RUN_SUBTASK1_TRAINING |
| S1-05 | 词义表示及用例对校准融合（含信号消融） | RUN_ENSEMBLES |
| S2-01/02/03 | XLM-R Base/Large、KB-BERT 释义匹配 | RUN_SUBTASK2_TRAINING |
| S2-04 | 训练折内校准的概率集成，包含单模型对照 | RUN_ENSEMBLES |

搜索范围在 `configs/sv.yaml`，也可在下方运行前修改 `CONFIG`。初轮为学习率 1e-5/2e-5、普通/按词加权损失；最多 8 轮，内层早停 patience=2。
内层各折都有预测的共同轮数参与选择，外层按已选轮数训练。不会按外层分数早停。完整 OOF 汇总后评分，1b 不平均五个二词折的 Spearman。
较长搜索可跨 Colab 会话恢复；不要同时从两个 Notebook 写入同一运行目录。
''')
code('''
RUN_PATHS = []
if MODE == 'experiments':
    print('完整实验配置:', json.dumps({'experiments':EXPERIMENT_IDS, 'seeds':ACTIVE_SEEDS,
          'outer_folds':5, 'inner_folds':4, 'models':CONFIG['models'], 'output':str(DRIVE_BASE/'runs/SV')}, ensure_ascii=False, indent=2))
    RUN_PATHS = run_selected(CONFIG)
    print('完成的 OOF 运行:', [str(p) for p in RUN_PATHS])
else:
    print('未启动完整实验')
''')
md('''
## 6. 恢复指定 OOF 或最终重训运行

把 `RESUME_RUN` 设置为 Drive 上运行目录并改为 `MODE='resume'`。读取原始配置并验证身份，自动使用完整检查点。
数据、代码、模型 revision 或关键依赖改变时拒绝恢复，需新建运行。模型、优化器、调度器、精度状态、随机状态和数据进度一起恢复。
活动训练保留最新和上一完整检查点。内层分类完成后只保留历史/OOF logits；用例对内层保存校准矩阵后回收权重；外层与最终模型保留推理权重，回收完整优化器状态。
''')
code('''
if MODE == 'resume':
    if not RESUME_RUN: raise ValueError('请设置 RESUME_RUN')
    resume_manifest = load_json(Path(RESUME_RUN)/'manifest.json')
    resume_config = resume_manifest['config']
    if resume_manifest['purpose'] == 'final_refit':
        resumed = refit(resume_config, resume_config['experiment_id'], resume_config['seed'], resume_run=RESUME_RUN)
    else:
        resumed = run_experiment(resume_config, resume_config['experiment_id'], resume_config['seed'], resume_run=RESUME_RUN)
    print('恢复完成:', resumed)
''')
md('''
## 7. 结果、多个种子与错误分析

三个指标分别保留最佳与非支配候选。参考与官方评分登记分离；1a/1b 必须来自同一份聚类预测。
选入的训练方案将 `ACTIVE_SEEDS` 改为 `[42,17,2026]` 重跑，汇总保留全部运行的均值、标准差和逐种子明细。
OOF 是用于选方法的开发估计，不是独立测试成绩。未运行的模型不填数值。
''')
code('''
TABLE = result_table(DRIVE_BASE/'runs', DRIVE_BASE/'reports/SV/results.csv')
SEED_SUMMARY = summarize_seeds(DRIVE_BASE/'runs', DRIVE_BASE/'reports/SV/seed_summary.json')
print('结果行数:', len(TABLE), '种子汇总组数:', len(SEED_SUMMARY))
for row in TABLE: print(row)
for path in RUN_PATHS:
    plot_run(path)
    print('逐词表、错误、分布图:', path)
print('候选登记:', DRIVE_BASE/'registry/SV')
''')
md('''
## 8. 全开发集重训

选定候选后，设置 `MODE='refit'` 和 `REFIT_SOURCE_RUN`（完成的 OOF 运行目录）。自动继承原运行的搜索范围、LoRA 设置与固定模型提交，重新用全部开发词的分组验证选参数，再训练最终模型。
最终模型存在独立 `purpose=final_refit` 目录，不拿训练分数替代 OOF。冻结表示方法也保存全开发词选择出的阈值；1a/1b 有取舍时分别保留两个命名运行，导出只选择其中一个。
最终重训继承所选 OOF 运行的 LoRA 设置。导出时由模型清单指定主模型版本，并载入保存的适配器与分类头。
''')
code('''
FINAL_RUN = None
if MODE == 'refit':
    FINAL_RUN = refit(CONFIG, seed=REFIT_SEED, selected_run=REFIT_SOURCE_RUN)
    print('最终重训运行:', FINAL_RUN)
''')
md('''
## 9. 指定输入推理与导出

设置 `MODE='export'`，填写两个最终重训目录。输入目录只需 usages/definitions，不读取标签。
未知词用已选策略，对其全部时期无标签用例联合归纳。输出按输入顺序，严格核对键和标签类型。
ZIP 只含两个 JSONL，元数据另存。当前仅完成内部格式检查，最终包结构仍需官方提交验证器核对；不自动提交比赛。
''')
code('''
EXPORTED_ZIP = None
if MODE == 'export':
    if not EXPORT_S1_RUN or not EXPORT_S2_RUN: raise ValueError('请填写两个最终重训运行目录')
    incoming_dir = Path(INPUT_DIRECTORY) if INPUT_DIRECTORY else PROJECT_DIR/'input_data_development'
    from datetime import datetime, timezone
    destination = DRIVE_BASE/'exports/SV'/datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S%fZ')
    EXPORTED_ZIP = export_final(EXPORT_S1_RUN, EXPORT_S2_RUN, incoming_dir, destination)
    print('已生成（官方包验证待完成）:', EXPORTED_ZIP)
    if IN_COLAB: files.download(str(EXPORTED_ZIP))
''')
md('''
## 10. 接入官方评分器并重评

官方适配器约定与边界样例见 README。仅加载官方包并不意味着口径已对齐：未通过绑定 SHA256 的边界测试时状态为 `official/adapter-unverified`。
拿到评分包后填写 `OFFICIAL_SCORER`，设置 `MODE='rescore'` 和 `RESCORE_RUN`。重评读取已保存 OOF 预测，生成新运行，保留原参考结果。
后续语言使用独立 `language` 和数据目录，单独审计与登记；瑞典语 GPU 结果和正式部分语言资格确认前不宣称完成扩展。

回传结果时优先提供 `results.csv`、`seed_summary.json`、具体运行的 manifest/metrics/selections、逐词表和 errors；权重保留在 Drive。
''')
code('''
if MODE == 'rescore':
    if not RESCORE_RUN or not OFFICIAL_SCORER: raise ValueError('请配置 RESCORE_RUN 和 OFFICIAL_SCORER')
    print('新评分运行:', rescore_run(RESCORE_RUN, CONFIG))
    TABLE = result_table(DRIVE_BASE/'runs', DRIVE_BASE/'reports/SV/results.csv')
    SEED_SUMMARY = summarize_seeds(DRIVE_BASE/'runs', DRIVE_BASE/'reports/SV/seed_summary.json')
    print('已更新结果行数:', len(TABLE))
print('本次模式:', MODE, '；持久目录:', DRIVE_BASE)
''')

notebook={'nbformat':4,'nbformat_minor':5,'metadata':{'kernelspec':{'display_name':'Python 3','language':'python','name':'python3'},
          'language_info':{'name':'python','version':'3.10'},'colab':{'name':'task3.ipynb','provenance':[]},'accelerator':'GPU'},'cells':cells}
for i,cell in enumerate(cells): cell['id']=f'task3-{i:02d}'
notebook_path = ROOT/'notebooks/task3.ipynb'
notebook_path.parent.mkdir(parents=True, exist_ok=True)
notebook_path.write_text(json.dumps(notebook,ensure_ascii=False,indent=1)+'\n',encoding='utf8')
print(f'Generated {len(cells)} cells')
