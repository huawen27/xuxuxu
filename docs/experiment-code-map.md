# 主要实验代码地图

更新：2026-11-29。所有命令默认在项目根目录执行，并设置 `$env:PYTHONPATH='src'`（PowerShell）。

## 1. 核心库（`src/semeval_task3/`）

| 文件 | 作用 |
|---|---|
| [data.py](../../src/semeval_task3/data.py) | 读取 `usages/subtask1/subtask2/definitions`，按 `(word, sentence_id)` 严格对齐，保留字符位置与原始文本 |
| [splits.py](../../src/semeval_task3/splits.py) | 固定词级五折、词内四折、OOF 顺序与覆盖校验 |
| [encoding.py](../../src/semeval_task3/encoding.py) | XL-LEXEME/XL-DURel 目标词视图、`<t>...</t>` 标记、冻结表示缓存、tokenizer 兼容处理 |
| [training.py](../../src/semeval_task3/training.py) | CrossEncoder、LoRA、BCE/pairwise/focal 损失、断点续训、检查点与资源记录 |
| [induction.py](../../src/semeval_task3/induction.py) | 层次/图/silhouette/kclusters 聚类、绝对/相对重叠、按词距离分位数、单簇后处理拆分 |
| [decisions.py](../../src/semeval_task3/decisions.py) | Subtask 2 逐词阈值：分位数、Otsu、GMM、中位数 |
| [experiments.py](../../src/semeval_task3/experiments.py) | 阈值/策略选择（全局、分位数、Otsu、GMM、z-score）、内层 OOF、`apply_decision` |
| [pipeline.py](../../src/semeval_task3/pipeline.py) | 两个 selector、官方 scorer 接入、OOF 运行、refit、`predict_final`、`export_submission` |
| [evaluation.py](../../src/semeval_task3/evaluation.py) | 参考评分器 `ReferenceScorer` 与官方适配器加载器 `OfficialScorer` |
| [official_adapter.py](../../src/semeval_task3/official_adapter.py) | 官方 1a/1b/S2 评分适配器（vendored 官方代码，不依赖网络） |
| [s2_metrics.py](../../src/semeval_task3/s2_metrics.py) | S2 逐词诊断（P/R/F1、macro-F1、AP、分数分布、错误类型） |
| [artifacts.py](../../src/semeval_task3/artifacts.py) | 提交 JSONL/ZIP 严格校验与导出 |
| [runtime.py](../../src/semeval_task3/runtime.py) | 运行目录、原子写、缓存、环境/GPU 校验 |
| [splits.py](../../src/semeval_task3/splits.py) / [packaging.py](../../src/semeval_task3/packaging.py) | 划分与项目打包辅助 |

## 2. 主要训练 / 评测入口（`scripts/`）

| 脚本 | 用途 |
|---|---|
| [run_s2_processing.py](../../scripts/run_s2_processing.py) | S2 arm A/B/C/D 的审核、训练、报告；官方指标 + 逐词策略；`--init-adapter` 支持合成模型初始化 |
| [run_s2_lora_model.py](../../scripts/run_s2_lora_model.py) | 通用 S2 LoRA 候选（MiniLMv2-NLI、Megatron-BERT-NLI、XLM-R Large） |
| [run_final_export.py](../../scripts/run_final_export.py) | 最终提交：S1 OOF→refit→predict，S2 合成打分，合并 ZIP，官方评分器验证 |
| [export_synthetic_s2.py](../../scripts/export_synthetic_s2.py) | 只用合成模型导出 S2 预测（固定每词分位数） |
| [prepare_synthetic.py](../../scripts/prepare_synthetic.py) | 合成英语数据 → 同义/异义用例对（修复目标位置、按词切分） |
| [train_synthetic_pairs.py](../../scripts/train_synthetic_pairs.py) | 在合成英语 pair 上训练 XLM-R cross-encoder（LoRA） |
| [evaluate_synthetic_on_sv.py](../../scripts/evaluate_synthetic_on_sv.py) | 合成模型在瑞典语上的零样本 S1/S2 诊断 |
| [rescore_official.py](../../scripts/rescore_official.py) | 用官方口径重评历史 OOF 结果 |
| [analyze_s2_run.py](../../scripts/analyze_s2_run.py) / [analyze_s1_run.py](../../scripts/analyze_s1_run.py) | 单次实验的逐词分析 |
| [simulate_policy.py](../../scripts/simulate_policy.py) | 用保存的 inner-OOF 概率离线模拟逐词策略 |
| [build_official_alignment.py](../../scripts/build_official_alignment.py) | 生成官方评分器 8 个边界用例的 alignment JSON |
| [build_word_folds.py](../../scripts/build_word_folds.py) | 为新的数据集（如 40 词训练集）重建固定词折 |

## 3. 配置与官方包

- [configs/sv.yaml](../../configs/sv.yaml)：语言、数据路径、模型 revision、S1 聚类网格、S2 分类网格、逐词策略、官方 scorer。
- [configs/official_alignment.json](../../configs/official_alignment.json)：官方 scorer 对齐记录（绑定 adapter/package 哈希）。
- [third_party/semeval2027_task3_official/](../../third_party/semeval2027_task3_official/)：官方评分代码原样 vendored（commit `0e69238`）；包使用 `.pkg`，避免 Kaggle 自动解压 `.zip`。

## 4. Kaggle 流水线（`kaggle/`）

| 文件 | 作用 |
|---|---|
| [package_dataset.py](../../kaggle/package_dataset.py) | 打包项目 + `dev/` + `splits/` + `models/` + 合成数据到私有数据集 `wenhua1996/semeval-task3-sv` |
| [build_kernel.py](../../kaggle/build_kernel.py) | 生成 `run.py` + `kernel-metadata.json`；任务类型：`s1`、`s2`、`s2-audit`、`s2-model`、`syn-pair`、`syn-eval`、`syn-export`、`final` |
| [run_kernel.py](../../kaggle/run_kernel.py) | `build-dataset` / `push` / `status` / `wait` / `fetch` / `quota` |
| [README.md](../../kaggle/README.md) | 运行手册与已知坑 |

常用命令：

```powershell
$env:PYTHONPATH='src'

# 本地测试
python -X utf8 -m unittest discover -s tests

# Kaggle 数据集 + 实验
python -X utf8 kaggle/package_dataset.py
python -X utf8 kaggle/run_kernel.py build-dataset --update
python -X utf8 kaggle/build_kernel.py --name s2-armc3 --task s2 --arm C --epochs 4
python -X utf8 kaggle/run_kernel.py push  --name s2-armc3
python -X utf8 kaggle/run_kernel.py wait  --name s2-armc3
python -X utf8 kaggle/run_kernel.py fetch --name s2-armc3

# S1 组合目标（当前最佳 1b 配置）
python -X utf8 kaggle/build_kernel.py --name s1-02-k --task s1 --experiment-id S1-02 --objective combined --weight-1b 0.5
python -X utf8 kaggle/run_kernel.py push --name s1-02-k

# 最终提交（dev 验证）
python -X utf8 kaggle/build_kernel.py --name final-s1-02-k --task final --experiment-id S1-02 --objective combined --weight-1b 0.5
python -X utf8 kaggle/run_kernel.py push --name final-s1-02-k
```

## 5. 关键实验开关

| 开关 | 位置 | 作用 |
|---|---|---|
| `official_scorer` | `configs/sv.yaml` | 启用官方评分器；旧 `ref-v1` 成绩不可直接比较 |
| `decision_policies` | `configs/sv.yaml` | S2 逐词策略候选：`global`、`quantile`、`otsu`、`gmm`、`zscore` |
| `induction.thresholds` / `quantile_thresholds` / `k_values` | `configs/sv.yaml` | S1 聚类阈值、按词距离分位数、kclusters 的 k 网格 |
| `induction.objective` | 配置 / kernel `--objective` | `bcubed_f1`、`spearman_1b`、`combined` |
| `induction.combination_weights` | 配置 / kernel `--weight-1b` | 组合目标中 1b 的权重 |
| `split_singletons` / `min_clusters` | 配置 / kernel | 单簇后处理拆分 / 聚类最小簇数（min_clusters 全局约束已验证会伤害 1a） |
| `init_adapter` | `run_s2_processing.py --init-adapter` | 用合成模型初始化 S2 微调 |
| `pair_pretrained` | `induction` 配置 | S1-04/05 使用预训练 pair 适配器做零样本跨语言打分 |

## 6. 测试与验证

- `tests/` 共 103 个测试（11 个跳过），覆盖官方评分器对齐、逐词策略、聚类模式、提交导出、数据/训练边界。
- 提交格式已用官方 `evaluation.py` 端到端验证：S1-00 + S2-00、以及最终 S1-02 + 合成 S2 的 ZIP 均无 schema 错误。
- 结果归档：`结果分析/2026_11_27/`、`结果分析/2026_11_28/`。