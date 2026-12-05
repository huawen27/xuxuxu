# 最佳方法快照（2026-11-29，instruct 实验前）

本文件记录在尝试 instruct 方案之前的最佳瑞典语配置、结果与复现方式。instruct 实验使用独立分支和新实验 ID，不覆盖本快照。

## 0.3 2026-11-30 阈值规则：幂变换 Otsu（当前最佳）

32B 的 yes/no 分数是 log-odds；负例尾部很长，逐词直接 Otsu 的切点会被极端负分拉低，正例率被高估。先做保号幂变换 `sign(s)·|s|^0.6`，在变换空间做 Otsu，再把切点逆变换回原尺度：

| 规则（32B，极简提示词） | dev macro-F1 |
|---|---:|
| 每词 30% 分位 | 0.5908 |
| 每词 Otsu | 0.6417 |
| **每词 幂变换 Otsu（α=0.6）** | **0.6932** |
| 逐词最优阈值（oracle） | 0.7286 |

α=0.6 在 10 折 leave-one-word-out 中每折都被选中（LOWO 均值 0.6932）；逐词 bootstrap 相对原 Otsu 平均 +0.052（95% CI +0.012..+0.097），10 个词中 8 个提升。`sign(s)·log1p(0.2|s|)` 给 0.6906，说明增益来自尾部压缩，而不是某个特定变换。实现：`decisions.transformed_otsu_threshold`；导出用 `run_final_export.py --s2-mode gguf --gguf-model <gguf> --threshold-rule otsu --otsu-exponent 0.6`，已在 AutoDL 上用 S1-00 端到端验证 S2=0.6932。

负结果：

- 与 14B、few-shot、Swedish 提示词的分数做秩/z 融合，dev 最好 0.7077，但 LOWO 只有 0.6901，低于单模型 0.6932，不采用。
- Swedish 提示词 + ja/nej：raw Otsu 0.6630，幂变换 0.6755；per-word oracle 0.7452 更高，但阈值更难定。
- 1-5 评分（expected digit）：raw Otsu 0.5920，中心化幂变换 0.6153，明显低于 yes/no 的分级信号。
- 14B 1-shot 少样本：0.6131。

最终提交：S1 沿用 S1-02-k 预测，S2 = 32B + 极简提示词 + 幂变换 Otsu，官方评分 1a 0.8021、1b 0.6682、S2 **0.6932**，无格式错误。文件 `结果分析/2026_11_30/final-32b-power/`，本地备份 `backups/2026-11-30-32b-power/`。

## 0.2 2026-11-30 32B GGUF 更新（后被 0.3 的阈值规则超过）

AutoDL RTX 4080 32GB 上用 llama.cpp 对 Qwen2.5-32B-Instruct（Q4_K_M GGUF，5 分片）打分，沿用极简提示词和 yes/no logit 差：

| 方案 | 官方 dev macro-F1 |
|---|---:|
| 32B GGUF，固定 30% 分位 | 0.5908 |
| **32B GGUF，每词 Otsu** | **0.6417** |
| 32B GGUF，逐词最优阈值（oracle） | 0.7286 |
| 14B（transformers bnb 4-bit），每词 Otsu | 0.6322 |

32B 比 14B 高 0.0095；逐词看 `förort`、`herre`、`kvinna` 提升，`exportera`、`skär`、`suga` 下降。与 7B、14B、few-shot 的秩融合均变差（最好 0.5843），最终只用 32B 单模型。

负结果：14B leave-one-word-out 1-shot 少样本（`scripts/instruct_fewshot.py`）Otsu 0.6131，低于零样本 0.6322，不采用。

最终提交：S1 沿用 S1-02-k 预测，S2 换成 32B GGUF + 每词 Otsu，官方评分 1a 0.8021、1b 0.6682、S2 **0.6417**，格式错误无。文件 `结果分析/2026_11_30/final-32b-minimal/`，本地备份 `backups/2026-11-30-32b-minimal/`。该 S2 已被 0.3 的幂变换 Otsu（0.6932）取代。

导出：`run_final_export.py` 新增 `--s2-mode gguf --gguf-model <gguf> --threshold-rule otsu`（llama.cpp），并在 AutoDL 上用 S1-00 端到端验证 S2=0.6417。注意 llama.cpp 0.3.38 的 `llama.scores` 是二维数组，须取 `n_tokens-1` 行（commit `fc12d9e`）；GGUF 模型与 llama.cpp 只在 AutoDL 上，测试期需在该机重跑。

## 0.1 2026-11-30 14B instruct 更新

AutoDL RTX 4080 32GB 上使用 Qwen2.5-14B-Instruct（bnb 4-bit），测试三种提示词：

| 提示词 | 固定 30% 分位 | 每词 Otsu |
|---|---:|---:|
| 直接 | 0.5595 | 0.5485 |
| 定义优先 | 0.5703 | 0.5922 |
| **极简** | **0.5920** | **0.6322** |

最终 S2 采用 **14B + 极简提示词 + 每词 Otsu**，dev 官方 macro-F1 **0.6322**。最终导出流程 `run_final_export.py --s2-mode instruct --prompt-style minimal --threshold-rule otsu` 已在 AutoDL 上用 S1-00 端到端验证（S2 0.6322）。32B 的 transformers/AWQ 路径因依赖限制未跑通，后改用 GGUF + llama.cpp 成功，见 0.2。与 S1-02-k 组合的新提交：1a 0.8021、1b 0.6682、S2 0.6322，文件在 `结果分析/2026_11_30/final-14b-minimal/`，本地备份 `backups/2026-11-30-14b-minimal/`。标签 `best-s2-14b-2026-11-30`。

## 0. 2026-11-29 晚间更新（instruct）

在 instruct 分支上尝试了零样本 instruct 模型打分：

| S2 方案 | 官方 dev macro-F1 |
|---|---:|
| 合成 large 零样本 | 0.4850 |
| Qwen2.5-3B-Instruct 零样本 | 0.4931 |
| Qwen2.5-7B-Instruct 零样本 | 0.5198 |
| **7B instruct + 合成 large（0.7/0.3，每词 30% 分位）** | **0.5294** |

7B 与合成的权重在每个外层折的训练词上独立选出 0.7，属于诚实估计。用该集成 S2 与 S1-02-k 的 S1 预测组成新提交：

| 指标 | 结果 |
|---|---:|
| 1a BCubed | 0.8021 |
| 1b Spearman | 0.6682 |
| S2 macro-F1 | **0.5294** |

新提交：`结果分析/2026_11_29/final-ensemble/SV_submission.zip`；本地备份：`backups/2026-11-29-instruct/`。instruct 代码在 `instruct-experiments` 分支；pre-instruct 快照仍由标签 `best-pre-instruct-2026-11-29-r1` 和 `backups/2026-11-29-pre-instruct/` 保留。

## 1. 结果（10 个 dev 词，官方口径）

| 指标 | 数值 |
|---|---:|
| Subtask 1a BCubed | 0.8021 |
| Subtask 1b Spearman | 0.6682 |
| Subtask 2 macro-F1 | 0.4850 |

完整提交：`backups/2026-11-29-pre-instruct/submission/SV_submission.zip`（本地备份，不随仓库分发）。

## 2. 最佳 Subtask 1

- 表示：XL-DURel 冻结目标词表示。
- 聚类：层次平均链接；候选包括绝对距离阈值、按词距离分位数、kclusters（k=2–12）、绝对/相对重叠。
- 选择目标：1a BCubed 与 1b Spearman 的加权和，权重 0.5/0.5；内层词级 OOF 选择。
- 最终：全量 dev 重新 refit，用同一选择目标。
- 结果：1a 0.8021，1b 0.6682。

已知负结果（不应用于最终提交）：

- silhouette 自动选簇数、只按 1b 选择、1b 权重 0.7、全局最少 2 簇、事后拆分单簇词、XL-LEXEME/XL-DURel 冻结融合；
- 加入 `complete` linkage 候选（2026-11-30，AutoDL 复跑，临时覆盖 `methods=[average,stability,complete]`，默认 config 未改）：内层 5 折仍全部选 `average` + 绝对阈值 0.4，1a/1b 与基线完全相同（0.8021/0.6682）；
- 双编码器 + 用例对融合（S1-05）超过 12 小时限制被取消，无结果。

## 3. 最佳 Subtask 2

- 模型：合成英语同义/异义 pair 上训练的 XLM-R large cross-encoder（LoRA）。
- 推理：对每个 (用法, 释义) 对打分；每个词按分数取前 30% 为正例。
- 结果：官方 macro-F1 0.4850。
- 合成 base 模型为 0.4827；监督模型最好 0.373；全负基线 0.361。

## 4. 复现入口

数据集：`wenhua1996/semeval-task3-sv`（快照对应的数据版本为 v21）。关键 kernel：

| 用途 | Kernel |
|---|---|
| S1 最佳 | `wenhua1996/semeval-sv-s1-02-k` |
| 合成 pair 训练（large） | `wenhua1996/semeval-sv-syn-pair-large` |
| 合成模型瑞典语零样本评估 | `wenhua1996/semeval-sv-eval-large` |
| 合成 S2 提交导出 | `wenhua1996/semeval-sv-syn-export` |
| 完整最终提交 | `wenhua1996/semeval-sv-final-s1-02-k` |

关键命令（Kaggle 驱动）：

```powershell
$env:PYTHONPATH='src'

python -X utf8 kaggle/build_kernel.py --name s1-02-k --task s1 --experiment-id S1-02 --objective combined --weight-1b 0.5
python -X utf8 kaggle/run_kernel.py push --name s1-02-k

python -X utf8 kaggle/build_kernel.py --name final-s1-02-k --task final --experiment-id S1-02 --objective combined --weight-1b 0.5
python -X utf8 kaggle/run_kernel.py push --name final-s1-02-k
```

## 5. 代码与备份

- Git 检查点：`best-pre-instruct-2026-11-29` 和 rebase 后的 `best-pre-instruct-2026-11-29-r1`。
- 本地完整备份：`backups/2026-11-29-pre-instruct/`，包含：
  - `submission/`：最终 ZIP、两个 JSONL、官方评分结果、manifest；
  - `analysis/`：S1-02 最佳运行的 metrics、逐词、OOF 预测、聚类摘要、合成模型零样本评估；
  - `models/`：`synthetic_pair_base`、`synthetic_pair_large` 适配器；
  - `config/`：`sv.yaml`、`word_folds.json`。
- Kaggle 数据集版本不可变，v21 保留本快照所需的代码、数据和适配器。

## 6. 使用限制

- 所有成绩来自 10 个开发词、单个种子 42；正式测试为 40 词，2027 年 1 月开始。
- 合成英语数据没有释义，只用于同义/异义 pair 训练。
- 若 instruct 实验失败，恢复本快照：`git checkout best-pre-instruct-2026-11-29-r1`，并使用 `backups/2026-11-29-pre-instruct/submission/` 中的提交文件。