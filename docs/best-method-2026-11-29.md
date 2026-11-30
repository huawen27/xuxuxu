# 最佳方法快照（2026-11-29，instruct 实验前）

本文件记录在尝试 instruct 方案之前的最佳瑞典语配置、结果与复现方式。instruct 实验使用独立分支和新实验 ID，不覆盖本快照。

## 0.1 2026-11-30 14B instruct 更新

AutoDL RTX 4080 32GB 上使用 Qwen2.5-14B-Instruct（bnb 4-bit），测试三种提示词：

| 提示词 | 固定 30% 分位 | 每词 Otsu |
|---|---:|---:|
| 直接 | 0.5595 | 0.5485 |
| 定义优先 | 0.5703 | 0.5922 |
| **极简** | **0.5920** | **0.6322** |

最终 S2 采用 **14B + 极简提示词 + 每词 Otsu**，dev 官方 macro-F1 **0.6322**。最终导出流程 `run_final_export.py --s2-mode instruct --prompt-style minimal --threshold-rule otsu` 已在 AutoDL 上用 S1-00 端到端验证（S2 0.6322）。32B 因 CUDA/AWQ 依赖限制停止，保留 14B。与 S1-02-k 组合的新提交：1a 0.8021、1b 0.6682、S2 0.6322，文件在 `结果分析/2026_11_30/final-14b-minimal/`，本地备份 `backups/2026-11-30-14b-minimal/`。标签 `best-s2-14b-2026-11-30`。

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