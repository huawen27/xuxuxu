# SemEval-2027 Task 3：瑞典语语义变化实验

本仓库包含 SemEval-2027 Task 3（Semantic Change Across Multiple Time Periods）瑞典语两个子任务的实验代码、官方评分器接入和结果整理。

## 当前开发集结果（10 个 dev 词，官方口径）

| 子任务 | 结果 |
|---|---:|
| Subtask 1a BCubed F1 | 0.8021 |
| Subtask 1b Spearman | 0.6682 |
| Subtask 2 macro-F1 | 0.4850 |

以上为 10 个开发词上的开发估计，不是正式测试成绩。详细实验尝试与结果见 [本周周报](WeeklyReports/2026-11-29-report.md)。

## 数据说明

- 官方数据托管在 [Codabench](https://www.codabench.org/competitions/17510/)；本仓库**不包含**比赛原始数据、模型权重、运行结果或凭据。
- 目前公开的瑞典语数据只有 10 个开发词、1,983 条用例；官方说明为 40 个目标词加 10 个开发词，40 词训练集尚待取得。
- 使用前请按任务规则从 Codabench 获取数据，放到 `dev/SV/`（`usages.jsonl`、`subtask1.jsonl`、`subtask2.jsonl`、`definitions.jsonl`）。部分测试也读取该目录。

## 目录结构

```text
src/semeval_task3/     核心库：数据、划分、编码、训练、聚类、逐词决策、官方评分适配
scripts/               实验入口：S2 训练/评测、S1/S2 最终导出、合成 pair 训练、分析
configs/               数据/模型/搜索空间配置，官方评分器对齐记录
third_party/           官方评分器原样 vendored（含来源与哈希）
kaggle/                Kaggle 数据集打包与 kernel 推送/轮询/取回
tests/                 单元测试（官方评分器对齐、策略、聚类、导出边界）
notebooks/             Colab 时期的历史实验 Notebook
docs/                  代码地图
WeeklyReports/         周报
```

## 快速开始

```powershell
$env:PYTHONPATH='src'
python -X utf8 -m unittest discover -s tests
```

部分测试依赖 `dev/SV`；未放置数据时会跳过或报缺少文件。

主要入口：

- `scripts/run_s2_processing.py`：Subtask 2 的 arm A–D 训练、官方指标与逐词策略。
- `scripts/run_final_export.py`：S1 refit + S2 合成模型打分，生成完整提交 ZIP。
- `scripts/prepare_synthetic.py` / `scripts/train_synthetic_pairs.py`：合成英语同义/异义 pair 数据与跨语言模型训练。
- `kaggle/run_kernel.py`：Kaggle 数据集与 kernel 的推送、轮询、结果取回。

更多说明见 [代码地图](docs/experiment-code-map.md) 和 [Kaggle 运行手册](kaggle/README.md)。

## 官方评分器

官方评分代码来自 [ChangeIsKey/semeval2027-task3](https://github.com/ChangeIsKey/semeval2027-task3)（commit `0e69238`），已原样保存在 `third_party/` 并通过 8 个边界用例与本地适配器对齐。官方指标与旧参考指标不同，历史成绩不能直接沿用。