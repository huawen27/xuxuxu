# Kaggle 运行手册

所有 GPU 实验通过 Kaggle script kernel 执行。本地只负责打包、推送、轮询和取回结果。

## 一次性准备

- `kaggle.json` 位于 `~/.kaggle/kaggle.json`（Kaggle Settings → API → Create New Token）。
- 账号完成手机验证，解锁 GPU 与 Internet。
- 私有数据集 `wenhua1996/semeval-task3-sv` 已存在；代码变化后用 `build-dataset --update` 生成新版本。

## 常用命令

```powershell
$env:PYTHONPATH='src'

# 1. 重新打包并上传代码/数据（代码有改动时）
python -X utf8 kaggle/package_dataset.py
python -X utf8 kaggle/run_kernel.py build-dataset --update

# 2. 生成某个实验的 kernel
python -X utf8 kaggle/build_kernel.py --name s2-armc --task s2 --arm C --epochs 4
python -X utf8 kaggle/build_kernel.py --name s1-01 --task s1 --experiment-id S1-01

# 3. 推送、等待、取回
python -X utf8 kaggle/run_kernel.py push  --name s2-armc
python -X utf8 kaggle/run_kernel.py wait  --name s2-armc --interval 120
python -X utf8 kaggle/run_kernel.py fetch --name s2-armc

# 配额
python -X utf8 kaggle/run_kernel.py quota
```

结果在 `kaggle/outputs/<name>/results/`。S2 输出 `sv-processing-analysis.zip`；S1 输出 `S1-0X/` 目录（metrics、逐词 CSV、OOF 预测）。

## 两种任务

| task | 运行内容 | 关键参数 |
| --- | --- | --- |
| `s2` | `scripts/run_s2_processing.py train` | `--arm A/B/C`、`--epochs`、`--learning-rates`、`--decision-rule raw/calibrated` |
| `s2-audit` | 只跑数据审计，不训练（验证环境用） | 同上，无 GPU 需求 |
| `s1` | `pipeline.smoke` + `run_experiment` | `--experiment-id S1-00/S1-01/S1-02/...` |

## 运行机制与坑

- 数据集挂载在 `/kaggle/input/datasets/wenhua1996/semeval-task3-sv`，只读；kernel 直接在该目录执行，产物写 `/kaggle/temp`，只把分析 ZIP/日志/审计 JSON 复制到 `/kaggle/working/results`。
- Kaggle 会**自动解压数据集里的 `.zip`**。官方评分器包因此命名为 `official_package.pkg`；适配器同时支持 `.pkg`、`.zip` 和已解压目录。
- script kernel 的额外文件不会进入 `PYTHONPATH`；入口显式设置 `PYTHONPATH=<project>/src`。
- 单次 kernel 上限 12 小时；当前 5 折 XLM-R Large LoRA 约 6 小时。周配额 30 GPU 小时。
- 失败时 `kaggle kernels output` 仍可取回 `results/FAILED.txt` 与 `run.log`；`fetch` 会先清空旧输出，避免上一次的 `FAILED.txt` 混淆。
- 数据集更新后需等所有版本 `Ready` 再推 kernel；`build-dataset` 会轮询文件可见性，但版本处理状态可用 API 再确认。

## 官方口径提醒

所有新运行必须使用 `configs/sv.yaml` 里的 `official_scorer`。旧 `ref-v1` 的二分类 F1 与官方 per-word macro-F1 不可比；详见根目录 README 的 2026-11-27 小节。