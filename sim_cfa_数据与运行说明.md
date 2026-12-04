# `sim_cfa` 运行数据说明与快速上手指南

本文档面向从 GitHub 仓库 [Decision-Analytics-Shared-Bike-Reposition](https://github.com/ThompsonLee1226/Decision-Analytics-Shared-Bike-Reposition)（`main` 分支）拉取 `sim_cfa/` 代码的协作者，说明运行全部仿真、测试、调优与可视化所需的外部数据、目录放置方式及一键复现命令。

---

## 1. 需要哪些数据？（核心仅 2 个压缩包，共 12.2 MB）

GitHub 仓库中的 `sim_cfa/` 已包含完整源码、32 项单元测试、3 套 YAML 配置文件、零泄漏 OOF 预测表（`sim_cfa/outputs/gp_oof_predictions.csv`）以及各类输出表与交互 HTML；出于仓库体积与课程数据规范，**原始输入压缩包未上传至 GitHub**，已统一打包在 **`sim_cfa_运行数据包_20261204.zip`** 中。

| 类别 | 文件路径（相对仓库根目录） | 大小 | 内含关键数据 | 覆盖功能 |
| :--- | :--- | ---: | :--- | :--- |
| **必需①** | `restricted_zgc_data/HW8_新版GP_Arc_Path_Patch_需求预测_20261127.zip` | `11.26 MB` | 30 个 GP 拓扑/坐标/成员格、173 条基础 Path 及其道路折线顶点、322 个 Patch 映射、57 天×8 时段 GP/Patch 借还预测与实测面板、以及 `forecast/` 原始 XGBoost 训练代码与天气/日历特征 | **几乎全部功能**：单元测试、CLI 仿真、Fold 2 消融、Fold 2/3 参数寻优与锁定验收、离线交互看板、50 秒 MP4 视频/HTML 播放器、OOF 预测重算 |
| **必需②** | `restricted_zgc_data/第三组提交文件.zip` | `0.92 MB` | 870 条全对最短路有向弧表（20 km/h 行驶时间与基础 Path 序列）、30 GP + 173 Path 06:30 初始库存与容量上限（855 辆） | 同上（与必需①配对使用） |
| **可选③**（未打入本小包） | `数据/dataset_train_20260921_lsz.csv` | `80.03 MB` | 课程原始订单级 OD 表（含 `start_geohash` / `end_geohash`） | **仅**重新运行 `scripts/plot_phase4_figures.py` 重绘 **图 06（GP01 骑行 OD 闭环图）** 时需要；若不重绘该图完全不需要（成品 PNG 已在仓库 `sim_cfa/outputs/figures/` 内） |

> **重要提示**：核心代码 `sim_cfa/src/sim_cfa/data.py` 直接从上述两个 `.zip` 文件内存读取 CSV，**请保持 `.zip` 原样，不要把里面的两个 `.zip` 再二次解压**！

---

## 2. 目录放置方式（解压即用，无需改配置）

将 `sim_cfa_运行数据包_20261204.zip` **直接解压到你克隆下来的仓库根目录** `Decision-Analytics-Shared-Bike-Reposition/` 下，使目录结构如下所示：

```text
Decision-Analytics-Shared-Bike-Reposition/
├── restricted_zgc_data/                                        <-- 解压后直接位于仓库根目录
│   ├── HW8_新版GP_Arc_Path_Patch_需求预测_20261127.zip          (11.26 MB，保持 zip 原样)
│   └── 第三组提交文件.zip                                       (0.92 MB，保持 zip 原样)
├── 数据/                                                       <-- (可选) 仅重画图 06 时放入
│   └── dataset_train_20260921_lsz.csv                          (80.03 MB)
└── sim_cfa/                                                    <-- 来自 GitHub main 分支
    ├── configs/
    │   ├── default.yaml                                        # 默认相对路径 ../../restricted_zgc_data/*.zip
    │   ├── tuned_7d.yaml                                       # 同上
    │   └── tuned_hub.yaml                                      # 同上（推荐获胜配置）
    ├── src/sim_cfa/
    ├── scripts/
    ├── tests/
    └── outputs/
        └── gp_oof_predictions.csv                              # 仓库已自带零泄漏 OOF 预测表
```

`configs/*.yaml` 中的路径为 `../../restricted_zgc_data/...`（相对 `sim_cfa/configs/` 解析，正好指向仓库根目录的 `restricted_zgc_data/`），因此按上图放置后**无需修改任何一行配置或代码**。

> **Git 注意事项**：不要执行 `git add .` 把 `restricted_zgc_data/` 或 `数据/` 误提交到 GitHub（建议仅提交代码改动，或将其写入你本地的 `.git/info/exclude`）。

---

## 3. Python 环境与依赖安装

- **Python 版本**：`3.10+`（实测 `3.12` 完全通过）
- **核心运行与测试依赖**（必须）：`numpy`、`pandas`、`pyyaml`、`pytest`
- **寻优 / 绘图 / 视频脚本附加依赖**（按需）：
  - 寻优与统计校验（`tune_cfa.py`）：`scipy`
  - 静态图与视频（`animate_route.py`、`plot_phase4_figures.py`、`plot_diagnostics.py`）：`matplotlib`、`opencv-python`、`pillow`
  - 仅重算 OOF 预测（`build_oof_forecasts.py`）时需要：`xgboost`（仓库已自带成品 `outputs/gp_oof_predictions.csv`，普通运行无需安装 `xgboost`）

在 `sim_cfa/` 目录下安装核心包与附加依赖：

```bash
cd Decision-Analytics-Shared-Bike-Reposition/sim_cfa
python -m pip install -e ".[dev]"
# 如需跑寻优、画图与渲染 MP4 视频，再补装：
python -m pip install scipy matplotlib opencv-python pillow
```

---

## 4. 快速验收与全流程复现命令

以下步骤均在 **`sim_cfa/` 目录**下执行。

### 4.1 环境与数据自检（首次放置数据必跑，约 10 秒）

**Windows PowerShell：**
```powershell
$env:PYTHONPATH = "src"
$env:PYTHONDONTWRITEBYTECODE = "1"
$env:PYTEST_DISABLE_PLUGIN_AUTOLOAD = "1"

# 1. 校验推荐配置与两个数据压缩包完整性（正常退出并打印 Network / Calendar 摘要）
python -B -m sim_cfa.cli check --config configs/tuned_hub.yaml

# 2. 运行全部 32 项单元测试（约 7 秒，应显示 32 passed）
python -B -m pytest tests -q -p no:cacheprovider
```

**macOS / Linux (bash / zsh)：**
```bash
export PYTHONPATH="src"
export PYTHONDONTWRITEBYTECODE="1"
export PYTEST_DISABLE_PLUGIN_AUTOLOAD="1"

python3 -B -m sim_cfa.cli check --config configs/tuned_hub.yaml
python3 -B -m pytest tests -q -p no:cacheprovider
```

### 4.2 各场景常用运行命令

以下示例以 `python` 表示（macOS/Linux 替换为 `python3`）：

| 场景 | 命令（在 `sim_cfa/` 下执行） | 预计耗时 | 产物位置 |
| :--- | :--- | :---: | :--- |
| **单次快速仿真对比（CFA vs NRP）** | `python -B -m sim_cfa.cli run --config configs/tuned_hub.yaml --n-days 14 --reps 3` | ~3 秒 | 终端打印汇总（加 `--output out.csv` 可导出） |
| **复现 Fold 2 核心节点消融（10 方案）** | `python -B scripts/run_hub_ablation.py` | ~90 秒 | `outputs/hub_ablation_fold2.{json,csv}` |
| **复现完整三阶段寻优 + Fold 3 锁定验收** | `python -B scripts/tune_cfa.py --oof-csv outputs/gp_oof_predictions.csv --workers 6` | ~6.7 分钟 | `outputs/tuning_oof_results.json`、`outputs/fold3_locked_test.csv`、`configs/tuned_*.yaml` |
| **重生成离线交互诊断看板** | `python -B scripts/build_dashboard.py --config configs/tuned_hub.yaml --oof-csv outputs/gp_oof_predictions.csv` | ~15 秒 | `outputs/sim_dashboard.html`（浏览器双击离线打开） |
| **渲染 50 秒高清路线 MP4 + 交互播放器** | `python -B scripts/animate_route.py --config configs/tuned_hub.yaml --oof-csv outputs/gp_oof_predictions.csv --date 2026-05-12` | ~70 秒 | `outputs/cfa_route_2026-05-12.mp4`、`outputs/cfa_route_player_2026-05-12.html`、3 张关键帧 |
| **仅生成交互播放器（不渲染 MP4）** | 上述命令末尾追加 `--skip-mp4` | ~5 秒 | `outputs/cfa_route_player_<date>.html` |
| **（可选）重算零泄漏 OOF 预测表** | `python -B scripts/build_oof_forecasts.py`（需装 `xgboost`） | ~40 秒 | `outputs/gp_oof_predictions.csv` |
| **（可选）重绘 3 张 300 DPI 核心分析图** | `python -B scripts/plot_phase4_figures.py`（需放 `数据/dataset_train_20260921_lsz.csv`） | ~20 秒 | `outputs/figures/06–08_*.png` |

---

## 5. 常见问题排查

1. **`Archive not found: .../restricted_zgc_data/...zip`**：
   - 请确认 `restricted_zgc_data/` 位于 `sim_cfa/` 的**上一级同级目录**（即仓库根目录），且里面的两个 `.zip` 文件名未被修改或提前解压。
2. **自定义数据目录位置**：
   - 如果想把两个 `.zip` 放在电脑的其他路径，只需修改 `sim_cfa/configs/tuned_hub.yaml`（或 `default.yaml`）顶部的 `paths.hw8_zip` 与 `paths.group3_zip` 即可，支持绝对路径或相对路径。
3. **仅查看已有可视化产物（零环境配置）**：
   - 无需安装任何 Python 包，直接用 Chrome / Edge 双击 GitHub 仓库里自带的 `sim_cfa/outputs/sim_dashboard.html` 或 `sim_cfa/outputs/cfa_route_player_2026-05-12.html` 即可离线完整交互。
