# 中关村共享单车早高峰需求预测（GP / Arc，三档小时降雨版）

本项目预测中关村 **30 个单车集散点（GP）** 与 **173 条有向路径弧（Arc / Path）** 在工作日早高峰 `06:30–10:30`（8 个半小时时段）的骑行需求。其中 **322 个服务片区（Patch）** 仅作为内部中间变量参与计算 Arc 需求，不作为最终输出结果。

- **GP**：输出每半小时的预计借车量（`departure`）与还车量（`arrival`），单位为 **辆 / 半小时**。
- **Arc（Path）**：在模型内部先预测 322 个 Patch 的借还量，再基于按 8 个时段冻结的 `patch_to_arc_by_slot` 分摊权重表映射，对外输出分配到每条有向弧的**单车净变化量**（`arrival = 分摊还车量 − 分摊借车量`，可正可负，无关联片区的 `A0024` 为 `0`）。
- **气象特征**：采用贴近实际短临天气预报粒度的 **小时降雨三档特征 `rain_level`**：
  - `0`：无雨（`0 mm/h`）
  - `1`：小雨（`0 < mm/h < 2.5`）
  - `2`：中大雨（`≥ 2.5 mm/h`）
- **滚动更新机制**：以周为单位扩展历史真实运营数据重训（6 批模型分别使用 **57 / 62 / 67 / 72 / 76 / 81** 个运营日，覆盖 `2026-05-25` 至 `2026-06-29` 共 25 个运营日，已剔除周末及端午节 `2026-06-19`）；每批仅预测其训练截止日之后的未来日期，零时间泄漏。

> 注：实验阶段测试过的连续降雨量（`precipitation_mm`）变体因实际预报难以精确到毫米未纳入本仓库，已在 `.gitignore` 中排除。

---

## 项目目录

| 路径 | 内容 | GitHub 版 | 代码+数据 ZIP |
|---|---|:---:|:---:|
| [`src/bike_forecast/`](src/bike_forecast/) | 数据加载、日历与三档降雨特征、GP/Patch 训练与推理、8 时段 Arc 分摊权重与守恒校验 | 有 | 有 |
| [`scripts/predict.py`](scripts/predict.py) | 单日早高峰预测入口，加载任意已保存模型并输出 GP / Arc JSON（Patch 仅内部用于计算 Arc） | 有 | 有 |
| [`scripts/rolling_network.py`](scripts/rolling_network.py) | 按周扩展窗口滚动重训并导出全部 6 批模型与 25 天预测 CSV 的主入口 | 有 | 有 |
| [`scripts/rolling_patch.py`](scripts/rolling_patch.py) | 滚动重训共用的订单读取、周度切分与工作日工具函数 | 有 | 有 |
| [`configs/training.yaml`](configs/training.yaml) | 初始 57 日训练起止日期及 4 份历史训练输入相对路径 | 有 | 有 |
| [`models/`](models/) | 已训练好的 6 批周度三档模型（`gp_patch_2026-05-25.json` 至 `gp_patch_2026-06-29.json`），可直接加载预测 | 有 | 有 |
| [`tests/`](tests/) | 校验降雨分档阈值、6 批模型加载、单日无重训推理、天气参数校验与分摊守恒 | 有 | 有 |
| `data/training/` | 初始 57 天（`03-02`–`05-22`）历史计数、GP 成员表、173 弧路网包与小时天气 | — | 有 |
| `data/validation/` | 后续验证期真实订单（`dataset_test_20260921_lsz.csv`）与逐半小时天气（`weather_30min.csv`） | — | 有 |

根目录的 [`pyproject.toml`](pyproject.toml) 声明依赖（`xgboost==3.1.1`、`pandas>=2.0`、`numpy`、`PyYAML`），[`requirements.txt`](requirements.txt) 用于一键安装。[`.gitignore`](.gitignore) 排除所有原始数据集（`/data/`）、运行输出（`/runs/`）、连续雨量实验与压缩包。

---

## 模型与数据口径

1. **GP 与内部 Patch 预测模型（4 个独立通道）**
   - 对 GP 借车、GP 还车以及用于推导 Arc 的内部中间变量 Patch 借车、Patch 还车，分别计算训练期内 `(实体, 时段)` 历史均值，并拟合一条全局带岭惩罚的 Box-Cox 幂次 `PoissonTrend`（$T(t) = \sqrt{1 + 2(b_0 + b_1 u)}$）作为基线 `offset`。
   - 将 $\log(\max(\text{baseline}, 10^{-3}))$ 作为 `base_margin` 输入 XGBoost 回归树（150 棵树，深度 2，学习率 0.05），特征仅为 `(slot, rain_level)`，无滞后特征，因此按周重训、逐日用当天天气预测完全无数据泄漏；对外仅返回 **GP** 与 **Arc** 预测结果。
2. **8 时段固定 `patch_to_arc_by_slot` 分摊权重表**
   - 使用首批 57 天（截至 `2026-05-22`）的 GP 历史分时段借还均值，对每个半小时时段分别计算有向弧得分 $\max(\bar{d}_{\text{from}}/\text{deg}^+ - \bar{a}_{\text{to}}/\text{deg}^-,\, 0)$，同一 Patch 同一时段内按得分归一化（全零时均分），得到形状为 `8 × 2,053` 的分摊权重表，6 批模型共用（`weights_trained_until = 2026-05-22`）。
   - 每个时段全网 Arc 净变化量之和严格等于全网 Patch 还车量减借车量（最大守恒残差 `≤ 3.55e-15` 辆）。
3. **时间与天气对齐**
   - 时段 `slot` 取值 `0–7`，对应北京时间 `06:30, 07:00, 07:30, 08:00, 08:30, 09:00, 09:30, 10:00`（如 `06:30` 覆盖 `06:30–07:00`）。
   - `rain_level` 对应北京时间 `floor(slot_start) + 1h` 结束的小时降雨等级（`0 / 1 / 2`）。

---

## 六批滚动训练与验证期表现（`2026-05-25` 至 `2026-06-29`）

| 批次 `model_date` | 训练天数 | 训练截止日 `trained_until` | 预测日期 `predict_dates` |
|---|---:|---|---|
| `2026-05-25` | 57 | `2026-05-22` | `05-25, 05-26, 05-27, 05-28, 05-29` |
| `2026-06-01` | 62 | `2026-05-29` | `06-01, 06-02, 06-03, 06-04, 06-05` |
| `2026-06-08` | 67 | `2026-06-05` | `06-08, 06-09, 06-10, 06-11, 06-12` |
| `2026-06-15` | 72 | `2026-06-12` | `06-15, 06-16, 06-17, 06-18`（跳过端午 `06-19`） |
| `2026-06-22` | 76 | `2026-06-18` | `06-22, 06-23, 06-24, 06-25, 06-26` |
| `2026-06-29` | 81 | `2026-06-26` | `06-29`（仅天气、无实绩） |

在有实绩的 **24 个运营日**（192 个早高峰半小时，其中 17 个有雨时段）上，三档模型核心指标如下（相比旧二值模型，有雨时段 GP 偏差由 `-24.50%` 收窄至 `-11.13%`，总体 WMAPE 降至 `34.57%`）：

| 评估范围 | 层级与方向 | WMAPE (%) | MAE（辆） | RMSE（辆） | Bias (%) | R² |
|---|---|---:|---:|---:|---:|---:|
| 总体（24 天） | GP 借还合并 | `34.57` | `1.7147` | `3.3577` | `+0.49` | `0.9106` |
| 总体（24 天） | GP 借车 | `34.96` | `1.6967` | `3.9361` | `+2.16` | `0.9276` |
| 总体（24 天） | GP 还车 | `34.19` | `1.7327` | `2.6561` | `-1.10` | `0.8153` |
| 有雨时段（17 时段） | GP 借还合并 | `39.66` | `1.7685` | `3.7520` | `-11.13` | `0.8889` |

---

## 快速上手

### 1. 安装依赖（Python 3.10+）

```bash
python -m pip install -r requirements.txt
```

### 2. 直接单日预测（无需原始数据集，直接加载 `models/`）

按时间顺序通过 `--rain-level` 传入 `06:30` 至 `10:00` 的 8 个降雨等级（`0` 无雨、`1` 小雨、`2` 中大雨）：

```bash
python scripts/predict.py --gp-patch-model models/gp_patch_2026-06-29.json --date 2026-06-29 --rain-level 2 1 1 1 1 1 1 1 > forecast.json
```

输出为 JSON 对象，仅包含 `gp`（240 条）与 `arc`（1,384 条）两张表（Patch 作为内部中间变量不输出）。

### 3. 完整复现 6 批按周滚动训练（需具备 `data/` 目录）

- **使用代码+数据 ZIP 包**：解压后 `data/training/` 与 `data/validation/` 已按相对路径就绪，直接在项目根目录运行：

```bash
python scripts/rolling_network.py configs/training.yaml runs/reproduction
```

- **从 GitHub 克隆**：需先自行补齐 `data/training/`（4 份历史训练文件）与 `data/validation/`（`dataset_test_20260921_lsz.csv`、`weather_30min.csv`），或通过 `--orders`、`--weather` 显式指定路径：

```bash
python scripts/rolling_network.py configs/training.yaml runs/reproduction --orders /path/to/dataset_test_20260921_lsz.csv --weather /path/to/weather_30min.csv
```

命令将在 `runs/reproduction/` 下完整生成 `models/`（6 个模型 JSON）、`gp_predictions.csv`、`arc_predictions.csv` 与 `schedule.csv`（不导出 Patch 中间表）。

### 4. 运行测试

```bash
python -m pip install -e ".[test]"
python -B -m pytest -q -p no:cacheprovider
```
