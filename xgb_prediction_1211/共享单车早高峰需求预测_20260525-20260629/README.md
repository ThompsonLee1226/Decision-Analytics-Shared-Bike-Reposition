# 中关村共享单车早高峰需求预测结果（2026-05-25 至 2026-06-29）

本压缩包为 **小时降雨三档 XGBoost 滚动预测模型** 在 `2026-05-25` 至 `2026-06-29`（共 **25 个运营日**，剔除周末及端午节 `2026-06-19`）的完整早高峰（`06:30–10:30`）预测结果与对应 6 批已训练模型，面向下游调度仿真、评测或可视化直接调用。

---

## 一、压缩包文件清单

| 文件 / 目录 | 说明 | 行数 / 数量 |
|---|---|---:|
| `gp_predictions.csv` | **30 个集散点（GP）**每半小时借车/还车预测与实绩 | `6,000` 行（25 天 × 8 时段 × 30 GP） |
| `arc_predictions.csv` | **173 条有向弧（Arc / Path）**每半小时净到达量预测（由内部 Patch 中间变量分摊得到） | `34,600` 行（25 天 × 8 时段 × 173 Arc） |
| `schedule.csv` | 6 批周度滚动模型的训练天数、训练截止日与对应预测日期 | `6` 行 |
| `models/` | 6 批已训练的 JSON 模型（`gp_patch_2026-05-25.json` 至 `2026-06-29.json`），可配合代码包对新日期或自定义天气直接推理 | `6` 个文件 |
| `README.md` | 本说明文档 | — |

> 所有 CSV 均采用 `UTF-8 with BOM (utf-8-sig)` 编码，可直接用 Excel 或 Python `pandas.read_csv()` 打开，不会乱码。

---

## 二、各文件字段含义与口径

### 1. 通用时间与气象字段
- `date`：运营日期（`YYYY-MM-DD`，北京时间），覆盖 `2026-05-25` 至 `2026-06-29` 共 25 个工作日（已剔除周六、周日与法定节假日 `2026-06-19`）。
- `slot`：早高峰半小时编号，取值 `0–7`。
- `time`：该半小时时段起始时刻（北京时间），与 `slot` 一一对应：
  - `0 → 06:30`（覆盖 `06:30–07:00`）、`1 → 07:00`、…、`7 → 10:00`（覆盖 `10:00–10:30`）。
- `rain_level`：该时段采用的小时降雨三档等级（整数 `0 / 1 / 2`，按北京时间 `floor(slot_start) + 1h` 结束的整点小时降水量划分）：
  - `0`：无雨（`0 mm/h`）
  - `1`：小雨（`0 < mm/h < 2.5`）
  - `2`：中大雨（`≥ 2.5 mm/h`）
- `model_date`：产出该行预测所使用模型的启用日期（如 `2026-05-25`），可与 `schedule.csv` 关联查看实际训练天数和训练截止日。

### 2. `gp_predictions.csv`（30 个集散点）
| 字段 | 类型 | 单位 / 含义 |
|---|---|---|
| `gp_id` | string | 集散点编号（`GP01`–`GP30`） |
| `date`, `slot`, `time` | string / int | 日期、时段编号（`0–7`）、起始时刻 |
| `pred_departures` | float | 预计该半小时内**借车量（骑出）**，单位：**辆 / 半小时**，非负（`≥ 0`） |
| `pred_arrivals` | float | 预计该半小时内**还车量（骑入）**，单位：**辆 / 半小时**，非负（`≥ 0`） |
| `departures` | float / 空 | 同期真实借车量（`2026-06-29` 无订单实绩，留空 `NaN`，**不可当 0 处理**） |
| `arrivals` | float / 空 | 同期真实还车量（`2026-06-29` 留空 `NaN`，**不可当 0 处理**） |
| `model_date`, `rain_level` | string / int | 使用的模型批次与降雨等级 |

### 3. `arc_predictions.csv`（173 条有向弧 / Path）
| 字段 | 类型 | 单位 / 含义 |
|---|---|---|
| `arc_id` | string | 有向弧编号（共 173 条基础路径弧，`A0001` 等） |
| `from_gp`, `to_gp` | string | 弧的起点 GP 与终点 GP |
| `pred_net_arrivals` | float | 模型内部先预测 322 个服务片区（Patch，作为中间变量不单独导出），再按 8 时段固定权重表（`patch_to_arc_by_slot`）分摊到该弧得到的**净到达量 = 分摊还车量 − 分摊借车量**（单位：**辆 / 半小时**）。**正值**表示预计净增加，**负值**表示预计净减少；无关联片区的弧 `A0024` 恒为 `0`。 |
| 其余字段 | — | `date`, `slot`, `model_date`, `time`, `rain_level` |

> **口径提醒**：GP 与 Arc 属于不同空间聚合层级（GP 为集散点需求，Arc 为路径侧片区分摊得到的净到达量），两张表的数值**不要直接相加**。

### 4. `schedule.csv`（周度滚动重训批次表）
| `model_date` | `train_days` | `trained_until` | `predict_dates` |
|---|---:|---|---|
| `2026-05-25` | 57 | `2026-05-22` | `05-25` 至 `05-29` |
| `2026-06-01` | 62 | `2026-05-29` | `06-01` 至 `06-05` |
| `2026-06-08` | 67 | `2026-06-05` | `06-08` 至 `06-12` |
| `2026-06-15` | 72 | `2026-06-12` | `06-15` 至 `06-18`（跳过端午 `06-19`） |
| `2026-06-22` | 76 | `2026-06-18` | `06-22` 至 `06-26` |
| `2026-06-29` | 81 | `2026-06-26` | `06-29` |

---

## 三、下游如何调用（Python 示例）

### 1. 读取指定日期的 GP 借还速率（并换算为每分钟速率）

```python
import pandas as pd

gp = pd.read_csv("gp_predictions.csv")

# 取 2026-05-26 全天 8 个半小时 × 30 个 GP 的预测（辆/半小时）
day = gp[gp["date"] == "2026-05-26"].copy()

# 若调度模型需要「辆/分钟」泊松到达率，直接除以 30
day["dep_rate_per_min"] = day["pred_departures"] / 30.0
day["arr_rate_per_min"] = day["pred_arrivals"] / 30.0

# 转为 (8, 30) 矩阵（行=slot 0..7，列=GP01..GP30）
dep_mat = day.pivot(index="slot", columns="gp_id", values="dep_rate_per_min")
arr_mat = day.pivot(index="slot", columns="gp_id", values="arr_rate_per_min")
```

### 2. 读取 Arc 预测并按起终点或批次关联

```python
import pandas as pd

arc = pd.read_csv("arc_predictions.csv")
sched = pd.read_csv("schedule.csv")

# 关联批次训练信息
arc_full = arc.merge(sched[["model_date", "train_days", "trained_until"]], on="model_date", how="left")

# 查询某天某时段所有预计净增加（可收车潜力大）的弧
slot4 = arc_full[(arc_full["date"] == "2026-05-26") & (arc_full["slot"] == 4)]
top_surplus_arcs = slot4.sort_values("pred_net_arrivals", ascending=False).head(10)
```

### 3. 计算验证期误差（注意过滤无实绩的 `2026-06-29`）

```python
import pandas as pd

gp = pd.read_csv("gp_predictions.csv").dropna(subset=["departures", "arrivals"])
dep_wmape = (gp["pred_departures"] - gp["departures"]).abs().sum() / gp["departures"].sum()
arr_wmape = (gp["pred_arrivals"] - gp["arrivals"]).abs().sum() / gp["arrivals"].sum()
print(f"GP 借车 WMAPE={dep_wmape:.2%}, 还车 WMAPE={arr_wmape:.2%}")
```

### 4. 若需对新日期或自定义天气重新预测（调用 `models/`）

配合代码仓库（`xgb_bikeflow_prediction`）运行以下命令即可直接加载本包中的 `models/gp_patch_*.json`（无需原始训练数据）：

```bash
python scripts/predict.py --gp-patch-model models/gp_patch_2026-06-29.json --date 2026-06-29 --rain-level 2 1 1 1 1 1 1 1 > forecast.json
```

---

## 四、24 天有实绩验证期核心精度（参考）

| 评估范围 | 层级与方向 | WMAPE (%) | MAE（辆） | RMSE（辆） | Bias (%) | R² |
|---|---|---:|---:|---:|---:|---:|
| 总体（24 天，192 时段） | GP 借还合并 | `34.57` | `1.7147` | `3.3577` | `+0.49` | `0.9106` |
| 总体（24 天，192 时段） | GP 借车 | `34.96` | `1.6967` | `3.9361` | `+2.16` | `0.9276` |
| 总体（24 天，192 时段） | GP 还车 | `34.19` | `1.7327` | `2.6561` | `-1.10` | `0.8153` |
| 有雨时段（17 时段） | GP 借还合并 | `39.66` | `1.7685` | `3.7520` | `-11.13` | `0.8889` |
