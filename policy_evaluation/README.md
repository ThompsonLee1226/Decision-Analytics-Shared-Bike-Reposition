# `policy_evaluation` — 用新运营期数据评测 CFA 调度 policy

本目录把 `sim_cfa` 的仿真器直接复用到 **2026-05-25 至 2026-06-29** 的新运营期数据上，评测训练好的 CFA 参数 policy（默认 `sim_cfa_rl/outputs/tuned_rl_rl_7d_deep.yaml`）相对 NRP 与已有调参配置的表现。

> 完整流程、结果分析与结果文件说明见 [EVALUATION_SUMMARY.md](EVALUATION_SUMMARY.md)。

> 注意：上游预测包实际覆盖 **25 个运营日**（剔除周末和端午 `2026-06-19`），其中 **24 天有真实借还实绩**，`2026-06-29` 只有预测、没有实绩。因此默认评测 **24 天**；`2026-06-29` 默认排除。如果后续补齐 28 天数据，只需换 `--forecast-csv` / `--arc-forecast-csv`，代码会自动按文件中的日期运行。

---

## 1. 快速开始

在仓库根目录执行：

```bash
# 只构建数据、检查口径，不跑仿真
python policy_evaluation/evaluate_policy.py --check

# 冒烟：2 天 × 1 次 CRN
python policy_evaluation/evaluate_policy.py --max-dates 2 --reps 1 --no-compare

# 正式：24 天 × 30 次 CRN，4 进程并行
python policy_evaluation/evaluate_policy.py --reps 30 --workers 4 --tag full30

# 也可以直接读训练报告 JSON 里的 best_params
python policy_evaluation/evaluate_policy.py \
  --policy-json sim_cfa_rl/outputs/rl_train_report_rl_7d_deep.json \
  --reps 30 --workers 4 --tag from_report
```

默认输出：

```text
policy_evaluation/outputs/eval_<tag>_historical_replay.json
policy_evaluation/outputs/eval_<tag>_historical_replay.csv
```

---

## 2. 数据来源与口径

| 输入 | 默认路径 | 用途 |
|---|---|---|
| GP 预测/实绩 | `xgb_prediction_1211/共享单车早高峰需求预测_20260525-20260629/gp_predictions.csv` | policy 决策侧用 `pred_departures/pred_arrivals`；仿真环境用 `departures/arrivals` |
| Arc 预测 | 同目录 `arc_predictions.csv` | 重建 Path 层净到达流 |
| 训练期网络/容量/初始库存 | `sim_cfa/configs/default.yaml` 指向的 `restricted_zgc_data/*.zip` | 30 GP、173 Path、870 Arc、容量、06:30 初始快照 |
| Policy | `sim_cfa_rl/outputs/tuned_rl_rl_7d_deep.yaml` | 7D CFA 参数 |
| 对照 | `sim_cfa/configs/tuned_7d.yaml`、`sim_cfa/configs/tuned_7d_deep.yaml` | 同口径配对对照 |

关键口径：

- **策略侧**只读取 `pred_departures/pred_arrivals`（滚动 OOF 预测），不读取当天实绩。
- **环境侧**使用 `departures/arrivals` 作为真实外生借还流。
- `2026-06-29` 没有实绩，默认排除；加 `--include-unobserved` 会把预测值当作“实绩”跑，结果会在 `observed=false` 中标注，不作为正式评测。
- 所有 policy 与 NRP 在同一个 `(date, replication)` 上共享同一份 CRN realization，因此 `lift = satisfied_policy - satisfied_nrp` 是配对差值。

---

## 3. 仿真器如何被复用

核心仿真**没有重写**：

```text
policy_evaluation/peval/data_adapter.py
  ├─ 把新运营期的 GP 预测/实绩 pivot 成 (date, slot, GP)
  ├─ 把 arc 预测重建为 Path 层 demand/supply
  └─ 生成 ExogenousRealization（CRN）
policy_evaluation/peval/runner.py
  ├─ RollingCFAPolicy（sim_cfa.policy）
  ├─ NoRepositioningPolicy（sim_cfa.policy）
  └─ run_episode（sim_cfa.simulator）
```

每个 `(date, replication)`：

1. 按 `[environment.seed, date_idx, rep]` 生成 CRN；
2. 先跑 NRP（车原地不动）得到 `satisfied_nrp`；
3. 在**同一份** realization 上跑每个 policy；
4. 记录 `satisfied / demand / unmet / service_rate / travel / wait / epochs / lift / conservation_residual`。

`run_episode` 内部仍然是原来的 06:30–10:30 决策循环、CFA 装载/行驶/顺路收车/5 分钟需求结算、车辆守恒校验。

---

## 4. Path 层重建假设（重要）

新运营期**没有**可用的 Path/Patch 实际量面板；`arc_predictions.csv` 给的是 **173 条 arc 的净到达量**（还车 − 借车）。因此 Path 层采用：

1. 取训练期 `path_act_dep + path_act_arr` 的均值作为 **gross flow 模板**；
2. 按当天该时段的 GP 借车总量缩放模板；
3. 把缩放后的 gross flow 拆成 `path_supply / path_demand`，使二者之差等于 arc 预测净到达量。

这样做的效果：

- 保留了训练期的 Path 层流量量级与空间形态；
- 与模型预测的净方向一致；
- 但 Path 层**不是实测**，只是可解释的近似。GP 层的服务率 KPI 完全由实测 GP 借还量驱动。

如果只需要 GP 层结果，也可以用 `--path-source zero` 关闭 Path 外生流（顺路收车只受初始 Path 库存影响）。

---

## 5. 初始库存

默认每天复用 `sim_cfa/configs/default.yaml` 的静态 06:30 快照：

```text
GP 459 辆 + Path 396 辆
```

这是当前旧数据的唯一初始快照。真实运营期每天 06:30 库存如果不同，请提供 CSV：

```csv
date,unit_id,inventory
2026-05-25,GP01,230
2026-05-25,GP02,12
2026-05-25,A0001,3
```

```bash
python policy_evaluation/evaluate_policy.py \
  --initial-inventory-csv path/to/daily_0630_inventory.csv \
  --reps 30 --workers 4
```

`unit_id` 可以是 `GP01` 这类 GP，也可以是 `A0001` 这类 Path；未提供的单位沿用静态快照。

> 仓库里的 `inventory_distribution/out/gp_0630_inventory.csv` 是 90 个 `H6GP` 分析单元，不是当前 30 个 `GP01–GP30`，不能直接用。

---

## 6. 输出字段

JSON 报告包含：

- `metadata`：日期、模式、CRN 次数、路径来源、数据文件、初始库存假设、假设列表；
- `nrp`：NRP 的服务率/满足量；
- `policies`：每个 policy 的参数、均值指标、按日聚类 Bootstrap 95% CI、p 值；
- `pairwise_vs_main`：主 policy 与其他配置的配对 lift 差及 CI；
- `per_day`：逐日 lift / 服务率 / 行驶分钟。

CSV 是逐 `(policy, date, replication)` 的明细，可直接做后续分析。

---

## 7. 常用参数

| 参数 | 默认 | 说明 |
|---|---|---|
| `--policy-yaml` | `tuned_rl_rl_7d_deep.yaml` | 主 policy |
| `--policy-json` | — | 直接用 `rl_best_*.json` 的 `params` |
| `--mode` | `historical_replay` | `historical_replay` 精确回放半小时总量；`poisson_mc` 以实绩为均值抽泊松 |
| `--path-source` | `forecast` | `forecast` 用 arc 净到达重建 Path；`zero` 关闭 Path 外生流 |
| `--reps` | 30 | 每日 CRN 次数；30 为论文口径 |
| `--workers` | 1 | 按 `(date, rep)` 并行；建议 `核数-2` |
| `--include-unobserved` | false | 把无实绩日期用预测值代替，仅作诊断 |
| `--compare-yaml` | 两个 7D 配置 | 可重复指定多个对照 |
| `--check` | false | 只构建数据并打印诊断 |

示例：

```bash
# 指定 28 天预测文件与自己的初始库存
python policy_evaluation/evaluate_policy.py \
  --forecast-csv path/to/gp_predictions_28d.csv \
  --arc-forecast-csv path/to/arc_predictions_28d.csv \
  --initial-inventory-csv path/to/daily_0630_inventory.csv \
  --reps 30 --workers 4 --tag real28
```

---

## 8. 示例结果（2026-05-25..06-26，24 天 × 30 CRN）

用默认 7D RL policy 与两个已有 7D 配置在同一批 CRN 上跑出的结果：

| policy | mean lift vs NRP | 服务率 | 行驶(min) | 等待(min) |
|---|---:|---:|---:|---:|
| `tuned_rl_rl_7d_deep` | **+186.62** [179.5, 193.0] | 92.76% | 108.8 | 7.8 |
| `tuned_7d` | **+189.21** [181.2, 196.2] | 92.97% | 104.0 | 9.6 |
| `tuned_7d_deep` | **+186.15** [178.7, 192.7] | 92.71% | 109.7 | 8.7 |
| NRP | — | 76.72% | 0.0 | 240.0 |

配对差：

- RL − `tuned_7d` = **-2.59** [-4.83, -0.29]，p=0.039；
- RL − `tuned_7d_deep` = **+0.47** [-1.92, +2.87]，p=0.71。

解释：在这 24 天上，RL 7D 与 `tuned_7d_deep` 基本打平，略低于 `tuned_7d` 的 lift，但行驶里程更高、等待更低。由于 Path 层和初始库存仍是假设口径，这组数字应作为**同口径横向比较**，而不是绝对运营收益。

---

## 9. 评测解释边界

1. **这是固定外生需求下的 what-if 仿真**，不是因果效应估计。真实运营中，调度策略会改变车辆可用性，从而改变实际发生的骑行需求；本评测把需求流视为外生。
2. 真实借车记录存在**缺车删失**：想借但没借到的人不会出现在数据里。用实绩回放会低估缺车时段的需求；如果数据来自调度较好的时期，偏差更小。
3. Path 层来自预测 arc 净流与训练期模板，不是实测；GP 层是实测。
4. 初始库存默认静态；真实逐日库存需要 `--initial-inventory-csv`。
5. 物理口径固定为单车、20 座、20 km/h、虚拟车场、06:30 空车起步；如果实际运营是多车或不同车速，需要改配置后重跑。
