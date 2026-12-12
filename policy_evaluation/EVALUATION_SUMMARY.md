# CFA Policy 新运营期评测总结

**评测对象**：`sim_cfa_rl/outputs/tuned_rl_rl_7d_deep.yaml`（7D 深度 CEM 训练结果，参数与 `rl_train_report_rl_7d_deep.json` 的 `best_params` 一致）

**评测期**：`2026-05-25` 至 `2026-06-29` 的运营数据  
**实际可用**：25 个运营日；其中 24 天有真实借还实绩；`2026-06-29` 只有预测、没有实绩，默认排除  
**正式结果**：24 天 × 30 次 CRN，共 720 个 `(date, replication)` 组合；每个 policy 720 回合，3 个 policy 共 2,160 回合，另加 720 回合 NRP

---

## 1. 结论摘要

1. **RL 7D policy 在新运营期显著优于 NRP**：平均服务率从 **76.72%** 提升到 **92.76%**，平均相对提升 **+186.62 辆/班次**，未满足需求下降约 **68.5%**。
2. **RL 7D 与 `tuned_7d_deep` 基本打平**：lift 差 **+0.47 辆/班次**，95% CI **[-1.92, +2.87]**，p=0.71，不能认为两者有显著差异。
3. **RL 7D 比 `tuned_7d` 低约 2.6 辆/班次**：lift 差 **-2.59**，95% CI **[-4.83, -0.29]**，p=0.039；但 RL 的行驶里程更高（108.8 vs 104.0 min），等待时间更低（7.8 vs 9.6 min），属于不同的“效率—等待”取舍。
4. **提升主要来自 NRP 服务率较低的高需求日**：日均 lift 与 NRP 服务率相关系数约 **-0.76**，与当日总需求相关系数约 **+0.55**；NRP 已经很高的低需求日（如 `2026-06-16`）提升空间有限。
5. **所有回合车辆守恒残差为 0**，仿真结算口径一致。

---

## 2. 数据与评测口径

### 2.1 数据来源

| 数据 | 路径 | 用途 |
|---|---|---|
| GP 滚动 OOF 预测与实绩 | `xgb_prediction_1211/共享单车早高峰需求预测_20260525-20260629/gp_predictions.csv` | 策略侧用 `pred_departures/pred_arrivals`；环境侧用 `departures/arrivals` |
| Arc 净到达预测 | 同目录 `arc_predictions.csv` | 重建 Path 层外生流 |
| 训练期网络/容量/初始库存 | `sim_cfa/configs/default.yaml` 指向的 `restricted_zgc_data/*.zip` | 30 GP、173 Path、870 Arc、容量、06:30 静态快照 |
| 训练好的 policy | `sim_cfa_rl/outputs/tuned_rl_rl_7d_deep.yaml` | 7D CFA 参数 |
| 对照配置 | `sim_cfa/configs/tuned_7d.yaml`、`tuned_7d_deep.yaml` | 同口径配对对照 |

### 2.2 为什么是 24 天而不是 28 天

上游预测包实际包含：

- **25 个运营日**：`2026-05-25` 至 `2026-06-29`，已剔除周六、周日和端午 `2026-06-19`；
- **24 天有实绩**：`2026-06-29` 无订单实绩，`departures/arrivals` 为空；
- 因此默认评测 `2026-05-25` 至 `2026-06-26` 的 **24 天**。

如果后续提供真正的 28 天预测与实绩文件，只需替换：

```bash
--forecast-csv path/to/gp_predictions_28d.csv
--arc-forecast-csv path/to/arc_predictions_28d.csv
```

代码按文件中的日期自动运行，不需要改仿真逻辑。

### 2.3 策略侧与环境侧隔离

- **策略侧**：只读 `pred_departures/pred_arrivals`（滚动 OOF 预测），不读当天实绩；
- **环境侧**：用 `departures/arrivals` 生成真实 GP 借还流；
- 这样避免“策略偷看未来”，评测口径与训练期的零泄漏协议一致。

---

## 3. 评测流程

```text
gp_predictions.csv / arc_predictions.csv
        │
        ▼
build_eval_dataset()
  ├─ GP: (24, 8, 30) 预测与实绩
  ├─ Path: 训练期 gross flow 模板 × 当日 GP 需求缩放 + arc 预测净到达
  └─ 复用训练期拓扑、容量、06:30 初始快照
        │
        ▼
run_evaluation()
  ├─ 每个 (date, replication) 生成同一份 CRN realization
  ├─ 先跑 NRP（车原地不动）→ satisfied_nrp
  ├─ 在同一 realization 上跑每个 policy
  └─ lift = satisfied_policy − satisfied_nrp
        │
        ▼
按日聚类 Bootstrap 95% CI + 配对 t 检验 + 逐日汇总
```

### 3.1 仿真器复用

没有重写仿真器，直接复用 `sim_cfa`：

- `sim_cfa.policy.RollingCFAPolicy`
- `sim_cfa.policy.NoRepositioningPolicy`
- `sim_cfa.environment.Environment`
- `sim_cfa.simulator.run_episode`

新增的只有：

- `policy_evaluation/peval/data_adapter.py`：新数据 → `Dataset`，以及 CRN realization；
- `policy_evaluation/peval/runner.py`：批量/并行调用 `run_episode`；
- `policy_evaluation/peval/metrics.py`：按日聚类统计；
- `policy_evaluation/evaluate_policy.py`：命令行入口。

### 3.2 CRN 与 NRP 配对

每个 `(date, replication)`：

1. 用 `SeedSequence([seed, date_idx, replication])` 生成同一份外生借还流；
2. NRP 与所有 policy 共享这份 realization；
3. `lift = satisfied_policy − satisfied_nrp` 只反映策略差异，抵消当天需求大小的影响。

### 3.3 Path 层重建假设

新运营期没有 Path/Patch 实测面板，`arc_predictions.csv` 只给 **173 条 arc 的净到达量**（还车 − 借车）。因此：

1. 取训练期 `path_act_dep + path_act_arr` 的均值作为 gross flow 模板；
2. 按当天该时段的 GP 借车总量缩放；
3. 拆成 `path_supply / path_demand`，使二者之差等于 arc 预测净到达量。

**GP 层服务率完全由实测 GP 借还量驱动；Path 层是可解释的近似，但不是实测。** 也可以用 `--path-source zero` 关闭 Path 外生流，做敏感性对照。

---

## 4. 主要结果

### 4.1 总体结果（24 天 × 30 CRN）

| policy | mean lift vs NRP | 95% CI | 服务率 | 行驶(min) | 等待(min) |
|---|---:|---:|---:|---:|---:|
| **`tuned_rl_rl_7d_deep`** | **+186.62** | [179.5, 193.0] | **92.76%** | 108.8 | 7.8 |
| `tuned_7d` | +189.21 | [181.2, 196.2] | 92.97% | 104.0 | 9.6 |
| `tuned_7d_deep` | +186.15 | [178.7, 192.7] | 92.71% | 109.7 | 8.7 |
| NRP | — | — | 76.72% | 0.0 | 240.0 |

- NRP 平均满足 `892.31 / 1164.71`；RL 平均满足约 `1078.93`；
- NRP 未满足约 `272.40` 辆/班次，RL 未满足约 `85.78` 辆/班次，下降 **68.5%**；
- 所有回合 `conservation_residual = 0`。

### 4.2 配对差异

| 对比 | lift 差 | 95% CI | p 值 | 逐日胜负 |
|---|---:|---:|---:|---:|
| RL − `tuned_7d` | **-2.59** | [-4.83, -0.29] | 0.039 | 9 胜 / 15 负 |
| RL − `tuned_7d_deep` | **+0.47** | [-1.92, +2.87] | 0.71 | 14 胜 / 10 负 |

解读：

- 对 `tuned_7d_deep`：差异不显著，基本打平；
- 对 `tuned_7d`：RL 平均低约 2.6 辆/班次，但差异很小且逐日方向不稳定（9 胜 15 负），同时 RL 行驶更高、等待更低。

### 4.3 逐日稳定性

| policy | 日均 lift 均值 | 中位数 | 标准差 | 最差日 | 最好日 |
|---|---:|---:|---:|---:|---:|
| `tuned_rl_rl_7d_deep` | 186.62 | 189.6 | 17.01 | 136.9 | 212.17 |
| `tuned_7d` | 189.21 | 191.7 | 18.96 | 133.0 | 217.87 |
| `tuned_7d_deep` | 186.15 | 190.2 | 17.89 | 134.17 | 214.47 |

RL 的逐日标准差略低（17.01），说明日间波动略小。

### 4.4 高提升日与低提升日

RL 表现最好的 3 天：

| 日期 | 当日需求 | NRP 服务率 | RL lift | RL 服务率 | 行驶(min) | 等待(min) |
|---|---:|---:|---:|---:|---:|---:|
| `2026-06-26` | 1255 | 74.26% | +212.17 | 91.17% | 106.2 | 1.8 |
| `2026-06-03` | 1228 | 74.38% | +207.73 | 91.29% | 108.6 | 1.2 |
| `2026-06-04` | 1217 | 70.76% | +206.13 | 87.69% | 109.3 | 1.7 |

RL 表现最弱的 3 天：

| 日期 | 当日需求 | NRP 服务率 | RL lift | RL 服务率 | 行驶(min) | 等待(min) |
|---|---:|---:|---:|---:|---:|---:|
| `2026-06-16` | 1088 | 82.42% | +136.90 | 95.00% | 96.3 | 45.3 |
| `2026-05-28` | 1102 | 78.16% | +161.93 | 92.85% | 99.1 | 23.2 |
| `2026-06-10` | 1161 | 80.01% | +165.80 | 94.29% | 118.5 | 7.7 |

规律：

- **NRP 服务率越低、当日需求越高，lift 越大**；
- 低需求日 NRP 本身已经较好，剩余提升空间小；
- `2026-06-16` 的等待时间高达 45.3 min，说明当天策略大量选择等待，属于低需求日的“少动少错”行为。

统计上：

- 日均 lift 与当日总需求相关系数约 **+0.55**；
- 日均 lift 与 NRP 服务率相关系数约 **-0.76**。

---

## 5. 结果分析

1. **RL policy 的收益是真实的，但在这批新数据上没有超过已有最强 7D 配置。**  
   相对 NRP 的提升非常明显；相对 `tuned_7d_deep` 基本打平，相对 `tuned_7d` 略低。这说明 RL 学到的参数与手工/OCBA 调参得到的 7D 参数处于同一个性能区间。

2. **RL 的行为更“愿意跑”、更少等待。**  
   RL 行驶 108.8 min、等待 7.8 min；`tuned_7d` 行驶 104.0 min、等待 9.6 min。两者 lift 只差 2.6 辆，说明 RL 用略多的行驶换取了略低的等待，但 net lift 没有超过 `tuned_7d`。

3. **提升空间由 NRP 的服务率决定。**  
   高需求、NRP 服务率低的日子（06-03、06-04、06-26）lift 超过 200；NRP 已经 82% 的低需求日（06-16）lift 只有 137。这符合“调度只能缓解缺车、不能创造需求”的物理边界。

4. **逐日波动较大，必须看置信区间。**  
   单日 lift 在 137–212 之间波动；因此报告了按日聚类的 Bootstrap CI，而不是只报总体均值。总体 lift 的 95% CI 约为 [179.5, 193.0]。

5. **Path 层假设会改变绝对数值，但不改变“RL ≈ tuned_7d_deep”的结论。**  
   Path 层来自 arc 预测净流 + 训练期模板，不是实测；GP 层是实测。若提供真实 Path/轨迹数据，绝对 lift 会变，但三个 policy 的相对排序预计较稳定。

---

## 6. 结果文件储存

所有生成结果都在：

```text
policy_evaluation/outputs/
```

### 6.1 正式结果（本次 24 天 × 30 CRN）

```text
policy_evaluation/outputs/eval_full30_historical_replay.json
policy_evaluation/outputs/eval_full30_historical_replay.csv
policy_evaluation/outputs/full30_run.log
```

| 文件 | 内容 |
|---|---|
| `eval_full30_historical_replay.json` | 主报告：数据口径、NRP、每个 policy 的参数与汇总、95% CI、p 值、配对差、逐日结果、假设列表 |
| `eval_full30_historical_replay.csv` | 逐 `(policy, date, replication)` 明细，2,160 行（3 policy × 24 天 × 30 rep）；列含 `satisfied / total_demand / unmet / service_rate / travel_min / wait_min / epochs / nrp_satisfied / lift / conservation_residual` |
| `full30_run.log` | 本次运行的命令行输出与最终摘要 |

CSV 列：

```text
policy, date_idx, date, replication, observed,
satisfied, total_demand, unmet, service_rate,
travel_min, wait_min, epochs,
nrp_satisfied, lift, conservation_residual
```

JSON 顶层字段：

```text
metadata          # 日期、模式、reps、workers、路径来源、初始库存假设、假设列表
nrp               # NRP 平均满足量 / 服务率
policies          # 每个 policy 的参数、汇总、按日聚类 CI
pairwise_vs_main  # 主 policy 与对照的配对 lift 差
per_day           # 逐日 lift / 服务率 / 行驶分钟
```

### 6.2 调试/冒烟结果

以下文件是开发和验证过程中产生的，不属于正式结果，可删除：

```text
eval_smoke_*.json / .csv
eval_smoke_cmp_*.json / .csv
eval_smoke_par_*.json / .csv
eval_quick3_*.json / .csv
eval_json_smoke_*.json / .csv
eval_zero_smoke_*.json / .csv
eval_poisson_smoke_*.json / .csv
eval_final_smoke_*.json / .csv
eval_unobs_smoke_*.json / .csv
```

### 6.3 代码与说明文件

```text
policy_evaluation/
├── evaluate_policy.py          # CLI 入口
├── README.md                   # 使用说明与假设
├── EVALUATION_SUMMARY.md       # 本文档
├── peval/
│   ├── paths.py                # sys.path 与默认路径
│   ├── data_adapter.py         # 新数据 → Dataset；CRN realization
│   ├── runner.py               # 批量/并行 run_episode
│   └── metrics.py              # 按日聚类 Bootstrap、配对差、逐日汇总
└── outputs/
    ├── .gitignore              # 忽略所有生成结果
    └── ...                     # 上述 JSON/CSV/log
```

### 6.4 Git 说明

`policy_evaluation/outputs/.gitignore` 写的是：

```gitignore
*
!.gitignore
```

因此 `outputs/` 下的 JSON、CSV、log **默认不会被 git 跟踪**。如果要把正式结果纳入版本管理：

```bash
git add -f policy_evaluation/outputs/eval_full30_historical_replay.json
git add -f policy_evaluation/outputs/eval_full30_historical_replay.csv
```

### 6.5 复现命令

```bash
# 正式 24 天 × 30 CRN（4 进程）
python policy_evaluation/evaluate_policy.py --reps 30 --workers 4 --tag full30

# 或用训练报告 JSON 的 best_params
python policy_evaluation/evaluate_policy.py \
  --policy-json sim_cfa_rl/outputs/rl_train_report_rl_7d_deep.json \
  --reps 30 --workers 4 --tag from_report

# 只看数据口径，不跑仿真
python policy_evaluation/evaluate_policy.py --check
```

---

## 7. 假设与限制

1. **固定外生需求 what-if，不是因果推断**  
   真实运营中，调度策略会改变车辆可用性，从而改变实际发生的需求；本评测把需求流视为外生。

2. **真实借车数据存在缺车删失**  
   想借但没借到的人不会出现在订单里；用实绩回放会低估缺车时段的需求。若数据来自调度较好的时期，偏差较小。

3. **Path 层不是实测**  
   由 `arc_predictions.csv` 的净到达量 + 训练期 gross flow 模板重建；GP 层是实测。Path 层主要影响顺路收车，对 GP 服务率影响有限，但会改变绝对 lift。

4. **初始库存默认静态**  
   每天复用训练期 06:30 快照（GP 459 + Path 396）。真实运营期若每天 06:30 库存不同，需提供 `--initial-inventory-csv`。

5. **物理口径固定**  
   单车、20 座、20 km/h、虚拟车场、06:30 空车起步。如果实际运营是多车、不同车速或不同装卸工时，需要改配置后重跑。

6. **评测期不是 28 天**  
   当前预测包是 25 个运营日、24 天有实绩；`2026-06-29` 默认排除。若你后续补齐 28 天数据，代码会自动按新文件运行。

---

## 8. 后续建议

1. **补齐逐日 06:30 初始库存**  
   这是当前最大的口径假设。提供 `date,unit_id,inventory` CSV 后，用 `--initial-inventory-csv` 重跑，结果会更接近真实运营。

2. **补齐真实 Path/轨迹数据**  
   如果能从轨迹或 Patch 实际量还原 Path 层 demand/supply，替换当前的 arc 预测模板，绝对 lift 会更可信。

3. **补跑 `poisson_mc` 稳健性**  
   用 `--mode poisson_mc` 在相同 24 天上跑 30 reps，检查结论是否对需求随机性敏感。

4. **补跑 8D Core-Hub policy**  
   当前主结果是 7D；可以用 `--policy-yaml sim_cfa_rl/outputs/tuned_rl_rl.yaml` 或 `sim_cfa/configs/tuned_hub.yaml` 做同口径对照，比较 7D 与 8D 在新运营期的表现。

5. **不要在评测期上重新调参**  
   这 24 天应作为锁定测试集；如果用它调参，再报同样数字会产生乐观偏差。

---

## 9. 一句话总结

在新运营期 24 天、30 次 CRN 的锁定评测中，RL 7D policy 相对 NRP 平均提升 **+186.62 辆/班次**、服务率 **92.76%**，与 `tuned_7d_deep` 基本打平（+0.47，p=0.71），略低于 `tuned_7d`（-2.59，p=0.039），整体处于已有 7D 最优配置的同一性能区间；正式结果保存在 `policy_evaluation/outputs/eval_full30_historical_replay.{json,csv}`。
