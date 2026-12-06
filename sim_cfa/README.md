# `sim_cfa` — 共享单车动态调度核心节点增强型滚动 CFA 仿真框架

本包实现了 Team 1 在 [hw8_2.pdf](../hw8_2.pdf)（第 2–4 节）基础上升级后的**核心节点增强型无虚拟操作滚动成本函数近似（Rolling CFA）**动态调度仿真器，严格沿用 Luo 等（2022）小区内共享单车动态调度的马尔可夫决策过程（MDP）状态转移、共同随机数（CRN）评估、OCBA 寻优分配与离散时间槽外生信息生成框架。

经过完整四阶段升级并通过 **32 项单元测试**与独立代码/数学审核（**PASS**），当前版本具备以下核心能力：

1. **三桶互斥核心节点增强 CFA（Option A + B + 严格权重序约束）**（$Q = Q_0 = 20$ 辆）：
   $$\begin{aligned}
   \widetilde{C}_\beta(S_k, x_k) &= \lambda (\bar{t}_{k+1,i} - t_k) - G_{l_k}(x_k^L) - w_i \beta m_i - w_i \gamma_{\text{prepos}} p_i \\
   &\quad - \eta \min\{Q - R, E_i^{\text{eff}}\} - \mu_{\text{eff}} (R - m_i - p_i),
   \end{aligned}$$
   其中到达载车量 $R = Q - Q_k + x_k^L + x_k^R$ 划分为三个互斥子桶：窗口内即时救缺 $m_i = \min\{R, U_i\}$、窗口外剩余班次预置救缺 $p_i = \min\{R - m_i,\; \max\{U_i^{\text{shift}} - U_i, 0\}\}$ 与纯车载留存 $R - m_i - p_i$；当前节点边际减缺收益为 $G_{l_k}(x_k^L) = w_{l_k}\bigl[G_{l_k}^{\text{win}} + \gamma_{\text{prepos}}(G_{l_k}^{\text{shift}} - G_{l_k}^{\text{win}})\bigr]$。
   - **Option A（`loading_horizon_mode: "shift_guarded"`）**：装卸可行域与目标站可采盈余 $E_i^{\text{eff}}$ 同步受剩余班次净余额 $\Delta(T-t_k)$ 守卫，彻底根治早间从 `GP01` 等后峰核心站提前抽车的近视行为。
   - **Option B（`gamma_prepos` + `terminal_load_cutoff`）**：在不抬高站点不平等权重的前提下提前向即将爆发的枢纽站预置车辆，并在临近收班（$\bar{t}_{k+1,i} \ge T$）时将留存奖励 $\mu_{\text{eff}}$ 截断归零。
   - **严格权重序约束**（`enforce_weight_order: true`）：基础版要求 $0 \le \eta \le \mu \le \beta \le 1 - \lambda\tau^N$ 且 $\beta \ge \lambda\tau^N$；开启预置（$\gamma_{\text{prepos}} > 0$）时进一步要求：
     $$0 \le \eta \le \mu \le \gamma_{\text{prepos}} \le \beta \le 1 - \lambda\tau^N \quad \text{（内点严格序：} 0 < \eta \le \mu < \gamma_{\text{prepos}} < \beta \le 1 - \lambda\tau^N \text{）}$$
     从数学上杜绝跨期预置与留存项叠加引发的优先级反转。
2. **100% 精确向量化枚举加速（`16.58×` 提速）**：通过每起点 `(29, 173)` Path 关联矩阵、`np.unique` 全局 `(GP, 抵达时刻)` 去重与跨站单次批量前瞻，将单决策时点求解耗时从 `9.63 ms` 降至 **`0.58 ms`**（单班次 `487.1 ms → 29.4 ms`），与标量逐项求解最大误差为 `0.000e+00`。
3. **实时 6 维 GP 状态统计量、五态分类与离线可视化套件**：提供 5 分钟分箱遥测（`record_bins=True`）、6 项站点实时状态统计量、五态分类（`缺车中 / 濒危预警 / 潜缺核心 / 补给源 / 平稳`）、零依赖交互式诊断仪表盘（`outputs/sim_dashboard.html`）以及 50 秒真实路网高清路线视频与交互播放器。
4. **零泄漏 OOF 需求预测与 Fold 2 OOF 三阶段寻优**：基于原始 XGBoost 扩展窗口回测生成零泄漏 OOF 预测（`outputs/gp_oof_predictions.csv`），严格在 **Fold 2 OOF（14 天）** 上完成 **Sobol 探索 → Powell 精调 → OCBA 排序选择**，并在锁定 **Fold 3 OOF（14 天 × 30 次 CRN 重复）** 上完成带按日聚类 Bootstrap 95% 置信区间的独立验收，推荐配置 `configs/tuned_hub.yaml` 相对 NRP 均提升达 **`+172.43` 辆/班次（泊松 MC） / `+177.93` 辆/班次（历史回放，服务率 `90.80%`）**。

完整的技术机理、Fold 2 消融实验、Fold 3 锁定测试结果、OOF 泄漏审计与动态路线回放解读请见：[SIMULATION_ANALYSIS.md](SIMULATION_ANALYSIS.md)。

---

## 1. 目录与文件结构

```text
sim_cfa/
├── README.md                                  # 本文档：架构、模块说明、配置矩阵与复现命令
├── SIMULATION_ANALYSIS.md                     # 完整仿真分析、消融、OOF 寻优、锁定测试与路线解读
├── pyproject.toml                             # 包元数据、依赖、CLI 入口 (`sim-cfa`) 与 Ruff 配置 (100)
├── configs/
│   ├── default.yaml                           # 未调参约束基准配置 (β=0.95, μ=0.50, η=0.45, λ=0.10)
│   ├── tuned_7d.yaml                          # Track 1：标准 7D CFA 在 Fold 2 OOF 上的最优配置
│   └── tuned_hub.yaml                         # Track 2（推荐）：核心节点增强 8D CFA 最优配置
├── src/
│   └── sim_cfa/                               # 核心仿真包（32 项单元测试 PASS，独立审核 PASS）
│       ├── __init__.py                        # 包级公开 API 统一导出（74 行）
│       ├── config.py                          # 不可变配置 dataclass、YAML 加载与三桶权重序校验（351 行）
│       ├── data.py                            # 双压缩包直读、OOF 预测覆盖校验与 Patch→Path 守恒分配（490 行）
│       ├── rates.py                           # 分段常值借还率、O(1) 积分与跨站双视界批量前瞻（309 行）
│       ├── policy.py                          # 精确加速滚动 CFA（含 Option A/B/C 三桶公式）与 NRP（376 行）
│       ├── environment.py                     # CRN 外生需求生成、状态转移 S^M 与可选 5min 分箱遥测（364 行）
│       ├── simulator.py                       # 单班次闭环、run_episode_detailed 遥测与批量对比运行器（328 行）
│       ├── diagnostics.py                     # 6 维 GP 状态统计量、五态分类与全网截面摘要（291 行）
│       └── cli.py                             # 命令行入口：`sim-cfa check` 与 `sim-cfa run`（159 行）
├── scripts/
│   ├── build_oof_forecasts.py                 # 扩展窗口 XGBoost 零泄漏 OOF 预测生成脚本（135 行）
│   ├── run_hub_ablation.py                    # Fold 2 OOF 核心节点机制 A/B/C 消融实验脚本（292 行）
│   ├── tune_cfa.py                            # Fold 2 OOF 三阶段 Sobol→Powell→OCBA 寻优 + Fold 3 锁定验收（961 行）
│   ├── build_dashboard.py                     # 零依赖离线交互诊断仪表盘生成脚本（1,111 行）
│   ├── animate_route.py                       # 真实路网 50s MP4 视频与五态监测交互 HTML 播放器生成脚本（1,354 行）
│   ├── plot_phase4_figures.py                 # 300 DPI 核心分析图脚本（GP01 OD 闭环 / 消融帕累托 / Fold 3 锁定验收）
│   ├── run_57d_benchmark.py                   # 全 57 天三方案约束基准并行对比脚本（155 行）
│   └── plot_diagnostics.py                    # 静态多日诊断图脚本（1,936 行）
├── tests/
│   ├── test_data.py                           # 数据直读、拓扑守恒与 Patch→Path 分配测试（67 行）
│   ├── test_policy.py                         # 式(1)-(10)、加速等价性、Option A/B/C 与三桶权重序测试（552 行）
│   └── test_simulator.py                      # 状态转移、车辆守恒、分箱遥测、五态诊断与 OOF 校验测试（240 行）
└── outputs/
    ├── gp_oof_predictions.csv                 # 42 个 OOF 工作日（Fold 1–3）× 8 时段 × 30 GP 零泄漏预测（10,080 行）
    ├── hub_ablation_fold2.{json,csv}          # Fold 2 OOF 核心节点 A/B/C 10 方案消融结果
    ├── tuning_oof_results.json                # 7D/8D 寻优轨迹、OCBA 排名与 Fold 3 30-rep 锁定验收统计
    ├── fold3_locked_test.csv                  # Fold 3 锁定测试 4,340 回合明细（OOF + In-sample 对照）
    ├── sim_dashboard.html                     # 零依赖离线交互仪表盘（9 视角：全期/Fold2/Fold3 + 6 典型日）
    ├── cfa_route_2026-04-21.mp4               # Fold 2 验证高峰日（2026-04-21）50s 真实路网高清视频（Tuned CoreHub）
    ├── cfa_route_player_2026-04-21.html       # 同日离线交互五态监测路线播放器
    ├── cfa_route_2026-05-12.mp4               # Fold 3 锁定测试高峰日（2026-05-12）50s 真实路网高清视频（Tuned CoreHub）
    ├── cfa_route_player_2026-05-12.html       # 同日离线交互五态监测路线播放器
    ├── benchmark_57d_constrained.{csv,json}   # 全 57 天约束基准历史基线记录（保留归档对照）
    └── figures/
        ├── 06_gp01_od_vs_dispatch_loop.png                 # GP01 实测 OD 流出 vs 调度车逆向回流闭环
        ├── 07_hub_ablation_pareto_and_budget.png           # Fold 2 消融帕累托前沿 & Fold 3 时间预算重构
        ├── 08_fold3_locked_oof_and_gp01_curve.png          # Fold 3 True OOF 森林图 & 2026-05-12 GP01 曲线
        ├── route_keyframe_2026-04-21_{0735,0905,1015}.png  # 2026-04-21 关键帧
        ├── route_keyframe_2026-05-12_{0735,0905,1015}.png  # 2026-05-12 关键帧
        └── 01–05_*.png                                     # 初版约束基准诊断图
```

---

## 2. 核心架构与数据流

```text
[restricted_zgc_data/*.zip]  +  [可选: outputs/gp_oof_predictions.csv]
        │  (config.py 解析 YAML 路径 & 校验操作参数与三桶权重序约束)
        ▼
   [data.py]  ──► Dataset（30 GP、173 基础 Path、870 全对最短路 Arc、57 天 × 8 时段）
        │              ├── 预测侧：gp_pred_dep / gp_pred_arr (支持 OOF 严格覆盖) ──► [rates.py] DailyDemandRates
        │              └── 实测侧：gp_act_* + Patch→Path 分配 ──► [environment.py] ExogenousRealization (CRN)
        ▼
  [simulator.py]  run_episode / run_episode_detailed / run_comparison
        ├── [policy.py] RollingCFAPolicy（跨站批量前瞻 + Option A/B/C 三桶公式）/ NRP
        ├── [environment.py] Environment.step（τ^U=5m 离散槽、多跳收车、严格车辆守恒 + 可选 5min 分箱遥测）
        └── [diagnostics.py] compute_gp_state_panel（6 维 GP 实时状态指标 + 五态分类 + 全网摘要）
        ▼
   分析、寻优与可视化产物
        ├── [run_hub_ablation.py] / [tune_cfa.py] ──► Fold 2 OOF 消融与三阶段 Sobol→Powell→OCBA 寻优 + Fold 3 锁定测试
        ├── [build_dashboard.py]                  ──► outputs/sim_dashboard.html（零依赖离线交互仪表盘）
        └── [animate_route.py]                    ──► 50s 高清真实路网 MP4 视频 & 交互式五态监测 HTML 播放器
```

核心解耦与防泄漏原则：
- **策略决策侧**只读取半小时需求预测（OOF 验证/测试期严格使用 `gp_oof_predictions.csv` 中仅靠历史日期训练的预测值）和当前观测状态 $(t_k, l_k, Q_k, N_k^N, N_k^{\text{Path}})$；
- **仿真环境侧**独立生成或回放真实外生借还流 $W_{k+1}$，绝不向策略泄露未来实测值。

---

## 3. 核心配置文件对照

三套内置 YAML 配置共享完全一致的物理作业口径（$Q = Q_0 = 20$、$T = 240$ min、车速 `20 km/h`、$\tau^N = 0.25$ min/辆、$\tau^A = 0.50$ min/辆、$\tau^W = \Delta t = \tau^U = 5.0$ min、`virtual_zero` 车场）：

| 配置文件 | 定位 | $\tau^L / \tau^D$ (min) | $\phi$ | $\lambda$ | $\beta$ | $\gamma_{\text{prepos}}$ | $\mu$ | $\eta$ | `loading_horizon_mode` | `terminal_load_cutoff` |
| --- | --- | :---: | ---: | ---: | ---: | ---: | ---: | ---: | :---: | :---: |
| `configs/default.yaml` | 约束基准（未调参） | `60 / 60` | `0.500` | `0.1000` | `0.9500` | `0.0000` | `0.5000` | `0.4500` | `window` | `false` |
| `configs/tuned_7d.yaml` | Track 1：7D 寻优最优 | `180 / 120` | `0.910` | `0.2671` | `0.8445` | `0.0000` | `0.4364` | `0.2130` | `window` | `false` |
| **`configs/tuned_hub.yaml`** | **Track 2（推荐）：8D 核心节点最优** | **`45 / 60`** | **`0.785`** | **`0.2499`** | **`0.9000`** | **`0.6906`** | **`0.5463`** | **`0.3080`** | **`shift_guarded`** | **`true`** |

---

## 4. 核心模块职责速览

| 模块 | 行数 | 关键职责与公开接口 |
| --- | ---: | --- |
| `src/sim_cfa/config.py` | 351 | 6 个 `frozen=True` 配置类；`validate_weight_constraints(cfa, tau_n, strict_interior=False)` 校验闭区间与内点三桶权重序；支持 `DataPathsConfig.gp_pred_override_csv` |
| `src/sim_cfa/data.py` | 490 | 双 `.zip` 内存直读（自动处理 UTF-8/GBK 文件名）；支持 `gp_pred_override_csv` 完整性/非负/有限值校验与按日替换；向量化 Patch→Path 100% 守恒分配（误差 $\le 2.84\times 10^{-14}$） |
| `src/sim_cfa/rates.py` | 309 | `DailyDemandRates` 分段常值借还率与 $O(1)$ 解析积分；`evaluate_multi_gp_lookahead_batch` 与 `evaluate_multi_gp_dual_horizon_batch` 实现跨站单次批量前瞻（`cum_a = cum_b` 复用与预截断） |
| `src/sim_cfa/policy.py` | 376 | `RollingCFAPolicy`：预构建 `(29, 173)` 关联矩阵与 `np.unique` 全局去重加速（`16.58×`）；完整实现 Option A（`shift_guarded`）、Option B（3-bucket `gamma_prepos` + `terminal_load_cutoff`）与 Option C（`gp_weight_mode`） |
| `src/sim_cfa/environment.py` | 364 | CRN 外生需求生成（`poisson_mc` / `historical_replay`）；`Environment(..., record_bins=True)` 在不改变原有语义前提下记录 `(49, 30)` 库存与 `(48, 30)` 借还/满足/缺口/溢出/调运 5 分钟分箱轨迹 |
| `src/sim_cfa/simulator.py` | 328 | `run_episode`、`run_episode_detailed`（返回 `EpisodeMetrics` + `EpisodeBinTrace`）与 `run_comparison`；全回合严格检验 `conservation_residual == 0` |
| `src/sim_cfa/diagnostics.py` | 291 | `compute_gp_state_panel` 向量化计算 6 项每站实时指标（`fill_ratio`、`imbalance_q`/`shift_balance_q`、`shortage_u`/`surplus_e`/`shortage_risk`、精确式(6) `tts_min`、`net_drain_30m`、五态 `regime`）与全网 `SystemStateSummary` |
| `src/sim_cfa/cli.py` | 159 | `sim-cfa check`（配置与数据校验）与 `sim-cfa run`（多日多重复对比与 CSV 导出） |

---

## 5. 快速运行与完整复现命令（PowerShell）

在 `sim_cfa/` 目录下执行（不产生 `.pyc` 或 pytest 缓存）：

```powershell
$env:PYTHONPATH = "src"
$env:PYTHONDONTWRITEBYTECODE = "1"
$env:PYTEST_DISABLE_PLUGIN_AUTOLOAD = "1"

# 1. 运行全部 32 项单元测试（约 7 秒）
python -B -m pytest tests -v -p no:cacheprovider

# 2. 校验推荐配置、权重序约束与双压缩包数据完整性
python -B -m sim_cfa.cli check --config configs/tuned_hub.yaml
python -B -m sim_cfa.cli check --config configs/tuned_7d.yaml

# 3. 运行 14 天快速对比（推荐使用 tuned_hub.yaml）
python -B -m sim_cfa.cli run --config configs/tuned_hub.yaml --n-days 14 --reps 3

# 4. （可选，需含 xgboost 环境）重新生成 42 天零泄漏 OOF 预测表
D:\anaconda\envs\computer-vision\python.exe -B scripts/build_oof_forecasts.py

# 5. 复现 Fold 2 OOF 核心节点 A/B/C 消融实验（10 方案 × 14 天 × 10 次 MC + 历史回放，约 90 秒）
python -B scripts/run_hub_ablation.py

# 6. 复现 Fold 2 OOF 三阶段 Sobol→Powell→OCBA 寻优 + Fold 3 锁定 30-rep 独立验收（约 6.5 分钟）
python -B scripts/tune_cfa.py --oof-csv outputs/gp_oof_predictions.csv --workers 6

# 7. 重新生成零依赖离线交互诊断仪表盘（outputs/sim_dashboard.html）
python -B scripts/build_dashboard.py --config configs/tuned_hub.yaml --oof-csv outputs/gp_oof_predictions.csv

# 8. 重新渲染 50 秒真实路网高清 MP4 视频 + 离线交互 HTML 播放器
#    (a) Fold 2 验证高峰日 2026-04-21
python -B scripts/animate_route.py --config configs/tuned_hub.yaml --oof-csv outputs/gp_oof_predictions.csv --date 2026-04-21
#    (b) Fold 3 锁定测试高峰日 2026-05-12
python -B scripts/animate_route.py --config configs/tuned_hub.yaml --oof-csv outputs/gp_oof_predictions.csv --date 2026-05-12
```

---

## 6. 术语规范与词汇表约束（图表与文档硬规则）

所有后续图表、PPT 配文、分析文档与脚本标注必须严格遵守以下术语白名单，**严禁自造新词**：

1. **领域专业术语**仅限引用以下两份权威来源：
   - **课程核心论文**：`课程资料/luo-etal-2022_transport sci_dynamic intra-cell repositioning in free-floating bike sharing systems.pdf`（Luo et al., 2022, *Transportation Science* — 如动态小区域重平衡、滚动 CFA、NRP 无调度策略、需求满足量、未满足需求、服务率、相对 NRP 增量 `lift`、装卸前瞻窗口 $\tau_L / \tau_D$、沿途收集 $\phi$、时间成本 $\lambda$、权重参数 $\beta, \mu, \eta$、装卸耗时 $\tau_n$、沿途收集耗时 $\tau_a$、等待时间 $\tau_w$、车辆容量 $Q$、行驶时间等）。
   - **项目统一词汇表**：`Dictionary.xlsx`（精确词条：格点 `grid`、路径 `road`、集散点 `gathering point / GP`、`horizon`（工作日 6:30–10:30）、高峰期 `peak`（7:00–9:59）、前高峰 `pre-peak`（6:30–6:59）、后高峰 `post-peak`、离开(率) `departure (rate)`、到达(率) `arrival (rate)`、工人 `mover`、`patch`、点 `node`、弧 `arc`）。
2. **训练与评估用语**仅限机器学习、强化学习与仿真优化的通用标准词（如训练集/验证集/测试集、样本外 OOF、样本内、奖励、损失、均值、标准差、标准误、95% 置信区间、回合、迭代代次、样本、参数分布、重复次数、候选策略、归一化动作）。
3. **禁止生造组合词**（如“精英均值”“探索宽度”“探索标准差”“横轨”“无拒绝单调映射”“潜缺核心”“濒危预警”“全网 L1 失衡”等），一律改回标准词（如“参数均值”“参数标准差”“横轴”“单调映射”“GP01 / 其他集散点”或直接物理量）。
4. **一图一主题与完整双轴标注**：凡无直接并排对照关系的图表一律拆分为独立大图，禁止为凑版面硬拼 2×2 多宫格；每张含坐标轴的图均须完整写明横轴与纵轴的中文物理名称及单位。
