# Handoff 2026-12-18 —— 本次会话全部修改汇总

本次会话共做了两件事，互相独立：

1. **sim_cfa**：修改 Rolling CFA 策略中「等待 5 分钟」决策的 cost function。
2. **sim_cfa_rl**：新增 **Nested Partition（Shi & Ólafsson, 2000）** 参数优化方法，作为 CEM 之外的
   另一套参数选择路径；CEM 实现与全部结果产物、训练循环/环境/奖励/评估环节保持不变。

测试状态：`sim_cfa` 单测 32 passed；`sim_cfa_rl` 单测 29 passed（原 21 + 新增 8）。
注：本机原先没有 pytest，已通过 `pip install pytest` 安装 9.2.0。

---

## 一、sim_cfa：wait-for-5min 的 cost function

### 修改前的问题

`sim_cfa/src/sim_cfa/policy.py::RollingCFAPolicy.select_action` 中：

- 正常移动决策用 Eq.(5)：

  ```
  cost = λ·dt − w·β·relieved − w·γ·prepos_rel − η·min(Q−r, e) − μ_eff·excess_retained − local_gain(x_l)
  ```

- 而「原地等待 τ_w=5 分钟」只用了标量阈值，**没有计入时间成本 λ·τ_w**：

  ```python
  wait_past_end  = p.terminal_load_cutoff and (t_k + ops.tau_w >= shift_end - _HORIZON_EPS)
  wait_threshold = 0.0 if wait_past_end else -p.mu * current_load
  ```

  即等待只享受「保留车上车辆」的 `−μ·l_k` 收益、不为 5 分钟付出任何时间代价，相对任何移动决策都被系统性低估。

### 新公式（与正常 cost 类比，参数全部复用）

把正常 cost 的退化情形代入（dt = τ_w、x_l = x_r = 0、无目标站 ⇒ relieved / prepos / 空位项 /
local_gain(x_l=0) 均为 0，r = current_load）：

```
wait_cost = λ · τ_w − μ_eff · current_load
```

- 时间成本：`p.lam * ops.tau_w`；
- 留存收益：`−p.mu * current_load`；
- `μ_eff` 沿用 `terminal_load_cutoff` 语义：若 `terminal_load_cutoff` 且 `t_k + τ_w ≥ T`（原
  `wait_past_end` 条件）则 `μ_eff = 0`（wait_cost = `λ·τ_w`），否则 `μ_eff = p.mu`；
- 不新增任何参数/配置项；`NoRepositioningPolicy`（NRP 基线）不动。

### 代码改动

- `sim_cfa/src/sim_cfa/policy.py`
  - `wait_threshold` → `wait_cost = p.lam * ops.tau_w - (0.0 if wait_past_end else p.mu * current_load)`；
  - 三处使用同步更新：`total_pairs == 0` 早退路径的 `Action.cost`、Step 4 回退判定
    `if global_min >= wait_cost - _TIE_TOL:`、回退 `Action.cost`；注释更新。
- `sim_cfa/tests/test_policy.py`
  - `_scalar_cfa_reference`（标量参考实现）：`wait_thr = p.lam * ops.tau_w - p.mu * load`；
  - `test_wait_fallback_when_no_profitable_move`：toy 路网 travel 调到 > τ_w（6/7/8），使等待仍为最优，
    并新增断言 `action.cost == pytest.approx(lam*tau_w - mu*load)`；
  - `test_core_hub_options_a_b_c_mechanics`：toy 路网 2.0 → 6.0（> τ_w），
    期望 cost `0.1*2.0 - 0.95*20.0` → `0.1*6.0 - 0.95*20.0`。

### 行为差异（重要）

- 所有移动决策 cost 不变；等待 cost 统一 **+λ·τ_w**（默认 λ=0.1、τ_w=5 → +0.5），等待门槛变高：
  只有当所有可行移动的 cost ≥ `λ·τ_w − μ_eff·load` 时才等待。
- 班次末尾（terminal cutoff 生效）时等待 cost 变为 `+λ·τ_w` 而非 0：若存在 dt < τ_w 的零收益短途
  移动，策略会选该移动（原来会等待）。这是新公式的直接推论，测试已按此对齐。
- 因为策略行为变化，`sim_cfa/configs/tuned_*.yaml` 等既有结果会变化（预计 wait_count/wait_min 下降），
  若需最优参数应重新调参/训练。

### 验证

- `cd sim_cfa && PYTHONPATH=src python -B -m pytest tests -q` → **32 passed**。
- 冒烟对比（default 配置，date0/rep0，poisson_mc，同一 CRN）：
  - 旧 policy：waits=27（135 min），lift +14
  - 新 policy：waits=0，lift +23（service rate 97.02%）
- `sim_cfa_rl` 侧无需改动（只是消费 `RollingCFAPolicy`）。

---

## 二、sim_cfa_rl：新增 Nested Partition 参数优化方法

### 设计原则

- 只换参数选择方法：`CFAEnv`、`SimulationEvaluator`、`RewardFunction`、`train.py` 训练循环、
  导出产物与 Fold-3 评估全部复用；`CEMAgent` 与 `rl_default.yaml` 的 CEM 链路及产物（tag=`rl`）
  不受影响。
- NP 以独立 `Agent` 协议实现，状态机适配「一个 episode = 一次仿真评估」。

### 新增文件

| 文件 | 说明 |
|---|---|
| `sim_cfa_rl/src/cfa_rl/agents/nested_partition_agent.py` | `NestedPartitionConfig` + `NestedPartitionAgent`（`name = "nested_partition"`） |
| `sim_cfa_rl/configs/rl_nested_partition.yaml` | 与 `rl_default.yaml` 相同，仅 `agent.name: nested_partition`、新增 `agent.nested_partition`、`evaluation.tag: rl_np` |
| `sim_cfa_rl/scripts/train_nested_partition.py` | 新训练入口，默认读上述配置，参数转发给 `cfa_rl.train.main` |
| `sim_cfa_rl/tests/test_nested_partition.py` | 新增 8 个免数据单测 |

### 修改的既有文件（最小改动）

- `sim_cfa_rl/src/cfa_rl/agents/__init__.py`：导出 `NestedPartitionAgent`。
- `sim_cfa_rl/src/cfa_rl/config.py`：`DEFAULTS["agent"]` 增加 `nested_partition` 默认段（注释改为
  `cem | nested_partition | random`）。
- `sim_cfa_rl/src/cfa_rl/train.py`：`build_agent` 增加 `nested_partition`/`np` 分支；
  `warm_start` 对 NP 不生效（NP 是全局优化，不需要均值初始化）；docstring 更新。
- `sim_cfa_rl/RL_GUIDE.md`：目录结构补充新文件；§7 新增「路线三（内置）：Nested Partition」。

### 算法映射

对应 Shi & Ólafsson (2000):

- 当前**最有希望区域** σ（盒 `[low, high] ⊆ [0,1]^d`）分区为 M = `n_subregions`（= 2^m）个子区域：
  按 `split_rule` 选 m 个维度（`longest` 最宽 / `random` / `cycle`）取中点二分；子区域编号 = 各维
  高/低半区的位掩码。
- 一次迭代：从 σ 均匀采 `n_promising`=N 个点 + 从补集 Σ\σ 均匀采 `n_complementary`=N−1 个点
  （补集用根盒拒绝采样）；根区域（depth=0）没有补集，该迭代只采 N 个点；整批点子打乱顺序。
- 每 episode：`act()` 依次给出当前批次的点，`observe()` 记录 reward；整批评完执行一次更新：
  - 全局最优点在 σ 内 → 其所在子区域成为新 σ（嵌套下降，`depth+1`，父区域压栈用于回溯）；
  - 全局最优点在补集 → **回溯**到父区域（弹栈，`depth−1`，`n_backtracks+1`）；
  - 达到 `max_depth`（默认 2·dim）或 `min_width`（默认 1e-3，不可再分）→ 从根重新开始
    （`n_restarts+1`），始终保留全局 incumbent（`best_action` / `best_reward`）。
- 非有限 reward 的批次跳过晋升/回溯；`act()` 在上一批次未评完时再次调用会抛 `RuntimeError`。
- `generation` = 已完成的 NP 迭代次数（train.py 的日志/历史 `generation` 列自动沿用）。
- `state_dict()` 完整序列化（JSON 安全）：区域、栈、incumbent、当前分区/批次/cursor/rewards、
  计数器、`rng.bit_generator.state`，支持迭代中途 checkpoint 与确定性续跑。

### 配置（`agent.nested_partition`）

```yaml
agent:
  name: nested_partition
  nested_partition:
    n_promising: 8            # N：σ 内采样点数
    n_complementary: null     # null -> N-1（Shi & Ólafsson 的 N 与 N-1）
    n_subregions: 2           # M = 2^m（必须为 2 的幂）；2 = 单维二分
    split_rule: longest       # longest | random | cycle
    max_depth: null           # null -> 2 * action_dim（8 维 -> 16）
    min_width: 0.001
    restart_on_max_depth: true
    seed: null
```

`rl_nested_partition.yaml` 其余与 `rl_default.yaml` 完全一致：`total_episodes: 600`（根首轮 8 个
episode，此后每轮 15 个 → 约 40 次 NP 迭代）、`track: core_hub_8d`、`evaluation.tag: rl_np`。
NP 产物：`rl_best_rl_np.json` / `rl_history_rl_np.csv` / `tuned_rl_rl_np.yaml` /
`rl_agent_rl_np.json` / `rl_train_report_rl_np.json`（不覆盖 CEM 的 `rl_*` 产物）。

### 运行方式

```bash
# 训练（默认 configs/rl_nested_partition.yaml）
python -B sim_cfa_rl/scripts/train_nested_partition.py
# 等价写法（通用入口 + 新配置）
python -B sim_cfa_rl/scripts/train.py --config sim_cfa_rl/configs/rl_nested_partition.yaml

# Fold-3 锁定验收（同 CEM 口径）
python -B sim_cfa_rl/scripts/evaluate.py --config sim_cfa_rl/configs/rl_nested_partition.yaml
# 零仿真速览 / 可视化同样可用 report_run.py / visualize_result.py（--config 传新配置）
```

> 如需切回 CEM：把配置的 `agent.name` 改回 `cem` 即可；`rl_default.yaml` 未改动。

### 验证

- `tests/test_nested_partition.py`（8 项，均免数据、1 s 内跑完）覆盖：
  批次结构/动作范围（根首轮 N 点、之后 N + N−1 点，promising/complementary 标记正确）、
  act/observe 配对保护、补集胜出时回溯（depth 归 0、`n_backtracks=1`、region 回到整盒）、
  噪声二次函数 600 次采样收敛（找到距最优点 < 0.25 的解，触发过 restart）、
  2/4 子区域 × 3 种 split_rule、state_dict JSON 往返 + 迭代中途续跑确定性一致、配置校验、
  `build_agent` 注册、新 yaml 加载（且 CEM 默认配置不变）。
- 全部测试：`PYTHONPATH="sim_cfa/src;sim_cfa_rl/src" python -B -m pytest sim_cfa_rl/tests -q` →
  **29 passed**。
- 端到端冒烟（非正式训练，仅验证接线）：16 episodes，97.5 s，正常写出 best/history/tuned yaml/
  checkpoint；中期 checkpoint 显示 batch=15、cursor=8、rewards=8、generation=1。冒烟产物已删除，
  `outputs/` 未留痕。

---

## 三、本次 git 工作区状态

```
 M sim_cfa/src/sim_cfa/policy.py
 M sim_cfa/tests/test_policy.py
 M sim_cfa_rl/RL_GUIDE.md
 M sim_cfa_rl/src/cfa_rl/agents/__init__.py
 M sim_cfa_rl/src/cfa_rl/config.py
 M sim_cfa_rl/src/cfa_rl/train.py
?? sim_cfa_rl/configs/rl_nested_partition.yaml
?? sim_cfa_rl/scripts/train_nested_partition.py
?? sim_cfa_rl/src/cfa_rl/agents/nested_partition_agent.py
?? sim_cfa_rl/tests/test_nested_partition.py
```

（另：`handoff1218.md` 即本文件，未提交；所有改动均未 commit。）

## 四、后续注意

1. 等待 cost 的改动使 CFA 策略行为变化，`tuned_hub.yaml` / `tuned_7d.yaml` 等旧参数与旧评测数字
   需重新跑（`evaluate.py` 的 `compare_yamls` 对照也会随之变化）。
2. NP 训练未正式运行；建议先 `--episodes 60` 看 `generation` 与 reward 走势，再按需放大到 600+。
3. 若希望 NP 也用 warm-start：当前刻意未支持；可在 `build_agent` 分支里给首个迭代追加一个
   "probe" 样本（调用 `_load_warm_start` 得到 action）。
4. NP 每迭代评估点数 = `n_promising + n_complementary`；改这两个值时注意与 `total_episodes`
   的整除关系（根首轮少 N−1 个 episode）。
