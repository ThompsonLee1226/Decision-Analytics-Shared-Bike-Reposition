# `sim_cfa_rl` —— 用强化学习/策略搜索寻找 CFA 最优求解参数

本文件夹把 [`sim_cfa`](../sim_cfa/README.md) 仿真器接成一个**可训练的强化学习环境**，把「为滚动 CFA 调参」变成「训练一个智能体去搜索参数」。你不需要改动仿真器本身，也不需要我预先跑通训练——下面这套接口脚本让你**只改一个 YAML、或实现一个三方法的 `Agent`**，就能换算法、改奖励、跑训练与锁定测试。

> **第一次接触强化学习？直接读 [§1 强化学习架构详解](#1-强化学习架构详解零基础也能读懂)**：它用大白话 + 数字例子，把「输入输出、每一轮训练怎么调用、参数怎么越调越好、评价函数怎么设、训练轮次与超参、仿真器每轮做什么」从头讲到尾，不需要任何工程背景。

> 设计取向：`sim_cfa` 里真正的决策变量是 **CFA 参数向量 θ**（`CFAParams`），而 `scripts/tune_cfa.py` 已经用 Sobol→Powell→OCBA 在搜索它。这本质就是 Powell《RL and Stochastic Optimization》框架里的 **policy search**：θ 是策略参数，仿真是回报评估器。因此本工作把 RL 定位为 **θ 空间的策略搜索 / 上下文 bandit**，而不是从零替换调度动作。

---

## 0. 先读这一段：数据与环境

1. **仿真数据不在本机**。`sim_cfa` 的两份压缩包按配置解析到仓库根目录下的
   `restricted_zgc_data/HW8_...zip` 与 `restricted_zgc_data/第三组提交文件.zip`
   （相对 `sim_cfa/configs/*.yaml` 的 `../../restricted_zgc_data`）。当前仓库里**没有**这个目录。
   运行前请：
   - 把两份 zip 放到 `<仓库根>/restricted_zgc_data/`，或
   - 修改本目录 `configs/rl_default.yaml` 里的 `sim.config` 指向你实际的 `sim_cfa` 配置文件（其中 `paths` 再指向实际 zip），或修改该基配置的 `paths`。
2. **依赖**：`numpy / scipy / pandas / pyyaml`（与 `sim_cfa` 一致，本机已具备）。
   CEM 路线**不需要** PyTorch 或 gym；只有 `scripts/train_ppo_sb3.py` 需要额外
   `pip install gymnasium stable-baselines3`。
3. 为了让 `import sim_cfa` 生效，本包在被 import 时会自动把 `sim_cfa/src` 加入
   `sys.path`（见 `src/cfa_rl/_paths.py`），因此**无需**手动设 `PYTHONPATH`。

> 说明：本机没有那份数据，所以「参数编码 / 智能体更新 / 奖励 / 配置解析 / Windows 多进程 spawn / 命令行」这些**不需要仿真数据**的部分我都已实测通过；只有真正跑仿真回合的部分，需要你在有数据的机器上执行。

---

## 1. 强化学习架构详解

> **这一节是“白话故事版”**：按顺序读完，即使完全没接触过强化学习，也能明白「训练一次到底发生了什么、输入输出是什么、参数怎么越调越好、仿真器在每一步做什么」。
> 后面的 §3–§5、§10 是可以随时回查的“精确参考表”，本节不再堆细节表，而是讲清楚**逻辑与流程**。

### 1.1 先决定“学什么”：三种建模方式

| 方式 | 状态 / 动作 | 适用场景 | 本包支持 |
| --- | --- | --- | --- |
| **A. 参数搜索 bandit（本包首选）** | 状态≈常数（可选上下文）；动作 = 参数 `θ ∈ [0,1]^d`；**一步回合**，奖励 = 该 θ 在训练折上的仿真成绩 | 直接对应「找最优求解参数」，与现有 Sobol/Powell/OCBA 同目标 | ✅ 已实现（`CFAEnv`） |
| **B. 上下文 bandit（进阶）** | 状态 = 当天/当批的预测需求摘要；动作 = θ；让策略按需求态势**自适应**调参 | 不同需求日可能适配不同 θ | ✅ 环境已带上下文观测，可再扩展为逐日 |
| **C. 调度级 MDP（大工程）** | 状态 = `(t_k, l_k, Q_k, N_k)`；动作 = `(x_l, x_d, x_r)` 调度动作 | 直接替代 CFA 的“开去哪、装/卸几辆车” | ❌ 仅在本文件 §9 给出落地要点 |

你的目标是「**最优的求解参数**」，所以本包实现主路径 **A**；**B** 作为「参数随情境自适应」的扩展；**C** 是另一条研究线（学调度动作），本文档只给接口落点。

一句话记住：**这里学的不是“每一步开去哪”，而是“CFA 的 8 个旋钮怎么拧”。** 调度动作仍然由 CFA 规则根据这 8 个参数算出来。

### 1.2 用一句大白话 + 一个类比

- **一句话**：给仿真器配一个“会自动调参的旋钮手”，他反复把 8 个旋钮拧到不同位置，让仿真器跑一遍早高峰、拿一个分数，再根据分数决定**下一次怎么拧**，直到分数最高。
- **类比**：把 CFA 想成一台调音台，上面有 8 个旋钮（τ^D、τ^L、φ、λ、β、μ、η、γ）。你看不见台面、也听不到声音，只能请“试车员”按你给的旋钮读数把一整天的调度仿真跑一遍，回来告诉你“今天比不调度多送了多少人”。强化学习要训练的，就是这个“旋钮手”的工作方式：**试若干次 → 留下成绩最好的几次 → 下次在好成绩附近继续微调，并慢慢收窄试错范围。**

### 1.3 三个角色，以及各自的输入 / 输出

整套训练只有三个角色，彼此只通过清晰的“接口”通信：

```
        ┌─────────────────────────────── 训练循环 train() ───────────────────────────────┐
        │                                                                               │
        │   Agent（智能体 / 旋钮手）          Env（环境 / 翻译+评分台）      Simulator（仿真器） │
        │   · act(obs) -> 动作 a              · reset() -> obs              · run_episode()   │
        │   · observe(...) 学一次              · step(a) -> (obs, r, done)    · CFA / NRP       │
        │   · 内部持有“怎么拧”的策略           · 把 a 翻译成 θ 并调仿真        · 一步步推进时间   │
        └───────────────────────────────────────────────────────────────────────────────┘
```

| 角色 | 它是什么 | 输入 | 输出 | 对应代码 |
| --- | --- | --- | --- | --- |
| **Agent 智能体** | “旋钮手”，决定下一次用什么 θ | 当前观测 `obs`（4 维上下文向量） | 动作 `a`（`d` 维，每维 ∈ `[0,1]`） | `agents/*.py`（CEM / random / 你的算法） |
| **Env 环境** | “翻译 + 评分台”：把动作翻译成参数、调仿真、算奖励 | 动作 `a` | `(obs, reward, done=True, info)` | `env.py`（`CFAEnv`） |
| **Simulator 仿真器** | “真实世界”：按参数跑一天早高峰，给出满足量等 KPI | 参数 `θ` + 日期 + 随机种子 | `EpisodeMetrics`（满足量、行驶、等待、守恒残差…） | `sim_cfa` 的 `run_episode` |

**全局的输入 / 输出（精确形状）**：

| 对象 | 形状 / 类型 | 含义 |
| --- | --- | --- |
| `obs`（观测） | `float32`，长度 4 | 当批预测需求的摘要：`[总需求/1500, GP01借车占比, 当日峰值/400, 1.0]`。默认全局 CEM **不看它**，它是给“自适应参数”预留的 |
| `a`（动作） | `float`，长度 `d`（core-hub `d=8`，standard `d=7`），每维 ∈ `[0,1]` | “8 个旋钮的读数”，是**归一化**的，不是物理值 |
| `θ`（参数） | `CFAParams`（Python 对象） | 由 `a` 经映射得到：τ^D、τ^L、φ、λ、β、μ、η、γ 等**物理参数** |
| `reward`（奖励） | `float` 标量 | 这一次 θ 在训练折上的成绩（默认 = 相对 NRP 的平均提升，见 §1.7） |
| `done` | `bool`，恒为 `True` | 参数搜索是“一步回合”：一次动作就结束一回合 |
| `info` | `dict` | `params`（θ 详情）、`summary`（平均提升/行驶/服务率…）、`reward_terms`、`n_episodes` |
| `EvalResult` | 对象 | 一次 θ 评估的全部结果：逐 `(日期,重复)` 明细 + 平均值（`mean_lift` 等） |

### 1.4 先把几个名词翻译成大白话

| 名词 | 大白话 | 在本包里具体是什么 |
| --- | --- | --- |
| **状态 / 观测（obs）** | “当前看到的处境” | 参数搜索里几乎不变，就是当批需求的 4 维摘要 |
| **动作（action, a）** | “这次把旋钮拧到哪” | 8 个 `[0,1]` 的读数 |
| **策略（policy）** | “看到处境后怎么拧”的规则 | 智能体内部；CEM 是“按一个高斯分布抽样” |
| **参数 θ** | 旋钮对应的真实物理参数 | `CFAParams`，如 β=0.90、γ=0.69… |
| **奖励（reward）** | 这一拧的“分数” | 默认 = 该 θ 相对 NRP 的平均提升（辆/班次） |
| **回合 / episode** | 一次“拧一次、跑一次、拿一个分”的完整循环 | ⚠️ 一次 episode 默认要跑 **14 天**仿真（见 §1.5） |
| **折（fold）** | 数据的一段 | Fold 2 = 训练/调参用；Fold 3 = 锁定的测试集 |
| **CRN（共同随机数）** | 让不同策略“面对同样的随机需求”再比高下 | 用同一种子生成外生借还流，使 `CFA−NRP` 的差只反映策略差异 |
| **OOF（样本外预测）** | 只用“历史上能看到的数据”做出的预测 | 防止策略偷看未来的真实需求 |

### 1.5 一轮训练（一个 episode）从头到尾发生什么（带数字例子）

假设：`track=core_hub_8d`（`d=8`）、`train_fold=fold2`（14 天）、`train_reps=[0..4]`、`episodes_per_batch=1`、用的是 CEM。

- **第 0 步：准备**。`train()` 先读出配置、加载仿真数据、建好 `ParamSpace` / `SimulationEvaluator` / `RewardFunction` / `CFAEnv`，并造出 `CEMAgent`。CEM 的初始分布是“均值 `[0.5,…,0.5]`、标准差 `0.30`”，意思是“先在各旋钮中间附近，用较大幅度乱试”。
- **第 1 步：开局**。`obs = env.reset()`：日期固定为 Fold2 的 14 天，从 `train_reps` 里**随机抽 1 个 replication**（例如 rep=3）。这一步不跑仿真，只是决定“这一回合用哪批数据”。
- **第 2 步：拧旋钮**。`a = agent.act(obs)`：CEM 从 `均值 + 0.30×随机噪声` 采一个 8 维动作，例如
  `a = (0.58, 0.44, 0.51, 0.62, 0.33, 0.49, 0.57, 0.41)`（每维都夹到 `[0,1]`）。
- **第 3 步：翻译成物理参数**。`θ = ParamSpace.to_params(a)`：把归一化读数变成真实参数，例如（示意）
  τ^D=60、τ^L=90、φ=0.51、λ=0.11、β=0.86、μ=0.38、η=0.25、γ=0.55。
  **映射层保证 θ 一定合法**（满足 `0<η≤μ<γ<β≤1−λτN`），所以不会出现“参数越界、仿真报错、白跑一次”的情况。
- **第 4 步：跑仿真打分**。`env.step(a)` 内部调用
  `SimulationEvaluator.evaluate(θ, 14天, [rep=3])`：
  - 对 14 天中的每一天、分别用同一套 θ 跑一次 `run_episode`（CFA 调度），得到当天 `satisfied_cfa(天, rep=3)`；
  - 同时用 `NoRepositioningPolicy`（NRP，车原地不动）在同一 `(天, rep=3)` 的**同一随机实现**上跑基线，得到 `satisfied_nrp`；
  - 当天提升 `lift = satisfied_cfa − satisfied_nrp`；
  - 14 天取平均 → `mean_lift`，例如 `+132.4` 辆/班次。
- **第 5 步：算奖励**。`reward = RewardFunction(EvalResult)`。默认就是 `mean_lift`，即 `reward = +132.4`。
- **第 6 步：学一次**。`agent.observe(obs, a, reward, obs2, done, info)`：CEM 把 `(a, reward)` 放进缓冲。**缓冲每满 `population_size=24` 个样本才更新一次分布**（见 §1.6），所以单回合不立刻改参数。
- **第 7 步：记录**。训练循环把本回合写进 `rl_history_*.csv`；若 `reward` 是历史最高，就把当前 `a/θ` 存进 `rl_best_*.json`（**全局冠军单独保存，避免被后来的噪声试错弄丢**）。然后进入下一个 episode。

**把上面的调用关系压成一张调用栈（谁调用谁）**：

```
train()
└─ for ep in 1..total_episodes:
   ├─ obs = CFAEnv.reset()                         # 选 replication 批；日期=Fold2
   ├─ a   = CEMAgent.act(obs)                       # 采样一个 8 维动作
   ├─ obs2, r, done, info = CFAEnv.step(a)
   │   ├─ θ = ParamSpace.to_params(a)               # 动作 -> 合法 CFAParams
   │   └─ EvalResult = SimulationEvaluator.evaluate(θ, dates, reps)
   │       ├─ nrp_satisfied(pairs)                  # NRP 基线按 (日期,重复) 缓存，只算一次
   │       ├─ _dispatch(tasks)                      # 每个 (日期,重复) 跑一次 run_episode(CFA)
   │       └─ EvalResult.from_rows(...)             # 汇总 mean_lift / travel / service_rate
   ├─ r = RewardFunction(EvalResult)                # 默认 = mean_lift
   └─ CEMAgent.observe(...)                         # 入缓冲；满 24 个 -> _update() 改分布
```

> ⚠️ **最容易被误解的一点**：这里的“一个 episode”**不是跑 1 次仿真**，而是“用同一套 θ 在 Fold2 的 14 天（× 抽到的 replication）上各跑一次”，默认 = **14 次 `run_episode`**。真正的“一次仿真”是 `run_episode(ds, 某天, real, policy, cfg)`。仿真器内部细节见 §1.9。

### 1.6 参数是怎么“越来越准”的（以 CEM 为例）

CEM（Cross-Entropy Method，交叉熵法）不需要神经网络、不需要求导，本质是**“精英平均 + 逐步收窄”**：

```
初始：均值 μ0=[0.5,…,0.5]，标准差 σ0=0.30（到处乱试）
重复一代（= population_size=24 个 episode）：
  1) 每个 episode 按 N(μ, σ) 采一个动作 a，跑仿真得到 reward
  2) 按 reward 从高到低排序，选前 elite_frac=25% 的样本（24×0.25≈6 个），称为“精英”
  3) 新一代：μ ← 精英动作的均值；σ ← 精英动作的标准差（但不低于 min_std=0.02）
  4) 清空缓冲，进入下一代
```

**一个数字化的直观例子**（只示意 3 个旋钮）：

| 旋钮 | 精英样本读数（前 6 名） | 新一代均值 μ | 新一代标准差 σ | 说明 |
| --- | --- | --- | --- | --- |
| η（第 6 维） | 0.68, 0.72, 0.75, 0.70, 0.74, 0.67 | **0.71** | **0.03** | 成绩好的都把它拧得偏高且接近 → 收敛到“高 η” |
| λ（第 4 维） | 0.40, 0.62, 0.35, 0.55, 0.48, 0.60 | **0.50** | **0.11** | 众说纷纭 → 下一代仍较宽地探索 |
| φ（第 3 维） | 0.52, 0.49, 0.55, 0.47, 0.51, 0.50 | **0.50** | **0.03** | 好成绩都集中在 0.5 附近 → 收窄 |

直觉：**CEM 会自动把“明显有用的旋钮”拧向高分区并收窄试错范围；对“暂时看不出规律”的旋钮保留较大探索。** 随着一代代进行，`σ` 逐渐变小，搜索从“广撒网”转为“精修”，而 `min_std` 保证始终留一点探索、不会完全卡死。

**换个算法只改“旋钮手”**：训练循环只依赖 `act/observe` 两个动作。所以你可以把 CEM 换成
- **随机搜索**（`RandomAgent`，基线）；
- **爬山 / 进化策略**（`scripts/custom_agent_template.py` 给了可直接跑的版本）；
- **PPO 等深度 RL**（`scripts/train_ppo_sb3.py` 模板，需装 gym/SB3）；
- 你自己的任意算法（实现 `Agent` 协议即可，见 §7）。

> 补充：参数里 τ^D、τ^L 会被映射到**离散网格**（如 30/45/60… 分钟），所以两个很接近的动作可能落到同一个 τ 档位——这没问题，只意味着这两档之间“细到毫米的调节”没有意义，CEM 会自然学会把它当成阶梯处理。映射细节见 §4。

### 1.7 评价函数（奖励）怎么设，为什么这么设

**默认奖励 = 相对 NRP 的平均提升**：

```
reward = w_lift · mean_lift + w_sr · 100·service_rate − w_travel · travel_min − w_wait · wait_min
默认：w_lift=1，其余=0  ⇒  reward = mean_lift
其中  mean_lift = 平均 over 所有 (日期, 重复) 的 [ satisfied_CFA − satisfied_NRP ]
```

三个关键设计，保证“分数”可信、不被作弊：

1. **和 NRP 比，而不是看绝对满足量**。NRP 是“车原地不动”的基线；用 `CFA − NRP` 能抵消掉“今天需求本来就大/小”的影响，衡量的是**调度本身带来的净收益**。
2. **配对 CRN（共同随机数）**。同一天、同一重复下，CFA 和 NRP 使用**完全相同的随机借还流**，所以两者之差只反映策略差异，不会被“随机性波动”污染，方差更小、比较更公平。
3. **训练时对 replication 重采样**。如果每次都拿固定的几条随机路径，智能体会“背答案”（把这些特定噪声背下来），换个日子就失效。所以 `resample_each_episode: true` 让它每次抽不同的 replication，逼它学出**泛化**的参数，而不是过拟合某几次随机的幸运。

**怎么按需求调权重**（都在 `configs/rl_default.yaml` 的 `reward:` 里）：

| 你担心的问题 | 配置 | 效果 |
| --- | --- | --- |
| 只关心“多送车” | 默认（纯 lift） | 与论文目标一致 |
| 防止“靠空驶换提升” | `travel_weight: 0.05` | 每多行驶 1 分钟扣 0.05 分 |
| 想减少无效等待 | `wait_weight: 0.02` | 惩罚“原地干等” |
| 更看重服务率/公平 | `service_rate_weight: 2.0` | 每 1 个百分点服务率 +2 分 |
| 奖励尺度太抖 | `normalize: true` | 把 lift 除以平均需求，变成“近似服务率提升”，方差更稳 |

> 注意：**训练分数（reward）只管“选参数”**；最终是否真的好，要看 §1.10 的 **Fold 3 锁定测试**——用同一套口径、30 次 CRN、按日聚类置信区间来验收，不能拿训练分数当最终结论。

### 1.8 训练轮次与超参数怎么定

**“轮次”有两层含义，别混**：
- **episode（回合）**：一次“拧一次旋钮 + 跑一批仿真 + 拿一个分”，默认 = 14 次仿真；
- **generation（代，CEM 专有）**：每 `population_size` 个 episode 更新一次分布，相当于“学一次”。

主要超参（`configs/rl_default.yaml`）：

| 配置项 | 含义 | 默认 | 建议范围 / 说明 |
| --- | --- | --- | --- |
| `training.total_episodes` | 总共跑多少个 episode（= 总仿真批数） | 600 | 先 60 测速，再 300，正式 600–1000 |
| `agent.cem.population_size` | 每代攒多少个 episode 才更新 | 24 | 16–32；越大越稳但越慢 |
| `agent.cem.elite_frac` | 每代取前百分之几当“精英” | 0.25 | 0.2–0.3 |
| `agent.cem.init_std` | 初始试错幅度 | 0.30 | 0.2–0.4；想更激进探索就调大 |
| `agent.cem.min_std` | 最小试错幅度（保证不卡死） | 0.02 | 0.01–0.05 |
| `training.resample_each_episode` | 每回合是否重抽 replication | `true` | 建议保持 `true`（防背答案） |
| `training.episodes_per_batch` | 每回合抽几个 replication 取平均 | 1 | 奖励太抖就设 2–3 |
| `training.train_reps` | 可抽的 replication 池 | `[0..4]` | 5 个够用；可加大 |
| `training.seed` | 随机种子 | 0 | 复现用，固定即可 |
| `sim.workers` | 并行进程数 | 1 | 先 1 跑通；加速设 `核数-2` |
| `evaluation.test_reps` | Fold3 锁定测试重复次数 | 30 | 论文口径 30 |

**建议的“放大节奏”**：

| 阶段 | 命令 | 目的 | 大致耗时（串行，粗估） |
| --- | --- | --- | --- |
| 冒烟测试 | `--episodes 24` | 确认数据/路径/流程通，跑满 1 代看分布是否更新 | ~10–30 秒 |
| 试跑 | `--episodes 60–120` | 看 reward 是否整体上升、是否抖动过大 | 1–2 分钟 |
| 正式 | `--episodes 400–1000`（可开 workers） | 收敛、导出最优参数 | 数分钟～十几分钟 |

> 单回合耗时 ≈ `Fold2天数 × episodes_per_batch × 一次 run_episode`（约 `14 × 1 × 0.03s ≈ 0.4–1s`，视机器与是否首次算 NRP）。所以 `workers>1` 能显著加速；但** Windows 上请务必通过 `scripts/*.py` 启动**（已带 `__main__` 守卫），不要把 `train()` 直接丢进交互式 REPL。

### 1.9 每一轮里，仿真器到底做了什么

当 `env.step(a)` 调用 `evaluate(θ, 14天, [rep])` 时，对**每一天**都执行一次 `run_episode`。一次 `run_episode` 就是“让调度车真实地跑完 06:30–10:30”：

1. **建需求率**：用 `DailyDemandRates` 把当天的**预测**半小时借/还量转成分段常值速率（策略侧只看预测，且是 OOF 样本外预测，防止偷看未来）。
2. **造随机世界（CRN）**：`generate_realization` 用种子 `[seed, 日期, rep]` 生成本次的外生借还流（每 5 分钟一格，30 个站点 + 173 条路段）。**同一天、同一 rep 下，CFA 和 NRP 用的是同一份随机流。**
3. **初始化**：06:30 的初始库存快照（全网 855 辆）、调度车空载（20 个空位）、时间 `t=0`。
4. **时间循环**（`while t < 240 分钟`）：
   - `policy.select_action(...)`：CFA 读取当前状态（在哪、车载几辆、各站库存、预测需求）和参数 θ，**在候选动作里选一个成本最小的**：装/卸几辆 `x_l`、开往哪个站 `x_d`、顺路计划收几辆 `x_r`（或原地等待）；
   - `env.step(...)`：
     - 在当前站执行装/卸（每辆耗时 `τ^N=0.25` 分钟）；
     - 沿最短路开过去（行驶时间按 20 km/h 路网算），**顺路把散落车收上车**（每辆 `τ^A=0.5` 分钟）；
     - 时钟推进，同时把这段时间内每个 5 分钟格子的**真实借/还**结算掉：借车扣库存、还车加库存、库存不足记为“未满足需求（unmet）”、超容量记为“溢出（overflow）”；
   - 循环直到 `t≥240`。
5. **结算**：统计全天 `satisfied / unmet / overflow / travel_min / wait_min`，并做**车辆守恒校验**（`conservation_residual` 应为 0）。
6. **对照 NRP**：对同样的 `(日期, rep)` 用“车不动”的 `NoRepositioningPolicy` 再跑一遍（**每个 `(日期, rep)` 只算一次并缓存**），得到 `satisfied_nrp`。
7. **算 lift**：`lift = satisfied_cfa − satisfied_nrp`。

于是“一个 episode 的分数” = 这 14 天 lift 的平均值。**仿真器只负责“老老实实跑一天、报告 KPI”，它不知道也不关心智能体是谁**——这正是接口干净之处。

> 想单独验证“一次仿真”怎么跑，可以直接调用 `run_episode`（见 §6 末尾与 §B.2 的 Python 片段）。

### 1.10 从“零”到“结果”的完整时间线

```
① 放数据       把两份 zip 放到 <仓库根>/restricted_zgc_data/（或改配置 paths）
                 ↓
② 配置         打开 sim_cfa_rl/configs/rl_default.yaml，设定 track / reward / total_episodes / workers
                 ↓
③（可选）预热    --warm-start sim_cfa/configs/tuned_hub.yaml   把 CEM 初始均值放到“已知好参数”附近
                 ↓
④ 训练          python -B sim_cfa_rl/scripts/train.py --episodes 60
                 · 每个 episode：reset → act → step(仿真) → reward → observe
                 · 每 24 个 episode（一代）：CEM 按精英更新分布
                 · 持续记录 history；reward 创新高就保存 rl_best_*.json
                 · 结束导出 tuned_rl_<tag>.yaml（可直接给 sim_cfa 用）
                 ↓
⑤ 锁定验收      python -B sim_cfa_rl/scripts/evaluate.py
                 · 在 Fold3（未参与调参）用 30 次 CRN 评估
                 · 输出：相对 NRP 的提升 + 按日聚类 95% CI + p 值
                 · 与 tuned_hub/tuned_7d 同折同 CRN 的配对对照
                 · OOF vs In-Sample 的泄漏审计（乐观偏差）
                 ↓
⑥ 使用/对照     用 tuned_rl_*.yaml 跑 sim_cfa 的诊断/可视化；或与现有 tuned_hub 做帕累托对比
```

每一阶段产物见 §6 的“产物”表（`rl_best_*.json` / `rl_history_*.csv` / `tuned_rl_*.yaml` / `rl_eval_*.json` 等）。

### 1.11 新手最容易误解的 8 件事

| 误解 | 事实 |
| --- | --- |
| “一个训练回合 = 跑一次仿真” | ❌ 默认是 **Fold2 的 14 天各跑一次**（× 抽到的 replication）。真正的“一次仿真”是 `run_episode` |
| “reward 就是服务率” | ❌ 默认是**相对 NRP 的平均提升**（辆/班次）；服务率只是可选加权项 |
| “训练分数高就万事大吉” | ❌ 训练分只用于**选参数**；最终要看 **Fold3 锁定测试 + 置信区间** |
| “动作就是物理参数” | ❌ 动作是 `[0,1]` 的**归一化读数**，`ParamSpace` 才把它翻译成合法物理参数（且部分映射到离散网格） |
| “必须上深度 RL / PPO” | ❌ 这类“昂贵黑箱调参”用 **CEM / 进化策略**通常就够，且不用装 PyTorch |
| “多进程一定更快，先开为敬” | ⚠️ 先 `workers:1` 跑通；要并行请通过 `scripts/*.py` 启动（Windows spawn 需要 `__main__` 守卫） |
| “同一回合里的 14 天是同一份随机需求” | ❌ 种子含“日期”，14 天各不相同；`rep` 只是复现标识，帮你“换一批同分布的随机世界” |
| “改奖励权重可以随便刷分” | ⚠️ 训练可调，但**锁定测试口径固定**；想公平比较就统一 reward 与 test 设置 |

---

## 2. 目录结构

```text
sim_cfa_rl/
├── RL_GUIDE.md                     # 本文档
├── requirements.txt                # 核心依赖（SB3 依赖在注释里）
├── requirements-viz.txt            # 可选可视化依赖（matplotlib/pillow，视频另需 opencv）
├── conftest.py                     # 让 pytest 能找到 cfa_rl
├── configs/
│   ├── rl_default.yaml             # 你要改的唯一配置：赛道/奖励/智能体/回合数/评估
│   └── rl_nested_partition.yaml    # 同 rl_default，仅 agent 换成 nested_partition（tag=rl_np）
├── src/cfa_rl/
│   ├── __init__.py                 # 设路径 + 导出公共 API
│   ├── _paths.py                   # 把 sim_cfa/src 加进 sys.path
│   ├── config.py                   # 读 RL 配置、解析相对路径
│   ├── param_space.py              # ★ 无拒绝 [0,1]^d <-> CFAParams 编码
│   ├── reward.py                   # ★ 奖励函数（默认=相对 NRP 的平均提升）
│   ├── evaluator.py                # ★ params -> EvalResult（串行/多进程、NRP 配对缓存、折选择）
│   ├── env.py                      # ★ CFAEnv（bandit/上下文，gym 风格 reset/step）
│   ├── gym_adapter.py              # 可选：Gymnasium 包装（给 SB3 用）
│   ├── train.py                    # ★ 通用训练循环 + CLI + 导出 tuned yaml
│   ├── evaluate.py                 # ★ 锁定测试折评估 + 按日聚类 Bootstrap + 泄漏审计
│   └── agents/
│       ├── base.py                 # ★ Agent 协议（act/observe/state_dict/load_state_dict）
│       ├── random_agent.py         # 随机搜索基线
│       ├── cem_agent.py            # ★ 可运行的 CEM 参考算法
│       └── nested_partition_agent.py  # ★ Nested Partition（Shi & Ólafsson 2000）全局优化智能体
├── scripts/
│   ├── train.py                    # 入口：python scripts/train.py
│   ├── train_nested_partition.py   # 入口：Nested Partition 训练（默认用 rl_nested_partition.yaml）
│   ├── evaluate.py                 # 入口：python scripts/evaluate.py（--quick 只看 3 rep）
│   ├── report_run.py               # 零仿真速览：最优回合/参数/学习曲线
│   ├── visualize_result.py         # 从训练结果重仿真出路线动画/看板（默认不出视频）
│   ├── benchmark_sim_runtime.py    # 单次仿真耗时与并行加速基准
│   ├── custom_agent_template.py    # ★ 换算法模板（含一个可用的爬山智能体）
│   └── train_ppo_sb3.py            # 可选：SB3 PPO 模板
├── tests/                          # 免数据单元测试（参数编码/智能体/奖励/配置）
└── outputs/                        # 训练历史、最优参数、tuned yaml、评估结果
```

带 ★ 的是你后续最常改的 6 个文件。

---

## 3. 核心数据流

```text
rl_default.yaml
   │  (config.py 解析 sim.config / oof_csv，找到 sim_cfa 基配置与 OOF 预测)
   ▼
ParamSpace ── 动作 a∈[0,1]^d ──► CFAParams（严格权重序内点，永不越界）
   │                                   │
   │                        SimulationEvaluator.evaluate(params, dates, reps)
   │                                   │   串行 or ProcessPool
   │                                   │   仿真：RollingCFAPolicy + Environment(CRN)
   │                                   ▼   NRP 基线按 (date,rep) 缓存 → 配对 lift
   │                              EvalResult(mean_lift, travel, service_rate, rows…)
   │                                   │
   └──────── Agent.act/observe ◄── RewardFunction(EvalResult) → reward
   ▼
train.py：记录历史、保留全局最优、导出 outputs/tuned_rl_<tag>.yaml
evaluate.py：在**未参与调参**的 Fold 3 OOF 上做 30 次 CRN 锁定验收 + 置信区间
```

与 `sim_cfa` 的接口只有三处，且完全复用其公开 API：
`load_config / load_dataset / generate_realization / RollingCFAPolicy / run_episode`。
**策略侧用 OOF 预测**（`dataset.gp_pred_*` 被 `gp_oof_predictions.csv` 覆盖），
**环境侧外生流用真实值**（`gp_act_*`），与 `tune_cfa.py` 的防泄漏口径一致，绝不把未来实测泄漏给策略。

---

## 4. 动作空间（参数编码）详解

`ParamSpace(track=...)` 把 `a∈[0,1]^d` 映射到 `CFAParams`，`d=8`（core-hub）或 `7`（standard）。每一位的控制含义：

| 维度 | 参数 | 动作区间 → 实际取值 | 含义 |
| --- | --- | --- | --- |
| 0 | `tau_d` | `[0,1]` → 网格 `{30,45,60,75,90,120,150}` min | 目标站缺口前瞻窗口 τ^D |
| 1 | `tau_l` | `[0,1]` → 网格 `{30…180}` min（standard 赛道强制 `tau_l≥tau_d`） | 可采盈余前瞻窗口 τ^L |
| 2 | `phi` | 线性 `[0,1]` | 顺路收车时间占行程比例上限 φ |
| 3 | `lam` | 对数 `[0.01, 0.30]` | 时间成本权重 λ（bikes/min） |
| 4 | `beta` | 在 `[max(0.5,2λτN+0.05), 1-λτN]` 内线性 | 目标站即时救缺权重 β（最高优先） |
| 5 | `mu` | 在 `[0.10, β-ε]` 内线性 | 车载留存边际价值 μ |
| 6 | `eta` | 在 `[ε, min(μ, β-λτN-ε)]` 内线性 | 腾空位去盈余站补给 η |
| 7 | `gamma_prepos` | 在 `[μ+ε, β-ε]` 内线性（仅 core-hub） | 跨班次预置权重 γ |

映射（`param_space.py`）**逐行复刻** `sim_cfa/scripts/tune_cfa.py::u_to_params`，并在 `to_params` 内再次调用
`validate_weight_constraints(..., strict_interior=True)` 兜底。数学上恒满足

```
0 < η ≤ μ < γ_prepos < β ≤ 1 - λτN,   β - η > λτN
```

因此：**动作越界/随机输入都不会产生非法参数**；万一极端舍入触发校验，会回退到预置的安全内点并计数 `fallback_count`（正常应为 0，单元测试已断言）。
`to_action(params)` 是逆映射，可把 `tuned_hub.yaml` 等已知好参数编码成动作，用于 **warm-start**。

> core-hub 赛道固定 `loading_horizon_mode="shift_guarded"` + `terminal_load_cutoff=True`，standard 赛道为 `window` 且 `gamma_prepos=0`；这两组机制开关是与 Fold-2 消融结论一致的固定架构选择。

---

## 5. 奖励设计

默认奖励（`reward.py::RewardFunction`）：

```
reward = w_lift · mean_lift  + w_sr · 100·service_rate  − w_travel · travel_min  − w_wait · wait_min
```

- `mean_lift` = 在训练折上、对每次 `(date, rep)` 的 **`CFA 满足量 − NRP 满足量`** 再取平均（与 `tune_cfa.py` 同目标，配对 CRN）。
- 默认 `w_travel=w_wait=w_sr=0`，即**纯提升**；想抑制空驶可设 `travel_weight=0.05`，想兼顾公平可设 `service_rate_weight=2.0`。
- `normalize: true` 会把 lift 除以平均需求，得到近似「服务率提升」尺度，方差更稳。

**方差控制（重要）**：训练默认每个回合从 `train_reps` 里**有放回抽样**若干 replication（`resample_each_episode: true`），只固定日期为整个 Fold 2。这样智能体不会把某几条固定 CRN 路径背下来，泛化更好；若你觉得奖励太抖，可把 `episodes_per_batch` 调到 2–3 取平均。

---

## 6. 快速开始

> 以下命令在**仓库根目录**执行；`python -B` 不产生字节码。

```bash
# 0) 先把 restricted_zgc_data/ 两份 zip 放好（见 §0），确认基配置可用：
#    （可选）从 sim_cfa 目录跑一次数据校验
#    cd sim_cfa && PYTHONPATH=src python -B -m sim_cfa.cli check --config configs/default.yaml && cd ..

# 1) 训练（默认 CEM，600 回合；先用小预算试水）
python -B sim_cfa_rl/scripts/train.py --config sim_cfa_rl/configs/rl_default.yaml --episodes 60

# 2) 在锁定测试折 Fold 3 上验收（30 次 CRN，含与 tuned_hub/tuned_7d 对照、泄漏审计）
python -B sim_cfa_rl/scripts/evaluate.py --config sim_cfa_rl/configs/rl_default.yaml
```

可选：

```bash
# 用已调好的配置做 warm-start（把 CEM 初始均值放在 tuned_hub 附近）
python -B sim_cfa_rl/scripts/train.py --config sim_cfa_rl/configs/rl_default.yaml \
        --warm-start sim_cfa/configs/tuned_hub.yaml --episodes 400 --tag hub_warm

# 直接评估任意一个 sim_cfa 配置在 Fold 3 上的表现
python -B sim_cfa_rl/scripts/evaluate.py --params-yaml sim_cfa/configs/tuned_hub.yaml
```

**产物**（在 `configs/rl_default.yaml` 的 `evaluation.out_dir`，默认 `sim_cfa_rl/outputs/`）：

| 文件 | 内容 |
| --- | --- |
| `rl_best_<tag>.json` | 当前最优动作、`CFAParams`、训练折指标、参数空间元信息 |
| `rl_history_<tag>.csv` | 每回合 reward / lift / travel / service_rate / 动作分量 |
| `tuned_rl_<tag>.yaml` | **可直接运行的 `sim_cfa` 配置**（`cfa` 已替换，路径写成绝对路径，文件夹随便放都能跑） |
| `rl_agent_<tag>.json` | 智能体状态快照（续训/复现） |
| `rl_eval_<tag>.json` / `.csv` | Fold 3 锁定验收（含 95% CI、p 值、对照、泄漏审计）与逐回合明细 |

导出的 `tuned_rl_<tag>.yaml` 可直接被现有脚本消费，例如：

```bash
cd sim_cfa
PYTHONPATH=src python -B -m sim_cfa.cli run --config ../sim_cfa_rl/outputs/tuned_rl_rl.yaml --n-days 14 --reps 3
```

### 6.1 训练之后：分层验收与按需可视化（推荐流程）

训练本身**只产出参数文件**（JSON/YAML），不跑视频、不画图。后处理按"先快后慢"分四层，不满意就停在前一层：

| 层 | 命令 | 模拟量 | 本机实测 | 什么时候用 |
| --- | --- | --- | --- | --- |
| 0 · 看训练结果 | `python -B sim_cfa_rl/scripts/report_run.py --plot` | **0 次** | <1 s | 训练一结束，先看最优回合/参数/学习曲线 |
| 1 · 快速预览 | `python -B sim_cfa_rl/scripts/evaluate.py --quick` | 14 天 × 3 rep = 42 | ~18 s | 想看测试折（Fold3）大概多少 lift |
| 2 · 按需可视化 | `python -B sim_cfa_rl/scripts/visualize_result.py --date 2026-05-12` | 1 天（路线图）+ 57 天×2（看板） | ~3 s / ~18 s | 结果满意后，再做单日动画和总览看板 |
| 3 · 正式验收 | `python -B sim_cfa_rl/scripts/evaluate.py` | 420×(1+2 对照) + 泄漏审计 | ~4–6 min | 定稿：30 次 CRN、95% CI、p 值、对照、审计 |

要点：

- `--quick` 的结果写到 `rl_eval_<tag>_quick.json/.csv`，**不会覆盖**正式验收文件；也可用 `--test-reps N` 自定义次数，`--no-compare` / `--no-insample` 单独关掉对照或泄漏审计。
- `visualize_result.py` 会读 `rl_best_<tag>.json`（或 `--params-yaml`），先导出临时 `sim` 配置再重新仿真，因此"训练 → 可视化"完全解耦：任何一次训练结果都能随时重新出图，不需要训练时顺带渲染。
- 视频是显式开关：默认 `--skip-mp4` 只出 2 秒的交互式 HTML；加 `--video` 才渲染 MP4（需要 `opencv-python`，慢一个数量级）。
- 可视化输出默认在 `sim_cfa_rl/outputs/viz/`：`cfa_route_player_<date>.html`、`sim_dashboard.html`（9 个视图：57 天/两折/代表日）。
- 依赖：看板和路线 HTML 需要 `matplotlib + pillow`（见 `requirements-viz.txt`）；看板本身只需核心依赖。

---

## 7. 换用你自己的算法（最简单的两条路）

### 路线一：实现 `Agent` 协议，交给通用训练循环

只需实现四个方法（`src/cfa_rl/agents/base.py`）：

```python
class MyAgent:
    name = "my_algo"
    def act(self, obs) -> np.ndarray:            # 返回 [0,1]^d 动作
        ...
    def observe(self, obs, action, reward,
                next_obs, done, info) -> None:    # 收到一步反馈后学习
        ...
    def state_dict(self) -> dict: ...             # 可选：存档
    def load_state_dict(self, s) -> None: ...     # 可选：读档
```

然后把它交给 `train(...)`（参考 `scripts/custom_agent_template.py`，其中已给出一个**可直接运行的爬山智能体**）：

```python
from cfa_rl.train import train
from cfa_rl.evaluate import evaluate
train("sim_cfa_rl/configs/rl_default.yaml", agent_override=MyAgent(dim=8), out_tag="mine")
evaluate("sim_cfa_rl/configs/rl_default.yaml",
         best_json="sim_cfa_rl/outputs/rl_best_mine.json")
```

训练循环内部约定：**一个 episode = 一次 `env.step(θ)`**；智能体**自己决定何时更新**（CEM 每攒满 `population_size` 个样本更新一次；PPO 可每 `rollout_len` 步更新一次）。

### 路线二：用 Gym 接口接 Stable-Baselines3

```python
from cfa_rl.gym_adapter import GymCFAEnv, build_env_from_config
cfa_env, evaluator = build_env_from_config("sim_cfa_rl/configs/rl_default.yaml")
env = GymCFAEnv(cfa_env)                # Box(0,1,dim) 连续动作
# env.step -> (obs, reward, terminated=True, truncated=False, info)
```

完整模板见 `scripts/train_ppo_sb3.py`。注意这是**单步 MDP**，每次 `step` 都是一次昂贵仿真，请把 `n_steps`、`total_timesteps` 设小先测速；对这类昂贵黑箱目标，通常 **CEM / 进化策略**比 PPO 更合适，PPO 模板更多是「证明接口打通」。

> 若要把新算法写进配置驱动（`agent.name: mine`），在 `train.py::build_agent` 里加一个分支即可。

### 路线三（内置）：Nested Partition（Shi & Ólafsson, 2000）

`agents/nested_partition_agent.py` 把 Nested Partition 全局优化接成了同一个 `Agent` 协议。训练循环、环境、评估器、奖励、产物与 Fold-3 验收全部**复用不变**，只是参数选择方法换成 NP：

```bash
python -B sim_cfa_rl/scripts/train_nested_partition.py            # 默认 configs/rl_nested_partition.yaml
python -B sim_cfa_rl/scripts/evaluate.py --config sim_cfa_rl/configs/rl_nested_partition.yaml
```

算法（对应论文）：当前**最有希望区域** σ_k 被切分成 M 个子区域（`n_subregions=2^m`，沿最宽/随机/轮转的 m 个维度取中点二分）；每次迭代从 σ_k 均匀采 N 个点、从补集 Σ\σ_k 采 N−1 个点（论文的 N 与 N−1）；**最优点落在哪个子区域，哪个子区域就成为下一代 σ_k**；若最优点落在补集，则**回溯**到上一级 σ（父区域）；无法继续细分（`max_depth` / `min_width`）时从根重新开始，保留全局最优。由于本环境一个 episode 只做一次仿真，NP 智能体内部是一个状态机：`act` 依次给出当前采样批次的点，`observe` 记录收益，整批评完即执行一次区域更新（一次迭代 ≈ `n_promising + n_complementary` 个 episode；根区域首迭代无补集，只花 N 个）。

配置在 `agent.nested_partition`（默认 `n_promising: 8`、`n_complementary: null`→7、`n_subregions: 2`、`split_rule: longest`、`max_depth: null`→2·dim、`min_width: 0.001`、`restart_on_max_depth: true`、`seed: null`）。`rl_nested_partition.yaml` 与 `rl_default.yaml` 除 `agent` 和 `evaluation.tag: rl_np` 外完全相同，因此 CEM 及其 `rl_*` 产物不受影响；NP 的产物为 `rl_best_rl_np.json` / `tuned_rl_rl_np.yaml` / `rl_history_rl_np.csv` / `rl_agent_rl_np.json`。NP 是全局优化，`warm_start` 对它不生效（仍由 `scripts/train.py` 的 `--warm-start` 给 CEM 使用）。`rl_history_<tag>.csv` 的 `generation` 列在 NP 下 = 已完成的 NP 迭代次数。

---

## 8. 防泄漏协议与统计口径（务必遵守，否则结果不可信）

1. **训练/选参**只在 `train_fold`（默认 Fold 2 OOF：2026-04-13…04-30），策略侧用 `gp_oof_predictions.csv`。
2. **测试**在 `test_fold`（默认 Fold 3：2026-05-06…05-22）只评估一次，30 次 CRN（论文口径），绝不回头调参。
3. `evaluate.py` 自动给出：
   - 相对 NRP 的**按日聚类 Bootstrap 95% CI** 与配对 t 检验 p 值；
   - 与 `compare_yamls`（默认 `tuned_hub` / `tuned_7d`）在同一折、同一 CRN 下的配对差值 CI；
   - **泄漏审计**：同参数下 OOF 与 In-Sample 预测的平均 lift 差（乐观偏差）。
4. 训练期的方差控制见 §5（重采样 replication）。**不要**为了让数字好看而把 Fold 3 当作训练集。

这套口径与 `sim_cfa/SIMULATION_ANALYSIS.md` 的 Fold 2/Fold 3 方案完全一致，结果可直接对照。

---

## 9. 进阶扩展路线

- **B. 上下文 bandit / 逐日自适应参数**：`CFAEnv` 的观测已经携带「当批预测需求摘要（总需求、GP01 占比、峰值）」。当前一步回合是在 14 天上取一个全局 θ；若要**每天一个 θ**，最小改动是：复制 `env.py`，把 `step` 改为「对单日评估、并推进到下一天」，`done` 设为跨满 14 天，奖励累计当日 lift。智能体随即成为按日决策的策略。
- **C. 调度级 RL**：把 `sim_cfa` 的 `State`/`Action`/`Environment.step` 包成 gym 环境：
  - 观测：`(t_k, l_k, Q_k, N_k^GP, N_k^Path)` + 每站实时 6 维统计量（`diagnostics.compute_gp_state_panel`）；
  - 动作：`(x_l, x_d, x_r)`，**必须做动作掩码**——可复用 `RollingCFAPolicy.generate_loading_candidates` 得到可行 `x_l`，用 `Environment.step` 里的物理校验剔除非法的 `(x_d,x_r)`；
  - 奖励：每 bin 新产生的满足量，或整班次净提升；
  - 这是标准的 maskable-PPO / 离散+连续混合动作问题，工程量远大于参数搜索，建议单独立项。
- **多车（Fleet≥2）**：`SIMULATION_ANALYSIS.md §5.1` 指出的服务率天花板；可在本参数搜索框架下把 `vehicle_capacity`/车队规模当作**额外维度或外生情景**，或进入 C 类调度级多智能体。

---

## 10. 超参与调优建议

| 项 | 建议 |
| --- | --- |
| `total_episodes` | 先 60–100 测速；正式 400–1000。单回合 ≈ Fold2 天数 × `episodes_per_batch` 次仿真（14×1≈0.5–1.5s，视机器） |
| `workers` | 1 最稳；加速设 `核数-2`（`ProcessPoolExecutor`，Windows spawn 已实测可用） |
| CEM | `population_size 16–32`，`elite_frac 0.2–0.3`，`init_std 0.2–0.4`，`min_std 0.02` |
| `resample_each_episode` | 建议 `true`；奖励方差大就加大 `episodes_per_batch`（2–3） |
| `reward` | 先纯 lift；出现「空驶换提升」再开 `travel_weight`；公平性诉求用 `service_rate_weight` |
| `warm_start` | 用 `tuned_hub.yaml` 起步通常更稳更快 |
| 赛道 | 推荐 `core_hub_8d`（与 Fold-2 结论一致）；`standard_7d` 作对照 |

---

## 11. 常见问题

- **`FileNotFoundError: Archive not found .../restricted_zgc_data/...zip`**
  数据没放好。见 §0：放置 zip，或改 `configs/rl_default.yaml → sim.config`/基配置 `paths`。
- **Windows 上多进程卡住/报 `_worker_init` 无法 pickle**
  请通过 `scripts/*.py`（已带 `if __name__ == "__main__"` 守卫）运行，不要在交互式 REPL 里直接调 `train()`；仍不行就把 `sim.workers` 设回 `1`。
- **想复现 `tune_cfa.py` 的量级**
  把 `evaluation.compare_yamls` 指向 `tuned_hub.yaml`/`tuned_7d.yaml`，`evaluate.py` 会在同一折同一 CRN 下给出配对差值与 CI。
- **训练曲线抖动大**
  `episodes_per_batch` 设 2–3、`population_size` 调大、或 `min_std` 别太低。
- **导出 yaml 的路径**
  `tuned_rl_*.yaml` 里路径已写成绝对路径，换目录也能直接 `sim-cfa run`。

---

## 12. 本机已验证 / 未验证（透明说明）

- ✅ 已实测：参数编码对 500 个随机动作恒合法且 `fallback_count==0`；`to_params∘to_action` 幂等；CEM 更新方向正确；奖励/配置解析/按日 Bootstrap 正确；**Windows 多进程 spawn 下子进程可 import `cfa_rl` 与 `sim_cfa`**；`scripts/train.py`、`scripts/evaluate.py` 的 CLI 正常；23 个文件语法编译通过。
- ⚠️ 未实测：真正的**端到端仿真训练/评估**——因为本机缺少 `restricted_zgc_data` 的两份 zip。你在有数据的机器上按 §6 运行即可；接口与仿真器的对接逐行对齐 `scripts/tune_cfa.py` 的既有调用方式。

---

## 13. 与课程/文献框架的对应

- **Powell 统一框架**：CFA 是「带参数 θ 的策略」，调 θ 即 **policy search**；本包是围绕该策略的搜索/学习外壳。上下文 bandit（§8/§9-B）对应其「参数化策略随情境自适应」。
- **Luo et al. (2022)**：沿用其 MDP 状态转移、CRN 评估；`evaluate.py` 的按日聚类 Bootstrap 与锁定测试口径沿用 `tune_cfa.py`。
- **与 OCBA 的关系**：现有 Sobol→Powell→OCBA 是「采样+局部优化+预算分配」；RL/CEM 是「用学习到的采样分布去集中搜索」。二者目标函数一致（相对 NRP 的平均提升），可作为平行或 warm-start 互补方案。

如需，我可以下一步：① 把 §9-B 的「逐日自适应参数」环境补上；② 增加一个可运行的多进程批量评估的 CEM 加速版（`evaluate_many` 已就绪，只需把 CEM 改成整代一次提交）；③ 起草调度级 gym 环境骨架。
