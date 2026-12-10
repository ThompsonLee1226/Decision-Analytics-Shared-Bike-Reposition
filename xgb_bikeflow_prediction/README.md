# 中关村共享单车 GP、Patch 与 Arc 预测

本项目预测每天 06:30 至 10:30 的半小时需求。GP 是集散点，Patch 是由若干格点组成的服务区，Arc 是有方向的调度弧。GP 和 Patch 各自预测借车量与还车量，Arc 输出分到的净变化。正式模型使用 2026-03-02 至 2026-05-22 的 57 个工作日训练。

## 项目目录（展开到两层）

下图以正式 ZIP 解压后的根目录为准。像 `src/bike_forecast/`、`data/training/` 这样的二级目录，在文末的[逐文件说明](#逐文件说明)中继续展开到具体文件。

```text
xgb_bikeflow_prediction/
├── README.md
├── .gitignore
├── pyproject.toml
├── requirements.txt
├── configs/
│   └── training.yaml
├── data/
│   └── training/
├── docs/
│   └── arcs/
├── models/
│   └── gp_patch.json
├── runs/
│   ├── final_forecast/
│   └── patch_rain_ab/
├── scripts/
│   └── predict.py
├── src/
│   └── bike_forecast/
└── tests/
    └── test_predict.py
```

**直接预测**从 `scripts/predict.py` 和 `models/gp_patch.json` 开始。**重新训练**看 `configs/training.yaml` 和 `data/training/`。**核对预测与分配**看 `runs/final_forecast/`、`runs/patch_rain_ab/` 和 `docs/arcs/`。

## 直接预测

在项目根目录使用 Python 3.10 或更新版本。

```powershell
python -m pip install -r requirements.txt
python scripts/predict.py --date 2026-05-25
```

脚本默认加载 **models/gp_patch.json**。示例日期在模型保存的天气表中。新日期需要按时间顺序传入 8 个降水标记，用 1 表示有降水，0 表示无降水。

```powershell
python scripts/predict.py --date 2026-05-26 --is-raining 0 0 0 0 0 0 0 0 > forecast.json
```

降水标记对应时段开始时最近一个已结束的整小时，按北京时间读取。例如 08:30–09:00 使用 07:00–08:00 的降水。程序使用总降水标记，降雪也计入。若 06:30 一次发布整早预测，后续时段应输入发布当时可取得的天气预报。

| JSON 表 | 每日行数 | 标识和预测字段 |
|---|---:|---|
| gp | 240 | gp_id、date、slot、departure 借车量、arrival 还车量 |
| patch | 2,384 | patch_id、date、slot、departure 借车量、arrival 还车量 |
| arc | 1,224 | arc_id、from_gp、to_gp、date、slot、arrival 有符号净变化 |

slot 从 0 到 7，依次对应 06:30、07:00、07:30、08:00、08:30、09:00、09:30、10:00 开始的半小时。需要每半小时滚动发布时，只需给当前时段填入正确的天气标记，其余位置用 0 占位并只取目标 slot。下面以 08:30 有降水的标记为例。

```powershell
$p = python scripts/predict.py --date 2026-05-26 --is-raining 0 0 0 0 1 0 0 0 | ConvertFrom-Json
$p.gp    | Where-Object { $_.slot -eq 4 }
$p.patch | Where-Object { $_.slot -eq 4 }
$p.arc   | Where-Object { $_.slot -eq 4 }
```

通过 --gp-patch-model 指定本次模型以外的联合模型文件，例如重训输出目录中的 model.json。

## GP 和 Patch 怎样训练

**先聚合实测，再按目标训练。** 格点的实测借还量按成员关系分别汇总到 30 个 GP 和 298 个 Patch，形成 GP 面板和 Patch 面板。每一行对应一个点位、一个工作日、一个半小时，实测零计数保留。57 天共 13,680 条 GP 样本和 135,888 条 Patch 样本，每条各有借、还两个标签。

**均值趋势基线。** 每个点位、每个半小时都有一个训练期均值。GP 借车、GP 还车、Patch 借车、Patch 还车分别用自己的训练期日总量拟合 Poisson 日期趋势。该通道的历史时段均值乘以当天的趋势乘数，就是预测基线。进入树的基线下限为 0.001。

**XGBoost 修正。** 取基线的对数作为 base_margin，树只使用半小时编号和降水标记。GP 的树用 GP 实测借还量训练，Patch 的树用 Patch 实测借还量训练。四个通道分别拟合，每套 150 棵树，深度 2，学习率 0.05，目标函数为 count:poisson。同一模型、同一时段和天气使用相同的乘法修正，点位差异主要由各自的基线反映。

## 从 Patch 预测到 Arc

### 1. 对有向弧计算分配得分

设弧 $a=i\to j$ 从 GP $i$ 指向 GP $j$。同一日期 $d$ 和半小时 $s$ 下，从起点取 GP 的借车预测，从终点取 GP 的还车预测。出弧数 $k_i^{\rm out}$ 和入弧数 $k_j^{\rm in}$ 按完整的 153 条有向弧统计。

$$
r_{a,d,s}=\frac{\widehat D^{\rm GP}_{i,d,s}}{k_i^{\rm out}}
-\frac{\widehat A^{\rm GP}_{j,d,s}}{k_j^{\rm in}},
\qquad q_{a,d,s}=\max(0,r_{a,d,s}).
$$

方向决定起终点及分母。若反向弧存在，就用它自己的起终点独立计算。

### 2. 每个 Patch 内单独归一化

记 $\mathcal E(p)$ 为关联 Patch $p$ 的候选弧集合，$Q_{p,d,s}=\sum_{b\in\mathcal E(p)}q_{b,d,s}$。Patch 只向这些弧分配需求。

$$
w_{p,a,d,s}=
\begin{cases}
q_{a,d,s}/Q_{p,d,s}, & Q_{p,d,s}>0,\\
1/|\mathcal E(p)|, & Q_{p,d,s}=0.
\end{cases}
$$

例如，一个共享 Patch 的三条弧原始得分是 3、7、−3，权重为 30%、70%、0。如果所有得分都非正，则均分。只有一条候选弧的 Patch 总是把全部预测量分给该弧。每个 Patch 有自己的候选集合，同一条弧在不同 Patch 上可以分到不同比例。

### 3. 分别分配借还量，再计算净变化

Patch 借车量和还车量使用同一份权重。对弧 $a$ 关联的所有 Patch 分别求和，最终输出为

$$
\Delta_{a,d,s}=\sum_{p:\,a\in\mathcal E(p)}
w_{p,a,d,s}\bigl(\widehat A_{p,d,s}-\widehat D_{p,d,s}\bigr).
$$

CSV 中 Arc 的 arrival 就是这个净变化。只对**分配得分**取非负值，净变化保留原符号。正值表示服务区域预测净增，负值表示预测净流出。无 Patch 的 A0046 输出零。GP 预测决定比例，Patch 预测决定被分配的数量，因此守恒约束作用于 Patch 与 Arc 之间。实际可收库存还取决于初始车数、之前的累计净变化、已执行调度和保留量。

## Arc 结果检查

以下使用正式模型对 **57 个训练工作日**生成的 69,768 条 Arc 半小时预测。单位为辆的期望变化量。

| 检查项 | 结果 |
|---|---|
| 正值 / 零 / 负值 | 29,714 / 10,823 / 29,231 |
| 净变化绝对值的 95% / 99% 分位 | 2.06 / 5.26 |
| 绝对值达到 10 | 97 条，占约 0.14%，全部为净流出 |
| 最大净增 | +9.924，A0152（GP30 → GP11），2026-05-21 09:00–09:30 |
| 最大净流出 | −12.137，A0008（GP01 → GP24），2026-05-21 09:30–10:00 |

最大正值来自独享 Patch P0295，约 9.92 辆净增全部分给 A0152。最负值主要来自 P0097，该 Patch 贡献了约 −11.16 辆；A0008 获得了它约 56.9% 的需求。已检查全部 456 个半小时，借车总量和还车总量分别守恒，最大净量守恒误差约 $7.1\times10^{-15}$。

当前规则的明显限制是**共享 Patch 的分配可能集中**。在 113,088 个共享 Patch 时段组中，24,721 组因所有得分非正而均分，20,856 组由一条弧独占。得分跨过零时，分配可能从均分切换为集中。现有数据能核查 Patch 计数和分配守恒，逐条 Arc 还缺少独立的实测分配标签。上述极值可追溯到 Patch 贡献，实际是否有相应库存仍需与调度时的观测核对。

## 回测和复现

训练和回测读取 configs/training.yaml。三个时间折分别用 15、29、43 个工作日训练，每折向后验证 14 个工作日。Patch 的天气树与同折带 0.001 下限的均值趋势基线相比，42 个样本外工作日的 Poisson deviance 从 0.48473 降至 0.48408（借车），从 0.50633 降至 0.50506（还车）。去掉 5 月 22 日暴雨日后，两个通道均略高于基线。回测使用归档天气，评估提前发布的预测应使用当时已经发布的天气预报。

```powershell
python -m pip install -e .
python -m bike_forecast.cli build --config configs/training.yaml
python -m bike_forecast.train_gp_patch --config configs/training.yaml --patch-rain --out runs/final_forecast_reproduction
python scripts/predict.py --date 2026-05-25 --gp-patch-model runs/final_forecast_reproduction/model.json
```

--patch-rain 复现正式交付的 GP 与 Patch 天气树，--out 需指定新目录。正式包的模型在 models/gp_patch.json，回测指标和用全量模型生成的训练期预测表在 runs/final_forecast/。代码验收可执行 python -m pip install -e ".[test]" 后运行 python -B -m pytest -q -p no:cacheprovider。

## 逐文件说明

以下覆盖正式 ZIP 的 **32 个文件**。工作区中的历史实验目录可另行查阅。

### 根目录与配置 · 5 个文件

| 文件 | 内容和作用 |
|---|---|
| `README.md` | 项目入口。说明预测输入和输出、GP 与 Patch 的训练过程、Patch 到 Arc 的分配公式、结果核验、重训命令及完整文件清单。 |
| `.gitignore` | Git 忽略规则。排除 `data/`、`runs/`、本地分析文档、`forecast.json` 和 Python 缓存。完整 ZIP 由打包流程单独收录所需数据和结果。 |
| `pyproject.toml` | Python 项目的安装配置。要求 Python 3.10 或更新版本，声明 NumPy、pandas、XGBoost 3.1.1、PyYAML 和可选的 pytest。也告诉安装程序在 `src/` 下查找包。 |
| `requirements.txt` | 依赖安装入口。文件里的 `-e .` 表示以可编辑模式安装本项目，实际依赖列表由 `pyproject.toml` 提供。命令应在项目根目录运行。 |
| `configs/training.yaml` | 指定训练日期范围和四份数据的文件路径，路径相对于本配置文件解析。修改数据位置或训练窗口时从这里配置；直接加载已保存模型预测时无需读取该配置。 |

### 预测入口与联合模型 · 2 个文件

| 文件 | 内容和作用 |
|---|---|
| `scripts/predict.py` | 日常预测入口。读取日期和可选的 8 个降水标记，默认加载 `models/gp_patch.json`，把三张预测表输出为 JSON。用 `--gp-patch-model` 可以指定重训生成的联合模型。 |
| `models/gp_patch.json` | 正式模型状态。`gp` 和 `patch` 各含借车、还车两套树，以及对应点位时段均值和趋势参数；`arcs` 保存有向弧端点，`links` 保存 Patch–Arc 关系，`rain` 保存可复用的历史降水标记，并记录训练天数和截止日。每次预测时，脚本读取这些状态，再现场计算当时段的权重并汇总 Arc，不依赖旧权重明细表。 |

### 模型源码 · 10 个文件

| 文件 | 内容和作用 |
|---|---|
| `src/bike_forecast/__init__.py` | Python 包入口，声明包版本 `0.2.0`。 |
| `src/bike_forecast/bundle_20261117.py` | 输入适配层。读取稀疏格点计数、GP 成员格和 Arc–Patch 映射，转换日期与时段编号，并把 GP 成员格的借还计数汇总成训练面板。 |
| `src/bike_forecast/calendar.py` | 定义 06:30–10:30 的 8 个半小时时段、工作日口径和时间换算。训练、预测和天气对齐使用同一套编号。 |
| `src/bike_forecast/cli.py` | 读取 YAML，定位训练输入并整理为训练所需的数据结构。`build` 子命令加载输入、构建 GP 面板并打印日期、点位和弧的规模。 |
| `src/bike_forecast/features.py` | 时间趋势和降水特征。拟合带斜率正则的 Poisson 日期趋势，把小时降水映射到半小时，并将均值趋势基线的对数交给 XGBoost 的 `base_margin`。 |
| `src/bike_forecast/gp_patch.py` | 联合模型实现。拟合天气树、保存和恢复模型状态，按日期分别预测 GP 与 Patch。最后调用 Arc 分配函数，把两类预测组合成三张结果表。 |
| `src/bike_forecast/metrics.py` | 回测计分。计算逐行 Poisson deviance、平均绝对误差和总量校准比等统计量。 |
| `src/bike_forecast/patch_arc.py` | 路网映射校验与 Arc 分配。统计有向入弧数和出弧数，按端点 GP 预测算得分，在每个 Patch 内归一化，按同一权重分配借还量并汇总成带符号的 Arc 净变化。 |
| `src/bike_forecast/train_gp.py` | GP 训练及三折时间划分。定义正式模型复用的 XGBoost 参数、固定训练与验证日的切分方式，并用 GP 实际借还量分别训练两套树。 |
| `src/bike_forecast/train_gp_patch.py` | 联合重训入口。先构造 GP 和 Patch 实测面板，再做三折回测，随后用全量日期拟合模型。`--patch-rain` 复现正式的天气树方案，并导出模型、指标和三张预测 CSV，导出前核对 Arc 分配守恒。 |

### 训练数据 · 4 个文件

这四份文件由 `configs/training.yaml` 引用。解压后保持它们在 `data/training/` 下，就可以按上文命令重新训练。

| 文件 | 关键内容和作用 |
|---|---|
| `data/training/cell_slot_counts_sparse.csv.gz` | 159,508 条稀疏格点计数，含 `geohash8`、`slot_start`、`date`、`departures` 和 `arrivals`。它是 GP 和 Patch 借还训练标签的共同来源。构造训练面板时，未出现的格点时段按零计入。 |
| `data/training/gp_membership.csv` | 883 条 GP 成员格记录。用 `GP名称` 与 `网格Geohash8` 建立集散点与格点的对应关系，也保留了坐标、成员格角色等原始字段。训练时按成员关系把格点计数加总到 GP。 |
| `data/training/arc_patch.zip` | Arc 路网原始表，共 9 份 CSV。正式流程使用其中的 01 有向弧表、02 Patch 成员格表和 03 弧–Patch 对应表，分别确定弧的方向、Patch 覆盖的格点以及每个 Patch 可分给哪些弧。保留原 ZIP 可直接由代码读取。 |
| `data/training/weather_hourly.csv` | 2,064 条北京时间逐小时天气记录。包括降水、降雨、温度等列。正式树只把 `precipitation` 转为 0/1 降水标记，再与各半小时的开始时间对齐。 |

### 正式预测与回测指标 · 4 个文件

三份预测 CSV 是**全量训练后的模型在 57 个训练工作日的预测**。用于评价预测误差时看 `metrics.csv` 里的样本外验证折。

| 文件 | 内容和读法 |
|---|---|
| `runs/final_forecast/gp_predictions.csv` | 13,680 行，同一行用 `gp_id`、`date`、`slot` 标识一个 GP 半小时。`departure` 和 `arrival` 分别是借车与还车预测。每个完整早高峰有 240 行、480 个预测数值。 |
| `runs/final_forecast/patch_predictions.csv` | 135,888 行，同一行记录一个 `patch_id` 在指定日期和半小时的借还预测。每天 2,384 行。两列分别是进入 Arc 分配前的 Patch 借车量和还车量。 |
| `runs/final_forecast/arc_predictions.csv` | 69,768 行，每天 1,224 行。`arc_id`、`from_gp`、`to_gp` 标识有向弧，`arrival` 是分配后还车量减借车量。通过 `date` 和 `slot` 可取出某一时段全部 153 条弧。 |
| `runs/final_forecast/metrics.csv` | 记录训练折、三折样本外预测、逐点对照和剔除暴雨日等统计。可用 `panel`、`channel`、`model`、`scope` 筛选，再比较 Poisson deviance、MAE、校准比和时段总量误差。Patch 部分同时包含均值趋势基线和正式天气树。 |

### 当前模型的回测图 · 3 个文件

| 文件 | 画的是什么 |
|---|---|
| `runs/patch_rain_ab/gp_patch_oof_daily.png` | 42 个验证工作日的日总量。每一天汇总 8 个半小时，分别看 GP 借车、GP 还车、Patch 借车、Patch 还车的实测和预测。Patch 同时展示均值趋势基线。 |
| `runs/patch_rain_ab/gp_patch_oof_half_hour.png` | 4 月 14 日典型无降水日与 5 月 22 日暴雨日的半小时曲线。同一通道在两天用相同的纵轴，便于比较峰值时段和降雨日的幅度偏差。 |
| `runs/patch_rain_ab/gp_patch_oof_single_points.png` | 单个 GP15 和 Patch P0032 的 42 天对照。这两个点按实测需求量接近同类中位数选取。左列展示逐日总量，右列展示平均半小时分布。 |

### 公式文档和测试 · 4 个文件

| 文件 | 内容和作用 |
|---|---|
| `docs/arcs/README.md` | Arc 方法索引。指向正式模型、重训入口、结果 CSV 和分配公式文档。 |
| `docs/arcs/arc_forecast_allocation.tex` | Arc 分配说明的可编辑 LaTeX 源文件，包含训练标签、方向得分、Patch 权重、净量与借还守恒公式，并附共享 Patch 算例。可用 XeLaTeX 重新编译。 |
| `docs/arcs/arc_forecast_allocation.pdf` | 与 TeX 对应的阅读版，适合直接查看公式、数值算例、极值和守恒检查。 |
| `tests/test_predict.py` | 正式包的 5 个验收用例。检查保存模型是否能直接预测、天气标记校验、模型中的 Patch 映射缺失、趋势参数缺失，以及正得分分配、全零均分和带符号净量。 |
