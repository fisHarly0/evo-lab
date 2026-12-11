# `evo-lab` 研究探索日志（现象驱动 · 证伪优先 · 全程透明）

> **说明**：本日志按真实研究时间线追加，绝不事后修改或美化早期判断。每轮仅依据已有实验证据推进下一轮问题，如假说被证伪，如实记录负结果并转向。

---

## Cycle 1：对现有 12 次 Colab v2 实验数据的定量尸检（Clade 瓶颈、时间动态与物种内/间结构）

- **时间**：2026-12-11
- **代码版本**：`5e5efaa`（未改模拟内核）
- **计算环境**：Local CPU（分析 `runs/colab_v2_summary` 12 次 50k-tick 历史日志 + `runs/colab_exp1a_s102/checkpoint_final.npz`）

### 【原始现象与困惑】
此前 12 次 Colab T4 50,000-tick 实验已留下三个直观异常：
1. **线性权衡仍 3/3 分化**：`exp1a_linear`（`gamma=1.0`）不仅没有保持单峰多面手，反而 `3/3` 分化出 `pred=32.5%`, `D=11.89±0.97`。
2. **色盲组体色离散度更高**：`exp1c_hue_blind` 在第 50,000 tick 的 `hue_diversity = 0.784±0.101`，远高于有视觉的 `exp1a`（`0.233±0.056`），但 `hue_blind` 组依然存在 `hue_alpha_corr = 0.406±0.039`。
3. **演化物种进食更差与无感官仍发信号**：`exp1a` 的 `forage_evo = 12.90` 显著低于 `forage_gen0 = 36.1`（混入了大量不吃草的捕食者），且 `exp1b_null`（剥夺化学感官）仍维持 `emit_c1=0.080, emit_c2=0.116`。

### 【假说与竞争解释】
- **假说 H1（针对体色与谱系）**：`exp1c_hue_blind` 组的高 `hue_diversity` 源于保留了更多共存谱系（`active_clades` 更多）或更高的世代更替率（更多突变累积）；有视觉组的 `hue_alpha_corr` 来自对体色的生态选择。
- **竞争解释 H0（伪影/随机漂变）**：
  1. 体色 `hue` 只是高周转率（~300 世代、`mutation_std_hue=0.04`）下在圆环 `[0, 1)` 上的随机游走；单点 `t=50000` 与 `N=3` 把瞬时波动放大了，`hue_alpha_corr` 也可能完全来自单/双谱系瓶颈搭便车。
  2. `exp1a_linear` 分化比 `exp1a` 更容易，可能因为没有 `gamma=1.8` 的中间生态位惩罚壁垒，反而更早突破食肉阈值。

### 【最小证伪实验】
在修改任何物理代码前，先用 `evo_lab/analysis/diagnostics.py` 对现有 12 个运行目录的全程 `metrics.jsonl` 与 `exp1a_s102` 终态 checkpoint 做尸检：
1. 统计每个运行的物种分化起始 tick（`speciation_onset_tick`：连续 5 个采样间隔 `ashmans_d > 2.0` 的首个 tick）、单一祖先谱系锁死时间（`single_clade_tick`）、累积出生数与周转率 `gen_turnover = cum_births / mean_pop`。
2. 检验跨 12 个运行 `tail_hue_div`（最后 5,000 ticks 均值）与 `clade_entropy / active_clades / gen_turnover / mean_age` 的相关系数。
3. 检验 `exp1a_s102` 终态 212 个存活个体的 `clade_id`、物种内 vs 物种间 `hue` 分布。

### 【原始数据】
1. **物种分化起始时间与谱系瓶颈（与直觉相反！）**：
   - `exp1a` (`gamma=1.8`):
     - s101: `speciation_onset = 14600`, `single_clade_tick = 4600`, `final_clades = 1`
     - s102: `speciation_onset = 12600`, `single_clade_tick = 7400`, `final_clades = 1`
     - s103: `speciation_onset = 6400`, `single_clades = None`, `final_clades = 2` (`entropy = 0.5894`)
   - `exp1a_linear` (`gamma=1.0`)：**分化反而早了约 8–10 倍！**
     - s101: `speciation_onset = 600`, `final_clades = 2` (`entropy = 0.6438`)
     - s102: `speciation_onset = 1400`, `final_clades = 2` (`entropy = 0.6534`)
     - s103: `speciation_onset = 1400`, `final_clades = 2` (`entropy = 0.6038`)
   - `exp1b_null`: `speciation_onset = [5800, 3600, 2000]`, `final_clades = [1, 2, 2]`
   - `exp1c_hue_blind`: `speciation_onset = [7800, 7600, 8400]`, `single_clade_tick = [4400, 4400, 4600]`, **3/3 全部 `final_clades = 1`！**

2. **`exp1a_s102` 终态（tick=50000, pop=212）物种拆分**：
   - **全部 138 只食草者与 74 只捕食者均来自同一个创世谱系 `clade_id = 83`！**（同谱系内部在 `t ≈ 12600` 发生自适应辐射分叉，先完成谱系清除、后分出两大物种）。
   - 食草者（`n=138`）：`size = 1.2048 ± 0.0088`（死死钉在 `size_min=1.2` 下界），`alpha = 0.0311 ± 0.0454`，`repro = 0.3556 ± 0.0530`，`mean_age = 59.38`，`hue_circ_mean = 0.1719`, `hue_circ_div = 0.1813` (`min=0.0043, max=0.9679`)。
   - 捕食者（`n=74`）：`size = 2.1285 ± 0.1408`，`alpha = 0.9724 ± 0.0294`，`repro = 0.6271 ± 0.0289`（贴近 `0.65` 上界），`mean_age = 149.34`（寿命是食草者的 2.5 倍），`hue_circ_mean = 0.3350`, `hue_circ_div = 0.2577` (`min=0.0969, max=0.6041`)。
   - **中间生态位个体（`0.25 <= alpha <= 0.65`）：`n = 0`（完全空心）。**

3. **体色离散度的谱系假说检验（被证伪）与时间序列真相**：
   - 跨 12 runs 相关性：`tail_hue_div` 与 `tail_clade_entropy` 的 Pearson `r = -0.2547 (p=0.424)`；与 `final_active_clades` `r = -0.2626 (p=0.410)`；与 `gen_turnover` `r = 0.1685 (p=0.601)`；与 `tail_mean_age` `r = -0.2220 (p=0.488)`。
   - 各组 `tail_hue_div`（最后 5,000 ticks 均值）vs `final_hue_div`（第 50,000 tick 单点）与时间轨迹：
     - `exp1a`: `tail = [0.272, 0.304, 0.195]` (均值 `0.257`)，但运行中曾多次飙升到 `max_hue_div = [0.975, 0.968, 0.388]`（如 `s101` 在 40k 时高达 `0.761`，50k 跌回 `0.243`）。
     - `exp1a_linear`: `tail = [0.246, 0.622, 0.339]`（其中 `s102` 终态 `hue_div=0.691` 也很高！）。
     - `exp1b_null`: `tail = [0.269, 0.495, 0.263]`（`max = [0.930, 0.949, 0.514]`）。
     - `exp1c_hue_blind`: `tail = [0.748, 0.478, 0.647]` (均值 `0.624`)，在 `s102` 也曾跌回 `0.348`（40k）。
   - 同时发现，`exp1a` 的 `mean_pop` 早期更高（`s101: 467.7`, `s102: 402.3` vs `exp1a_linear: 199.3, 198.7`），因为 `gamma=1.8` 让系统卡在纯食草态更久（前 ~10k ticks 无强捕食压制，直到 ~12.6k–14.6k 捕食者突破后种群腰斩）。

### 【判决与转向】
- **假说 H1（色盲高离散来自更多残存谱系/周转率）被证伪**：`exp1c_hue_blind` 3/3 全部单谱系化（`clades=1`），周转率也不更高。
- **竞争解释 H0 暴露出关键疑点**：单 run 内 `hue_div` 会在 `0.2` 到 `0.9` 间剧烈漫游，而 `exp1a_linear_s102`（有视觉）终态也有 `0.691`，说明没有运行内配对中性基因对照之前，绝不能断定 `0.23 vs 0.78` 是稳定视觉收敛还是 `N=3` + 圆环随机游走的方差效应。
- **意外新发现 1**：`exp1a_linear`（`gamma=1.0`）不仅不是分化变弱，反而比 `exp1a`（`gamma=1.8`）**早 8–10 倍发生分化**（600–1400 ticks）。几何上这是因为 `gamma=1.8` 对低 `alpha` 突变施加了超线性效率损失壁垒，而 `gamma=1.0` + 致死肉量收益/体型倍率可能直接制造了正反馈。需要把 `gamma < 1.0`（严格凹性/通才优势）和致死肉量/体型倍率拆开验证。
- **转向 Cycle 2**：先不急着上 Colab，继续对本地已有 `exp1a_s102` checkpoint 做“大脑 vs 身体”和“视觉/化学因果探针”的反事实解剖：**这群演化了 50,000 ticks（~350 世代）的神经大脑到底学会了什么真实策略，还是大部分行为只是 Gen-0 随机权重水平？**

---

## Cycle 2：大脑 vs 身体基因解剖、CIC 零点校准与视觉/觅食反事实探针（`exp1a_s102`）

- **时间**：2026-12-11
- **代码版本**：`5e5efaa`（本地诊断脚本 `evo_lab/analysis/diagnostics.py`）
- **计算环境**：Local CPU（对 `runs/colab_exp1a_s102/checkpoint_final.npz` 与 `init_world` Gen-0 对照）

### 【原始现象与困惑】
1. Cycle 1 发现 `exp1a_s102` 虽有高度生态分工（138 只极小食草者 `size=1.205, alpha=0.031`；74 只大型捕食者 `size=2.129, alpha=0.972`），但旧 `arena_compare.json` 混杂了两个物种在共享食物岛上竞争。
2. 各组 `cic_l2` 高达 `0.3~1.0` 且 `exp1b_null` 仍持续发射化学物质。如果一个未受任何训练的 Gen-0 随机 CTRNN 本身就因为随机连接权重有高 Jacobian 灵敏度，那么高 `cic_l2` 可能有一半是测量基线噪声。

### 【假说与竞争解释】
- **假说 H2（真实神经适应）**：50,000 ticks 演化后的大脑在独立单智能体觅食中能显式趋化食物梯度（转向高 `R`），捕食者会识别小型目标或食草者体色进行追猎、食草者会躲避大型目标或捕食者体色。
- **竞争解释 H0（“身体为主 + 机械反射 + 瓶颈搭便车”）**：
  1. 觅食/生存改进主要靠 **身体基因**（`size -> 1.2` 降低基础代谢、极化 `alpha`、`repro_share`）和 **极简动作偏置**（如捕食者“永远全速向前并永远张嘴咬”、食草者“永远不咬省掉咬合代价”），神经网络对环境的条件反射极弱；
  2. Gen-0 随机权重本身就有不可忽视的 `cic_l2`；
  3. 同一 Clade 83 单谱系瓶颈可能导致整个种群共享某个中性偶然的权重符号。

### 【最小证伪实验】
在 `exp1a_s102` checkpoint（n=212）上运行三组隔离反事实测试（对比 `init_world(seed=102)` 的 Gen-0 随机大脑）：
1. **CIC 基线校准 (`evaluate_cic_vs_gen0`)**：分别测 `gen0_random`、`evolved_all`、`evolved_grazers`、`evolved_predators` 的 `cic_l2` 与有符号趋化偏置 `chemotaxis_bias`（`+` 为朝羽流转向）。
2. **大脑 × 身体 2×2 隔离替换实验 (`evaluate_brain_body_foraging`, steps=200, n=40/组, 每只个体独占一个食物岛消除拥挤)**：比较 `grazer_brain__grazer_body`、`gen0_brain__grazer_body`、`grazer_brain__std_body(2.0,0.05)`、`gen0_brain__std_body` 以及跨物种的 `predator_brain__grazer_body`。
3. **控制变量视觉/食物梯度策略探针 (`evaluate_visual_counterfactuals`, 5 ticks 预热 + 10 ticks 测量)**：
   - 空虚环境基线动作 `(thrust, turn_abs, bite, emit_c1, emit_c2)`；
   - 食物梯度 `R_left=0.8 vs R_right=0.1` 的转向偏置 `food_gradient_turn_bias`；
   - 固定体色下换邻居体型 `rel_sz ∈ {-0.25, 0.0, +0.25}`；
   - 固定体型下换邻居体色 `own_hue / opposite_hue / grazer_hue(0.172) / predator_hue(0.335)`。

### 【原始数据】
1. **CIC 零点校准 (`evaluate_cic_vs_gen0`)**：
   - `gen0_random` (n=128): `cic_l2_c1 = 0.2881`, `cic_l2_c2 = 0.2891`, `bias_c1 = +0.0004 (p=0.208)`, `bias_c2 = +0.0007 (p=0.047)`。**证实未训练随机网络自带 ~0.29 的无方向 `cic_l2` 噪声底！**
   - `evolved_grazers` (n=128): `cic_l2 = (0.5377, 0.6907)`, `bias = (+0.0021, +0.0262)` (`p=2.0e-13, 9.2e-18`)。
   - `evolved_predators` (n=74): `cic_l2 = (0.4702, 0.3298)`, `bias = (+0.0177, +0.0113)` (`p=9.2e-14, 1.0e-18`)。
   - 疑点：偏置幅度虽然统计学显著，但极微弱（`0.002~0.026` vs 转向范围 `[-1, 1]`），且 `exp1a_s102` 终态均值 `emit_c1=0.008, emit_c2=0.010` 几乎不分泌信息素。

2. **大脑 × 身体 隔离觅食 (`evaluate_brain_body_foraging`, 200 ticks, n=40)**：
   - `grazer_brain__grazer_body`: `food_eaten = 45.35±35.28`, `net_energy = +30.29`, `time_in_island = 0.094`, `thrust = 0.405`, `speed = 2.040`
   - `gen0_brain__grazer_body`: `food_eaten = 27.58±30.09` (`p=0.019`), `net_energy = +12.08`, `time_in_island = 0.138` (`p=0.415`), `thrust = 0.514`, `speed = 1.718`
   - `grazer_brain__std_body`: `food_eaten = 58.16±44.20`, `net_energy = +31.42`, `time_in_island = 0.044`, `thrust = 0.374`, `speed = 1.253`
   - `gen0_brain__std_body`: `food_eaten = 45.42±38.82` (`p=0.180`), `net_energy = +15.87`, `time_in_island = 0.099` (`p=0.101`), `thrust = 0.513`, `speed = 1.518`
   - `predator_brain__grazer_body`: `food_eaten = 54.18±12.68`, `net_energy = +30.36`, `time_in_island = 0.076`, `thrust = 0.902`, `speed = 3.176`（甚至比食草者大脑吃得更多更稳，纯粹因为推力满格 `0.902` 扫图面积大！）

3. **控制变量视觉与策略探针 (`evaluate_visual_counterfactuals`)**：
   - **食草者 (`n=128`)**：
     - 空虚基线：`thrust=0.335, turn_abs=0.313, bite=0.00000 (frac>0.1 = 0.0%), emit_c1=0.0419, emit_c2=0.0007`。
     - **食物梯度转向偏置：`food_gradient_turn_bias = -0.00313 (p=0.476)` —— 零食物趋化！**
     - **体型敏感度 (`size_probe`)：对 `-0.25 / 0.0 / +0.25` 的 `turn_bias` 为 `-0.0051 / -0.0074 / -0.0083` (`p = 0.37~0.62`) —— 完全无视邻居体型！**
     - **体色敏感度 (`hue_probe`, 极强异常！)**：
       - `own_hue`: `turn_bias = -0.00735`（几乎无偏置）
       - `opposite_hue`: `turn_bias = -0.19162`（`diff = -0.18427, p = 9.15e-18` —— 强烈背向异色个体转向！）
       - `grazer_hue (0.172)` vs `predator_hue (0.335)`: `turn_bias = -0.03364` vs `-0.09498`（`diff = +0.06134, p = 5.70e-6`）。
   - **捕食者 (`n=74`)**：
     - 空虚基线：`thrust=0.886, turn_abs=0.314, bite=0.98373 (100% 个体空咬!), emit_c1=0.0, emit_c2=0.0`。**捕食者是一个空世界里也 100% 全速满咬的“盲咬机器人”**（原因：`bite_cost=0.015` 远低于单次猎杀收益 `~11.2`）。
     - **食物梯度转向：`food_gradient_turn_bias = -0.28062 (p = 9.5e-75)`！捕食者居然强烈背离高 `R` 区域转向！（待查原因）**
     - **体型敏感度（方向反直觉！）**：面对小体型(`-0.25`) `turn_bias = -0.0405 (p=1.7e-8)`，面对大体型(`+0.25`) `turn_bias = +0.0630 (p=1.3e-16)`。
     - **体色敏感度**：面对 `opposite_hue` 比 `own_hue` 的 `bite +0.0469 (p=4.1e-12)`, `turn_bias +0.0396 (p=1.9e-4)`；面对 `grazer_hue` 比 `predator_hue` 的 `bite +0.0210 (p=2.6e-12)`，但 `turn_bias -0.0247 (p=5.8e-6)`。
   - **Gen-0 对照 (`n=128`)**：空虚基线 `thrust=0.484, bite=0.168 (38.3%>0.1), emit=(0.176, 0.174)`；食物梯度 `0.0055 (p=0.548)`；体型 `p=0.82~0.99`；体色 `opposite_minus_own turn_bias = +0.0021 (p=0.927)`。

### 【判决与转向】
1. **强烈拆穿了多个“伪涌现”成分**：
   - 旧 `cic_l2` 有一大半（`~0.29`）是未经演化的随机 CTRNN 基线噪声；
   - 捕食者在空虚世界 100% 满咬（`0.984`），不是“看见猎物才下口”，而是无条件咬合常数输出 + 极小体色/体型微调（`±0.02~0.06`）；
   - 食草者并没有学会主动趋化食物（`food_gradient_turn_bias = -0.003, p=0.476`），在食物岛呆的时间反而比 Gen-0 短，它胜过 Gen-0 主要靠**静默化节能**（`bite -> 0`, `emit -> 0`, `thrust 0.48 -> 0.34`）加 `size -> 1.2` 身体基因。
2. **但也发现了两个真实、值得深挖的神经行为信号（亟待多随机种子检验是否是单 Clade 83 偶然瓶颈！）**：
   - **异常 A**：`exp1a_s102` 的 128 只食草者在体色探针中表现出极强（`-0.184, p=9.2e-18`）且高度一致的“背向异色转向”，而完全无视体型与食物；
   - **异常 B**：`exp1a_s102` 的 74 只捕食者表现出 `-0.281 (p=9.5e-75)` 的“背离高资源梯度转向”与反直觉的大小体型转向符号。
   - 如果这只是 Clade 83 单谱系瓶颈带来的“全员同祖先偶然权重偏置”，那么在更多随机种子中应该正负各半；如果是真正稳定的自适应策略，多随机种子中会复现同一方向（`Cycle 4`、`Cycle 5` 直接检验）。
3. **转向 Step 3 & Cycle 3**：先按计划升级基础设施（新增运行内严格不可感知的 `neutral_tag` 中性对照组、`freeze_size`、`freeze_brain`、`bite_size_exp`、`hue_same_scale`、`hue_abs_scale` 及 `--override` / `--no-frames`），全部本地测试通过后 push 上 Colab T4，用因子拆解回答 **Mystery 1：为什么 `gamma=1.0` 依然 3/3 更早分化，且如果冻结大脑（仅身体演化）还能不能分化？**

