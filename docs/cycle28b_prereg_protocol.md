# evo-lab Cycle 28B 预注册因果实验协议（观测新 20k 结果前锁定）

- **制定时间**：2026-12-12（Colab T4 `20k pilot` 启动前预先锁定）
- **核心研究问题**：**当生物看不见外界时（`blind`），它能否通过自身能量的变化调整行为、改善觅食？开放脚下资源感知（`ortho_only` 等外感）后，这种依赖是否减弱？**

---

## 一、原始文献与对照边界梳理（5 篇可核实一手资料）

1. **Egbert, M. D., Barandiaran, X. E., & Di Paolo, E. A. (2010)**. *A Minimal Model of Metabolism-Based Chemotaxis*. **PLoS Computational Biology**.
   - **最接近的实验**：人工原胞无跨膜受体与信号级联，仅靠内部代谢物浓度直接调控鞭毛运行/翻滚（"选择性停驻"策略），从而在环境资源梯度中聚集。
   - **与 `evo-lab` 的关键差异**：Egbert et al. 直接让内部代谢速率随局部环境化学反应变化并预设两态动力学耦合；而 `evo-lab` 中演化出的是 757 参数固定拓扑 CTRNN，且仅把离散积分后的归一化内能 `e_frac = clip(energy / max_e, 0, 1.5)`（输入索引 `21`）连同速度 `speed`（索引 `22`）、偏置 `1.0`（索引 `23`）和隐态一起喂入网络，能否形成能量趋性需靠无性繁殖选择自发涌现，且还存在热力学代谢闭合与物理惯性阻尼。
   - **可推翻我们判断的证据**：若回放无关供体轨迹（`donor_replay`）与真实能量反馈（`real`）下的单物种累积采食量与绿洲驻留毫无差异，说明 CTRNN 并未形成如 Egbert 原胞那样的内感趋性闭环。

2. **Benhamou, S. (1992)**. *Efficiency of area-concentrated searching behaviour in a continuous patchy environment*. **Journal of Theoretical Biology**, 159(1), 67–81.
   - **最接近的实验**：连续斑块环境中的区域集中搜索（ARS）理论仿真，揭示遇到资源后切换到“高弯折度/低速率（intensive）”、长期未遇资源切回“低弯折度/高速率（extensive）”搜索可提升不均匀环境下的觅食效率。
   - **与 `evo-lab` 的关键差异**：Benhamou 模型中由遭遇事件直接触发内部搜索定时器，而演化 CTRNN 的 `blind` 个体只有“进食导致内能缓慢上升 → `obs[21]` 上升 + 循环隐态积聚 → 推进/转向改变”这一延迟、有噪声的积分链路。在 `oasis_drift_period=2000` 快漂移窄绿洲（`oasis_sharpness=6.0`）下，缓慢内能变化的相位滞后可能无法及时停留在斑块内，反而在**平铺均匀世界（`sharpness=0`）**中靠“节流降温”维持正收益。
   - **可推翻我们判断的证据**：如果 `real` 相比 `donor_replay` 的采食增益在斑块状世界成立、在均匀分布资源世界反而同等成立甚至更强，说明效应主因并非 Benhamou 意义下的空间斑块驻留（ARS），而是纯粹的非空间代谢节流（H2）。

3. **Hills, T., Brockie, P. J., & Maricq, A. V. (2004)**. *Dopamine and Glutamate Control Area-Restricted Search Behavior in Caenorhabditis elegans*. **The Journal of Neuroscience**, 24(5), 1217–1225.
   - **最接近的实验**：线虫离开食物后依赖多巴胺/谷氨酸编码内部食物剥夺状态，调控由高频转向（pirouettes / klinokinesis）向大范围直行搜索的过渡。
   - **与 `evo-lab` 的关键差异**：线虫多巴胺通路在接触/离开食物边缘数秒内快速响应；`evo-lab` 中 `blind` 组无任何外部食物边缘感受器，`obs[21]` 仅随净能量积分缓慢变化，而 `ortho_only` 拥有瞬时 `obs[0]` 脚下资源感受器。
   - **可推翻我们判断的证据**：若开放 `obs[0]` 后对 `obs[21]` 能量回放的敏感度不降反升，说明两种信号并非相互替代，而是乘法/门控协同。

4. **Dorfman, A., Hills, T. T., & Scharf, I. (2022)**. *A guide to area-restricted search: a foundational foraging behaviour*. **Biological Reviews**, 97(6), 2076–2089.
   - **最接近的实验**：综述 ARS 在无外感边缘下依赖最近遭遇记忆与环境异质性条件；均匀环境或超快目标漂移会破坏 ARS 适应价值并使其被开环覆盖/随机游走反超。
   - **与 `evo-lab` 的关键差异**：本系统无外源记忆衰减模块，完全依赖 CTRNN 16 维循环隐态与内能滞后充当“遭遇记忆”。
   - **可推翻我们判断的证据**：在 `drift=1000` 更高速漂移或平铺场中若内能介入优势反转，直接界定内能替代的条件边界。

5. **Beer, R. D. (1995/2003) & Di Paolo, E. A. (2000/2003)**（*Adaptive Behavior / Autonomous Agents* 系列工作，含 *Minimal Cognition* 与 *Homeostatic Adaptation*）。
   - **最接近的实验**：无外部梯度或有限传感下的小规模演化 CTRNN 通过具身物理动力学与稳态调节维持可行性（viability）。
   - **与 `evo-lab` 的关键差异**：本系统不存在网络权重生命周期内稳态可塑性，仅靠权重演化与固定前向动力学。
   - **可推翻我们判断的证据**：如果把记忆清零（`memoryless`）或回放速度通道（`obs[22]`）造成的觅食损失大于回放能量通道（`obs[21]`），说明主要控制律实际上依托物理惯性与循环节律而非内能传感。

---

## 二、预注册唯一主结局指标与样本规范

- **唯一主结局指标（Primary Metric，严禁按实验结果更换）**：
  - **`mean_cum_graze_per_founder`**：固定评估窗口 `W = 500` ticks 内，全部 `N_0` 名初始创始个体（含同一干预分支内产生并仍占用采食统计的后代——注：为避免繁殖把母体能量切分或死亡后把失败者从分母剔除造成幸存者偏误，统一用群体总采食量 `Σ_{t=0}^{W-1} graze_flow(t)` 除以固定初始人数 `N_0` 记作单创始体等效累积总采食量，**死亡后分母 `N_0` 严格不变**）。
- **固定辅助诊断指标（与主指标并列汇报，不替代主判据）**：
  1. `mean_net_energy_gain_per_founder`：窗口末总个体能量与窗口初总个体能量之差 `/ N_0`；
  2. `survival_frac_W`：初始 `N_0` 名个体自身（`agent_id in init_ids`）活到第 `W` 步的比例；
  3. `births_per_founder`：`Σ births / N_0`；
  4. `mean_time_in_rich_oasis`：窗口内活体位于 `carrying_cap > 0.5 * max_cap` 网格的平均占比；
  5. `mean_move_cost_per_founder`：窗口内估算推进速度平方消耗积分 `/ N_0`（拆解节能 vs 增食）；
  6. `open_loop_action_l2_delta`：Level-1 固定真隐态单步扫描 `obs[21] ∈ {0.1..0.9}` 引起的动作均值变化幅度。
- **统计单位与不确定性口径**：同一演化种子（`2201, 2202, 2203`）内部的 `R=8` 组配对空间分叉（共享初始种群抽样与随机流 `rng`）先取种子内均值 `Δ_seed`，跨种子报告逐种子方向、均值及留一区间（`N=3` 探索阶段严格不把 `3×8=24` 局分叉冒充成 24 个独立演化重复）。

---

## 三、四项先验竞争假说、预测、对照与止损规则

| 编号 | 竞争机制 | 对同一演化脑交叉干预的具体方向性预测 | 最小有意义效应（MME） |
|---|---|---|---|
| **H1（空间内感 ARS）** | `blind` 脑利用能量升高信号降低推力或加大转向，从而在高密绿洲内自发滞留 | `blind` 上 `real > donor_replay`（`Δ >= +5%`）且伴随 `mean_time_in_rich_oasis(real) > replay`、`sign_inverted_e < replay`；且同一 `ortho_only` 脑在 2×2 交叉上 `Δ_masked = (real_masked - replay_masked)` **大于** `Δ_visible = (real_visible - replay_visible)`（外感取代内感交互项 `> 0`） | 主指标相对差异 **`>= 5.0%`** 且在 **3/3** 独立演化种子同向（或单种子配对 95% 区间同号且至少 **2/3** 种子 `>= MME`） |
| **H2（自拟反例：非空间代谢节流）** | 能量反馈仅在能量偏低/偏高时改变推进耗能速率，并不依赖资源空间聚类驻留 | 在**均匀资源平铺世界（`oasis_sharpness = 0.0` 且均值持平）**中，`real - donor_replay` 在 `mean_net_energy_gain_per_founder` 或 `mean_cum_graze` 上的差异**不消失且与斑块场同量级**（推翻“空间 ARS”归因） | 平铺场 `|Δ_flat|` 达到斑块场 `|Δ_patchy|` 的 **50% 以上**，即否定纯空间解释 |
| **H3（速度惯性 / 循环节律）** | 真正起作用的是运动速度感官（`obs[22]`）与 CTRNN 循环记忆 `hidden`，能量输入只是无关或微小扰动 | `blind` 上 `|real - donor_replay| < 5%`，而 `|real - speed_replay|` 或 `|real - memoryless|` **大于** `|real - donor_replay|` | 能量干预差异 `< MME` 且存在另一非能量通路差 `>= 5%` |
| **H4（动作-收益脱钩）** | Level-1 开环探针能看到动作明显随 `obs[21]` 改变（`action_l2_delta >= 0.05`），但在闭环物理交互中净采食/净能与繁殖未改善 | Open-loop `action_l2_delta` 显著非零，但闭环 `real vs donor_replay` 在 `mean_cum_graze_per_founder` 上低于 MME 或方向反转 | 开环动作显著（`> 0.05`），闭环主指标差异 `< 5%` |

### 强制合成与对照检验清单
1. **假干预等价对照（Sham Parity）**：`sham` 通过同一 `intervene_obs` 通道原样写回真实 `obs[21]`，硬要求 `sham == real` 逐字段零误差。
2. **合成负对照（Negative Control）**：强制将存活个体的 `w_in[:, 21, :] = 0`（对能量输入权重清零），硬要求闭环与开环均 `real == donor_replay`（差 `< 1e-6`）。
3. **合成正对照（Positive Control）**：人工构造简单两参数具身控制器（`thrust = clip(0.6 - 0.8 * e_frac, 0.05, 0.8)`、`turn = 0.9 * max(0, e_frac - 0.4)`），验证在斑块世界稳定满足 `real > donor_replay > sign_inverted`（`Δ >= 10%`）且在均匀平铺世界空间聚集归零，证明本实验仪器灵敏度足够。
4. **独立供体规范（Donor Replay）**：每个条件-种子另从**独立随机流初始化的同配置供体跑次**预录完整 `W`-tick `e_frac` / `speed` 轨迹池（分布均值/标准差与 `lag-1` 自相关落盘检验，死亡后供体不产生缺失畸变、循环或重采样自同池存活个体，**绝不读取被试未来时刻**），若供体分布偏差 `> 15%` 同步加跑 `constant_mean_e` 与 `delayed_e (lag=20)` 敏感性对比。

### 缺测处理与停止规则
- **物理违规止损**：任一干预分叉 `|rel_energy_residual| >= 1e-4` 或 `invariants_ok == False` 时立刻停止该分支，记入失败账本并检查代码。
- **样本缺池处理**：若某演化终点食草者 `< 4` 名，标为 `insufficient_grazer_pool` 并保留为结果，不回退抽捕食者或事后更换种子。
- **收敛停跑规则**：主交叉实验 + 均匀资源反例 + 一次最强分支复验结束后，若任意两条竞争假说在预设精度下仍无法区分，立即停止追加种子与调参，诚实报告不可辨识边界并据此制定 `28C`（`2301–2305`）最小可辨识验证方案（**严禁提前动用 `2301–2305`**）。
