# evo-lab 自主研究进度台账（结题归档）

- **当前状态**：**Phase 1–5 全部完成（等待独立红队终审）**
- **研究主问**：当生物看不见外界时，它能否通过自身能量的变化调整行为、改善觅食？开放脚下资源感知后，这种依赖是否减弱？
- **最终科学裁决**：**修改机制（Modify Mechanism）** — 停止按现有参数直接将 H1 推向 `[2301..2305]` 确认；主机制已定位为“偏置 + 16 维递归隐态维持的低速巡航吸引子 + H4 开环闭环脱钩”（详述见 [docs/c28_executive_report.md](c28_executive_report.md)）。

## 不可变约束与实测资源账单

| 项目 | 锁定约定 / 实测累计 |
|---|---|
| 主对比与种子 | 9 处理、6 预设主比较、探索种子 `[2201, 2202, 2203]`；保留确认种子 **`[2301..2305]` 全程未动用、未查看** |
| 禁区遵守 | 未跑 `full`、未跑次要网格、未解冻 `Arc B`、Pilot 后零额外 GPU 运行 |
| T4 GPU 步数上限与实耗 | 上限 `758,000` 步；实际 **`668,000` 步**（`2,000` 确定性探针 + `540,000` 训练 + `108,000` 主对抗 + `18,000` 无克隆对抗），墙钟 **`2066.6s`**（`0.57` GPUh） |
| 累计本地 CPU 耗费 | 限额 `8.0` CPUh；实际累计 ~**`2.78` CPUh**（`Phase 1–2 ~0.17h` + 28B 回归与诊断 `0.20h` + `run_cycle28b.py 2.22h` + `run_c28b_phase5_followup.py 0.07h` + 全量回归与复算 ~`0.12h`） |
| 外部产物包位置（仓库外兄弟目录） | `c28a_v3_pilot/`（27/27 终态包已验签）、`c28b_results/`（28B 与 Phase-5 追踪 JSON）、`c28_research_package/`（3 张成果图 + `manifest_sha256.json`） |

## 阶段完成清单

- [x] **Phase 1（v3 工程加固）**：`42 passed`，冷/热/部分缓存一致。
- [x] **Phase 2（文献核验与 28B 预注册协议）**：[docs/cycle28b_prereg_protocol.md](cycle28b_prereg_protocol.md)（上 T4 前先锁）。
- [x] **Phase 3（单次 T4 确定性 + `20k pilot`）**：`DETERMINISM_OK = True`，`invariants_ok = True`，`18/18` 主对完整。
- [x] **Phase 4（Cycle 28B 同脑因果干预）**：修复 `mode_id == 0` 掩码跳步漏洞并新增 28B 回归测试（`3 passed`）；完成 Level-1、`blind` 8 臂、`ortho_only`/`full_normalized` 2×2、正/负合成对照。
- [x] **Phase 5（反向验证、机制追踪、成果包与 5 分钟总报告）**：完成全平铺反例（3/3 符号反转）、`drift=1000`、`constant_all_sensory_freeze`（`218.82 ≈ real 219.46`）、50k 中性门漂移对照、`scripts/reproduce_c28_findings.py` 单命令复算脚本与 3 张图表、以及 [docs/c28_executive_report.md](c28_executive_report.md)。

## 失败与异常摘要

- Phase 1/4 前期捕获并修复 `mode_id == 0` 掩码跳过漏洞、CPU 重算校准导致的指纹漂移及 `max_agents=512` 接近饱和边界（扩至 `640` 后全程 `0` 次饱和与物理违规）。
- `ars_positive` 合成正对照在 `W=500` 斑块场受繁殖能量分割与随机供体刺激影响未能稳定跨过 `real - replay >= +10%`（实测 `-10.85%`），已如实列为首页三大反证之一并写入修改机制理由。
