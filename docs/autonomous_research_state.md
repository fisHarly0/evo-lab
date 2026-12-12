# evo-lab 自主研究进度台账

- **当前阶段**：Phase 3 启动（Colab T4 同环境确定性探针 + 唯一一次 20k `pilot`）
- **基线提交**：Phase 1+2 清理完成提交（见下方 `git log -1`；原交接 `a1a9b78`）
- **研究主问**：当生物看不见外界时，它能否通过自身能量的变化调整行为、改善觅食？开放脚下资源感知后，这种依赖是否减弱？

## 不可变约束与预算台账

| 项目 | 锁定约定 / 当前累计 |
|---|---|
| 主对比与种子 | 9 处理、6 预设主比较、探索种子 `[2201, 2202, 2203]`；保留确认种子 **`[2301..2305]` 严禁动用/偷看** |
| 禁区 | 不跑 `full`、不跑次要网格、不解冻 `Arc B`、不复用 `148cb3d` 旧 Colab Notebook、不追加付费资源 |
| T4 GPU 步数上限 | `<= 758,000` 步（`check_t4_determinism = 2,000` + `pilot train = 540,000` + 主对抗 `<= 108,000` + 无复制对抗 `<= 108,000`） |
| 当前已用 T4 步数（本自主委托周期） | `0`（即将运行：`<= 758,000` 步） |
| 当前已累计本地 CPU 验证耗费 | ~`0.16` CPU 机时（42 项 pytest `321.65s` + quick 冷/热/部分对比 `199s` + 定向预查） |
| 历史外部产物（不可作新口径依据） | `F:\Codex\work\c28a_v2_dryrun_148cb3d`（含 `148cb3d` 2k dryrun 导出，不含终态存档） |

## 阶段状态与关键产物

- [x] **Phase 1（v3 工程加固）通过**：
  - `scripts/check_t4_determinism.py`：全 27 字段形状/类型/字节摘要 + 逐字段 diff + `[1, ticks]` 二分首分歧步定位（`42 passed in 321.65s` 含 `hidden`/`rng_key`/`cum_heat_out` 反例）。
  - `scripts/run_cycle28a.py`：`noclone_sensitivity` 真实载荷 `founders_digest_a/b` 与 `base_founders_digest_a/b` 对齐、显式 `pair_status`/`noclone_summary`、失败透传 `all_noclone_invariants_ok` 且不污染主指标。
  - `evo_lab/analysis/c28a_train.py`：独立 Part 1 训练模块 + `chunk` 纳入 `train_protocol`；`train_code_digest = b7176a9acedf9cc9`、`eval_code_digest = b32cf33c7c4f5c79`；冷/热/部分删档对比 `COLD_WARM_PARTIAL_EXACT_MATCH = True`。
- [x] **Phase 2（文献核查与 28B 预注册协议）落盘**：[docs/cycle28b_prereg_protocol.md](cycle28b_prereg_protocol.md)（5 篇一手文献、唯一主指标 `mean_cum_graze_per_founder`、H1–H4 与自拟均匀资源平铺场反例）。
- [ ] **Phase 3（Colab T4 确定性探针 + `20k pilot` + 27 份终态存档回收）**：进行中。
- [ ] **Phase 4（Cycle 28B 同一演化脑因果干预实验）**：待 20k 终态就位后于本地 CPU 执行。
- [ ] **Phase 5（数据分支裁决、最强反例、28C 最小确认设计与 5 分钟总报告）**：待执行。

## 失败与异常账本

- Phase 1 初版 `test_phase1_noclone_payload_digest_and_failure_isolation` 按 `pop <= 6` 注入故障未命中（6 只健康初体第 1 步即繁殖超过 6 只），已改为精确按第 3 次（`noclone fwd`）调用注入并补充初态 `16 vs 6` 断言，随后全量 `42 passed`。

## 下一步

提交推送当前干净工作树后，在全新 Colab T4 Notebook 检出该精确提交运行 `check_t4_determinism.py` 与 `--mode pilot --include-noclone-sensitivity` 并完整回传汇总及全部 27 份终态存档至 `F:\Codex\work\c28a_v3_pilot\`。
