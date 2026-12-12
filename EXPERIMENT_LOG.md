# 实验日志 · MuJoCo 六基线复现与统一评测（双 H20）

机器：2× NVIDIA H20 97871 MiB（驱动 535.161.08）、384 核 CPU、2.2TB 内存。
注意：两张卡与本容器内另一租户的 ~22 个常驻 GPU 进程共享（nvidia-smi 可见），
本实验的训练因此全部走 CPU 路径（小网络在 CPU 上更快且不受 GPU 争抢影响），
GPU 仅用于 doctor 自检与个别烟测。CUDA 进程统一 `CUDA_MPS_PIPE_DIRECTORY=/tmp/mjb-no-mps`
绕开宿主 MPS daemon。

## 1. 上游固定（upstreams.lock.json 为准）

| 上游 | SHA | 角色 |
|---|---|---|
| robustrllib | a665ddf1 | 阶段A RARL-PPO 官方 train.py/evaluate.py（v5）；阶段B vendored 双PPO |
| sparc | 53f1e2e9 | 阶段A RMA 官方入口；qr_sac.py/wind_ant.py 缺失→本地分支 mjb-reconstruction 2ae8e3e 重建 |
| AD-RRL | dbe9a302 | DR-PPO 重建依据（论文附录E表4区间+其v3 FullObs语义+XML资产） |
| quantal-adversarial-rl | aae57b7b | QARL 移植源（mushroom-rl 1.9.1 语义核对） |
| mbpo (jannerm) | ac694ff9 | MBPO 算法参考（与UB口径对照） |
| rmbpo-tmlr | d58283f1 | 作者评估器+发布权重复测；阶段B网格/协议锚点 |
| unstable_Baselines 框架 | 5556a32 | unstable_baselines.* 导入路径（model_based_rl@2c2c4ac 为其 submodule，恰好=任务书锁定SHA） |

sparc 全部公开提交（11 个）均为 README 更新，qr_sac.py/wind_ant.py 从未存在（已核实）。

## 2. 环境（三套，互相隔离）

- `envs/mjb`（py3.11.17, torch2.5.1+cu121, mujoco2.3.7, gymnasium0.29.2=robustness-gymnasium fork -e, gym0.26.2, numpy1.26.4, sb3 2.3.2, pyarrow16.1.0, mushroom-rl 1.9.1, unstable_baselines 0.0.1 -e）
- `envs/mjb5`（gymnasium1.4.0, sb3 2.9.2, torch2.15.0+cu132, robustrllib -e）
- `envs/sparc`（gymnasium1.2.0, torch2.7.1+cu126, sb3 2.7.0, tyro0.9.27）

## 3. 入口（全部可重复执行）

```bash
python -m mujoco_baselines doctor                 # 环境自检（ALL PASS）
python -m mujoco_baselines smoke --algo <list>    # 各方法烟测
python -m mujoco_baselines run --protocol shared --workers N --resume
python -m mujoco_baselines run --protocol source --workers N --resume
python -m mujoco_baselines report [full]
```

实际启动命令（nohup setsid 派生，机器重启后可原样重跑）：

```bash
# 阶段B·四族（RMA/QARL/RARL/DR，12 workers + 12 孤儿）
python -m mujoco_baselines run --protocol shared --only rma,qarl,rarl_ppo,dr_ppo --workers 12 --resume
# 阶段B·模型双族（MBPO/RMBPO，20 workers，CPU device）
python -m mujoco_baselines run --protocol shared --only mbpo,rmbpo --workers 20 --resume
# 阶段A·全部 lane（16 workers：rma(sparc env)/rarl(mjb5 env)/qarl/dr(mjb env) + 复测）
python -m mujoco_baselines run --protocol source --workers 16 --resume
# 阶段A·作者发布权重复测（6 个，直接驱动器）
python -m mujoco_baselines.phase_a.rmbpo_eval <mbpo|rmbpo> <task>
```

## 4. 阶段A·作者评估器复测（已完成部分）

作者评估器原样执行（rmbpo-tmlr checkout 内，`--num-eval-runs 30`，MPLBACKEND=Agg）：

| 配置 | 作者网格均值（5 种子） | 任务书参照（热图估读） |
|---|---:|---:|
| MBPO Hopper 90格 | 1478 | ≈1630 |
| RMBPO Hopper 90格 (η=4) | 1945 | ≈2100 |
| RMBPO Walker 80格 (η=0.5) | 2399（共同64格 2594） | ≈2850 |
| MBPO Cheetah / MBPO Walker / RMBPO Cheetah | 运行中 | — |

计分口径注明：作者 evaluate_v2 将 done 步奖励清零（末步不计分）；
阶段B统一评估器计入末步。

## 5. 烟测记录（全部 PASS）

- dr_ppo / rarl_ppo / qarl / rma：20k 步 Hopper + 2k 步另两任务 + 2 格点评估 + 计数核对
- mbpo：6k 步全任务（学习曲线正常，holdout MSE 0.0066，train return 210+）
- rmbpo：bypass 回归测试两轮过（同输入同种子下与 MBPO 名义 rollout 位级一致；
  旁路关闭时 11000/11000 转移元素不同=辅助路径真实生效）
- 修正一处 RMBPO 辅助损失缺陷：鲁棒性项须用 名义diff+obs 重构绝对状态喂 critic
  与终止函数（原实现直接把 diff 当状态），已修复并重跑 bypass 测试

## 6. 已知规模与吞吐（实测）

- 阶段B：90 作业×3M 转移；RMA ~68 sps/作业（CPU）、QARL ~59、MBPO ~36（CPU）
- 阶段A：66 作业；作者复测每配置 12-16 分钟
- 故障重试：runner 对 rc≠0 作业自动重排队（≤2 次），支持从检查点续跑

## 7. 资源实况与调度（运行期发现）

- **cgroup CPU 配额 = 94 核**（/sys/fs/cgroup cpu.cfs_quota_us=9,400,000/100,000），
  尽管机器名义 384 核。初期 90 作业×8 线程造成 load 600 的线程风暴，已统一
  OMP_NUM_THREADS=2。
- **两卡被外部租户 ~22 个 GPU 进程长期占用**（nvidia-smi 可见，非本容器），
  全部训练走 CPU 路径（实测小网络 CPU 快 3-5 倍且不受争抢）。
- **带宽竞争**：并发作业越多单步越慢（70 作业 27ms/步 → 32 作业 ~12ms/步），
  watchdog（tools/watchdog.py）以 32 活跃作业为目标自动分期：P0 非模型族 →
  P1 模型双族 → P2 阶段A 训练 lane；SIGSTOP/CONT 树级暂停恢复。
- RMBPO 两处修复：鲁棒性损失的 pred_state 须 diff+obs 重构；辅助轮加
  max_train_iterations=2000 上限（论文"while improving"规则在拉长预算下不终止）。
  名义模型训练同样加上游计算包络上限 12000 iters/轮。

## 8. 六方法验证终态（全部通过）

| 方法 | 验证 |
|---|---|
| RARL-PPO | 1:1 交替块重写后冒烟：pro 10000 + adv 10000 = 20000 精确 |
| DR-PPO | 冒烟三任务全过、精确预算 |
| RMA | 位级确定性、历史重置语义、双相位端到端 |
| QARL | 33/33 冒烟 + 求职胶水测试（计数/记录/manifest） |
| MBPO | 6k 步全任务学习曲线正常（holdout MSE 0.0066） |
| RMBPO | 旁路测试位级一致 ×3 轮（含修复后）+ 上限验证 3000 步完整收敛（aux_rounds 5 全部终止） |

## 9. 速度最大化实测（响应用户指示，2026-11-18 23:00-23:25）

发现外部租户 GPU 负载降到 3-4% 后做了系统 A/B：
- 自建 MPS daemon（私有管道 /tmp/mjb-mps-pipe，绕开 kev 默认管道）+ 全族上 GPU：
  **实测反而慢 3-4×**（mbpo 8.7 sps vs CPU 模式 36 sps）——微小批次 SAC 的
  ~40 次小内核/步在 30 并发 MPS 客户端下每次 launch 延迟叠加，得不偿失。
- torch.compile：编译开销主导，实测慢 12×，放弃。
- **最终配置（实测最优）**：全部 CPU + OMP=2 + watchdog 目标 60 树
  （94 核 cgroup 配额的平台期 ~60-70 并发作业；并发再高受内存带宽限制
  边际递减）。GPU 留给外部租户。
- 总吞吐估算：~1500-1700 步/秒聚合，剩余 ~470M 交互 → 约 1.5-2 天跑完。

## 10. SR-RMA 训练交接（2026-11-22，北京时间）

- D0 已完成。用原 RMA 15 个冻结检查点在三个开发网格上评估四种输入条件，共 9,600 回合。固定潜变量的回报变化在各任务均小于 1%。真实参数输入没有获得配对 95% 区间下界大于零的提升。潜变量误差随扰动距离上升。诊断结论和开发均值见 `configs/sr_rma/`。
- Hopper G1 的原 RMA Phase 1 参考来自 any7 的原 GPU 交接快照 `/data/mujoco-six-fleet/checkpoints/rma/hopper/seed0/progress.jsonl`，原文件 SHA-256 为 `71c058fa61e6ccc15e5dd1f925089a026e3cb4b7fe47e09961a5aa2dafe16b69`。保留 27 万至 30 万步的原始窗口。按截止 30 万环境步前最近 20 个完整回合，均值为 2,290.61，80% 阈值为 1,832.49。
- 三个任务在本地完成各 3,000 步的训练、保存、恢复和开发格评测。旧版 RMA 的前 2,000 个动作连同进入梯度更新阶段后的动作逐位一致。CLI 另经 Hopper 分段训练、冻结门控以及同检查点固定 β 冒烟。
- G1 使用早期 2.5–5 万步和末期 25–30 万步的前向损失中位数，并取最近 20 个完整训练回合比较回报。RMA-tuned 在 G1 的分段检查仅用固定名义参数输入评估 Phase 1 专家，正式结果使用完整训练后的历史适配策略。开发配置得分接近时，使用同一原版 RMA 任务尺度衡量最差 10% 格点回报。
- H20 的 G1 长烟测、CPU/CUDA 吞吐对比、96 个开发训练、G2 和正式测试均尚无观测结果。正式配置和 tag 待 G1/G2 证据齐全后冻结。旧基线训练未迁移或停止。

## 11. 固定 β 两组消融协议（2026-11-29，北京时间）

任务：`/root/code/1117动力学/03_SR-RMA_固定β消融实验_Coding_Agent执行任务.md`。从冻结提交 c7acfe454（tag `sr-rma-fixed-final-v1`）开独立工作树 `/root/mjbexp-sr-rma-ablation`，新增协议 `sr_fixed_ablation`，输出根 `/root/mjbexp-sr-rma-ablation-results`。

- **两个变体**（均从 Full 配方出发，只改一项）：`sr_full_nodyn` 仅在 `update_encoder` 把送入预测头的 z 换成 `z.detach()`（L_dyn 不再回传历史编码器；预测头、门控与校准照常）；`sr_full_noprobe` 仅把 `lambda_probe` 0.1→0（跳过 probe 标签读取与损失；critic 的真实质量/摩擦输入保留）。开关经 `configs/sr_rma/fixed_ablation_v1.json` 显式配置；种子清单 [0,1,2] 冻结于该配方。
- **Full 不变性**：有效配置差异各恰 1 个字段（detach_pred_grad / lambda_probe），Full 配置哈希保持 9a7f0af0…；3000 步 Hopper 全尺寸对照训练在冻结检出与新工作树产出字节一致的 final.pt（SHA 80ee7d4d…）与回合日志——重构对 Full 轨迹零影响。
- **基准行预读**：种子 0–2 复算 Full 2,587/10,079/5,648、原 RMA 1,404/7,431/3,493（五种子档案 2,415/9,749/6,000 与 1,392/7,334/3,113 交叉核验一致）。
- **验收链**：训练回执 trained.json（协议/变体/种子/配置哈希/提交/步数/检查点 SHA）→ evaluation.betamin.json → 逐回合分片与合并 parquet → fixed_ablation_eval_manifest.jsonl → runs.jsonl；报告 `mujoco_baselines/report_sr_ablation.py` 全链核验（显式三种子）后出主表。
- **验证（2026-11-29 启动前）**：全套回归 62/62 通过（旧 35 + 新 27：梯度阻断/损失等值/门控冒烟/协议收据/报告缺口）；GPU 烟测两变体各 9000 步（6200 停→续训→CPU betamin 评估 160 回合，回报有限）；noprobe 的 L_probe 恰为 0.0、nodyn 的 L_probe>0 且 L_dyn 数值与 Full 逐位一致；启动器 dry run 恰好 18 训练 + 18 评估。

## 12. 首批消融终局（2026-12-02，北京时间）

18/18 训练+评估零失败（11-29 16:15 → 12-02 20:01，墙钟 ~76h，54M 步；中途外部租户占 GPU 使聚合吞吐 251→174 sps 约 20h，全程零人工干预）。回执链验收：单一提交 23f9fa9、两配置哈希（nodyn e6229050…/noprobe 1311b5e1…）、全部 3M 步、betamin/CPU、2730-4650-1950 回合/检查点、合计 55,980 评估回合、18 份 trained.json 检查点 SHA-256 全部复核一致。

主表（种子 0–2 等权，全扰动网格原始平均回报；括号为消融−Full 同种子配对差）：

| 方法 | hopper | halfcheetah | walker2d |
|---|---|---|---|
| 原 RMA（0–2 复算） | 1,404 | 7,431 | 3,493 |
| SR-RMA Full（固定 β=0.25，0–2 复算） | 2,587 | 10,079 | 5,648 |
| 去掉下一步预测对编码器的监督 | 2,639（+52） | 10,307（+228） | 5,337（−311） |
| 去掉质量、摩擦辅助监督 | 2,415（−171） | 9,558（−522） | 4,769（−879） |

- 交付物：`/root/mjbexp-sr-rma-ablation-results/reports/sr_rma/sr_fixed_ablation_table.md` + `sr_fixed_ablation_report.json` + `fixed_ablation_eval_manifest.jsonl`；代码已推 GitHub 分支 sr-fixed-ablation（tag sr-rma-fixed-ablation-v1=23f9fa9）。
- 读数：nodyn 三任务配对差 +52/+228/−311（种子方向 1/3、2/3、1/3 为正，CI 全含 0）≈ 去掉 dyn 监督无一致方向影响；noprobe −171/−522/−879（hopper 与 walker2d 均 0/3 为正）→ 质量摩擦辅助监督呈一致正向贡献的信号。walker2d noprobe 种子差 −1,429/−944/−262 全负。
- 报告自动判定：**建议补跑种子 3、4**（所有配对差 95% 区间含 0 且方向不一致）。本日志为跑后文档提交，正式回执仍锚定 tag 23f9fa9。

## 13. 增益归因轮：稳定复现与阶段 A（2026-12-07，北京时间）

任务：`/root/code/1117动力学/markdown文件-opus/02_Coding_Agent执行任务_增益归因与论文补充实验.md`（诊断见同目录 01）。用户指示："先进行稳定的复现，速度拉到最大"。自 `a414a5b4`（tag `sr-rma-no-beta-v1`）开独立克隆 `/root/sr-attribution/code`（分支 `sr-attribution`）。

**现场约束**：no-beta 正式批次运行期间只用 CPU；新作业单线程、nice 10；17 个处于 SIGSTOP 的六基线进程不恢复、不终止；既有结果目录只读。

**稳定复现（冻结前）**
- 基线回归 77/77（`a414a5b4`）。
- Full 位级不变：同配置同种子 CPU 3,000 步，冻结参考检出 `c7acfe45` 与新代码的 `ckpt/final.pt`、`train_episodes.jsonl` 字节一致（final.pt SHA-256 `32c3277b3b33…`）。`final.pt` 内嵌配置字典（含提交号和运行期键），跨提交比较时须比较推理状态而非文件字节；旧日志中的前缀 `80ee7d4d…` 因当时的具体过程未留记录，未能对上。
- 评估路径逐位复现：`tools/analyze_existing_ckpt.py` 对每个检查点先重评存档的前 3 个格点，37 个检查点全部逐位相等；表征干预的首遍正常运行覆盖全网格，同样与存档逐位相等（每个检查点 2,730 / 4,650 / 1,950 回合）。三个外部扰动族的全名义格与存档名义条件逐位相等。
- 原 RMA 默认路径：加入 `context_norm`、`action_pert` 前后，两阶段检查点字节一致（`tests/test_rma_attribution_switches.py`）。

**代码（冻结提交 `8010171`，tag `sr-rma-attribution-v1`、`rma-fixed-v1`、`sr-rma-fixed-ablation-v2`、`sr-rma-plus-v2` 指向同一提交）**
- `sr_rma.py`：`use_history`（无历史臂 z≡0，编码器与 probe 不更新；门控臂只用 z=0 训练前向头）、`critic_context`（critic 不读特权上下文）、`snapshot_every`（只含推理状态的快照）。三者默认关闭。
- `rma.py`：`context_norm`（专家编码器、critic、阶段二回归目标统一用 (c−1)/0.1）、`action_pert`（独立 RNG `seed+7919`，执行 clip(a⊙g)，回放与历史记录策略动作）。默认关闭。
- 协议：`sr_attribution`（9 个臂，每个臂 = 冻结 Full + 一处改动；对比 C1–C9 与判定门写进 `configs/sr_rma/attribution_v1.json`）、`rma_fixed`（候选配置 + DEV 选择回执）、`sr_fixed_ablation_v2` 与 `sr_rma_plus_v2`（种子 3、4）。
- SR-RMA 训练阶段每 50 万步写一份只含推理状态的快照（`--snapshot-every`，运行期键，不进入配置哈希，也不改变训练轨迹），用于学习曲线。
- 冻结前核验：全量回归 176/176；九个臂各 9,000 步烟测（6,200 步停下、断点续训、CPU 评估 160 回合）通过；启动器空跑恰好 45 个训练作业；启动器另用临时标签在一次性克隆里做了真实端到端检查后删除。

**阶段 A（零训练，只读既有检查点）**
- 37 个检查点（Full 15、nodyn 9、noprobe 9、RMA+ 本机 4）、307 个 (臂, 任务, 种子, 模式) 键，清单 `/root/sr-attribution/analysis/analysis_manifest.jsonl`。RMA+ 另有 5 个检查点不在本机，记为缺口。
- 同一检查点的三种部署（Full，5 种子，配对 t 检验）：β=0.25 比 β=1 在 hopper +194 [34, 354]、halfcheetah +458 [110, 807]、walker2d +188 [−29, 406]；门控相对固定 β=0.25 为 −60 / −143 / −98，区间均含 0。Holm 校正后 12 个对比无一显著。
- 表征干预（相对正常评估）：z 置零使回报接近 0；冻结为名义均值 z 为 −429 / −229 / −803；换成所在格自身的 z 为 −110 / +61 / −618；换成最远格的 z 为 −1,049 / −536 / −775。
- 可解码性（格点二分的岭回归，z → 归一化质量、摩擦）：测试 R² Full 0.73 / 0.59 / 0.50，nodyn 0.69 / 0.55 / 0.29，noprobe 0.39 / 0.29 / 0.18，RMA+ ≈ 0。z 的格间方差占比仅约 1e-4。
- 既有表重算：RMA+ 的 β=0.25 − β=1 在 halfcheetah 为 −102，配对 t 检验 p=0.19，区间含 0，此前"区间不含 0"的说法不成立；nodyn、noprobe 相对 Full 的对比在 Welch 检验下均不显著。
- 报告：`/root/sr-attribution/reports/phaseA_report.md`、`phaseA_existing_tables.md`（`tools/phase_a_report.py`）。
- 更正记录：RMA+ 的主评估规则是 β=1；首轮有 8 个 z 模式和 12 个外部网格键误用了 β=0.25，已从清单删除并按 β=1 重评（`analysis/CORRECTIONS.md`）。

**训练（CPU）**
- 测速（`tools/launch_sr_attribution.py pilot`，Full 配置，7,000–12,000 步窗口）：20 并发与 34 并发下单作业均为 15–16 步/秒，聚合吞吐随并发线性增加。
- 修复版 RMA 的 DEV 选择：24 个作业，20 槽启动；为让 4 个排队作业尽早开始，在每个作业写完 20 万步续训检查点后停止，再以 24 槽重启（从检查点续训，放弃进行中的那一回合）。DEV 作业全部在提交 `36e0332` 上运行。
- 阶段 C（P0）：`attr_nopert`、`attr_plain_pert`、`attr_plain` 共 45 个作业。第一次启动在 13:02（提交 `b8808fd`），为了让所有新臂都留下学习曲线快照，训练约 2.5 小时后主动停止，在同一提交 lineage 上重新冻结并在 15:37 自冻结克隆重新启动；两次提交的训练代码逐文件相同，被中止的那次输出移到 `results-first-launch-b8808fd-aborted`，没有任何检查点封存。
- 同一调度器里还排着设备对照（6）、P1（30）、P2（45）共 81 个作业，P0 的作业完成一个补一个，不需要人工干预。CPU 上限 41 个活跃作业，另有 4 个作业以 SIGSTOP 暂停并每 30 分钟轮换；优先级更高的组到来时，调度器会暂停低优先级组的作业给它让位。暂停只影响墙钟时间：不丢步、不续训、不改变数值；每次暂停与恢复记在 `results/launcher-state.jsonl`。
- 调度器可以随时重启：只结束调度器进程，训练进程在独立会话中继续运行，新调度器通过 `launcher-pids.json` 认领它们。启动器本身从主库运行（`--code-root` 指向冻结克隆），因此工具的修订不需要重新冻结。
- DEV 选择完成后由 `tools/after_dev.sh` 自动衔接：在冻结克隆上运行 `tools/select_rma_fixed.py` 写出选择回执与敏感度门，再带选择回执重启调度器，加入 `rma_fixed`、`rma_fixed_pert` 共 30 个作业。
- 启动后实测：`attr_plain`、`attr_plain_pert` 约 30 步/秒/作业，`attr_nopert` 约 14 步/秒/作业。
- 对 no-beta 的影响（15:55–16:00 的对照测量）：暂停 41 个归因训练进程 4 分钟，no-beta 的 8 个在训作业单作业速度从 25.1 升到 26.8 步/秒（+6.6%），说明归因负载使它慢约 6%；09:43 无本线负载时为 28–31 步/秒，其余差距与本线的 DEV 作业或宿主上其他租户的负载（宿主负载均值约 430）有关，未能进一步区分。双方进程不共享物理核（已核对）。本线进程数保持在任务书规定的上限之内。

## 14. 加速方案（文档 03）的执行（2026-12-07 晚，北京时间）

依据：同目录 `03_最快加速方案_当前资源与调度.md`，用户指示按它执行。训练代码与冻结提交（`8010171`，四个标签）不变；以下改动只涉及调度器、工具和实验顺序，属于对冻结流程的三处已记录偏离。

**现场变化**：21:05 起同一容器里另一个项目（`jev-1130-环境实例泛化` 的 g1bench 训练，96 个进程，约 41 核）开始运行，94 核的容器配额被占满（20 秒内 268/301 个调度周期被限流），本线每个进程只分到约 0.7 核，no-beta 的合计速度从 229 降到 126–160 步/秒。21:37–21:45 之间短暂运行过一个按限流情况自动缩减本线进程数的调节器（目标降到 25），收到按文档 03 执行的指示后已停止，被它暂停的 DEV 作业全部恢复。该项目的作业不属于本线，未做任何改动。

**偏离一：正式 RMA 的阶段一在 DEV 选择之前启动。** 修复版 RMA 的阶段一不读取 DEV 要选的两个超参（`_run_phase1` 不含 `adapter_lr`、`history_length`；`_run_phase2` 先重置全部随机数流再读取 `expert.pt`）。`tools/prefetch_rma_phase1.py` 据此直接把阶段一训进正式作业目录（只写 `ckpt/expert.pt`、`counters.json`、`prefetch_metrics.json`，并在训练前断言四个 DEV 候选下的阶段一配置完全一致；若已有选择回执，再与正式运行的配置对照）。范围是 `rma_fixed`、`rma_fixed_pert` × 3 任务 × 种子 0–2，共 18 个作业，22:06 起运行；选择回执到位后，正式作业会跳过阶段一直接进入阶段二。计算量表中把预跑的墙钟时间计入该作业。
- 收尾验证已挂起（`dev_phase1_check.py`）：DEV 的 24 个作业全部存出阶段一专家后，比较同一（任务, 种子）下各候选 `expert.pt` 的 SHA-256；若候选不同则专家不同，就放弃预跑、退回串行。

**偏离二：判定门先按 3 个种子出读数。** 判定门 G-P0 的输入是 Full、`attr_plain_pert`、`rma_fixed`、`rma_fixed_pert`，至少 3 个种子即可判定。正式 RMA 的种子 3、4 排在门之后补齐，最终主表仍为 5 个种子。

**偏离三：调整各臂的先后顺序。** `attr_nopert` 和 `attr_plain` 不是判定门的输入，排到门之后。调度器的派发顺序改为：`attr_plain_pert` → 设备对照 `attr_full_cpu` → 正式 RMA（种子 0–2）→ `attr_plain`、`attr_nopert` → P1 → 补种子 → P2 → 正式 RMA 种子 3、4 → 两阶段诊断。22:10–22:24 起 `attr_plain`、`attr_nopert` 共 30 个作业被暂停（SIGSTOP），训练状态原样保留；设备对照 6 个作业和 `attr_plain_pert` 15 个作业保持运行。

**资源**：DEV 选择运行期间，调度器的 CPU 上限是 36（本线合计 60，其余 24 个是 DEV 作业）；DEV 结束后为 60，no-beta 释放 GPU 后再加 8 个 GPU 训练进程。

**过程中的一次故障（已处理，不影响任何作业）**：22:06–22:24 之间两次重启调度器时，新调度器没有接管上一个调度器已经启动的阶段一进程，于是为同一作业重复启动，重复进程因作业锁被占用而立即退出，在 `launcher-state.jsonl` 里留下 36 条 FAILED 记录（见 `results/FAILED-ROWS-20261207-phase-one-duplicates.md`）。调度器随后改为同时按进程扫描接管阶段一进程，22:24 一次接管 74 个在跑阶段，此后没有新的失败记录。
- 12-08 07:31，no-beta 第一波的 8 个检查点（HalfCheetah 种子 0–4、Hopper 种子 0–2）完成补充评估：表征干预四种模式和三个外部扰动族，共 56 个键，规则为 β=1。每个检查点的自检（前 3 格）和干预首遍都与存档逐位相等。清单现有 363 个键。
- C7（Full − no-beta，即 β 在训练与推理中的总效应）的阶段性读数：Hopper +318 [−96, 733]（no-beta 只有 3 个种子），HalfCheetah +397 [−835, 1,629]（5 个种子），Welch 检验均不显著；Walker2d 的 no-beta 尚未完成。no-beta 自身对表征的依赖与 Full 同向：z 置零后回报接近 0，冻结为名义均值 z 后 Hopper −451、HalfCheetah −347。
- 12-08 13:53，阶段一独立性的收尾验证通过（`reports/dev_phase1_expert_sha.json`）。DEV 的 24 个作业全部存出阶段一专家后，按（任务, 种子）比较四个候选的 `ckpt/expert.pt`：
  - HalfCheetah 两个种子上，四个候选的专家文件字节完全相同；
  - Hopper、Walker2d 两个种子上，`lr 3e-4/hist 30`、`lr 1e-3/hist 30`、`lr 3e-4/hist 50` 三个候选的专家字节完全相同，第四个候选 `lr 1e-3/hist 50` 不同。

  即阶段一不依赖待选的两个超参，正式作业预跑出来的阶段一就是正式运行自己会训出来的那个，偏离一成立。
- 第四个候选在 Hopper、Walker2d 上不同，原因是训练历史而不是超参：前三个候选的作业在 20 万步检查点处一起停止并续训过，第四个候选的作业在那两个任务上启动得晚、没有经过这次续训。续训时会放弃检查点时刻正在进行的那个回合，所以续训过和未中断的阶段一都是有效的，但不是逐位相同。**这给 DEV 的候选比较带来一个小混淆**：在这两个任务上，第四个候选的阶段一与其余三个不同，选择它的结论时应当把这点当作类似种子噪声的因素看待；该候选在 HalfCheetah 上的专家与其余候选相同。
- 13:51 的第一次检查报了相反的结论，原因是比较时取错了三个候选（按目录名排序把第四个候选算了进去）；文件摘要自始至终是上面这些，脚本已更正。
- 12-08 18:05，用户告知另一项目（g1bench）的任务已空出，随即扩大本线的并发：调度器的 CPU 上限从 36 提到 44（DEV 选择仍在跑，占 24 个名额），DEV 结束后为 68；判定门涉及的作业保持全速（`attr_plain_pert` 约 33 步/秒/作业，RMA 阶段一约 29 步/秒/作业），RMA 阶段一的 18 个作业全部在跑，`attr_plain`、`attr_nopert` 有 5 个恢复运行，其余仍暂停。
- 调度器新增一条保护：容器的 CPU 配额连续约半分钟被限流时，先暂停优先级最低的训练或阶段一作业（判定门要读的三个组不在此列），空出的名额保留 5 分钟后再用。这样别的负载再来挤占配额时，被让路的只是门之后才需要的作业，no-beta 也不会因为本线的低优先级作业而被拖慢。
- 12-08 17:29 起有 12 个 DEV 作业在结束时被调度器误记为 FAILED（"no DONE receipt in the DEV manifest"）。它们的评估其实都已完成并写进了 DEV 清单（各 160 回合）；原因是调度器把作业目录与回执里的检查点路径（作业目录下的 `ckpt/final.pt`）按相等比较，应当按前缀比较。同一处比较错误也在进度工具里，会让自动衔接认不出 DEV 已完成。两处都已修正（见 `dev-rma/FAILED-ROWS-20261208-receipt-check.md`），没有任何作业被重跑。
- 12-08 21:25，修复版 RMA 的 DEV 选择跑完：24 个作业全部完成并在 DEV 网格上评估（各 160 回合）。21:37 在冻结克隆上运行 `tools/select_rma_fixed.py`，写出 `results/rma_fixed_selection.json` 与 `results/rma_fixed_gate.json`。
  - **选中的配置**：`adapter_lr = 1e-3`、`history_length = 50`（两项都与原 RMA 的 SPARC 默认值相同；修复的部分是上下文归一化、batch 256 和观测归一化）。选择准则为各任务 DEV 回报除以原 RMA 的 DEV 参照后取等权平均：

    | adapter_lr | history_length | 归一化均值 | Hopper | HalfCheetah | Walker2d |
    |---|---|---:|---:|---:|---:|
    | 3e-4 | 30 | 1.011 | 1,093 | 8,739 | 3,664 |
    | 3e-4 | 50 | 0.995 | 1,033 | 8,564 | 3,717 |
    | 1e-3 | 30 | 1.007 | 1,081 | 8,595 | 3,715 |
    | **1e-3** | **50** | **1.032** | 1,110 | 8,626 | 3,871 |
    | 原 RMA 的 DEV 参照 | | 1.000 | 1,383 | 8,046 | 3,169 |

    四个候选的差距在 4% 以内，选择几乎是平的。相对原 RMA 的 DEV 参照，修复版在 HalfCheetah、Walker2d 上更高，在 Hopper 上更低。选中的是那个阶段一在 Hopper、Walker2d 上与其余候选不同的候选（见上面的说明），DEV 只用了 2 个种子，这一选择应当看作在这组候选里没有明显优劣。
  - **敏感度门**：选中配置的 6 个 DEV 专家，训练范围四角与名义条件之间的平均动作变化为 0.26（各专家 0.125–0.579），远高于 0.01 的门槛，记为"上下文通路有效"。原 RMA 的快照在同一测量下为 0.0000。按任务书，两种结论都继续正式实验。
- 21:38 调度器带着选择回执重启，RMA 的阶段二在各自阶段一完成后自动开始。
- 自动衔接在 21:35 误判为"DEV 调度器提前退出"：最后一个 DEV 作业完成时，进度工具因为多了一条误报的失败记录（见上一条）而提前返回，没有打印完成标记，衔接脚本随即退出。选择和重启随后手动完成；进度工具已改为无论是否同时发现失败记录都先报告完成。

## 15. 判定门 G-P0 的读数（2026-12-09 06:03，北京时间）

状态 READY（中期读数：修复版 RMA 的两个臂各有 3 个种子，种子 3、4 在补）。快照：`report/snapshots/attribution_gate_20261209T0603_branchII.json`、`attribution_tables_20261209T0603.md`。

**C3 = Full − `attr_plain_pert`**（两边各 5 个种子，Welch 检验，Holm 只在这一对比的 3 个任务内校正）：

| 任务 | Full | `attr_plain_pert` | 差值 | 95% 区间 | p | Holm 校正后 |
|---|---:|---:|---:|---|---:|---:|
| Hopper | 2,415 | 2,335 | +80 | [−473, 634] | 0.74 | 0.91 |
| HalfCheetah | 9,749 | 9,330 | +419 | [−830, 1,668] | 0.45 | 0.91 |
| Walker2d | 6,000 | 4,021 | +1,979 | [1,346, 2,612] | 0.0003 | 0.001 |

分支 I 的条件是至少 2/3 个任务上为正且校正后 p<0.05，实际只有 Walker2d 满足，所以**落在分支 II**：在相同的训练配方和动作增益扰动之上，SR-RMA 自身的组件（历史表征与 β）只在 Walker2d 上带来明确的增益（约 +49%），在 Hopper（+3%）和 HalfCheetah（+4%）上检测不到。按配方，论文主线需要重新定位，SR 组件如实报告为不显著。

**同时可读的其它对比**（RMA 一侧只有 3 个种子，均为阶段性读数；Holm 在各自对比的 3 个任务内校正后都不显著）：

| 对比 | Hopper | HalfCheetah | Walker2d |
|---|---|---|---|
| C5 `rma_fixed` − 原 RMA | −216 [−400, −33] | +1,642 [95, 3,189] | +217 [−1,603, 2,036] |
| C6 Full − `rma_fixed_pert` | +699 [227, 1,170] | +539 [−716, 1,794] | +1,002 [−460, 2,463] |
| C7 Full − no-beta | +318 [−96, 733] | +397 [−835, 1,629] | 缺数据 |

- C5：修复后的 RMA 在 HalfCheetah 上高于原 RMA，在 Hopper 上低于原 RMA，在 Walker2d 上没有差别。
- C6 是"相对 RMA 的提升"的唯一合规口径：三个任务的点估计都为正，但都不显著。
- C1、C2 要等 `attr_nopert`、`attr_plain` 训练完才能读；D 是否作为核心组件写进论文取决于这两个对比。

**读数时必须附带的限制**
1. C3 左边的 Full 是在 CUDA 上训练的归档结果，右边的 `attr_plain_pert` 在 CPU 上训练。设备对照 `attr_full_cpu`（Full 配置、CPU、种子 0–1）只完成约 44%，所以目前不能排除设备差异的贡献；Hopper 和 HalfCheetah 上的差值很小，对这一点尤其敏感，Walker2d 上的差距则远大于常见的设备间差异量级，但同样要等对照出来才能确认。
2. 修复版 RMA 的两个臂只有 3 个种子；C5、C6 会随种子 3、4 的加入更新。
3. C7 的 Walker2d 一列缺失（no-beta 的 Walker2d 作业仍在训练）。

**按分支 II 做的调整（06:10）**：调度顺序改为 `attr_plain_pert` → 设备对照 → 正式 RMA（种子 0–2）→ `attr_plain`、`attr_nopert` → `attr_labelenc` → 正式 RMA 种子 3、4 → 补种子 → P2 → `attr_nohist` → 两阶段诊断。即 P1 只保留 `attr_labelenc` 和补种子，`attr_nohist` 移到最后但不取消。同时启动了判定门各臂的补充评估（`attr_plain_pert` 的表征干预、外部扰动网格和学习曲线快照；两个 RMA 臂的外部扰动网格）。
- 12-09 06:10，调度顺序调整后，RMA+ 补种子的作业（`sr_rma_plus` 的 HalfCheetah 种子 3、4，另有 4 个尚未启动）在启动时立即失败："sr_rma_plus requires the sr_rma_plus protocol"。原因是冻结提交 `8010171` 的正式校验只允许 RMA+ 算法运行在原来的 `sr_rma_plus` 协议下，没有把为种子 3、4 新增的 `sr_rma_plus_v2` 协议算进去；任何作业目录都没有被写入。
- 修复方式是只给这一个协议做第二次冻结：提交 `66fa816`（相对 `8010171` 只改了 `mujoco_baselines/run/sr.py` 里这一处校验，训练相关代码逐文件相同），全量回归 196/196 通过，标签 `sr-rma-plus-v2` 移到这个提交；其余三个标签仍指向 `8010171`。RMA+ 补种子的作业从第二个冻结克隆 `/root/sr-attribution/frozen-c2` 运行，其它协议继续用第一个克隆，各自的回执记录各自的提交。调度器为此增加了 `--code-root-for PROTOCOL=PATH`。06:44 调度器重启，待补种子的作业排上队；在该克隆上核对过，种子 3、4 通过全部正式校验，配置哈希（`a7de46fd…`）与首批 RMA+ 相同。
- 12-09 07:32，判定门各臂的补充评估完成，共 234 个键，无失败；每个检查点的自检都与存档逐位相等（清单现有 597 个键）。
  - `attr_plain_pert`（15 个检查点）：表征干预四种模式、三个外部扰动族、学习曲线 5 个点（每 50 万步一个快照，每 3 格取 1 格加名义条件，每格 10 回合）。把 z 换成任何常数，回报都逐位不变，因为这一臂的 z 恒为 0，说明"无历史表征"这一开关在评估中确实生效。
  - `rma_fixed`、`rma_fixed_pert`（各 9 个检查点）：三个外部扰动族。
  - 学习曲线（缩减网格上的均值，0.5M / 1M / 1.5M / 2M / 2.5M 步）：`attr_plain_pert` 在 Hopper 上为 1,840 / 2,483 / 2,400 / 2,472 / 2,391，100 万步后不再上升；HalfCheetah 为 7,534 / 8,016 / 9,109 / 8,814 / 9,396；Walker2d 为 2,968 / 3,614 / 3,628 / 3,796 / 3,848。
  - 统一执行器增益下的回报（全维增益 0.6 / 0.8 / 1.0 / 1.2 / 1.4 / 1.6，名义质量与摩擦）：

    | 任务 | 臂 | 0.6 | 0.8 | 1.0 | 1.2 | 1.4 | 1.6 |
    |---|---|---:|---:|---:|---:|---:|---:|
    | Hopper | Full（5 种子） | 881 | 2,271 | 3,967 | 3,646 | 3,443 | 3,276 |
    | Hopper | `attr_plain_pert`（5） | 549 | 1,883 | 3,706 | 3,616 | 3,471 | 2,349 |
    | Hopper | `rma_fixed_pert`（3） | 367 | 1,274 | 2,894 | 2,758 | 2,758 | 2,687 |
    | Hopper | `rma_fixed`（3） | 351 | 627 | 2,946 | 2,874 | 2,688 | 2,508 |
    | Walker2d | Full（5） | 5,298 | 6,382 | 6,907 | 6,755 | 6,500 | 6,333 |
    | Walker2d | `attr_plain_pert`（5） | 2,096 | 4,985 | 5,471 | 4,899 | 4,956 | 4,980 |
    | Walker2d | `rma_fixed_pert`（3） | 2,511 | 5,449 | 6,349 | 6,249 | 6,171 | 5,960 |

    在训练时加过动作增益扰动的三个臂（Full、`attr_plain_pert`、`rma_fixed_pert`）都经不起 0.6 的统一低增益，Hopper 上名义回报的 60%–90% 会丢掉；`rma_fixed_pert` 相对 `rma_fixed` 在 0.8 处好一倍，在 0.6 处没有差别。HalfCheetah 的完整数字在 `report/attribution_tables.md` 的 T6 一节。
- 12-09 22:30 前后，no-beta 的 15 个作业全部训练并评估完毕，两张 H20 空出。
- **GPU 的使用**：补种子的各组此前已经在 CPU 上启动，按"同一臂只用一种训练设备"的规则留在 CPU 上；尚未启动的只有"无特权 critic"一臂 `attr_nopriv`（15 个作业），把它单独成组，改在 GPU 上训练（每卡 4 个并行）。这一臂要和 Full 对比，而 Full 是在 CUDA 上训练的，所以这样做还消除了这一对比里的设备差异。调度器的 CPU 上限为 68，GPU 训练进程另计（各占约 1 核），本线合计不超过 76 个进程。
- 22:41–23:50 修了调度器的三处问题，均已加单测并通过全量调度器测试（22 项）：(1) 同一优先级组里的 CPU 作业会把刚启动的 GPU 作业暂停掉，GPU 闲置；现在 CPU 作业按 CPU 名额、GPU 作业按显卡插槽分别准入，互不挤占，也不能互相抢占。(2) 被暂停的 GPU 作业仍被算作占用插槽，重启后无法恢复；现在只统计正在运行的。(3) 自动衔接脚本把布尔值写成了数字，GPU 空出的条件永远不成立；衔接已手动完成，脚本改正后不再需要运行。
- **`attr_plain` 训练完成**（15 个作业全部评估），C2 和 C4 可以读了；no-beta 补齐后 C7 也是 5 个种子的完整读数。各对比均为 5 个种子对 5 个种子，Welch 检验：

  | 对比 | 含义 | Hopper | HalfCheetah | Walker2d |
  |---|---|---|---:|---:|
  | C2 `attr_plain_pert` − `attr_plain` | 没有适配和 β 时，动作增益扰动 D 的贡献 | +1,186 [500, 1,871] | +759 [−555, 2,072] | −42 [−1,058, 974] |
  | C4 `attr_plain` − 原 RMA | 训练配方（相对原 RMA 的默认设置）的贡献 | −311 [−783, 161] | +1,217 [−405, 2,838] | +938 [−411, 2,286] |
  | C7 Full − no-beta | β 在训练和推理中的总效应 | +298 [−93, 689] | +401 [−834, 1,635] | +377 [−602, 1,356] |

  - C2：D 只在 Hopper 上有明确作用（`attr_plain` 983 → `attr_plain_pert` 2,335），原始 p=0.004，对三个任务做 Holm 校正后为 0.094，不算显著；另外两个任务上没有作用。
  - C4：单独换训练配方（batch 256、观测归一化、单阶段 300 万步，不带历史、β、D）在三个任务上都没有显著改变回报；Hopper 上还低于原 RMA。
  - C7：β 在训练和推理中的总效应在三个任务上都不显著。
  - C1（有适配时 D 的贡献，Full − `attr_nopert`）仍要等 `attr_nopert` 训练完。

## 16. 判定门 G-P0 的完整读数（2026-12-10 04:58，北京时间）

修复版 RMA 的两个臂补齐到 5 个种子后，判定门的输入全部完整（Full、`attr_plain_pert`、`rma_fixed`、`rma_fixed_pert` 各 5 个种子）。快照：`report/snapshots/attribution_gate_20261210T0458_complete_branchII.json`、`attribution_tables_20261210T0458.md`。

**结论不变：分支 II。** C3 = Full − `attr_plain_pert`（这一对比在首次读数时已是 5 个种子，数字相同）：Hopper +80 [−473, 634]、HalfCheetah +419 [−830, 1,668]、Walker2d +1,979 [1,346, 2,612]（Holm 校正后 p=0.001）。只有 Walker2d 满足分支 I 的条件。

**随种子补齐而更新的两个对比**（各 5 个种子，Welch 检验）：

| 对比 | Hopper | HalfCheetah | Walker2d |
|---|---|---|---|
| C5 `rma_fixed` − 原 RMA | −253 [−435, −71] | +1,164 [−338, 2,666] | +418 [−876, 1,712] |
| C6 Full − `rma_fixed_pert` | +760 [395, 1,126] | +333 [−864, 1,529] | +1,196 [327, 2,066] |

- C5：修复后的 RMA 在 Hopper 上低于原 RMA（p=0.016），在另外两个任务上没有显著差别。3 个种子时 HalfCheetah 上的差值是 +1,642（p=0.04），补到 5 个种子后是 +1,164（p=0.11），不再显著。
- C6（"相对 RMA 的提升"的合规口径）：Full 高于带动作增益扰动的修复版 RMA，Hopper p=0.0016、Walker2d p=0.014、HalfCheetah p=0.52。在这一个对比的 3 个任务内做 Holm 校正，Hopper 和 Walker2d 显著；按任务书对整张表做 Holm 校正，只有 Hopper 仍显著。

**关于 D 的两种校正口径（需要用户定夺）。** C2 = `attr_plain_pert` − `attr_plain` 在 Hopper 上为 +1,186 [500, 1,871]，p=0.004。
- 只在这一个对比的 3 个任务内校正：校正后 p=0.012，显著。冻结的报告代码按这一口径给出"判定门"结论，因此在报告里写的是"D 在 Hopper 上显著，按配方的固定条款应作为核心组件写进论文"。
- 按任务书 A6 的规定，对整张表的全部"任务 × 对比"一起校正：校正后约 p=0.094，不显著。
- 本日志上一节写的是"不算显著"，用的是第二种口径，没有说明存在第一种口径，这里更正。

**仍未完成、会影响上面结论的两项**
1. 设备对照 `attr_full_cpu`（Full 配置在 CPU 上训练，种子 0–1）约完成 76%。C3 左边的 Full 在 CUDA 上训练、右边的 `attr_plain_pert` 在 CPU 上训练，对照出来之前不能排除设备差异。
2. C1（Full − `attr_nopert`，有适配时 D 的贡献）要等 `attr_nopert` 训练完（约完成 56%）。

C7（Full − no-beta）补到 5 个种子后：Hopper +376 [−24, 776]、HalfCheetah +397 [−835, 1,629]、Walker2d +373 [−601, 1,346]，都不显著。
- 12-10 15:21，设备对照 `attr_full_cpu`（Full 配置、CPU 训练、3 任务 × 种子 0–1，共 6 个作业）训练并评估完毕。全网格回报，按种子配对：

  | 任务 | Full（CUDA），种子 0 / 1 | Full（CPU），种子 0 / 1 | 设备差（CPU − CUDA），均值 | `attr_plain_pert`（CPU），种子 0 / 1 | C3 前两 个种子：CUDA 对 CPU | 设备一致后（CPU 对 CPU） |
  |---|---|---|---:|---|---:|---:|
  | Hopper | 2,388 / 2,809 | 2,916 / 2,468 | +94 | 2,379 / 2,474 | +172 | +266 |
  | HalfCheetah | 9,105 / 9,866 | 10,520 / 9,822 | +685 | 10,137 / 9,604 | −384 | +301 |
  | Walker2d | 5,363 / 5,792 | 4,605 / 5,503 | −524 | 3,987 / 3,964 | +1,602 | +1,078 |

  - 同一配置在两种设备上训练，回报相差 −524 到 +685，方向随任务而异（HalfCheetah 上 CPU 更高，Walker2d 上 CUDA 更高），量级与 Hopper、HalfCheetah 上 C3 的差值（+80、+419）相当。所以这两个任务上"Full 与 `attr_plain_pert` 没有差别"的读数不能归因于方法，也不能排除被设备差异掩盖；对照只有 2 个种子，无法再细分。
  - Walker2d 上，两边都在 CPU 上训练时 Full 仍比 `attr_plain_pert` 高约 1,078（2 个种子），远小于 5 个种子时的 +1,979，但方向一致；设备差异不足以解释这个任务上的差距。
  - 结论：判定门落在分支 II 的读数不变；论文里报告 C3 时应同时给出设备对照，并说明 Hopper、HalfCheetah 上的小差值在设备噪声的范围之内。
- 12-10 20:50，按用户要求暂停运行：调度器与看门狗已停止，91 个训练与评估进程全部处于暂停状态（SIGSTOP，其中 76 个是当时在运行的，15 个此前已被暂停），状态保留，没有作业被终止。恢复方法：`bash /root/sr-attribution/tools/restart_scheduler.sh --gpus-free`，调度器会接管全部暂停的进程。随后把代码、标签和各阶段的报告与回执推送到 GitHub（分支 `sr-attribution`；令牌只通过环境变量传给 git，不写入文件、远程地址或日志）。

## 17. 容器重建后的续跑（2026-12-12，北京时间）

**现场**：容器在 12-10 20:50（暂停）之后被重建，`/root` 整个清空。新容器配额 188 核（原 94 核）、4×H20（原 2 张，均空闲），容器内没有其他项目的负载。用户指示："开启剩下的训练，并将速度拉到最大"，并给出 GitHub 令牌。

**保住的**：分支 `sr-attribution`（`9f913e0`）上的全部内容——代码与工具、四个冻结标签、各阶段的报告与回执。`attribution_verdict.json` 带有已完成各臂（Full、`attr_plain_pert`、`attr_plain`、`rma_fixed`、`rma_fixed_pert`、no-beta、设备对照、原 RMA、nodyn/noprobe 种子 0–2、RMA+）每个种子的数值，所以第 15、16 节的读数和判定门结论都还在。令牌只用来读取仓库（经 `GIT_ASKPASS` 脚本和 `GH_TOKEN` 环境变量传入，没有写进文件、远程地址或日志）。

**丢失的**：`/root` 下的全部作业目录（检查点、逐回合数据、训练与评估回执），包括
- 本轮 66 个已完成的正式作业（`attr_plain_pert`、`attr_plain`、`rma_fixed`、`rma_fixed_pert` 各 15 个，设备对照 6 个）、24 个 DEV 作业，以及 9 个在训的臂（其中 `attr_nopert` 已到 91%）；
- 更早各轮留在同一容器里的档案：Full 15 个、nodyn/noprobe 种子 0–2 共 18 个、no-beta 15 个、RMA+ 本机 4 个检查点，以及原 RMA 的逐回合数据（`/root/mjbexp-sr-rma-fixed-results`、`/root/mjbexp-sr-rma-ablation-results`、`/root/rma-plus-h20/results`、`/root/sr-rma-no-beta-h20/results`、`/root/sr-rma-fast-handoff`）；
- `analysis/` 下 597 个键的逐回合数据；三套 conda 环境；冻结克隆；库外的调度脚本。

被暂停的进程随容器一起消失，无法续训：在训的 9 个臂只能从 0 步重训。各轮已经算出的数字都在分支上的报告里。

**环境（重建）**：`/root/mjbexp/envs/mjb`，Python 3.11.15、torch 2.5.1+cu121、numpy 1.26.4、mujoco 2.3.7、gymnasium 0.29.2（`rmbpo-tmlr@d58283f1` 内的 fork，pip -e）、stable-baselines3 2.3.2、pyarrow 16.1.0。gymnasium fork 的 setup 有重复的 extra，uv 拒绝安装，这一项用 pip 装。
- `doctor` 全部通过；冻结提交 `8010171` 上全量回归 176/176。
- **位级复现（含梯度更新）**：在 `c7acfe4` 和 `8010171` 两个检出上各跑 Full 配置 3,000 步，`final.pt`（`32c3277b3b33…`）和 `train_episodes.jsonl`（`6eea13858d04…`）与第 13 节的摘要相同。另在 `c7acfe4` 上重跑 23 万步：第 28,000 步一行的 `episode_return`（683.034774998846）、`beta`、`alpha`、`q_loss`（74.60476684570312）等与旧容器同一运行的记录逐位相同。新环境与旧环境在训练路径上逐位一致。

**测速（`tools/bench_speed.py`，冻结克隆上的冒烟协议，第 7,000–12,000 步的斜率，各组同时运行）**

| 组 | 并发 | 单作业速度（步/秒） | 该资源合计 |
|---|---|---:|---:|
| CPU，Full 配置，1 线程 | 36 | 15.2 | 543 |
| CPU，Full 配置，2 线程 | 12 | 17.1 | 201 |
| CPU，Full 配置，4 线程 | 6 | 16.8 | 105 |
| GPU，每卡 1 个 | 1 | 42.2 | 42 |
| GPU，每卡 6 个 | 6 | 18.4 | 111 |
| GPU，每卡 10 个 | 10 | 11.8 | 118 |
| GPU，每卡 16 个 | 16 | 8.1 | 129 |
| CPU，无历史臂（`attr_plain_pert`），1 线程 | 9 | 36.1 | 329 |
| CPU，无历史臂（`attr_nohist`），1 线程 | 6 | 35.1 | 209 |

- 线程数：2 或 4 线程只快 11%–13%，而且同一种子的回合日志与单线程不同（训练轨迹变了）。所以仍然单线程，与任务书和此前全部 CPU 作业一致。
- GPU：单卡的总吞吐约 110–130 步/秒就饱和，每卡超过 8 个作业后单作业比 CPU 还慢。4 张卡最多给约 32 个作业提供与 CPU 相当的速度，改变不了整批的完工时间（带编码器的臂在 CPU 上约 55 小时）。
- 结论：速度上限由单作业速度决定，把 108 个作业同时跑满就是最快；GPU 用来放与 Full 同设备训练更有说服力的两个臂。

**重训的范围与设备**：调度器里尚未完成的 9 个臂共 108 个作业，全部从 0 步训进新的输出根 `/root/sr-attribution/results`。已完成的臂不重训（它们的逐种子数值在 `attribution_verdict.json` 里；检查点没有恢复）。

| 臂 | 作业数 | 设备 | 与此前相比 |
|---|---:|---|---|
| `attr_nopert` | 15 | CUDA | **改了设备**（原为 CPU） |
| `attr_nopriv` | 15 | CUDA | 不变 |
| `attr_labelenc`、`attr_nohist`、`attr_nopert_nobeta`、`attr_plain_beta` | 各 15 | CPU | 不变 |
| nodyn、noprobe 种子 3、4 | 各 6 | CPU | 不变 |
| RMA+ 种子 3、4 | 6 | CPU | 不变 |

- **`attr_nopert` 改到 CUDA 是对原计划的一处偏离**：C1 = Full − `attr_nopert`，Full 是在 CUDA 上训练的归档结果；原来的安排里这一对比两边设备不同。现在 GPU 空着，把它放到 CUDA 上，C1 两边同设备。这一臂的 15 个作业仍只用一种设备；代价是析因表里它与 CPU 训练的 plain 臂设备不同，这一点与 C3 原来的情况相同，由设备对照 `attr_full_cpu` 来量。
- 其余带编码器的臂留在 CPU：GPU 只够两个臂保持不慢于 CPU 的速度；`attr_labelenc`、`attr_nohist` 与 Full 的对比（C9）以及补种子的臂与各自首批的设备差异照旧存在，读数时要写明。

**调度**（`tools/restart_scheduler.sh`，库外）：`--priorities P0-rest,P1,seeds,P2,P2-gpu,P1-late --arms <九个臂> --arm-device attr_nopert=cuda --group-device P2-gpu=cuda --slots 0=8,1=8,2=8,3=8`，`--code-root frozen`（`8010171`），`--code-root-for sr_rma_plus_v2=frozen-c2`（`66fa816`）。01:15:32 启动，108 个训练阶段同时运行：78 个在 CPU 上，30 个在四张卡上（8/8/7/7）。配置哈希与旧容器相同（如 nodyn `e6229050…`、noprobe `1311b5e1…`）。
- 启动后 10 分钟的实测：带编码器的臂每个作业 16.7–17.6 步/秒，无历史的臂 32–33 步/秒；容器占用约 110 核。
- 预计：`attr_nohist`、`attr_plain_beta` 约 26 小时（12-13 凌晨），其余七个臂 47–50 小时（12-14 凌晨到上午）；按上一轮后段降到约 15 步/秒的经验，晚一些的话在 12-14 上午。每个作业训完后由调度器在 CPU 上评估主模式和补评模式。
- 库外脚本和调度器的三处修订（都在 `code` 分支上，有单测）：`--arms` 只跑点名的臂；`--arm-device` 给单个臂指定设备；`--max-cpu auto` 过去从未被解析成数字，第一轮就报错，现在每轮按任务书的规则解析，并把 GPU 作业的 CPU 占用算作本线。启动约半分钟内 `auto` 把 GPU 作业的 CPU 占用当成了别的负载，自动上限一度降到 73，暂停了 5 个作业，随后全部恢复（暂停不丢步）；之后用 `launcher-control.json` 把上限固定为 150（CPU 阶段 118 个）。

**续跑之外自动接上的**
- 各臂的补充评估（`tools/after_arm.py`，库外）：一个臂的全部作业由调度器评完后，对它的检查点补评三个外部扰动网格；带历史表征的臂再加四种表征干预；所有臂再评学习曲线快照。分析根 `analysis/` 从空开始，只装重建后训练的臂。
- 备份（`tools/backup_results.sh`，库外）：每 30 分钟把代码（git bundle）、库外脚本、日志和结果里的小文件（配置、回执、进度、逐回合数据、快照、最终检查点）拷到持久盘 共享持久盘上本人目录下的 `sr-attribution-backup/`（完整路径写在 `tools/backup_results.sh` 里），每 4 小时再拷一次各作业的续训状态。容器再被重建时不会再一次全部丢失。

**尚未做、需要用户决定或后续处理**
- 已完成各臂的检查点与逐回合数据没有恢复。新环境与旧环境逐位一致，在 CPU 上按原种子重训 `attr_plain_pert`、`attr_plain`、`attr_full_cpu`（36 个作业）应当逐位复现原来的检查点，可以当作恢复，同时是一次端到端的复现核对；Full 等 CUDA 训练的档案要重训会挤占 GPU、拖慢在训的臂。是否重训由用户决定。
- 逐位复现尚未在整段训练上核对过：上面两处摘要只覆盖到 23 万步，而且 CUDA 训练的检查点能否在新的容器里逐位复现没有验证。
- 报告程序从逐回合数据出表；已完成各臂的原始数据不在了，最终报告需要改为同时读取 `attribution_verdict.json` 里存档的逐种子数值。这一改动在训练完成前做好。
- 阶段 F 的各项（SPARC 基线、训练范围宽度扫描、敏感性分析、Full 的学习曲线重跑）和 `rma_fixed_long` 上一轮也没有排进调度器，仍未开始。

**12-12 上午的补充（10:05 巡检）**
- 23 万步的位级对照跑完：在 `c7acfe4` 上重跑的 23 万步里，第 186,000 步和第 230,000 步两行的 `episode_return`（3,466.2475842265508、3,467.5936292658325）与旧容器留下的记录逐位相同。两处核对一共覆盖了梯度更新和 20 万步起在线门控的训练路径；CUDA 训练的检查点能否在新的容器里逐位复现没有验证。
- 03:28–04:36 容器配额被别的负载占用，调度器的保护按设计让路：按优先级暂停了 `attr_nohist`（合计 491 个作业·分钟）、`attr_plain_beta`（178）、`attr_nopert_nobeta`（171）的 CPU 作业，单个作业最长暂停约 45 分钟，04:36 全部恢复，没有丢步，GPU 作业未受影响。10:02 容器占用约 108 核，全部是本线的作业。
- 进度（10:02）：全部 108 个作业合计 20.0%；带编码器的臂每个作业 16.4–18.0 步/秒，无历史的臂 31–32 步/秒；无失败的作业。按此速度无历史的臂约在 12-13 凌晨 5 点前后训完，其余七个臂在 12-14 凌晨到上午。
- **报告程序读取存档的逐种子数值**（`report_sr_attribution.py --archived-verdict`，默认读分支上的 `attribution_reports/report/attribution_verdict.json`）：已完成各臂的检查点和逐回合数据不在了，但那份判定文件里留有它们每个种子的全部七项指标。报告程序现在把这些值当作来源为 `archived:verdict-2026-12-10` 的评估读进来；本容器有的评估优先。存档里只有种子平均值的表（外部扰动网格 T6、学习曲线 T7、可解码性、计算量 T5）按原样带过来，一个臂两边都有种子时按种子数合并。报告程序自检：凡是恰好用存档里的那些种子重算出来的行，必须与存档的行相等，否则拒绝出报告——在真实数据上 447 行全部相等，判定门仍是分支 II。回归 27 项通过。
- 补充评估改为自动（`tools/after_arm.py`）：调度器评完一个臂后，自动补评外部扰动网格、表征干预（带历史表征的臂）、学习曲线快照和 z 的可解码性（`tools/z_decode.py`）。
- 12-12 10:25，经用户同意，把分支 `sr-attribution` 上当天的 7 个提交（调度器的三处修订、报告程序读取存档判定文件、实验日志第 17 节）推送到 GitHub；只推这一个分支，`main`、`sr-fixed-ablation` 和各标签都没有改动。令牌仍然只经 `GIT_ASKPASS` 脚本和 `GH_TOKEN` 环境变量传给 git，没有写进文件、远程地址或日志；库外脚本的备份路径不写进这个公开仓库。

**12-12 中午：交接、备份与测速（GPU 服务器，11:10 起）**

- **接手核查（11:13）**：调度器在运行，调度锁在，108 个作业全部在训，零失败，合计 23.0%；不需要接管，也没有启动第二套调度器。`code` 在 `d1cc4c2`、无未提交改动；`frozen` 在 `8010171`，`frozen-c2` 在 `66fa816`，都干净；各标签与运行收据一致（`sr-rma-attribution-v1`、`rma-fixed-v1`、`sr-rma-fixed-ablation-v2` 都指向 `8010171`，`sr-rma-plus-v2` 指向 `66fa816`）。显卡上是 30 个训练进程（8 / 8 / 7 / 7）。环境：Python 3.11.15、torch 2.5.1+cu121、NumPy 1.26.4、MuJoCo 2.3.7、Gymnasium 0.29.2。
- **报告检出固定**：另建一个停在 `d1cc4c2` 的只读检出专门出报告，之后工作分支上的提交不影响报告。两版报告每次写进新目录：`live`（关闭存档回填）的判定门是 `WAITING_FOR_DATA`，缺口 351 项，它不代表本次 108 个作业的计数；`combined` 的判定门是 `READY`、分支 II，缺口 374 项（正式评估 128、补评 86、补充分析 109、可解码性 51）。在 `attr_nopert` 训完之前 C1 没有检验；C2 在 Hopper 上是 +1,185.7（95% 区间 [500.1, 1,871.2]，Holm 校正后 p = 0.0898），另外两个任务不显著，C3 只有 Walker2d 通过（+1,979.2，[1,346.0, 2,612.3]，Holm 校正后 p = 0.0082）。这些数都来自存档的逐种子数值。
- **交接包**（`tools/handoff_gpu.py`，有 15 项单测；格式见 `handoff/README-SR-RMA.md`）：每版写进 `handoff/gpu/<UTC 时间>-<清单摘要>/`，`READY.json` 最后写入。内容是认领台账 `jobs.jsonl`（每个训练种子键一行：归属、状态、当前步数与可恢复步数、提交、配置哈希、设备）、`evaluations.jsonl`、逐键证据层级 `source_coverage.csv`、`gaps.csv`、`fleet_keys.csv`、`gpu_status.md`、两版报告和三份说明。台账共 261 个键：本轮在训 108 个；原件已丢、只剩历史逐种子数值 118 个；从未评估 15 个（`rma_fixed_long` 没有排进过调度器）；等 CPU 侧交付 20 个（原 RMA 15 个，RMA+ 首批 5 个——Hopper s0、s2 和 Walker2d s0–2，H20 上没有评估过这五个）。
- **22 个留守键**（首轮机群交接时留在 H20 上的 MBPO、RMBPO 作业）：21 个未找回——持久盘上没有副本，发布附件里只有交给三台 CPU 节点的 38 个作业的快照，仓库里也没有它们的结果行；MBPO Walker2d s4 按交接由 any3 补跑，归 CPU 侧。
- **备份加固**（`tools/backup_results.sh` 与 `tools/backup_verify.py`）：目标确认是容器外的持久共享盘，不是则拒绝写入。每 30 分钟同步小文件；每次同步后，把每个作业的续训状态按步数另存（每个作业保留最新两份），把新的正式终点连同回执封存一次（权重必须与训练回执的 SHA-256 相同），再对备份里的每个文件计算 SHA-256 并与源文件比对。12:46 的校验：1,075 个文件、27.1 GiB，724 个与源文件相同，120 个的源文件已经往前走，0 个不一致。
- **恢复演练**（`tools/restore_drill.py`，12:26）：每类设备各取一个在训作业，从备份里的副本在隔离目录用冻结程序恢复。CUDA 的 `attr_nopert.hopper.seed0` 和 CPU 的 `attr_labelenc.hopper.seed0` 都能恢复到 600,000 步：状态文件字段齐全，回放缓冲区指针与交互计数一致，全部随机数状态可恢复；正式训练命令各启动两次，都从 600,000 步续到 601,000 步，两次的日志数值相同。已完成权重的演练要等第一个终点封存后才能做。可恢复步数最多落后当前步数约 20 万步（训练代码每 20 万步保存一次）。记录见 `backup_restore.md`。
- **测速**：现在没有空闲的显卡（4 张卡上是 30 个正式作业），CPU 侧的 RMBPO 副本也还没有到，所以“动力学集成拟合上 GPU、SAC 保持 CPU”的隔离对照没有做。先做了现有 Full 配方在 CPU 上的分段计时（第 7,000–12,000 步，17.30 步/秒）：策略更新占 61.7%，编码器更新占 36.1%，动作推理、环境步进和写入回放合计不到 2.1%。由此估计，把编码器更新整体搬走，单作业速度的上限是现在的 1.6 倍。另一项对照没有收益：把 21 个 CPU 作业连同内存限制在同一个插槽上，速度是 16.8 对 17.1 步/秒，已还原。记录见 `speed_ab.md`。
- **丢失原件的重建**：按本轮任务书，本机不整批重训已有历史指标的各臂，所以没有启动重训（用户在今天上午的旧会话里同意过“重训恢复检查点”，这里以任务书为准）。最小重建清单、能否逐位复现和预计成本写在 `rebuild_plan.md`：要让 C1–C9 从逐回合数据复算需要 90 个键，约 3,400 核·小时；其中 60 个原来在 CPU 上训练的键应当可以逐位复现，Full 和 no-beta 各 15 个键是新的运行。
