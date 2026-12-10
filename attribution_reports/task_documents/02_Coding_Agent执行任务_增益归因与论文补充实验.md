# SR-RMA 增益归因与论文补充实验 · Coding Agent 执行任务

> 配套诊断：同目录 `01_问题定位_SR-RMA-Full相对原RMA的增益来源.md`，证据在 `evidence/`。
> 本任务的目标是把 "SR-RMA Full 比原 RMA 高 1.3–1.9 倍" 拆成可写进论文的各项来源，补齐公平基线、机制证据、统计口径和外部有效性。
> 执行原则：
> - 先做零训练诊断，再做训练。
> - 每个新臂只改一处冻结配置。
> - 测试网格只用于最终评估，每个 (臂, 任务, 种子, 模式) 只评一次。
> - 判定规则在启动前写进配方文件。

---

## 0. 现场约束（启动前必读）

| 资源 | 状态（2026-12-07 01:00） | 规则 |
|---|---|---|
| no-beta 正式批次 | launcher PID 3847652，8 个 CUDA 训练加 4 个 CPU 评估 worker，ETA 约 12-08 21:00 | **不得停止、改并发或改其输出根**，等它自动出报告 |
| 两张 H20 | 被 no-beta 占满（97–98%） | no-beta 结束前只用 CPU |
| CPU 配额 | cgroup 94 核，当前实际约 10 核在用 | 新作业一律单线程、`nice -n 10`。同时运行的进程数不超过"空闲核数 × 0.8"，且至少给 no-beta 评估池留 8 核 |
| 六基线 MBPO/RMBPO 进程 | 17 个处于 SIGSTOP（T 状态），属于另一会话的让路冻结 | **不得 CONT 或 kill**，是否恢复由用户决定 |
| 既有结果目录 | `/root/mjbexp-sr-rma-fixed-results`、`/root/mjbexp-sr-rma-ablation-results`、`/root/rma-plus-h20/results`、`/root/mjbexp-sr-rma-results`、`/root/sr-rma-fast-handoff` | **全部只读** |
| GitHub | `fuqingbie/mujoco-six-baselines` | 推送前征得用户同意；不得把 token 写入文件、remote URL 或日志 |

环境变量统一如下：

```bash
export PY=/root/mjbexp/envs/mjb/bin/python
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
export CUDA_MPS_PIPE_DIRECTORY=/tmp/mjb-no-mps MUJOCO_GL=disable
export ATTR=/root/sr-attribution            # 新工作根
export REPO=$ATTR/code                      # 新 checkout
export OUT=$ATTR/results                    # 新正式输出根
export FULL=/root/mjbexp-sr-rma-fixed-results
export ABL=/root/mjbexp-sr-rma-ablation-results
export RMAP=/root/rma-plus-h20/results
export NOBETA=/root/sr-rma-no-beta-h20/results
export RMA_EP=/root/sr-rma-fast-handoff/original-rma-episodes
```

---

## 1. 代码基线

```bash
mkdir -p "$ATTR"
git clone /root/sr-rma-no-beta-h20/code "$REPO"      # 独立 clone，不在运行中的 checkout 上加 worktree
cd "$REPO"
git checkout -b sr-attribution a414a5b4e4a764a37f63d849cf38abc2c1ec8a3f
test -z "$(git status --porcelain)"
OMP_NUM_THREADS=1 "$PY" -m pytest -q tests mujoco_baselines/tests 2>&1 | tail -3   # 基线回归必须全过
```

所有新开关都通过 `cfg.get(key, 默认值)` 读取，**不加进 `SR_RMA_BASE` 或 `RMA`**。否则 Full 的配置哈希 `9a7f0af0…` 和原 RMA 的默认路径会变。

---

## 2. 阶段 A：零训练诊断（立即开始，仅 CPU）

### A0. 新工具 `tools/analyze_existing_ckpt.py`

功能：读取只读结果目录里的已有检查点，在新输出根下做补充评估。

- **输入**：`--source-root`、`--protocol`、`--algo`、`--tasks`、`--seeds`、`--modes`、`--grid test`、`--output-root $ATTR/analysis`、`--workers N`。
- **加载前**：用源目录的 `trained.json` 或 `runs.jsonl` 校验检查点的 SHA-256。不一致就拒绝。
- **输出**：`analysis/<algo>/<task>/seed<N>/episodes.<mode>.parquet`、收据 `evaluation.<mode>.json`（含源 SHA、代码提交、模式、回合数），以及追加式清单 `analysis/analysis_manifest.jsonl`。同一 (algo, task, seed, mode) 重复评估直接拒绝。
- **复现自检**（工具首次运行时必须通过）：用 `betamin` 重评 `FULL` 的 hopper 种子 0，取前 3 个格点。每回合回报必须与存档 `episodes.betamin.parquet` **逐位相等**。

### A1. 同检查点部署模式补评

Full 的 15 个检查点补 `beta1` 和 `gated` 两种模式。`betamin` 已有，直接复用存档。

```bash
"$PY" -B tools/analyze_existing_ckpt.py --source-root "$FULL" --protocol sr_fixed_final \
  --algo sr_full --tasks hopper halfcheetah walker2d --seeds 0 1 2 3 4 \
  --modes beta1 gated --grid test --output-root "$ATTR/analysis" --workers 8
```

nodyn 和 noprobe 的 18 个检查点同样补 `beta1`。用途：给出测试网格上"推理期 β"和"门控"的正式数字，对应设计文档第 12–14 行，零训练成本。门控即使输给固定 β，也作为负结果写进论文。

### A2. 表征干预（区分"适配"和"配方"）

新增 4 个评估模式，作为 adapter 外包装实现，不改 `sr_rma.py` 的推理路径。β 固定为该臂的主模式：β 臂用 0.25，无 β 臂用 1。

| 模式 | z 的取值 | 回答的问题 |
|---|---|---|
| `zfreeze` | 名义条件 30 回合、步数 ≥50 的平均 z，全程常数 | 去掉环境识别后还剩多少 |
| `zzero` | 全零（tanh 有界空间的中心） | 同上，换一个参照点 |
| `zcell` | 两遍评估：第一遍正常运行，得到该格平均 z；第二遍从第 0 步起使用它 | 如果从第一步起就识别准确，还能再好多少 |
| `zshuffle` | 用归一化（质量、摩擦）空间中最远格点的平均 z | 识别错误时会掉多少 |

```bash
for SRC in "$FULL:sr_fixed_final:sr_full:0 1 2 3 4" \
           "$ABL:sr_fixed_ablation:sr_full_nodyn:0 1 2" \
           "$ABL:sr_fixed_ablation:sr_full_noprobe:0 1 2" \
           "$RMAP:sr_rma_plus:sr_rma_plus:0 1 2"; do
  IFS=: read -r ROOT PROTO ALGO SEEDS <<<"$SRC"
  "$PY" -B tools/analyze_existing_ckpt.py --source-root "$ROOT" --protocol "$PROTO" --algo "$ALGO" \
    --tasks hopper halfcheetah walker2d --seeds $SEEDS \
    --modes zfreeze zzero zcell zshuffle --grid test --output-root "$ATTR/analysis" --workers 8
done
```

- RMA+ 在本机只有 halfcheetah 0/1/2 和 hopper 1。工具遇到缺失的检查点时记录缺口并继续。
- no-beta 15 个检查点完成后，追加 `--source-root $NOBETA --protocol sr_no_beta --algo sr_full_nobeta`。

### A3. 表征可解码性

新工具 `tools/z_decode.py`：

- 对每个检查点、每个测试格点，取前 10 个复位种子、步数 ≥50 的 z_t，配上真实的归一化上下文 `((m/m0−1)/0.1, (f−1)/0.1)`。
- 按格点随机二分（种子固定为 0）：一半拟合 ridge 回归，另一半测试。
- 分训练范围内和范围外两组，报告测试 R² 和条件间方差占比（条件间方差 / 总方差）。
- Full、nodyn 的内置 probe 头直接报告其 R²。noprobe、RMA+ 的 probe 头未训练，只报告事后线性 probe 的结果。

### A4. 原 RMA 的上下文敏感度

- 向 CPU 侧索取 15 个最终 `ckpt/expert.pt` 和 `ckpt/final.pt`（原路径 `/data/mujoco-six-fleet/jobs/shared/rma/<task>/seed<N>/`），放到 `$ATTR/inputs/rma-final/`。同时登记每个文件的 SHA-256、所在节点和代码提交。
- 用 `evidence/scripts/rma_encoder_probe.py` 的口径（训练范围角点、极端上下文、打乱观测三种对照下的动作变化）在最终专家上复测。
- 一并核对：HalfCheetah、Walker2d 阶段二的 `phase2_state.pt` 是怎么保存的。full-capacity 的 history 数组为 6.43 GiB，默认 pickle 协议 2 无法保存超过 4 GiB 的对象。写清楚舰队的代码提交，以及阶段二是否完整跑完了 150 万步。
- 拿不到最终检查点时，使用本机 800k–1M 快照的结果，加上既有的 D1/D2 诊断，并在报告中注明。

### A5. 外部有效性（零训练，新的扰动族）

新模块 `mujoco_baselines/envs/perturbed_ext.py`：只用于评估，正式网格代码不动。复用 `evaluate_condition` 的循环。

| 网格 | 设置 | 用途 |
|---|---|---|
| `gain` | 全维执行器增益 g ∈ {0.4, 0.6, 0.8, 1.0, 1.2, 1.4, 1.6}，名义质量和摩擦 | D 训练过的扰动族，作为"主场"对照 |
| `damping` | `dof_damping` × {0.25, 0.5, 1, 2, 4} × 摩擦 {0.5, 1, 2} | 与 D 不同方向的扰动 |
| `gravity` | 重力 z × {0.7, 0.85, 1.0, 1.15, 1.3} × 质量 {0.7, 1, 1.3}·m0 | 与 D 不同方向的扰动 |

每格 30 回合，复位种子 20000–20029，确定性动作。

- 先评 Full（15）、nodyn/noprobe（18）、RMA+（本机 4）。
- 原 RMA 拿到最终检查点后加评。
- 阶段 C 和 D 的新臂训练完成后，作为 `--eval-only` 的附加模式统一补评。

### A6. 统计口径重算（覆盖所有既有表）

新模块 `mujoco_baselines/stats_attr.py`：

- **不同训练之间的比较**（如 Full vs RMA、消融 vs Full、RMA+ vs 任何档案）：Welch t 检验加 95% t 区间。"按种子编号配对"只作描述，不作推断。
- **同一检查点的不同部署或干预**（β1 vs β0.25、z 干预）：配对 t 检验加 95% t 区间，并附逐种子差。
- **种子数 n<5**：不报告百分位 bootstrap 区间。n=3 时它就等于 [min, max]。
- **多重比较**：每张表内对 "任务 × 对比" 做 Holm 校正，报告校正后的 p。
- **跨任务汇总**：以原 RMA 为 0、Full 为 1 做归一化，报告 IQM 和分层 bootstrap（rliable 口径），作为次要指标。
- **每个对比都报告**：全网格、范围外、训练范围内、名义、最差 10%、终止率、回合长度。

重算后的报告写到 `$ATTR/reports/phaseA_existing_tables.md`。需要更正的既有表述：

- RMA+ "β=0.25 − β=1 = +102，CI 刚好不含 0" → 应为 p≈0.19，不显著。
- 消融 "noprobe 一致负向" → 只能写方向一致，区间含 0。
- 主表 "Full − RMA 同种子配对" → 改为 Welch。

### A 阶段验收

- `analysis_manifest.jsonl` 条目数等于计划数。每条回合数为 2,730 / 4,650 / 1,950（扩展网格按其格数计算）。源检查点 SHA 全部复核通过。
- 产出 `phaseA_report.md`，包含 4 张表：部署模式、z 干预、可解码性、外部有效性；外加原 RMA 敏感度一节。

---

## 3. 阶段 B：代码改动、测试与冻结

### B1. `mujoco_baselines/algos/sr_rma.py`

1. **`use_history`**（布尔，默认 True）：
   - 新增 `_Training.encode(hist)`。为 False 时返回 `zeros(B, z_dim)`。`action`、`update_policy`（z 和 z2）、`calibrate`、`SREvalAdapter.act` 一律经过 `encode`。
   - 网络照常构建，保持参数量和初始化路径一致。
   - 为 False 时 `update_encoder` 不更新编码器和 probe。若 `risk == "gated"`，只用 z=0 训练前向预测头，供门控使用；否则整步跳过，`L_dyn`、`L_cons`、`L_probe` 记为 0。
   - `progress.jsonl` 记录 `use_history`。
2. **`critic_context`**（布尔，默认 True，P2 用）：为 False 时，critic 的特权上下文输入置零。
3. **`snapshot_every`**（运行时键，加进 `_signature` 的 runtime 集合，不进入签名）：
   - 每到其整数倍的步数，写 `ckpt/snapshot_<step>.pt`，只含推理状态。复用 `save_policy`；它使用的 calibrate RNG 与训练 RNG 相互独立。
   - 用于学习曲线。
4. 校验：新键必须是布尔或正整数；非法组合（`use_history=False` 且 `detach_pred_grad=True`）直接报错。

### B2. `mujoco_baselines/algos/rma.py`

1. **`context_norm`**（布尔，默认 False）：
   - 为 True 时，专家编码器、critic、阶段二回归目标统一使用 `(c−1)/0.1`。
   - `_NominalExpertAdapter` 对应地把名义上下文从全 1 改为全 0。
2. **`action_pert`、`p_pert`、`gain_low`、`gain_high`**（默认关闭）：
   - 每回合用独立 RNG `seed+7919` 决定是否扰动并抽增益，阶段一、阶段二都生效。
   - 执行 `clip(a⊙g)`，回放和历史里记录策略输出的 `a`。口径与 SR 完全一致。
3. 默认配置下行为必须逐位不变：`tests/test_rma_default_unchanged.py` 必须通过，再加一个 3,000 步的 final.pt SHA 对照。

### B3. 新正式协议

**`sr_attribution`**：新增配方 `configs/sr_rma/attribution_v1.json`，标签 `sr-rma-attribution-v1`。

- 配方写死以下内容：每个臂相对冻结 Full（`9a7f0af0`）的完整覆盖字典、种子 `[0,1,2,3,4]`、评估模式（主模式加补评模式）、第 7 节的对比列表和判定规则。
- `sr.py` 中每个臂各有一个 `_validate_<arm>_overrides`，断言"Full + 本臂差异 = 有效配置"，写法参照 `_validate_no_beta_overrides`。

| 臂 | 相对 Full 的差异 | 析因位置（z / D / β） | 主评估 | 补评 | 优先级 |
|---|---|---|---|---|---|
| `attr_nopert` | `action_pert=False` | 1 / 0 / 1 | betamin | beta1 | **P0** |
| `attr_plain_pert` | `use_history=False, risk="none", gate_train_probability=0.0` | 0 / 1 / 0 | beta1 | — | **P0** |
| `attr_plain` | 上一行加 `action_pert=False` | 0 / 0 / 0 | beta1 | — | **P0** |
| `attr_labelenc` | `detach_pred_grad=True, lambda_probe=1.0, lambda_cons=0.0` | 标签监督编码器 | betamin | beta1 | P1 |
| `attr_nohist` | `use_history=False`（保留 β、门控、D） | 0 / 1 / 1 | betamin | beta1 | P1 |
| `attr_nopert_nobeta` | `action_pert=False, risk="none", gate_train_probability=0.0` | 1 / 0 / 0 | beta1 | — | P2 |
| `attr_plain_beta` | `use_history=False, action_pert=False` | 0 / 0 / 1 | betamin | beta1 | P2 |
| `attr_nopriv` | `critic_context=False` | 无特权训练 | betamin | beta1 | P2 |

已有可复用的臂：

- Full（1/1/1）：`FULL`
- no-beta（1/1/0）：`NOBETA`
- nodyn、noprobe：`ABL`，种子 0–2
- RMA+：本机 4 个，其余在 CPU 侧

**`rma_fixed`**：新增配方 `configs/sr_rma/rma_fixed_v1.json`，标签 `rma-fixed-v1`。

- **DEV 选择**：`context_norm=True, obs_norm=True, batch_size=256`；`adapter_lr ∈ {3e-4, 1e-3}` × `history_length ∈ {30, 50}`；3 个任务 × 种子 100/101，共 24 个作业。选择准则沿用 SR 的 DEV 规则：各任务回报除以原 RMA 开发参照后，取等权均值最大的配置。
- **正式**：`rma_fixed`（DEV 选中的配置）和 `rma_fixed_pert`（加 `action_pert=True`，增益 0.6–1.4，`p_pert=0.5`），种子 0–4，共 30 个作业。
- **P2**：`rma_fixed_long`，阶段一 270 万步加阶段二 30 万步，用于检验两阶段划分本身的代价。

**消融补种子**：配方 `configs/sr_rma/fixed_ablation_v2.json` 只把种子改成 `[3, 4]`，其余与 v1 相同，nodyn 和 noprobe 共 12 个作业。RMA+ 种子 3、4 共 6 个作业。CPU 侧的 RMA+ 分片按 `report_rma_plus --root` 合并。

### B4. 测试（全部新增到 `tests/`）

- `use_history=False`：编码器、probe 的参数梯度恒为 0；actor 和 critic 收到的 z 全为 0；`gated` 时前向头仍有梯度；评估路径首步正常出动作。
- `critic_context=False`：critic 的输出不随上下文变化。
- RMA `context_norm`：专家对上下文的雅可比在初始化时不为 0；阶段二回归目标与归一化一致。
- RMA `action_pert`：执行动作等于 `clip(a⊙g)`；回放里存的是 `a`；默认关闭时逐位不变。
- 每个臂的配方校验：篡改任一字段都会被拒绝。
- `snapshot_every`：开启与关闭时，同种子 3,000 步的 `final.pt` SHA 相同，即快照不影响训练。
- `analyze_existing_ckpt.py`：复现自检；重复条目会被拒绝；SHA 不符会被拒绝。
- `stats_attr.py`：用已知数据核对 Welch、配对 t 和 Holm 的输出。

### B5. 冻结前核验

1. 全量回归通过（`OMP_NUM_THREADS=1`）。
2. **Full 位级不变性**：同配置、同种子，CPU 训练 3,000 步。新 checkout 与 `c7acfe4` 检出的 `final.pt` SHA 必须相等（历史值 `80ee7d4d…`）。原 RMA 默认路径做同样的 3,000 步 SHA 对照。
3. 烟测：每个新臂在独立的 `$ATTR/smoke` 目录跑 9,000 步：6,200 步停下，断点续训到 9,000，再做 CPU 评估 160 回合，结果全为有限值。日志检查以下字段：
   - `attr_plain*`：`L_dyn=L_probe=0`、`beta=1`、`online_gate=false`
   - `attr_nohist`：`L_probe=0`，`L_dyn>0`
   - `attr_labelenc`：`L_probe>0`
4. Dry run：恰好列出计划数量的训练和评估，不含任何已存在的键。
5. 提交、打标签，并把 `attribution_freeze.json` 写入 `$OUT/reports/sr_rma/`。

---

## 4. 阶段 C：P0 归因主实验（45 个作业）

`attr_nopert`、`attr_plain_pert`、`attr_plain` × 3 任务 × 种子 0–4，每个作业 300 万真实步，从零训练。

**设备**：

- no-beta 结束前只能用 CPU。CPU 实测约 16.5 步/秒/作业（DEV 线 84 并发时）。45 个作业同时跑，约 52 小时。plain 臂没有编码器更新，应更快，以实测为准。
- GPU 释放后，未启动的臂可以改到 GPU。实测 4+4 约 250 步/秒。
- **同一臂的 15 个作业必须使用同一种设备**。若某个 SR 臂用了 CPU，追加设备对照：Full 配置在 CPU 上跑 3 任务 × 种子 0–1，共 6 个作业，与 CUDA 的 Full 比较；结论写进报告。

**调度**：

- 用 LPT（最长处理时间优先）派发：按测速估出的单作业耗时从长到短排序，三个臂交错派发。
- 每个作业训练完立刻进入 CPU 评估池，主模式先评，补评模式后评。
- 评估池初始 4 个 worker，有积压且有空闲核时再加。
- 启动前做测速：CPU 在 30/45/60 并发下各跑一次；GPU 沿用 4+4。在 5,000 步预热后，用 7,000–12,000 步的斜率估算整批完工时间，取最早完工的档位。

```bash
cd "$REPO"
"$PY" -B tools/launch_sr_attribution.py formal --priority P0 --python "$PY" \
  --output-root "$OUT" --slots cpu=45 --eval-workers 4            # 预览
nohup "$PY" -B tools/launch_sr_attribution.py formal --priority P0 --python "$PY" \
  --output-root "$OUT" --slots cpu=45 --eval-workers 4 --run \
  >>"$OUT/launcher.log" 2>&1 </dev/null & echo $! >"$OUT/launcher.pid"
```

启动器的实现参照 `tools/launch_sr_no_beta_gpu.py`：`pilot` 和 `formal` 两个子命令；`--slots` 接受 `cpu=N` 或 `<gpu>=N`；同一输出根只允许一个调度器；单个作业失败后继续其余作业；用同版本、同目录重跑时从检查点续训。

**启动回执**：实际进程数与设备、15×3 个不同的训练键，以及每个作业越过 5,000 步后 `progress.jsonl` 中的开关签名（`use_history`、`action_pert`、`beta`、`online_gate`）。

---

## 5. 阶段 D：修复版 RMA 基线（CPU，与阶段 C 并行）

1. DEV 选择 24 个作业，预计不超过 30 小时。batch 256 的 RMA 在 CPU 上约 28 步/秒/作业（DEV 线实测最长约 30 小时；batch 32 约 110 步/秒）。阶段 D 与阶段 C 共用 CPU 并发上限（空闲核数 × 0.8），**C 优先**，D 只用剩余的槽位。
2. **敏感度门**（DEV 结束后判定，结论写入 `rma_fixed_gate.json`）：
   - 对选中配置的 DEV 专家，测训练范围角点间的平均动作变化。≥0.01 记为"上下文通路有效"；否则记为"窄分布下 RMA 的上下文通路本身无信息"。
   - 无论哪种结论都继续正式实验，并在论文里使用该结论。
3. 正式 30 个作业：`rma_fixed`、`rma_fixed_pert`。使用原 RMA 的冻结评估适配器，确定性动作，`--grid test`。
4. 验收：每个检查点的回合数正确，单一提交，配置哈希只有预期的两个；DEV 收据与正式配置一致。

---

## 6. 阶段 E：P1 训练（48 个作业，GPU 释放后开始）

- `attr_labelenc`、`attr_nohist`：各 15 个作业。
- 消融补种子：nodyn、noprobe 各 6 个，RMA+ 6 个。
- 合并 CPU 侧的 RMA+ 分片，得到 hopper 和 walker2d 的完整 5 种子。
- 调度方式同阶段 C，每个臂使用单一设备。GPU 4+4 只够约 8 个作业并行；阶段 C 结束、CPU 空出来后，把未启动的臂整体放到 CPU。
- 阶段 E 的启动不必等第 7 节判定门，可以与阶段 C 的尾部重叠。

---

## 7. 预注册对比与判定门（写进 `attribution_v1.json` 后再启动阶段 C）

主指标为全网格平均回报。每个对比都附带范围外、训练范围内、名义、最差 10%、终止率。检验口径按 A6：

- 跨训练比较用 Welch 检验；
- 同一检查点比较用配对 t 检验；
- 每张表内对 3 任务 × 全部对比做 Holm 校正。

| 编号 | 对比 | 含义 |
|---|---|---|
| C1 | Full − `attr_nopert` | 有适配时 D 的贡献 |
| C2 | `attr_plain_pert` − `attr_plain` | 没有适配时 D 的贡献 |
| C3 | Full − `attr_plain_pert` | **方法自身组件（z + β）在"配方 + D"之上的贡献** |
| C4 | `attr_plain` − 原 RMA | 训练配方（单阶段、batch、归一化）的贡献 |
| C5 | `rma_fixed` − 原 RMA | 修复 RMA 实现带来的变化 |
| C6 | Full − `rma_fixed_pert` | 对等条件下的方法对比（两边都有 D、都用修复后的配方） |
| C7 | Full − no-beta | β 在训练与推理中的总效应 |
| C8 | 同检查点 betamin − beta1；gated − betamin | 推理期 β 的效应；门控的效应 |
| C9 | Full − `attr_nohist`；`attr_labelenc` − Full | z 的效应（β 保持开启）；标签监督 vs 预测监督（P1） |

**判定门 G-P0**（P0 和阶段 D 都完成后执行，结果写入 `reports/sr_rma/attribution_gate.json`）：

- **分支 I（保留方法叙事）**：C3 在至少 2/3 个任务上为正，且 Holm 校正后 p<0.05。
  - P1 正常进行，用 C9 拆分 z、β 和监督类型。
  - 论文主张写为"在相同配方和 D 之下，适配 + 风险组件带来 X"。
- **分支 II（重新定位）**：其他情况。
  - 论文主线改为"窄分布训练下外推能力的来源"，或者以"单阶段配方 + 自扰动 D"为方法核心。
  - SR 组件如实报告为不显著。
  - P1 只保留 `attr_labelenc`（检验 probe 的作用）和消融补种子；资源优先给 A5 的外部有效性和阶段 F 的训练范围宽度扫描。
- **无论哪个分支**：
  - C1、C2 显著时，D 必须写成核心组件，主表必须包含 `rma_fixed_pert` 和 `attr_plain_pert` 这两个带 D 的基线。
  - C6 是论文中"相对 RMA 提升"的唯一合法口径。"相对原 RMA 提升 1.3–1.9 倍"只能作为脚注，写成"相对原实现"。

---

## 8. 阶段 F：P2（按 G-P0 结果和剩余资源取舍）

| 项 | 规模 | 说明 |
|---|---|---|
| 补齐 z × D × β 析因 | `attr_nopert_nobeta`、`attr_plain_beta`，共 30 个作业 | 补全 2³ 析因，可以估计交互项 |
| 无特权 critic | `attr_nopriv`，15 个作业 | 回应"训练用了真实参数"的质疑 |
| SPARC 正式基线 | 15 个作业 | 把 `upstreams/sparc/algorithms/sparc.py` 移植成 `algos/sparc.py`（参照 `rma.py` 的移植方式，修复 reward 广播），使用修复后的配方，可选是否加 D |
| 学习曲线 | 所有新臂启用 `snapshot_every=500000`；另重跑 Full 种子 0–1，共 6 个作业 | 在缩减测试网格上评估快照（每 3 格取 1 格，每格 10 回合），画回报随步数的曲线 |
| 阶段 A 的 RMA 复现修复 | 6 个作业，SPARC 风场环境 | 在 `mjb-reconstruction` 分支修复 `rma_phase1.py:163` 的 `unsqueeze(1)` 广播 bug：目标应为 (B,N)。每任务 1–2 个种子，对照 SPARC 表 5（1,308 / 9,034 / 2,306） |
| 训练范围宽度 | ±30%，臂为 Full、`attr_plain_pert`、`attr_plain`、`rma_fixed`，3 种子，共 36 个作业 | 检验"窄训练、宽测试"这一定位 |
| 敏感性 | DEV，2 种子 | D 的增益范围 {±0.2, ±0.4, ±0.6} × `p_pert` {0.25, 0.5, 1.0}；β_min；λ_probe |
| MBPO/RMBPO 阶段 B | 依赖项 | 本机这些作业处于冻结状态，部分 BLOCKED。由用户决定恢复方式。没有完成就不写 SOTA |

---

## 9. 报告：新模块 `mujoco_baselines/report_sr_attribution.py`

- **输入**：`$OUT`、`$FULL`、`$ABL`、`$RMAP`（含 CPU 分片）、`$NOBETA`、`$RMA_EP`、`$ATTR/analysis`。
- **输入校验**：逐回合数据、收据、清单、检查点 SHA、单一提交、配置哈希集合，复用 `report_sr.validate_episodes`。证据不全的格子留空并注明缺口。
- **输出**：`$ATTR/report/attribution_tables.md` 和 `attribution_verdict.json`，包含：
  - **T1 主表**：原 RMA、`rma_fixed`、`rma_fixed_pert`、（SPARC）、`attr_plain`、`attr_plain_pert`、`attr_nopert`、Full、六基线。列为全网格、范围外、名义、最差 10%、终止率，均为 5 种子均值加 t 区间。
  - **T2 析因与消融**：z × D × β 的各臂；编码器监督四种情况（预测、probe、两者都有、都没有）加标签监督编码器。
  - **T3 部署模式**：同检查点的 β=1 / β=0.25 / gated。
  - **T4 机制**：z 干预、可解码性 R²、原 RMA 与修复 RMA 的上下文敏感度。
  - **T5 计算量**：墙钟、设备、每步样本梯度、参数量。
  - **T6 外部有效性**：gain、damping、gravity 三组网格。
  - **图**：逐格增益热图（每个主要对比一张）、学习曲线、终止率热图。
  - 第 7 节的 C1–C9 结果与判定门结论。

```bash
"$PY" -B -m mujoco_baselines.report_sr_attribution --root "$OUT" --full-root "$FULL" \
  --ablation-root "$ABL" --rma-plus-root "$RMAP" --no-beta-root "$NOBETA" \
  --rma-episodes-root "$RMA_EP" --analysis-root "$ATTR/analysis" --out "$ATTR/report"
```

---

## 10. 交付与验收清单

1. 冻结提交与标签：`sr-rma-attribution-v1`、`rma-fixed-v1`。Full 位级不变、RMA 默认路径不变的证据。全量回归通过的日志。
2. 阶段 A 报告和 `analysis_manifest.jsonl`。
3. 每个正式作业：`trained.json`（提交、配置哈希、300 万步、检查点 SHA）、评估收据和逐回合 parquet；各清单无重复键。
4. `attribution_gate.json`（G-P0）和 `rma_fixed_gate.json`。
5. `attribution_tables.md` 与 `attribution_verdict.json`，含逐种子数值。
6. 在 `EXPERIMENT_LOG.md` 追加：设备、并发、吞吐、故障与重试记录、偏离计划之处及理由。
7. 给用户的回报：每个阶段完成时回报 C1–C9 的读数、判定门结论、未完成项和下一步建议。

---

## 11. 时间与资源估算（以实测为准）

| 阶段 | 规模 | 设备 | 预计时间 |
|---|---|---|---|
| B 代码、测试、冻结 | — | CPU | 0.5–1 天 |
| A 零训练诊断 | 约 140 次全网格评估加扩展网格 | CPU 16 worker | 半天以内（可与 B 并行） |
| C P0 | 45 个作业，1.35 亿步 | CPU（45 并发）；GPU 释放后可转移 | 约 2.2 天 |
| D 修复 RMA | 54 个作业 | CPU（与 C 共用并发上限，C 优先） | 约 2.5 天（DEV 与正式各约 30 小时，与 C 重叠） |
| E P1 | 48 个作业 | GPU 4+4 加 CPU 尾段 | 3–4 天 |
| F P2 | 约 110 个作业 | 视资源而定 | 3–5 天，按需执行 |

时间线：P0 结果最早约 12-10，修复 RMA 约 12-10 至 12-11；P1 约 12-13 至 12-14。

---

## 12. 风险与应对

| 风险 | 应对 |
|---|---|
| 用户恢复了被冻结的六基线进程，CPU 配额下降 | 启动器每 10 分钟读一次实际可用核数，只减少新作业的派发，不杀已在运行的作业；把剩余的臂整体转到 GPU |
| CPU 和 GPU 训练结果存在系统差异 | 每个臂只用一种设备，并用 Full@CPU 设备对照来量化差异 |
| RMA `context_norm` 后仍然塌缩 | 这本身就是结论（窄分布下上下文无信息），按第 5 节第 2 步记录，不再追加调参 |
| `use_history=False` 时门控需要的前向头训练出错 | P0 的 plain 臂使用 `risk="none"`，不依赖门控；`attr_nohist` 属于 P1，用烟测和单测把关 |
| 测试网格被重复使用 | 清单拒绝重复键；所有选择只依据 DEV |
| 运行中的 no-beta 受到干扰 | 阶段 A、C、D 只用 CPU，并给它的评估池留出至少 8 核 |
