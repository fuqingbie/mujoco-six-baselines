# SR-RMA GPU 节点交接

在 H20 节点的新工作目录运行 SR-RMA。三个任务沿用 Hopper、HalfCheetah、Walker2d 的阶段 B 环境和真实转移计数。正式训练预算为每作业 300 万步。先完成诊断和烟测，再用独立的开发种子挑配置。G1 和 G2 均通过后，锁定正式版本并启动测试。

## 准备工作

在 GPU 节点准备 `sr-rma-gpu-dev` 分支的独立 checkout。收到 Git bundle 时用以下命令克隆。能访问该分支的仓库时，`git clone` 的来源也可以用仓库地址。

```bash
BUNDLE=/path/to/sr-rma-gpu-dev.bundle
git clone -b sr-rma-gpu-dev "$BUNDLE" /root/mjbexp-sr-rma
cd /root/mjbexp-sr-rma

MJB_PY=/root/mjbexp/envs/mjb/bin/python
OUT=/root/mjbexp-sr-rma-results
mkdir -p "$OUT"
git rev-parse HEAD
test -x "$MJB_PY"
"$MJB_PY" -c 'import gymnasium, matplotlib, mujoco, numpy, pandas, pyarrow, torch; print(torch.__version__, torch.version.cuda, gymnasium.__version__, mujoco.__version__)'
nvidia-smi --query-gpu=index,uuid,name,memory.used,memory.total,utilization.gpu --format=csv
set -o pipefail
"$MJB_PY" -m pytest -q tests mujoco_baselines/tests 2>&1 | tee "$OUT/tests.log"
```

先核实节点现有训练作业和分配给 SR-RMA 的 GPU、CPU 和内存。继续保留 `/root/mjbexp` 下原有训练进程、watchdog 和输出。SR-RMA 子进程使用优先级 `nice -n 10`、单线程数学库和独立日志。CUDA 默认每张显式分配的卡运行一个作业，启动前在每张卡上验证 PyTorch 能执行 CUDA 运算。已有 `CUDA_VISIBLE_DEVICES` 时，GPU 列表必须是其子集。环境缺依赖时在独立环境补齐，并令 `MJB_PY` 指向该环境。

下文示范 `GPU_IDS=0,1`。根据节点已分配的设备 ID 或 UUID 填写。建议在 GPU 节点的持久终端里运行，便于 SSH 断开后查看日志。

## 诊断原 RMA

交接代码附有 `configs/sr_rma/dev_reference.json`，来自原 RMA 的三个任务、每任务五个检查点。需要在 GPU 节点复核时，把三个 CPU 节点的原 RMA 状态、检查点和逐回合评测收齐到只读输入目录，保留各分片的 `jobs/shared/rma/<task>/seed<N>/` 目录层级。脚本通过 `fleet_status.json` 校验实际节点和作业完成状态，并要求三个任务、每任务五个独立种子。

```bash
REPORT="$OUT/reports/sr_rma"
BASE=/path/to/baseline-fleet-snapshots
"$MJB_PY" tools/diag_rma.py \
  --fleet-root "$BASE/any3" --fleet-root "$BASE/any7" --fleet-root "$BASE/any8" \
  --output "$REPORT/diag"
```

产物包括诊断摘要和 `$REPORT/diag/dev_reference.json`。后者提供原 RMA 在三个任务开发网格上的均值，供后续调参排序。用随代码交付的均值也可直接进行后续排序。

## G1 烟测和实测速度

```bash
GPU_IDS=0,1
"$MJB_PY" tools/launch_sr_rma_gpu.py g1 --output-root "$OUT"
"$MJB_PY" tools/launch_sr_rma_gpu.py g1 --devices "$GPU_IDS" \
  --output-root "$OUT" --run
```

- Hopper 的 `sr_full` 和 `rma_tuned` 均用种子 0，逐段推进到 30 万步，每 5 万步在开发网格评一次。RMA 软件预算设为 60 万步，阶段一正好占 30 万步，烟测停止在专家阶段。该组临时分数是固定名义上下文 `[1,1]` 的专家分数。
- HalfCheetah 和 Walker2d 各跑两个方法的种子 0。每作业在 7,500 步保存并退出，恢复到 20,000 步后评估，用于验证训练、保存、恢复及评测链路。
- 进度、开发网格成绩和检查点在 `$OUT/runs/sr_smoke/`。启动记录在 `$OUT/launcher-logs/`，G1 已成功的命令会留下独立收据。进程失败时停止派发新的作业，已经启动的作业继续。排查后在同一版本和输出路径下重跑命令续接。

用同一任务、种子、预算、停止步数和线程数测 CPU 和 CUDA。依次运行，记录主机同一时段的资源占用。以下命令运行 Hopper 20,000 步烟测预算，覆盖 RMA 的两个训练阶段和 SR-RMA 的策略、编码器更新。

```bash
SPEED_ROOT=/root/mjbexp-sr-rma-speed
ONE_GPU="${GPU_IDS%%,*}"
for DEVICE in cpu cuda; do
  for ALGO in sr_full rma_tuned; do
    mkdir -p "$SPEED_ROOT/$DEVICE"
    (
      if [ "$DEVICE" = cpu ]; then
        export CUDA_VISIBLE_DEVICES=
      else
        export CUDA_VISIBLE_DEVICES="$ONE_GPU"
      fi
      export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
      export CUDA_MPS_PIPE_DIRECTORY=/tmp/mjb-no-mps
      time -p nice -n 10 "$MJB_PY" -m mujoco_baselines.run.job \
        sr_smoke "$ALGO" hopper 0 --grid dev --device "$DEVICE" \
        --output-root "$SPEED_ROOT/$DEVICE" --budget 20000 --train-only
    ) >"$SPEED_ROOT/$DEVICE/$ALGO.log" 2>&1 || exit $?
  done
done
```

G1 要求测试通过、烟测无 NaN、`L_dyn` 下降，且 Hopper 上 `sr_full` 在 30 万步处的训练回报达到原 RMA 第一阶段同步数回报的 80%。仓库附带原阶段 B Hopper 种子 0 第一阶段在 30 万步附近的原始日志窗口。阶段二日志和 RMA-tuned 烟测结果各有自己的用途，G1 阈值使用原 RMA 第一阶段记录。

```bash
ORIGINAL_RMA_PROGRESS=configs/sr_rma/original_rma_hopper_seed0_phase1_window.jsonl
G1="$OUT/g1.json"
"$MJB_PY" -m mujoco_baselines.run.sr_g1 \
  --cuda-root "$OUT" --speed-root "$SPEED_ROOT" \
  --original-rma-progress "$ORIGINAL_RMA_PROGRESS" --test-log "$OUT/tests.log" \
  --receipt "$G1"
```

在 `$OUT/EXPERIMENT_LOG.md` 记录 G1 判定、取值窗口、两种设备的实测 SPS、训练与评估用时和正式作业估时。分数阈值取两边截至 30 万步的最后 20 个完整回合。训练估时按 300 万步除以 SPS，另计评估与排队。若失败，保留证据并排查。

## 开发集调参与 G2

DEV 共 96 个训练作业。每个作业跑 300 万步，只在开发网格评测，训练种子为 100、101。

| 方法 | 配置组合 | 任务数 | 种子数 | 作业数 |
| --- | --- | ---: | ---: | ---: |
| SR-RMA Full | `beta_min = 0.25, 0.5` × `lambda_probe = 0, 0.1` | 3 | 2 | 24 |
| SR-RMA Strict | `beta_min = 0.25, 0.5` × `lambda_probe = 0, 0.1` | 3 | 2 | 24 |
| RMA-tuned | `batch_size = 32, 256` × `adapter_lr = 3e-4, 1e-3` × `history_length = 30, 50` | 3 | 2 | 48 |

```bash
REPORT="$OUT/reports/sr_rma"
REFERENCE=configs/sr_rma/dev_reference.json
SELECTION="$OUT/dev-selection.json"
G1="$OUT/g1.json"

"$MJB_PY" tools/launch_sr_rma_gpu.py dev --gate-file "$G1" \
  --output-root "$OUT" --devices "$GPU_IDS" --run

"$MJB_PY" -m mujoco_baselines.run.sr_select \
  --output-root "$OUT" --reference "$REFERENCE" --selection "$SELECTION"

"$MJB_PY" tools/launch_sr_rma_gpu.py dev-controls --gate-file "$G1" \
  --selection-file "$SELECTION" --output-root "$OUT" --devices "$GPU_IDS" --run

"$MJB_PY" -m mujoco_baselines.run.sr_select \
  --output-root "$OUT" --reference "$REFERENCE" --selection "$SELECTION"
```

DEV 控制组用选中的 `sr_full` 检查点评估两个固定 β，共 12 次。若实测 CPU 更快，可以在 GPU 节点为开发和正式阶段使用 CPU，将命令中的 `--devices "$GPU_IDS"` 改为 `--device cpu --workers N`。根据空余核数和内存填 `N`，选定设备与并发度后写入实验日志。去掉 `--run` 可预览命令。

G2 要求选中的 Strict 或 Full 在三个任务开发网格均值上都超过 RMA-tuned，三任务平均相对提升至少 5%。Full 的门控成绩还要在至少两个任务上达到两个固定 β 中的较高分。未通过时最多执行两轮开发集备选。第一轮把 `p_beta_one` 设为 0.25，在 20 万步后将 `gate_train_probability` 设为 0.5。第二轮用 `lambda_probe = 0.3` 和 `history_length = 30`。每轮追加 12 个训练作业和 12 个固定 β 评测，沿用开发任务和种子。仅在上一轮有完整失败判定时提交下一轮。两轮后仍未达标则汇报诊断、开发集结果和失败分析。

```bash
ROUND=1
# 仅在上一轮判定失败时运行。第 1 轮失败后改为 ROUND=2。
PREVIOUS_SELECTION="$SELECTION"
SELECTION="$OUT/dev-selection-$ROUND.json"
"$MJB_PY" tools/launch_sr_rma_gpu.py dev-retry --gate-file "$G1" \
  --selection-file "$PREVIOUS_SELECTION" --retry-round "$ROUND" \
  --output-root "$OUT" --devices "$GPU_IDS" --run
"$MJB_PY" -m mujoco_baselines.run.sr_select \
  --output-root "$OUT" --reference "$REFERENCE" --selection "$SELECTION" \
  --retry-round "$ROUND"
```

## 冻结后启动正式实验

G1 和 G2 都通过后，从开发选择输出将五个方法的冻结配置写入 `mujoco_baselines/config.py` 的 `SR_RMA_SELECTED`。提交并查验冻结配置与开发选择一致。在这个提交上生成正式收据，再创建 `sr-rma-final-v1` tag。

```bash
FINAL_GATE="$OUT/sr-rma-final-gate.json"
FROZEN_COMMIT="$(git rev-parse HEAD)"
"$MJB_PY" -m mujoco_baselines.run.sr_select \
  --output-root "$OUT" --reference "$REFERENCE" --selection "$SELECTION" \
  --retry-round "${ROUND:-0}" --g1-receipt "$G1" --gate "$FINAL_GATE" \
  --frozen-commit "$FROZEN_COMMIT"
test -s "$FINAL_GATE" &&
git tag sr-rma-final-v1 "$FROZEN_COMMIT"

"$MJB_PY" tools/launch_sr_rma_gpu.py final --gate-file "$FINAL_GATE" \
  --output-root "$OUT" --devices "$GPU_IDS" --run
```

正式阶段先运行五个方法 × 三任务 × 五种子共 75 个训练和主评测，随后对 Strict 和 Full 的 30 个检查点运行 60 次固定 β 评测。测试网格每格 30 回合，复位种子 20000–20029。Strict 和 Full 的门控主评测同时记录每格前三回合的轨迹。启动器检查工作区干净、HEAD 与 tag 和收据一致，单作业入口校验参数与已冻结配置一致。运行后核对 `$OUT/reports/sr_rma/test_eval_manifest.jsonl` 和 `$OUT/episodes/sr_final/` 的逐回合记录。发生评测异常时先看清单和已落盘结果，按该作业的错误信息处理；每个方法、任务、种子、模式只允许一条正式评测记录。

在正式门控评测落盘后运行分析。在以下循环选择要分析的正式检查点。另用原 RMA 分片复跑诊断，输出到分析目录。

```bash
for ALGO in sr_strict sr_full; do
  for TASK in hopper halfcheetah walker2d; do
    for SEED in 0 1 2 3 4; do
      "$MJB_PY" tools/analyze_sr_oracle.py "$ALGO" "$TASK" "$SEED" \
        --output-root "$OUT" --gate-file "$FINAL_GATE" --device cpu || exit $?
    done
  done
done

"$MJB_PY" tools/diag_rma.py --test-analysis \
  --fleet-root "$BASE/any3" --fleet-root "$BASE/any7" --fleet-root "$BASE/any8" \
  --output "$REPORT/analysis/rma_diag"
```

正式结果就绪后，汇总原 CPU/GPU 分片的 `episodes/`，用 `mujoco_baselines.report_sr` 生成对比表、消融表、门控表和 SOTA 判定。基线分片只传入互不重叠的作业，防止种子重复。

```bash
"$MJB_PY" -m mujoco_baselines.report_sr \
  --report-dir "$REPORT" --formal-manifest "$REPORT/test_eval_manifest.jsonl" \
  --episodes-root "$OUT/episodes" --episodes-root /path/to/merged-baseline-episodes \
  --cost-manifest "$OUT/runs.jsonl" --runs-root "$OUT/runs"
```

向实验负责人回传 G1/G2 证据、代码提交、实际设备及吞吐、每个任务的完成种子数、正式清单和报告路径。MBPO 或 RMBPO 阶段 B 的完整结果仍缺失时，报告中的 SOTA 判定为暂定。
