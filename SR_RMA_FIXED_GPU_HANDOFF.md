# SR-RMA 固定 β 正式实验 · GPU 节点交接

在双 H20 节点上训练 SR-RMA Full 与 RMA-tuned。每个方法覆盖 Hopper、HalfCheetah 和 Walker2d，使用训练种子 0–4，每个作业使用 300 万个真实环境转移。共 30 个训练作业，90,000,000 个真实转移。训练完成的检查点逐个交给 CPU 评测，GPU 继续训练队列。

## 冻结的实验设置

冻结版本为 `sr-rma-fixed-final-v1`。单作业入口自动读取该提交中的 `configs/sr_rma/fixed_final_v1.json`。

| 方法 | 冻结训练配置 | 正式部署 |
| --- | --- | --- |
| SR-RMA Full | R1 获选配置。 `beta_min=0.25`、`p_beta_one=0.25`、`gate_train_probability=0.5`、`lambda_probe=0.1` | `betamin`，全回合固定 β=0.25 |
| RMA-tuned | 首轮开发获选配置。 `adapter_lr=0.001`、`batch_size=256`、`history_length=30` | 使用冻结适配器策略，评测入口模式字段为 `gated` |

SR-RMA Full 的 β 条件化训练沿用 R1；其中 20 万步后，50% 的训练回合使用训练门控。训练和评测继续使用阶段 B 的 MuJoCo v4 环境及统一预算。正式评测每格 30 回合，复位种子 20000–20029，每任务另评一个名义条件。Hopper、HalfCheetah、Walker2d 每个检查点分别输出 2,730、4,650、1,950 回合，总计 93,300 回合。

## 启动前检查与并发实测

把交接分支或 Git bundle 克隆到独立目录。下例通过 bundle 建立 checkout，亦可把 `BUNDLE` 换成包含分支和 tag 的 Git 仓库地址。

```bash
BUNDLE=/path/to/sr-rma-fixed-final.bundle
git clone -b sr-rma-fixed-final "$BUNDLE" /root/mjbexp-sr-rma-fixed-final
cd /root/mjbexp-sr-rma-fixed-final
git checkout --detach sr-rma-fixed-final-v1
git status --short
git rev-parse HEAD

MJB_PY=/root/mjbexp/envs/mjb/bin/python
OUT=/root/mjbexp-sr-rma-fixed-results
PILOT=/root/mjbexp-sr-rma-fixed-pilots
GPU_IDS=0,1
test -x "$MJB_PY"
"$MJB_PY" -c 'import gymnasium, mujoco, numpy, pandas, pyarrow, torch; print(torch.__version__, torch.version.cuda, gymnasium.__version__, mujoco.__version__)'
nvidia-smi --query-gpu=index,uuid,name,memory.used,memory.total,utilization.gpu --format=csv
df -h /root
```

将 `GPU_IDS` 设为 GPU 节点已分配的两张卡，推荐使用 `nvidia-smi` 中的 UUID。为当前正式实验和试跑分别使用上面的独立输出根目录。原基线和正在运行的 R2 仍由各自的代码与调度管理。

先在这两张卡做 1、2 作业/卡的训练吞吐试跑。基准在 5,000 步随机预热之后测量，同批比较用相同任务和匹配算法。同步观察显存、CPU 配额和原有作业的速度。

```bash
"$MJB_PY" tools/benchmark_sr_fixed_cuda.py --python "$MJB_PY" \
  --output-root "$PILOT" --devices "$GPU_IDS" --per-gpu 1,2
```

如果 2 作业/卡提高了整机真实转移每秒数且仍有显存与 CPU 余量，可在另一个试跑目录上增加 4 作业/卡。以**两卡合计真实转移每秒数**选择正式并发度，记录显存峰值和已分配 CPU 资源。试跑使用开发协议和单独检查点，正式作业从种子 0–4 独立启动。

## 正式运行

把 `PER_GPU` 改成实测选定的 1、2 或 4。CPU 评测池默认两个单线程作业，根据节点剩余 CPU 配额调整 `EVAL_WORKERS`。CUDA 训练作业和 CPU 评测作业分别绑定资源，均以 `nice -n 10` 启动。建议在 GPU 节点持久终端中留下总日志。第一条启动器命令只展示计划，带 `--run` 的命令才提交。

```bash
PER_GPU=2
EVAL_WORKERS=2
"$MJB_PY" tools/launch_sr_fixed_final.py --devices "$GPU_IDS" \
  --per-gpu "$PER_GPU" --eval-workers "$EVAL_WORKERS" --output-root "$OUT"

mkdir -p "$OUT"
set -o pipefail
"$MJB_PY" tools/launch_sr_fixed_final.py --devices "$GPU_IDS" \
  --per-gpu "$PER_GPU" --eval-workers "$EVAL_WORKERS" --output-root "$OUT" --run \
  2>&1 | tee -a "$OUT/launcher.log"
```

启动器验证干净的 tag checkout、可见设备和 CUDA 算子。每个训练进程使用 `--train-only`。正常退出后，其 `--eval-only` 作业立刻进入独立 CPU 队列。正式结果根目录只需启动一个调度器。源码、配置或结果检查失败时，先看对应日志，继续使用同一 tag 和输出根目录续训。已启动的训练与可用的 CPU 评测可以继续结束，训练错误会暂停派发后续训练。正式评测中途中断时，保留原评测收据并检查逐回合文件和清单，由负责人核对后处理。

## 验收与汇总

每个作业的训练和评测日志在 `$OUT/launcher-logs/`。训练收据和状态在 `$OUT/runs/sr_fixed_final/<algo>/<task>/seed<N>/`。核对 30 个不同的作业均训练满 300 万步，并在 `$OUT/reports/sr_rma/fixed_test_eval_manifest.jsonl` 中各有一条正式评测记录。逐回合数据位于 `$OUT/episodes/sr_fixed_final/`。

交接 ZIP 如包含 `original-rma-episodes`，将解压后的目录传给报告器，以复算原 RMA 成绩和同训练种子配对区间。

```bash
ORIGINAL_RMA_EPISODES=/path/to/extracted/original-rma-episodes
if [ -d "$ORIGINAL_RMA_EPISODES/shared/rma" ]; then
  "$MJB_PY" -m mujoco_baselines.report_sr_fixed --output-root "$OUT" \
    --episodes-root "$ORIGINAL_RMA_EPISODES"
else
  "$MJB_PY" -m mujoco_baselines.report_sr_fixed --output-root "$OUT"
fi
```

报告输出 `$OUT/reports/sr_rma/fixed_main_table.md` 和 `fixed_verdict.json`，附上正式清单、两个方法的完成种子数、tag SHA、两卡合计吞吐和实际训练设备一起回传。
