# SR-RMA 归因轮的交接包

GPU 服务器与 CPU 侧互相交付结果时使用同一种目录结构。这里放 GPU 服务器的包；CPU 侧的包在 `handoff/cpu/`。两端的任务书约定见 `attribution_reports/task_documents/`，本轮执行记录见 `../EXPERIMENT_LOG.md` 第 17 节。

## 目录

```
handoff/<producer>/<revision>/
  READY.json          最后写入：版本、节点、代码提交、各状态的作业数、文件数
  SHA256SUMS          包内每个文件的 SHA-256
  jobs.jsonl          认领台账：每个训练种子键一行
  evaluations.jsonl   每一项已封存或只有存档记录的评估一行
  source_coverage.csv 每个键的证据层级
  gaps.csv            缺口表
  fleet_keys.csv      首轮机群交接的 60 个键现在各自的归属
  gpu_status.md       服务器状态（九个臂、设备与配额、可恢复步数、备份）
  live/               只用本容器数据的报告
  combined/           本容器数据优先、缺失处用存档逐种子数值补足的报告
  backup_restore.md   备份与恢复演练
  speed_ab.md         测速记录
```

- `producer` 是 `gpu` 或 `cpu`。`revision` 由 UTC 时间和文件清单的摘要组成，内容不同则版本不同。
- 两个报告版本各含 `attribution_tables.md`、`attribution_verdict.json`、`attribution_gate.json`。
- 原始文件（逐回合数据、权重）体积大，不放进仓库。需要交付时作为发布附件（与 `handoff-20261119-01` 相同的做法）或离线包提供，名称和 SHA-256 写在 `READY.json` 的 `payload` 一栏。
- 令牌、密钥和带凭据的日志不进包。

## 验收

```
cd handoff/gpu/<revision> && sha256sum -c SHA256SUMS
```

接收方重算哈希，并核对 `READY.json` 里的文件数。验收结果写到 `handoff/acks/<producer>/<revision>.json`，逐键写明接收、缺件或冲突。接收方对对方的包只有读取和验收的权限。

重复导入同一版本不应新增任何一行：导入按训练主键、评估模式和检查点的 SHA-256 去重，同一主键的更高版本只更新状态。

## 字段

**`jobs.jsonl`**，每个训练种子键一行。训练主键是 `cohort, protocol, algo, task, train_seed`；重启或迁机不改变主键，另记 `attempt`。

| 字段 | 含义 |
|---|---|
| `cohort` | 批次。本轮都是 `attribution`（原实验）；CPU 独立复验、阶段 F、DEV 和测速另用别的批次名 |
| `owner`、`node` | 现在由哪一端、哪台机器负责 |
| `state`、`state_label` | `queued` 待派、`training` 训练、`parked` 暂停、`trained` 已训待评、`main_eval_done` 主评完成、`supplementary_done` 补评完成、`sealed` 已封存、`failed` 失败、`archived` 原件已丢只剩历史逐种子数值、`inbound_pending` 等对方交付、`missing` 缺项 |
| `logged_step`、`durable_step` | 日志里的当前步数；最近一份可恢复的续训状态所在的步数 |
| `train_commit`、`config_hash`、`device` | 训练用的代码提交、配置哈希、训练设备 |
| `scored_modes`、`main_mode` | 调度器评估的推理规则，第一个是主评 |
| `evidence`、`items` | 各项评估的证据层级；补评分组的已核实数与计划数 |
| `sealed`、`weight_available` | 权重是否已封存；权重文件是否在本机 |
| `history`、`problems` | 该键在第一个容器里的情况；本次核对发现的问题 |

**`evaluations.jsonl`**，每项评估一行：`checkpoint_step`、`checkpoint_sha256`、`eval_mode`、`kind`、`grid`、`grid_hash`（网格条件的摘要）、`episodes`、`episodes_file`、`receipt`、`source`、`weight_available`。来自存档的行没有回执文件和逐回合文件，相应字段为空，`source` 以 `archived:` 开头。

**`source_coverage.csv`**，每个键一行，逐项给出证据层级：

| 层级 | 含义 |
|---|---|
| `raw_verified` | 回执、逐回合数据与权重链在本机核对过；权重实物是否可复核另见 `weight_available` |
| `archived_seed` | 只有历史逐种子数值 |
| `aggregate_only` | 只有均值 |
| `missing` | 没有数据 |

历史数值只用于标明来源的汇总，不反推回合，不生成回执或权重，也不增加独立样本数。

## 当前进度

最新的版本在 `handoff/gpu/` 下按名字排序的最后一个目录，它的 `gpu_status.md` 是当前状态的说明。
