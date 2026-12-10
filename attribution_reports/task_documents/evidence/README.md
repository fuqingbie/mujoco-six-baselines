# 证据文件索引（2026-12-07 核查时生成）

所有脚本只读访问既有结果目录，单线程运行（`OMP_NUM_THREADS=1`），未修改任何冻结结果。复跑方式：

```bash
PY=/root/mjbexp/envs/mjb/bin/python
E=/root/code/1117动力学/markdown文件-opus/evidence
cd /tmp && OMP_NUM_THREADS=1 $PY -I $E/scripts/<script>.py [args]
```

| 文件 | 脚本 | 内容 |
|---|---|---|
| `dev_runs.csv` | `scripts/dev_table.py /root/mjbexp-sr-rma-results` | DEV 线全部检查点（sr_full / sr_strict / rma_tuned，种子 100/101，开发网格 16 格×10 回合）逐种子、逐评估模式的网格均值、最差 10%、终止率及关键超参 |
| `rma_encoder_probe.log` | `scripts/rma_encoder_probe.py` | 原 RMA 15 个本地阶段一快照（800k–1M 步）的上下文编码器输出与动作对上下文的敏感度 |
| `learning_curves.log` | `scripts/learning_curves.py` | 等真实步数下的训练回报：原 RMA 阶段一（含特权上下文）vs SR-RMA Full 正式作业中 β=1、无增益扰动、无在线门控的训练回合 |
| `cell_breakdown.log` | `scripts/cell_breakdown.py` | 正式测试网格上 Full − 原 RMA 的增益按质量倍率、摩擦倍率分箱，以及终止率 |
| `zfreeze_seed0.log`、`zfreeze_seed12.log` | `scripts/sr_zfreeze_probe.py <task> <seed> 3` | SR-RMA Full 正式检查点：正常 vs 把 z 冻结为名义条件平均 z（每 3 格取 1 格、每格 10 回合、β=0.25） |
| `zfreeze_rmaplus.log` | `scripts/sr_zfreeze_probe_any.py <task> <seed> 3 /root/rma-plus-h20/code <runs>` | RMA+（去预测梯度+去 probe）GPU 分片检查点的同一检查 |
| `zfreeze_ablations.log` | 同上，代码根 `/root/sr-rma-no-beta-h20/code`，运行根为消融结果目录 | nodyn / noprobe 检查点的同一检查（该日志的 root 字段未区分变体，映射见下表） |

`zfreeze_ablations.log` 行到变体的映射。依据是与正式逐种子成绩的对应关系，以及 nodyn 保留 probe 监督、z 的条件间方差明显更大这一特征：

| 任务·种子 | nodyn（normal → frozen，Δ，条件间方差） | noprobe（normal → frozen，Δ，条件间方差） |
|---|---|---|
| hopper·0 | 3109.5 → 2550.7，−558.8，0.0037 | 1874.4 → 1802.9，−71.5，0.0001 |
| hopper·1 | 3162.8 → 3140.4，−22.4，0.0101 | 3132.2 → 3093.2，−39.0，0.00005 |
| hopper·2 | 2706.8 → 2378.1，−328.8，0.0132 | 2824.1 → 2499.9，−324.2，0.00013 |
| walker2d·0 | 6164.4 → 6151.0，−13.4，0.0069 | 3888.1 → 3663.5，−224.6，0.0009 |
| walker2d·1 | 5683.6 → 5704.7，+21.1，0.0046 | 4842.7 → 4553.9，−288.8，0.0002 |
| walker2d·2 | 4163.0 → 4107.7，−55.4，0.0024 | 5252.1 → 5494.4，+242.3，0.0003 |

这些 z 检查是子网格加少量回合的快速核查，只用于定位问题。正式数字由执行任务书阶段 A 的全网格诊断给出。
