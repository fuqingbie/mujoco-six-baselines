"""Compare the all-β=1 SR-RMA ablation with the frozen fixed-β Full results."""
from __future__ import annotations

import argparse
from dataclasses import dataclass
from pathlib import Path
import re
import subprocess
from types import SimpleNamespace

import pandas as pd

from . import grids
from .constants import BUDGET_SHARED, EVAL_RESET_SEEDS, TASKS, TRAIN_SEEDS
from .report_sr import (
    LABELS, METRICS, display, interval, json_lines, manifest_key, metric_values, table,
    validate_episodes, write_md,
)
from .run import sr

REPORTS = Path("reports/sr_rma")
NAMES = {"hopper": "Hopper", "halfcheetah": "HalfCheetah", "walker2d": "Walker2d"}
SHA256 = re.compile(r"[0-9a-f]{64}").fullmatch
DEFAULT_FULL_ROOT = Path("/root/mjbexp-sr-rma-fixed-results")


@dataclass(frozen=True)
class Source:
    protocol: str
    algo: str
    mode: str
    tag: str
    commit: str
    config_hash: str
    manifest: str
    freeze: str


def source_at(protocol, algo, commit, config_hash):
    spec = sr.RECIPE_SPECS[protocol]
    return Source(protocol, algo, spec["modes"][algo], spec["tag"], commit, config_hash,
                  f"{spec['manifest']}.jsonl", spec["freeze"])


FULL = source_at(sr.FIXED_PROTOCOL, "sr_full", sr._FROZEN_FULL_BASELINE["commit"],
                 sr._FROZEN_FULL_BASELINE["sr_full_config_hash"])


def frozen_no_beta():
    protocol, algo = sr.NO_BETA_PROTOCOL, sr.NO_BETA_ALGO
    commit = sr.git_rev(f"refs/tags/{sr.NO_BETA_TAG}^{{commit}}")
    args = SimpleNamespace(protocol=protocol, algo=algo, config=None)
    config = sr.configuration(algo, sr._recipe_overrides(args, commit))
    if config["budget"] != BUDGET_SHARED:
        raise ValueError("no-beta recipe does not match the frozen 3M budget")
    return source_at(protocol, algo, commit, sr.config_digest(config))


def receipt_rows(root, source, conditions):
    path = root / REPORTS / source.manifest
    receipts = {}
    for row in json_lines(path):
        algo, task, seed, mode = key = manifest_key(row)
        if source == FULL and algo == "rma_tuned":  # The Full manifest also stores this baseline.
            continue
        if (algo != source.algo or mode != source.mode or task not in TASKS
                or type(seed) is not int or seed not in TRAIN_SEEDS):
            raise ValueError(f"{path}: unexpected formal receipt {key}")
        job = Path("runs", source.protocol, algo, task, f"seed{seed}")
        expected = dict(
            protocol=source.protocol, commit=source.commit, config_hash=source.config_hash,
            state="DONE", eval_grid="test", real_transitions=BUDGET_SHARED,
            n_eval_episodes=len(conditions[task]) * len(EVAL_RESET_SEEDS),
            checkpoint=str(job / "ckpt/final.pt"),
            episodes_file=str(job / f"episodes.{mode}.parquet"),
        )
        for field, value in expected.items():
            if row.get(field) != value:
                raise ValueError(f"{path}: {key} has unexpected {field}: {row.get(field)!r}")
        if (not row.get("started_at") or not row.get("finished_at")
                or not SHA256(str(row.get("checkpoint_sha256", "")))):
            raise ValueError(f"{path}: {key} is missing formal evaluation provenance")
        if (task, seed) in receipts:
            raise ValueError(f"{path}: duplicate formal receipt {key}")
        receipts[task, seed] = row

    freeze = root / REPORTS / source.freeze
    if receipts and (source != FULL or freeze.is_file()):
        metadata = sr.read_json(freeze)
        for field in ("protocol", "tag", "commit"):
            if metadata.get(field) != getattr(source, field):
                raise ValueError(f"{freeze}: frozen {field} does not match the result provenance")
    return receipts


def episode_rows(path, source, task):
    frame = pd.read_parquet(path)
    expected = {"protocol": source.protocol, "algo": source.algo,
                "task": task, "eval_mode": source.mode}
    for field, value in expected.items():
        if field not in frame or frame[field].isna().any() or not frame[field].eq(value).all():
            raise ValueError(f"{path}: invalid episode field {field}")
    if "train_seed" not in frame or not frame["train_seed"].isin(TRAIN_SEEDS).all():
        raise ValueError(f"{path}: unexpected training seed")
    return frame


def collect(roots, source, conditions):
    receipts, complete, incomplete = {}, {}, {}
    for root in roots:
        local = receipt_rows(root, source, conditions)
        if repeats := receipts.keys() & local.keys():
            raise ValueError(f"{source.protocol}: duplicate jobs across result roots: {sorted(repeats)}")
        receipts.update(local)
        for task in TASKS:
            task_receipts = [(seed, row) for (row_task, seed), row in local.items() if row_task == task]
            if not task_receipts:
                continue
            canonical = root / "episodes" / source.protocol / source.algo / task / "episodes.parquet"
            combined = episode_rows(canonical, source, task) if canonical.is_file() else None
            for seed, row in task_receipts:
                shard = root / row["episodes_file"]
                frame = combined[combined["train_seed"].eq(seed)] if combined is not None else pd.DataFrame()
                if frame.empty and shard.is_file():
                    frame = episode_rows(shard, source, task)
                for field in ("checkpoint", "checkpoint_sha256", "config_hash"):
                    if not frame.empty and (field not in frame or frame[field].isna().any()
                                            or not frame[field].eq(row[field]).all()):
                        raise ValueError(f"{source.protocol}/{task}/seed{seed}: episode {field} differs from receipt")
                reason = validate_episodes(frame, conditions[task], train_seeds=(seed,))
                if reason is None:
                    complete[task, seed] = frame
                else:
                    incomplete[task, seed] = reason

    results, vectors = {}, {}
    for task in TASKS:
        ready = [seed for seed in TRAIN_SEEDS if (task, seed) in complete]
        status = {seed: incomplete.get((task, seed), "缺少正式评测回执")
                  for seed in TRAIN_SEEDS if seed not in ready}
        metrics = {}
        if len(ready) == len(TRAIN_SEEDS):
            data = pd.concat([complete[task, seed] for seed in ready], ignore_index=True)
            vectors[task] = metric_values(data)
            metrics = {name: dict(**interval(values), per_seed=values.tolist())
                       for name, values in vectors[task].items()}
        results[task] = dict(completed_seeds=ready, incomplete=status, metrics=metrics)
    return results, vectors


def summarize(no_beta, full, conditions, source):
    results, result_values = no_beta
    controls, control_values = full
    tasks = {}
    for task in TASKS:
        paired = {}
        if task in result_values and task in control_values:
            for metric in METRICS:
                differences = result_values[task][metric] - control_values[task][metric]
                paired[metric] = dict(**interval(differences), per_seed_diff=differences.tolist())
        tasks[task] = dict(no_beta=results[task], full=controls[task], paired=paired,
                           perturbed_conditions=len(conditions[task]) - 1)
    return dict(
        protocol=source.protocol, no_beta_commit=source.commit, no_beta_config_hash=source.config_hash,
        full_commit=FULL.commit, full_config_hash=FULL.config_hash,
        train_seeds=list(TRAIN_SEEDS), eval_reset_seeds=list(EVAL_RESET_SEEDS),
        real_transitions_per_run=BUDGET_SHARED, tasks=tasks,
        expected_per_method=len(TASKS) * len(TRAIN_SEEDS),
        completed_no_beta=sum(len(item["completed_seeds"]) for item in results.values()),
        completed_full=sum(len(item["completed_seeds"]) for item in controls.values()),
        paired_tasks=sum(bool(item["paired"]) for item in tasks.values()),
        complete=all(item["paired"] for item in tasks.values()),
    )


def render(out, result):
    out.mkdir(parents=True, exist_ok=True)
    status = "完整" if result["complete"] else "部分完成"
    expected = result["expected_per_method"]
    lines = [
        "# SR-RMA Full 的无风险对照", "",
        f"正式评测{status}。无风险 {result['completed_no_beta']}/{expected}，"
        f"既有 Full {result['completed_full']}/{expected}，配对任务 {result['paired_tasks']}/{len(TASKS)}。", "",
        "无风险版本训练与推断均使用 β＝1。既有 Full 按冻结配方混合 β 训练，推断使用 β＝0.25。"
        "两者保留动作增益扰动和两项辅助损失，每次训练 300 万环境步。"
        "配对差值反映同时改变训练和推断 β 的整体影响。", "",
        "全网格回报先平均每个扰动格的 30 回合，再等权平均扰动格和训练种子。"
        "名义条件单独统计。各区间为训练种子层的 95% bootstrap CI，"
        "差值区间对相同种子的差值重采样。完整五种子评测后生成对应统计。", "",
        *table(
            ("环境", "扰动格", "无风险进度", "Full 进度", "无风险全网格 ↑", "Full 全网格 ↑", "配对差值"),
            [(NAMES[task], entry["perturbed_conditions"],
              f"{len(entry['no_beta']['completed_seeds'])}/{len(TRAIN_SEEDS)}",
              f"{len(entry['full']['completed_seeds'])}/{len(TRAIN_SEEDS)}",
              display(entry["no_beta"]["metrics"].get("full")),
              display(entry["full"]["metrics"].get("full")), display(entry["paired"].get("full")))
             for task, entry in result["tasks"].items()],
        ),
    ]
    paired_tasks = [(task, row) for task, row in result["tasks"].items() if row["paired"]]
    if paired_tasks:
        lines += ["## 每个训练种子的全网格配对", "", *table(
            ("环境", "种子", "无风险", "Full", "差值（无风险 − Full）"),
            [(NAMES[task], seed, f"{no_beta:,.1f}", f"{full:,.1f}", f"{delta:+,.1f}")
             for task, row in paired_tasks
             for seed, no_beta, full, delta in zip(
                 TRAIN_SEEDS, row["no_beta"]["metrics"]["full"]["per_seed"],
                 row["full"]["metrics"]["full"]["per_seed"], row["paired"]["full"]["per_seed_diff"])],
        )]
        lines += ["## 其他评估指标", "", *table(
            ("环境", "指标", "无风险 ↑", "Full ↑", "配对差值"),
            [(NAMES[task], LABELS[metric], display(row["no_beta"]["metrics"][metric]),
              display(row["full"]["metrics"][metric]), display(row["paired"][metric]))
             for task, row in paired_tasks for metric in METRICS if metric != "full"],
        )]
    path = out / "sr_no_beta_report.md"
    temp = path.with_suffix(".md.tmp")
    write_md(temp, lines)
    temp.replace(path)
    sr.atomic_json(out / "sr_no_beta_report.json", result)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, action="append", required=True,
                        help="No-beta results root. Repeat for disjoint shards.")
    parser.add_argument("--full-root", type=Path, default=DEFAULT_FULL_ROOT,
                        help="Original frozen SR-RMA Full root or a copy of its results.")
    parser.add_argument("--out", type=Path, required=True, help="Directory for Markdown and JSON.")
    args = parser.parse_args(argv)
    try:
        source = frozen_no_beta()
        conditions = {task: grids.grid(task, with_nominal=True) for task in TASKS}
        no_beta = collect(list(dict.fromkeys(p.resolve() for p in args.root)), source, conditions)
        full = collect([args.full_root.resolve()], FULL, conditions)
        render(args.out, summarize(no_beta, full, conditions, source))
    except (KeyError, OSError, TypeError, ValueError, subprocess.CalledProcessError) as exc:
        parser.exit(1, f"{exc}\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
