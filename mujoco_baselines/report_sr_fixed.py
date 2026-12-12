"""Report the isolated formal comparison between fixed-beta SR-RMA and RMA-tuned."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import re

import pandas as pd

from . import grids
from .constants import BUDGET_SHARED, EVAL_RESET_SEEDS, EXP_ROOT, TASKS, TRAIN_SEEDS
from .report_sr import (
    LABELS, METRICS, REFERENCES, display, interval, json_lines, manifest_key,
    metric_values, read_episodes, table, validate_episodes, write_md,
)
from .run.sr import config_digest, configuration

PROTOCOL = "sr_fixed_final"
MODES = {"sr_full": "betamin", "rma_tuned": "gated"}
METHODS = {"sr_full": "SR-RMA 固定 β = 0.25", "rma_tuned": "RMA-tuned", "rma": "原 RMA"}
DEFAULT_FREEZE = Path(EXP_ROOT) / "configs/sr_rma/fixed_final_v1.json"


def frozen_digests(path):
    if not path.is_file():
        return None
    data = json.loads(path.read_text(encoding="utf-8"))
    selected = data["selected"]
    if (data.get("protocol") != PROTOCOL or data.get("fixed_beta") != 0.25
            or data.get("evaluation_modes") != MODES
            or data.get("train_seeds") != list(TRAIN_SEEDS) or set(selected) != set(MODES)):
        raise ValueError(f"{path}: invalid fixed-beta freeze")
    configs = {algo: configuration(algo, overrides) for algo, overrides in selected.items()}
    if configs["sr_full"]["beta_min"] != 0.25:
        raise ValueError(f"{path}: SR-RMA must use beta_min=0.25")
    return {algo: config_digest(cfg) for algo, cfg in configs.items()}


def read_fixed_manifest(path):
    entries = {}
    for row in json_lines(path):
        algo, task, seed, mode = key = manifest_key(row)
        if (row.get("protocol") != PROTOCOL or task not in TASKS or seed not in TRAIN_SEEDS
                or algo not in MODES or mode != MODES[algo]):
            raise ValueError(f"{path}: invalid fixed formal manifest entry {key}")
        entries.setdefault(key, []).append(row)
    return entries


def read_fixed_episodes(roots, output_root, algo, task, manifest):
    data = read_episodes(roots, PROTOCOL, algo, task)
    if data.empty:
        frames = []
        for seed in TRAIN_SEEDS:
            rows = manifest.get((algo, task, seed, MODES[algo]), [])
            if len(rows) != 1:
                continue
            rel = Path("runs", PROTOCOL, algo, task, f"seed{seed}",
                       f"episodes.{MODES[algo]}.parquet")
            declared = rows[0].get("episodes_file")
            if declared is not None and Path(declared) != rel:
                raise ValueError(f"unexpected episode shard for {algo}/{task}/seed{seed}: {declared}")
            path = output_root / rel
            if path.is_file():
                shard = pd.read_parquet(path)
                if not shard["train_seed"].eq(seed).all():
                    raise ValueError(f"{path}: unexpected training seed")
                frames.append(shard)
        if frames:
            data = pd.concat(frames, ignore_index=True)
    if data.empty:
        return data
    for field, expected in (("protocol", PROTOCOL), ("algo", algo), ("task", task),
                            ("eval_mode", MODES[algo])):
        if field not in data or not data[field].eq(expected).all():
            raise ValueError(f"{PROTOCOL}/{algo}/{task}: invalid episode field {field}")
    return data


def validate_fixed(data, algo, task, conditions, manifest, freeze_config):
    keys = [(algo, task, seed, MODES[algo]) for seed in TRAIN_SEEDS]
    if repeats := [key[2] for key in keys if len(manifest.get(key, ())) > 1]:
        return f"测试清单重复种子 {repeats}"
    if missing := validate_episodes(data, conditions):
        return missing

    expected = len(conditions) * len(EVAL_RESET_SEEDS)
    provenance = set()
    for key in keys:
        seed = key[2]
        records = manifest.get(key)
        if not records:
            return f"缺少种子 {seed} 的测试清单记录"
        row = records[0]
        if (row.get("state") != "DONE" or row.get("eval_grid") != "test"
                or row.get("real_transitions") != BUDGET_SHARED
                or row.get("n_eval_episodes") != expected
                or not row.get("started_at") or not row.get("finished_at")):
            return f"种子 {seed} 的清单状态、回合数、预算或时间戳不完整"
        digests = (row.get("config_hash"), row.get("checkpoint_sha256"), row.get("commit"))
        patterns = (r"[0-9a-f]{64}", r"[0-9a-f]{64}", r"(?:[0-9a-f]{40}|[0-9a-f]{64})")
        if any(not isinstance(digest, str) or not re.fullmatch(pattern, digest)
               for digest, pattern in zip(digests, patterns)):
            return f"种子 {seed} 的配置、检查点或代码哈希缺失"
        cfg, checkpoint, commit = digests
        if freeze_config is not None and cfg != freeze_config:
            return f"种子 {seed} 的配置与冻结文件不符"
        seed_rows = data.loc[data["train_seed"].eq(seed)]
        for field in ("config_hash", "checkpoint_sha256", "checkpoint"):
            if field not in seed_rows or not seed_rows[field].eq(row.get(field)).all():
                return f"种子 {seed} 的逐回合 {field} 与测试清单不符"
        provenance.add((cfg, commit))
    if len(provenance) != 1:
        return "五个训练种子的配置或代码版本不一致"
    return None


def task_results(output_root, roots, manifest, frozen):
    result = {}
    for idx, task in enumerate(TASKS):
        conditions = grids.grid(task, with_nominal=True)
        baseline = read_episodes(roots, "shared", "rma", task)
        if (missing := validate_episodes(baseline, conditions)) is not None:
            result[("rma", task)] = dict(reference=REFERENCES["rma"][idx], reason=missing)
        else:
            metrics = metric_values(baseline)
            if round(float(metrics["full"].mean())) != REFERENCES["rma"][idx]:
                raise ValueError(f"shared/rma/{task}: recomputed full-grid mean differs from verified baseline")
            result[("rma", task)] = dict(values=metrics, reason=None)
        for algo in MODES:
            data = read_fixed_episodes(roots, output_root, algo, task, manifest)
            missing = validate_fixed(data, algo, task, conditions, manifest, frozen[algo] if frozen else None)
            result[(algo, task)] = (dict(reason=missing) if missing else
                                    dict(values=metric_values(data), reason=None))

    # Every formal job shares one code version and one configuration per algorithm.
    commits = {row.get("commit") for rows in manifest.values() for row in rows
               if row.get("state") == "DONE"}
    for algo in MODES:
        configs = {row.get("config_hash") for key, rows in manifest.items() for row in rows
                   if key[0] == algo and row.get("state") == "DONE"}
        if len(configs) > 1 or len(commits) > 1:
            for task in TASKS:
                if result[(algo, task)]["reason"] is None:
                    result[(algo, task)] = dict(reason="正式任务之间的配置或代码版本不一致")
    return result


def summarize(result, freeze_available):
    methods, comparisons = {}, {}
    for algo in METHODS:
        metrics = methods[algo] = {}
        for task in TASKS:
            entry = result[(algo, task)]
            values = entry.get("values")
            source = ("逐回合复算" if values is not None else
                      "既有已核实均值" if "reference" in entry else "待完成")
            scores = {key: interval(vals) for key, vals in values.items()} if values is not None else {}
            if "reference" in entry:
                scores["full"] = dict(mean=entry["reference"], ci95=None)
            metrics[task] = dict(source=source, reason=entry["reason"], metrics=scores)
    for left, right in (("sr_full", "rma_tuned"), ("sr_full", "rma"), ("rma_tuned", "rma")):
        tasks = comparisons[f"{left}_vs_{right}"] = {}
        for task in TASKS:
            left_entry, right_entry = (result[(algo, task)] for algo in (left, right))
            x, y = left_entry.get("values"), right_entry.get("values")
            if x is not None and y is not None:
                paired = {key: interval(x[key] - y[key]) for key in METRICS}
                tasks[task] = dict(kind="paired", metrics=paired)
            elif x is not None and "reference" in right_entry:
                diff = float(x["full"].mean()) - right_entry["reference"]
                tasks[task] = dict(kind="reference", metrics={"full": dict(mean=diff, ci95=None)})
            else:
                tasks[task] = dict(kind="pending", metrics={})
    return dict(
        protocol=PROTOCOL, fixed_beta=0.25, verified_against_freeze=freeze_available,
        status="待完成" if any(result[(a, t)]["reason"] for a in MODES for t in TASKS) else "已完成",
        methods=methods, comparisons=comparisons,
    )


def render(out, summary):
    lines = ["# SR-RMA 固定 β = 0.25 · 正式对照", "",
             f"正式数据状态为 **{summary['status']}**。",
             "每个训练种子先对每格 30 回合取均值，再在相应格点中等权汇总。"
             "区间为五个训练种子 10,000 次 bootstrap 的 95% 区间。", ""]
    if not summary["verified_against_freeze"]:
        lines += ["配置冻结文件缺失。配置一致性按独立正式协议的测试清单核验。", ""]
    methods = summary["methods"]
    for metric in METRICS:
        rows = []
        for algo, name in METHODS.items():
            row = [name]
            for task in TASKS:
                entry = methods[algo][task]
                score = entry["metrics"].get(metric)
                if score is not None:
                    row.append(display(score))
                elif entry["source"] == "既有已核实均值":
                    row.append("—（缺逐回合数据）")
                else:
                    row.append(f"待完成（{entry['reason']}）")
            rows.append(row)
        lines += [f"## {LABELS[metric]}", "", *table(("方法", *TASKS), rows)]
    lines += ["## 方法间差值", "",
              "配对比较使用相同训练种子。只取得原 RMA 既有均值时，全网格差值标为参考。", ""]
    for name, tasks in summary["comparisons"].items():
        left, right = name.split("_vs_")
        rows = []
        for metric in METRICS:
            row = [LABELS[metric]]
            for task in TASKS:
                entry = tasks[task]
                score = entry["metrics"].get(metric)
                if score is None:
                    row.append("—")
                elif entry["kind"] == "reference":
                    row.append(f"{score['mean']:+,.0f}（均值参考）")
                else:
                    row.append(display(score))
            rows.append(row)
        lines += [f"### {METHODS[left]} − {METHODS[right]}", "", *table(("指标", *TASKS), rows)]
    out.mkdir(parents=True, exist_ok=True)
    write_md(out / "fixed_main_table.md", lines)
    (out / "fixed_verdict.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8",
    )


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-root", type=Path, default=Path(EXP_ROOT))
    parser.add_argument("--episodes-root", type=Path, action="append",
                        help="Additional episode root, for example a snapshot with shared RMA records.")
    parser.add_argument("--report-dir", type=Path)
    parser.add_argument("--freeze-file", type=Path, default=DEFAULT_FREEZE)
    args = parser.parse_args(argv)
    out = args.report_dir or args.output_root / "reports" / "sr_rma"
    roots = list(dict.fromkeys(path.resolve() for path in
                               [args.output_root / "episodes", *(args.episodes_root or [])]))
    manifest_dir = args.output_root / "reports" / "sr_rma"
    try:
        frozen = frozen_digests(args.freeze_file)
        manifest = read_fixed_manifest(manifest_dir / "fixed_test_eval_manifest.jsonl")
        metrics = task_results(args.output_root, roots, manifest, frozen)
        render(out, summarize(metrics, frozen is not None))
    except (OSError, KeyError, ValueError) as exc:
        parser.exit(1, f"{exc}\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
