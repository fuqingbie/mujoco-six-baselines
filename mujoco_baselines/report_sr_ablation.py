"""Report the fixed-beta SR-RMA ablation comparison on the locked first-batch seeds.

Rows are the original RMA and SR-RMA Full recomputed for train seeds 0-2 from
their existing formal records, plus the two new ablation variants evaluated
under the frozen sr_fixed_ablation protocol. The main metric is the raw mean
return over the full perturbed test grid: per seed, each cell's 30 episodes
are averaged first, cells are combined equal-weight, then seeds 0-2 are
combined equal-weight.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import re

import numpy as np
import pandas as pd

from . import grids
from .constants import BUDGET_SHARED, EVAL_RESET_SEEDS, EXP_ROOT, TASKS, TRAIN_SEEDS
from .report_sr import (
    LABELS, METRICS, REFERENCES, interval, json_lines, manifest_key,
    metric_values, read_episodes, table, validate_episodes, write_md,
)
from .report import lowtail_mean, nominal_mean, ood_mean, seed_cell_mean
from .report_sr_fixed import frozen_digests as fixed_digests
from .run.sr import (
    ABLATION_MODES, ABLATION_PROTOCOL, ABLATION_RECIPE, ABLATION_TRAIN_SEEDS,
    FIXED_PROTOCOL, FIXED_RECIPE, config_digest, configuration,
)

SEEDS = tuple(ABLATION_TRAIN_SEEDS)
ABLATIONS = ("sr_full_nodyn", "sr_full_noprobe")
BASELINE = "sr_full"
METHODS = {
    "rma": "原 RMA（既有正式数据，种子 0–2 复算）",
    "sr_full": "SR-RMA Full（固定 β=0.25，种子 0–2 复算）",
    "sr_full_nodyn": "去掉下一步预测对编码器的监督（固定 β=0.25）",
    "sr_full_noprobe": "去掉质量、摩擦辅助监督（固定 β=0.25）",
}
FIVE_SEED_ARCHIVE = {"sr_full": (2415, 9749, 6000), "rma": REFERENCES["rma"]}
DEFAULT_RECIPE = Path(EXP_ROOT) / ABLATION_RECIPE
DEFAULT_FIXED_RECIPE = Path(EXP_ROOT) / FIXED_RECIPE
DEFAULT_FIXED_ROOT = Path("/root/mjbexp-sr-rma-fixed-results")


def frozen_ablation_digests(path, fixed_recipe=DEFAULT_FIXED_RECIPE):
    """Digests of the two ablation variants plus the reused Full configuration."""
    if not path.is_file():
        return None
    data = json.loads(path.read_text(encoding="utf-8"))
    selected = data["selected"]
    if (data.get("protocol") != ABLATION_PROTOCOL or data.get("fixed_beta") != 0.25
            or data.get("train_seeds") != list(SEEDS)
            or data.get("evaluation_modes") != ABLATION_MODES
            or set(selected) != set(ABLATION_MODES)
            or any(not isinstance(selected[algo], dict) for algo in ABLATIONS)
            or selected["sr_full_nodyn"].get("detach_pred_grad") is not True
            or selected["sr_full_noprobe"].get("lambda_probe") != 0
            or any(selected[algo].get("beta_min") != data["fixed_beta"] for algo in ABLATIONS)):
        raise ValueError(f"{path}: invalid fixed-beta ablation freeze")
    digests = {algo: config_digest(configuration(algo, overrides))
               for algo, overrides in selected.items()}
    baseline = data.get("baseline", {})
    expected = baseline.get("sr_full_config_hash")
    if expected is None or expected != config_digest(
            configuration(BASELINE, json.loads(fixed_recipe.read_text(encoding="utf-8"))
                          ["selected"][BASELINE])):
        raise ValueError(f"{path}: the reused Full configuration hash does not match the frozen recipe")
    return digests, baseline


def read_ablation_manifest(path):
    entries = {}
    if not path.exists():
        return entries
    for row in json_lines(path):
        algo, task, seed, mode = key = manifest_key(row)
        if (row.get("protocol") != ABLATION_PROTOCOL or task not in TASKS or seed not in SEEDS
                or algo not in ABLATION_MODES or mode != ABLATION_MODES[algo]):
            raise ValueError(f"{path}: invalid ablation manifest entry {key}")
        entries.setdefault(key, []).append(row)
    return entries


def read_full_manifest(path, task, full_digest, full_commit):
    """sr_full rows of the frozen fixed protocol for this task and the locked seeds."""
    entries = {}
    for row in json_lines(path):
        algo, row_task, seed, mode = key = manifest_key(row)
        if (row.get("protocol") != FIXED_PROTOCOL or row_task != task or algo != BASELINE
                or mode != "betamin" or seed not in SEEDS or row.get("state") != "DONE"
                or (full_digest is not None and row.get("config_hash") != full_digest)
                or (full_commit is not None and row.get("commit") != full_commit)):
            continue
        entries.setdefault(key, []).append(row)
    return entries


def read_ablation_episodes(roots, output_root, algo, task, manifest):
    data = read_episodes(roots, ABLATION_PROTOCOL, algo, task)
    if data.empty:
        frames = []
        for seed in SEEDS:
            rows = manifest.get((algo, task, seed, ABLATION_MODES[algo]), [])
            if len(rows) != 1:
                continue
            rel = Path("runs", ABLATION_PROTOCOL, algo, task, f"seed{seed}",
                       f"episodes.{ABLATION_MODES[algo]}.parquet")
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
    for field, expected in (("protocol", ABLATION_PROTOCOL), ("algo", algo), ("task", task),
                            ("eval_mode", ABLATION_MODES[algo])):
        if field not in data or not data[field].eq(expected).all():
            raise ValueError(f"{ABLATION_PROTOCOL}/{algo}/{task}: invalid episode field {field}")
    return data


def validate_manifest_rows(data, algo, task, conditions, manifest, freeze_config, mode):
    """Receipt validation over the locked seeds; returns a missing-data reason."""
    keys = [(algo, task, seed, mode) for seed in SEEDS]
    if repeats := [key[2] for key in keys if len(manifest.get(key, ())) > 1]:
        return f"测试清单重复种子 {repeats}"
    if (missing := validate_episodes(data, conditions, train_seeds=SEEDS)) is not None:
        return missing

    expected = len(conditions) * len(EVAL_RESET_SEEDS)
    provenance = set()
    for key in keys:
        seed = key[2]
        records = manifest.get(key, ())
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
        if algo in ABLATIONS and row.get("device") != "cpu":
            return f"种子 {seed} 的正式评估设备不是 CPU"
        seed_rows = data.loc[data["train_seed"].eq(seed)]
        for field in ("config_hash", "checkpoint_sha256", "checkpoint"):
            if field not in seed_rows or not seed_rows[field].eq(row.get(field)).all():
                return f"种子 {seed} 的逐回合 {field} 与测试清单不符"
        provenance.add((cfg, commit))
    if len(provenance) != 1:
        return "三个训练种子的配置或代码版本不一致"
    return None


def task_results(output_root, roots, fixed_root, manifest, frozen):
    result = {}
    notes = []
    digests, baseline_meta = frozen if frozen else (None, {})
    full_digest, full_commit = baseline_meta.get("sr_full_config_hash"), baseline_meta.get("commit")
    for task in TASKS:
        conditions = grids.grid(task, with_nominal=True)

        # Original RMA: existing phase-B formal records, recomputed for seeds 0-2.
        rma = read_episodes(roots, "shared", "rma", task)
        entry = {}
        if rma.empty:
            entry["reason"] = "没有逐回合文件"
        else:
            if set(rma["train_seed"]) == set(TRAIN_SEEDS):
                metrics = metric_values(rma)
                if round(float(metrics["full"].mean())) != REFERENCES["rma"][TASKS.index(task)]:
                    raise ValueError(f"shared/rma/{task}: recomputed full-grid mean "
                                     f"{metrics['full'].mean():.1f} differs from verified baseline "
                                     f"{REFERENCES['rma'][TASKS.index(task)]}")
                entry["archive_check"] = "五种子全网格均值与已核实基线一致"
            else:
                entry["archive_check"] = "原始记录不含完整五种子，仅按种子 0–2 复算"
            sliced = rma[rma["train_seed"].isin(SEEDS)]
            entry["reason"] = validate_episodes(sliced, conditions, train_seeds=SEEDS)
            if entry["reason"] is None:
                entry["values"] = seed_metrics(sliced, "rma", task)
        result[("rma", task)] = entry

        # SR-RMA Full: frozen fixed protocol records, recomputed for seeds 0-2.
        full = read_episodes(roots, FIXED_PROTOCOL, BASELINE, task)
        entry = {}
        if full.empty:
            entry["reason"] = "没有逐回合文件"
        else:
            if full_digest is not None and set(full["config_hash"].unique()) != {full_digest}:
                entry["reason"] = "Full 逐回合配置哈希与冻结值不符"
                entry["archive_check"] = None
            else:
                entry["archive_check"] = "冻结提交与配置哈希与既有 Full 档案一致"
            sliced = full[full["train_seed"].isin(SEEDS)]
            fixed_manifest = read_full_manifest(
                fixed_root / "reports" / "sr_rma" / "fixed_test_eval_manifest.jsonl",
                task, full_digest, full_commit)
            reason = validate_manifest_rows(sliced, BASELINE, task, conditions,
                                            fixed_manifest, full_digest, "betamin")
            if entry.get("reason") is None:
                entry["reason"] = reason
            if entry["reason"] is None:
                entry["values"] = seed_metrics(sliced, BASELINE, task)
        result[(BASELINE, task)] = entry

        # The two ablation variants.
        for algo in ABLATIONS:
            data = read_ablation_episodes(roots, output_root, algo, task, manifest)
            entry = {}
            if data.empty:
                entry["reason"] = "没有逐回合文件"
            else:
                entry["reason"] = validate_manifest_rows(data, algo, task, conditions, manifest,
                                                         digests[algo] if digests else None,
                                                         ABLATION_MODES[algo])
                if entry["reason"] is None:
                    entry["values"] = seed_metrics(data, algo, task)
            result[(algo, task)] = entry
            if entry["reason"] is not None:
                notes.append(f"{METHODS[algo]} · {task}：{entry['reason']}")
        for algo in ("rma", BASELINE):
            if result[(algo, task)]["reason"] is not None:
                notes.append(f"{METHODS[algo]} · {task}：{result[(algo, task)]['reason']}")
    return result, notes


def seed_metrics(data, algo, task):
    """Per-seed metric Series indexed by the locked train seeds, in SEEDS order."""
    funcs = (seed_cell_mean, ood_mean, lowtail_mean, nominal_mean)
    return {metric: fn(data).loc[(algo, task)].reindex(list(SEEDS))
            for metric, fn in zip(METRICS, funcs)}


def per_seed_values(entry, metric="full"):
    values = entry.get("values", {}).get(metric)
    if values is None or len(values) != len(SEEDS) or values.isna().any():
        return None
    return np.asarray(values, dtype=float)


def summarize(result, notes):
    methods = {}
    for algo, name in METHODS.items():
        per_task = methods[algo] = {}
        for task in TASKS:
            entry = result[(algo, task)]
            item = per_task[task] = dict(reason=entry["reason"],
                                         archive_check=entry.get("archive_check"))
            item["per_seed"] = {}
            for metric in METRICS:
                values = per_seed_values(entry, metric)
                item["per_seed"][metric] = None if values is None else values.tolist()
            arrays = per_seed_values(entry)
            if arrays is not None:
                item["full_grid_mean"] = float(arrays.mean())
    paired = {}
    for algo in ABLATIONS:
        per_task = paired[algo] = {}
        for task in TASKS:
            x = per_seed_values(result[(algo, task)])
            y = per_seed_values(result[(BASELINE, task)])
            if x is None or y is None:
                per_task[task] = None
                continue
            diff = x - y
            per_task[task] = dict(per_seed_diff=diff.tolist(), mean=float(diff.mean()),
                                  ci95=interval(diff)["ci95"],
                                  direction=["+" if v > 0 else "-" if v < 0 else "0" for v in diff])
    status = "已完成" if all(result[(a, t)]["reason"] is None for a in METHODS for t in TASKS) \
        else "待完成"
    return dict(protocol=ABLATION_PROTOCOL, fixed_beta=0.25, train_seeds=list(SEEDS),
                status=status, methods=methods, paired_vs_full=paired,
                evidence_gaps=notes,
                five_seed_archive={"sr_full": dict(zip(TASKS, FIVE_SEED_ARCHIVE["sr_full"])),
                                   "rma": dict(zip(TASKS, FIVE_SEED_ARCHIVE["rma"]))})


def recommendation(paired):
    """Whether the first batch already supports a stable reading of both ablations."""
    reasons = []
    for algo in ABLATIONS:
        for task in TASKS:
            entry = paired.get(algo, {}).get(task)
            if entry is None:
                reasons.append(f"{algo}/{task} 缺配对结果")
                continue
            if len(set(entry["direction"])) > 1:
                reasons.append(f"{algo}/{task} 三种子配对差方向不一致")
            if entry["ci95"][0] <= 0 <= entry["ci95"][1]:
                reasons.append(f"{algo}/{task} 配对差 95% 区间含 0")
    return dict(recommended=bool(reasons),
                reason="；".join(reasons) if reasons else
                       "全部任务的三种子配对差方向一致且区间不含 0",
                scope="两个变体 × 三个环境统一补齐种子 3、4，用相同口径生成五种子版本")


def render(out, summary, result):
    lines = ["# SR-RMA 固定 β = 0.25 · 两组消融（首批种子 0–2）", "",
             f"正式数据状态为 **{summary['status']}**。",
             "主指标为全扰动网格原始平均回报：每训练种子先对每格 30 回合取均值，"
             "再对扰动格点等权汇总，最后等权汇总种子 0、1、2。名义条件保留在原始评测记录中。",
             "括号内为该消融与 SR-RMA Full 的同种子配对均值差（消融 − Full）。", ""]
    rows = []
    for algo, name in METHODS.items():
        row = [name]
        for task in TASKS:
            values = per_seed_values(result[(algo, task)])
            cell = "—"
            if values is not None:
                cell = f"{values.mean():,.0f}"
                if algo in ABLATIONS:
                    paired = summary["paired_vs_full"][algo][task]
                    if paired is not None:
                        cell += f"（{paired['mean']:+,.0f}）"
            row.append(cell)
        rows.append(row)
    lines += [*table(("方法", *(f"{t} ↑" for t in TASKS)), rows)]

    lines += ["## 表下说明", ""]
    for algo in ABLATIONS:
        for task in TASKS:
            paired = summary["paired_vs_full"][algo][task]
            if paired is None:
                lines.append(f"- {METHODS[algo]} · {task}：与 Full 的配对差不可用（结果格留空）。")
                continue
            per_seed = " / ".join(f"种子{seed} {diff:+,.0f}"
                                  for seed, diff in zip(SEEDS, paired["per_seed_diff"]))
            n_positive = sum(1 for value in paired["per_seed_diff"] if value > 0)
            lines.append(f"- {METHODS[algo]} · {task}：配对差 {per_seed}；{n_positive}/3 为正。")
    if summary["evidence_gaps"]:
        lines.append("- 证据缺口：" + "；".join(summary["evidence_gaps"]) + "。")
    lines += ["- 五种子档案参考（全网格，五种子等权）：SR-RMA Full 2,415 / 9,749 / 6,000；"
              "原 RMA 1,392 / 7,334 / 3,113。本表两行基准按种子 0–2 复算，"
              "与五种子值存在种子抽样差异。",
              f"- 是否建议补跑种子 3、4：{'是' if summary['extend_to_seeds_3_4']['recommended'] else '否'}"
              f"——{summary['extend_to_seeds_3_4']['reason']}。"]
    lines += ["", "## 逐种子与分组指标（复算用）", "",
              "每格为种子 0/1/2 的指标值。", ""]
    for algo, name in METHODS.items():
        lines += [f"### {name}", ""]
        rows = []
        for metric in METRICS:
            row = [LABELS[metric]]
            for task in TASKS:
                values = per_seed_values(result[(algo, task)], metric)
                row.append("—" if values is None else " / ".join(f"{value:,.0f}" for value in values))
            rows.append(row)
        lines += [*table(("指标", *TASKS), rows)]
    out.mkdir(parents=True, exist_ok=True)
    write_md(out / "sr_fixed_ablation_table.md", lines)
    (out / "sr_fixed_ablation_report.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8",
    )


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-root", type=Path, default=Path(EXP_ROOT))
    parser.add_argument("--fixed-root", type=Path, default=DEFAULT_FIXED_ROOT,
                        help="Root of the frozen sr_fixed_final results reused as the Full baseline")
    parser.add_argument("--rma-episodes-root", type=Path, action="append",
                        help="Root holding shared/rma/<task>/episodes.parquet")
    parser.add_argument("--recipe", type=Path, default=DEFAULT_RECIPE)
    parser.add_argument("--fixed-recipe", type=Path, default=DEFAULT_FIXED_RECIPE)
    parser.add_argument("--report-dir", type=Path)
    args = parser.parse_args(argv)
    out = args.report_dir or args.output_root / "reports" / "sr_rma"
    roots = list(dict.fromkeys(path.resolve() for path in
                               [args.output_root / "episodes", args.fixed_root / "episodes",
                                *(args.rma_episodes_root or [])]))
    manifest_dir = args.output_root / "reports" / "sr_rma"
    try:
        frozen = frozen_ablation_digests(args.recipe, args.fixed_recipe)
        manifest = read_ablation_manifest(manifest_dir / "fixed_ablation_eval_manifest.jsonl")
        result, notes = task_results(args.output_root, roots, args.fixed_root, manifest, frozen)
        summary = summarize(result, notes)
        summary["extend_to_seeds_3_4"] = recommendation(summary["paired_vs_full"])
        render(out, summary, result)
    except (OSError, KeyError, ValueError) as exc:
        parser.exit(1, f"{exc}\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
