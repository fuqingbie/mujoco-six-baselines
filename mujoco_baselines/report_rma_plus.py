"""Report RMA+ at fixed β=1 and the same-checkpoint βmin control across CPU shards."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import re
import subprocess
from types import SimpleNamespace

from .constants import BUDGET_SHARED, EVAL_RESET_SEEDS, EXP_ROOT, TASKS

PROTOCOL = ALGO = "sr_rma_plus"
TAG = "sr-rma-plus-v1"
SEEDS = (0, 1, 2)
MODES = ("beta1", "betamin")
MANIFEST = Path("reports/sr_rma/rma_plus_eval_manifest.jsonl")
FREEZE = MANIFEST.with_name("rma_plus_freeze.json")
SHA256 = re.compile("[0-9a-f]{64}").fullmatch
PRIOR_LABELS = {"rma": "原 RMA", "sr_full": "SR-RMA Full",
                "sr_full_nodyn": "去掉预测监督", "sr_full_noprobe": "去掉参数辅助监督"}


def frozen_recipe():
    from .run import sr

    commit = sr.git_rev(f"refs/tags/{TAG}^{{commit}}")
    args = SimpleNamespace(protocol=PROTOCOL, algo=ALGO, config=None)
    cfg = sr.configuration(ALGO, sr._recipe_overrides(args, commit))
    if cfg.get("budget") != BUDGET_SHARED:
        raise ValueError("RMA+ formal recipe differs from the shared 3M budget")
    return commit, sr.config_digest(cfg), cfg["beta_min"]


def read_inputs(roots, commit, config, conditions):
    import pandas as pd
    from .report_sr import json_lines, manifest_key
    from .run import sr

    manifest, frames = {}, {task: [] for task in TASKS}
    for root in roots:
        rows = list(json_lines(root / MANIFEST))
        if rows:
            freeze = sr.read_json(root / FREEZE)
            if any(freeze.get(k) != v for k, v in
                   dict(protocol=PROTOCOL, tag=TAG, commit=commit).items()):
                raise ValueError(f"{root}: result root belongs to another frozen protocol")
        local = {}
        for row in rows:
            algo, task, seed, mode = key = manifest_key(row)
            if (algo != ALGO or task not in TASKS or seed not in SEEDS or mode not in MODES
                    or row.get("protocol") != PROTOCOL or row.get("commit") != commit
                    or row.get("config_hash") != config or row.get("device") != "cpu"
                    or row.get("state") != "DONE" or row.get("eval_grid") != "test"
                    or row.get("real_transitions") != BUDGET_SHARED
                    or row.get("n_eval_episodes") != len(conditions[task]) * len(EVAL_RESET_SEEDS)
                    or not row.get("started_at") or not row.get("finished_at")
                    or not SHA256(row.get("checkpoint_sha256", ""))):
                raise ValueError(f"{root}: invalid formal receipt {key}")
            job = Path("runs", PROTOCOL, ALGO, task, f"seed{seed}")
            shard = job / f"episodes.{mode}.parquet"
            checkpoint = job / "ckpt/final.pt"
            if row.get("episodes_file") != str(shard) or row.get("checkpoint") != str(checkpoint):
                raise ValueError(f"{root}: unexpected checkpoint or episode path {key}")
            if key in manifest:
                raise ValueError(f"duplicate formal receipt {key} across result roots")
            local[key] = manifest[key] = row
            if (root / checkpoint).is_file() and sr.sha_file(root / checkpoint) != row["checkpoint_sha256"]:
                raise ValueError(f"{root}: checkpoint has changed {key}")

        for task in TASKS:
            canonical = root / "episodes" / PROTOCOL / ALGO / task / "episodes.parquet"
            if canonical.is_file():
                sources = [(None, canonical)]
            else:
                sources = [(key, root / row["episodes_file"]) for key, row in local.items()
                           if key[1] == task and (root / row["episodes_file"]).is_file()]
            for key, path in sources:
                data = pd.read_parquet(path)
                for field, value in (("protocol", PROTOCOL), ("algo", ALGO), ("task", task)):
                    if field not in data or not data[field].eq(value).all():
                        raise ValueError(f"{path}: unexpected episode field {field}")
                if (not data["eval_mode"].isin(MODES).all() or not data["train_seed"].isin(SEEDS).all()
                        or (key is not None and (not data["train_seed"].eq(key[2]).all()
                                                 or not data["eval_mode"].eq(key[3]).all()))):
                    raise ValueError(f"{path}: unexpected evaluation mode or seed")
                for (seed, mode), subset in data.groupby(["train_seed", "eval_mode"]):
                    entry = local.get((ALGO, task, seed, mode))
                    # The runner publishes the episode table before appending its receipt.
                    # Until then, this block is unavailable for scoring.
                    if entry is None:
                        continue
                    for field in ("checkpoint", "checkpoint_sha256", "config_hash"):
                        if field not in subset or not subset[field].eq(entry[field]).all():
                            raise ValueError(f"{path}: episode {field} differs from receipt for {seed}/{mode}")
                    frames[task].append(subset)
    return manifest, {
        task: pd.concat(parts, ignore_index=True) if parts else pd.DataFrame()
        for task, parts in frames.items()
    }


def paired(left, right):
    from .report_sr import interval

    values = left - right
    return dict(**interval(values), per_seed_diff=values.tolist())


def summarize(manifest, episodes, conditions, commit, config, beta_min):
    from .report_sr import METRICS, interval, metric_values, validate_episodes

    tasks = {}
    for task in TASKS:
        data = episodes[task]
        results, vectors = {}, {}
        for mode in MODES:
            frame = data[data["eval_mode"].eq(mode)] if not data.empty else data
            reason = validate_episodes(frame, conditions[task], train_seeds=SEEDS)
            ready = []
            for seed in SEEDS:
                entry = manifest.get((ALGO, task, seed, mode))
                if entry is None or frame.empty:
                    continue
                subset = frame[frame["train_seed"].eq(seed)]
                if validate_episodes(subset, conditions[task], train_seeds=(seed,)) is None:
                    ready.append(seed)
            stats = {}
            if reason is None:
                vectors[mode] = metric_values(frame)
                stats = {metric: dict(**interval(values), per_seed=values.tolist())
                         for metric, values in vectors[mode].items()}
            results[mode] = dict(reason=reason, complete_seeds=ready, metrics=stats)
        for seed in SEEDS:
            entries = [manifest.get((ALGO, task, seed, mode)) for mode in MODES]
            if all(entries) and (entries[0]["checkpoint_sha256"] != entries[1]["checkpoint_sha256"]
                                 or entries[0]["checkpoint"] != entries[1]["checkpoint"]):
                raise ValueError(f"{task}/seed{seed}: beta1 and betamin used different checkpoints")
        diff = ({metric: paired(vectors["beta1"][metric], vectors["betamin"][metric])
                 for metric in METRICS} if len(vectors) == len(MODES) else {})
        tasks[task] = dict(modes=results, paired_beta1_minus_betamin=diff)
    totals = {mode: sum(len(row["modes"][mode]["complete_seeds"]) for row in tasks.values())
              for mode in MODES}
    return dict(protocol=PROTOCOL, tag=TAG, commit=commit, config_hash=config,
                train_seeds=list(SEEDS), primary_mode="beta1", beta_min=beta_min,
                completed_evaluations=totals, expected_per_mode=len(TASKS) * len(SEEDS), tasks=tasks)


def import_prior(path, summary):
    import numpy as np
    from .report_sr import interval

    if path is None:
        return {}
    prior = json.loads(path.read_text(encoding="utf-8"))
    if (prior.get("protocol") != "sr_fixed_ablation" or prior.get("fixed_beta") != 0.25
            or prior.get("train_seeds") != list(SEEDS)):
        raise ValueError("--prior-report must be the formal fixed ablation JSON for seeds 0–2")
    methods = prior.get("methods")
    if not isinstance(methods, dict) or set(methods) != set(PRIOR_LABELS):
        raise ValueError("--prior-report is missing the native ablation methods")
    result = {}
    for name in PRIOR_LABELS:
        comparison = {}
        for task in TASKS:
            archived = methods[name][task]
            if archived.get("reason") is not None or "per_seed" not in archived:
                continue
            stats = {}
            for metric in ("full", "low_tail"):
                if archived["per_seed"].get(metric) is None:
                    continue
                values = np.asarray(archived["per_seed"][metric], dtype=float)
                if values.shape != (len(SEEDS),) or not np.isfinite(values).all():
                    raise ValueError(f"invalid {name}/{task}/{metric} in prior report")
                if metric == "full" and not np.isclose(
                    values.mean(), archived["full_grid_mean"], rtol=1e-9,
                ):
                    raise ValueError(f"prior mean and per-seed data differ for {name}/{task}")
                now = summary["tasks"][task]["modes"]["beta1"]["metrics"].get(metric)
                stats[metric] = dict(
                    archive=interval(values),
                    paired_beta1_minus_archive=paired(np.asarray(now["per_seed"]), values) if now else None,
                )
            if stats:
                comparison[task] = stats
        if comparison:
            result[name] = comparison
    return result


def render(out, summary):
    from .report_sr import display, table
    from .run import sr

    tasks = summary["tasks"]
    counts = summary["completed_evaluations"]
    expected = summary["expected_per_mode"]
    lines = ["# RMA+ · MuJoCo 正式对照", "",
             f"主结果 β=1 已核验 **{counts['beta1']}/{expected}** 个评测。"
             f"同检查点 β={summary['beta_min']:g} 补评已核验 **{counts['betamin']}/{expected}** 个评测。", "",
             "每个种子在每格运行 30 回合，扰动格点和种子 0–2 分别等权汇总。"
             "低尾按每个种子的最差 10% 扰动格点计算。区间为三种子 bootstrap 95% 区间。", ""]
    for metric, label in (("full", "全网格平均回报"), ("low_tail", "最差 10% 格点平均回报")):
        rows = []
        for task, item in tasks.items():
            values = []
            for mode in MODES:
                row = item["modes"][mode]
                score = row["metrics"].get(metric)
                values.append(display(score) if score else f"待核验（{len(row['complete_seeds'])}/3）")
            matched = item["paired_beta1_minus_betamin"].get(metric)
            delta = display(matched)
            seed_values = " / ".join(f"{x:+,.0f}" for x in matched["per_seed_diff"]) if matched else "—"
            rows.append((task, *values, delta, seed_values))
        lines += [f"## {label}", "", *table(
            ("任务", "β=1", f"β={summary['beta_min']:g}", "β=1 − 补评配对差", "种子 0 / 1 / 2 差值"), rows)]
    if prior := summary.get("prior_ablations"):
        lines += ["## 既有三种子正式档案对比", "",
                  "本轮 RMA+ 在 CPU 训练。档案中的 SR-RMA Full 和两组消融来自 GPU 训练，"
                  "原 RMA 来自既有统一协议档案。配对差按相同种子编号计算。", ""]
        rows = []
        for name, by_task in prior.items():
            for task, block in by_task.items():
                for metric, stats in block.items():
                    rows.append((PRIOR_LABELS[name], task, "全网格" if metric == "full" else "低尾",
                                 display(stats["archive"]), display(stats["paired_beta1_minus_archive"])))
        lines.extend(table(("方法", "任务", "指标", "档案均值", "配对差"), rows))
    out.mkdir(parents=True, exist_ok=True)
    md = out / "rma_plus_main_table.md"
    temp = md.with_suffix(".md.tmp")
    temp.write_text("\n".join(lines).rstrip() + "\n", encoding="utf-8")
    temp.replace(md)
    sr.atomic_json(out / "rma_plus_verdict.json", summary)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", action="append", type=Path, required=True,
                        help="Formal results root. Repeat for disjoint CPU shards.")
    parser.add_argument("--out", type=Path, required=True, help="Directory for the Markdown and JSON.")
    parser.add_argument("--prior-report", type=Path, help="Optional verified sr_fixed_ablation_report.json.")
    args = parser.parse_args(argv)
    try:
        from . import grids

        commit, config, beta_min = frozen_recipe()
        roots = list(dict.fromkeys(path.resolve() for path in args.root))
        conditions = {task: grids.grid(task, with_nominal=True) for task in TASKS}
        manifest, episodes = read_inputs(roots, commit, config, conditions)
        summary = summarize(manifest, episodes, conditions, commit, config, beta_min)
        summary["prior_ablations"] = import_prior(args.prior_report, summary)
        render(args.out, summary)
    except (KeyError, OSError, TypeError, ValueError, subprocess.CalledProcessError) as exc:
        parser.exit(1, f"{exc}\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
