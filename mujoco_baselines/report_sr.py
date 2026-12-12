"""Generate SR-RMA tables from complete, provenance-checked test batches."""
from __future__ import annotations

import argparse
import json
import re
from pathlib import Path

import numpy as np
import pandas as pd

from . import grids
from .config import RMA
from .constants import (
    ALGOS, BUDGET_SHARED, EPISODE_CAP, EVAL_RESET_SEEDS, EXP_ROOT,
    TASKS, TRAIN_SEEDS,
)
from .report import lowtail_mean, nominal_mean, ood_mean, seed_cell_mean

ABLATIONS = ("rma_tuned", "sr_c", "sr_ca", "sr_strict", "sr_full")
CANDIDATES = ("sr_strict", "sr_full")
METRICS = ("full", "ood", "low_tail", "nominal")
LABELS = dict(zip(METRICS, ("全网格", "范围外", "最差 10%", "名义")))
REFERENCES = {
    "rma": (1392, 7334, 3113),
    "qarl": (1373, 5544, 1986),
    "dr_ppo": (1383, 2188, 1339),
    "rarl_ppo": (1167, 2194, 944),
}
FALLBACKS = ("dr_ppo", "rarl_ppo")
PENDING = "待完成"
KEYS = ["train_seed", "condition_id", "eval_seed"]


def json_lines(path: Path):
    if not path.exists():
        return
    with path.open(encoding="utf-8") as stream:
        for line_no, line in enumerate(stream, 1):
            if line.strip():
                try:
                    row = json.loads(line)
                    if not isinstance(row, dict):
                        raise ValueError("expected a record")
                except ValueError as exc:
                    raise ValueError(f"{path}:{line_no}: {exc}") from exc
                yield row


def read_episodes(paths, protocol, algo, task):
    frames = []
    for root in paths:
        folder = root / protocol / algo / task
        for path in sorted(folder.rglob("episodes.parquet")):
            frames.append(pd.read_parquet(path))
    if not frames:
        return pd.DataFrame()
    data = pd.concat(frames, ignore_index=True)
    for column, expected in (("protocol", protocol), ("algo", algo), ("task", task)):
        if column not in data or not data[column].eq(expected).all():
            raise ValueError(f"{folder}: invalid {column}")
    if protocol == "sr_final":
        if "eval_mode" not in data or not data["eval_mode"].isin(
            ("gated", "beta1", "betamin")
        ).all():
            raise ValueError(f"{folder}: invalid formal eval_mode")
        if algo not in CANDIDATES and not data["eval_mode"].eq("gated").all():
            raise ValueError(f"{folder}: unexpected fixed gate evaluation")
    return data


def validate_episodes(data, conditions, train_seeds=TRAIN_SEEDS, reset_seeds=EVAL_RESET_SEEDS):
    """Return a missing-data reason, or raise on ambiguous/invalid observations."""
    if data.empty:
        return "没有逐回合文件"
    by_id = {c["condition_id"]: c for c in conditions}
    values = ("mass_kg", "friction_multiplier", "is_nominal", "is_ood", "condition_str")
    required = {*KEYS, *values, "return", "checkpoint", "length", "terminated", "truncated"}
    if missing := required.difference(data.columns):
        raise ValueError(f"missing episode fields: {sorted(missing)}")
    if data[KEYS].isna().any().any() or data.duplicated(KEYS).any():
        raise ValueError("missing or duplicate (train_seed, condition_id, eval_seed)")
    for column, allowed in zip(KEYS, (train_seeds, by_id, reset_seeds)):
        if not data[column].isin(allowed).all():
            raise ValueError(f"unexpected {column}")
    if data["checkpoint"].isna().any() or data["checkpoint"].eq("").any():
        raise ValueError("missing episode checkpoint")
    if data.groupby("train_seed")["checkpoint"].nunique().gt(1).any():
        raise ValueError("more than one checkpoint for a training seed")
    conditions_table = pd.DataFrame(conditions).set_index("condition_id")
    for column in values:
        expected = data["condition_id"].map(conditions_table[column])
        actual = data[column]
        matches = (np.isclose(actual, expected, atol=1e-9, rtol=0)
                   if column in ("mass_kg", "friction_multiplier") else actual.eq(expected))
        if not matches.all():
            raise ValueError(f"episode metadata differs from locked test grid: {column}")
    if not np.isfinite(data["return"].to_numpy()).all():
        raise ValueError("non-finite episode return")
    if not data["length"].between(1, EPISODE_CAP).all():
        raise ValueError("invalid episode length")
    for column in ("terminated", "truncated"):
        if not data[column].isin((True, False)).all():
            raise ValueError(f"invalid {column}")
    expected = len(train_seeds) * len(conditions) * len(reset_seeds)
    if len(data) != expected:
        per_seed = len(conditions) * len(reset_seeds)
        ready = int(data.groupby("train_seed").size().eq(per_seed).sum())
        return f"{ready}/{len(train_seeds)} 完整种子，{len(data)}/{expected} 回合"
    return None


def metric_values(data):
    funcs = (seed_cell_mean, ood_mean, lowtail_mean, nominal_mean)
    return {
        metric: np.asarray(fn(data).sort_index(), dtype=float)
        for metric, fn in zip(METRICS, funcs)
    }


def interval(values):
    rng = np.random.default_rng(20261118)
    sample = rng.choice(values, (10_000, len(values)), replace=True)
    lo, hi = np.quantile(sample.mean(axis=1), (0.025, 0.975))
    return {"mean": float(np.mean(values)), "ci95": [float(lo), float(hi)]}


def manifest_key(row):
    seed = row.get("train_seed", row.get("seed"))
    return (row.get("algo"), row.get("task"), seed, row.get("eval_mode"))


def formal_manifest(path):
    seen = {}
    for row in json_lines(path):
        algo, task, seed, mode = key = manifest_key(row)
        if (algo not in ABLATIONS or task not in TASKS or seed not in TRAIN_SEEDS
                or mode not in (("gated", "beta1", "betamin") if algo in CANDIDATES else ("gated",))):
            raise ValueError(f"invalid formal manifest key {key}")
        seen.setdefault(key, []).append(row)
    return seen


def formal_batch(data, algo, task, mode, conditions, manifest):
    keys = [(algo, task, seed, mode) for seed in TRAIN_SEEDS]
    duplicates = [key[2] for key in keys if len(manifest.get(key, [])) > 1]
    if duplicates:
        return f"测试清单违规，重复种子 {duplicates}"
    reason = validate_episodes(data, conditions)
    if reason is not None:
        return reason
    expected = len(conditions) * len(EVAL_RESET_SEEDS)
    digests = []
    for key in keys:
        rows = manifest.get(key, [])
        if not rows:
            return f"缺少种子 {key[2]} 的测试清单记录"
        row = rows[0]
        if (row.get("protocol") != "sr_final" or row.get("eval_grid") != "test"
                or row.get("real_transitions") != BUDGET_SHARED):
            return f"种子 {key[2]} 的测试清单协议、网格或预算不符"
        state = row.get("status", row.get("state"))
        if str(state).lower() not in ("done", "completed", "complete", "success"):
            return f"种子 {key[2]} 的测试清单状态为 {state}"
        n = row.get("n_eval_episodes", row.get("episode_count", row.get("n_episodes")))
        checkpoint = row.get("checkpoint_sha256")
        config = row.get("config_sha256", row.get("config_hash"))
        code = row.get("code_sha", row.get("commit", row.get("git_sha")))
        started = row.get("started_at", row.get("started", row.get("start_time")))
        finished = row.get("finished_at", row.get("finished", row.get("end_time")))
        digests_valid = all(isinstance(d, str) and re.fullmatch(pattern, d) for d, pattern in
                            ((checkpoint, r"[0-9a-f]{64}"), (config, r"[0-9a-f]{64}"),
                             (code, r"[0-9a-f]{40,64}")))
        if n != expected or not digests_valid or not started or not finished:
            return f"种子 {key[2]} 的测试清单回合数或溯源字段缺失"
        seed_data = data.loc[data["train_seed"].eq(key[2])]
        for field, expected_hash in (("checkpoint_sha256", checkpoint), ("config_hash", config)):
            if field not in seed_data or not seed_data[field].eq(expected_hash).all():
                return f"种子 {key[2]} 的逐回合 {field} 与测试清单不符"
        if mode != "gated":
            gated = manifest.get((*key[:3], "gated"), [])
            if len(gated) != 1 or gated[0].get("checkpoint_sha256") != checkpoint:
                return f"种子 {key[2]} 的门控模式没有使用同一检查点"
        digests.append((config, code))
    if len(set(digests)) != 1:
        return "五个种子的配置或代码 SHA 不一致"
    return None


def display(stat, digits=0):
    if stat is None:
        return "—"
    mean, ci = stat["mean"], stat["ci95"]
    if ci is None:
        return f"{mean:,.0f}（未从逐回合数据复算）"
    return f"{mean:,.{digits}f} [{ci[0]:,.{digits}f}, {ci[1]:,.{digits}f}]"


def table(headers, rows):
    return ["| " + " | ".join(headers) + " |", "|" + "---|" * len(headers),
            *("| " + " | ".join(map(str, row)) + " |" for row in rows), ""]


def write_md(path, lines):
    path.write_text("\n".join(lines).rstrip() + "\n", encoding="utf-8")


def stats_for(entries, key, metric):
    entry = entries.get(key, {})
    values = entry.get("metrics", {}).get(metric)
    if values is not None:
        return interval(values)
    fallback = entry.get("fallback")
    if metric == "full" and fallback is not None:
        return {"mean": float(fallback), "ci95": None}
    return None


def verdict(entries):
    result = {}
    for candidate in CANDIDATES:
        tasks = {}
        missing = []
        for task in TASKS:
            subject = (candidate, task, "gated")
            rival = ("rma", task, "gated")
            row = tasks[task] = {}
            for metric in METRICS:
                score = stats_for(entries, subject, metric)
                algorithms = ("rma",) if metric == "nominal" else ALGOS
                competitors = {algo: stats_for(entries, (algo, task, "gated"), metric)
                               for algo in algorithms}
                absent = [algo for algo, stat in competitors.items() if stat is None]
                ranked = [(name, stat["mean"]) for name, stat in competitors.items() if stat]
                best = max(ranked, key=lambda item: item[1]) if ranked else None
                threshold = None if best is None else best[1] * (0.95 if metric == "nominal" else 1)
                own = score["mean"] if score else None
                if own is None or threshold is None:
                    passed = None
                else:
                    reached = own > threshold if metric == "full" else own >= threshold
                    passed = None if reached and absent else reached
                row[metric] = {
                    "passed": passed, "candidate": own, "threshold": threshold,
                    "strongest_available_baseline": best[0] if best else None,
                    "missing_baselines": absent,
                }
                if own is None or absent:
                    missing.append(f"{task}/{metric}")
            left = entries.get(subject, {}).get("metrics", {}).get("full")
            right = entries.get(rival, {}).get("metrics", {}).get("full")
            paired = interval(left - right) if left is not None and right is not None else None
            row["paired_delta_vs_rma"] = {
                "passed": paired["ci95"][0] > 0 if paired else None, "delta": paired,
            }
        checks = [check["passed"] for row in tasks.values() for check in row.values()]
        absent_models = [f"{algo}/{task}" for algo in ("mbpo", "rmbpo") for task in TASKS
                         if not entries.get((algo, task, "gated"), {}).get("metrics")]
        hopper = stats_for(entries, (candidate, "hopper", "gated"), "full")
        result[candidate] = {
            "status": ("暂定" if absent_models or not any(v is not None for v in checks)
                       else "未达到" if False in checks else "暂定" if missing or None in checks
                       else "达到"),
            "tasks": tasks,
            "missing_shared_model_baselines": absent_models,
            "missing_comparison_inputs": missing,
            "author_hopper_reference": {
                "score": hopper["mean"] if hopper else None, "threshold": 1945,
                "passed": hopper["mean"] > 1945 if hopper else None,
            },
        }
    return result


def render_tables(out, entries):
    methods = (*ALGOS, "rma_tuned", *CANDIDATES)
    intro = ("每格先对 30 回合取均值，再在同一种子内对格点等权汇总。"
             "报告 5 个训练种子均值和种子层级 bootstrap 95% 区间。")
    lines = ["# SR-RMA 与统一协议基线", "", intro, ""]
    for metric in METRICS:
        rows = []
        for algo in methods:
            row = [algo]
            for task in TASKS:
                key = (algo, task, "gated")
                stats = stats_for(entries, key, metric)
                entry = entries.get(key, {})
                if stats is not None:
                    row.append(display(stats))
                elif entry.get("fallback") is not None:
                    row.append("—（缺逐回合数据）")
                else:
                    row.append(f"{PENDING}（{entry['reason']}）")
            rows.append(row)
        lines += [f"## {LABELS[metric]}", "", *table(("方法", *TASKS), rows)]
    lines += ["## 作者权重复测 · 阶段 A", "",
              "训练配方与预算各异。Walker2d 使用作者的 80 格网格。",
              "", *table(("方法", *TASKS), [("MBPO", 1478, 6562, 1820),
                                           ("RMBPO", 1945, 6043, 2399)])]
    write_md(out / "main_table.md", lines)

    lines = ["# 消融对比", "", "按相同训练种子配对，差值为本行减上一行。", ""]
    for metric in METRICS:
        rows = []
        for idx, algo in enumerate(ABLATIONS):
            previous = ABLATIONS[idx - 1] if idx else None
            row = [algo, previous or "起点"]
            for task in TASKS:
                left = entries[(algo, task, "gated")].get("metrics", {}).get(metric)
                right = entries.get((previous, task, "gated"), {}).get("metrics", {}).get(metric)
                row.append(display(interval(left - right)) if left is not None and right is not None
                           else "—" if previous is None else PENDING)
            rows.append(row)
        lines += [f"## {LABELS[metric]}", "", *table(("方法", "对照", *TASKS), rows)]
    write_md(out / "ablation_table.md", lines)

    rows = []
    for algo in CANDIDATES:
        for task in TASKS:
            for mode in ("beta1", "betamin", "gated"):
                key = (algo, task, mode)
                item = entries[key]
                rows.append([algo, task, mode, *[
                    display(stats_for(entries, key, metric)) if item.get("metrics") else PENDING
                    for metric in METRICS], item.get("reason") or "同一检查点"])
    write_md(out / "gating_table.md", ["# 固定门控与自适应门控", "",
             *table(("方法", "任务", "模式", *LABELS.values(), "校验"), rows)])


def number(value):
    return value if isinstance(value, (float, int)) and np.isfinite(value) else None


def render_compute(out, paths):
    records = {}
    for path in paths:
        for row in json_lines(path):
            protocol = row.get("protocol")
            if protocol not in ("shared", "sr_final", "sr_dev", "sr_smoke"):
                continue
            if str(row.get("state", row.get("status", ""))).lower() not in ("done", "complete", "completed"):
                continue
            key = (protocol, row.get("algo"), row.get("task"), row.get("train_seed", row.get("seed")),
                   row.get("config_sha256", row.get("config_hash")))
            if protocol == "sr_final" and row.get("eval_mode", "gated") != "gated":
                continue
            records[key] = row
    rows = []
    timings = {}
    for (protocol, algo, task, seed, config), row in records.items():
        wall = number(row.get("train_wall_s", row.get("wall_s")))
        steps = number(row.get("real_transitions"))
        peak = number(row.get("peak_memory_bytes", row.get("peak_rss_bytes")))
        sps = steps / wall if steps is not None and wall else None
        if wall is not None and algo and task and protocol in ("shared", "sr_final"):
            timings.setdefault((protocol, algo, task), {})[seed] = wall
        fields = (f"{steps:,.0f}" if steps is not None else "—",
                  f"{wall / 3600:.2f} h" if wall is not None else "—",
                  f"{sps:.2f}" if sps is not None else "—",
                  f"{peak / 1024**2:.1f} MiB" if peak is not None else "—")
        rows.append([protocol, algo, task, seed, str(config or "—")[:12], *fields])
    relative = []
    for algo in ABLATIONS:
        for task in TASKS:
            baseline = timings.get(("shared", "rma", task), {})
            trial = timings.get(("sr_final", algo, task), {})
            ratio = "—"
            if all(seed in baseline and seed in trial for seed in TRAIN_SEEDS):
                base_seconds = sum(baseline[seed] for seed in TRAIN_SEEDS)
                if base_seconds:
                    ratio = f"{sum(trial[seed] for seed in TRAIN_SEEDS) / base_seconds:.2f}×"
            relative.append((algo, task, ratio))
    write_md(out / "compute.md", [
        "# 训练计算开销", "",
        "墙钟与峰值内存来自作业清单。缺少实测值时留空。"
        "旧协议清单仅有作业总墙钟时，步速按作业总墙钟计算。", "",
        *table(("协议", "方法", "任务", "种子", "配置", "交互数", "墙钟", "步/秒", "峰值内存"), rows),
        "## 相对于 RMA 的五种子墙钟", "",
        *table(("方法", "任务", "墙钟比"), relative),
    ])


def plot_grid(plt, out, entries, grids_by_task):
    for task in TASKS:
        baseline = entries[("rma", task, "gated")].get("episodes")
        if baseline is None:
            continue
        for algo in CANDIDATES:
            subject = entries[(algo, task, "gated")].get("episodes")
            if subject is None:
                continue
            columns = ["return", "terminated"]
            left = subject.loc[~subject["is_nominal"]].groupby("condition_id")[columns].mean()
            right = baseline.loc[~baseline["is_nominal"]].groupby("condition_id")[columns].mean()
            xy = pd.DataFrame(grids_by_task[task]).set_index("condition_id")
            prepared = (left - right).join(xy[["mass_kg", "friction_multiplier"]])

            def heat(ax, data, metric, title, cmap, limits):
                matrix = data.pivot(index="friction_multiplier", columns="mass_kg", values=metric)
                im = ax.imshow(matrix, origin="lower", aspect="auto", cmap=cmap, **limits)
                ax.set(xticks=range(len(matrix.columns)), xticklabels=matrix.columns,
                       yticks=range(len(matrix.index)), yticklabels=matrix.index,
                       xlabel="Torso mass (kg)", ylabel="Friction multiplier", title=title)
                ax.tick_params(axis="x", labelrotation=45)
                fig.colorbar(im, ax=ax, shrink=0.75)

            fig, ax = plt.subplots(figsize=(8, 4), layout="constrained")
            scale = max(1, prepared["return"].abs().max())
            heat(ax, prepared, "return", f"{task}: {algo} − RMA mean episode return",
                 "RdBu", {"vmin": -scale, "vmax": scale})
            fig.savefig(out / f"{algo}_{task}_return_gain.png", dpi=160)
            plt.close(fig)

            fig, axes = plt.subplots(1, 2, figsize=(12, 4), layout="constrained")
            for name, ax, values in (("RMA", axes[0], right), (algo, axes[1], left)):
                heat(ax, values.join(xy[["mass_kg", "friction_multiplier"]]), "terminated",
                     f"{task}: {name} terminated fraction", "magma", {"vmin": 0, "vmax": 1})
            fig.savefig(out / f"{algo}_{task}_termination.png", dpi=160)
            plt.close(fig)


def plot_traces(plt, out, analysis, run_roots):
    files = set(analysis.rglob("episodes_trace.parquet"))
    for root in run_roots:
        files.update((root / "sr_final").rglob("episodes_trace.parquet"))
    signals, parameters = [], []
    for path in sorted(files):
        rows = pd.read_parquet(path)
        if not {"algo", "task", "step"}.issubset(rows.columns):
            continue
        if "eval_mode" in rows:
            rows = rows[rows["eval_mode"].eq("gated")]
        aliases = {"beta_t": "beta", "u_t": "u", "mass_mult_est": "estimated_mass_mult",
                   "friction_mult_est": "estimated_friction_mult",
                   "true_mass_mult": "mass_mult", "true_friction_mult": "friction_multiplier"}
        rows = rows.rename(columns={k: v for k, v in aliases.items()
                                   if k in rows and v not in rows})
        if "mass_mult" not in rows and "mass_kg" in rows:
            masses = {task: grids.nominal_torso_mass(task) for task in rows["task"].unique()}
            rows["mass_mult"] = rows["mass_kg"] / rows["task"].map(masses)
        signal_columns = [key for key in ("beta", "u") if key in rows.columns]
        if signal_columns:
            signals.append(rows.groupby(["task", "algo", "step"])[signal_columns].mean())
        for actual, estimate in (("mass_mult", "estimated_mass_mult"),
                                 ("friction_multiplier", "estimated_friction_mult")):
            if actual in rows and estimate in rows:
                averaged = rows.groupby(["algo", "task", actual], as_index=False)[estimate].mean()
                parameters.append(averaged.rename(columns={actual: "actual", estimate: "estimate"})
                                  .assign(parameter=actual))
    if not signals and not parameters:
        return
    traces = pd.concat(signals).groupby(level=[0, 1, 2]).mean() if signals else pd.DataFrame()
    grouped = traces.reset_index().groupby(["task", "algo"]) if signals else ()
    for (task, algo), rows in grouped:
        signal_columns = [field for field in ("beta", "u")
                          if field in rows and rows[field].notna().any()]
        if signal_columns:
            mean = rows.groupby("step")[signal_columns].mean().sort_index()
            fig, axes = plt.subplots(len(signal_columns), 1, squeeze=False, figsize=(8, 5),
                                     layout="constrained")
            for ax, field in zip(axes[:, 0], signal_columns):
                ax.plot(mean.index, mean[field])
                ax.set(xlabel="Episode step", ylabel=field)
            fig.suptitle(f"{task} {algo}: active traced episode mean")
            fig.savefig(out / f"{algo}_{task}_beta_u.png", dpi=160)
            plt.close(fig)
    if parameters:
        all_parameters = pd.concat(parameters, ignore_index=True)
        for (algo, task), rows in all_parameters.groupby(["algo", "task"]):
            fig, axes = plt.subplots(1, 2, figsize=(8, 4), layout="constrained")
            for ax, (param, group) in zip(axes, rows.groupby("parameter")):
                points = group.groupby("actual", as_index=False)["estimate"].mean().dropna()
                ax.plot(points["actual"], points["actual"], "k--", linewidth=0.9)
                ax.scatter(points["actual"], points["estimate"], s=12)
                ax.set(xlabel=f"True {param}", ylabel=f"Probe {param}")
            fig.suptitle(f"{task} {algo}: probe outputs vs. simulator parameters")
            fig.savefig(out / f"{algo}_{task}_context.png", dpi=160)
            plt.close(fig)


def plot_learning(plt, out, roots):
    for task in TASKS:
        curves = {}
        for protocol, algo in (("shared", "rma"), *(("sr_final", a) for a in ABLATIONS)):
            for root in roots:
                folder = root / protocol / algo / task
                for log in sorted(folder.rglob("progress.jsonl")):
                    rows = list(json_lines(log))
                    points = []
                    for row in rows:
                        idx = number(row.get("step", row.get("real_transitions")))
                        score = number(row.get("episode_return", row.get("ep_return",
                                       row.get("last_ep_return"))))
                        if idx is not None and score is not None:
                            if row.get("phase") == 2 and "real_transitions" not in row:
                                idx += RMA["phase1_steps"]
                            points.append((idx, score))
                    if points:
                        curves.setdefault(algo, []).append(points)
        if not curves:
            continue
        fig, ax = plt.subplots(figsize=(8, 4), layout="constrained")
        for algo, jobs in curves.items():
            series = []
            for points in jobs:
                values = pd.DataFrame(points, columns=["step", "return"])
                bucket = (values["step"] // 50_000) * 50_000
                series.append(values.groupby(bucket)["return"].mean())
            mean = pd.concat(series, axis=1).mean(axis=1).sort_index()
            ax.plot(mean.index, mean, label=algo)
        ax.set(xlabel="Real transitions (50K bins)", ylabel="Training episode return", title=task)
        ax.legend(fontsize=8)
        fig.savefig(out / f"{task}_learning.png", dpi=160)
        plt.close(fig)


def render_figures(out, entries, grids_by_task, report_dir, roots):
    out.mkdir(exist_ok=True)
    # Remove only files this script owns so an invalidated batch cannot leave a stale plot.
    for pattern in ("sr_*_return_gain.png", "sr_*_termination.png", "sr_*_beta_u.png",
                    "sr_*_context.png", "*_learning.png", "rma_*_latent_error.png"):
        for path in out.glob(pattern):
            path.unlink()
    try:
        import matplotlib
        matplotlib.use("Agg")
        from matplotlib import pyplot as plt
    except ImportError:
        write_md(out / "README.md", ["# 图表", "", "生成图表需要安装 matplotlib。"])
        return
    plot_grid(plt, out, entries, grids_by_task)
    plot_traces(plt, out, report_dir / "analysis", roots)
    plot_learning(plt, out, roots)
    for tier in ("diag", "analysis"):
        # Prefer the post-freeze full-grid RMA diagnostic when available.
        folder = report_dir / tier
        for path in folder.rglob("rma_*_latent_error.png"):
            (out / path.name).write_bytes(path.read_bytes())
    names = sorted(out.glob("*.png"))
    write_md(out / "README.md", ["# 图表", "", *(
        [f"- [{p.stem}]({p.name})" for p in names] if names else
        ["完整评测、轨迹或训练日志尚未导入。"]
    )])


def generate(output, episode_roots, manifest_path, cost_paths, run_roots):
    manifest = formal_manifest(manifest_path)
    entries = {}
    grids_by_task = {}
    for t_idx, task in enumerate(TASKS):
        grids_by_task[task] = conditions = grids.grid(task, with_nominal=True)
        for algo in (*ALGOS, *ABLATIONS):
            shared = algo in ALGOS
            protocol = "shared" if shared else "sr_final"
            data = read_episodes(episode_roots, protocol, algo, task)
            modes = ("gated", "beta1", "betamin") if algo in CANDIDATES else ("gated",)
            for mode in modes:
                item = entries[(algo, task, mode)] = {}
                sub = data if data.empty or shared else data[data["eval_mode"].eq(mode)]
                try:
                    reason = (validate_episodes(sub, conditions) if shared else
                              formal_batch(sub, algo, task, mode, conditions, manifest))
                except ValueError as exc:
                    raise ValueError(f"{protocol}/{algo}/{task}/{mode}: {exc}") from exc
                if reason is not None:
                    item["reason"] = reason
                    if algo in FALLBACKS:
                        item["fallback"] = REFERENCES[algo][t_idx]
                    continue
                vals = metric_values(sub)
                if algo in ("rma", "qarl") and round(float(vals["full"].mean())) != REFERENCES[algo][t_idx]:
                    raise ValueError(f"{algo}/{task}: recomputed {vals['full'].mean():.3f}, "
                                     f"previously reported {REFERENCES[algo][t_idx]}; "
                                     "verify source and checkpoint before releasing report")
                item.update(metrics=vals, episodes=sub)
    output.mkdir(parents=True, exist_ok=True)
    render_tables(output, entries)
    duplicates = [{"algo": k[0], "task": k[1], "seed": k[2], "eval_mode": k[3], "count": len(rows)}
                  for k, rows in manifest.items() if len(rows) > 1]
    decision = {"formal_manifest_violations": duplicates, "methods": verdict(entries)}
    (output / "sota_verdict.json").write_text(
        json.dumps(decision, ensure_ascii=False, allow_nan=False, indent=2) + "\n",
        encoding="utf-8",
    )
    render_compute(output, cost_paths)
    render_figures(output / "figs", entries, grids_by_task, output, run_roots)
    return decision


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--episodes-root", action="append", type=Path,
                        help="Directory with shared/ and/or sr_final/. Repeat for disjoint shards.")
    parser.add_argument("--output-root", default=Path(EXP_ROOT), type=Path)
    parser.add_argument("--report-dir", type=Path)
    parser.add_argument("--formal-manifest", type=Path)
    parser.add_argument("--cost-manifest", action="append", type=Path)
    parser.add_argument("--runs-root", action="append", type=Path)
    args = parser.parse_args(argv)
    root = args.output_root
    output = args.report_dir or root / "reports" / "sr_rma"
    formal = args.formal_manifest or (output / "test_eval_manifest.jsonl")
    generate(output, args.episodes_root or [root / "episodes"], formal,
             args.cost_manifest or [root / "runs.jsonl", formal, output / "sr_dev.jsonl",
                                    output / "sr_smoke.jsonl"],
             args.runs_root or [root / "runs"])
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
