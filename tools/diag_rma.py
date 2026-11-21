#!/usr/bin/env python3
"""Diagnose frozen shared-RMA checkpoints using the SR-RMA development grid."""
from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor
import json
import multiprocessing
import subprocess
import sys
from pathlib import Path

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np
import pandas as pd
import torch
from torch import nn

from mujoco_baselines import grids
from mujoco_baselines.algos.rma import ExpertPolicy, load_eval_adapter
from mujoco_baselines.constants import DEV_RESET_SEEDS, EVAL_RESET_SEEDS, REPORTS_DIR, TASKS, TRAIN_SEEDS
from mujoco_baselines.eval.evaluator import evaluate_condition
from mujoco_baselines.report_sr import display, interval, table, validate_episodes, write_md

MODES = ("rma", "d1_fixed_z", "d2_raw", "d2_clipped")


class ConstantLatent(nn.Module):
    def __init__(self, latent):
        super().__init__()
        self.register_buffer("latent", latent)

    def forward(self, histories):
        return self.latent.expand(histories.shape[0], -1)


class PrivilegedExpertAdapter:
    """Diagnostic only. Physical parameters are supplied by the fixed condition."""
    def __init__(self, expert, context):
        self.expert = expert
        self.context = context

    def reset_episodes(self, mask):
        return None

    @torch.inference_mode()
    def act(self, obs, active):
        obs = np.asarray(obs, dtype=np.float32)
        actions = np.zeros((len(obs), len(self.expert.action_scale)), dtype=np.float32)
        if active.any():
            x = torch.as_tensor(obs[active], device=self.context.device)
            c = self.context.expand(x.shape[0], -1)
            mean, _ = self.expert(x, c)
            actions[active] = (mean.tanh() * self.expert.action_scale
                               + self.expert.action_bias).cpu().numpy()
        return actions


def find_job(roots, task, seed):
    relative = Path("shared", "rma", task, f"seed{seed}")
    hits = [root / "jobs" / relative for root in roots if (root / "jobs" / relative).exists()]
    if len(hits) != 1:
        raise ValueError(f"{relative}: expected one fleet job, found {len(hits)}")
    folder = hits[0]
    status = json.loads((folder / "fleet_status.json").read_text(encoding="utf-8"))
    if (status.get("job") != f"shared:rma:{task}:{seed}" or status.get("state") != "done"
            or status.get("returncode") != 0 or not status.get("node")):
        raise ValueError(f"{folder}: fleet status does not identify a successful job")
    job = folder / "runs" / relative
    for name in ("expert.pt", "final.pt"):
        if not (job / "ckpt" / name).is_file():
            raise FileNotFoundError(job / "ckpt" / name)
    return job, folder / "episodes" / "shared" / "rma" / task / "episodes.parquet", status["node"]


def load_expert(job, task, seed, device):
    ckpt = torch.load(job / "ckpt" / "expert.pt", map_location="cpu", weights_only=False)
    if (ckpt["task"], ckpt["seed"], ckpt["context_dim"]) != (task, seed, 2):
        raise ValueError(f"{job}: expert checkpoint identity does not match")
    expert = ExpertPolicy(ckpt["obs_dim"], ckpt["context_dim"], ckpt["act_dim"],
                          ckpt["action_low"], ckpt["action_high"])
    expert.load_state_dict(ckpt["state_dict"])
    return expert.to(device).eval()


def run_job(job, task, seed, node, conditions, reset_seeds, device):
    expert = load_expert(job, task, seed, device)
    student = load_eval_adapter(str(job), task, seed, {"device": str(device)})
    nominal_mass = grids.nominal_torso_mass(task)
    with torch.inference_mode():
        nominal = expert.encoder(torch.ones((1, 2), device=device))
    adapter = student.policy.adapter
    fixed = ConstantLatent(nominal)
    episodes = []
    errors = []
    for cond in conditions:
        mass = cond["mass_kg"] / nominal_mass
        friction = cond["friction_multiplier"]
        distance = max(abs(mass - 1) - 0.1, abs(friction - 1) - 0.1, 0)
        # Ignore floating-point arithmetic noise on the inclusive train boundary.
        if distance < 1e-12:
            distance = 0.0
        context = torch.tensor([[mass, friction]], dtype=torch.float32, device=device)
        with torch.inference_mode():
            z = expert.encoder(context)
        observed = []

        def track_error(_module, _args, output):
            observed.append(torch.linalg.vector_norm(output - z, dim=-1).detach().cpu())

        hook = adapter.register_forward_hook(track_error)
        try:
            original = evaluate_condition(student, task, cond, reset_seeds)
        finally:
            hook.remove()
        norms = torch.cat(observed).numpy()
        if len(norms) != sum(ep["length"] for ep in original) or not np.isfinite(norms).all():
            raise ValueError(f"{task}/{seed}/{cond['condition_id']}: invalid diagnostic latent errors")
        shared = {"task": task, "train_seed": seed, "node": node,
                  "condition_id": cond["condition_id"], "mass_mult": mass,
                  "friction_multiplier": friction, "distance": distance}
        errors.append({**shared, "latent_l2": float(norms.mean()), "active_steps": len(norms)})

        student.policy.adapter = fixed
        try:
            fixed_returns = evaluate_condition(student, task, cond, reset_seeds)
        finally:
            student.policy.adapter = adapter
        raw = evaluate_condition(PrivilegedExpertAdapter(expert, context), task, cond, reset_seeds)
        clipped = evaluate_condition(PrivilegedExpertAdapter(expert, context.clamp(0.9, 1.1)),
                                     task, cond, reset_seeds)
        for mode, rows in zip(MODES, (original, fixed_returns, raw, clipped)):
            for row in rows:
                if not np.isfinite(row["return"]):
                    raise ValueError(f"{task}/{seed}/{cond['condition_id']}/{mode}: non-finite return")
                episodes.append({**row, **shared, "diagnostic_mode": mode})
    return episodes, errors


def evaluate_job(job_args):
    threads, args = job_args
    torch.set_num_threads(threads)
    job, task, seed, node, conditions, *_ = args
    print(f"[diag:{task}:s{seed}] original checkpoint on {node}; {len(conditions)} conditions",
          flush=True)
    return run_job(*args)


def d4_failure_cells(files, task, seeds):
    frames = []
    for seed, path in files:
        if not path.is_file():
            continue
        rows = pd.read_parquet(path)
        frames.append(rows[rows["train_seed"].eq(seed)])
    if not frames:
        return None
    rows = pd.concat(frames, ignore_index=True)
    if not (rows["protocol"].eq("shared") & rows["algo"].eq("rma") & rows["task"].eq(task)).all():
        raise ValueError(f"{task}: unexpected D4 provenance")
    if validate_episodes(rows, grids.grid(task, with_nominal=True), seeds) is not None:
        return None
    grid = rows.loc[~rows["is_nominal"]]
    return (grid.groupby(["task", "condition_id", "mass_kg", "friction_multiplier"], as_index=False)
            .agg(terminated_ratio=("terminated", "mean"), mean_length=("length", "mean"),
                 mean_return=("return", "mean")))


def render_diagnostics(out, episodes, errors, failures, seeds, test_analysis):
    out.mkdir(parents=True, exist_ok=True)
    tier = "test" if test_analysis else "dev"
    episodes.to_parquet(out / f"{tier}_episodes.parquet", index=False)
    errors.to_parquet(out / "rma_latent_errors.parquet", index=False)
    by_seed = (episodes.groupby(["task", "train_seed", "diagnostic_mode", "condition_id"])["return"]
               .mean().groupby(level=[0, 1, 2]).mean())
    d3 = errors.copy()
    d3["band"] = pd.cut(d3["distance"], [-np.inf, 0, 0.1, 0.3, np.inf],
                        labels=["0", "(0, 0.1]", "(0.1, 0.3]", ">0.3"])
    grouped = (d3.groupby(["task", "band"], observed=True, as_index=False)
               .agg(latent_l2=("latent_l2", "mean"), cells=("condition_id", "size")))
    rows, reference = [], {}
    for task in episodes["task"].unique():
        scores = by_seed.loc[task].unstack("diagnostic_mode").sort_index()
        full = tuple(scores.index) == TRAIN_SEEDS
        if full:
            reference[task] = float(scores["rma"].mean())
        rma = scores["rma"].mean()
        d1_change = (scores["d1_fixed_z"].mean() - rma) / abs(rma) if rma else None
        d2_raw, d2_clip = (interval((scores[mode] - scores["rma"]).to_numpy())
                           for mode in MODES[2:])
        d1 = ("待完整种子" if not full else "分母为零" if d1_change is None else
              f"{d1_change:+.1%}，{'差异在 3% 内' if abs(d1_change) <= .03 else '差异超过 3%'}")
        d2 = ("待完整种子" if not full else "特权信息显示提升"
              if max(d2_raw["ci95"][0], d2_clip["ci95"][0]) > 0
              else "未观察到区间下界大于零的提升")
        rows.append([task, f"{len(scores)}/{len(TRAIN_SEEDS)}", *[
            f"{scores[m].mean():,.1f}" for m in MODES],
            d1, display(d2_raw, 2) if full else "—", display(d2_clip, 2) if full else "—", d2])
    if not test_analysis:
        (out / "dev_reference.json").write_text(
            json.dumps(reference, ensure_ascii=False, allow_nan=False, indent=2) + "\n",
            encoding="utf-8",
        )
    d4_rows = []
    if failures:
        failure_rows = pd.concat(failures, ignore_index=True)
        failure_rows.to_parquet(out / "d4_shared_failure_cells.parquet", index=False)
        for task, cells in failure_rows.groupby("task"):
            k = max(1, int(np.ceil(0.1 * len(cells))))
            low = cells.nsmallest(k, "mean_return")
            d4_rows.append((task, f"{cells['terminated_ratio'].mean():.1%}",
                            f"{low['terminated_ratio'].mean():.1%}",
                            f"{cells['mean_length'].mean():.1f}", f"{low['mean_length'].mean():.1f}"))
    lines = ["# 原 RMA 适配诊断", "",
             f"D1–D3 使用{'正式冻结后测试' if test_analysis else '开发'}网格，"
             f"覆盖 {len(seeds)} 个训练种子，每格 {len(EVAL_RESET_SEEDS if test_analysis else DEV_RESET_SEEDS)} 回合。",
             "D2 差值按同一个训练种子配对，区间为 10,000 次种子层级 bootstrap。",
             "", "## D1 固定潜变量与 D2 特权参数", "",
             *table(("任务", "种子", "原 RMA", "D1", "D2a", "D2b", "D1 相对变化",
                     "D2a 配对差", "D2b 配对差", "D2 判读"), rows),
             "## D3 潜变量误差与动力学分布外距离", "",
             "先对每个训练种子和格点的活动步取误差均值，再在距离分组内等权汇总。",
             "", *table(("任务", "距离区间", "种子和格点数", "平均 L2 误差"),
                        [(r.task, r.band, r.cells, f"{r.latent_l2:.4f}") for r in grouped.itertuples()]),
             "## D4 已有阶段 B 成绩的失败类型", "",
             "只读既有测试回合。该表不参与开发集选择。“提前终止”使用环境 terminated 标志。",
             ""]
    lines += table(("任务", "全网格终止率", "最低 10% 终止率", "全网格平均长度", "最低 10% 平均长度"),
                   d4_rows) if d4_rows else ["测试逐回合文件尚未集齐。"]
    write_md(out / "diag_summary.md", lines)
    plot_diagnostics(out, d3, failures)


def plot_diagnostics(out, errors, failures):
    try:
        import matplotlib
        matplotlib.use("Agg")
        from matplotlib import pyplot as plt
    except ImportError:
        return
    for task, group in errors.groupby("task"):
        cells = group.groupby(["condition_id", "distance"], as_index=False)["latent_l2"].mean()
        fig, ax = plt.subplots(figsize=(6, 4), layout="constrained")
        ax.scatter(cells["distance"], cells["latent_l2"], s=15, alpha=0.75)
        ax.set(xlabel="Distance outside training box", ylabel="Latent L2 error",
               title=f"RMA / {task}")
        fig.savefig(out / f"rma_{task}_latent_error.png", dpi=160)
        plt.close(fig)
    for cells in failures:
        task = cells["task"].iloc[0]
        fig, ax = plt.subplots(figsize=(6, 4), layout="constrained")
        ax.scatter(cells["mean_return"], cells["terminated_ratio"], s=15, alpha=0.75)
        ax.set(xlabel="Cell mean return", ylabel="Terminated fraction", title=f"RMA / {task}")
        fig.savefig(out / f"rma_{task}_termination.png", dpi=160)
        plt.close(fig)


def verify_frozen_tag():
    repo = Path(__file__).resolve().parents[1]
    tag = subprocess.run(["git", "rev-parse", "--verify", "refs/tags/sr-rma-final-v1^{commit}"],
                         cwd=repo, capture_output=True, text=True, check=False)
    if tag.returncode:
        raise ValueError("test-grid diagnostics require the sr-rma-final-v1 tag")
    head = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=repo, text=True)
    if tag.stdout.strip() != head.strip():
        raise ValueError("check out sr-rma-final-v1 for test-grid diagnostics")
    check = subprocess.run(["git", "diff", "--quiet", "HEAD", "--"], cwd=repo, check=False)
    if check.returncode:
        raise ValueError("test-grid diagnostics require a clean frozen source tree")


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--fleet-root", type=Path, action="append", required=True)
    parser.add_argument("--task", choices=TASKS, action="append")
    parser.add_argument("--seed", type=int, choices=TRAIN_SEEDS, action="append")
    parser.add_argument("--output", type=Path)
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    parser.add_argument("--threads", type=int, default=1)
    parser.add_argument("--workers", type=int, default=1, help="Parallel CPU jobs")
    parser.add_argument("--test-analysis", action="store_true")
    args = parser.parse_args(argv)
    if args.threads < 1 or args.workers < 1 or (args.device == "cuda" and args.workers > 1):
        parser.error("positive thread/worker counts required; CUDA uses one worker")
    if args.test_analysis:
        verify_frozen_tag()
    output = args.output or (Path(REPORTS_DIR) / "sr_rma" /
                             ("analysis/rma_diag" if args.test_analysis else "diag"))
    device = torch.device(args.device)
    reset_seeds = EVAL_RESET_SEEDS if args.test_analysis else DEV_RESET_SEEDS
    seeds = tuple(sorted(set(args.seed or TRAIN_SEEDS)))
    summary, errors, failures, work = [], [], [], []
    for task in dict.fromkeys(args.task or TASKS):
        d4 = []
        conditions = grids.grid(task, with_nominal=True) if args.test_analysis else grids.dev_grid(task)
        for seed in seeds:
            job, parquet, node = find_job(args.fleet_root, task, seed)
            work.append((args.threads, (job, task, seed, node, conditions, reset_seeds, device)))
            d4.append((seed, parquet))
        if seeds == TRAIN_SEEDS and (failed := d4_failure_cells(d4, task, seeds)) is not None:
            failures.append(failed)
    if args.workers > 1:
        with ProcessPoolExecutor(max_workers=args.workers,
                                 mp_context=multiprocessing.get_context("spawn")) as executor:
            for episodes, latent in executor.map(evaluate_job, work):
                summary.extend(episodes)
                errors.extend(latent)
    else:
        for episodes, latent in map(evaluate_job, work):
            summary.extend(episodes)
            errors.extend(latent)
    render_diagnostics(output, pd.DataFrame(summary), pd.DataFrame(errors), failures,
                       seeds, args.test_analysis)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
