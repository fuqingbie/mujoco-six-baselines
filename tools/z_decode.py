#!/usr/bin/env python3
"""Decodability of the history representation z (attribution task A3).

    python -B tools/z_decode.py --plan-file PLAN.json --output-root OUT --workers N
    python -B tools/z_decode.py --source-root ROOT --protocol P --algo A --tasks ... --seeds ... \
        --output-root OUT --workers N

For every checkpoint and every test cell this runs the first 10 reset seeds,
keeps z_t at steps with a complete history (>= history_length) and pairs it
with the true normalized context ((m/m0 - 1) / 0.1, (f - 1) / 0.1).  The cells
are split at random into halves (seed 0); one half fits a ridge regression from
z to the context and the other half tests it.  Results are reported separately
for cells inside and outside the training range:

  test_r2          1 - SS_res / SS_tot on the held-out cells, per context
                   dimension and averaged; SS_tot uses the training mean.
  between_fraction between-cell variance / total variance of z.
  probe_r2         R^2 of the checkpoint's own probe head (z -> normalized
                   context).  For arms trained without the probe loss the head
                   is untrained and the number is reported as such.

Each checkpoint is verified against its training receipt before it is loaded
and is written once: analysis/<algo>/<task>/seed<N>/z_decode.json.
"""
from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
import json
import os
from pathlib import Path
import subprocess
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(Path(__file__).resolve().parent))

import numpy as np
import pandas as pd
import torch

from attribution_common import code_identity, job_dir, load_adapter, locked, read_json, timestamp, \
    verified_checkpoint, ZTap

RESET_SEEDS = tuple(range(20000, 20010))
SPLIT_SEED, RIDGE_LAMBDA = 0, 1.0
ENV = dict(os.environ, OMP_NUM_THREADS="1", MKL_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1",
           MUJOCO_GL="disable", PYTHONDONTWRITEBYTECODE="1", PYTHONUNBUFFERED="1")


def conditions_of(task):
    from mujoco_baselines import grids as G
    return G.grid(task, with_nominal=True)


def contexts(task, conditions):
    from mujoco_baselines import grids as G
    m0 = G.nominal_torso_mass(task)
    return np.array([[(c["mass_kg"] / m0 - 1.0) / 0.1, (c["friction_multiplier"] - 1.0) / 0.1]
                     for c in conditions]), np.array([c["is_ood"] for c in conditions])


def ridge_r2(train_x, train_y, test_x, test_y, lam=RIDGE_LAMBDA):
    """Out-of-sample R^2 per target of a ridge regression on standardized inputs."""
    mean, std = train_x.mean(axis=0), train_x.std(axis=0) + 1e-8
    x = (train_x - mean) / std
    center = train_y.mean(axis=0)
    weights = np.linalg.solve(x.T @ x + lam * len(x) * np.eye(x.shape[1]), x.T @ (train_y - center))
    prediction = ((test_x - mean) / std) @ weights + center
    residual = ((test_y - prediction) ** 2).sum(axis=0)
    total = ((test_y - center) ** 2).sum(axis=0)
    return 1.0 - residual / total


def between_fraction(values, cells):
    """Between-cell variance over total variance, summed over the dimensions of z."""
    total = values.var(axis=0).sum()
    means = np.stack([values[cells == cell].mean(axis=0) for cell in np.unique(cells)])
    between = np.var(means, axis=0).sum() * len(means) / len(values)
    return float(between / total) if total > 0 else None


def analyze(values, cells, target, out_of_range, head):
    """Cell-split ridge probe, variance shares and the arm's own probe head."""
    unique = np.unique(cells)
    permutation = np.random.default_rng(SPLIT_SEED).permutation(len(unique))
    fit, test = unique[permutation[:len(unique) // 2]], unique[permutation[len(unique) // 2:]]
    groups = {"all": unique, "in_range": unique[~out_of_range[unique]],
              "out_of_range": unique[out_of_range[unique]]}
    rows = {}
    for name, members in groups.items():
        fitted = np.isin(cells, np.intersect1d(fit, members))
        chosen = np.isin(cells, np.intersect1d(test, members))
        if chosen.sum() < 20 or fitted.sum() < 20:
            rows[name] = None
            continue
        r2 = ridge_r2(values[fitted], target[fitted], values[chosen], target[chosen])
        rows[name] = dict(test_r2=[float(value) for value in r2], test_r2_mean=float(r2.mean()),
                          fitted_cells=int(len(np.unique(cells[fitted]))),
                          test_cells=int(len(np.unique(cells[chosen]))))
    head_r2 = 1.0 - ((target - head) ** 2).sum(axis=0) / ((target - target.mean(axis=0)) ** 2).sum(axis=0)
    return dict(
        cells=int(len(unique)), samples=int(len(values)),
        split=dict(fit_cells=sorted(fit.tolist()), test_cells=sorted(test.tolist())),
        ridge_r2=rows, between_variance_fraction=between_fraction(values, cells),
        probe_head_r2=dict(mass=float(head_r2[0]), friction=float(head_r2[1]), mean=float(head_r2.mean()),
                           note="the checkpoint's own probe head; untrained when lambda_probe was 0"))


def run_checkpoint(plan):
    torch.set_num_threads(1)
    from mujoco_baselines.eval.evaluator import evaluate_condition

    algo, task, seed = plan["algo"], plan["task"], plan["seed"]
    job, digest, config = verified_checkpoint(plan["source_root"], plan["protocol"], algo, task, seed)
    adapter, _, base = load_adapter(job, algo, task, seed)
    if base is None:
        raise ValueError("z decoding needs an SR-RMA checkpoint")
    conditions = conditions_of(task)
    target, out_of_range = contexts(task, conditions)
    tap = ZTap(adapter.modules["encoder"])
    adapter.modules["encoder"] = tap
    tap.log = []
    started, values, cells, incomplete = time.monotonic(), [], [], 0
    for index, condition in enumerate(conditions):
        tap.log = []
        evaluate_condition(adapter, task, condition, RESET_SEEDS)
        kept = [z[filled >= adapter.history_length] for z, filled in tap.log]
        incomplete += not any(len(part) for part in kept)
        if any(len(part) for part in kept):
            values.append(np.concatenate(kept))
            cells.append(np.full(len(values[-1]), index, dtype=np.int64))
    values, cells = np.concatenate(values), np.concatenate(cells)
    with torch.no_grad():
        head = adapter.modules["probe"](torch.as_tensor(values)).numpy()
    result = analyze(values, cells, target[cells], out_of_range, head)
    result.update(cells_without_complete_history=int(incomplete), history_length=adapter.history_length)
    result["eval_wall_s"] = time.monotonic() - started
    return dict(
        protocol=plan["protocol"], algo=algo, task=task, train_seed=seed, base_mode=base,
        config_hash=config.get("config_hash"), checkpoint_sha256=digest,
        source_checkpoint=str(job / "ckpt" / "final.pt"), lambda_probe=config.get("lambda_probe"),
        probe_trained=bool(config.get("lambda_probe")), device="cpu", threads=torch.get_num_threads(),
        reset_seeds=list(RESET_SEEDS), split_seed=SPLIT_SEED, ridge_lambda=RIDGE_LAMBDA,
        state="DONE", finished_at=timestamp(), code=code_identity(ROOT, IDENTITY), **result)


IDENTITY = ("tools/z_decode.py", "tools/attribution_common.py", "mujoco_baselines/algos/sr_rma.py",
            "mujoco_baselines/eval/evaluator.py", "mujoco_baselines/envs/perturbed.py",
            "mujoco_baselines/grids.py")


def worker(path):
    plan = read_json(path)
    try:
        result = run_checkpoint(plan)
    except (OSError, ValueError, KeyError, RuntimeError) as err:
        print(f"[z-decode] {plan['algo']} {plan['task']} seed{plan['seed']} failed: {err}", flush=True)
        return 1
    out = Path(plan["output_root"]) / plan["algo"] / plan["task"] / f"seed{plan['seed']}"
    out.mkdir(parents=True, exist_ok=True)
    target = out / "z_decode.json"
    tmp = target.with_name("z_decode.json.tmp")
    tmp.write_text(json.dumps(result, indent=2, sort_keys=True, allow_nan=False) + "\n")
    tmp.replace(target)
    print(f"[z-decode] {plan['algo']} {plan['task']} seed{plan['seed']}: "
          f"between={result['between_variance_fraction']}, "
          f"r2(all)={result['ridge_r2']['all']['test_r2_mean'] if result['ridge_r2']['all'] else None}, "
          f"probe={result['probe_head_r2']['mass']:.3f}/{result['probe_head_r2']['friction']:.3f}, "
          f"{result['eval_wall_s']:.0f}s", flush=True)
    return 0


def launch(path, log):
    with log.open("a") as handle:
        return subprocess.run([sys.executable, "-B", __file__, "--worker", str(path)], cwd=ROOT,
                              env=ENV, stdout=handle, stderr=subprocess.STDOUT).returncode


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--worker", help=argparse.SUPPRESS)
    parser.add_argument("--plan-file", type=Path)
    parser.add_argument("--source-root", type=Path)
    parser.add_argument("--protocol")
    parser.add_argument("--algo")
    parser.add_argument("--tasks", nargs="+")
    parser.add_argument("--seeds", nargs="+", type=int)
    parser.add_argument("--output-root", type=Path, required=True)
    parser.add_argument("--workers", type=int, default=1)
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args(argv)
    if args.worker:
        return worker(args.worker)
    if args.plan_file is not None:
        requests = read_json(args.plan_file)
    elif args.source_root is not None:
        requests = [dict(source_root=str(args.source_root), protocol=args.protocol, algo=args.algo,
                         tasks=args.tasks, seeds=args.seeds)]
    else:
        parser.error("pass --plan-file or a single source")
    out = args.output_root.resolve()
    out.mkdir(parents=True, exist_ok=True)
    plan, done = [], 0
    for request in requests:
        for task in request["tasks"]:
            for seed in request["seeds"]:
                target = out / request["algo"] / task / f"seed{seed}" / "z_decode.json"
                if target.is_file():
                    done += 1
                    continue
                job = job_dir(request["source_root"], request["protocol"], request["algo"], task, seed)
                if not (job / "ckpt" / "final.pt").is_file():
                    print(f"GAP {request['algo']} {task} seed{seed}")
                    continue
                plan.append(dict(request, task=task, seed=seed, output_root=str(out)))
    print(f"{len(plan)} checkpoint(s) to decode, {done} already decoded", flush=True)
    plans, logs = out / "z-decode-plans", out / "z-decode-logs"
    plans.mkdir(exist_ok=True)
    logs.mkdir(exist_ok=True)
    failed = []
    with ThreadPoolExecutor(max(1, min(args.workers, len(plan)))) as pool:
        futures = {}
        for item in plan:
            path = plans / f"{item['algo']}.{item['task']}.seed{item['seed']}.json"
            path.write_text(json.dumps(item))
            futures[pool.submit(launch, path, logs / f"{item['algo']}.{item['task']}.seed{item['seed']}.log")] = item
        for future in as_completed(futures):
            if future.result().returncode:
                failed.append(futures[future])
    rows = [read_json(path) for path in out.glob("*/*/seed*/z_decode.json")]
    with locked(out / ".z-decode.lock"):
        (out / "z_decode_manifest.jsonl").write_text(
            "".join(json.dumps(row, sort_keys=True) + "\n" for row in sorted(rows, key=lambda r: (
                r["algo"], r["task"], r["train_seed"]))))
    print(f"{len(rows)} decoded checkpoint(s) in the manifest; {len(failed)} failed", flush=True)
    return 1 if failed else 0


if __name__ == "__main__":
    raise SystemExit(main())
