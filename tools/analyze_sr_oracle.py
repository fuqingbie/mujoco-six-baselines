#!/usr/bin/env python3
"""Evaluate a frozen SR-RMA checkpoint with a privileged analysis-only gate."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np
import pandas as pd

from mujoco_baselines import constants as C, grids
from mujoco_baselines.algos import sr_rma
from mujoco_baselines.eval.evaluator import evaluate_condition
from mujoco_baselines.report_sr import formal_manifest, validate_episodes
from mujoco_baselines.run import sr


def evaluate_oracle(adapter, task, conditions, seeds, trace=False):
    rows, traces = [], []
    nominal_mass = grids.nominal_torso_mass(task)
    for condition in conditions:
        mm = condition["mass_kg"] / nominal_mass
        fm = condition["friction_multiplier"]
        distance = max(abs(mm - 1) - 0.1, abs(fm - 1) - 0.1, 0.0)
        adapter.set_oracle_distance(distance)
        adapter.reset_trace()
        rows.extend(evaluate_condition(adapter, task, condition, seeds))
        if trace:
            traces.extend(dict(row, condition_id=condition["condition_id"],
                               eval_seed=seeds[row["episode_idx"]], mass_mult=mm,
                               friction_multiplier=fm, oracle_distance=distance)
                          for row in adapter.traces)
    return rows, traces


def analyze(args):
    output_root = args.output_root.resolve()
    report_dir = output_root / "reports" / "sr_rma"
    selected = sr.read_json(args.gate_file).get("selected", {})
    selected_overrides = selected.get(args.algo, {})
    # Use the existing final-run validator for the frozen configuration and G1/G2 receipt.
    final_args = sr.parser().parse_args([
        "sr_final", args.algo, args.task, str(args.seed), "--grid", "test",
        "--eval-only", "--gate-file", str(args.gate_file),
    ])
    commit = sr.git_rev("HEAD")
    sr._validate(final_args, selected_overrides, commit)
    digest = sr.config_digest(sr.configuration(args.algo, selected_overrides))
    key = args.algo, args.task, args.seed, "gated"
    official = formal_manifest(report_dir / "test_eval_manifest.jsonl").get(key, [])
    if len(official) != 1:
        raise ValueError("oracle analysis requires exactly one completed official gated evaluation")
    record = official[0]
    conditions = grids.grid(args.task, with_nominal=True)
    if (record.get("state") != "DONE" or record.get("protocol") != "sr_final"
            or record.get("eval_grid") != "test" or record.get("real_transitions") != C.BUDGET_SHARED
            or record.get("config_hash") != digest or record.get("commit") != commit
            or record.get("n_eval_episodes") != len(conditions) * len(C.EVAL_RESET_SEEDS)):
        raise ValueError("official gated evaluation does not match the frozen configuration")

    job_dir = output_root / "runs" / "sr_final" / args.algo / args.task / f"seed{args.seed}"
    checkpoint = job_dir / "ckpt" / "final.pt"
    if sr.sha_file(checkpoint) != record.get("checkpoint_sha256"):
        raise ValueError("checkpoint SHA-256 differs from the official gated evaluation")
    analysis = report_dir / "analysis" / "oracle_gate" / args.algo / args.task / f"seed{args.seed}"
    if analysis.is_dir():
        raise ValueError(f"analysis directory already exists: {analysis}")

    adapter = sr_rma.load_eval_adapter(
        str(job_dir), args.task, args.seed, dict(device=args.device, eval_mode="oracle_gate",
                                               analysis_only=True, trace=args.trace),
    )
    rows, trace_rows = evaluate_oracle(adapter, args.task, conditions, C.EVAL_RESET_SEEDS, args.trace)
    fields = dict(algo=args.algo, task=args.task, train_seed=args.seed, eval_mode="oracle_gate",
                  protocol="sr_analysis", checkpoint=record["checkpoint"],
                  checkpoint_sha256=record["checkpoint_sha256"], config_hash=digest)
    data = pd.DataFrame(rows).assign(**fields)
    if reason := validate_episodes(data, conditions, train_seeds=(args.seed,)):
        raise ValueError(reason)
    full = data.loc[~data["is_nominal"]].groupby("condition_id")["return"].mean()

    analysis.mkdir(parents=True, exist_ok=False)
    data.to_parquet(analysis / "episodes_oracle.parquet", index=False)
    if trace_rows:
        pd.DataFrame(trace_rows).assign(**fields).to_parquet(
            analysis / "episodes_trace.parquet", index=False)
    result = dict(fields, commit=commit, n_eval_episodes=len(data),
                  full_grid_return=float(np.mean(full)), oracle_distance_scale=0.1)
    (analysis / "summary.json").write_text(json.dumps(result, indent=2, allow_nan=False) + "\n",
                                          encoding="utf-8")
    print(f"[oracle] analysis only: {analysis}", flush=True)
    return 0


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("algo", choices=("sr_strict", "sr_full"))
    parser.add_argument("task", choices=C.TASKS)
    parser.add_argument("seed", type=int, choices=C.TRAIN_SEEDS)
    parser.add_argument("--output-root", type=Path, required=True)
    parser.add_argument("--gate-file", type=Path, required=True)
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    parser.add_argument("--trace", action="store_true")
    args = parser.parse_args(argv)
    try:
        return analyze(args)
    except (ValueError, RuntimeError, OSError) as exc:
        parser.exit(1, f"{exc}\n")


if __name__ == "__main__":
    raise SystemExit(main())
