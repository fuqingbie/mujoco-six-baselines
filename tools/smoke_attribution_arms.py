#!/usr/bin/env python3
"""Smoke test of every new arm before a freeze (task 02, B5.3).

    python -B tools/smoke_attribution_arms.py --output-root DIR [--workers N]

For each arm the run uses the smoke protocol on a fresh output folder: train
to 6,200 of 9,000 steps, stop, resume to 9,000 from the checkpoint, then
evaluate 160 episodes on the CPU (DEV grid, 16 cells x 10 reset seeds).  The
progress log must show the switches of the arm and every loss and return must
be finite.  Exit code 0 when all arms pass; smoke_report.json holds the rest.
"""
from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
import json
import os
from pathlib import Path
import shlex
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import numpy as np

from mujoco_baselines.run import sr

BUDGET, STOP = 9_000, 6_200
TASK, SEED = "hopper", 3
ENV = dict(os.environ, OMP_NUM_THREADS="1", MKL_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1",
           MUJOCO_GL="disable", PYTHONDONTWRITEBYTECODE="1", PYTHONUNBUFFERED="1",
           CUDA_MPS_PIPE_DIRECTORY="/tmp/mjb-no-mps")
# What the progress log of each arm must show once gradient updates have begun.
EXPECT = {
    "attr_plain": dict(L_dyn=0.0, L_probe=0.0, beta=1.0, online_gate=False),
    "attr_plain_pert": dict(L_dyn=0.0, L_probe=0.0, beta=1.0, online_gate=False, gain_on="mixed"),
    "attr_nopert_nobeta": dict(L_probe="positive", beta=1.0, online_gate=False),
    "attr_nohist": dict(L_probe=0.0, L_dyn="positive"),
    "attr_labelenc": dict(L_probe="positive"),  # lambda_cons=0: the term carries no weight
    "attr_nopert": dict(L_probe="positive"),
    "attr_plain_beta": dict(L_probe=0.0, L_dyn="positive"),  # gated arm: prediction head on z = 0
    "attr_nopriv": dict(L_probe="positive"),
    "attr_full_cpu": dict(L_probe="positive", gain_on="mixed"),
}


def rows(path):
    out = []
    for line in path.read_text().splitlines():
        try:
            out.append(json.loads(line))
        except ValueError:
            continue
    return out


def check(arm, folder):
    progress = [row for row in rows(folder / "progress.jsonl") if row.get("L_dyn") is not None]
    if not progress:
        raise ValueError("no gradient step was logged")
    for row in progress:
        if not np.isfinite([row[key] for key in ("L_dyn", "L_cons", "L_probe", "q_loss")]).all():
            raise ValueError(f"non-finite loss at step {row['step']}")
    episodes = [row for row in rows(folder / "train_episodes.jsonl")]
    for key, expected in EXPECT[arm].items():
        values = [row[key] for row in (episodes if key == "gain_on" else progress)]
        if expected == "positive":
            if not max(values) > 0:
                raise ValueError(f"{key} never positive")
        elif expected == "mixed":
            if not any(values) or all(values):
                raise ValueError(f"{key} is not mixed across episodes")
        elif any(value != expected for value in values):
            raise ValueError(f"{key} is not {expected}: {sorted(set(values))[:4]}")
    switches = {key: progress[-1].get(key) for key in ("use_history", "critic_context", "gain_on")}
    evaluation = json.loads((folder / "evaluation.gated.json").read_text())
    if evaluation["state"] != "DONE" or evaluation["n_eval_episodes"] != 160:
        raise ValueError("evaluation is incomplete")
    import pandas as pd
    returns = pd.read_parquet(folder / "episodes.gated.parquet")["return"].to_numpy()
    if len(returns) != 160 or not np.isfinite(returns).all():
        raise ValueError("non-finite evaluation return")
    return dict(switches=switches, losses={key: progress[-1][key] for key in ("L_dyn", "L_cons", "L_probe")},
                eval_mean_return=float(returns.mean()))


def smoke(arm, args):
    folder = args.output_root / arm
    config = folder / "overrides.json"
    config.parent.mkdir(parents=True, exist_ok=True)
    config.write_text(json.dumps(sr.read_json(ROOT / sr.ATTRIBUTION_RECIPE)["selected"][arm]) + "\n")
    base = [str(args.python), "-B", "-m", "mujoco_baselines.run.job", "sr_smoke", arm, TASK, str(SEED),
            "--grid", "dev", "--device", "cpu", "--config", str(config), "--output-root", str(folder)]
    # stop at 6,200 of 9,000, resume from the checkpoint to 9,000, then score 160 episodes
    commands = [base + ["--budget", str(BUDGET), "--stop-after", str(STOP), "--train-only"],
                base + ["--budget", str(BUDGET), "--stop-after", str(BUDGET), "--train-only"],
                base + ["--budget", str(BUDGET), "--eval-only", "--eval-mode", "gated"]]
    log = folder / "smoke.log"
    with log.open("w") as handle:
        for command in commands:
            handle.write(f"$ {shlex.join(command)}\n")
            handle.flush()
            if subprocess.run(command, cwd=ROOT, env=ENV, stdout=handle,
                              stderr=subprocess.STDOUT).returncode:
                raise ValueError(f"exit code != 0; see {log}")
    job = next((folder / "runs" / "sr_smoke" / arm).glob(f"*/{TASK}/seed{SEED}"))
    counters = json.loads((job / "counters.json").read_text())
    if counters["real_transitions"] != BUDGET or not (job / "ckpt" / "final.pt").is_file():
        raise ValueError("the resumed job did not reach the budget")
    resume = [row for row in rows(job / "progress.jsonl") if row.get("event") == "resume"]
    if len(resume) != 1 or resume[0]["step"] != STOP:
        raise ValueError("the job did not resume from its 6,200-step checkpoint")
    return dict(check(arm, job), checkpoint=str(job))


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--python", type=Path, default=Path(sys.executable))
    parser.add_argument("--output-root", type=Path, required=True)
    parser.add_argument("--workers", type=int, default=len(EXPECT))
    parser.add_argument("--arms", nargs="*", default=list(EXPECT))
    args = parser.parse_args(argv)
    args.python, args.output_root = args.python.absolute(), args.output_root.resolve()
    if args.output_root.exists() and any(args.output_root.iterdir()):
        raise SystemExit("smoke needs a new output directory")
    args.output_root.mkdir(parents=True)
    commit = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip()
    report = {}

    def attempt(arm):
        try:
            return arm, dict(state="PASS", **smoke(arm, args))
        except (OSError, ValueError, KeyError, StopIteration) as err:
            return arm, dict(state="FAIL", error=f"{type(err).__name__}: {err}")

    with ThreadPoolExecutor(max(1, min(args.workers, len(args.arms)))) as pool:
        for arm, result in pool.map(attempt, args.arms):
            report[arm] = result
            print(f"{result['state']} {arm}: {result.get('error') or result['switches']}", flush=True)
    (args.output_root / "smoke_report.json").write_text(json.dumps(
        dict(commit=commit, budget=BUDGET, stop=STOP, task=TASK, seed=SEED, arms=report), indent=2) + "\n")
    return 0 if all(result["state"] == "PASS" for result in report.values()) else 1


if __name__ == "__main__":
    raise SystemExit(main())
