"""Validate matched CPU/CUDA timing and the DEV smoke gate before the full sweep."""
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
from statistics import mean, median

from ..constants import TASKS
from .sr import atomic_json, config_digest, configuration, read_json

ALGOS = ("sr_full", "rma_tuned")


def smoke_dir(root, algo, task, budget):
    sha = config_digest(configuration(algo, {}, budget))
    return root / "runs" / "sr_smoke" / algo / sha[:8] / task / "seed0"


def load_rows(path):
    with path.open() as handle:
        return [json.loads(line) for line in handle if line.strip()]


def completed_score(job, step, partial=False):
    path = job / "progress_eval" / f"step{step}" if partial else job
    row = read_json(path / "evaluation.gated.json")
    if (row["state"] != "DONE" or row["real_transitions"] != step
            or row["n_eval_episodes"] != 160 or row["eval_grid"] != "dev"):
        raise ValueError(f"missing or invalid G1 DEV evaluation: {path}")


def episode_mean(rows, maximum):
    episodes = [float(row["episode_return"]) for row in rows if row["step"] <= maximum]
    if len(episodes) < 20 or not all(math.isfinite(x) for x in episodes[-20:]):
        raise ValueError(f"expected at least 20 finite episode returns through step {maximum}")
    return mean(episodes[-20:])


def receipt(args):
    hopper_sr = smoke_dir(args.cuda_root, "sr_full", "hopper", 300_000)
    hopper_rma = smoke_dir(args.cuda_root, "rma_tuned", "hopper", 600_000)
    for step in range(50_000, 300_001, 50_000):
        completed_score(hopper_sr, step, partial=step < 300_000)
        completed_score(hopper_rma, step, partial=True)
    for task in TASKS[1:]:
        for algo in ALGOS:
            completed_score(smoke_dir(args.cuda_root, algo, task, 20_000), 20_000)

    scores = load_rows(hopper_sr / "progress.jsonl")
    dyn = [(row["step"], row["L_dyn"]) for row in scores if row.get("L_dyn") is not None]
    tracked = ("L_dyn", "L_cons", "L_probe", "q_loss", "actor_loss", "alpha")
    finite = all(math.isfinite(row[key]) for row in scores for key in tracked
                 if row.get(key) is not None)
    early = median(value for step, value in dyn if 25_000 <= step <= 50_000)
    late = median(value for step, value in dyn if 250_000 <= step <= 300_000)
    original = [row for row in load_rows(args.original_rma_progress)
                if row.get("phase") == 1 and "episode" in row and "episode_return" in row]
    if not original or max(row["step"] for row in original) < 295_000:
        raise ValueError("RMA Hopper seed 0 source progress must include Phase 1 around 300,000 steps")
    ref = episode_mean(original, 299_999)  # original RMA logs zero-based steps
    sr = episode_mean(load_rows(hopper_sr / "train_episodes.jsonl"), 300_000)

    speeds = {}
    for algo in ALGOS:
        speeds[algo] = {}
        for device in ("cuda", "cpu"):
            job = smoke_dir(args.speed_root / device, algo, "hopper", 20_000)
            if read_json(job / "counters.json")["real_transitions"] != 20_000:
                raise ValueError(f"incomplete matched speed pilot: {job}")
            elapsed = read_json(job / "train_metrics.json")["train_wall_s"]
            sps = 20_000 / elapsed
            speeds[algo][device] = dict(sps=sps, estimated_3m_hours=3_000_000 / sps / 3600)
        speeds[algo]["faster_device"] = max(
            ("cuda", "cpu"), key=lambda device: speeds[algo][device]["sps"]
        )

    return dict(
        g1_pass=finite and late < early and ref > 0 and sr >= .8 * ref,
        finite=finite, dyn_median_early=early, dyn_median_late=late,
        original_rma_phase1_hopper_last20_mean=ref, sr_full_hopper_last20_mean=sr,
        speed_pilots=speeds, test_log=str(args.test_log),
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for flag in ("cuda-root", "speed-root", "original-rma-progress", "test-log", "receipt"):
        parser.add_argument(f"--{flag}", type=Path, required=True)
    args = parser.parse_args()
    if not args.test_log.is_file() or "passed" not in args.test_log.read_text().splitlines()[-1]:
        parser.error("--test-log must be the saved successful pytest summary")
    result = receipt(args)
    args.receipt.parent.mkdir(parents=True, exist_ok=True)
    atomic_json(args.receipt, result)
    print(json.dumps(result, indent=2))
    return 0 if result["g1_pass"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
