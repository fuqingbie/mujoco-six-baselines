#!/usr/bin/env python3
"""Measure steady SR-RMA CUDA throughput at several per-card concurrencies."""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import statistics
import subprocess
import sys

from launch_sr_rma_gpu import parse_devices, worker_env

REPO = Path(__file__).resolve().parents[1]
FREEZE = REPO / "configs" / "sr_rma" / "fixed_final_v1.json"
TASKS = ("hopper", "halfcheetah", "walker2d")


def concurrency(value):
    try:
        sizes = tuple(int(item) for item in value.split(","))
    except ValueError as err:
        raise argparse.ArgumentTypeError("concurrency values must be integers") from err
    if not sizes or min(sizes) < 1 or len(set(sizes)) != len(sizes):
        raise argparse.ArgumentTypeError("concurrency values must be distinct positive integers")
    return sizes


def measure(job, start, stop):
    records = [json.loads(line) for line in (job / "progress.jsonl").read_text().splitlines()]
    by_step = {r["step"]: r["elapsed"] for r in records
               if isinstance(r.get("elapsed"), (int, float))}
    elapsed = by_step[stop] - by_step[start]
    if elapsed <= 0:
        raise ValueError(f"nonpositive measurement interval in {job}")
    return (stop - start) / elapsed


def trial(args, size, cfg_path, run_dir):
    run_dir.mkdir(parents=True)
    children = []
    allocation = [(device, order) for order in range(size) for device in args.devices]
    try:
        for seed, (device, _) in enumerate(allocation, start=10_000):
            log = run_dir / f"seed{seed}.log"
            command = [
                "nice", "-n", "10", str(args.python), "-m", "mujoco_baselines.run.job",
                "sr_smoke", "sr_full", args.task, str(seed), "--grid", "dev", "--device", "cuda",
                "--config", str(cfg_path), "--output-root", str(run_dir),
                "--stop-after", str(args.stop), "--train-only",
            ]
            with log.open("w") as handle:
                child = subprocess.Popen(command, cwd=REPO, env=worker_env(device),
                                         stdout=handle, stderr=subprocess.STDOUT)
            children.append((seed, device, child, log))
        measured = []
        for seed, device, child, log in children:
            if child.wait() != 0:
                raise RuntimeError(f"benchmark CUDA job failed (see {log})")
            candidates = list((run_dir / "runs" / "sr_smoke" / "sr_full").glob(
                f"*/{args.task}/seed{seed}"
            ))
            if len(candidates) != 1:
                raise RuntimeError(f"expected one benchmark result for seed {seed}: {candidates}")
            measured.append({"device": device, "seed": seed,
                             "sps": measure(candidates[0], args.start, args.stop)})
    finally:
        pending = [child for _, _, child, _ in children if child.poll() is None]
        for child in pending:
            child.terminate()
        for child in pending:
            child.wait()
    rates = [row["sps"] for row in measured]
    return dict(jobs_per_gpu=size, task=args.task, window=[args.start, args.stop],
                summed_sps=sum(rates), median_sps=statistics.median(rates),
                slowest_sps=min(rates), jobs=measured)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--output-root", type=Path, required=True,
                   help="new directory for disposable speed pilots")
    p.add_argument("--devices", type=parse_devices, required=True)
    p.add_argument("--per-gpu", type=concurrency, default=(1, 2))
    p.add_argument("--python", type=Path, default=Path(sys.executable))
    p.add_argument("--task", choices=TASKS, default="hopper")
    p.add_argument("--start", type=int, default=7_000)
    p.add_argument("--stop", type=int, default=12_000)
    args = p.parse_args()
    if not 5_000 < args.start < args.stop < 200_000 or args.start % 1000 or args.stop % 1000:
        p.error("measurement must use logged multiples of 1,000 after 5,000 and before 200,000")
    if args.output_root.exists():
        p.error("--output-root must be a new directory")
    visible = os.environ.get("CUDA_VISIBLE_DEVICES")
    if visible is not None and not set(args.devices) <= {part.strip() for part in visible.split(",")}:
        p.error("benchmark only explicitly allocated CUDA devices")
    args.output_root = args.output_root.resolve()
    args.python = args.python.absolute()
    for device in args.devices:
        subprocess.run([str(args.python), "-c",
                        "import torch; assert torch.cuda.device_count() == 1;"
                        "print(torch.ones(1, device='cuda').item())"],
                       env=worker_env(device), cwd=REPO, check=True)
    args.output_root.mkdir(parents=True)
    cfg = json.loads(FREEZE.read_text())["selected"]["sr_full"]
    cfg_path = args.output_root / "sr_full.config.json"
    cfg_path.write_text(json.dumps(cfg, indent=2) + "\n")
    results = []
    for size in args.per_gpu:
        result = trial(args, size, cfg_path, args.output_root / f"per-gpu-{size}")
        results.append(result)
        print(json.dumps(result), flush=True)
    best = max(results, key=lambda result: result["summed_sps"])
    report = {
        "recommended_jobs_per_gpu_from_pilot": best["jobs_per_gpu"],
        "measurement": "post-warmup early training, excludes evaluation and the later online-gate phase",
        "trials": results,
    }
    out = args.output_root / "benchmark_summary.json"
    out.write_text(json.dumps(report, indent=2) + "\n")
    print(out, flush=True)


if __name__ == "__main__":
    main()
