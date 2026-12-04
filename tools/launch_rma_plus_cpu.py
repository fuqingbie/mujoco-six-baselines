#!/usr/bin/env python3
"""Run the frozen RMA+ ablation and paired evaluations on dedicated CPU cores."""
from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
import fcntl
import json
import os
from pathlib import Path
import shlex
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]
PROTOCOL = "sr_rma_plus"
TAG = "sr-rma-plus-v1"
TASKS = ("hopper", "halfcheetah", "walker2d")
SEEDS = (0, 1, 2)
THREADS = 8


def parse_job(spec):
    task, _, seed = spec.partition(":")
    if task not in TASKS or seed not in tuple(map(str, SEEDS)):
        raise argparse.ArgumentTypeError("use environment:seed, with seed 0, 1, or 2")
    return task, int(seed)


def physical_cpus():
    allowed = os.sched_getaffinity(0)
    cores = {}
    for cpu in sorted(allowed):
        siblings = Path(f"/sys/devices/system/cpu/cpu{cpu}/topology/thread_siblings_list")
        cores.setdefault(siblings.read_text().strip(), cpu)
    return list(cores.values())


def allocations(args):
    available = physical_cpus()
    if args.cores:
        requested = [int(value) for value in args.cores.split(",")]
        if len(set(requested)) != len(requested) or not set(requested) <= set(available):
            raise ValueError("--cores must list distinct allowed physical core representatives")
        available = requested
    if len(available) < THREADS * len(args.jobs) or len(args.jobs) > 4:
        raise ValueError("each job needs eight physical cores, with up to four per node")
    return [(task, seed, tuple(available[i * THREADS:(i + 1) * THREADS]))
            for i, (task, seed) in enumerate(args.jobs)]


def command(args, task, seed, cpus, beta, evaluate):
    return ["taskset", "-c", ",".join(map(str, cpus)), str(args.python), "-B",
            "-m", "mujoco_baselines.run.job", PROTOCOL, PROTOCOL, task, str(seed),
            "--grid", "test", "--device", "cpu", "--output-root", str(args.output_root),
            "--eval-mode", beta, "--eval-only" if evaluate else "--train-only"]


def run_job(args, allocation):
    task, seed, cpus = allocation
    label = f"{task}.seed{seed}"
    stages = [("train", "beta1", False), ("eval-beta1", "beta1", True)]
    if not args.primary_only:
        stages.append(("eval-betamin", "betamin", True))
    for stage, mode, evaluate in stages:
        threads = "1" if evaluate else str(THREADS)
        environment = dict(os.environ, MUJOCO_GL="disable", CUDA_VISIBLE_DEVICES="",
                           OMP_NUM_THREADS=threads, MKL_NUM_THREADS=threads, OPENBLAS_NUM_THREADS="1",
                           OMP_DYNAMIC="FALSE", MKL_DYNAMIC="FALSE", PYTHONUNBUFFERED="1",
                           PYTHONDONTWRITEBYTECODE="1")
        cmd = command(args, task, seed, cpus, mode, evaluate)
        print(f"START {label} {stage}", flush=True)
        with (args.output_root / "launcher-logs" / f"{label}.{stage}.log").open("a") as log:
            log.write(f"\n$ {shlex.join(cmd)}\n")
            log.flush()
            code = subprocess.run(cmd, cwd=ROOT, env=environment, stdout=log, stderr=subprocess.STDOUT).returncode
        print(f"{label} {stage} exited {code}", flush=True)
        if code:
            return False
    return True


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-root", required=True, type=Path)
    parser.add_argument("--python", type=Path, default=Path(sys.executable))
    parser.add_argument("--jobs", nargs="+", type=parse_job, required=True)
    parser.add_argument("--cores", help="ordered, comma-separated physical core representatives")
    parser.add_argument("--primary-only", action="store_true", help="skip the paired β=0.25 evaluation")
    parser.add_argument("--run", action="store_true", help="launch; default prints the plan")
    args = parser.parse_args()
    args.output_root = args.output_root.resolve()
    args.python = args.python.absolute()
    try:
        if args.output_root.is_relative_to(ROOT) or not args.python.is_file():
            raise ValueError("use an existing Python and a separate output directory")
        if len(set(args.jobs)) != len(args.jobs):
            raise ValueError("each environment and seed may occur only once")
        assign = allocations(args)
        git = ["git", "-C", str(ROOT)]
        head = subprocess.check_output([*git, "rev-parse", "HEAD"], text=True).strip()
        tag = subprocess.check_output([*git, "rev-parse", f"refs/tags/{TAG}^{{commit}}"], text=True).strip()
        if head != tag or subprocess.check_output([*git, "status", "--porcelain"], text=True).strip():
            raise ValueError(f"use the clean source frozen at {TAG}")
        plan = dict(commit=head, training_device="cpu", training_steps=3_000_000,
                    allocation=[{"task": task, "seed": seed, "cores": cpus} for task, seed, cpus in assign],
                    evaluation_modes=["beta1"] if args.primary_only else ["beta1", "betamin"])
        raw = json.dumps(plan, indent=2) + "\n"
        print(raw, end="", flush=True)
        if not args.run:
            return 0
        (args.output_root / "launcher-logs").mkdir(parents=True, exist_ok=True)
        with (args.output_root / ".launcher.lock").open("a") as lock:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            path = args.output_root / "launch_plan.json"
            if path.exists() and path.read_text() != raw:
                raise ValueError("output directory belongs to a different allocation")
            temporary = path.with_suffix(".tmp")
            temporary.write_text(raw)
            temporary.replace(path)
            with ThreadPoolExecutor(len(assign)) as pool:
                futures = [pool.submit(run_job, args, job) for job in assign]
                values = [job.result() for job in futures]
            return 0 if all(values) else 1
    except (OSError, ValueError, subprocess.CalledProcessError) as exc:
        parser.exit(1, f"{exc}\n")


if __name__ == "__main__":
    raise SystemExit(main())
