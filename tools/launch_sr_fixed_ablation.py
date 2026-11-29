#!/usr/bin/env python3
"""Launch the frozen SR-RMA fixed-beta ablation batch (two variants x 3 tasks x seeds 0-2).

Ordering: finished checkpoints first (their CPU evaluations re-enter the queue
immediately), then longest expected remaining work first. Within a task the
two variants alternate so both groups occupy the GPU pool from the start.
"""
from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
import fcntl
import json
import os
from pathlib import Path
from queue import Empty, Queue
import shlex
import subprocess
import sys
import threading

from launch_sr_rma_gpu import parse_devices, worker_env

ROOT = Path(__file__).resolve().parents[1]
TAG = "sr-rma-fixed-ablation-v1"
FROZEN = ROOT / "configs" / "sr_rma" / "fixed_ablation_v1.json"
TASKS = ("hopper", "halfcheetah", "walker2d")
MODES = {"sr_full_nodyn": "betamin", "sr_full_noprobe": "betamin"}
SEEDS = (0, 1, 2)
# Realized per-job wall clock of the frozen Full run at 4 jobs/GPU on the same
# dual-H20 node; used only for LPT ordering and the ETA print.
TASK_HOURS = {"halfcheetah": 26.5, "hopper": 26.2, "walker2d": 26.0}
BUDGET = 3_000_000


@dataclass(frozen=True)
class Job:
    algo: str
    task: str
    seed: int

    @property
    def key(self):
        return f"{self.algo}-{self.task}-s{self.seed}"

    @property
    def expected_hours(self):
        return TASK_HOURS[self.task]


def plan():
    return product_lpt(TASKS, SEEDS, MODES)


def product_lpt(tasks, seeds, modes):
    """Interleave the variants inside each task, longest-expected tasks first."""
    order = []
    for task in sorted(tasks, key=lambda t: -TASK_HOURS[t]):
        for seed in seeds:
            algos = list(modes) if seed % 2 == 0 else list(reversed(list(modes)))
            for algo in algos:
                order.append(Job(algo, task, seed))
    return order


def remaining(root, job):
    counter = root / "runs" / "sr_fixed_ablation" / job.algo / job.task / f"seed{job.seed}" / "counters.json"
    try:
        steps = int(json.loads(counter.read_text())["real_transitions"])
    except (OSError, ValueError, TypeError, KeyError):
        return BUDGET
    return BUDGET - steps if 0 <= steps <= BUDGET else BUDGET


def command(args, job, *, evaluate=False):
    return ["nice", "-n", "10", str(args.python), "-m", "mujoco_baselines.run.job",
            "sr_fixed_ablation", job.algo, job.task, str(job.seed), "--grid", "test",
            "--device", "cpu" if evaluate else "cuda", "--output-root", str(args.output_root),
            "--eval-mode", MODES[job.algo], "--eval-only" if evaluate else "--train-only"]


def launch(args, job, device, *, evaluate=False):
    stage = "eval" if evaluate else "train"
    path = args.output_root / "launcher-logs" / f"{job.key}.{stage}.log"
    cmd = command(args, job, evaluate=evaluate)
    label = "CPU" if evaluate else f"GPU {device}"
    print(f"[{label}] {stage} {job.key} -> {path}", flush=True)
    try:
        with path.open("a") as handle:
            handle.write(f"\n$ {shlex.join(cmd)}\n")
            handle.flush()
            rc = subprocess.run(cmd, cwd=ROOT, env=worker_env(device), stdout=handle,
                                stderr=subprocess.STDOUT).returncode
    except OSError as error:
        print(f"[{label}] {stage} {job.key} could not start: {error}",
              file=sys.stderr, flush=True)
        return False
    if rc:
        print(f"[{label}] {stage} {job.key} exited {rc}; see {path}",
              file=sys.stderr, flush=True)
    return rc == 0


def schedule(args, jobs):
    pending = Queue()
    for job in jobs:
        pending.put(job)
    stop_dispatch = threading.Event()
    evaluations = Queue()

    def train(slot):
        while not stop_dispatch.is_set():
            try:
                job = pending.get_nowait()
            except Empty:
                return
            if not launch(args, job, slot):
                stop_dispatch.set()
                return
            evaluations.put(evaluation.submit(launch, args, job, "", evaluate=True))

    slots = [device for device in args.devices for _ in range(args.per_gpu)]
    with ThreadPoolExecutor(max_workers=args.eval_workers) as evaluation:
        with ThreadPoolExecutor(max_workers=len(slots)) as training:
            list(training.map(train, slots))
    if stop_dispatch.is_set():
        print(f"Training dispatch paused; {pending.qsize()} job(s) await launch.",
              file=sys.stderr, flush=True)
    eval_results = [evaluations.get_nowait().result() for _ in range(evaluations.qsize())]
    return not stop_dispatch.is_set() and all(eval_results)


def preflight(args):
    visible = os.environ.get("CUDA_VISIBLE_DEVICES")
    if visible is not None and not set(args.devices) <= {part.strip() for part in visible.split(",")}:
        raise ValueError("--devices must stay within CUDA_VISIBLE_DEVICES")
    if not args.python.is_file():
        raise ValueError(f"Python interpreter missing: {args.python}")
    if subprocess.check_output(
        ["git", "status", "--porcelain", "--untracked-files=normal"], cwd=ROOT, text=True
    ).strip():
        raise ValueError("run from a clean, isolated checkout")
    head = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip()
    tag = subprocess.check_output(
        ["git", "rev-parse", "--verify", f"refs/tags/{TAG}^{{commit}}"], cwd=ROOT, text=True
    ).strip()
    if head != tag:
        raise ValueError(f"check out the frozen {TAG} tag for formal execution")


def execute(args, jobs):
    args.output_root.mkdir(parents=True, exist_ok=True)
    with (args.output_root / ".sr-ablation-launch.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        (args.output_root / "launcher-logs").mkdir(exist_ok=True)
        probe = ("import torch; assert torch.cuda.device_count() == 1; "
                 "assert torch.ones(1, device='cuda').item() == 1; "
                 "print(torch.cuda.get_device_name(0))")
        for device in args.devices:
            subprocess.run([str(args.python), "-c", probe], cwd=ROOT, env=worker_env(device), check=True)
        return 0 if schedule(args, jobs) else 1


def eta(args, jobs):
    work = [remaining(args.output_root, job) for job in jobs]
    slots = args.per_gpu * len(args.devices)
    if not work or not slots:
        return 0.0
    # LPT on the measured per-job rate; the tail speeds up when few jobs remain,
    # so the constant-rate estimate is an upper bound on the makespan.
    hours = sorted((w / BUDGET * j.expected_hours for w, j in zip(work, jobs)), reverse=True)
    available = [0.0] * slots
    for hour in hours:
        earliest = min(range(slots), key=lambda i: available[i])
        available[earliest] += hour
    return max(available)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-root", type=Path, required=True)
    parser.add_argument("--python", type=Path, default=Path(sys.executable))
    parser.add_argument("--devices", type=parse_devices, required=True)
    parser.add_argument("--per-gpu", type=int, choices=(1, 2, 4), default=4,
                        help="training processes per GPU; 4 reproduced ~256 sps on the dual-H20 node")
    parser.add_argument("--eval-workers", type=int, default=2)
    parser.add_argument("--run", action="store_true", help="launch; default prints the plan")
    args = parser.parse_args(argv)
    args.output_root = args.output_root.resolve()
    args.python = args.python.absolute()
    try:
        if args.eval_workers < 1:
            raise ValueError("--eval-workers must be positive")
        if any(args.output_root.is_relative_to(path) for path in (
            ROOT, Path("/root/mjbexp"), Path("/root/mjbexp-sr-rma"),
            Path("/root/mjbexp-sr-rma-results"), Path("/root/mjbexp-sr-rma-fixed-results"),
            Path("/root/sr-rma-fast-handoff"),
        )):
            raise ValueError("use a dedicated output directory outside training checkouts and frozen results")
        if not FROZEN.is_file():
            raise ValueError(f"missing frozen configuration: {FROZEN}")
        jobs = plan()
        # Resume support: completed checkpoints re-queue their evaluation first,
        # then the longest remaining work is dispatched first.
        jobs.sort(key=lambda job: (remaining(args.output_root, job) > 0,
                                   -remaining(args.output_root, job) * job.expected_hours))
        print(f"{len(jobs)} CUDA training jobs and {len(jobs)} CPU evaluations "
              f"on completion, {args.per_gpu} train slot(s)/GPU, "
              f"{args.eval_workers} CPU eval workers", flush=True)
        print(f"LPT makespan estimate at the constant per-job rate: {eta(args, jobs):.1f} h",
              flush=True)
        for job in jobs:
            print(shlex.join(command(args, job)), flush=True)
            print(shlex.join(command(args, job, evaluate=True)), flush=True)
        if not args.run:
            return 0
        preflight(args)
        return execute(args, jobs)
    except (ValueError, OSError, subprocess.CalledProcessError) as exc:
        parser.exit(2, f"{exc}\n")
    except BlockingIOError:
        parser.exit(2, "Another ablation launcher holds the output lock.\n")


if __name__ == "__main__":
    raise SystemExit(main())
