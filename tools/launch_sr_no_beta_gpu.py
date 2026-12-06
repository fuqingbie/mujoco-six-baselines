#!/usr/bin/env python3
"""Run or benchmark independent SR-RMA Full jobs with fixed beta=1 evaluation."""
from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
import fcntl
import hashlib
import heapq
import json
import os
from pathlib import Path
from queue import Empty, Queue
import re
import shlex
import statistics
import subprocess
import sys

from launch_sr_rma_gpu import worker_env

ROOT = Path(__file__).resolve().parents[1]
PROTOCOL = "sr_no_beta"
ALGO = "sr_full_nobeta"
TAG = "sr-rma-no-beta-v1"
RECIPE = ROOT / "configs" / "sr_rma" / "no_beta_v1.json"
TASKS = ("halfcheetah", "hopper", "walker2d")
SEEDS = tuple(range(5))
BUDGET = 3_000_000
EPISODES = {"hopper": 2_730, "halfcheetah": 4_650, "walker2d": 1_950}
MEASURE_FROM, MEASURE_TO = 7_000, 12_000


@dataclass(frozen=True)
class Job:
    task: str
    seed: int

    @property
    def key(self):
        return f"{self.task}.seed{self.seed}"

    def directory(self, root):
        return root / "runs" / PROTOCOL / ALGO / self.task / f"seed{self.seed}"


def parse_slots(value):
    try:
        entries = [tuple(part.strip() for part in item.split("=")) for item in value.split(",")]
        slots = {device: int(count) for device, count in entries}
    except ValueError as err:
        raise argparse.ArgumentTypeError("use DEVICE=COUNT[,DEVICE=COUNT]") from err
    if (len(slots) != len(entries) or not slots
            or any(not re.fullmatch(r"[0-9]+|(?:GPU|MIG)-[A-Za-z0-9/-]+", device)
                   or count < 1 for device, count in slots.items())
            or sum(slots.values()) > len(TASKS) * len(SEEDS)):
        raise argparse.ArgumentTypeError("use distinct GPU IDs with positive counts, up to 15 slots")
    return slots


def by_device(slots):
    return [device for index in range(max(slots.values()))
            for device, count in slots.items() if index < count]


def json_file(path):
    return json.loads(path.read_text())


def write_json(path, value):
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n")
    tmp.replace(path)


def git(*args):
    return subprocess.check_output(["git", *args], cwd=ROOT, text=True).strip()


def cpu_quota():
    affinity = len(os.sched_getaffinity(0)) if hasattr(os, "sched_getaffinity") else (os.cpu_count() or 1)
    v2_root = Path("/sys/fs/cgroup")
    v2_current = v2_root
    membership = Path("/proc/self/cgroup")
    if membership.is_file():
        for row in membership.read_text().splitlines():
            if row.startswith("0::"):
                v2_current = v2_root / row[3:].lstrip("/")
    quotas = []
    for directory in (v2_current, *v2_current.parents):
        if directory == v2_root or v2_root in directory.parents:
            path = directory / "cpu.max"
            if path.is_file():
                limit, period = path.read_text().split()
                if limit != "max":
                    quotas.append(max(1, int(limit) // int(period)))
    legacy = v2_root / "cpu" / "cpu.cfs_quota_us"
    if legacy.is_file() and (limit := int(legacy.read_text())) > 0:
        period = int(legacy.with_name("cpu.cfs_period_us").read_text())
        quotas.append(max(1, limit // period))
    return min(affinity, *quotas) if quotas else affinity


def preflight(args, cpu_workers):
    if not args.python.is_file():
        raise ValueError(f"Python interpreter missing: {args.python}")
    visible = os.environ.get("CUDA_VISIBLE_DEVICES")
    for slots in args.slots:
        if visible is not None and set(slots).difference(part.strip() for part in visible.split(",")):
            raise ValueError("--slots device IDs must use the allocated CUDA_VISIBLE_DEVICES identifiers")
        if sum(slots.values()) + cpu_workers > cpu_quota():
            raise ValueError("requested GPU and CPU evaluation processes exceed this process's CPU quota")
    commit = git("rev-parse", "HEAD")
    if args.run:
        if git("status", "--porcelain", "--untracked-files=normal") or git(
            "rev-parse", "--verify", f"refs/tags/{TAG}^{{commit}}"
        ) != commit:
            raise ValueError(f"check out clean frozen source at {TAG}")
        devices = dict.fromkeys(device for slots in args.slots for device in slots)
        probe = ("import torch; assert torch.cuda.device_count() == 1; "
                 "assert torch.ones(1, device='cuda').item() == 1; print(torch.cuda.get_device_name(0))")
        for device in devices:
            print(f"CUDA probe {device}", flush=True)
            subprocess.run([str(args.python), "-B", "-c", probe], env=environment(device),
                           cwd=ROOT, check=True)
    return commit


def environment(device):
    return dict(worker_env(device), OMP_DYNAMIC="FALSE", MKL_DYNAMIC="FALSE",
                MUJOCO_GL="disable", PYTHONDONTWRITEBYTECODE="1")


def command(args, job, stage, *, pilot_root=None, pilot_config=None):
    base = [str(args.python), "-B", "-m", "mujoco_baselines.run.job"]
    key = [ALGO, job.task, str(job.seed)]
    if pilot_root is not None:
        return base + ["sr_smoke", *key, "--grid", "dev", "--device", "cuda",
                       "--config", str(pilot_config), "--output-root", str(pilot_root),
                       "--stop-after", str(MEASURE_TO), "--train-only"]
    evaluation = stage == "eval"
    return base + [PROTOCOL, *key, "--grid", "test", "--device", "cpu" if evaluation else "cuda",
                   "--output-root", str(args.output_root), "--eval-mode", "beta1",
                   "--eval-only" if evaluation else "--train-only"]


def launch(cmd, device, path, lock_fd=None):
    with path.open("a") as handle:
        handle.write(f"\n$ CUDA_VISIBLE_DEVICES={device!r} {shlex.join(cmd)}\n")
        handle.flush()
        return subprocess.run(cmd, cwd=ROOT, env=environment(device), stdout=handle,
                              stderr=subprocess.STDOUT, pass_fds=() if lock_fd is None else (lock_fd,)).returncode


def measure_pilot(root, job):
    candidates = list((root / "runs" / "sr_smoke" / ALGO).glob(f"*/{job.task}/seed{job.seed}"))
    if len(candidates) != 1:
        raise ValueError(f"expected one pilot result for {job.key} in {root}")
    with (candidates[0] / "progress.jsonl").open() as progress:
        records = {row["step"]: row["elapsed"] for line in progress
                   if isinstance((row := json.loads(line)).get("elapsed"), (int, float))}
    elapsed = records[MEASURE_TO] - records[MEASURE_FROM]
    if elapsed <= 0:
        raise ValueError(f"invalid pilot window for {job.key}")
    return (MEASURE_TO - MEASURE_FROM) / elapsed


def estimate_batch(device_rates, slots, jobs):
    available = [(0.0, index, device) for index, device in enumerate(by_device(slots))]
    heapq.heapify(available)
    for steps in jobs:
        elapsed, index, device = heapq.heappop(available)
        heapq.heappush(available, (elapsed + steps / device_rates[device], index, device))
    return max(elapsed for elapsed, _, _ in available)


def pilot(args, commit):
    if args.output_root.exists():
        raise ValueError("pilot needs a new, separate output directory")
    trials = []
    if args.run:
        args.output_root.mkdir(parents=True)
        config = args.output_root / "pilot_overrides.json"
        write_json(config, json_file(RECIPE)["selected"][ALGO])
    for ordinal, slots in enumerate(args.slots, start=1):
        root = args.output_root / f"trial{ordinal}"
        devices = by_device(slots)
        jobs = [Job(args.task, 10_000 + index) for index in range(len(devices))]
        commands = [command(args, job, "train", pilot_root=root,
                            pilot_config=args.output_root / "pilot_overrides.json") for job in jobs]
        print(f"pilot {ordinal} {slots} {MEASURE_FROM}–{MEASURE_TO} ({args.task})", flush=True)
        if not args.run:
            for cmd, device in zip(commands, devices):
                print(f"CUDA_VISIBLE_DEVICES={shlex.quote(device)} {shlex.join(cmd)}")
            continue
        root.mkdir()
        with ThreadPoolExecutor(len(jobs)) as pool:
            launched = [pool.submit(launch, cmd, device, root / f"{job.key}.log")
                        for cmd, device, job in zip(commands, devices, jobs)]
            exits = [future.result() for future in launched]
        if any(exits):
            trial = dict(slots=slots, state="FAILED", exit_codes=exits, output=str(root))
        else:
            samples = [measure_pilot(root, job) for job in jobs]
            medians = {gpu: statistics.median(rate for rate, device in zip(samples, devices) if device == gpu)
                       for gpu in slots}
            trial = dict(slots=slots, state="DONE", device_median_sps=medians, summed_sps=sum(samples),
                         slowest_sps=min(samples), full_batch_training_hours=estimate_batch(
                             medians, slots, [BUDGET] * (len(TASKS) * len(SEEDS))) / 3_600,
                         jobs=[dict(job=job.key, device=device, sps=rate)
                               for job, device, rate in zip(jobs, devices, samples)])
        trials.append(trial)
        print(json.dumps(trial), flush=True)
        successful = [row for row in trials if row["state"] == "DONE"]
        best = min(successful, key=lambda row: row["full_batch_training_hours"], default=None)
        write_json(args.output_root / "pilot_summary.json", dict(
            commit=commit, task=args.task, window=[MEASURE_FROM, MEASURE_TO],
            recommended_slots=best["slots"] if best else None, trials=trials))
    return 0 if not args.run or best else 1


def remaining(args, job):
    directory = job.directory(args.output_root)
    if not directory.exists():
        return BUDGET
    config = directory / "config.json"
    if config.exists() and json_file(config).get("device") != "cuda":
        raise ValueError(f"{job.key}: GPU batch requires its own CUDA-trained output directory")
    counters = directory / "counters.json"
    steps = json_file(counters)["real_transitions"] if counters.exists() else 0
    if type(steps) is not int or not 0 <= steps <= BUDGET:
        raise ValueError(f"{job.key}: invalid transition count {steps}")
    if steps == BUDGET and not all((directory / path).is_file() for path in ("trained.json", "ckpt/final.pt")):
        return 1  # The native training entry point seals an intact checkpoint.
    return BUDGET - steps


def validate_result(args, job, commit):
    import pyarrow.parquet as parquet

    directory = job.directory(args.output_root)
    checkpoint = directory / "ckpt" / "final.pt"
    shard = directory / "episodes.beta1.parquet"
    digest = hashlib.sha256()
    with checkpoint.open("rb") as stream:
        for block in iter(lambda: stream.read(1 << 20), b""):
            digest.update(block)
    checkpoint_sha = digest.hexdigest()
    config = json_file(directory / "config.json")
    common = dict(protocol=PROTOCOL, algo=ALGO, task=job.task, train_seed=job.seed,
                  real_transitions=BUDGET, commit=commit, checkpoint_sha256=checkpoint_sha,
                  config_hash=config["config_hash"])
    trained = json_file(directory / "trained.json")
    scored = json_file(directory / "evaluation.beta1.json")
    expected = dict(common, eval_mode="beta1", eval_grid="test", state="DONE", device="cpu",
                    n_eval_episodes=EPISODES[job.task],
                    checkpoint=str(checkpoint.relative_to(args.output_root)),
                    episodes_file=str(shard.relative_to(args.output_root)))
    if (config["device"] != "cuda" or config["code_sha"] != commit or trained != common
            or any(scored.get(key) != value for key, value in expected.items())
            or parquet.read_metadata(shard).num_rows != EPISODES[job.task]):
        raise ValueError(f"{job.key}: training and evaluation receipts or shard disagree")


def formal(args, commit):
    slots = args.slots[0]
    jobs = [Job(task, seed) for task in TASKS for seed in SEEDS]
    if args.pilot_report:
        report = json_file(args.pilot_report)
        if report.get("commit") != commit:
            raise ValueError("pilot report uses a different commit")
        for trial in report["trials"]:
            if trial.get("state") == "DONE" and trial.get("slots") == slots:
                pending = sorted((remaining(args, job) for job in jobs), reverse=True)
                seconds = estimate_batch(trial["device_median_sps"], slots, [steps for steps in pending if steps])
                print(f"Early-window pilot estimate, excluding checkpoint writes and evaluation: {seconds / 3600:.1f} h")
                break
    print(f"{len(jobs)} formal checkpoints, GPU slots {slots}, CPU eval workers {args.eval_workers}", flush=True)
    if not args.run:
        for job in jobs:
            print(f"{job.key} remaining={remaining(args, job)}")
            for stage in ("train", "eval"):
                print(shlex.join(command(args, job, stage)))
        return 0
    args.output_root.mkdir(parents=True, exist_ok=True)
    with (args.output_root / ".sr-no-beta-gpu-launch.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        logs = args.output_root / "launcher-logs"
        logs.mkdir(exist_ok=True)
        plan = [(remaining(args, job), job) for job in jobs]
        plan.sort(key=lambda row: (-row[0], -EPISODES[row[1].task], row[1].seed))
        return run_formal(args, slots, plan, logs, lock.fileno(), commit)


def run_formal(args, slots, plan, logs, lock_fd, commit):
    pending, eval_futures = Queue(), Queue()

    def run_job(job, stage, device):
        path = logs / f"{job.key}.{stage}.log"
        print(f"START {job.key} {stage} {device or 'CPU'} {path}", flush=True)
        try:
            code = launch(command(args, job, stage), device, path, lock_fd)
            if code:
                raise RuntimeError(f"exit {code}; see {path}")
            if stage == "eval":
                validate_result(args, job, commit)
        except (OSError, ValueError, RuntimeError, KeyError) as err:
            print(f"FAILED {job.key} {stage}: {err}", file=sys.stderr, flush=True)
            return False
        print(f"DONE {job.key} {stage}", flush=True)
        return True

    def train(device):
        while True:
            try:
                job = pending.get_nowait()
            except Empty:
                return True
            if not run_job(job, "train", device):
                return False  # Release the failed slot while independent slots finish.
            eval_futures.put(evaluators.submit(run_job, job, "eval", ""))

    with ThreadPoolExecutor(args.eval_workers) as evaluators:
        for steps, job in plan:
            if steps:
                pending.put(job)
            else:
                eval_futures.put(evaluators.submit(run_job, job, "eval", ""))
        devices = by_device(slots)
        if not pending.empty():
            with ThreadPoolExecutor(len(devices)) as pool:
                trained = list(pool.map(train, devices))
        else:
            trained = []
    scored = [eval_futures.get_nowait().result() for _ in range(eval_futures.qsize())]
    print(f"Validated {sum(scored)}/{len(plan)} official evaluations; {pending.qsize()} jobs undispatched.",
          flush=True)
    return 0 if all(trained) and sum(scored) == len(plan) else 1


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    modes = parser.add_subparsers(dest="mode", required=True)
    for name in ("pilot", "formal"):
        p = modes.add_parser(name)
        p.add_argument("--python", type=Path, default=Path(sys.executable))
        p.add_argument("--output-root", required=True, type=Path)
        p.add_argument("--slots", required=True, action="append", type=parse_slots,
                       help="DEVICE=COUNT[,DEVICE=COUNT]; repeat for multiple pilot trials")
        p.add_argument("--run", action="store_true", help="execute commands; default is preview")
        if name == "pilot":
            p.add_argument("--task", choices=TASKS, default=TASKS[0])
        else:
            p.add_argument("--eval-workers", type=int, default=4)
            p.add_argument("--pilot-report", type=Path)
    args = parser.parse_args(argv)
    args.python = args.python.absolute()
    args.output_root = args.output_root.resolve()
    try:
        if args.output_root.is_relative_to(ROOT) or ROOT.is_relative_to(args.output_root):
            raise ValueError("choose an independent output directory outside the checkout")
        if args.mode == "formal" and (len(args.slots) != 1 or args.eval_workers < 1):
            raise ValueError("formal needs one --slots layout and a positive --eval-workers count")
        commit = preflight(args, args.eval_workers if args.mode == "formal" else 0)
        return formal(args, commit) if args.mode == "formal" else pilot(args, commit)
    except BlockingIOError:
        parser.exit(2, "Another controller or its worker owns the output root.\n")
    except (OSError, ValueError, KeyError, subprocess.CalledProcessError) as err:
        parser.exit(2, f"{err}\n")


if __name__ == "__main__":
    raise SystemExit(main())
