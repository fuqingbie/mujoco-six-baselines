#!/usr/bin/env python3
"""Plan and run SR-RMA experiment waves on the GPU training node."""

from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
import fcntl
import hashlib
from itertools import product
import json
import os
from pathlib import Path
from queue import Empty, Queue
import shlex
import subprocess
import sys
import threading
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
TASKS = ("hopper", "halfcheetah", "walker2d")
FINAL_ALGOS = ("rma_tuned", "sr_c", "sr_ca", "sr_strict", "sr_full")
GATED_ALGOS = ("sr_strict", "sr_full")


@dataclass(frozen=True)
class Work:
    protocol: str
    algo: str
    task: str
    seed: int
    overrides: dict[str, Any] = field(default_factory=dict)
    eval_mode: str = "gated"
    budget: int | None = None
    stop_after: int | None = None
    eval_only: bool = False
    train_only: bool = False

    @property
    def config_bytes(self) -> str:
        return json.dumps(self.overrides, sort_keys=True, separators=(",", ":")) + "\n"

    @property
    def key(self) -> str:
        code = hashlib.sha256(self.config_bytes.encode()).hexdigest()[:12]
        key = f"{self.protocol}-{self.algo}-{self.task}-seed{self.seed}-{code}-{self.eval_mode}"
        if self.stop_after is not None:
            return f"{key}-step{self.stop_after}"
        return key


def dev_matrix() -> list[Work]:
    candidates = {
        "sr_full": [dict(beta_min=b, lambda_probe=p)
                    for b, p in product((0.25, 0.5), (0.0, 0.1))],
        "sr_strict": [dict(beta_min=b, lambda_probe=p)
                      for b, p in product((0.25, 0.5), (0.0, 0.1))],
        "rma_tuned": [dict(batch_size=b, adapter_lr=a, history_length=h)
                      for b, a, h in product((32, 256), (3e-4, 1e-3), (30, 50))],
    }
    return [Work("sr_dev", algo, task, seed, config)
            for algo, configs in candidates.items()
            for config, task, seed in product(configs, TASKS, (100, 101))]


def g1_waves() -> list[list[Work]]:
    hopper_budgets = {"sr_full": 300_000, "rma_tuned": 600_000}
    waves = [
        [Work("sr_smoke", algo, "hopper", 0, budget=budget, stop_after=step)
         for algo, budget in hopper_budgets.items()]
        for step in range(50_000, 300_001, 50_000)
    ]
    short_jobs = tuple(product(TASKS[1:], hopper_budgets))
    waves[0].extend(Work("sr_smoke", algo, task, 0, budget=20_000, stop_after=7_500,
                         train_only=True) for task, algo in short_jobs)
    waves[1].extend(Work("sr_smoke", algo, task, 0, budget=20_000)
                    for task, algo in short_jobs)
    return waves


def eval_controls(protocol: str, selected: dict, algos: tuple[str, ...], seeds) -> list[Work]:
    return [Work(protocol, algo, task, seed, selected[algo], eval_mode=mode, eval_only=True)
            for algo, task, seed, mode in product(algos, TASKS, seeds, ("beta1", "betamin"))]


def parse_devices(value: str) -> list[str]:
    values = [part.strip() for part in value.split(",")]
    invalid = not all(values) or "-1" in values or len(set(values)) != len(values)
    if invalid:
        raise argparse.ArgumentTypeError("pass comma-separated distinct CUDA device IDs or UUIDs")
    return values


def read_mapping(path: Path | None, label: str) -> dict:
    if path is None:
        raise ValueError(f"{label} is required for this stage")
    result = json.loads(path.read_text())
    if not isinstance(result, dict):
        raise ValueError(f"{label} must contain a JSON object")
    return result


def selected_configs(record: dict, algos: tuple[str, ...]) -> dict:
    selected = record.get("selected")
    if not isinstance(selected, dict) or any(not isinstance(selected.get(a), dict) for a in algos):
        raise ValueError(f"selected must contain sparse config objects for {', '.join(algos)}")
    return selected


def stages(args) -> list[list[Work]]:
    if args.stage == "g1":
        return g1_waves()
    gate = read_mapping(args.gate_file, "--gate-file")
    if gate.get("g1_pass") is not True:
        raise ValueError("development and final runs require a recorded G1 pass")
    if args.stage == "dev":
        return [dev_matrix()]
    if args.stage == "dev-retry":
        selection = read_mapping(args.selection_file, "--selection-file")
        selected = selected_configs(selection, GATED_ALGOS)
        if selection.get("g2", {}).get("state") != "FAIL" or args.retry_round is None:
            raise ValueError("DEV retry requires a completed failing G2 selection and --retry-round")
        first = {"p_beta_one": 0.25, "gate_train_probability": 0.5}
        first_run = all(all(selected[algo].get(key) == value for key, value in first.items())
                        for algo in GATED_ALGOS)
        second_run = any(selected[algo].get("history_length") == 30 for algo in GATED_ALGOS)
        if (args.retry_round == 1 and first_run) or (args.retry_round == 2 and (not first_run or second_run)):
            raise ValueError("selection is not from the immediately preceding DEV round")
        changes = first if args.retry_round == 1 else dict(lambda_probe=0.3, history_length=30)
        retry = {algo: {**selected[algo], **changes} for algo in GATED_ALGOS}
        training = [Work("sr_dev", algo, task, seed, retry[algo])
                    for algo, task, seed in product(GATED_ALGOS, TASKS, (100, 101))]
        return [training, eval_controls("sr_dev", retry, ("sr_full",), (100, 101))]
    if args.stage == "dev-controls":
        selection = read_mapping(args.selection_file, "--selection-file")
        selected = selected_configs(selection, ("sr_full",))
        return [eval_controls("sr_dev", selected, ("sr_full",), (100, 101))]
    selected = selected_configs(gate, FINAL_ALGOS)
    if gate.get("g2_pass") is not True or gate.get("gate") != "sr-rma-final-v1":
        raise ValueError("final runs require the locked G1/G2 gate file")
    head = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip()
    tag = subprocess.check_output(
        ["git", "rev-parse", "refs/tags/sr-rma-final-v1^{commit}"], cwd=ROOT, text=True
    ).strip()
    if head != tag or gate.get("commit") != head:
        raise ValueError("checkout HEAD, sr-rma-final-v1 tag and gate commit must match")
    if subprocess.check_output(
        ["git", "status", "--porcelain", "--untracked-files=normal"], cwd=ROOT, text=True
    ).strip():
        raise ValueError("the final tag checkout must be clean and use a separate --output-root")
    primary = [Work("sr_final", a, t, s, selected[a])
               for a, t, s in product(FINAL_ALGOS, TASKS, range(5))]
    return [primary, eval_controls("sr_final", selected, GATED_ALGOS, range(5))]


def command(args, work: Work, *, write_config: bool = True) -> list[str]:
    cfg = args.output_root / "launcher-configs" / f"{work.key}.json"
    if write_config:
        cfg.parent.mkdir(parents=True, exist_ok=True)
        if cfg.exists() and cfg.read_text() != work.config_bytes:
            raise ValueError(f"preexisting launch configuration differs: {cfg}")
        cfg.write_text(work.config_bytes)
    cmd = ["nice", "-n", "10", str(args.python), "-m", "mujoco_baselines.run.job",
           work.protocol, work.algo, work.task, str(work.seed),
           "--grid", "test" if work.protocol == "sr_final" else "dev",
           "--config", str(cfg), "--device", args.device, "--output-root", str(args.output_root),
           "--eval-mode", work.eval_mode]
    if work.budget is not None:
        cmd.extend(["--budget", str(work.budget)])
    if work.stop_after is not None:
        cmd.extend(["--stop-after", str(work.stop_after)])
    if work.eval_only:
        cmd.append("--eval-only")
    if work.train_only:
        cmd.append("--train-only")
    if work.protocol == "sr_final":
        cmd.extend(["--gate-file", str(args.gate_file)])
        if work.algo in GATED_ALGOS and work.eval_mode == "gated":
            cmd.append("--trace")
    return cmd


def worker_env(device: str) -> dict[str, str]:
    return dict(os.environ, CUDA_VISIBLE_DEVICES=device, OMP_NUM_THREADS="1",
                MKL_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1", PYTHONUNBUFFERED="1",
                CUDA_MPS_PIPE_DIRECTORY="/tmp/mjb-no-mps")


def run_wave(args, wave: list[Work]) -> bool:
    scripts = Queue()
    receipt_dir = args.output_root / "launcher-receipts"
    if args.stage == "g1":
        receipt_dir.mkdir(parents=True, exist_ok=True)
    for work in wave:
        cmd = command(args, work)
        receipt = receipt_dir / f"{work.key}.json" if args.stage == "g1" else None
        evidence = json.dumps({"commit": args.head, "command": cmd}, sort_keys=True) + "\n"
        if receipt is not None and receipt.exists():
            if receipt.read_text() != evidence:
                raise ValueError(f"launch receipt differs; run the changed smoke plan under a new root: {receipt}")
            print(f"[done] {work.key}", flush=True)
            continue
        scripts.put((work, cmd, receipt, evidence))
    stop = threading.Event()

    def worker(slot: str):
        env = worker_env(slot if args.device == "cuda" else "")
        label = f"GPU {slot}" if args.device == "cuda" else f"CPU worker {slot}"
        while not stop.is_set():
            try:
                work, cmd, receipt, evidence = scripts.get_nowait()
            except Empty:
                return
            log_path = args.output_root / "launcher-logs" / f"{work.key}.log"
            try:
                log_path.parent.mkdir(parents=True, exist_ok=True)
                print(f"[{label}] {work.key} -> {log_path}", flush=True)
                with log_path.open("a") as log:
                    log.write(f"\n$ {shlex.join(cmd)}\n")
                    log.flush()
                    code = subprocess.run(cmd, cwd=ROOT, env=env, stdout=log,
                                          stderr=subprocess.STDOUT).returncode
                if code == 0:
                    if receipt is not None:
                        pending = receipt.with_suffix(".tmp")
                        pending.write_text(evidence)
                        pending.replace(receipt)
                    continue
                print(f"[{label}] {work.key} exited {code}", file=sys.stderr, flush=True)
            except OSError as exc:
                print(f"[{label}] {work.key}: {exc}", file=sys.stderr, flush=True)
            stop.set()
            return

    with ThreadPoolExecutor(max_workers=len(args.slots)) as executor:
        list(executor.map(worker, args.slots))
    if stop.is_set():
        print(f"Wave paused after failure. {scripts.qsize()} jobs remain unlaunched.",
              file=sys.stderr, flush=True)
    return not stop.is_set()


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("g1", "dev", "dev-controls", "dev-retry", "final"))
    parser.add_argument("--output-root", type=Path, required=True,
                        help="isolated SR-RMA work and results directory")
    parser.add_argument("--python", type=Path, default=Path(sys.executable))
    parser.add_argument("--device", choices=("cuda", "cpu"), default="cuda")
    parser.add_argument("--devices", type=parse_devices,
                        help="allocated CUDA device IDs or UUIDs; one job per device")
    parser.add_argument("--workers", type=int,
                        help="explicit concurrency limit for CPU jobs on this node")
    parser.add_argument("--gate-file", type=Path)
    parser.add_argument("--selection-file", type=Path)
    parser.add_argument("--retry-round", type=int, choices=(1, 2))
    parser.add_argument("--run", action="store_true", help="launch jobs; default only prints the plan")
    args = parser.parse_args(argv)
    args.output_root = args.output_root.resolve()
    args.python = args.python.absolute()
    for option in ("gate_file", "selection_file"):
        path = getattr(args, option)
        if path is not None:
            setattr(args, option, path.resolve())
    try:
        if any(args.output_root.is_relative_to(path) for path in (ROOT, Path("/root/mjbexp"))):
            raise ValueError("use an output directory separate from both training checkouts")
        waves = stages(args)
        print(f"{args.stage}: {sum(len(wave) for wave in waves)} jobs, "
              f"{len(waves)} sequential wave(s)", flush=True)
        for wave in waves:
            for work in wave:
                print(shlex.join(command(args, work, write_config=False)), flush=True)
        if not args.run:
            return 0
        if args.device == "cuda":
            if not args.devices or args.workers is not None:
                raise ValueError("CUDA execution requires allocated --devices")
            visible = os.environ.get("CUDA_VISIBLE_DEVICES")
            if visible is not None and not set(args.devices) <= {part.strip() for part in visible.split(",")}:
                raise ValueError("--devices must stay within CUDA_VISIBLE_DEVICES")
            args.slots = args.devices
        else:
            if args.devices is not None or args.workers is None or args.workers < 1:
                raise ValueError("CPU execution requires a positive --workers count")
            args.slots = [str(i) for i in range(1, args.workers + 1)]
        if not args.python.is_file():
            raise ValueError(f"Python environment first must exist: {args.python}")
        args.head = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip()
        args.output_root.mkdir(parents=True, exist_ok=True)
        with (args.output_root / ".sr-rma-gpu-launch.lock").open("w") as lock:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            probe = ("import torch; assert torch.cuda.device_count() == 1; "
                     "x = torch.ones(1, device='cuda'); assert x.item() == 1; "
                     "print(torch.cuda.get_device_name(0))")
            if args.device == "cuda":
                for device in args.slots:
                    subprocess.run([str(args.python), "-c", probe], cwd=ROOT, env=worker_env(device),
                                   check=True)
            for wave in waves:
                if not run_wave(args, wave):
                    return 1
    except (ValueError, OSError, subprocess.CalledProcessError) as exc:
        parser.exit(2, f"{exc}\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
