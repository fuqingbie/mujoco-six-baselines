#!/usr/bin/env python3
"""Schedule the attribution training and evaluation jobs (task 02, phases C, D and E).

    python -B tools/launch_sr_attribution.py rma-dev --output-root DEV --slots 20 --run
    python -B tools/launch_sr_attribution.py pilot --output-root PILOT --levels 30 45 60 --run
    python -B tools/launch_sr_attribution.py formal --output-root OUT [--max-cpu N] \
        [--priorities P0,rma] [--selection-file receipt.json] [--slots 0=4,1=4] [--run]

rma-dev   The 24 DEV jobs that select the repaired RMA configuration (section 5).
pilot     Throughput of CPU training at several concurrency levels; each level's
          completion time for the P0 batch is estimated from the 7,000-12,000 step window.
formal    Training and evaluation of the frozen arms, one scheduler per output
          root.  A job that fails is recorded and skipped; the others continue.
          Restarting with the same code and output root resumes each job from its
          checkpoint and scores whatever is trained but not yet evaluated.

Conventions
  * New jobs are single-threaded, nice 10, and start only while this scheduler
    stays within its CPU limit.  --max-cpu auto applies the rule of task 02:
    floor((quota - load of other processes - 8 cores for the no-beta evaluation
    pool) * 0.8), re-read before every dispatch.
  * Evaluations run on the CPU and are dispatched before new training jobs.
  * An arm trains on one device class only (CPU or CUDA).  A restart that asks
    for another class once the arm has started is refused for that arm.
  * --share N lets the leading group start up to N training jobs more than
    the CPU limit.  The extra jobs are parked with SIGSTOP and take turns with
    running ones every --slice-minutes, so a group larger than the limit
    progresses evenly instead of leaving a long tail.  Parking changes only
    wall-clock time: no step is lost and no checkpoint is resumed.
  * --arms a,b runs only those arms; their groups keep their order.  Use it
    when the output root of a finished batch was lost and only the arms that
    had not completed are trained again.
  * --arm-device ARM=DEVICE chooses the training device of one arm, whatever
    its group's (a fixed one or --group-device).
  * OUT/launcher-control.json overrides the limits without a restart:
    {"max_cpu": 40, "share": 4, "gpu_slots": {"0": 4, "1": 4}}.
"""
from __future__ import annotations

import argparse
from concurrent.futures import FIRST_COMPLETED, ThreadPoolExecutor, wait
from dataclasses import dataclass
import fcntl
import hashlib
import collections
import heapq
import itertools
import json
import os
from pathlib import Path
import re
import shlex
import signal
import statistics
import subprocess
import sys
import time
from types import SimpleNamespace

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

TASKS = ("halfcheetah", "walker2d", "hopper")
SEEDS = tuple(range(5))
BUDGET = 3_000_000
EPISODES = {"hopper": 2_730, "halfcheetah": 4_650, "walker2d": 1_950}
MEASURE_TO, WINDOW_FROM = 12_000, 7_000
# Relative training time of one task; only sets the dispatch order.
ESTIMATE = {"hopper": 1.0, "halfcheetah": 1.25, "walker2d": 1.1}
ENV = dict(OMP_NUM_THREADS="1", MKL_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1", OMP_DYNAMIC="FALSE",
           MKL_DYNAMIC="FALSE", MUJOCO_GL="disable", PYTHONDONTWRITEBYTECODE="1",
           PYTHONUNBUFFERED="1", CUDA_MPS_PIPE_DIRECTORY="/tmp/mjb-no-mps")
SHA256 = re.compile(r"[0-9a-f]{64}").fullmatch
# (priority, protocol, arms, seeds, training device).  Order = dispatch order.  "later" in
# the last field means the device is chosen at launch: --later-device, or --group-device for
# one group (for example the seed extensions may wait for the GPUs while the others use CPUs).
LATER = "later"
GROUPS = (
    # The decision gate G-P0 reads Full, attr_plain_pert, rma_fixed and rma_fixed_pert
    # with at least three seeds (document 03, section 2), so those arms come first and
    # the other two P0 arms follow once the gate can be read.
    ("P0", "sr_attribution", ("attr_plain_pert",), SEEDS, "cpu"),
    ("device", "sr_attribution", ("attr_full_cpu",), (0, 1), "cpu"),
    # The repaired RMA trains in two phases and only the second one reads the two
    # hyperparameters that the DEV selection chooses.  Phase one of every job
    # therefore starts as soon as a slot is free; phase two waits for the receipt.
    ("rma", "rma_fixed", ("rma_fixed", "rma_fixed_pert"), (0, 1, 2), "cpu"),
    ("P0-rest", "sr_attribution", ("attr_plain", "attr_nopert"), SEEDS, "cpu"),
    # After the decision gate read branch II on 2026-12-09 (attribution_gate.json):
    # the recipe keeps attr_labelenc and the extra seeds in P1 and sends the rest
    # of P1 behind P2; the fifth seeds of the repaired RMA complete the main table.
    ("P1", "sr_attribution", ("attr_labelenc",), SEEDS, "later"),
    ("rma-rest", "rma_fixed", ("rma_fixed", "rma_fixed_pert"), (3, 4), "cpu"),
    ("seeds", "sr_fixed_ablation_v2", ("sr_full_nodyn", "sr_full_noprobe"), (3, 4), "later"),
    ("seeds", "sr_rma_plus_v2", ("sr_rma_plus",), (3, 4), "later"),
    ("P2", "sr_attribution", ("attr_nopert_nobeta", "attr_plain_beta"), SEEDS, "later"),
    # attr_nopriv had not started when the GPUs were released, so it can be the one
    # arm that trains there (device-matched with Full, which was trained on CUDA).
    ("P2-gpu", "sr_attribution", ("attr_nopriv",), SEEDS, "later"),
    ("P1-late", "sr_attribution", ("attr_nohist",), SEEDS, "later"),
    ("rma-long", "rma_fixed", ("rma_fixed_long",), SEEDS, "cpu"),  # P2 diagnostic
)
PREFETCH_ALGOS = ("rma_fixed", "rma_fixed_pert")
PHASE1_STEPS = 1_500_000


def read_json(path):
    return json.loads(Path(path).read_text())


def sha_file(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def stamp():
    return time.strftime("%Y-%m-%dT%H:%M:%S")


@dataclass(frozen=True)
class Job:
    protocol: str
    algo: str
    task: str
    seed: int
    modes: tuple = ()             # evaluation rules, the primary one first
    device: str = "cpu"           # training device class: cpu or cuda
    selection: Path | None = None
    config: Path | None = None    # sr_dev overrides
    priority: str = ""

    @property
    def key(self):
        if self.protocol == "sr_dev":  # several candidates share an algorithm name
            return f"{self.algo}.{self.config.stem}.{self.task}.seed{self.seed}"
        return f"{self.algo}.{self.task}.seed{self.seed}"

    def directory(self, root):
        if self.protocol == "sr_dev":
            from mujoco_baselines.run import sr
            digest = sr.config_digest(sr.configuration(self.algo, read_json(self.config)))
            return Path(root) / "runs" / "sr_dev" / self.algo / digest[:8] / self.task / f"seed{self.seed}"
        return Path(root) / "runs" / self.protocol / self.algo / self.task / f"seed{self.seed}"


def command(args, job, stage, mode=None, pilot=None):
    base = [str(args.python), "-B", "-m", "mujoco_baselines.run.job"]
    key = [job.algo, job.task, str(job.seed)]
    if pilot is not None:
        return base + ["sr_smoke", *key, "--grid", "dev", "--device", "cpu", "--config", str(pilot),
                       "--output-root", str(args.output_root), "--stop-after", str(MEASURE_TO),
                       "--train-only"]
    if job.protocol == "sr_dev":
        return base + ["sr_dev", *key, "--grid", "dev", "--device", "cpu", "--config", str(job.config),
                       "--output-root", str(args.output_root)]
    if stage == "prefetch":  # phase one of a repaired-RMA job, before the DEV selection
        return [str(args.python), "-B", str(Path(__file__).with_name("prefetch_rma_phase1.py")),
                "--code-root", str(ROOT), "--output-root", str(args.output_root),
                "--algo", job.algo, "--task", job.task, "--seed", str(job.seed)]
    tail = ["--output-root", str(args.output_root)]
    if job.selection is not None:
        tail += ["--selection-file", str(job.selection)]
    if stage == "train":
        # a formal run is tied to its primary evaluation rule even when it only trains;
        # SR-RMA arms also leave inference-only snapshots for the learning curves
        snapshots = ["--snapshot-every", str(args.snapshot_every)] if (
            args.snapshot_every and job.algo.startswith(("sr_", "attr_"))) else []
        return base + [job.protocol, *key, "--grid", "test", "--device", job.device,
                       "--eval-mode", job.modes[0], "--train-only", *snapshots, *tail]
    return base + [job.protocol, *key, "--grid", "test", "--device", "cpu", "--eval-only",
                   "--eval-mode", mode, *tail]


def environment(device):
    if device == "cpu":
        return dict(os.environ, **ENV)
    return dict(os.environ, **ENV, CUDA_VISIBLE_DEVICES=device)


def execute(args, cmd, device, name):
    """Run one stage to completion; return (exit code, log path)."""
    logs = args.output_root / "launcher-logs"
    logs.mkdir(parents=True, exist_ok=True)
    path = logs / f"{name}.log"
    with path.open("a") as handle:
        handle.write(f"\n$ {stamp()} CUDA_VISIBLE_DEVICES={device!r} {shlex.join(cmd)}\n")
        handle.flush()
        code = subprocess.run(cmd, cwd=ROOT, env=environment(device), stdout=handle,
                              stderr=subprocess.STDOUT).returncode
    return code, path


class Stage:
    """One running stage process.  A training stage can be parked and resumed."""

    def __init__(self, proc, handle, log, parked=False):
        self.proc, self.handle, self.log = proc, handle, log
        self.pid = proc.pid
        self.state = "parked" if parked else "active"
        self.active_since, self.active_time = time.monotonic(), 0.0

    def _signal(self, number):
        if self.pid is not None:
            os.kill(self.pid, number)

    def park(self):
        if self.state == "active":
            self.active_time += time.monotonic() - self.active_since
            self._signal(signal.SIGSTOP)
            self.state = "parked"

    def resume(self):
        if self.state == "parked":
            self._signal(signal.SIGCONT)
            self.active_since, self.state = time.monotonic(), "active"

    def served(self):
        return self.active_time + (time.monotonic() - self.active_since
                                   if self.state == "active" else 0.0)

    def wait(self):
        code = self.proc.wait()
        self.handle.close()
        return code


class Adopted:
    """A stage process started by an earlier scheduler, watched through /proc."""

    def __init__(self, pid):
        self.pid = pid

    def wait(self):
        while process_exists(self.pid):  # a zombie counts as exited: its parent may never reap it
            time.sleep(15)
        return None  # its exit status is unknown; the receipts decide


def process_exists(pid):
    try:
        return Path(f"/proc/{pid}/stat").read_text().split(") ")[1].split()[0] != "Z"
    except (OSError, IndexError):
        return False


def cmdline(pid):
    try:
        return Path(f"/proc/{pid}/cmdline").read_bytes().decode(errors="replace").split("\0")
    except OSError:
        return []


STAGE_MARKERS = ("mujoco_baselines.run.job", "prefetch_rma_phase1.py")


def is_stage(argv):
    """True for the command line of a training, evaluation or phase-one stage process."""
    return any(marker in argument for argument in argv for marker in STAGE_MARKERS)


def is_prefetch(argv):
    return any("prefetch_rma_phase1.py" in argument for argument in argv)


def live_stages(root):
    """{stage name: pid} of this output root whose stage process is still running.

    Both sources are read: the pids file of an earlier scheduler, and a scan
    for phase-one processes (a scheduler that was replaced before it adopted
    them leaves no other trace of them in that file).
    """
    root = Path(root)
    path = root / "launcher-pids.json"
    recorded = read_json(path) if path.is_file() else {}
    live = {name: pid for name, pid in (recorded.get("stages") or {}).items()
            if is_stage(cmdline(pid))}
    for entry in Path("/proc").iterdir():
        if not entry.name.isdigit():
            continue
        argv = cmdline(int(entry.name))
        if not is_prefetch(argv) or str(root) not in argv:
            continue
        try:
            job = (argv[argv.index("--algo") + 1], argv[argv.index("--task") + 1],
                   argv[argv.index("--seed") + 1])
        except ValueError:
            continue
        live[f"{job[0]}.{job[1]}.seed{job[2]}.prefetch"] = int(entry.name)
    return live


def adopt(unit, pid, root):
    """Attach to a running stage: its state comes from the process, its history from the log."""
    job, kind = unit["job"], unit["kind"]
    stage = Stage(Adopted(pid), SimpleNamespace(close=lambda: None), None)
    try:
        stage.state = "parked" if Path(f"/proc/{pid}/stat").read_text().split(") ")[1].split()[0] == "T" \
            else "active"
    except (OSError, IndexError):
        pass
    visible = next((item.split("=", 1)[1] for item in Path(f"/proc/{pid}/environ").read_bytes().
                    decode(errors="replace").split("\0") if item.startswith("CUDA_VISIBLE_DEVICES=")), "")
    unit["device"] = visible if visible else "cpu"
    if kind == "train":  # unknown history: the training time logged so far stands for its share
        try:
            rows = [json.loads(line) for line in
                    (job.directory(root) / "progress.jsonl").read_text().splitlines()[-5:]]
            stage.active_time = max((row.get("elapsed", 0.0) for row in rows), default=0.0)
        except (OSError, ValueError, AttributeError):
            pass
    unit["stage"], unit["adopted"] = stage, True
    return unit


def watch_unit(args, unit):
    """Wait for an adopted stage, then judge it by its receipts."""
    job = unit["job"]
    unit["stage"].wait()
    try:
        if unit["kind"] == "dev":
            validate(args, job, "dev")
        elif unit["kind"] == "train":
            validate(args, job, "train")
        elif unit["kind"] == "prefetch":
            validate(args, job, "prefetch")
        else:
            for mode in unit["modes"]:
                if not evaluated(job, args.output_root, mode):
                    raise ValueError(f"evaluation {mode} left no DONE receipt")
        return dict(ok=True, unit=unit, parked_time=0.0)
    except (OSError, ValueError, KeyError, TypeError) as err:
        return dict(ok=False, unit=unit, error=f"{type(err).__name__}: {err}")


def code_root(args, job):
    """The checkout whose committed tag covers the job's protocol.

    Every protocol's formal jobs run at the commit its tag points at.  When one
    tag had to move (a protocol could not run at the first freeze), its jobs use
    a second checkout; all the others keep the first one.
    """
    return args.code_roots.get(job.protocol, ROOT)


def git_head(root):
    return subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=root, text=True).strip()


def commit_of(args, job):
    """The commit a job's receipts must name: that of its own checkout."""
    root = args.code_roots.get(job.protocol)
    return args.commits[job.protocol] if root is not None else args.commit


def spawn(args, cmd, device, name, cwd=None):
    """Start one stage in the background; return its Stage."""
    logs = args.output_root / "launcher-logs"
    logs.mkdir(parents=True, exist_ok=True)
    path = logs / f"{name}.log"
    handle = path.open("a")
    handle.write(f"\n$ {stamp()} CUDA_VISIBLE_DEVICES={device!r} {shlex.join(cmd)}\n")
    handle.flush()
    return Stage(subprocess.Popen(cmd, cwd=cwd or ROOT, env=environment(device), stdout=handle,
                                  stderr=subprocess.STDOUT, start_new_session=True), handle, path)


# --------------------------------------------------------------------------- #
# completion tests and receipt checks (the scheduler never edits job folders)  #
# --------------------------------------------------------------------------- #
def counters(job, root):
    path = job.directory(root) / "counters.json"
    try:
        return read_json(path).get("real_transitions")
    except (OSError, ValueError):
        return None


def phase1_done(job, root):
    """Phase one of a repaired-RMA job is complete: its expert is saved and counted."""
    if job.algo not in PREFETCH_ALGOS:
        return True
    try:
        counters = read_json(job.directory(root) / "counters.json")
    except (OSError, ValueError):
        return False
    return (counters.get("phase1_steps") == PHASE1_STEPS
            and (job.directory(root) / "ckpt" / "expert.pt").is_file())


def trained(job, root):
    directory = job.directory(root)
    if job.protocol == "sr_dev":  # tuned RMA: an adapter checkpoint and both phases complete
        return ((directory / "ckpt" / "final.pt").is_file()
                and counters(job, root) == job_budget(job))
    return ((directory / "trained.json").is_file() and (directory / "ckpt" / "final.pt").is_file()
            and counters(job, root) == BUDGET)


def job_budget(job):
    if job.protocol != "sr_dev":
        return BUDGET
    from mujoco_baselines.run import sr
    cfg = sr.configuration(job.algo, read_json(job.config))
    return cfg["budget"]


def evaluated(job, root, mode):
    directory = job.directory(root)
    path = directory / f"evaluation.{mode}.json"
    if not path.is_file() or not (directory / f"episodes.{mode}.parquet").is_file():
        return False
    try:
        row = read_json(path)
    except ValueError:
        return False
    return row.get("state") == "DONE" and row.get("n_eval_episodes") == EPISODES[job.task]


def dev_evaluated(job, root):
    """sr_dev keeps its receipts in reports/sr_rma/sr_dev.jsonl, keyed by the checkpoint."""
    manifest = Path(root) / "reports" / "sr_rma" / "sr_dev.jsonl"
    if not manifest.is_file():
        return False
    # the receipt names the scored file, <job folder>/ckpt/final.pt
    suffix = job.directory(root).relative_to(Path(root)).parts
    with manifest.open() as handle:
        for line in handle:
            if not line.strip():
                continue
            row = json.loads(line)
            if (row.get("state") == "DONE" and row.get("algo") == job.algo
                    and row.get("task") == job.task and str(row.get("train_seed")) == str(job.seed)
                    and tuple(Path(str(row.get("checkpoint", ""))).parts[:len(suffix)]) == suffix):
                return True
    return False


def validate(args, job, stage, mode=None):
    """Receipts of a finished stage must agree with the frozen job; raise ValueError otherwise."""
    directory = job.directory(args.output_root)
    if stage == "dev":
        if not dev_evaluated(job, args.output_root):
            raise ValueError("no DONE receipt in the DEV manifest")
        return
    if stage == "prefetch":  # only the expert and its counter: no formal receipt exists yet
        if not phase1_done(job, args.output_root):
            raise ValueError("phase one did not leave a complete expert")
        stray = [name for name in ("config.json", "status.json", "trained.json")
                 if (directory / name).exists()]
        if stray:
            raise ValueError(f"phase one wrote files that belong to the formal run: {stray}")
        return
    path = directory / ("trained.json" if stage == "train" else f"evaluation.{mode}.json")
    if not path.is_file():
        raise ValueError(f"receipt missing: {path.name}")
    row = read_json(path)
    common = dict(protocol=job.protocol, algo=job.algo, task=job.task, train_seed=job.seed,
                  commit=commit_of(args, job), real_transitions=BUDGET)
    if stage == "train":
        digest = row.get("checkpoint_sha256")
        if any(row.get(name) != value for name, value in common.items()) or not SHA256(str(digest)):
            raise ValueError(f"training receipt disagrees: {row}")
        if sha_file(directory / "ckpt" / "final.pt") != digest:
            raise ValueError("checkpoint changed after its training receipt")
        if read_json(directory / "config.json").get("device") != job.device:
            raise ValueError("training device differs from the scheduled device class")
    else:
        trained_row = read_json(directory / "trained.json")
        expected = dict(common, checkpoint_sha256=trained_row["checkpoint_sha256"], eval_mode=mode,
                        eval_grid="test", state="DONE", device="cpu",
                        n_eval_episodes=EPISODES[job.task])
        if any(row.get(name) != value for name, value in expected.items()):
            raise ValueError(f"evaluation receipt disagrees: {row}")


# --------------------------------------------------------------------------- #
# limits                                                                       #
# --------------------------------------------------------------------------- #
def cpu_quota():
    affinity = len(os.sched_getaffinity(0)) if hasattr(os, "sched_getaffinity") else (os.cpu_count() or 1)
    path = Path("/sys/fs/cgroup/cpu/cpu.cfs_quota_us")
    if path.is_file() and (limit := int(path.read_text())) > 0:
        return min(affinity, max(1, limit // int(path.with_name("cpu.cfs_period_us").read_text())))
    return affinity


def cgroup_cores(window=2.0):
    path = Path("/sys/fs/cgroup/cpu/cpuacct.usage")
    if not path.is_file():
        return 0.0
    start, began = int(path.read_text()), time.monotonic()
    time.sleep(window)
    return (int(path.read_text()) - start) / 1e9 / max(time.monotonic() - began, 1e-9)


def control(args, mine=0):
    """Current limits: command line, overridden by launcher-control.json in the output root.

    A CPU limit of "auto" is resolved here on every call, from the quota and the
    load of the other processes of the container (rule of task 02).
    """
    path = args.output_root / "launcher-control.json"
    max_cpu, slots, share = args.max_cpu, dict(args.slots), args.share
    if path.is_file():
        row = read_json(path)
        max_cpu = row.get("max_cpu", max_cpu)
        share = int(row.get("share", share))
        slots = ({str(k): int(v) for k, v in row["gpu_slots"].items()} if row.get("gpu_slots")
                 else slots)
    if max_cpu == "auto":
        max_cpu = cpu_limit(mine)
    return max_cpu, slots, share


def cpu_limit(mine):
    """The rule of task 02: 80% of the quota, less the load of the other processes
    of the container and 8 cores kept free (`mine` = every active stage of this
    scheduler: a CUDA trainer costs about one core too, and its core is reserved
    separately from the CPU stages' budget)."""
    others = max(0.0, cgroup_cores() - mine)
    return max(0, int((cpu_quota() - others - 8) * 0.8))


# --------------------------------------------------------------------------- #
# pilot                                                                        #
# --------------------------------------------------------------------------- #
def measure(directory):
    rows = {}
    for line in (directory / "progress.jsonl").read_text().splitlines():
        try:
            row = json.loads(line)
        except ValueError:
            continue
        if isinstance(row.get("elapsed"), (int, float)):
            rows[row["step"]] = row["elapsed"]
    if MEASURE_TO not in rows or WINDOW_FROM not in rows:
        raise ValueError(f"no {WINDOW_FROM}-{MEASURE_TO} window in {directory}")
    return (MEASURE_TO - WINDOW_FROM) / (rows[MEASURE_TO] - rows[WINDOW_FROM])


def estimate_batch(per_task_sps, slots):
    """Completion time (hours) of the 45 P0 jobs on `slots` equal jobs, longest task first."""
    heap = [(0.0, index) for index in range(slots)]
    heapq.heapify(heap)
    queue = sorted((task for task in TASKS for _ in range(15)), key=lambda task: per_task_sps[task])
    for task in queue:
        elapsed, index = heapq.heappop(heap)
        heapq.heappush(heap, (elapsed + BUDGET / per_task_sps[task], index))
    return max(item[0] for item in heap) / 3600


def pilot(args):
    from mujoco_baselines.run import sr
    if args.output_root.exists():
        raise ValueError("pilot needs a new output directory")
    overrides = read_json(ROOT / sr.FIXED_RECIPE)["selected"]["sr_full"]
    args.output_root.mkdir(parents=True)
    config = args.output_root / "pilot_overrides.json"
    config.write_text(json.dumps(overrides, sort_keys=True) + "\n")
    trials = []
    for level in args.levels:
        jobs = [Job("sr_smoke", "sr_full", TASKS[index % 3], 100 * len(trials) + index)
                for index in range(level)]
        started = time.monotonic()
        with ThreadPoolExecutor(level) as pool:
            futures = [pool.submit(execute, args, command(args, job, "train", pilot=config), "cpu",
                                   f"pilot{level}.{job.key}") for job in jobs]
            failed = [job.key for job, future in zip(jobs, futures) if future.result()[0]]
        if failed:
            trials.append(dict(level=level, state="FAILED", jobs=failed))
            print(json.dumps(trials[-1]), flush=True)
            continue
        rates = {}
        for job in jobs:
            folder = next((args.output_root / "runs" / "sr_smoke" / "sr_full").glob(
                f"*/{job.task}/seed{job.seed}"))
            rates.setdefault(job.task, []).append(measure(folder))
        per_task = {task: statistics.median(values) for task, values in rates.items()}
        trials.append(dict(level=level, state="DONE", minutes=round((time.monotonic() - started) / 60, 1),
                           per_task_median_sps=per_task,
                           aggregate_sps=round(sum(sum(values) for values in rates.values()), 1),
                           p0_batch_hours=round(estimate_batch(per_task, level), 1)))
        print(json.dumps(trials[-1]), flush=True)
        (args.output_root / "pilot_summary.json").write_text(json.dumps(dict(
            commit=args.commit, window=[WINDOW_FROM, MEASURE_TO], trials=trials), indent=2) + "\n")
    done = [trial for trial in trials if trial["state"] == "DONE"]
    if done:
        print(f"RECOMMENDED {min(done, key=lambda trial: trial['p0_batch_hours'])['level']} "
              "concurrent CPU jobs", flush=True)
    return 0 if len(done) == len(args.levels) else 1


# --------------------------------------------------------------------------- #
# plans                                                                        #
# --------------------------------------------------------------------------- #
def rma_dev_plan(args):
    from mujoco_baselines.run import sr
    recipe = read_json(ROOT / sr.RMA_FIXED_RECIPE)
    candidates = [dict(adapter_lr=lr, history_length=length)
                  for lr in recipe["candidates"]["adapter_lr"]
                  for length in recipe["candidates"]["history_length"]]
    configs = args.output_root / "launcher-configs"
    configs.mkdir(parents=True, exist_ok=True)
    jobs = []
    for index, candidate in enumerate(candidates):
        path = configs / f"candidate{index}.json"
        path.write_text(json.dumps(dict(recipe["fixed"], **candidate), sort_keys=True) + "\n")
        jobs += [Job("sr_dev", "rma_tuned", task, seed, config=path, priority="dev")
                 for task in TASKS for seed in recipe["selection"]["train_seeds"]]
    return jobs


def formal_plan(args):
    from mujoco_baselines.run import sr
    wanted = set(args.priorities.split(",")) if args.priorities else None
    only = set(args.arms.split(",")) if args.arms else None
    devices = {group[0]: args.later_device for group in GROUPS if group[4] == LATER}
    for choice in args.group_device:
        label, _, device = choice.partition("=")
        if label not in devices or device not in ("cpu", "cuda"):
            raise ValueError(f"--group-device {choice}: choose cpu or cuda for one of {sorted(devices)}")
        devices[label] = device
    arm_devices = {}
    for choice in args.arm_device:
        arm, _, device = choice.partition("=")
        if device not in ("cpu", "cuda"):
            raise ValueError(f"--arm-device {choice}: choose cpu or cuda")
        arm_devices[arm] = device
    jobs = []
    for priority, protocol, arms, seeds, device in GROUPS:
        if wanted is not None and priority not in wanted:
            continue
        spec = sr.RECIPE_SPECS[protocol]
        for arm in arms:
            if only is not None and arm not in only:
                continue
            modes = (spec["modes"][arm],) + tuple(
                mode for mode in [spec.get("supplementary", {}).get(arm)] if mode)
            for task in TASKS:
                for seed in seeds:
                    jobs.append(Job(
                        protocol, arm, task, seed, modes,
                        arm_devices.get(arm, device if device != LATER else devices[priority]),
                        args.selection_file if protocol == sr.RMA_FIXED_PROTOCOL else None,
                        priority=priority))
    unknown = (only or set()) - {job.algo for job in jobs}
    if unknown:
        raise ValueError(f"--arms: not in the plan: {sorted(unknown)}")
    return jobs


def device_conflict(args, job):
    """An arm must not mix training devices inside one output root."""
    folder = args.output_root / "runs" / job.protocol / job.algo
    for path in folder.glob(f"*/seed*/config.json"):
        try:
            if read_json(path).get("device") != job.device:
                return f"{path}"
        except (OSError, ValueError):
            continue
    return None


# --------------------------------------------------------------------------- #
# scheduler                                                                    #
# --------------------------------------------------------------------------- #
def unit_for(job, kind, modes=()):
    return dict(job=job, kind=kind, modes=list(modes), device=job.device if kind == "train" else "cpu")


def selection_ready(args, job):
    """Every formal stage of the repaired RMA needs the DEV selection receipt."""
    if job.algo not in PREFETCH_ALGOS:  # the two-phase diagnostic has no prefetched phase one
        return job.protocol != "rma_fixed" or (args.selection_file is not None
                                               and args.selection_file.is_file())
    return args.selection_file is not None and args.selection_file.is_file()


def initial_units(job, root):
    if job.protocol == "sr_dev":  # one process trains and then evaluates a DEV job
        return [] if dev_evaluated(job, root) else [unit_for(job, "dev")]
    if not phase1_done(job, root):
        return [unit_for(job, "prefetch")]
    if not trained(job, root):
        return [unit_for(job, "train")]
    missing = [mode for mode in job.modes if not evaluated(job, root, mode)]
    return [unit_for(job, "eval", missing)] if missing else []


GROUP_INDEX = {group[0]: index for index, group in enumerate(GROUPS)}


def rank(unit, order):
    """Evaluations first, then training by group, longest task first, seeds and arms interleaved."""
    job = unit["job"]
    if unit["kind"] not in ("train", "prefetch") or job.priority not in GROUP_INDEX:
        return (0, 0, 0, 0, 0, order)  # evaluations come first
    group = next(item for item in GROUPS if item[0] == job.priority and job.algo in item[2])
    return (1, GROUP_INDEX[job.priority], -ESTIMATE[job.task], job.seed, group[2].index(job.algo), order)


def run_unit(args, unit):
    """One slot of work: a training stage, or the remaining evaluations of a job."""
    job = unit["job"]
    try:
        if unit["kind"] == "prefetch":
            stage = spawn(args, command(args, job, "prefetch"), "cpu", f"{job.key}.prefetch",
                          cwd=code_root(args, job))
            unit["stage"] = stage
            code = stage.wait()
            if code:
                raise ValueError(f"phase one exited {code}; see {stage.log}")
            validate(args, job, "prefetch")
            return dict(ok=True, unit=unit)
        if unit["kind"] == "train":
            if conflict := device_conflict(args, job):
                raise ValueError(f"{job.algo} already trains on another device class: {conflict}")
            stage = spawn(args, command(args, job, "train"), unit["device"], f"{job.key}.train",
                          cwd=code_root(args, job))
            if unit.get("park_first"):
                stage.park()
            unit["stage"] = stage  # the scheduler parks and resumes through this handle
            code = stage.wait()
            if code:
                raise ValueError(f"training exited {code}; see {stage.log}")
            validate(args, job, "train")
            return dict(ok=True, unit=unit, parked_time=stage.active_time)
        if unit["kind"] == "dev":
            code, log = execute(args, command(args, job, "train"), "cpu", f"{job.key}.dev")
            if code:
                raise ValueError(f"DEV job exited {code}; see {log}")
            validate(args, job, "dev")
            return dict(ok=True, unit=unit)
        for mode in unit["modes"]:
            if evaluated(job, args.output_root, mode):
                continue
            stage = spawn(args, command(args, job, "eval", mode), "cpu", f"{job.key}.eval.{mode}",
                          cwd=code_root(args, job))
            unit["stage"] = stage
            code = stage.wait()
            if code:
                raise ValueError(f"evaluation {mode} exited {code}; see {stage.log}")
            validate(args, job, "eval", mode)
        return dict(ok=True, unit=unit)
    except (OSError, ValueError, KeyError, TypeError) as err:
        return dict(ok=False, unit=unit, error=f"{type(err).__name__}: {err}")


def note(args, row):
    with (args.output_root / "launcher-state.jsonl").open("a") as handle:
        handle.write(json.dumps(dict(time=stamp(), **row), sort_keys=True, default=str) + "\n")


def alive(pids):
    """PIDs that still belong to a stage process (a reused PID of another program does not count)."""
    living = []
    for pid in pids:
        try:
            if pid and pid != os.getpid() and b"mujoco_baselines.run.job" in Path(
                    f"/proc/{pid}/cmdline").read_bytes():
                living.append(pid)
        except OSError:
            continue
    return living


def record_pids(args, running):
    """PIDs of the stages this scheduler started, for monitoring and cleanup after a crash."""
    rows = {f"{unit['job'].key}.{unit['kind']}": unit["stage"].pid for unit in running.values()
            if unit.get("stage") is not None and unit["stage"].pid is not None}
    path = args.output_root / "launcher-pids.json"
    tmp = path.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(dict(launcher=os.getpid(), stages=rows), indent=1) + "\n")
    tmp.replace(path)


GUARD_PROTECTS = 3   # groups P0, device and rma: the arms the decision gate reads
GUARD_HOLD_S = 300   # a slot freed for a throttled quota stays free for this long


def cgroup_stat():
    try:
        fields = Path("/sys/fs/cgroup/cpu/cpu.stat").read_text().split()
        return dict(zip(fields[0::2], map(int, fields[1::2])))
    except (OSError, ValueError):
        return {}


def throttled_share(previous):
    """Share of the container's scheduling periods since the previous call that were throttled."""
    current = cgroup_stat()
    periods = current.get("nr_periods", 0) - previous.get("nr_periods", 0)
    throttled = current.get("nr_throttled", 0) - previous.get("nr_throttled", 0)
    return (throttled / periods if periods > 0 else 0.0), current


def is_running(unit):
    """A stage counts against its resource while it runs; a parked one does not."""
    return unit.get("stage") is None or unit["stage"].state == "active"


def gpu_in_use(running):
    return collections.Counter(unit["device"] for unit in running.values()
                              if unit["device"] != "cpu" and is_running(unit))


def cpu_in_use(running):
    return sum(1 for unit in running.values() if unit["device"] == "cpu" and is_running(unit))


def active_count(running):
    return sum(1 for unit in running.values() if unit.get("stage") is None
               or unit["stage"].state == "active")


def group_rank(unit):
    """0 for evaluations; otherwise the dispatch position of the job's group."""
    if unit["kind"] not in ("train", "prefetch"):
        return 0
    return GROUP_INDEX.get(unit["job"].priority, len(GROUPS))


def schedule(args, jobs):
    pending, running, failures = [], {}, []
    counter = itertools.count()
    root = args.output_root
    for job in jobs:
        for unit in initial_units(job, root):
            unit["order"] = next(counter)
            pending.append(unit)
    started, finished, rotated = time.monotonic(), 0, time.monotonic()
    selection_wait_announced = False
    quota_stat, hot_ticks, guard_until = cgroup_stat(), 0, 0.0
    with ThreadPoolExecutor(max_workers=1024) as pool:
        # Stages started by an earlier scheduler of this output root keep running
        # untouched: the new scheduler adopts them and reads their receipts.
        by_key, adopted = {job.key: job for job in jobs}, set()
        for name, pid in live_stages(root).items():
            key, kind = name.rsplit(".", 1)
            if key not in by_key:
                raise ValueError(f"stage {name} (pid {pid}) is still running but its job is not "
                                 "in this plan; include that group or stop the stage")
            job = by_key[key]
            if kind == "train" and (trained(job, root)
                                    or not (job.directory(root) / "config.json").is_file()):
                continue  # finishing right now, or stopped before it created its folder
            modes = [mode for mode in job.modes if not evaluated(job, root, mode)]
            unit = adopt(unit_for(job, kind, modes), pid, root)
            unit["order"] = next(counter)
            running[pool.submit(watch_unit, args, unit)] = unit
            adopted.add(key)
        pending = [unit for unit in pending if unit["job"].key not in adopted]
        print(f"{len(jobs)} job(s); {len(pending)} stage(s) to run; {len(running)} running "
              "stage(s) adopted from an earlier scheduler", flush=True)
        while pending or running:
            max_cpu, slots, share = control(args, active_count(running))
            # The no-beta batch shares the container's CPU quota with this line.  When
            # the quota has been throttled for about half a minute, the jobs the decision
            # gate does not read give way, lowest priority first.  The gate's own arms
            # (P0, device control, repaired RMA) are never parked for this reason.
            throttled, quota_stat = throttled_share(quota_stat)
            hot_ticks = hot_ticks + 1 if throttled > 0.5 else 0 if throttled < 0.1 else hot_ticks
            if hot_ticks >= 6:
                yieldable = [unit for unit in running.values() if unit.get("stage") is not None
                             and unit["stage"].state == "active"
                             and unit["kind"] in ("train", "prefetch") and unit["device"] == "cpu"
                             and group_rank(unit) >= GUARD_PROTECTS]
                if yieldable:
                    unit = max(yieldable, key=lambda item: (group_rank(item), item["stage"].served()))
                    unit["stage"].park()
                    note(args, dict(job=unit["job"].key, kind=unit["kind"], state="PARKED",
                                    reason="container quota throttled"))
                    print(f"PARK {unit['job'].key} (container quota throttled) {stamp()}", flush=True)
                hot_ticks = 3
                guard_until = time.monotonic() + GUARD_HOLD_S
            # Two resources are counted apart.  CPU stages share the CPU limit; when
            # GPU trainers exist their cores are reserved out of it, so that CPU jobs
            # can neither crowd GPU jobs out nor be crowded out by them.
            gpu_capacity = sum(slots.values()) if slots else 0
            cpu_budget = max(0, max_cpu - gpu_capacity) if gpu_capacity else max_cpu
            gpu_used = gpu_in_use(running)
            cpu_active = cpu_in_use(running)
            if time.monotonic() < guard_until:  # a slot freed for a throttled quota stays free
                cpu_budget = min(cpu_budget, cpu_active)
            parked = [unit for unit in running.values() if unit.get("stage") is not None
                      and unit["stage"].state == "parked"]
            if parked and time.monotonic() - rotated >= args.slice_minutes * 60:
                # Parked jobs of a group take turns with the running ones of the same
                # group on the same resource.
                for unit in sorted(parked, key=lambda item: item["stage"].served()):
                    donors = [other for other in running.values() if other.get("stage") is not None
                              and other["stage"].state == "active"
                              and other["job"].priority == unit["job"].priority
                              and other["device"] == unit["device"]]
                    if donors:
                        donor = max(donors, key=lambda item: item["stage"].served())
                        donor["stage"].park()
                        unit["stage"].resume()
                        note(args, dict(job=unit["job"].key, kind="train", state="RESUMED",
                                        parked_for_job=donor["job"].key))
                        print(f"ROTATE resume {unit['job'].key}, park {donor['job'].key} {stamp()}",
                              flush=True)
                rotated = time.monotonic()
            # A limit that shrank (launcher-control.json after the quota was shared with
            # another workload) parks the surplus CPU training jobs; they resume when it grows.
            while cpu_active > cpu_budget:
                spare = [unit for unit in running.values() if unit.get("stage") is not None
                         and unit["stage"].state == "active"
                         and unit["kind"] in ("train", "prefetch") and unit["device"] == "cpu"]
                if not spare:
                    break
                unit = max(spare, key=lambda item: (group_rank(item), item["stage"].served()))
                unit["stage"].park()
                cpu_active -= 1
                note(args, dict(job=unit["job"].key, kind="train", state="PARKED",
                                reason="cpu limit", limit=cpu_budget))
                print(f"PARK {unit['job'].key} (cpu limit {cpu_budget}) {stamp()}", flush=True)
            # Pending and parked stages compete for capacity in one order: evaluations
            # first, then training by group, longest task first, seeds and arms interleaved.
            candidates = [(rank(unit, unit["order"]), unit["order"], False, unit) for unit in pending]
            candidates += [(rank(unit, unit["order"]), unit["order"], True, unit) for unit in parked]
            heapq.heapify(candidates)
            placed, evaluation_waiting = set(), False  # unplaced candidates simply stay pending
            waiting_for_selection = set()

            def running_on(device):
                return [other for other in running.values() if other.get("stage") is not None
                        and other["stage"].state == "active"
                        and other["kind"] in ("train", "prefetch") and other["device"] == device]

            while candidates:
                _, _, is_parked, unit = heapq.heappop(candidates)
                job, kind = unit["job"], unit["kind"]
                evaluation = kind == "eval"
                if not is_parked and kind == "train" and not selection_ready(args, job):
                    waiting_for_selection.add(job.key)
                    continue  # phase two starts once the DEV selection receipt exists
                if is_parked and unit["stage"].state != "parked":
                    continue  # resumed by the rotation above in this very tick
                if is_parked:  # a parked process keeps the device it was started on
                    device = unit["device"]
                else:
                    device = unit["device"]
                if device != "cpu":  # a CUDA stage needs a slot on its GPU
                    free = (gpu_used[device] < slots[device]) if is_parked else any(
                        gpu_used[name] < count for name, count in slots.items())
                    if not free:
                        trains = running_on(device)
                        lower = [other for other in trains if group_rank(other) > group_rank(unit)]
                        if not lower:
                            continue  # every slot of this GPU holds a more urgent stage
                        donor = max(lower, key=lambda item: (group_rank(item), item["stage"].served()))
                        donor["stage"].park()
                        gpu_used[device] -= 1
                        note(args, dict(job=donor["job"].key, kind="train", state="PARKED",
                                        for_job=job.key))
                        print(f"PREEMPT park {donor['job'].key} for {job.key} {stamp()}", flush=True)
                    if not is_parked:
                        device = min(slots, key=lambda name: gpu_used[name])
                elif cpu_active >= cpu_budget:
                    trains = running_on("cpu")
                    lower = [other for other in trains if group_rank(other) > group_rank(unit)]
                    if evaluation and trains:  # a finished job is scored before a new one starts
                        max(trains, key=lambda item: item["stage"].served())["stage"].park()
                    elif lower:  # a more urgent group takes the slot; the other job is parked
                        donor = max(lower, key=lambda item: (group_rank(item), item["stage"].served()))
                        donor["stage"].park()
                        note(args, dict(job=donor["job"].key, kind="train", state="PARKED",
                                        for_job=job.key))
                        print(f"PREEMPT park {donor['job'].key} for {job.key} {stamp()}", flush=True)
                    elif (share and len(parked) < share and not evaluation
                          and not is_parked and not evaluation_waiting):
                        unit = dict(unit, park_first=True)  # over the limit: start it parked
                        running[pool.submit(run_unit, args, unit)] = unit
                        parked.append(unit)
                        print(f"PARK-START {job.key} (over the limit of {cpu_budget}) {stamp()}",
                              flush=True)
                        placed.add(unit["order"])
                        continue
                    else:
                        evaluation_waiting = evaluation_waiting or evaluation
                        continue
                    cpu_active -= 1
                if is_parked:
                    unit["stage"].resume()
                    note(args, dict(job=job.key, kind="train", state="RESUMED"))
                    print(f"RESUME {job.key} {stamp()}", flush=True)
                else:
                    unit = dict(unit, device=device)
                    running[pool.submit(run_unit, args, unit)] = unit
                    print(f"START {job.key} {kind} {device} ({cpu_active + (device == 'cpu')} CPU "
                          f"stages, limit {cpu_budget}; {sum(gpu_used.values())} on GPUs) {stamp()}",
                          flush=True)
                placed.add(unit["order"])
                if device == "cpu":
                    cpu_active += 1
                else:
                    gpu_used[device] += 1
            pending = [unit for unit in pending if unit["order"] not in placed]
            if waiting_for_selection and not selection_wait_announced:
                print(f"WAITING {len(waiting_for_selection)} repaired-RMA job(s) have their "
                      "expert and start phase two when the DEV selection receipt appears",
                      flush=True)
            selection_wait_announced = bool(waiting_for_selection)
            record_pids(args, running)
            if not running:  # everything left waits for a GPU slot or a larger limit
                time.sleep(5)
                continue
            # Wake at least every five seconds, so that a changed limit applies promptly.
            done, _ = wait(list(running), timeout=5, return_when=FIRST_COMPLETED)
            for future in done:
                unit = running.pop(future)
                result = future.result()
                job = unit["job"]
                if not result["ok"]:
                    failures.append(dict(job=job.key, kind=unit["kind"], error=result["error"]))
                    print(f"FAILED {job.key} {unit['kind']}: {result['error']}", file=sys.stderr,
                          flush=True)
                    note(args, dict(job=job.key, kind=unit["kind"], state="FAILED",
                                    error=result["error"]))
                    continue
                finished += 1
                note(args, dict(job=job.key, kind=unit["kind"], state="DONE", device=unit["device"],
                                parked_seconds=result.get("parked_time", 0.0)))
                print(f"DONE {job.key} {unit['kind']} {stamp()}", flush=True)
                missing = [mode for mode in job.modes if not evaluated(job, root, mode)]
                follow_up = None
                if unit["kind"] == "prefetch":  # the expert exists: phase two joins its group
                    follow_up = unit_for(job, "train")
                elif unit["kind"] == "train" and missing:  # its evaluations join the front
                    follow_up = unit_for(job, "eval", missing)
                if follow_up is not None:
                    follow_up["order"] = next(counter)
                    pending.append(follow_up)
    hours = (time.monotonic() - started) / 3600
    print(f"{finished} stage(s) done, {len(failures)} failed, {hours:.2f} h", flush=True)
    if failures:
        with (args.output_root / "launcher-failures.jsonl").open("a") as handle:
            for row in failures:
                handle.write(json.dumps(row, sort_keys=True) + "\n")
    return 1 if failures or pending else 0


def rma_dev(args, jobs):
    """Fixed number of CPU slots; DEV jobs train and evaluate in one process."""
    pending = [(rank(unit_for(job, "train"), index), index, unit)
               for index, job in enumerate(jobs) for unit in initial_units(job, args.output_root)]
    heapq.heapify(pending)
    running, failures = {}, []
    print(f"{len(jobs)} DEV job(s); {len(pending)} to run", flush=True)
    with ThreadPoolExecutor(max_workers=args.slots) as pool:
        while pending or running:
            while pending and len(running) < args.slots:
                _, _, unit = heapq.heappop(pending)
                kind = unit["kind"]
                future = pool.submit(run_unit, args, unit)
                running[future] = unit
                print(f"START {unit['job'].key} ({len(running)} running)", flush=True)
            done, _ = wait(list(running), timeout=30, return_when=FIRST_COMPLETED)
            for future in done:
                unit = running.pop(future)
                result = future.result()
                job = unit["job"]
                state = "DONE" if result["ok"] else "FAILED"
                print(f"{state} {job.key} {stamp()}" + ("" if result["ok"] else f": {result['error']}"),
                      flush=True)
                note(args, dict(job=job.key, kind=unit["kind"], state=state,
                                error=result.get("error")))
                if not result["ok"]:
                    failures.append(job.key)
    return 1 if failures else 0


# --------------------------------------------------------------------------- #
# entry point                                                                  #
# --------------------------------------------------------------------------- #
def git_state():
    """(commit of the main checkout, dirty flag over the main checkout)."""
    dirty = subprocess.check_output(["git", "status", "--porcelain"], cwd=ROOT, text=True)
    return git_head(ROOT), dirty


def parse_slots(value):
    """A plain integer is a CPU slot count (rma-dev); DEVICE=COUNT layouts are CUDA slots."""
    if value.strip().isdigit():
        return {"cpu": int(value)}
    try:
        entries = [tuple(part.strip() for part in item.split("=")) for item in value.split(",")]
        slots = {device: int(count) for device, count in entries}
    except ValueError as err:
        raise argparse.ArgumentTypeError("use DEVICE=COUNT[,DEVICE=COUNT]") from err
    if (len(slots) != len(entries) or not slots or any(count < 1 for count in slots.values())
            or any(not re.fullmatch(r"[0-9]+", device) for device in slots)):
        raise argparse.ArgumentTypeError("use distinct numeric device IDs with positive counts")
    return slots


def main(argv=None) -> int:
    global ROOT
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("mode", choices=("rma-dev", "pilot", "formal"))
    parser.add_argument("--python", type=Path, default=Path(sys.executable))
    parser.add_argument("--output-root", required=True, type=Path)
    parser.add_argument("--run", action="store_true", help="execute; default is a preview")
    parser.add_argument("--levels", nargs="+", type=int, default=[30, 45, 60])
    parser.add_argument("--slots", action="append", type=parse_slots, default=[])
    parser.add_argument("--max-cpu", default="auto", help="integer or auto")
    parser.add_argument("--later-device", choices=("cpu", "cuda"), default="cpu",
                        help="training device of the groups whose device is chosen at launch")
    parser.add_argument("--group-device", action="append", default=[], metavar="GROUP=DEVICE",
                        help="training device of one such group (e.g. seeds=cuda)")
    parser.add_argument("--priorities", help="comma-separated group labels to include")
    parser.add_argument("--arms", help="comma-separated algorithm names: run only these arms")
    parser.add_argument("--arm-device", action="append", default=[], metavar="ARM=DEVICE",
                        help="training device of one arm, whatever its group (e.g. attr_nopert=cuda)")
    parser.add_argument("--selection-file", type=Path)
    parser.add_argument("--code-root-for", action="append", default=[], metavar="PROTOCOL=PATH",
                        help="checkout whose tag covers one protocol (repeatable); the other "
                             "protocols run from --code-root")
    parser.add_argument("--code-root", type=Path, default=ROOT,
                        help="checkout whose jobs run (default: the repository of this tool). The "
                             "tool itself may live in a newer checkout: formal jobs must start "
                             "from the commit their tag points at.")
    parser.add_argument("--share", type=int, default=0,
                        help="training jobs that may be started parked, above the CPU limit")
    parser.add_argument("--slice-minutes", type=float, default=30.0,
                        help="how long a parked job waits before it takes its turn")
    parser.add_argument("--snapshot-every", type=int, default=500_000,
                        help="inference-only snapshot interval of SR-RMA training stages; 0 disables")
    args = parser.parse_args(argv)
    args.python, args.output_root = args.python.absolute(), args.output_root.resolve()
    ROOT = args.code_root.resolve()
    sys.path.insert(0, str(ROOT))  # lazy imports read the frozen package and its recipes
    args.code_roots = {}
    for choice in args.code_root_for:
        protocol, _, path = choice.partition("=")
        if not path or protocol in args.code_roots:
            raise ValueError(f"--code-root-for {choice}: use PROTOCOL=PATH once per protocol")
        args.code_roots[protocol] = Path(path).resolve()
    for protocol, path in args.code_roots.items():
        if not (path / "mujoco_baselines").is_dir():
            raise ValueError(f"--code-root-for {protocol}: {path} is not a checkout")
    if args.output_root.is_relative_to(ROOT) or ROOT.is_relative_to(args.output_root):
        raise ValueError("choose an output directory outside the code checkout")
    if not args.python.is_file():
        raise ValueError(f"Python interpreter missing: {args.python}")
    if args.max_cpu != "auto":
        if int(args.max_cpu) < 1:
            raise ValueError("--max-cpu must be positive")
        args.max_cpu = int(args.max_cpu)
    args.commits = {}
    args.commit, dirty = git_state()
    dirty += "".join(subprocess.check_output(["git", "status", "--porcelain"], cwd=path, text=True)
                     for path in args.code_roots.values())
    for protocol, path in args.code_roots.items():
        args.commits[protocol] = git_head(path)
        tag = {"sr_rma_plus_v2": "sr-rma-plus-v2"}.get(protocol)
        if tag and subprocess.check_output(
                ["git", "rev-parse", "--verify", f"refs/tags/{tag}^{{commit}}"],
                cwd=path, text=True).strip() != args.commits[protocol]:
            raise ValueError(f"{path}: HEAD is not tagged {tag}")
    if dirty:
        raise ValueError("launch from a clean checkout: jobs record the commit they ran with")
    if args.mode == "rma-dev":
        args.slots = max((count for layout in args.slots for count in layout.values()), default=20)
        jobs = rma_dev_plan(args)
        for job in jobs:
            print(f"{job.key}: {'done' if not initial_units(job, args.output_root) else 'to run'}")
        if not args.run:
            return 0
        return with_lock(args, lambda: rma_dev(args, jobs))
    if args.mode == "pilot":
        return pilot(args) if args.run else print(
            f"pilot levels {args.levels}: {MEASURE_TO} steps each, window {WINDOW_FROM}-{MEASURE_TO}")
    args.slots = {device: count for layout in args.slots
                  for device, count in layout.items() if device != "cpu"}
    jobs = formal_plan(args)
    if not jobs:
        raise ValueError("no job in the plan")
    pending = sum(len(initial_units(job, args.output_root)) for job in jobs)
    devices = sorted({(job.algo, job.device) for job in jobs})
    print(f"commit {args.commit}; {len(jobs)} job(s), {pending} stage(s) to run; "
          f"CPU limit {args.max_cpu}; GPU slots {args.slots or 'none'}; "
          f"training devices {devices}")
    for job in jobs:
        units = initial_units(job, args.output_root)
        print(f"{'todo' if units else 'done'} {job.priority:7s} {job.key} {job.device} "
              f"{[u['kind'] for u in units]}")
    if not args.run:
        return 0
    selection = ("present" if args.selection_file is not None and args.selection_file.is_file()
                 else "absent: phase two of the repaired RMA waits for it")
    print(f"DEV selection receipt {selection}")
    return with_lock(args, lambda: schedule(args, jobs))


def with_lock(args, action):
    """One scheduler per output root."""
    args.output_root.mkdir(parents=True, exist_ok=True)
    with (args.output_root / ".launcher.lock").open("a") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            raise ValueError("another scheduler owns this output root") from None
        return action()


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except (OSError, ValueError, KeyError) as error:
        raise SystemExit(f"[launcher] {error}")
