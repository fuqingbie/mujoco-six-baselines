#!/usr/bin/env python3
"""Handoff package of the GPU server for the CPU side (attribution round).

    python -B tools/handoff_gpu.py --root OUT --analysis-root ANA --archived-verdict ARCH \\
        --report-live DIR --report-combined DIR --out HANDOFF_ROOT [--backup-root DIR] \\
        [--payload] [--code-root DIR] [--docs FILE ...] [--note TEXT ...]

The arms, their protocols, training seeds and evaluation rules are the registry of the
report program (``mujoco_baselines.report_sr_attribution``), so the ledger cannot drift from
the committed recipe.

Everything is written under HANDOFF_ROOT/gpu/.staging-<revision>/ and renamed to
HANDOFF_ROOT/gpu/<revision>/ once it is complete.  READY.json is the last file written.
The revision is the UTC time and the digest of the file list.

  jobs.jsonl           the claim ledger: one row per training key (cohort, protocol,
                       algorithm, task, training seed) with its owner, state, logged and
                       durable step, code commit, config hash, device and source root
  evaluations.jsonl    one row per evaluation that is sealed here or archived: checkpoint
                       step and digest, evaluation rule, grid digest, episodes, path
  source_coverage.csv  the evidence tier of every key for every evaluation rule
  gaps.csv             everything that is missing, archived only or inconsistent
  fleet_keys.csv       the 60 training keys of the first fleet handoff and what is left of them
  gpu_status.md        the server, the nine arms, the devices, the backup
  live/, combined/     the two versions of the attribution report
  payload/results/, payload/analysis/   (--payload) sealed files in their native layout
  SHA256SUMS, READY.json

Evidence tiers.  ``raw_verified``: the receipts, the episodes and the weight chain of the
key were checked here; whether the weight itself is on disk is listed apart.
``archived_seed``: only the per-seed values of an earlier run survive.  ``aggregate_only``:
only a seed mean survives.  ``missing``: nothing.  Historical values are never turned into
episodes, receipts or weights, and they never count as extra seeds.
"""
from __future__ import annotations

import argparse
import collections
import csv
import hashlib
import json
import os
import platform
import shutil
import socket
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from mujoco_baselines.report_sr_attribution import (  # noqa: E402
    ARM_OF, EXTERNAL, INTERVENTIONS, archived_values, registry)
from mujoco_baselines.run import sr  # noqa: E402

TASKS = ("hopper", "halfcheetah", "walker2d")
BUDGET = 3_000_000
EPISODES = {"hopper": 2_730, "halfcheetah": 4_650, "walker2d": 1_950}
CURVE_STEPS = (500_000, 1_000_000, 1_500_000, 2_000_000, 2_500_000)
COHORT = "attribution"
RAW, ARCHIVED, AGGREGATE, MISSING = "raw_verified", "archived_seed", "aggregate_only", "missing"
TIERS = (RAW, ARCHIVED, AGGREGATE, MISSING)
# The nine arms trained again after the container was rebuilt, with the device of this round.
ROUND_DEVICE = {
    "attr_nopert": "cuda", "attr_nopriv": "cuda", "attr_labelenc": "cpu", "attr_nohist": "cpu",
    "attr_nopert_nobeta": "cpu", "attr_plain_beta": "cpu", "sr_full_nodyn": "cpu",
    "sr_full_noprobe": "cpu", "sr_rma_plus": "cpu"}
# The protocol each of them runs under in this round (the seed extensions have their own).
ROUND_PROTOCOL = {
    "sr_full_nodyn": sr.ABLATION_V2_PROTOCOL, "sr_full_noprobe": sr.ABLATION_V2_PROTOCOL,
    "sr_rma_plus": sr.RMA_PLUS_V2_PROTOCOL}
# What became of the same arms when the first container was lost on 2026-12-10.
FIRST_CONTAINER = {
    "attr_nopert": "CPU; 91% trained when the container was lost",
    "attr_nopriv": "CUDA; training when the container was lost",
    "attr_labelenc": "CPU; training when the container was lost",
    "attr_nopert_nobeta": "CPU; training when the container was lost",
    "attr_plain_beta": "CPU; training when the container was lost",
    "attr_nohist": "not started in the first container",
    "sr_full_nodyn": "seeds 3 and 4 were training on the CPU when the container was lost",
    "sr_full_noprobe": "seeds 3 and 4 were training on the CPU when the container was lost",
    "sr_rma_plus": "seeds 3 and 4 were training on the CPU when the container was lost"}
# The code the first container trained an archived arm with: a tag or commit of its protocol.
TAG_COMMIT = {
    "sr_full": "sr-rma-fixed-final-v1", "rma_fixed": "rma-fixed-v1", "rma_fixed_pert": "rma-fixed-v1",
    "rma_fixed_long": "rma-fixed-v1", "sr_full_nobeta": "a414a5b", "sr_rma_plus": "ca30755",
    "attr_plain": "sr-rma-attribution-v1", "attr_plain_pert": "sr-rma-attribution-v1",
    "attr_full_cpu": "sr-rma-attribution-v1", "sr_full_nodyn": "sr-rma-fixed-ablation-v1",
    "sr_full_noprobe": "sr-rma-fixed-ablation-v1"}
# Training keys of RMA+ (first protocol) whose originals the CPU side delivers; the H20 never
# evaluated them.  The other four of that batch are H20 history whose values survive only in
# the archived verdict.
INBOUND_RMA_PLUS = {("hopper", 0), ("hopper", 2), ("walker2d", 0), ("walker2d", 1), ("walker2d", 2)}
STATE_LABEL = {
    "queued": "待派", "training": "训练", "parked": "暂停", "trained": "已训待评",
    "main_eval_done": "主评完成", "supplementary_done": "补评完成", "sealed": "已封存",
    "failed": "失败", "archived": "原件已丢，仅有历史逐种子数值", "inbound_pending": "等 CPU 侧交付原件",
    "missing": "缺项"}
JOB_FILES = ("config.json", "trained.json", "status.json", "counters.json", "train_metrics.json",
             "progress.jsonl", "train_episodes.jsonl")
ITEM_LABEL = {"external_grid": "external_grids", "representation_intervention": "interventions",
              "learning_curve": "learning_curve", "decodability": "decodability"}


# --------------------------------------------------------------------------- #
# small helpers                                                                #
# --------------------------------------------------------------------------- #
def read_json(path):
    try:
        return json.loads(Path(path).read_text())
    except (OSError, ValueError):
        return None


def jsonl(path):
    """The parsed rows of a JSON lines file; unreadable files and lines give nothing."""
    try:
        lines = Path(path).read_text().splitlines()
    except OSError:
        return []
    rows = []
    for line in lines:
        if line.strip():
            try:
                rows.append(json.loads(line))
            except ValueError:
                pass
    return rows


def sha256_file(path):
    digest = hashlib.sha256()
    try:
        with Path(path).open("rb") as handle:
            for block in iter(lambda: handle.read(1 << 20), b""):
                digest.update(block)
    except OSError:
        return None
    return digest.hexdigest()


class Digests:
    """SHA-256 of files, remembered while their size and modification time stay the same."""

    def __init__(self):
        self.seen = {}

    def of(self, path):
        path = Path(path)
        try:
            stat = path.stat()
        except OSError:
            return None
        key = (str(path), stat.st_size, stat.st_mtime_ns)
        if key not in self.seen:
            self.seen[key] = sha256_file(path)
        return self.seen[key]


def parquet_rows(path):
    """Rows of a parquet file from its footer; None without pyarrow or when the file is broken."""
    try:
        import pyarrow.parquet as pq
    except ImportError:
        return None
    try:
        return pq.ParquetFile(path).metadata.num_rows
    except Exception:  # noqa: BLE001 - the caller reports the file as unverifiable
        return None


def process_info(pid):
    """(state letter, start time) of a process from /proc, (None, None) once it is gone."""
    try:
        rest = Path(f"/proc/{int(pid)}/stat").read_text().rsplit(") ", 1)[1].split()
    except (OSError, ValueError, IndexError):
        return None, None
    try:
        btime = int(next(line for line in Path("/proc/stat").read_text().splitlines()
                         if line.startswith("btime")).split()[1])
        return rest[0], btime + int(rest[19]) / os.sysconf("SC_CLK_TCK")
    except (OSError, ValueError, StopIteration, IndexError):
        return rest[0], None


def progress_rows(path, tail=40):
    """The last rows of a training log that carry a step and an elapsed time."""
    try:
        with Path(path).open() as handle:
            lines = handle.readlines()[-tail:]
    except OSError:
        return []
    rows = []
    for line in lines:
        try:
            row = json.loads(line)
        except ValueError:
            continue
        if isinstance(row.get("step"), int) and isinstance(row.get("elapsed"), (int, float)):
            rows.append(row)
    return rows


def steps_per_second(rows, floor=7_000, window=6):
    """Steps per second over the last logged window, after the warm-up rows."""
    tail = [row for row in rows if row["step"] >= floor][-window:]
    if len(tail) < 2 or tail[-1]["elapsed"] == tail[0]["elapsed"]:
        return None
    return (tail[-1]["step"] - tail[0]["step"]) / (tail[-1]["elapsed"] - tail[0]["elapsed"])


def stamp(then):
    return time.strftime("%Y-%m-%dT%H:%M:%S%z", time.localtime(then)) if then else None


def job_folder(root, protocol, algo, task, seed):
    return Path(root) / "runs" / protocol / algo / task / f"seed{seed}"


def canonical_digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(",", ":"),
                                     default=str).encode()).hexdigest()


def run(python, code, cwd):
    out = subprocess.run([python, "-B", "-c", code], cwd=cwd, capture_output=True, text=True,
                         env=dict(os.environ, OMP_NUM_THREADS="1", MUJOCO_GL="disable"), check=True)
    return json.loads(out.stdout)


def grid_digests(code_root, python):
    """Digest of the conditions of every grid of every task, as the frozen code defines them."""
    grids = run(python, "import json;from mujoco_baselines import grids;"
                        "print(json.dumps({t:{'test':grids.grid(t,with_nominal=True),"
                        "'test_third':grids.dev_grid(t)} for t in ('hopper','halfcheetah','walker2d')},"
                        "default=str))", code_root)
    return {task: {name: canonical_digest(conditions) for name, conditions in per.items()}
            for task, per in grids.items()}


def environment(python):
    return run(python, "import json,platform,torch,numpy,mujoco,gymnasium;print(json.dumps(dict("
                       "python=platform.python_version(),torch=torch.__version__,numpy=numpy.__version__,"
                       "mujoco=mujoco.__version__,gymnasium=gymnasium.__version__,"
                       "cuda=torch.version.cuda,gpus=torch.cuda.device_count())))", "/")


def git(*args, cwd):
    try:
        return subprocess.run(["git", *args], cwd=cwd, capture_output=True, text=True,
                              check=True).stdout.strip()
    except (OSError, subprocess.CalledProcessError):
        return None


def commits_of(code_root):
    """{algorithm: commit} the archived arms of the first container were trained with."""
    return {algo: git("rev-parse", "--verify", "--quiet", f"{name}^{{commit}}", cwd=code_root)
            for algo, name in TAG_COMMIT.items()}


def visible_gpu(pid):
    """The GPU a process was started on, from its CUDA_VISIBLE_DEVICES; None without one."""
    if pid is None:
        return None
    try:
        environ = Path(f"/proc/{int(pid)}/environ").read_bytes().split(b"\0")
    except (OSError, ValueError):
        return None
    for item in environ:
        if item.startswith(b"CUDA_VISIBLE_DEVICES="):
            first = item.split(b"=", 1)[1].decode(errors="replace").split(",")[0].strip()
            return int(first) if first.isdigit() else None
    return None


def gpu_counts():
    """{gpu index: compute processes} as nvidia-smi lists them (their PIDs are the host's)."""
    def query(kind):
        out = subprocess.run(["nvidia-smi", f"--query-{kind}", "--format=csv,noheader"],
                             capture_output=True, text=True).stdout
        return [line.split(",") for line in out.splitlines() if line.strip()]
    index = {uuid.strip(): int(gpu) for gpu, uuid in query("gpu=index,uuid")}
    counts = collections.Counter(index.get(uuid.strip()) for _, uuid in query("compute-apps=pid,gpu_uuid"))
    return {gpu: counts.get(gpu, 0) for gpu in sorted(index.values())}


# --------------------------------------------------------------------------- #
# what the archives hold                                                        #
# --------------------------------------------------------------------------- #
def archive_tables(verdict):
    """The seed means and the training devices an archived verdict holds, by key."""
    return dict(
        values=archived_values(verdict),
        external={(row["algo"], row["task"], row["family"]) for row in verdict["t6"]},
        curves={(row["algo"], row["task"], row["step"]) for row in verdict["t7"]},
        decode={(row["algo"], row["task"]) for row in verdict["t4"]["decodability"]},
        devices={(row["algo"], row["task"]): row["devices"] for row in verdict["t5"]},
        generated_at=verdict["generated_at"])


def manifest_index(path):
    """{(algo, task, seed): items, checkpoint digests and provenance} of one analysis manifest."""
    index = {}
    for row in jsonl(path):
        if row.get("state") != "DONE" or "train_seed" not in row:
            continue
        key = (row["algo"], row["task"], int(row["train_seed"]))
        entry = index.setdefault(key, dict(items={}, digests={}, config_hash=None, commit=None))
        entry["items"][(row.get("analysis_kind", "decodability"), row.get("eval_mode", "z"),
                        row.get("step"))] = row
        digest = row.get("checkpoint_sha256")
        if digest:
            entry["digests"][digest] = entry["digests"].get(digest, 0) + 1
        entry["config_hash"] = entry["config_hash"] or row.get("config_hash")
        entry["commit"] = (entry["commit"] or row.get("source_commit")
                           or (row.get("code") or {}).get("commit"))
    return index


def combine_manifests(*paths):
    """Item rows of several manifests; a row of a later file replaces an earlier one."""
    combined = {}
    for path in paths:
        for key, entry in manifest_index(path).items():
            cell = combined.setdefault(key, dict(items={}, digests={}, config_hash=None, commit=None))
            cell["items"].update(entry["items"])
            for digest, count in entry["digests"].items():
                cell["digests"][digest] = cell["digests"].get(digest, 0) + count
            cell["config_hash"] = cell["config_hash"] or entry["config_hash"]
            cell["commit"] = cell["commit"] or entry["commit"]
    return combined


def expected_items(arm):
    """The supplementary evaluations planned for every checkpoint of an arm."""
    items = [("external_grid", mode, None) for mode in EXTERNAL]
    if arm.family == "sr":
        items += [("representation_intervention", mode, None) for mode in INTERVENTIONS]
    items += [("learning_curve", f"lc{step}", step) for step in CURVE_STEPS]
    if arm.family == "sr":
        items.append(("decodability", "z", None))
    return items


def item_tiers_archived(archived, arm, task, seed):
    """{(kind, mode, step): tier} of the supplementary items an archived verdict holds for a key."""
    tiers = {}
    for item in expected_items(arm):
        kind, mode, step = item
        if kind == "external_grid":
            tiers[item] = AGGREGATE if (arm.algo, task, mode) in archived["external"] else MISSING
        elif kind == "representation_intervention":
            tiers[item] = ARCHIVED if seed in archived["values"].get((arm.algo, task, mode), {}) else MISSING
        elif kind == "learning_curve":
            tiers[item] = AGGREGATE if (arm.algo, task, step) in archived["curves"] else MISSING
        else:
            tiers[item] = AGGREGATE if (arm.algo, task) in archived["decode"] else MISSING
    return tiers


def summarize_items(tiers):
    """{label: {tier, held, expected}} over the supplementary items of a key.

    The tier of a group is its best one: all items verified, or the tier of what the archive
    holds; a group without any item is missing.
    """
    groups = collections.defaultdict(list)
    for (kind, _, _), tier in tiers.items():
        groups[ITEM_LABEL[kind]].append(tier)
    summary = {}
    for label, held in groups.items():
        summary[label] = dict(tier=next(tier for tier in TIERS if tier in held),
                              held=sum(1 for tier in held if tier != MISSING), expected=len(held))
    return summary


# --------------------------------------------------------------------------- #
# one key                                                                      #
# --------------------------------------------------------------------------- #
def check_formal(root, folder, task, mode, digests):
    """Verify one evaluation receipt of a job folder: (tier, evaluation row, problems).

    The receipt must be DONE and count the episodes of the test grid, the episodes file must
    hold that many rows, and the checkpoint digest must agree with the training receipt and
    with the weight on disk.  A missing weight is listed on the row, it does not break the tier.
    """
    receipt = read_json(folder / f"evaluation.{mode}.json")
    if not receipt or receipt.get("state") != "DONE":
        return MISSING, None, [] if receipt is None else [f"{mode}: the receipt is {receipt.get('state')}"]
    problems = []
    count = receipt.get("n_eval_episodes")
    if count != EPISODES[task]:
        problems.append(f"{mode}: the receipt counts {count} episodes, the test grid of {task} has {EPISODES[task]}")
    episodes = Path(root) / str(receipt.get("episodes_file") or "")
    if not episodes.is_file():
        problems.append(f"{mode}: the episodes file of the receipt is missing")
    rows = parquet_rows(episodes) if episodes.is_file() else None
    if rows is not None and rows != count:
        problems.append(f"{mode}: the episodes file holds {rows} rows, the receipt counts {count}")
    trained = read_json(folder / "trained.json") or {}
    named = {receipt.get("checkpoint_sha256"), trained.get("checkpoint_sha256")} - {None}
    actual = digests.of(folder / "ckpt" / "final.pt")
    if len(named) > 1:
        problems.append(f"{mode}: the evaluation receipt and the training receipt name different checkpoints")
    if actual is not None and named and actual not in named:
        problems.append(f"{mode}: the weight on disk is not the checkpoint of the receipt")
    row = dict(cohort=COHORT, protocol=receipt.get("protocol"), algo=receipt.get("algo"), task=task,
               train_seed=receipt.get("train_seed"), eval_mode=mode, kind="formal",
               checkpoint_step=receipt.get("real_transitions"), checkpoint_sha256=next(iter(named), actual),
               grid=receipt.get("eval_grid"), grid_hash=None, episodes=count,
               episodes_file=receipt.get("episodes_file"), episodes_rows=rows,
               receipt=str((folder / f"evaluation.{mode}.json").relative_to(root)), source="live",
               weight_available=actual is not None)
    return (RAW if not problems else MISSING), row, problems


def check_analysis(ctx, folder, item, task, arm, protocol, seed):
    """Verify one supplementary evaluation of a key against its episodes and its checkpoint."""
    kind, mode, step = item
    held = ctx["analysis"].get((arm.algo, task, seed), {}).get("items", {}).get(item)
    if held is None:
        return MISSING, None, []
    name = f"{kind}:{mode}"
    count = held.get("n_eval_episodes")
    if held.get("state") != "DONE" or (kind != "decodability" and not isinstance(count, int)):
        return MISSING, None, [f"{name}: the manifest row is not a completed evaluation"]
    rows = None
    if kind != "decodability":
        episodes = Path(ctx["analysis_root"]) / str(held.get("episodes_file") or "")
        if not episodes.is_file():
            return MISSING, None, [f"{name}: the episodes file of the manifest row is missing"]
        rows = parquet_rows(episodes)
        if rows is not None and rows != count:
            return MISSING, None, [f"{name}: the episodes file holds {rows} rows, the manifest counts {count}"]
    # a learning-curve point evaluates the inference snapshot of that step, the rest the final weight
    checkpoint = (folder / "ckpt" / "snapshots" / f"snapshot_{step}.pt" if kind == "learning_curve"
                  else folder / "ckpt" / "final.pt")
    actual = ctx["digests"].of(checkpoint)
    if actual is not None and held.get("checkpoint_sha256") != actual:
        return MISSING, None, [f"{name}: the manifest names another checkpoint than the one on disk"]
    grid = held.get("analysis_grid") if held.get("analysis_grid") in ("test", "test_third") else "test"
    row = dict(cohort=COHORT, protocol=held.get("protocol") or protocol, algo=arm.algo, task=task,
               train_seed=seed, eval_mode=mode, kind=kind,
               checkpoint_step=step if kind == "learning_curve" else held.get("real_transitions"),
               checkpoint_sha256=held.get("checkpoint_sha256"), grid=grid,
               grid_hash=ctx["grids"].get(task, {}).get(grid), episodes=count,
               episodes_file=held.get("episodes_file"), episodes_rows=rows,
               receipt="analysis/" + ("analysis_manifest.jsonl" if kind != "decodability" else "z_decode_manifest.jsonl"),
               source="live", weight_available=actual is not None)
    return RAW, row, []


def live_job(ctx, arm, protocol, task, seed):
    """The ledger row of a training key that has a job folder on this server."""
    root, folder = ctx["root"], job_folder(ctx["root"], protocol, arm.algo, task, seed)
    digests = ctx["digests"]
    config = read_json(folder / "config.json") or {}
    status = read_json(folder / "status.json") or {}
    trained = read_json(folder / "trained.json")
    counters = read_json(folder / "counters.json") or {}
    state_file, weight = folder / "ckpt" / "train_state.pt", folder / "ckpt" / "final.pt"
    rows = progress_rows(folder / "progress.jsonl")
    problems, evaluations = [], []
    # counters.json is rewritten right after every resume state, so it names the durable step
    step = rows[-1]["step"] if rows else 0
    durable = counters.get("real_transitions") if state_file.is_file() else 0
    if trained:
        step = durable = BUDGET
    letter, started = process_info(status.get("pid") or -1)
    rate = steps_per_second(rows)
    modes = arm.modes(protocol)
    evidence, items = {"weights": MISSING}, {}
    for mode in modes:
        evidence[mode], row, found = check_formal(root, folder, task, mode, digests)
        problems += found
        if row:
            row["grid_hash"] = ctx["grids"].get(task, {}).get(row["grid"])
            evaluations.append(row)
    for item in expected_items(arm):
        items[item], row, found = check_analysis(ctx, folder, item, task, arm, protocol, seed)
        problems += found
        if row:
            evaluations.append(row)
    if (trained or {}).get("checkpoint_sha256") == digests.of(weight) and weight.is_file():
        evidence["weights"] = RAW
    main_done = evidence[modes[0]] == RAW
    complete = all(evidence[mode] == RAW for mode in modes) and all(t == RAW for t in items.values())
    sealed = False
    if trained and ctx.get("backup_root"):
        copy = Path(ctx["backup_root"]) / "results" / folder.relative_to(root) / "ckpt" / "final.pt"
        sealed = (copy.is_file() and digests.of(copy) == trained.get("checkpoint_sha256")
                  == digests.of(weight))
    if status.get("state") == "FAILED":
        state = "failed"
    elif letter == "T" or (trained is None and status.get("state") == "PAUSED"):
        state = "parked"
    elif trained is None:
        state = "queued" if status.get("state") in (None, "PENDING") else "training"
    elif not main_done:
        state = "trained"
    elif not complete:
        state = "main_eval_done"
    else:
        state = "sealed" if sealed else "supplementary_done"
    if status.get("state") == "TRAINING" and letter is None:
        problems.append("the training process is gone while the status says TRAINING")
    if config.get("device") != ROUND_DEVICE.get(arm.algo):
        problems.append(f"trains on {config.get('device')}, the plan of this round says {ROUND_DEVICE.get(arm.algo)}")
    row = dict(
        cohort=COHORT, protocol=protocol, algo=arm.algo, task=task, train_seed=seed,
        key=f"{arm.algo}.{task}.seed{seed}", owner="gpu", node=ctx["node"], state=state,
        state_label=STATE_LABEL[state], attempt=2, logged_step=step, durable_step=durable,
        durable_state_written=stamp(state_file.stat().st_mtime) if state_file.is_file() else None,
        train_commit=config.get("code_sha"), config_hash=config.get("config_hash"),
        device=config.get("device"), planned_device=ROUND_DEVICE.get(arm.algo),
        gpu=visible_gpu(status.get("pid")), source_root=str(root), pid=status.get("pid"),
        process_state=letter, started_at=stamp(started), steps_per_s=rate,
        eta_hours=(BUDGET - step) / rate / 3600 if rate and trained is None else None,
        main_mode=modes[0], scored_modes=list(modes), evidence=evidence, items=summarize_items(items),
        trained=trained is not None, weight_available=weight.is_file(), sealed=sealed,
        history=FIRST_CONTAINER.get(arm.algo), problems=problems)
    return row, evaluations


def archived_job(ctx, arm, protocol, task, seed):
    """The ledger row of a training key without a job folder on this server.

    An archived key was evaluated by the first container and lost its originals with it:
    what the archived verdict and manifests hold is listed, nothing is inferred beyond it.
    A key without any archived value was never evaluated.
    """
    archived = ctx["archived"]
    modes = (arm.primary_mode,) if not arm.sources else arm.modes(protocol)
    evidence = {"weights": MISSING}
    evaluations = []
    manifest = ctx["archived_manifest"].get((arm.algo, task, seed), {})
    digests = manifest.get("digests") or {}
    digest = max(digests, key=digests.get) if digests else None
    for mode in modes:
        held = seed in archived["values"].get((arm.algo, task, mode), {})
        evidence[mode] = ARCHIVED if held else MISSING
        if held:
            evaluations.append(dict(
                cohort=COHORT, protocol=protocol, algo=arm.algo, task=task, train_seed=seed,
                eval_mode=mode, kind="formal", checkpoint_step=BUDGET, checkpoint_sha256=digest,
                grid="test", grid_hash=ctx["grids"][task]["test"], episodes=None, episodes_file=None,
                episodes_rows=None, receipt=None, source=f"archived:verdict-{archived['generated_at'][:10]}",
                weight_available=False))
    items = item_tiers_archived(archived, arm, task, seed)
    for item, held in manifest.get("items", {}).items():
        kind, mode, step = item
        evaluations.append(dict(
            cohort=COHORT, protocol=protocol, algo=arm.algo, task=task, train_seed=seed, eval_mode=mode,
            kind=kind, checkpoint_step=step if kind == "learning_curve" else held.get("real_transitions"),
            checkpoint_sha256=held.get("checkpoint_sha256"), grid=held.get("analysis_grid") or "test",
            grid_hash=ctx["grids"][task].get(held.get("analysis_grid") or "test"),
            episodes=held.get("n_eval_episodes"), episodes_file=held.get("episodes_file"),
            episodes_rows=None, receipt="archived:analysis_manifest.jsonl",
            source=f"archived:manifest-{archived['generated_at'][:10]}", weight_available=False))
    state = "archived" if any(evidence[mode] == ARCHIVED for mode in modes) else "missing"
    row = dict(
        cohort=COHORT, protocol=protocol, algo=arm.algo, task=task, train_seed=seed,
        key=f"{arm.algo}.{task}.seed{seed}", owner="gpu", node=ctx["node"], state=state,
        state_label=STATE_LABEL[state], attempt=1,
        logged_step=BUDGET if state == "archived" else None, durable_step=None,
        train_commit=manifest.get("commit") or ctx["commits"].get(arm.algo),
        config_hash=manifest.get("config_hash"),
        device=(archived["devices"].get((arm.algo, task)) or [None])[0], planned_device=None, gpu=None,
        source_root=None, pid=None, process_state=None, started_at=None, steps_per_s=None, eta_hours=None,
        main_mode=modes[0], scored_modes=list(modes), evidence=evidence, items=summarize_items(items),
        trained=False, weight_available=False, sealed=False,
        history=("originals lost with the first container on 2026-12-10" if state == "archived"
                 else "never evaluated; not scheduled in the first round"),
        problems=[])
    return row, evaluations


# --------------------------------------------------------------------------- #
# the ledger                                                                   #
# --------------------------------------------------------------------------- #
def ledger(ctx):
    """(jobs, evaluations) over every training key of every arm of the recipe."""
    jobs, evaluations = [], []
    for arm in registry():
        sources = arm.sources or (("root", "shared"),)
        for _, protocol in sources:
            seeds = arm.seeds(protocol) if arm.sources else tuple(range(5))
            for task in TASKS:
                for seed in seeds:
                    if job_folder(ctx["root"], protocol, arm.algo, task, seed).is_dir():
                        row, found = live_job(ctx, arm, protocol, task, seed)
                    else:
                        row, found = archived_job(ctx, arm, protocol, task, seed)
                        if arm.algo == "sr_rma_plus" and protocol == sr.RMA_PLUS_PROTOCOL:
                            if (task, seed) in INBOUND_RMA_PLUS:
                                # the first container never evaluated these five; the CPU side has them
                                row.update(owner="cpu", state="inbound_pending",
                                           state_label=STATE_LABEL["inbound_pending"],
                                           history="first protocol; the H20 never evaluated this key, "
                                                   "the CPU side announces its originals")
                            else:
                                row["history"] = "H20 history: values only, the weights are lost"
                        elif arm.algo in ROUND_DEVICE and row["state"] == "missing":
                            # scheduled in this round, not started yet
                            row.update(state="queued", state_label=STATE_LABEL["queued"], logged_step=0,
                                       history=FIRST_CONTAINER[arm.algo])
                        elif arm.algo == "rma":
                            row.update(owner="cpu", state="inbound_pending",
                                       state_label=STATE_LABEL["inbound_pending"],
                                       history="original RMA of the CPU fleet; its episodes are announced by the CPU side")
                    jobs.append(row)
                    evaluations += found
    return jobs, evaluations


def gap_rows(jobs, report_gaps):
    """One row for everything that is missing, archived only or broken.

    A key still training gets one row that says so; a key evaluated here gets one row per
    missing rule or supplementary item; an archived key gets one row for its lost originals
    and one for every rule or item the archive does not hold at all.  The gaps of the
    combined report follow with their own kind, so the two lists can be reconciled.
    """
    rows = []
    for job in jobs:
        base = dict(kind="", cohort=job["cohort"], protocol=job["protocol"], algo=job["algo"],
                    task=job["task"], train_seed=job["train_seed"], eval_mode="", item="",
                    reason="", owner=job["owner"], state=job["state"], evidence="", next_action="",
                    source="ledger")
        add = lambda **fields: rows.append(dict(base, **fields))  # noqa: E731
        state = job["state"]
        if state == "archived":
            add(kind="originals", item="weights_and_episodes",
                reason="the checkpoint and the episodes were lost with the first container; "
                       "the per-seed values are in the archived verdict", evidence=ARCHIVED,
                next_action="a rebuild needs a separate order; the archived values stand meanwhile")
            for mode in job["scored_modes"]:
                if job["evidence"].get(mode, MISSING) == MISSING:
                    add(kind="formal" if mode == job["main_mode"] else "supplementary", eval_mode=mode,
                        item="evaluation", reason="never evaluated in the first container",
                        next_action="not scheduled on this server in this round")
            for label, group in job["items"].items():
                if group["held"] != group["expected"]:
                    add(kind="supplementary", item=label, eval_mode=label,
                        reason=("never evaluated in the first container" if not group["held"] else
                                f"{group['expected']} planned, the archive holds {group['held']} ({group['tier']})"),
                        evidence=group["tier"], next_action="a new evaluation needs a rebuilt checkpoint")
        elif state == "inbound_pending":
            add(kind="inbound", item="weights_and_episodes",
                reason="announced by the CPU side, not delivered yet", next_action="verify it on arrival and acknowledge it")
        elif state == "missing":
            add(kind="originals", item="weights_and_episodes", reason=job["history"],
                next_action="not scheduled on this server in this round")
        elif state in ("training", "parked", "queued"):
            add(kind="pending", item="all_evaluations", next_action="wait for the training",
                reason=(f"training at step {job['logged_step']:,} of {BUDGET:,}; nothing is evaluated yet"
                        if job["logged_step"] else "not started yet; nothing is evaluated"))
        else:
            for mode in job["scored_modes"]:
                tier = job["evidence"].get(mode, MISSING)
                if tier != RAW:
                    add(kind="formal" if mode == job["main_mode"] else "supplementary", eval_mode=mode,
                        item="evaluation", reason=f"no verified evaluation of this rule ({tier})",
                        evidence=tier, next_action="the scheduler scores it once the training ends"
                        if state in ("trained", "main_eval_done") else "inspect the stage log")
            for label, group in job["items"].items():
                if group["held"] != group["expected"]:
                    add(kind="supplementary", item=label, eval_mode=label,
                        reason=f"{group['expected']} planned, {group['held']} verified",
                        evidence=group["tier"],
                        next_action="tools/after_arm.py adds it; fill a gap it leaves in a separate directory")
    for gap in report_gaps:
        rows.append(dict(
            kind=f"report:{gap['kind']}", cohort="", protocol=gap.get("protocol") or "",
            algo=gap["algo"], task=gap["task"], train_seed=gap.get("seed"), eval_mode=gap.get("mode") or "",
            item="", reason=gap.get("reason") or "", owner="", state="", evidence="", next_action="",
            source=f"report:{gap.get('root') or 'analysis'}"))
    for index, row in enumerate(rows, 1):
        row["gap_id"] = index
    return rows


GAP_COLUMNS = ("gap_id", "kind", "cohort", "protocol", "algo", "task", "train_seed", "eval_mode", "item",
               "reason", "owner", "state", "evidence", "next_action", "source")


def coverage_rows(jobs):
    """One flat row per training key for the coverage table."""
    rows = []
    for job in jobs:
        row = {name: job.get(name) for name in (
            "cohort", "protocol", "algo", "task", "train_seed", "key", "owner", "node", "state",
            "state_label", "attempt", "logged_step", "durable_step", "train_commit", "config_hash",
            "device", "source_root", "weight_available", "sealed", "history")}
        row["weights"] = job["evidence"].get("weights", MISSING)
        for mode in job["scored_modes"]:
            row[f"eval_{mode}"] = job["evidence"].get(mode, MISSING)
        for label, group in job["items"].items():
            row[label] = f"{group['tier']}:{group['held']}/{group['expected']}"
        row["problems"] = "; ".join(job["problems"])
        rows.append(row)
    return rows


COVERAGE_COLUMNS = ("cohort", "protocol", "algo", "task", "train_seed", "key", "owner", "node", "state",
                    "state_label", "attempt", "logged_step", "durable_step", "train_commit", "config_hash",
                    "device", "weights", "eval_betamin", "eval_beta1", "eval_gated", "eval_primary",
                    "external_grids", "interventions", "learning_curve", "decodability", "source_root",
                    "weight_available", "sealed", "history", "problems")


def fleet_rows(handoff, checked_at):
    """The 60 shared-protocol keys of the first fleet handoff and what is left of the 22 kept here."""
    rows = []
    for job in handoff["jobs"]:
        rows.append(dict(protocol=job["protocol"], algo=job["algo"], task=job.get("task"),
                         train_seed=job.get("seed"), owner="cpu", node=job["target"], state="handed_off_20261119",
                         checkpoint_step=job.get("checkpoint_step"), evidence="archived_seed",
                         note="snapshot handed off on 2026-11-19; later state is the CPU side's"))
    kept = [("mbpo", "hopper", s) for s in range(5)] + [("mbpo", "halfcheetah", s) for s in range(5)] + [
        ("mbpo", "walker2d", 4)] + [("rmbpo", "hopper", s) for s in (0, 3, 4)] + [
        ("rmbpo", "halfcheetah", s) for s in (2, 3, 4)] + [("rmbpo", "walker2d", s) for s in range(5)]
    for algo, task, seed in kept:
        again = (algo, task, seed) == ("mbpo", "walker2d", 4)
        rows.append(dict(
            protocol="shared", algo=algo, task=task, train_seed=seed,
            owner="cpu" if again else "gpu", node="any3" if again else "gpu", state="rerun_elsewhere" if again else "not_recovered",
            checkpoint_step=None,
            evidence="archived_seed" if again else "missing",
            note=("kept on the first H20 when the fleet was handed off; lost with that container. "
                  "Checked %s: no copy on the persistent share, none among the release assets of "
                  "handoff-20261119-01, no result row in the repository" % checked_at)
            + ("; rerun by any3 according to the handover" if again else "")))
    return rows


FLEET_COLUMNS = ("protocol", "algo", "task", "train_seed", "owner", "node", "state", "checkpoint_step",
                 "evidence", "note")


# --------------------------------------------------------------------------- #
# the status page                                                              #
# --------------------------------------------------------------------------- #
def inbound_lines(jobs):
    """What stands for RMA+ (15 keys) and for the original RMA while the CPU payloads are out."""
    plus = [job for job in jobs if job["algo"] == "sr_rma_plus"]
    original = [job for job in jobs if job["algo"] == "rma"]
    live = [job for job in plus if job["state"] not in ("archived", "missing", "inbound_pending")]
    return [
        f"- RMA+ 目标 15 个训练种子键：本机 v2 在训 {len(live)} 个（已训完 "
        f"{sum(job['trained'] for job in live)}），CPU 侧应交付原件 "
        f"{sum(job['state'] == 'inbound_pending' for job in plus)} 个，H20 历史仅存数值 "
        f"{sum(job['state'] == 'archived' for job in plus)} 个。",
        f"- 原 RMA {len(original)} 个种子键：逐种子数值在存档判定文件里（`archived_seed`），"
        f"逐回合文件等 CPU 侧的 `payload/original_rma/`。"]


def quota():
    """(quota in cores, throttled periods) of the container's CPU cgroup."""
    cpu = {}
    try:
        cpu["quota"] = (int(Path("/sys/fs/cgroup/cpu/cpu.cfs_quota_us").read_text())
                        / int(Path("/sys/fs/cgroup/cpu/cpu.cfs_period_us").read_text()))
        cpu["throttled"] = int(next(line for line in Path("/sys/fs/cgroup/cpu/cpu.stat").read_text()
                                    .splitlines() if line.startswith("nr_throttled")).split()[1])
    except (OSError, ValueError, StopIteration, IndexError):
        cpu = {}
    return cpu


def takeover_text(root):
    """Whether this server needs a new scheduler: only when the running one is gone."""
    holders = subprocess.run(["pgrep", "-f", "[l]aunch_sr_attribution.py formal"], capture_output=True,
                             text=True).stdout.split()
    if holders and (Path(root) / ".launcher.lock").is_file():
        return f"否。调度器在运行（进程 {', '.join(holders)}），调度锁在；已有训练进程由它接管，不再启动第二套"
    if not holders:
        return "是。调度器进程已不在；先核对调度锁与现存训练进程，再用 tools/restart_scheduler.sh 这一个入口恢复"
    return "否。调度器在运行，但调度锁文件不在；核对 launcher-pids.json 与日志后再决定"


def render_status(ctx, jobs, anomalies, meta):
    now = time.strftime("%Y-%m-%d %H:%M:%S %z")
    live = [job for job in jobs if job["state"] not in ("archived", "missing", "inbound_pending")]
    arms = collections.defaultdict(list)
    for job in live:
        arms[job["algo"]].append(job)
    cpu = quota()
    lines = [f"# GPU 服务器状态（{now}）", ""]
    lines += ["## 结论", ""]
    lines.append(f"- 本机在训 {len(live)} 个作业：训练中 {sum(j['state'] == 'training' for j in live)}，"
                 f"暂停 {sum(j['state'] == 'parked' for j in live)}，已训待评 "
                 f"{sum(j['state'] == 'trained' for j in live)}，主评完成 "
                 f"{sum(j['state'] == 'main_eval_done' for j in live)}，补评完成 "
                 f"{sum(j['state'] == 'supplementary_done' for j in live)}，已封存 "
                 f"{sum(j['state'] == 'sealed' for j in live)}，失败 {sum(j['state'] == 'failed' for j in live)}。")
    lines.append(f"- 合计进度 {sum(j['logged_step'] for j in live):,} / {BUDGET * len(live):,} 步"
                 f"（{100 * sum(j['logged_step'] for j in live) / max(1, BUDGET * len(live)):.1f}%）；"
                 f"可恢复到 {sum(j['durable_step'] for j in live):,} 步。")
    last = max(live, key=lambda job: job["eta_hours"] or 0) if live else None
    if last and last["eta_hours"]:
        lines.append(f"- 预计最后一个作业训完：{time.strftime('%m-%d %H:%M', time.localtime(time.time() + last['eta_hours'] * 3600))}"
                     f"（`{last['key']}`，还需 {last['eta_hours']:.1f} 小时）；之后由调度器在 CPU 上评估。")
    lines.append(f"- 是否需要接管调度：{meta['takeover']}。")
    lines.append(f"- 异常 {len(anomalies)} 条。" + (" " + "；".join(a["text"] for a in anomalies[:6]) if anomalies else ""))
    lines += ["", "## 九个臂", "",
              "| 臂 | 作业 | 训练设备 | 进度 | 已训 | 主评 | 补评 | 异常 | 步/秒/作业 | 预计剩余 | 最慢作业 |",
              "|---|---:|---|---:|---:|---:|---:|---:|---:|---:|---|"]
    for algo in ROUND_DEVICE:
        held = arms.get(algo, [])
        if not held:
            continue
        trained = sum(job["trained"] for job in held)
        step = sum(job["logged_step"] for job in held)
        rates = [job["steps_per_s"] for job in held if job["steps_per_s"]]
        etas = [job["eta_hours"] for job in held if job["eta_hours"]]
        lines.append(
            f"| `{algo}` | {len(held)} | {held[0]['device']} | {100 * step / (BUDGET * len(held)):.1f}% | "
            f"{trained} | {sum(job['evidence'].get(job['main_mode']) == RAW for job in held)} | "
            f"{sum(job['state'] in ('supplementary_done', 'sealed') for job in held)} | "
            f"{sum(1 for job in held if job['problems'])} | "
            f"{sorted(rates)[len(rates) // 2] if rates else 0:.1f} | {max(etas) if etas else 0:.1f} 小时 | "
            f"`{max(held, key=lambda job: -(job['eta_hours'] or 0))['key']}` |")
    lines += ["", "## 设备与配额", ""]
    for line in meta.get("devices", []):
        lines.append(line)
    lines += ["", "## 可恢复步数", "",
              "训练代码每 200,000 步保存一次续训状态（冻结配置，不能改）；下面是备份里最新一份状态落后于当前步数的距离。"]
    for device in ("cuda", "cpu"):
        held = [job for job in live if job["device"] == device and job["trained"] is False]
        if held:
            lag = sorted(job["logged_step"] - (job["durable_step"] or 0) for job in held)
            lines.append(f"- {device.upper()}，{len(held)} 个作业：最少 {lag[0]:,} 步，中位 {lag[len(lag) // 2]:,} 步，"
                         f"最多 {lag[-1]:,} 步；最近一次保存于 "
                         f"{max(job['durable_state_written'] or '' for job in held)}。")
    lines += ["", "## 等待 CPU 侧交付的原件", ""]
    lines += inbound_lines(jobs)
    lines += ["", "## 备份", ""]
    for line in meta.get("backup") or ["- 备份与恢复演练的记录见 `backup_restore.md`。"]:
        lines.append(line)
    lines += ["", "## 来源与代码", ""]
    for line in meta.get("sources", []):
        lines.append(line)
    lines += ["", "逐键状态见 `jobs.jsonl`，证据层级见 `source_coverage.csv`，缺口见 `gaps.csv`。", ""]
    return "\n".join(lines)


# --------------------------------------------------------------------------- #
# packaging                                                                    #
# --------------------------------------------------------------------------- #
def payload_files(ctx, jobs):
    """{relative path: source} of the sealed files of every trained key, in their native layout."""
    files = {}
    root = Path(ctx["root"])
    for receipt in sorted((root / "reports" / "sr_rma").glob("*.json")):
        files[str(receipt.relative_to(root))] = receipt
    for name in ("rma_fixed_selection.json", "rma_fixed_gate.json"):
        if (root / name).is_file():
            files[name] = root / name
    for job in jobs:
        if not job["trained"]:
            continue
        folder = job_folder(root, job["protocol"], job["algo"], job["task"], job["train_seed"])
        picked = [folder / name for name in JOB_FILES if (folder / name).is_file()]
        picked += sorted(folder.glob("evaluation.*.json")) + sorted(folder.glob("episodes.*.parquet"))
        picked += [folder / "ckpt" / "final.pt"] + sorted((folder / "ckpt" / "snapshots").glob("*.pt"))
        for path in picked:
            files[f"results/{path.relative_to(root)}"] = path
    for key, cell in ctx["analysis"].items():
        for item, row in cell["items"].items():
            if row.get("state") != "DONE" or not row.get("episodes_file"):
                continue
            path = Path(ctx["analysis_root"]) / row["episodes_file"]
            if path.is_file():
                files[f"analysis/{row['episodes_file']}"] = path
    for name in ("analysis_manifest.jsonl", "z_decode_manifest.jsonl"):
        if (Path(ctx["analysis_root"]) / name).is_file():
            files[f"analysis/{name}"] = Path(ctx["analysis_root"]) / name
    return files


def package(out_root, files, ready):
    """Copy ``files`` ({relative path: source}) into gpu/<revision>/ under ``out_root``.

    Every file is hashed before and after the copy and once more at its source, so a file
    that changed while it was copied is refused.  SHA256SUMS and READY.json are written last
    and the staging directory is renamed into place.
    """
    out_root = Path(out_root)
    digests = {name: sha256_file(path) for name, path in files.items()}
    for name, digest in digests.items():
        if digest is None:
            raise FileNotFoundError(files[name])
    manifest = "".join(f"{digest}  {name}\n" for name, digest in sorted(digests.items()))
    revision = time.strftime("%Y%m%dT%H%M%SZ", time.gmtime()) + "-" + hashlib.sha256(
        manifest.encode()).hexdigest()[:12]
    final = out_root / "gpu" / revision
    if (final / "READY.json").is_file():
        return revision, "exists"
    staging = out_root / "gpu" / f".staging-{revision}"
    if staging.exists():
        shutil.rmtree(staging)
    staging.mkdir(parents=True)
    try:
        for name, path in sorted(files.items()):
            target = staging / name
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(path, target)
            if not (digests[name] == sha256_file(target) == sha256_file(path)):
                raise RuntimeError(f"{name} changed while it was copied")
        (staging / "SHA256SUMS").write_text(manifest)
        body = dict(ready, revision=revision, created_at=time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
                    files=len(files), bytes=sum((staging / name).stat().st_size for name in files))
        temporary = staging / "READY.json.tmp"
        temporary.write_text(json.dumps(body, indent=1, ensure_ascii=False) + "\n")
        os.replace(temporary, staging / "READY.json")
        os.rename(staging, final)
    finally:
        if staging.exists():
            shutil.rmtree(staging, ignore_errors=True)
    return revision, "published"


# --------------------------------------------------------------------------- #
# the command                                                                  #
# --------------------------------------------------------------------------- #
def write_jsonl(path, rows):
    with Path(path).open("w") as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=False, sort_keys=True) + "\n")


def write_csv(path, rows, columns):
    with Path(path).open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=columns, extrasaction="ignore")
        writer.writeheader()
        for row in rows:
            writer.writerow({name: ("" if row.get(name) is None else row.get(name)) for name in columns})


def build(args):
    ctx = dict(
        root=Path(args.root), analysis_root=Path(args.analysis_root), digests=Digests(),
        backup_root=args.backup_root, node=args.node or socket.gethostname(),
        grids=grid_digests(args.code_root, args.python))
    ctx["commits"] = commits_of(args.code_root)
    ctx["archived"] = archive_tables(read_json(args.archived_verdict))
    manifests = Path(args.archived_manifests)
    ctx["archived_manifest"] = combine_manifests(manifests / "analysis_manifest.jsonl",
                                                 manifests / "z_decode_manifest.jsonl")
    ctx["analysis"] = combine_manifests(Path(args.analysis_root) / "analysis_manifest.jsonl",
                                        Path(args.analysis_root) / "z_decode_manifest.jsonl")
    jobs, evaluations = ledger(ctx)
    live = [job for job in jobs if job["state"] not in ("archived", "missing", "inbound_pending")]
    anomalies = [dict(key=job["key"], text=text) for job in live for text in job["problems"]]
    report = read_json(Path(args.report_combined) / "attribution_verdict.json") or {}
    gaps = gap_rows(jobs, report.get("gaps", []))
    ctx["frozen_head"], ctx["report_head"] = args.frozen_head, args.report_head
    control = read_json(Path(args.root) / "launcher-control.json") or {}
    cpu = quota()
    devices = []
    if cpu:
        devices.append(f"- CPU 配额 {cpu['quota']:.0f} 核，被限流的周期累计 {cpu['throttled']:,} 个；"
                       f"调度器上限 {control.get('max_cpu', 'auto')} 个阶段（含 32 个 GPU 槽位），CPU 阶段上限 "
                       f"{control.get('max_cpu', 0) - 32 if isinstance(control.get('max_cpu'), int) else 'auto'}。")
    per_gpu = gpu_counts()
    ours = collections.Counter(job["gpu"] for job in live if job.get("gpu") is not None)
    memory = subprocess.run(["nvidia-smi", "--query-gpu=index,utilization.gpu,memory.used,memory.total",
                             "--format=csv,noheader"], capture_output=True, text=True).stdout.splitlines()
    for line in memory:
        index, util, used, total = [part.strip() for part in line.split(",")]
        devices.append(f"- GPU {index}：本线训练作业 {ours.get(int(index), 0)} 个（卡上计算进程 "
                       f"{per_gpu.get(int(index), 0)} 个），利用率 {util}，显存 {used} / {total}。")
    for job in sorted(live, key=lambda job: -(job["eta_hours"] or 0))[:3]:
        devices.append(f"- 最慢作业 `{job['key']}`：{job['logged_step']:,} / {BUDGET:,} 步，"
                       f"{job['steps_per_s'] or 0:.1f} 步/秒，预计还需 {job['eta_hours'] or 0:.1f} 小时"
                       f"（{time.strftime('%m-%d %H:%M', time.localtime(time.time() + (job['eta_hours'] or 0) * 3600))}）。")
    meta = dict(takeover=args.takeover or takeover_text(args.root), devices=devices, backup=args.backup_note,
                sources=[f"- 训练代码：`{args.frozen_head}`；报告代码：`{args.report_head}`；"
                         f"存档判定文件：`{Path(args.archived_verdict).name}`（{ctx['archived']['generated_at']}）。"])
    handoff = read_json(Path(args.code_root) / "handoff" / "handoff.json") or {"jobs": []}
    checked = time.strftime("%Y-%m-%d %H:%M %z")
    out = Path(args.out) / "gpu" / ".work"
    if out.exists():
        shutil.rmtree(out)
    out.mkdir(parents=True)
    write_jsonl(out / "jobs.jsonl", jobs)
    write_jsonl(out / "evaluations.jsonl", sorted(evaluations, key=lambda row: (
        row["algo"], row["task"], str(row["train_seed"]), row["kind"], row["eval_mode"])))
    write_csv(out / "gaps.csv", gaps, GAP_COLUMNS)
    write_csv(out / "source_coverage.csv", coverage_rows(jobs), COVERAGE_COLUMNS)
    write_csv(out / "fleet_keys.csv", fleet_rows(handoff, checked), FLEET_COLUMNS)
    (out / "gpu_status.md").write_text(render_status(ctx, jobs, anomalies, meta))
    files = {path.name: path for path in out.iterdir()}
    for name in ("attribution_tables.md", "attribution_verdict.json", "attribution_gate.json"):
        files[f"live/{name}"] = Path(args.report_live) / name
        files[f"combined/{name}"] = Path(args.report_combined) / name
    for doc in args.docs or []:
        files[Path(doc).name] = Path(doc)
    if args.payload:
        files.update({f"payload/{name}": path for name, path in payload_files(ctx, jobs).items()})
    ready = dict(
        producer="gpu", node=ctx["node"], cohort=COHORT,
        code=dict(report=args.report_head, training=args.frozen_head, tool=git("rev-parse", "HEAD", cwd=ROOT),
                  tool_dirty=bool(git("status", "--porcelain", "--", "tools", "mujoco_baselines", cwd=ROOT)),
                  environment=environment(args.python)),
        counts=dict(
            jobs=len(jobs), jobs_of_this_round=len(live),
            trained=sum(job["weight_available"] for job in live),
            main_eval_done=sum(job["evidence"].get(job["main_mode"]) == RAW for job in live),
            supplementary_done=sum(job["state"] in ("supplementary_done", "sealed") for job in live),
            failed=sum(job["state"] == "failed" for job in live),
            archived_keys=sum(job["state"] == "archived" for job in jobs),
            missing_keys=sum(job["state"] == "missing" for job in jobs),
            evaluations=len(evaluations), gaps=len(gaps), anomalies=len(anomalies)),
        notes=args.note or [], payload_included=bool(args.payload),
        inbound_expected=["payload/rma_plus_v1/ (RMA+ first protocol: hopper seeds 0 and 2, walker2d seeds 0-2)",
                          "payload/original_rma/ (episodes of the original RMA)"])
    revision, status = package(args.out, files, ready)
    shutil.rmtree(out, ignore_errors=True)
    print(json.dumps(dict(revision=revision, status=status, out=str(Path(args.out) / "gpu" / revision),
                          counts=ready["counts"]), ensure_ascii=False))
    return 0


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--root", default="/root/sr-attribution/results")
    parser.add_argument("--analysis-root", default="/root/sr-attribution/analysis")
    parser.add_argument("--archived-verdict", default=str(ROOT / "attribution_reports/report/attribution_verdict.json"))
    parser.add_argument("--archived-manifests", default=str(ROOT / "attribution_reports/analysis_manifests"))
    parser.add_argument("--report-live", required=True)
    parser.add_argument("--report-combined", required=True)
    parser.add_argument("--out", required=True, help="directory that receives gpu/<revision>/")
    parser.add_argument("--backup-root", default=None, help="copy of the results on the persistent share")
    parser.add_argument("--payload", action="store_true", help="copy the sealed files into the package")
    parser.add_argument("--code-root", default=str(ROOT))
    parser.add_argument("--python", default=sys.executable)
    parser.add_argument("--frozen-head", default="unknown")
    parser.add_argument("--report-head", default="unknown")
    parser.add_argument("--node", default=None)
    parser.add_argument("--takeover", default=None, help="default: decided from the scheduler process and the lock")
    parser.add_argument("--backup-note", action="append", default=[])
    parser.add_argument("--docs", nargs="*", default=[])
    parser.add_argument("--note", action="append", default=[])
    args = parser.parse_args(argv)
    try:
        return build(args)
    finally:
        shutil.rmtree(Path(args.out) / "gpu" / ".work", ignore_errors=True)   # nothing half-written stays


if __name__ == "__main__":
    raise SystemExit(main())
