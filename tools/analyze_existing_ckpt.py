#!/usr/bin/env python3
"""Supplementary evaluation of existing frozen checkpoints (attribution phase A).

    python -B tools/analyze_existing_ckpt.py --source-root ROOT --protocol P --algo A \
        --tasks hopper halfcheetah walker2d --seeds 0 1 2 3 4 --modes beta1 gated \
        --grid test --output-root OUT --workers N [--resume] [--plan-only] [--snapshots]
    python -B tools/analyze_existing_ckpt.py ... --selfcheck-only      # A0 reproduction check
    python -B tools/analyze_existing_ckpt.py --plan-file PLAN.json --output-root OUT --workers N

A plan file is a JSON list of requests {"source_root", "protocol", "algo",
"tasks", "seeds", "modes"}; they share one scheduler and one manifest.

Modes
  deployment       beta1, betamin, gated        the frozen adapter's own evaluation rules
  intervention     zfreeze, zzero, zcell, zshuffle   constant representation (A2)
  external grids   ext_gain, ext_damping, ext_gravity   new perturbation families (A5)
  learning curve   lc<step>, with --snapshots     every inference-only snapshot of a job
                  (ckpt/snapshots/snapshot_<step>.pt) on every third test cell and the
                  nominal condition, 10 episodes per cell (task 02, section 6.5)

Rules
  * A checkpoint is scored only if its SHA-256 equals the sealed digest in the
    training receipt of its job; nothing is written under the source root.
  * Before any new mode, the archived episodes of the checkpoint (first three
    test cells, and the whole grid inside the first pass of the representation
    interventions) must be reproduced bit for bit.  A mismatch refuses it.
  * Each (algo, task, seed, mode) is recorded at most once in
    analysis_manifest.jsonl.  Requesting a recorded key again is refused;
    --resume skips recorded keys and finishes interrupted evaluations.

Exit codes: 0 when every requested key is recorded (checkpoints missing on the
machine are reported as gaps), 1 when an evaluation failed, 2 for invalid usage.
"""
from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
import json
import os
from pathlib import Path
import subprocess
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(Path(__file__).resolve().parent))

import numpy as np
import pandas as pd
import torch

from attribution_common import (
    atomic_json, archived_episodes, code_identity, compare_with_archive, family_of, job_dir,
    load_adapter, locked, read_json, sha_file, timestamp, verified_checkpoint, ZTap,
)

DEPLOYMENT = ("beta1", "betamin", "gated")
INTERVENTIONS = ("zfreeze", "zzero", "zcell", "zshuffle")
EXTERNAL = ("ext_gain", "ext_damping", "ext_gravity")
MODES = (*DEPLOYMENT, *INTERVENTIONS, *EXTERNAL)
ORDER = (*EXTERNAL, *DEPLOYMENT, "zcell", "zshuffle", "zfreeze", "zzero")
SELFCHECK_CELLS = 3
RESET_SEEDS = tuple(range(20000, 20030))
IDENTITY_FILES = (
    "tools/analyze_existing_ckpt.py", "tools/attribution_common.py",
    "mujoco_baselines/algos/sr_rma.py", "mujoco_baselines/eval/evaluator.py",
    "mujoco_baselines/envs/perturbed.py", "mujoco_baselines/envs/perturbed_ext.py",
    "mujoco_baselines/grids.py",
)
ENV = dict(os.environ, OMP_NUM_THREADS="1", MKL_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1",
           MUJOCO_GL="disable", PYTHONDONTWRITEBYTECODE="1", PYTHONUNBUFFERED="1")
FAILURES = (OSError, ValueError, KeyError, RuntimeError)


def key(row) -> tuple:
    return (row["algo"], row["task"], int(row["train_seed"]), row["eval_mode"])


def conditions_of(task: str, mode: str = "test"):
    from mujoco_baselines import grids as G
    from mujoco_baselines.envs import perturbed_ext as PX
    return PX.grid(task, mode) if mode in EXTERNAL else G.grid(task, with_nominal=True)


def curve_conditions(task: str):
    """Every third grid cell plus the nominal condition."""
    conditions = conditions_of(task)
    return conditions[:-1][::3] + conditions[-1:]


def is_curve(mode: str) -> bool:
    return mode.startswith("lc") and mode[2:].isdigit()


def snapshot_steps(job):
    folder = job / "ckpt" / "snapshots"
    if not folder.is_dir():
        return []
    return sorted(int(path.stem.split("_")[1]) for path in folder.glob("snapshot_*.pt"))


def episode_count(task: str, mode: str) -> int:
    if is_curve(mode):
        return len(curve_conditions(task)) * 10
    return len(conditions_of(task, mode)) * len(RESET_SEEDS)


def manifest_rows(out: Path):
    path = out / "analysis_manifest.jsonl"
    if not path.is_file():
        return []
    with path.open() as handle:
        return [json.loads(line) for line in handle if line.strip()]


def append_manifest(out: Path, row) -> None:
    with locked(out / ".analysis_manifest.lock"):
        with (out / "analysis_manifest.jsonl").open("a") as handle:
            handle.write(json.dumps(row, sort_keys=True, allow_nan=False) + "\n")
            handle.flush()
            os.fsync(handle.fileno())


# --------------------------------------------------------------------------- #
# worker: one checkpoint, each of its requested modes                          #
# --------------------------------------------------------------------------- #
class GainWrapper:
    """Training-time rule of change D applied at evaluation: clip(gain * action).

    The adapter keeps recording its own (unscaled) action in its history, as
    the SR-RMA trainer does in its replay and history.
    """

    def __init__(self, adapter, gain, low, high):
        self.adapter, self.gain, self.low, self.high = adapter, np.float32(gain), low, high

    def reset_episodes(self, mask):
        return self.adapter.reset_episodes(mask)

    def act(self, obs, active):
        return np.clip(self.adapter.act(obs, active) * self.gain, self.low, self.high)


def run_conditions(adapter, task, conditions, before=None):
    """The frozen evaluator loop, one condition at a time."""
    from mujoco_baselines.eval.evaluator import evaluate_condition
    records, started = [], time.monotonic()
    for condition in conditions:
        if before is not None:
            before(condition)
        records.extend(evaluate_condition(adapter, task, condition, RESET_SEEDS))
    return records, time.monotonic() - started


def require_reproduction(result, what: str) -> None:
    if result is not None and not result["bitwise_equal"]:
        raise ValueError(f"{what}: archived episodes were not reproduced bit for bit: {result}")


def selfcheck(job, out, algo, task, seed, digest, archive, identity):
    """A0: re-evaluate the first three archived cells and demand identical episodes."""
    marker = out / "selfcheck.json"
    if marker.is_file():
        row = read_json(marker)
        if (row.get("checkpoint_sha256") == digest and row.get("code") == identity
                and row.get("bitwise_equal") is True):
            return row
    if archive is None:
        row = dict(checkpoint_sha256=digest, archived_mode=None, bitwise_equal=None,
                   note="no archived evaluation in the job; nothing to reproduce", code=identity)
        atomic_json(marker, row)
        return row
    adapter, _, _ = load_adapter(job, algo, task, seed, archive.mode)
    conditions = conditions_of(task)[:SELFCHECK_CELLS]
    records, wall = run_conditions(adapter, task, conditions)
    result = compare_with_archive(records, archive)
    atomic_json(marker, dict(
        checkpoint_sha256=digest, archived_mode=archive.mode, cells=len(conditions),
        eval_wall_s=wall, checked_at=timestamp(), code=identity, **result))
    require_reproduction(result, "self-check of the first three cells")
    return dict(bitwise_equal=True, archived_mode=archive.mode, episodes=len(records))


def farthest_cells(task, conditions):
    """condition id -> id of the grid cell farthest in normalized (mass, friction) space."""
    from mujoco_baselines import grids as G
    m0 = G.nominal_torso_mass(task)
    points = np.array([[(c["mass_kg"] / m0 - 1.0) / 0.1, (c["friction_multiplier"] - 1.0) / 0.1]
                       for c in conditions])
    distance = np.sqrt(((points[:, None, :] - points[None, :, :]) ** 2).sum(-1))
    cells = [index for index, condition in enumerate(conditions) if not condition["is_nominal"]]
    far = {}
    for index, condition in enumerate(conditions):
        farthest = cells[int(np.argmax(distance[index, cells]))]
        far[condition["condition_id"]] = conditions[farthest]["condition_id"]
    return far


Z_RULES = dict(zfreeze="mean z of the nominal condition", zzero="zeros",
               zcell="the cell's own mean z from the first pass",
               zshuffle="mean z of the grid cell farthest in normalized context space")


def intervention(job, out, algo, task, seed, mode, archive, common):
    """One representation intervention of one checkpoint.

    The normal pass that measures the mean z of each condition is shared: its
    result is cached next to the outputs and reused by later interventions on
    the same checkpoint and code, so the four interventions cost five passes.
    """
    adapter, _, base = load_adapter(job, algo, task, seed)
    if base is None:
        raise ValueError("representation interventions need an SR-RMA checkpoint")
    conditions = conditions_of(task)
    nominal = conditions[-1]["condition_id"]
    grid_ids = [c["condition_id"] for c in conditions if not c["is_nominal"]]
    length, z_dim = adapter.history_length, int(adapter.cfg["z_dim"])
    whole_grid = mode in ("zcell", "zshuffle")
    mean_z, reproduction = {}, None
    cache, meta = out / f"z_pass1.{base}.npz", out / f"z_pass1.{base}.json"
    if whole_grid and cache.is_file() and meta.is_file() and read_json(meta) == dict(
            checkpoint_sha256=common["checkpoint_sha256"], code=common["code"]):
        with np.load(cache) as stored:
            mean_z = {int(i): None if np.isnan(row).all() else row
                      for i, row in zip(stored["condition_id"], stored["mean_z"])}
    elif whole_grid or mode == "zfreeze":
        tap = ZTap(adapter.modules["encoder"])
        adapter.modules["encoder"] = tap
        tap.log = []
        records = []
        for condition in (conditions if whole_grid else conditions[-1:]):
            tap.log = []
            records.extend(run_conditions(adapter, task, [condition])[0])
            mean_z[condition["condition_id"]] = tap.mean_z(length)
        # the normal pass must reproduce the archived episodes scored with the same rule
        same_rule = archive if archive is not None and archive.mode == base else None
        reproduction = compare_with_archive(records if whole_grid else
                                            [r for r in records if r["is_nominal"]], same_rule)
        require_reproduction(reproduction, "first pass of the representation interventions")
        if whole_grid:
            np.savez(cache, condition_id=np.array(sorted(mean_z)),
                     mean_z=np.stack([mean_z[i] if mean_z[i] is not None else np.full(z_dim, np.nan)
                                      for i in sorted(mean_z)]))
            atomic_json(meta, dict(checkpoint_sha256=common["checkpoint_sha256"], code=common["code"],
                                   reproduction=reproduction))
    complete = [mean_z[i] for i in grid_ids if mean_z.get(i) is not None]
    zeros = np.zeros(z_dim, dtype=np.float32)
    far = farthest_cells(task, conditions) if mode == "zshuffle" else {}
    tap = ZTap(adapter.modules["encoder"])
    adapter.modules["encoder"] = tap
    fallback, records, started = 0, [], time.monotonic()
    for condition in conditions:
        cell = condition["condition_id"]
        chosen = (mean_z.get(nominal) if mode == "zfreeze" else zeros if mode == "zzero"
                  else mean_z.get(cell) if mode == "zcell" else mean_z.get(far[cell]))
        if chosen is None:
            chosen = mean_z.get(nominal) if mean_z.get(nominal) is not None else zeros
            fallback += 1
        tap.fixed = torch.tensor(np.asarray(chosen, dtype=np.float32))[None]
        records.extend(run_conditions(adapter, task, [condition])[0])
    if meta.is_file():
        reproduction = reproduction or read_json(meta).get("reproduction")
    return dict(records=records, eval_wall_s=time.monotonic() - started, started_at=timestamp(),
                reproduction=reproduction, z=dict(
                    rule=Z_RULES[mode], history_length=length, z_dim=z_dim, cells=len(conditions),
                    measured_conditions=len(mean_z), fallback_cells=fallback,
                    between_cell_variance=(float(np.var(np.stack(complete), axis=0).mean())
                                           if len(complete) > 1 else None),
                    frozen_z_norm=(float(np.linalg.norm(mean_z[nominal]))
                                   if mode == "zfreeze" and mean_z.get(nominal) is not None else None)))


def external_group(job, algo, task, seed, family, archive, base):
    """One external perturbation family of one checkpoint."""
    from mujoco_baselines.envs import perturbed_ext as PX
    adapter, bounds, _ = load_adapter(job, algo, task, seed)
    conditions = PX.grid(task, family)
    records, started = [], time.monotonic()
    if family == "ext_gain":
        for condition in conditions:
            wrapper = GainWrapper(adapter, condition["gain"], *bounds)
            records.extend(run_conditions(wrapper, task, [condition])[0])
    else:
        factor = PX.COLUMNS[family][0]
        with PX.external_venv(family) as hook:
            records.extend(run_conditions(adapter, task, conditions,
                                          before=lambda c: setattr(hook, "factor", c[factor]))[0])
    # The all-nominal cell of a family must reproduce the archived nominal cell.
    nominal_id = conditions_of(task)[-1]["condition_id"]
    nominal = [dict(r, condition_id=nominal_id) for r in records if r["is_nominal"]]
    same_rule = archive if base is None or archive.mode == base else None
    reproduction = compare_with_archive(nominal, same_rule)
    require_reproduction(reproduction, f"{family}: nominal cell")
    table = pd.DataFrame([dict(condition_id=c["condition_id"], **{name: c[name] for name in PX.COLUMNS[family]})
                          for c in conditions])
    return dict(records=records, eval_wall_s=time.monotonic() - started, started_at=timestamp(),
                extra=table, reproduction=reproduction, nominal_cells=sum(c["is_nominal"] for c in conditions))


def deployment_group(job, algo, task, seed, mode, archive, base):
    """One fixed evaluation rule (beta1, betamin or gated) of one SR-RMA checkpoint."""
    if base is None:
        raise ValueError("beta deployment modes need an SR-RMA checkpoint")
    adapter, _, _ = load_adapter(job, algo, task, seed, mode)
    conditions = conditions_of(task)
    records, wall = run_conditions(adapter, task, conditions)
    same_rule = archive if archive is not None and archive.mode == mode else None
    return dict(records=records, eval_wall_s=wall, started_at=timestamp(),
                reproduction=compare_with_archive(records, same_rule))


def learning_curve_point(job, algo, task, seed, mode, base):
    """Score one inference-only snapshot of a sealed job on the reduced grid."""
    from mujoco_baselines.algos import sr_rma
    from mujoco_baselines.eval.evaluator import evaluate_condition
    step = int(mode[2:])
    snapshot = job / "ckpt" / "snapshots" / f"snapshot_{step}.pt"
    final = torch.load(job / "ckpt" / "final.pt", map_location="cpu", weights_only=False)
    payload = torch.load(snapshot, map_location="cpu", weights_only=False)
    if (payload.get("signature") != final["signature"] or payload.get("real_transitions") != step
            or payload.get("code_sha") != final.get("code_sha")):
        raise ValueError(f"{snapshot.name} does not belong to the sealed checkpoint of this job")
    del payload, final
    adapter = sr_rma.load_adapter_file(snapshot, task, seed, {"device": "cpu", "eval_mode": base})
    conditions = curve_conditions(task)
    started, records = time.monotonic(), []
    for condition in conditions:
        records.extend(evaluate_condition(adapter, task, condition, RESET_SEEDS[:10]))
    return dict(records=records, eval_wall_s=time.monotonic() - started, started_at=timestamp(),
                step=step, snapshot_sha256=sha_file(snapshot))


def write_result(out, info, records, wall, extra=None, **details):
    mode = info["eval_mode"]
    frame = pd.DataFrame.from_records(records)
    for name in ("protocol", "algo", "config_hash", "checkpoint_sha256"):
        frame[name] = info[name]
    frame["train_seed"] = info["train_seed"]
    frame["eval_mode"] = mode
    for name in ("checkpoint", "analysis_grid", "base_mode"):
        frame[name] = info[name]
    frame["eval_wall_s"] = frame["eval_time_s"] = wall
    if extra is not None:
        frame = frame.merge(extra, on="condition_id", how="left", validate="many_to_one")
    if not frame["return"].map(lambda value: abs(value) < float("inf")).all():
        raise ValueError("non-finite evaluation return")
    shard = out / f"episodes.{mode}.parquet"
    tmp = shard.with_name(shard.name + ".tmp")
    frame.to_parquet(tmp, index=False)
    tmp.replace(shard)
    receipt = dict(info, state="DONE", n_eval_episodes=len(records), finished_at=timestamp(),
                   eval_wall_s=wall, eval_time_s=wall,
                   episodes_file=str(shard.relative_to(info["output_root"])), **details)
    atomic_json(out / f"evaluation.{mode}.json", receipt)
    return receipt


def run_worker(plan_path: str) -> int:
    plan = read_json(plan_path)
    torch.set_num_threads(1)
    algo, task, seed, modes = plan["algo"], plan["task"], plan["seed"], plan["modes"]
    source, out_root = Path(plan["source_root"]), Path(plan["output_root"])
    job, digest, config = verified_checkpoint(source, plan["protocol"], algo, task, seed)
    if digest != plan["digest"]:
        raise ValueError("the checkpoint changed since the plan was written")
    out = out_root / algo / task / f"seed{seed}"
    out.mkdir(parents=True, exist_ok=True)
    identity = code_identity(ROOT, IDENTITY_FILES)
    _, _, base = load_adapter(job, algo, task, seed)  # the arm's own evaluation rule
    archive = archived_episodes(job, preferred=base)
    receipt_path = job / "trained.json"
    common = dict(
        protocol=plan["protocol"], algo=algo, task=task, train_seed=seed,
        config_hash=config.get("config_hash"), checkpoint_sha256=digest, real_transitions=3_000_000,
        source_root=str(source), source_checkpoint=str(job / "ckpt" / "final.pt"),
        source_commit=read_json(receipt_path).get("commit") if receipt_path.is_file() else None,
        device="cpu", threads=torch.get_num_threads(), reset_seeds=list(RESET_SEEDS),
        output_root=str(out_root), checkpoint=str(job / "ckpt" / "final.pt"), code=identity,
    )
    check = selfcheck(job, out, algo, task, seed, digest, archive, identity)
    common["selfcheck"] = dict(archived_mode=check["archived_mode"], bitwise_equal=check["bitwise_equal"])
    print(f"[analysis] {algo} {task} seed{seed}: self-check {check} "
          f"[base mode {base}, archived {archive.mode if archive else None}]", flush=True)
    common["base_mode"] = base
    pending, failures = list(modes), []

    def attempt(modes_here, produce):
        try:
            return produce()
        except FAILURES as err:
            failures.append(dict(modes=list(modes_here), error=f"{type(err).__name__}: {err}"))
            print(f"[analysis] {algo} {task} seed{seed} {list(modes_here)} failed: {err}", flush=True)
            return None

    for mode in [m for m in ORDER if m in modes] + sorted(m for m in modes if is_curve(m)):
        info = dict(common, eval_mode=mode, analysis_grid=mode if mode in EXTERNAL else
                    "test_third" if is_curve(mode) else "test",
                    analysis_kind=("external_grid" if mode in EXTERNAL else
                                   "learning_curve" if is_curve(mode) else
                                   "representation_intervention" if mode in INTERVENTIONS else "deployment"))
        result = None
        if mode in EXTERNAL:
            result = attempt((mode,), lambda: external_group(job, algo, task, seed, mode, archive, base))
        elif mode in DEPLOYMENT:
            result = attempt((mode,), lambda: deployment_group(job, algo, task, seed, mode, archive, base))
        elif is_curve(mode):
            result = attempt((mode,), lambda: learning_curve_point(job, algo, task, seed, mode, base))
        else:
            result = attempt((mode,), lambda: intervention(job, out, algo, task, seed, mode, archive, common))
        if result is None:
            continue
        details = dict(analysis_kind=info["analysis_kind"], started_at=result["started_at"],
                       reproduction=result.get("reproduction"), z=result.get("z"),
                       nominal_cells=result.get("nominal_cells"), step=result.get("step"))
        receipt = write_result(out, info, result["records"], result["eval_wall_s"],
                               result.get("extra"), **details)
        pending.remove(mode)
        print(f"[analysis] {algo} {task} seed{seed} {mode}: {len(result['records'])} episodes, "
              f"grid mean {np.mean([r['return'] for r in result['records']]):.1f}, "
              f"{result['eval_wall_s']:.0f}s", flush=True)
    print(json.dumps(dict(task=task, seed=seed, recorded=[m for m in modes if m not in pending],
                          pending=pending, failures=failures)), flush=True)
    return 0 if not pending else 1


# --------------------------------------------------------------------------- #
# driver                                                                       #
# --------------------------------------------------------------------------- #
def validate_outputs(out, algo, task, seed, mode, digest):
    """Receipt of one recorded mode when receipt, shard and digest agree; else a reason."""
    folder = out / algo / task / f"seed{seed}"
    receipt_path, shard = folder / f"evaluation.{mode}.json", folder / f"episodes.{mode}.parquet"
    if not receipt_path.is_file() or not shard.is_file():
        return None, "outputs missing"
    try:
        receipt = read_json(receipt_path)
        rows = pd.read_parquet(shard, columns=["condition_id", "eval_seed"])
    except (OSError, ValueError, KeyError) as err:
        return None, f"unreadable outputs: {err}"
    expected = episode_count(task, mode)
    if (receipt.get("state") != "DONE" or receipt.get("checkpoint_sha256") != digest
            or receipt.get("n_eval_episodes") != expected or len(rows) != expected
            or rows.duplicated(["condition_id", "eval_seed"]).any()):
        return None, "receipt, episode count or checkpoint digest disagrees"
    return receipt, None


def driver(args) -> int:
    out = args.output_root.resolve()
    out.mkdir(parents=True, exist_ok=True)
    gaps, failed, requested = [], [], 0
    if args.plan_file is not None:
        requests = read_json(args.plan_file)
        if args.selfcheck_only:
            requests = [dict(request, modes=[]) for request in requests]
    else:
        requests = [dict(source_root=str(args.source_root), protocol=args.protocol, algo=args.algo,
                         tasks=args.tasks, seeds=args.seeds, modes=args.modes)]
    with locked(out / ".analysis.lock"):
        recorded = {key(row) for row in manifest_rows(out)}
        before = len(recorded)
        plan = []
        for request in requests:
            source = Path(request["source_root"]).resolve()
            if (out.is_relative_to(source) or source.is_relative_to(out)
                    or Path(request["algo"]).name != request["algo"]):
                raise ValueError("each source root must be independent of the analysis output root")
            if (set(request["modes"]) - set(MODES) or len(set(request["tasks"])) != len(request["tasks"])
                    or len(set(request["seeds"])) != len(request["seeds"])):
                raise ValueError(f"unknown modes or repeated tasks/seeds in {request['algo']}: "
                                 f"{request['modes']}")
            if family_of(request["algo"]) == "rma" and set(request["modes"]) & set(DEPLOYMENT + INTERVENTIONS):
                raise ValueError("RMA checkpoints have no beta or history representation; "
                                 "only the external grids apply")
            for task in request["tasks"]:
                for seed in request["seeds"]:
                    requested += 1
                    algo, protocol = request["algo"], request["protocol"]
                    job = job_dir(source, protocol, algo, task, seed)
                    if not (job / "ckpt" / "final.pt").is_file():
                        gaps.append(dict(algo=algo, task=task, train_seed=seed, source=str(job),
                                         reason="no final checkpoint on this machine"))
                        continue
                    wanted = list(request["modes"])
                    if args.snapshots:  # learning-curve points of every snapshot of the job
                        wanted += [f"lc{step}" for step in snapshot_steps(job)
                                   if f"lc{step}" not in wanted]
                    done = [m for m in wanted if (algo, task, seed, m) in recorded]
                    if done and not args.resume:
                        raise ValueError(f"already recorded for {algo} {task} seed{seed}: {done}; "
                                         "pass --resume to skip recorded keys")
                    try:
                        _, digest, _ = verified_checkpoint(source, protocol, algo, task, seed)
                    except (OSError, ValueError) as err:
                        failed.append(dict(algo=algo, task=task, seed=seed, error=str(err)))
                        print(f"REFUSED {algo} {task} seed{seed}: {err}", flush=True)
                        continue
                    todo = []
                    for mode in wanted:
                        if (algo, task, seed, mode) in recorded:
                            continue
                        receipt, reason = validate_outputs(out, algo, task, seed, mode, digest)
                        if receipt is None:
                            todo.append(mode)
                        else:  # written by an interrupted run: adopt it after validation
                            append_manifest(out, receipt)
                            recorded.add(key(receipt))
                            print(f"ADOPTED {algo} {task} seed{seed} {mode} from an interrupted run",
                                   flush=True)
                    if not todo and not args.selfcheck_only:
                        print(f"SKIP {algo} {task} seed{seed}: all requested modes recorded")
                        continue
                    plan.append(dict(task=task, seed=seed, modes=todo, digest=digest, algo=algo,
                                     protocol=protocol, source_root=str(source)))
        if not plan and gaps and len(gaps) == requested:
            raise ValueError("no requested checkpoint was found under the given source roots")
        for gap in gaps:
            print(f"GAP {gap['algo']} {gap['task']} seed{gap['train_seed']}: {gap['reason']}")
        episodes = sum(episode_count(item["task"], m) for item in plan for m in item["modes"])
        print(f"{len(plan)} checkpoint(s) to run, {sum(len(i['modes']) for i in plan)} evaluation(s), "
              f"{episodes} episodes; {len(recorded)} key(s) already recorded", flush=True)
        for item in plan:
            print(f"PLAN {item['algo']} {item['task']} seed{item['seed']}: {item['modes']}")
        if gaps:
            with locked(out / ".gaps.lock"):
                path = out / "gaps.jsonl"
                known = {(g["algo"], g["task"], g["train_seed"]) for g in (
                    [json.loads(line) for line in path.read_text().splitlines()] if path.is_file() else [])}
                with path.open("a") as handle:
                    for gap in gaps:
                        if (gap["algo"], gap["task"], gap["train_seed"]) not in known:
                            handle.write(json.dumps(gap, sort_keys=True) + "\n")
        if args.plan_only or not plan:
            return 1 if failed else 0
        plans, logs = out / "worker-plans", out / "worker-logs"
        plans.mkdir(exist_ok=True)
        logs.mkdir(exist_ok=True)

        def launch(item):
            path = plans / f"{item['algo']}.{item['task']}.seed{item['seed']}.json"
            path.write_text(json.dumps(dict(item, output_root=str(out))))
            log = logs / f"{item['algo']}.{item['task']}.seed{item['seed']}.log"
            with log.open("a") as handle:
                handle.write(f"\n$ {timestamp()} worker\n")
                handle.flush()
                code = subprocess.run([sys.executable, "-B", __file__, "--worker", str(path)],
                                      cwd=ROOT, env=ENV, stdout=handle, stderr=subprocess.STDOUT).returncode
            return code, log

        started = time.monotonic()
        with ThreadPoolExecutor(max(1, min(args.workers, len(plan)))) as pool:
            futures = {pool.submit(launch, item): item for item in plan}
            for future in as_completed(futures):
                item, (code, log) = futures[future], future.result()
                if not item["modes"]:  # self-check only
                    marker = out / item["algo"] / item["task"] / f"seed{item['seed']}" / "selfcheck.json"
                    row = read_json(marker) if marker.is_file() else {}
                    print(f"SELFCHECK {item['algo']} {item['task']} seed{item['seed']}: "
                          f"bitwise_equal={row.get('bitwise_equal')} mode={row.get('archived_mode')} "
                          f"episodes={row.get('episodes')}", flush=True)
                    if code or row.get("bitwise_equal") is not True:
                        failed.append(dict(algo=item["algo"], task=item["task"], seed=item["seed"],
                                           error="self-check failed", log=str(log)))
                    continue
                for mode in item["modes"]:
                    receipt, reason = validate_outputs(out, item["algo"], item["task"], item["seed"],
                                                       mode, item["digest"])
                    if receipt is None:
                        failed.append(dict(task=item["task"], seed=item["seed"], algo=item["algo"],
                                           modes=[mode], error=reason, log=str(log)))
                        print(f"FAILED {item['algo']} {item['task']} seed{item['seed']} {mode}: {reason}",
                              flush=True)
                        continue
                    append_manifest(out, receipt)
                    recorded.add(key(receipt))
                    print(f"RECORDED {item['algo']} {item['task']} seed{item['seed']} {mode} "
                          f"({receipt['n_eval_episodes']} episodes)", flush=True)
        print(f"{len(recorded)} key(s) in the manifest (+{len(recorded) - before}); "
              f"{len(failed)} failure(s); {len(gaps)} gap(s); "
              f"{(time.monotonic() - started) / 60:.1f} min", flush=True)
        if failed:
            with (out / "failures.jsonl").open("a") as handle:
                for row in failed:
                    handle.write(json.dumps(row, sort_keys=True) + "\n")
        return 1 if failed else 0


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--worker", help=argparse.SUPPRESS)
    parser.add_argument("--source-root", type=Path)
    parser.add_argument("--protocol")
    parser.add_argument("--algo")
    parser.add_argument("--tasks", nargs="+")
    parser.add_argument("--seeds", nargs="+", type=int)
    parser.add_argument("--modes", nargs="*", default=[], choices=MODES)
    parser.add_argument("--grid", choices=("test",), default="test")
    parser.add_argument("--output-root", type=Path)
    parser.add_argument("--workers", type=int, default=1)
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--selfcheck-only", action="store_true")
    parser.add_argument("--plan-only", action="store_true", help="list the plan and exit")
    parser.add_argument("--snapshots", action="store_true",
                        help="also score every inference-only snapshot of each job")
    parser.add_argument("--plan-file", type=Path, help="JSON list of requests (several sources)")
    args = parser.parse_args(argv)
    if args.worker:
        try:
            return run_worker(args.worker)
        except FAILURES as err:
            print(f"[analysis] worker failed: {err}", file=sys.stderr, flush=True)
            return 1
    if args.plan_file is not None and args.output_root is None:
        parser.error("--plan-file needs --output-root")
    if args.plan_file is None:
        missing = [name for name in ("source_root", "protocol", "algo", "tasks", "seeds", "output_root")
                   if getattr(args, name) is None]
        if missing:
            parser.error(f"missing arguments: {missing}")
    if args.workers < 1:
        parser.error("workers must be positive")
    if args.plan_file is None:
        if args.selfcheck_only:
            args.modes = []
        if len(set(args.seeds)) != len(args.seeds) or len(set(args.tasks)) != len(args.tasks):
            parser.error("tasks and seeds must be distinct")
    try:
        return driver(args)
    except (OSError, ValueError, KeyError) as err:
        parser.exit(2, f"{err}\n")


if __name__ == "__main__":
    raise SystemExit(main())
