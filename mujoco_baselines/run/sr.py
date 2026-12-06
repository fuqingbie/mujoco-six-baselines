"""Isolated training and evaluation entry point for the SR-RMA experiment."""
from __future__ import annotations

import argparse
from contextlib import contextmanager
from datetime import datetime, timezone
import fcntl
import hashlib
import importlib
import json
import os
from pathlib import Path
import resource
import shutil
import subprocess
import sys
import time

from .. import config as CF
from .. import constants as C
from .. import grids
from ..eval.evaluator import evaluate_checkpoint, evaluate_condition

VARIANTS = (*CF.SR_RMA_VARIANTS, "rma_tuned")
GATED_VARIANTS = ("sr_strict", "sr_full", "sr_full_nodyn", "sr_full_noprobe")
TAG = "sr-rma-final-v1"
FIXED_PROTOCOL = "sr_fixed_final"
FIXED_TAG = "sr-rma-fixed-final-v1"
FIXED_RECIPE = "configs/sr_rma/fixed_final_v1.json"
FIXED_MODES = {"sr_full": "betamin", "rma_tuned": "gated"}
ABLATION_PROTOCOL = "sr_fixed_ablation"
ABLATION_TAG = "sr-rma-fixed-ablation-v1"
ABLATION_RECIPE = "configs/sr_rma/fixed_ablation_v1.json"
ABLATION_MODES = {"sr_full_nodyn": "betamin", "sr_full_noprobe": "betamin"}
ABLATION_TRAIN_SEEDS = (0, 1, 2)
RMA_PLUS_PROTOCOL = RMA_PLUS_ALGO = "sr_rma_plus"
RMA_PLUS_TAG = "sr-rma-plus-v1"
RMA_PLUS_RECIPE = "configs/sr_rma/rma_plus_v1.json"
RMA_PLUS_MODES = {RMA_PLUS_ALGO: "beta1"}
RMA_PLUS_SUPPLEMENTARY = {RMA_PLUS_ALGO: "betamin"}
RMA_PLUS_TRAIN_SEEDS = (0, 1, 2)
NO_BETA_PROTOCOL = "sr_no_beta"
NO_BETA_ALGO = "sr_full_nobeta"
NO_BETA_TAG = "sr-rma-no-beta-v1"
NO_BETA_RECIPE = "configs/sr_rma/no_beta_v1.json"
NO_BETA_MODES = {NO_BETA_ALGO: "beta1"}
NO_BETA_TRAIN_SEEDS = C.TRAIN_SEEDS
_FROZEN_FULL_BASELINE = dict(protocol=FIXED_PROTOCOL, tag=FIXED_TAG, recipe=FIXED_RECIPE,
                             commit="c7acfe454b2bd2ac66e47378769bb9a705685ad1",
                             sr_full_config_hash="9a7f0af0165ce1c9d07eedb8895f25762defbfee6333ac6b4246dd66fc6e8756")
RECIPE_SPECS = {
    FIXED_PROTOCOL: dict(tag=FIXED_TAG, recipe=FIXED_RECIPE, modes=FIXED_MODES,
                         seeds=list(C.TRAIN_SEEDS), freeze="fixed_freeze.json",
                         manifest="fixed_test_eval_manifest"),
    ABLATION_PROTOCOL: dict(tag=ABLATION_TAG, recipe=ABLATION_RECIPE, modes=ABLATION_MODES,
                            seeds=list(ABLATION_TRAIN_SEEDS), freeze="ablation_freeze.json",
                            manifest="fixed_ablation_eval_manifest"),
    RMA_PLUS_PROTOCOL: dict(tag=RMA_PLUS_TAG, recipe=RMA_PLUS_RECIPE, modes=RMA_PLUS_MODES,
                            seeds=list(RMA_PLUS_TRAIN_SEEDS), freeze="rma_plus_freeze.json",
                            manifest="rma_plus_eval_manifest", fixed_beta=1.0),
    NO_BETA_PROTOCOL: dict(tag=NO_BETA_TAG, recipe=NO_BETA_RECIPE, modes=NO_BETA_MODES,
                           seeds=list(NO_BETA_TRAIN_SEEDS), freeze="no_beta_freeze.json",
                           manifest="no_beta_eval_manifest", fixed_beta=1.0),
}
FINAL_PROTOCOLS = ("sr_final", *RECIPE_SPECS)
PROTOCOLS = ("sr_smoke", "sr_dev", *FINAL_PROTOCOLS)
TUNABLES = {
    "rma_tuned": {"batch_size", "adapter_lr", "history_length"},
    "sr_full": {"beta_min", "lambda_probe", "p_beta_one", "history_length", "gate_train_probability"},
    "sr_strict": {"beta_min", "lambda_probe", "p_beta_one", "history_length", "gate_train_probability"},
    "sr_c": {"history_length"},
    "sr_ca": {"lambda_probe", "history_length"},
    "sr_full_nodyn": {"beta_min", "lambda_probe", "p_beta_one", "history_length",
                      "gate_train_probability", "detach_pred_grad"},
    "sr_full_noprobe": {"beta_min", "lambda_probe", "p_beta_one", "history_length",
                        "gate_train_probability"},
    RMA_PLUS_ALGO: {"beta_min", "lambda_probe", "p_beta_one", "gate_train_probability", "detach_pred_grad"},
    NO_BETA_ALGO: {"beta_min", "lambda_probe", "p_beta_one", "gate_train_probability", "risk"},
}


def read_json(path):
    return json.loads(Path(path).read_text())


def atomic_json(path, data):
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(data, indent=2, sort_keys=True, allow_nan=False) + "\n")
    tmp.replace(path)


@contextmanager
def locked(path, *, wait=True):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a") as handle:
        fcntl.flock(handle, fcntl.LOCK_EX if wait else fcntl.LOCK_EX | fcntl.LOCK_NB)
        yield


def sha_file(path):
    with path.open("rb") as handle:
        digest = hashlib.sha256()
        for part in iter(lambda: handle.read(1 << 20), b""):
            digest.update(part)
    return digest.hexdigest()


def git_rev(rev):
    return subprocess.check_output(
        ["git", "rev-parse", "--verify", rev], cwd=C.EXP_ROOT, text=True
    ).strip()


def _committed_recipe(commit, path):
    return json.loads(subprocess.check_output(
        ["git", "show", f"{commit}:{path}"], cwd=C.EXP_ROOT, text=True,
    ))


def _frozen_full(commit):
    fixed = _committed_recipe(commit, FIXED_RECIPE)
    baseline = fixed.get("selected", {}).get("sr_full")
    if not isinstance(baseline, dict):
        raise ValueError("this comparison requires the committed Full baseline recipe")
    baseline_cfg = configuration("sr_full", baseline)
    if config_digest(baseline_cfg) != _FROZEN_FULL_BASELINE["sr_full_config_hash"]:
        raise ValueError("the committed Full baseline differs from its frozen configuration")
    return baseline, baseline_cfg


def _validate_rma_plus_recipe(recipe, commit):
    baseline, baseline_cfg = _frozen_full(commit)
    selected = recipe["selected"][RMA_PLUS_ALGO]
    changed = dict(detach_pred_grad=True, lambda_probe=0.0)
    if (recipe.get("baseline") != _FROZEN_FULL_BASELINE
            or isinstance(recipe.get("fixed_beta"), bool)
            or recipe.get("train_beta_min") != .25
            or recipe.get("supplementary_evaluation_modes") != RMA_PLUS_SUPPLEMENTARY
            or selected.get("detach_pred_grad") is not True
            or isinstance(selected.get("lambda_probe"), bool)
            or selected != dict(baseline, **changed)
            or configuration(RMA_PLUS_ALGO, selected) != dict(baseline_cfg, **changed)):
        raise ValueError("RMA+ must match frozen Full with only the two encoder-supervision changes")


def _validate_no_beta_overrides(overrides, commit):
    baseline, baseline_cfg = _frozen_full(commit)
    changed = dict(risk="none", gate_train_probability=0.0)
    if (overrides != dict(baseline, **changed)
            or isinstance(overrides.get("gate_train_probability"), bool)
            or configuration(NO_BETA_ALGO, overrides) != dict(baseline_cfg, **changed)):
        raise ValueError("no-beta must match frozen Full with only risk and gate_train_probability changed")


def _recipe_overrides(args, commit):
    """Read and validate the committed recipe of a frozen protocol."""
    spec = RECIPE_SPECS[args.protocol]
    recipe = _committed_recipe(commit, spec["recipe"])
    selected = recipe.get("selected", {})
    if (recipe.get("protocol") != args.protocol or not isinstance(selected, dict)
            or set(selected) != set(spec["modes"])
            or recipe.get("train_seeds") != spec["seeds"]
            or recipe.get("evaluation_modes") != spec["modes"]
            or recipe.get("fixed_beta") != spec.get("fixed_beta", 0.25)
            or any(not isinstance(item, dict) for item in selected.values())):
        raise ValueError(f"unexpected contents in the committed {spec['recipe']}")
    if any(selected[algo].get("beta_min") != recipe["fixed_beta"]
           for algo in spec["modes"] if algo in CF.SR_RMA_VARIANTS):
        raise ValueError(f"unexpected contents in the committed {spec['recipe']}")
    if args.protocol == ABLATION_PROTOCOL and (
            selected["sr_full_nodyn"].get("detach_pred_grad") is not True
            or selected["sr_full_noprobe"].get("lambda_probe") != 0):
        raise ValueError(f"unexpected contents in the committed {spec['recipe']}")
    if args.protocol == RMA_PLUS_PROTOCOL:
        _validate_rma_plus_recipe(recipe, commit)
    if args.protocol == NO_BETA_PROTOCOL:
        if (recipe.get("baseline") != _FROZEN_FULL_BASELINE
                or isinstance(recipe.get("fixed_beta"), bool)
                or recipe.get("train_beta_min") != 0.25):
            raise ValueError(f"unexpected contents in the committed {spec['recipe']}")
        _validate_no_beta_overrides(selected[NO_BETA_ALGO], commit)
    if args.algo not in spec["modes"]:
        raise ValueError(f"{args.protocol} supports only {' and '.join(spec['modes'])}")
    overrides = selected[args.algo]
    if args.config is not None and read_json(args.config) != overrides:
        raise ValueError(f"--config must match the committed {spec['recipe']}")
    return overrides


def configuration(algo, overrides, budget=None):
    if not isinstance(overrides, dict) or set(overrides).difference(TUNABLES[algo]):
        raise ValueError(f"invalid hyperparameter overrides for {algo}: {overrides}")
    if algo == "rma_tuned":
        cfg = dict(CF.RMA_TUNED, **overrides)
        if budget is not None:
            cfg["phase1_steps"] = budget // 2
            cfg["phase2_steps"] = budget - cfg["phase1_steps"]
        cfg["budget"] = cfg["phase1_steps"] + cfg["phase2_steps"]
    else:
        if algo == RMA_PLUS_ALGO:
            variant = CF.SR_RMA_PLUS
        elif algo == NO_BETA_ALGO:
            variant = CF.SR_FULL_NO_BETA
        else:
            variant = CF.SR_RMA_VARIANTS[algo]
        cfg = {**CF.SR_RMA_BASE, **variant, **overrides}
        if budget is not None:
            cfg["budget"] = budget
    return cfg


def config_digest(cfg):
    inputs = {key: value for key, value in cfg.items() if key != "device"}
    return hashlib.sha256(json.dumps(inputs, sort_keys=True).encode()).hexdigest()


def parser():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("protocol", choices=PROTOCOLS)
    p.add_argument("algo", choices=(*VARIANTS, RMA_PLUS_ALGO, NO_BETA_ALGO))
    p.add_argument("task", choices=C.TASKS)
    p.add_argument("seed", type=int)
    p.add_argument("--grid", choices=("dev", "test"), required=True)
    p.add_argument("--config", type=Path, help="JSON of sparse algorithm hyperparameter overrides")
    p.add_argument("--output-root", type=Path, default=Path(C.EXP_ROOT))
    p.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    p.add_argument("--budget", type=int, help="real-transition smoke budget only")
    p.add_argument("--stop-after", type=int, help="stop at a checkpoint without changing the budget")
    modes = p.add_mutually_exclusive_group()
    modes.add_argument("--train-only", action="store_true")
    modes.add_argument("--eval-only", action="store_true")
    p.add_argument("--eval-mode", choices=("gated", "beta1", "betamin"), default="gated")
    p.add_argument("--gate-file", type=Path, help="selection and G1/G2 receipt for sr_final")
    p.add_argument("--trace", action="store_true", help="record the first three episodes per cell")
    return p


def _rma_plus_supplementary(args):
    return (args.protocol == RMA_PLUS_PROTOCOL
            and args.eval_mode == RMA_PLUS_SUPPLEMENTARY.get(args.algo))


def _status_path(args, job_dir):
    mode = f".{args.eval_mode}" if _rma_plus_supplementary(args) else ""
    return job_dir / f"status{mode}.json"


def _validate(args, overrides, commit):
    final = args.protocol == "sr_final"
    spec = RECIPE_SPECS.get(args.protocol)
    formal = final or spec is not None
    if (args.grid == "test") != formal:
        raise ValueError("sr_final requires test; sr_fixed_final requires test; "
                         "sr_fixed_ablation requires test; sr_rma_plus requires test; sr_no_beta requires test; "
                         "sr_smoke and sr_dev use dev")
    if args.algo == RMA_PLUS_ALGO and args.protocol != RMA_PLUS_PROTOCOL:
        raise ValueError(f"{RMA_PLUS_ALGO} requires the {RMA_PLUS_PROTOCOL} protocol")
    if args.algo == NO_BETA_ALGO and args.protocol != NO_BETA_PROTOCOL:
        if (args.protocol != "sr_smoke" or not args.train_only or args.stop_after is None
                or args.budget is not None):
            raise ValueError(f"{NO_BETA_ALGO} requires {NO_BETA_PROTOCOL} or sr_smoke with --train-only and --stop-after")
        _validate_no_beta_overrides(overrides, commit)
    if args.budget is not None and (args.protocol != "sr_smoke" or args.budget < 2):
        raise ValueError("--budget is only available for smoke and must be at least 2")
    if spec is None and args.eval_mode != "gated" and (not args.eval_only or args.algo not in GATED_VARIANTS):
        raise ValueError("fixed-beta controls require --eval-only and a gated variant")
    if args.trace and args.algo == "rma_tuned":
        raise ValueError("traces require an SR-RMA checkpoint")
    if args.protocol == "sr_dev" and args.seed not in (100, 101):
        raise ValueError("DEV train seeds are 100 and 101")
    if formal:
        seeds = C.TRAIN_SEEDS if final else spec["seeds"]
        if args.seed not in seeds or args.stop_after is not None:
            raise ValueError("formal requires a held-out train seed and the full budget")
    if spec is not None:
        primary = args.algo in spec["modes"] and args.eval_mode == spec["modes"][args.algo]
        if not primary and not (_rma_plus_supplementary(args) and args.eval_only):
            pairs = " and ".join(f"{spec['modes'][algo]} for {algo}" for algo in spec["modes"])
            if args.protocol == RMA_PLUS_PROTOCOL:
                pairs += " or betamin with --eval-only"
            raise ValueError(f"{args.protocol} requires {pairs}")
        if args.gate_file is not None:
            raise ValueError(f"{args.protocol} uses only the committed recipe")
        if args.output_root.resolve().is_relative_to(Path(C.EXP_ROOT).resolve()):
            raise ValueError(f"{args.protocol} requires an output root outside the frozen checkout")
    if final:
        if args.gate_file is None:
            raise ValueError(f"formal requires a {TAG} gate receipt")
        receipt = read_json(args.gate_file)
        selected = receipt.get("selected", {})
        if (receipt.get("gate") != TAG or receipt.get("commit") != commit
                or receipt.get("g1_pass") is not True or receipt.get("g2_pass") is not True
                or set(selected) != set(VARIANTS) or selected[args.algo] != overrides
                or getattr(CF, "SR_RMA_SELECTED", None) != selected):
            raise ValueError("gate receipt, current commit and selected overrides must match")
    if formal:
        tag = spec["tag"] if spec is not None else TAG
        if git_rev(f"refs/tags/{tag}^{{commit}}") != commit:
            raise ValueError(f"current commit is not tagged {tag}")
        if subprocess.check_output(["git", "status", "--porcelain", "--untracked-files=normal"],
                                   cwd=C.EXP_ROOT, text=True).strip():
            raise ValueError("formal code must match the tagged commit")


def _timestamp():
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def _evaluate(adapter, task, conditions, seeds, trace):
    if not trace:
        return (*evaluate_checkpoint(adapter, task, conditions=conditions, seeds=seeds), [])
    adapter.set_trace(True)
    started = time.monotonic()
    records, traces = [], []
    for condition in conditions:
        adapter.reset_trace()
        records.extend(evaluate_condition(adapter, task, condition, seeds))
        traces.extend(dict(row, condition_id=condition["condition_id"],
                           eval_seed=seeds[row["episode_idx"]], mass_kg=condition["mass_kg"],
                           friction_multiplier=condition["friction_multiplier"])
                      for row in adapter.traces)
    return records, time.monotonic() - started, traces


def _save_frame(frame, path):
    tmp = path.with_suffix(path.suffix + ".tmp")
    frame.to_parquet(tmp, index=False)
    tmp.replace(path)


def _manifest_path(root, protocol):
    spec = RECIPE_SPECS.get(protocol)
    name = spec["manifest"] if spec else ("test_eval_manifest" if protocol == "sr_final" else protocol)
    return root / "reports" / "sr_rma" / f"{name}.jsonl"


def _record_results(root, score_dir, records, info, traces):
    import pandas as pd

    score_dir.mkdir(parents=True, exist_ok=True)
    frame = pd.DataFrame.from_records(records)
    for key in ("protocol", "algo", "train_seed", "eval_mode", "config_hash", "checkpoint_sha256"):
        frame[key] = info[key]
    frame["checkpoint"] = info["checkpoint"]
    frame["eval_wall_s"] = info["eval_wall_s"]
    frame["eval_time_s"] = info["eval_wall_s"]
    if not frame["return"].map(lambda value: abs(value) < float("inf")).all():
        raise ValueError("non-finite evaluation return")
    shard = score_dir / f'episodes.{info["eval_mode"]}.parquet'
    _save_frame(frame, shard)
    if traces:
        trace_path = score_dir / "episodes_trace.parquet"
        if info["eval_mode"] != "gated":
            trace_path = score_dir / f'episodes_trace.{info["eval_mode"]}.parquet'
        trace_frame = pd.DataFrame.from_records(traces)
        for key in ("algo", "task", "train_seed", "eval_mode", "checkpoint_sha256"):
            trace_frame[key] = info[key]
        _save_frame(trace_frame, trace_path)
    if info["protocol"] in ("sr_dev", *FINAL_PROTOCOLS):
        combined = root / "episodes" / info["protocol"] / info["algo"]
        if info["protocol"] == "sr_dev":
            combined /= info["config_hash"][:8]
        combined = combined / info["task"] / "episodes.parquet"
        with locked(combined.with_suffix(".lock")):
            if combined.exists():
                frame = pd.concat([pd.read_parquet(combined), frame], ignore_index=True)
            keys = ["algo", "task", "train_seed", "condition_id", "eval_seed", "eval_mode"]
            if frame.duplicated(keys).any():
                raise ValueError(f"duplicate formal evaluations in {combined}")
            _save_frame(frame, combined)
    manifest = _manifest_path(root, info["protocol"])
    with locked(manifest.with_suffix(".lock")):
        with manifest.open("a") as handle:
            handle.write(json.dumps(info, allow_nan=False) + "\n")
            handle.flush()
            os.fsync(handle.fileno())
    spec = RECIPE_SPECS.get(info["protocol"])
    primary = (spec is not None and info["algo"] in spec["modes"]
               and info["eval_mode"] == spec["modes"][info["algo"]])
    if primary or (info["protocol"] in ("sr_dev", "sr_final") and info["eval_mode"] == "gated"):
        with locked(root / ".runs-sr.lock"):
            with (root / "runs.jsonl").open("a") as handle:
                handle.write(json.dumps(info, allow_nan=False) + "\n")


def _bind_result_root(root, commit, protocol):
    spec = RECIPE_SPECS[protocol]
    receipt = _manifest_path(root, protocol).with_name(spec["freeze"])
    frozen = dict(protocol=protocol, tag=spec["tag"], commit=commit)
    with locked(receipt.with_suffix(".lock")):
        if receipt.exists():
            if read_json(receipt) != frozen:
                raise ValueError("formal output root belongs to a different frozen commit")
        else:
            atomic_json(receipt, frozen)


def run(args):
    commit = git_rev("HEAD")
    if args.protocol in RECIPE_SPECS:
        overrides = _recipe_overrides(args, commit)
    else:
        overrides = read_json(args.config) if args.config else {}
    _validate(args, overrides, commit)
    cfg = configuration(args.algo, overrides, args.budget)
    if args.protocol in RECIPE_SPECS and cfg["budget"] != C.BUDGET_SHARED:
        raise ValueError("frozen recipe must use the full shared budget")
    sha = config_digest(cfg)
    root = args.output_root.resolve()
    if args.protocol in RECIPE_SPECS:
        _bind_result_root(root, commit, args.protocol)
    job_dir = root / "runs" / args.protocol / args.algo
    if args.protocol not in FINAL_PROTOCOLS:
        job_dir /= sha[:8]
    job_dir = job_dir / args.task / f"seed{args.seed}"
    target = cfg["budget"]
    if args.stop_after is not None and not 0 < args.stop_after <= target:
        raise ValueError("--stop-after must be within the training budget")
    cfg["device"] = args.device
    if args.stop_after is not None:
        cfg["stop_after"] = args.stop_after
        if args.protocol == "sr_smoke":
            cfg["allow_preview"] = True
    cfg["code_sha"] = commit

    with locked(job_dir / ".job.lock", wait=False):
        try:
            return _run_locked(args, overrides, commit, cfg, sha, root, job_dir)
        except Exception:
            status_path = _status_path(args, job_dir)
            if status_path.exists():
                state = read_json(status_path)["state"]
                if state == "TRAINING":
                    atomic_json(status_path, {"state": "FAILED", "phase": "eval_or_checkpoint"})
                elif state == "EVALUATING" and args.protocol in RECIPE_SPECS:
                    atomic_json(status_path, {"state": "FAILED", "phase": "eval"})
            raise


def _seal_formal_checkpoint(args, job_dir, commit, config_hash, steps):
    checkpoint = job_dir / "ckpt" / "final.pt"
    digest = sha_file(checkpoint)
    receipt = job_dir / "trained.json"
    expected = dict(protocol=args.protocol, algo=args.algo, task=args.task, train_seed=args.seed,
                    commit=commit, config_hash=config_hash, real_transitions=steps,
                    checkpoint_sha256=digest)
    if receipt.exists():
        if read_json(receipt) != expected:
            raise ValueError(f"formal checkpoint or training provenance changed: {checkpoint}")
    elif args.eval_only:
        raise ValueError(f"formal evaluation requires a completed training receipt: {receipt}")
    else:
        atomic_json(receipt, expected)
    return digest


def _run_locked(args, overrides, commit, cfg, sha, root, job_dir):
    mod_name = "rma" if args.algo == "rma_tuned" else "sr_rma"
    mod = importlib.import_module(f"mujoco_baselines.algos.{mod_name}")
    config_path = job_dir / "config.json"
    target = cfg["budget"]
    previous = read_json(config_path) if config_path.exists() else None
    if previous and (previous["config_hash"] != sha or previous["code_sha"] != commit):
        raise ValueError("cannot reuse job directory from a different configuration or commit")
    if not previous:
        if args.eval_only:
            raise FileNotFoundError(f"training config missing in {job_dir}")
        atomic_json(config_path, dict(cfg, config_hash=sha, overrides=overrides))
    status_path = _status_path(args, job_dir)
    counter_path = job_dir / "counters.json"

    train_metrics_path = job_dir / "train_metrics.json"
    if not args.eval_only:
        requested = cfg.get("stop_after", target)
        existing = read_json(counter_path)["real_transitions"] if counter_path.exists() else 0
        final_missing = requested == target and not (job_dir / "ckpt" / "final.pt").exists()
        if existing < requested or final_missing:
            start = time.monotonic()
            metrics = read_json(train_metrics_path) if train_metrics_path.exists() else {}
            atomic_json(status_path, {"state": "TRAINING", "pid": os.getpid()})
            try:
                mod.train(str(job_dir), args.task, args.seed, cfg)
                rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
                peak_bytes = int(rss * (1024 if sys.platform.startswith("linux") else 1))
                train_wall = metrics.get("train_wall_s", 0.0) + time.monotonic() - start
                atomic_json(train_metrics_path, dict(
                    train_wall_s=train_wall, peak_rss_bytes=max(peak_bytes, metrics.get("peak_rss_bytes", 0)),
                ))
            except Exception:
                atomic_json(status_path, {"state": "FAILED", "phase": "train"})
                raise
    steps = int(read_json(counter_path)["real_transitions"])
    if not 0 < steps <= target or (steps < target and args.stop_after != steps):
        raise ValueError(f"real-transition counter {steps} does not match requested budget/stop")
    trained_hash = (_seal_formal_checkpoint(args, job_dir, commit, sha, steps)
                    if args.protocol in RECIPE_SPECS else None)
    if args.train_only:
        if args.protocol in RECIPE_SPECS and (job_dir / f"evaluation.{args.eval_mode}.json").exists():
            return 0
        if not status_path.exists() or read_json(status_path)["state"] != "DONE":
            atomic_json(status_path, {"state": "TRAINED" if steps == target else "PAUSED",
                                      "real_transitions": steps})
        return 0

    partial = steps < target
    ckpt = job_dir / "ckpt" / "final.pt"
    score_dir = job_dir
    if partial:
        if args.protocol != "sr_smoke":
            raise ValueError("partial evaluation is limited to DEV smoke runs")
        score_dir = job_dir / "progress_eval" / f"step{steps}"
        if args.algo == "rma_tuned":
            if steps > cfg["phase1_steps"]:
                raise ValueError("RMA partial DEV scoring is available in phase 1")
            ckpt = job_dir / "ckpt" / (
                "expert.pt" if steps == cfg["phase1_steps"] else "expert_preview.pt"
            )
        else:
            ckpt = job_dir / "ckpt" / "preview.pt"
    return _score(args, mod, commit, cfg, sha, root, job_dir, status_path, ckpt, score_dir,
                  steps, partial, trained_hash)


def _score(args, mod, commit, cfg, sha, root, job_dir, status_path, ckpt, score_dir,
           steps, partial, trained_hash=None):
    score_dir.mkdir(parents=True, exist_ok=True)
    done_path = score_dir / f"evaluation.{args.eval_mode}.json"
    snapshot = score_dir / "checkpoint.pt" if partial else ckpt
    if done_path.exists():
        previous = read_json(done_path)
        digest = trained_hash if trained_hash is not None else sha_file(snapshot)
        if previous["state"] != "DONE" or previous["checkpoint_sha256"] != digest:
            raise RuntimeError(f"evaluation was already claimed or checkpoint changed: {done_path}")
        if args.protocol in RECIPE_SPECS:
            if not (score_dir / f"episodes.{args.eval_mode}.parquet").is_file():
                raise FileNotFoundError(f"completed formal evaluation is missing its shard: {score_dir}")
            atomic_json(status_path, {"state": "DONE", "real_transitions": steps, "manifest": previous})
        print(f"[sr] already evaluated {args.eval_mode}: {score_dir}", flush=True)
        return 0

    if partial:
        tmp = snapshot.with_suffix(".pt.tmp")
        shutil.copyfile(ckpt, tmp)
        tmp.replace(snapshot)
    checkpoint_sha = sha_file(snapshot)
    if trained_hash is not None and checkpoint_sha != trained_hash:
        raise ValueError("checkpoint changed between training and formal evaluation")
    eval_cfg = dict(cfg, eval_mode=args.eval_mode, allow_preview=partial)
    if partial and args.algo == "rma_tuned":
        adapter = mod.load_nominal_expert_adapter(snapshot, eval_cfg)
    else:
        adapter = mod.load_eval_adapter(str(job_dir), args.task, args.seed, eval_cfg)
    dev = args.grid == "dev"
    conditions = grids.dev_grid(args.task) if dev else grids.grid(args.task, with_nominal=True)
    seeds = C.DEV_RESET_SEEDS if dev else C.EVAL_RESET_SEEDS
    info = dict(
        protocol=args.protocol, algo=args.algo, task=args.task, train_seed=args.seed,
        eval_mode=args.eval_mode, config_hash=sha, real_transitions=steps, device=args.device,
        checkpoint=str(snapshot.relative_to(root)), checkpoint_sha256=checkpoint_sha,
        commit=commit, started_at=_timestamp(), eval_grid=args.grid, state="EVALUATING",
        episodes_file=str((score_dir / f"episodes.{args.eval_mode}.parquet").relative_to(root)),
    )
    train_metrics = job_dir / "train_metrics.json"
    if train_metrics.exists():
        info.update(read_json(train_metrics))
    if args.protocol in FINAL_PROTOCOLS:
        atomic_json(done_path, info)
    if args.protocol in RECIPE_SPECS:
        atomic_json(status_path, {"state": "EVALUATING", "real_transitions": steps})
    records, elapsed, traces = _evaluate(adapter, args.task, conditions, seeds, args.trace)
    if len(records) != len(conditions) * len(seeds):
        raise ValueError("unexpected episode count")
    if trained_hash is not None and sha_file(snapshot) != trained_hash:
        raise ValueError("checkpoint changed during formal evaluation")
    info.update(state="DONE", n_eval_episodes=len(records), eval_wall_s=elapsed,
                finished_at=_timestamp())
    _record_results(root, score_dir, records, info, traces)
    atomic_json(done_path, info)
    atomic_json(status_path, {"state": "PAUSED" if partial else "DONE",
                              "real_transitions": steps, "manifest": info})
    return 0


def main(argv=None):
    p = parser()
    args = p.parse_args(argv)
    try:
        return run(args)
    except (ValueError, RuntimeError, OSError, subprocess.CalledProcessError) as err:
        print(f"[sr] {err}", file=sys.stderr)
        return 1
