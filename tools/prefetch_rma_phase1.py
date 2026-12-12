#!/usr/bin/env python3
"""Phase one of a repaired-RMA formal job, run before the DEV selection exists.

The repaired RMA trains in two phases.  Only the second one (the history
adapter) reads the two hyperparameters that the DEV selection chooses,
adapter_lr and history_length.  Phase one (the privileged expert) depends on
neither: _run_phase1 never reads them, and _run_phase2 resets every random
stream before it reads expert.pt.  This tool therefore trains phase one of one
formal job straight into the folder that the formal run will use later:

    <output-root>/runs/rma_fixed/<algo>/<task>/seed<N>/ckpt/expert.pt
    <output-root>/runs/rma_fixed/<algo>/<task>/seed<N>/counters.json
    <output-root>/runs/rma_fixed/<algo>/<task>/seed<N>/prefetch_metrics.json

and writes nothing else that belongs to the formal run (no config.json,
status.json or trained.json).  When the scheduler starts the formal job with
the DEV selection receipt, rma.train() finds phase one complete and goes
directly to phase two, exactly as if the two phases had run one after the
other.  This is a recorded deviation from the frozen procedure (document 03,
section 4 step 1, and EXPERIMENT_LOG.md).

    python -B tools/prefetch_rma_phase1.py --code-root FROZEN --output-root OUT \
        --algo rma_fixed_pert --task hopper --seed 0

--code-root is the frozen checkout whose rma.py trains and whose committed
recipe lists the DEV candidates.  Before training, the tool proves that phase
one is the same for every DEV candidate (and for the selected one, once a
selection receipt exists); otherwise it refuses to run.
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import sys
import time
from types import SimpleNamespace

PHASE1_STEPS = 1_500_000
SELECTION_KEYS = ("adapter_lr", "history_length")
RUNTIME_KEYS = ("device", "stop_after", "code_sha")
SHORT = {}  # test hook: a smaller phase one for the unit tests only


def sha_file(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def phase1_view(cfg):
    """The configuration as phase one sees it: nothing of the selection or of the run."""
    return {key: value for key, value in cfg.items()
            if key not in SELECTION_KEYS and key not in RUNTIME_KEYS}


def build(code_root, algo, selection=None):
    """The training configuration of phase one, proven independent of the DEV candidates."""
    sys.path.insert(0, str(code_root))
    from mujoco_baselines.run import sr

    recipe = sr.read_json(code_root / sr.RMA_FIXED_RECIPE)
    views = set()
    for lr in recipe["candidates"]["adapter_lr"]:
        for length in recipe["candidates"]["history_length"]:
            overrides = dict(recipe["fixed"], adapter_lr=lr, history_length=length)
            if algo == "rma_fixed_pert":
                overrides.update(sr.RMA_FIXED_PERT)
            views.add(json.dumps(phase1_view(sr.configuration(algo, overrides)), sort_keys=True))
    if len(views) != 1:
        raise ValueError(f"phase one of {algo} depends on a DEV candidate: {len(views)} variants")
    chosen = dict(recipe["fixed"], adapter_lr=recipe["candidates"]["adapter_lr"][0],
                  history_length=recipe["candidates"]["history_length"][0])
    if algo == "rma_fixed_pert":
        chosen.update(sr.RMA_FIXED_PERT)
    cfg = sr.configuration(algo, chosen)
    if (cfg["phase1_steps"] != PHASE1_STEPS or cfg["budget"] != 2 * PHASE1_STEPS
            or cfg.get("context_norm") is not True):
        raise ValueError("the committed recipe is not the two-phase repaired RMA this tool expects")
    if selection is not None:  # the real overrides of the formal run must give the same phase one
        formal = sr._rma_fixed_overrides(
            SimpleNamespace(algo=algo, selection_file=Path(selection)), recipe)
        if phase1_view(sr.configuration(algo, formal)) != phase1_view(cfg):
            raise ValueError("phase one differs from the one the selected formal run would train")
    return cfg, sr, recipe


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--code-root", type=Path, required=True)
    parser.add_argument("--output-root", type=Path, required=True)
    parser.add_argument("--algo", choices=("rma_fixed", "rma_fixed_pert"), required=True)
    parser.add_argument("--task", choices=("hopper", "halfcheetah", "walker2d"), required=True)
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--selection", type=Path, help="a DEV selection receipt, when it exists")
    args = parser.parse_args(argv)
    try:
        return run(args)
    except (OSError, ValueError, KeyError) as error:
        print(f"[prefetch] {error}", file=sys.stderr)
        return 1


def run(args):
    cfg, sr, _ = build(args.code_root.resolve(), args.algo,
                       args.selection if args.selection and args.selection.is_file() else None)
    import torch
    from mujoco_baselines.algos import rma

    torch.set_num_threads(1)
    if os_threads() != "1":
        raise ValueError("run with OMP_NUM_THREADS=1: one thread per job")
    job = args.output_root.resolve() / "runs" / sr.RMA_FIXED_PROTOCOL / args.algo / args.task / f"seed{args.seed}"
    if (job / "config.json").exists() or (job / "trained.json").exists():
        raise ValueError(f"{job} already belongs to a formal run")
    cfg = dict(cfg, **SHORT, device="cpu")
    cfg["stop_after"] = cfg["phase1_steps"]
    commit = sr.git_rev("HEAD")
    job.mkdir(parents=True, exist_ok=True)
    started = time.monotonic()
    # The formal run takes the same lock without waiting: it can never start in
    # this folder while phase one is being written here.
    with sr.locked(job / ".job.lock", wait=False):
        rma.train(str(job), args.task, args.seed, cfg)
        counters = sr.read_json(job / "counters.json")
        expert = job / "ckpt" / "expert.pt"
        stray = [name for name in ("config.json", "status.json", "trained.json") if (job / name).exists()]
        if (stray or not expert.is_file() or counters.get("phase1_steps") != cfg["phase1_steps"]
                or counters.get("real_transitions") != cfg["phase1_steps"]):
            raise ValueError(f"phase one did not end as expected: counters {counters}, stray {stray}")
        receipt = dict(
            algo=args.algo, task=args.task, seed=args.seed, protocol=sr.RMA_FIXED_PROTOCOL,
            phase1_steps=counters["phase1_steps"], stop_after=cfg["stop_after"],
            wall_s=time.monotonic() - started, expert=str(expert), expert_sha256=sha_file(expert),
            phase1_config=phase1_view(cfg), device="cpu", threads=torch.get_num_threads(),
            code_commit=commit, selection=str(args.selection) if args.selection else None,
            started_note="phase one run before the DEV selection; add wall_s to the formal "
                         "job's train_wall_s for the compute table",
            finished_at=time.strftime("%Y-%m-%dT%H:%M:%S"))
    tmp = job / "prefetch_metrics.json.tmp"
    tmp.write_text(json.dumps(receipt, indent=2, sort_keys=True) + "\n")
    tmp.replace(job / "prefetch_metrics.json")
    print(f"[prefetch] {args.algo} {args.task} seed{args.seed}: phase one complete in "
          f"{receipt['wall_s'] / 3600:.2f} h, expert {receipt['expert_sha256'][:16]}", flush=True)
    return 0


def os_threads():
    import os
    return os.environ.get("OMP_NUM_THREADS")


if __name__ == "__main__":
    raise SystemExit(main())
