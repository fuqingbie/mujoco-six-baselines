#!/usr/bin/env python3
"""Restore drill: prove that what the backup holds can be used, in an isolated directory.

    python -B tools/restore_drill.py --backup-root DIR --source OUT --code-root FROZEN --out DIR \\
        --job ALGO/TASK/SEED [--steps 1000] [--gpu N] [--final]

Nothing here touches the formal output root: the files come from the backup copy and every
training or evaluation runs under --out with the frozen program of --code-root.

Resume state (the default).  The newest generation of the key under the backup is the input.
  load    the state is read with torch: its keys, its transition count, the pointer of the
          replay buffer, the finiteness of the weights, and every random-number generator
  resume  the formal training command starts twice from that state in the isolated directory
          and is ended once --steps steps are logged (a formal run accepts no shortened
          budget); the two resumed runs must log the same numbers.  A resumed job starts a new
          episode at the checkpoint, so its trajectory is not that of the uninterrupted job:
          the drill shows that the restore is complete and repeatable, not that it repeats the
          live job step for step.
Formal endpoint (--final).  The sealed weight of the key is loaded by the frozen evaluation
program and evaluated on the DEV grid under --out; its receipt must count the episodes of
that grid.
The record is written to --out/restore_drill.json.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import random
import shutil
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import handoff_gpu as H  # noqa: E402

STATE_KEYS = {"signature", "counters", "training", "replay", "rng", "env_rng", "action_rng",
              "episode_rng", "replay_rng", "partial_episode", "gate_episode_rng",
              "online_gate_calib", "online_gate_calibrated_at", "last_return", "last_length", "elapsed"}
TRAINING_KEYS = ("episode_return", "episode_length", "beta", "gain_on", "alpha", "online_gate",
                 "q_loss", "actor_loss", "L_dyn", "L_cons", "L_probe")


def sha256_file(path):
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def key_of(args):
    """(protocol, algorithm, task, seed) of the job named on the command line."""
    algo, task, seed = args.job.split("/")
    seed = int(seed)
    return H.ROUND_PROTOCOL.get(algo, H.ARM_OF[algo].sources[0][1]), algo, task, seed


def newest_generation(backup, protocol, algo, task, seed):
    folder = Path(backup) / "resume" / "runs" / protocol / algo / task / f"seed{seed}" / "ckpt"
    held = sorted(folder.glob("train_state-*.pt"), key=lambda path: int(path.stem.rsplit("-", 1)[1]))
    return (held[-1], int(held[-1].stem.rsplit("-", 1)[1]), len(held)) if held else (None, None, 0)


def tensors(state):
    for value in state.values():
        if hasattr(value, "state_dict"):
            yield from value.state_dict().values()
        elif hasattr(value, "shape"):
            yield value
        elif isinstance(value, dict):
            yield from tensors(value)


def finite(value):
    """Whether a tensor or an array of the training state holds finite numbers only."""
    import numpy as np
    import torch
    if hasattr(value, "is_floating_point"):
        return bool(torch.isfinite(value).all().item()) if value.is_floating_point() else True
    if isinstance(value, np.ndarray) and np.issubdtype(value.dtype, np.floating):
        return bool(np.isfinite(value).all())
    return True


def load_check(path, step, device):
    """Read a resume state the way the training program does and report what is missing."""
    import numpy as np
    import torch
    payload = torch.load(path, map_location="cpu", weights_only=False)
    problems = []
    if missing := STATE_KEYS - payload.keys():
        problems.append(f"keys missing from the state: {sorted(missing)}")
    counters = payload.get("counters") or {}
    if counters.get("real_transitions") != step:
        problems.append(f"the state counts {counters.get('real_transitions')} transitions, its name says {step}")
    if (payload.get("replay") or {}).get("ptr") != step:
        problems.append("the pointer of the replay buffer is not the transition count")
    weights = list(tensors(payload.get("training") or {}))
    if not weights or not all(finite(weight) for weight in weights):
        problems.append("a weight of the training state is not finite")
    rng = payload.get("rng") or {}
    try:
        torch.set_rng_state(rng["torch"].cpu() if hasattr(rng["torch"], "cpu") else rng["torch"])
        np.random.set_state(tuple(rng["np"]))
        random.setstate(tuple(rng["py"]))
        streams = [payload[name] for name in ("action_rng", "episode_rng", "replay_rng", "gate_episode_rng")]
        streams += list(payload["env_rng"].values())
        for stream in streams:
            np.random.PCG64().state = stream          # every stream must be a valid PCG64 state
    except (KeyError, TypeError, ValueError) as error:
        problems.append(f"a random-number generator cannot be restored: {error!r}")
    cuda = rng.get("torch_cuda") or []
    if device == "cuda" and not cuda:
        problems.append("no CUDA random-number state in a state saved on the GPU")
    return dict(
        bytes=Path(path).stat().st_size, sha256=sha256_file(path), transitions=counters.get("real_transitions"),
        episodes=counters.get("episodes"), partial_episode=payload.get("partial_episode"),
        replay_pointer=(payload.get("replay") or {}).get("ptr"),
        replay_episodes=len(episode_ends) if (episode_ends := (payload.get("replay") or {}).get("episode_ends")) is not None else None,
        weights=len(weights), weight_entries=len(payload.get("training") or {}),
        generators=sorted(rng) + ["action_rng", "episode_rng", "replay_rng", "gate_episode_rng", "env_rng"],
        cuda_generator_states=len(cuda), gate_calibrated_at=payload.get("online_gate_calibrated_at"),
        elapsed_s=payload.get("elapsed"), problems=problems)


def environment(args, device):
    env = dict(os.environ, OMP_NUM_THREADS="1", MKL_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1", OMP_DYNAMIC="FALSE",
               MKL_DYNAMIC="FALSE", MUJOCO_GL="disable", PYTHONDONTWRITEBYTECODE="1", PYTHONUNBUFFERED="1",
               CUDA_MPS_PIPE_DIRECTORY="/tmp/mjb-no-mps")
    env["CUDA_VISIBLE_DEVICES"] = str(args.gpu) if device == "cuda" else ""
    return env


def resume_once(args, out, protocol, algo, task, seed, step, device, mode):
    """Continue the training program from ``step`` in ``out`` until --steps steps are logged.

    A formal run accepts no shortened budget, so this starts the very command of the formal
    training stage (the program resumes by itself from the resume state it finds) and ends
    the process once the wanted number of steps is in the training log.
    """
    job = H.job_folder(out, protocol, algo, task, seed)
    (job / "ckpt").mkdir(parents=True)
    shutil.copy2(args.state, job / "ckpt" / "train_state.pt")
    config = Path(args.backup_root) / "results" / "runs" / protocol / algo / task / f"seed{seed}" / "config.json"
    shutil.copy2(config, job / "config.json")
    command = [args.python, "-B", "-m", "mujoco_baselines.run.job", protocol, algo, task, str(seed),
               "--grid", "test", "--device", device, "--eval-mode", H.ARM_OF[algo].modes(protocol)[0],
               "--train-only", "--snapshot-every", "500000", "--output-root", str(out)]
    log, deadline, rows = out / f"resume_{mode}.log", time.time() + args.timeout, []
    with log.open("w") as handle:
        process = subprocess.Popen(command, cwd=args.code_root, env=environment(args, device),
                                   stdout=handle, stderr=subprocess.STDOUT, start_new_session=True)
        try:
            while time.time() < deadline:
                time.sleep(5)
                rows = [row for row in H.progress_rows(job / "progress.jsonl", tail=args.steps // 100 + 5)
                        if step < row["step"] <= step + args.steps]
                if rows and rows[-1]["step"] >= step + args.steps:
                    break
                if process.poll() is not None:
                    break
        finally:
            if process.poll() is None:
                process.terminate()
                try:
                    process.wait(20)
                except subprocess.TimeoutExpired:
                    process.kill()
                    process.wait()
    code = process.returncode
    rows = {row["step"]: row for row in rows}
    status = H.read_json(job / "status.json") or {}
    return dict(exit_code=code, reached=max(rows) if rows else None, rows=len(rows),
                first_step=min(rows) if rows else None, last_step=max(rows) if rows else None,
                status=status.get("state"), resumed_from=(job / "ckpt" / "train_state.pt").is_file()), rows, job


def rows_differ(left, right):
    """The logged numbers on which two runs disagree."""
    found = []
    for step in sorted(set(left) & set(right)):
        for name in TRAINING_KEYS:
            if name in left[step] and left[step].get(name) != right[step].get(name):
                found.append(f"step {step} {name}: {left[step].get(name)!r} and {right[step].get(name)!r}")
    return found


def resume_drill(args, protocol, algo, task, seed):
    device = H.ROUND_DEVICE[algo]
    state, step, generations = newest_generation(args.backup_root, protocol, algo, task, seed)
    if state is None:
        return dict(job=args.job, error="the backup holds no resume state of this key")
    record = dict(job=args.job, protocol=protocol, device=device, generations_in_backup=generations,
                  generation=state.name, resumable_to_step=step,
                  live_logged_step=live_step(args.source, protocol, algo, task, seed),
                  load=load_check(state, step, device))
    record["live_state_equal_to_backup"] = (
        sha256_file(H.job_folder(args.source, protocol, algo, task, seed) / "ckpt" / "train_state.pt")
        == record["load"]["sha256"]
        if (H.job_folder(args.source, protocol, algo, task, seed) / "ckpt" / "train_state.pt").is_file() else None)
    runs = []
    for mode in ("a", "b"):
        out = Path(args.out) / f"resume_{mode}"
        runs.append(resume_once(args, out, protocol, algo, task, seed, step, device, mode)[:2])
    record["resumed"] = [summary for summary, _ in runs]
    record["two_resumed_runs_disagree_on"] = rows_differ(runs[0][1], runs[1][1])[:20]
    record["ok"] = [not record["load"]["problems"],
                    all(run["reached"] == step + args.steps for run, _ in runs),
                    not record["two_resumed_runs_disagree_on"]]
    record["ok"] = all(record["ok"])
    return record


def live_step(source, protocol, algo, task, seed):
    rows = H.progress_rows(H.job_folder(source, protocol, algo, task, seed) / "progress.jsonl")
    return rows[-1]["step"] if rows else None


def final_drill(args, protocol, algo, task, seed):
    """Evaluate the sealed weight of the key on the DEV grid under --out."""
    sealed = Path(args.backup_root) / "sealed" / "runs" / protocol / algo / task / f"seed{seed}"
    weight, receipt_path = sealed / "ckpt" / "final.pt", sealed / "trained.json"
    receipt = H.read_json(receipt_path)
    if receipt is None or not weight.is_file():
        return dict(job=args.job, error="the backup holds no sealed endpoint of this key")
    out = Path(args.out) / "final"
    job = H.job_folder(out, protocol, algo, task, seed)
    (job / "ckpt" / "snapshots").mkdir(parents=True)
    for path in [receipt_path, weight, sealed / "config.json"] + sorted((sealed / "ckpt" / "snapshots").glob("*.pt")):
        shutil.copy2(path, job / path.relative_to(sealed))
    mode = H.ARM_OF[algo].modes(protocol)[0]
    command = [args.python, "-B", "-m", "mujoco_baselines.run.job", protocol, algo, task, str(seed),
               "--grid", "dev", "--device", "cpu", "--eval-mode", mode, "--eval-only", "--output-root", str(out)]
    with (out / "eval.log").open("w") as handle:
        code = subprocess.run(command, cwd=args.code_root, env=environment(args, "cpu"),
                              stdout=handle, stderr=subprocess.STDOUT).returncode
    done = H.read_json(job / f"evaluation.{mode}.json") or {}
    problems = []
    if sha256_file(weight) != (receipt or {}).get("checkpoint_sha256"):
        problems.append("the sealed weight is not the checkpoint of the training receipt")
    if code or done.get("state") != "DONE":
        problems.append(f"the evaluation did not complete (exit {code}, state {done.get('state')})")
    if done.get("n_eval_episodes", 0) % 10 or not done.get("n_eval_episodes"):
        problems.append("the receipt does not count a whole number of ten-episode cells")
    return dict(job=args.job, kind="formal endpoint", checkpoint_sha256=receipt.get("checkpoint_sha256"),
                real_transitions=receipt.get("real_transitions"), eval_mode=mode, exit_code=code,
                dev_episodes=done.get("n_eval_episodes"), dev_cells=done.get("n_eval_episodes", 0) // 10,
                problems=problems, ok=not problems)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--backup-root", required=True)
    parser.add_argument("--source", default="/root/sr-attribution/results")
    parser.add_argument("--code-root", required=True, help="the frozen checkout the training program runs from")
    parser.add_argument("--out", required=True)
    parser.add_argument("--job", required=True, help="ALGO/TASK/SEED")
    parser.add_argument("--steps", type=int, default=1000)
    parser.add_argument("--timeout", type=int, default=900, help="seconds a resumed run may take for --steps steps")
    parser.add_argument("--gpu", type=int, default=3, help="the GPU a CUDA drill runs on")
    parser.add_argument("--final", action="store_true", help="drill the sealed endpoint instead of a resume state")
    parser.add_argument("--python", default=sys.executable)
    args = parser.parse_args()
    args.state = None
    Path(args.out).mkdir(parents=True, exist_ok=True)
    protocol, algo, task, seed = key_of(args)
    if not args.final:
        args.state = newest_generation(args.backup_root, protocol, algo, task, seed)[0]
    started = time.time()
    if args.final:
        record = final_drill(args, protocol, algo, task, seed)
    else:
        record = resume_drill(args, protocol, algo, task, seed)
    record.update(time=time.strftime("%Y-%m-%dT%H:%M:%S%z"), seconds=round(time.time() - started, 1),
                  code_root_head=H.git("rev-parse", "HEAD", cwd=args.code_root), steps=args.steps)
    (Path(args.out) / "restore_drill.json").write_text(json.dumps(record, indent=1, default=str) + "\n")
    print(json.dumps(record, indent=1, default=str))
    return 0 if record.get("ok") else 1


if __name__ == "__main__":
    raise SystemExit(main())
