#!/usr/bin/env python3
"""Select the repaired RMA configuration on DEV and record the sensitivity gate (task 02, section 5).

    python -B tools/select_rma_fixed.py --dev-root DEV --out DIR

Selection: among the candidates of configs/sr_rma/rma_fixed_v1.json, the one
with the largest equal-weight mean over the three tasks of the DEV grid return
divided by that task's original RMA DEV reference.  Candidates within 1% of
the best are tied and the worst-10% DEV return breaks the tie.  The receipt
names the commit of this checkout: the formal rma_fixed runs require it to be
their own commit.

Sensitivity gate: for the DEV experts of the selected configuration, the mean
change of the deterministic action between the nominal context and the
corners of the training range, read through the expert's own context
convention.  At least 0.01 records "context pathway active"; anything less
records "no information in the context pathway under the narrow training
distribution".  Both outcomes proceed to the formal runs.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import numpy as np
import pandas as pd
import torch

from mujoco_baselines import constants as C
from mujoco_baselines import grids as G
from mujoco_baselines.run import sr
from mujoco_baselines.stats_attr import seed_metrics

GATE_THRESHOLD = 0.01
OBSERVATIONS = 512


def dev_rows(root):
    path = Path(root) / "reports" / "sr_rma" / "sr_dev.jsonl"
    if not path.is_file():
        return []
    with path.open() as handle:
        rows = [json.loads(line) for line in handle if line.strip()]
    return [row for row in rows if row.get("protocol") == "sr_dev"]


def candidate_scores(root, recipe):
    rows = dev_rows(root)
    commits = set()
    results = []
    for lr in recipe["candidates"]["adapter_lr"]:
        for length in recipe["candidates"]["history_length"]:
            overrides = dict(recipe["fixed"], adapter_lr=lr, history_length=length)
            digest = sr.config_digest(sr.configuration("rma_tuned", overrides))
            frames, missing = [], []
            for task in C.TASKS:
                for seed in recipe["selection"]["train_seeds"]:
                    hits = [row for row in rows if (
                        row.get("algo") == "rma_tuned" and row.get("task") == task
                        and str(row.get("train_seed")) == str(seed) and row.get("state") == "DONE"
                        and row.get("config_hash") == digest)]
                    if len(hits) != 1:
                        missing.append(f"{task} seed{seed}")
                        continue
                    commits.add(hits[0].get("commit"))
                    frames.append(pd.read_parquet(Path(root) / hits[0]["episodes_file"]))
            if missing:
                results.append(dict(overrides=overrides, config_hash=digest, state="INCOMPLETE",
                                    missing=missing))
                continue
            data = pd.concat(frames, ignore_index=True)
            table = seed_metrics(data, eval_mode="gated").reset_index()
            full = table.groupby("task")["full"].mean()
            worst = table.groupby("task")["worst10"].mean()
            reference = recipe["selection"]["reference_values"]
            results.append(dict(
                overrides=overrides, config_hash=digest, state="DONE", commits=sorted(commits),
                tasks={task: dict(full=float(full[task]), worst10=float(worst[task])) for task in C.TASKS},
                normalized_mean=float(np.mean([full[task] / reference[task] for task in C.TASKS])),
                normalized_worst10=float(np.mean([worst[task] / reference[task] for task in C.TASKS]))))
    return results, sorted(commits)


def choose(results):
    done = [item for item in results if item["state"] == "DONE"]
    if len(done) != len(results):
        return None
    best = max(item["normalized_mean"] for item in results)
    tied = [item for item in done if best - item["normalized_mean"] <= 0.01 * abs(best)]
    return max(tied, key=lambda item: (item["normalized_worst10"], item["normalized_mean"]))


def nominal_observations(task, policy, normalizer, seed=0):
    """Observations visited by the expert on the nominal condition."""
    from mujoco_baselines.envs.perturbed import make_eval_env
    env = make_eval_env(task, (G.nominal_torso_mass(task), 1.0), 20000 + seed)
    obs, _ = env.reset()
    rows = []
    with torch.no_grad():
        for step in range(4 * OBSERVATIONS):
            x = torch.as_tensor(normalizer.normalize(obs[None]) if normalizer is not None else obs[None],
                                dtype=torch.float32)
            mean, _ = policy(x, torch.zeros(1, 2))
            action = (torch.tanh(mean) * policy.action_scale + policy.action_bias).numpy()[0]
            rows.append(np.asarray(obs, dtype=np.float32))
            obs, reward, terminated, truncated, _ = env.step(action)
            if terminated or truncated:
                obs, _ = env.reset()
            if len(rows) >= OBSERVATIONS:
                break
    env.close()
    return np.stack(rows)


def sensitivity(root, recipe, chosen):
    """Mean action change between the nominal context and the training-range corners."""
    from mujoco_baselines.algos import rma
    overrides = dict(recipe["fixed"], **{k: chosen["overrides"][k] for k in ("adapter_lr", "history_length")})
    digest = sr.config_digest(sr.configuration("rma_tuned", overrides))
    rows = []
    for task in C.TASKS:
        for seed in recipe["selection"]["train_seeds"]:
            directory = next((Path(root) / "runs" / "sr_dev" / "rma_tuned" / digest[:8] / task).glob(
                f"seed{seed}"))
            checkpoint = torch.load(directory / "ckpt" / "expert.pt", map_location="cpu", weights_only=False)
            policy = rma.ExpertPolicy(checkpoint["obs_dim"], checkpoint["context_dim"],
                                      checkpoint["act_dim"], checkpoint["action_low"], checkpoint["action_high"])
            policy.load_state_dict(checkpoint["state_dict"])
            policy.eval()
            normalizer = rma._obs_normalizer(checkpoint["obs_dim"], overrides, checkpoint)
            obs = torch.as_tensor(nominal_observations(task, policy, normalizer))
            normalized = rma._expert_context(torch.zeros(1, 2), overrides)
            with torch.no_grad():
                nominal, _ = policy(obs, normalized.expand(len(obs), -1))
                nominal = torch.tanh(nominal)
                change = max(
                    float((torch.tanh(policy(obs, rma._expert_context(torch.tensor([[m, f]]),
                                                                     overrides).expand(len(obs), -1))[0])
                           - nominal).abs().mean())
                    for m in (0.9, 1.1) for f in (0.9, 1.1))
            rows.append(dict(task=task, seed=seed, mean_action_change=change))
    mean_change = float(np.mean([row["mean_action_change"] for row in rows]))
    return dict(threshold=GATE_THRESHOLD, rows=rows, mean_action_change=mean_change,
                verdict=("context pathway active" if mean_change >= GATE_THRESHOLD
                         else "the context pathway carries no information under the narrow training range"),
                rule="A corner is (0.9 or 1.1, 0.9 or 1.1); the change is averaged over the four corners "
                     "and over 512 states visited on the nominal condition by the expert itself.")


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--dev-root", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--allow-partial", action="store_true",
                        help="write scores even when some DEV job is incomplete (no selection)")
    args = parser.parse_args(argv)
    torch.set_num_threads(1)
    recipe = sr.read_json(ROOT / sr.RMA_FIXED_RECIPE)
    results, commits = candidate_scores(args.dev_root, recipe)
    chosen = choose(results)
    report = dict(protocol=sr.RMA_FIXED_PROTOCOL, tag=sr.RMA_FIXED_TAG,
                  dev_root=str(args.dev_root.resolve()), candidates=results,
                  criterion=recipe["selection"]["criterion"])
    args.out.mkdir(parents=True, exist_ok=True)
    if chosen is None:
        if not args.allow_partial:
            print(json.dumps(report, indent=2))
            return 1
        (args.out / "rma_fixed_scores.json").write_text(json.dumps(report, indent=2) + "\n")
        return 1
    if len(commits) != 1:
        raise SystemExit(f"the DEV sweep must come from one commit, found {commits}")
    receipt = dict(report, commit=sr.git_rev("HEAD"), dev_commit=commits[0],
                   dev_seeds=recipe["selection"]["train_seeds"],
                   selected={name: chosen["overrides"][name] for name in recipe["candidates"]})
    sr.atomic_json(args.out / sr.RECIPE_SPECS[sr.RMA_FIXED_PROTOCOL]["selection"], receipt)
    gate = dict(sensitivity(args.dev_root, recipe, chosen), selected=receipt["selected"],
                config_hash=chosen["config_hash"])
    sr.atomic_json(args.out / "rma_fixed_gate.json", gate)
    print(json.dumps(dict(selected=receipt["selected"], normalized_mean=chosen["normalized_mean"],
                          verdict=gate["verdict"]), indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
