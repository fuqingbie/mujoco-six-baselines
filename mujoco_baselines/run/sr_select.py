"""Select SR-RMA and RMA-tuned settings from the complete DEV sweep."""
from __future__ import annotations

import argparse
from itertools import product
import json
import math
from pathlib import Path

import numpy as np
import pandas as pd

from .. import constants as C
from .. import config as CF
from .sr import TAG, atomic_json, config_digest, configuration, git_rev, read_json

GATED = ("sr_strict", "sr_full")


def dev_matrix():
    sr = [dict(beta_min=beta, lambda_probe=probe)
          for beta, probe in product((0.25, 0.5), (0.0, 0.1))]
    tuned = [dict(batch_size=batch, adapter_lr=lr, history_length=history)
             for batch, lr, history in product((32, 256), (3e-4, 1e-3), (30, 50))]
    return {"rma_tuned": tuned, "sr_strict": sr, "sr_full": sr}


def read_dev(root):
    with (root / "reports" / "sr_rma" / "sr_dev.jsonl").open() as handle:
        entries = [json.loads(line) for line in handle if line.strip()]
    out = {}
    for item in entries:
        if (item["protocol"] != "sr_dev" or item["state"] != "DONE"
                or item["eval_grid"] != "dev" or item["real_transitions"] != C.BUDGET_SHARED):
            raise ValueError("invalid DEV manifest entry")
        key = tuple(item[k] for k in ("algo", "config_hash", "task", "train_seed", "eval_mode"))
        if key in out:
            raise ValueError(f"duplicate DEV entry: {key}")
        out[key] = item
    return out


def score(root, manifest, algo, overrides, mode="gated"):
    sha = config_digest(configuration(algo, overrides))
    result = {}
    for task in C.TASKS:
        seed_stats = []
        for seed in (100, 101):
            item = manifest[(algo, sha, task, seed, mode)]
            path = root / item["episodes_file"]
            data = pd.read_parquet(path)
            expected_keys = {(i, s) for i in range(1000, 1016) for s in C.DEV_RESET_SEEDS}
            keys = set(zip(data["condition_id"], data["eval_seed"]))
            if (len(data) != len(expected_keys) or keys != expected_keys
                    or not np.isfinite(data["return"].to_numpy()).all()
                    or data["is_nominal"].any()
                    or any(not data[key].eq(item[key]).all() for key in
                           ("task", "algo", "train_seed", "eval_mode", "config_hash",
                            "checkpoint_sha256"))):
                raise ValueError(f"invalid DEV episodes in {path}")
            grid = data.groupby("condition_id")["return"].mean().sort_values()
            seed_stats.append((float(grid.mean()), float(grid.iloc[:math.ceil(.1 * len(grid))].mean())))
        result[task] = dict(zip(("mean", "worst10"), np.mean(seed_stats, axis=0).tolist()))
    return result


def choose(root, manifest, reference, retry_round=0):
    if set(reference) != set(C.TASKS) or any(
            not math.isfinite(reference[t]) or reference[t] <= 0 for t in C.TASKS):
        raise ValueError("reference must contain a positive original RMA DEV mean for each task")
    details = {}
    base_commits = {item["commit"] for key, item in manifest.items() if key[-1] == "gated"}
    if len(base_commits) != 1:
        raise ValueError("DEV sweep must come from one commit")
    for algo, configs in dev_matrix().items():
        candidates = []
        for cfg in configs:
            stats = score(root, manifest, algo, cfg)
            normalized = float(np.mean([stats[t]["mean"] / reference[t] for t in C.TASKS]))
            tail = float(np.mean([stats[t]["worst10"] / reference[t] for t in C.TASKS]))
            candidates.append(dict(overrides=cfg, score=normalized, worst10=tail, tasks=stats))
        best_score = max(item["score"] for item in candidates)
        eligible = [item for item in candidates
                    if best_score - item["score"] <= .01 * abs(best_score)]
        best = max(eligible, key=lambda item: (item["worst10"], item["score"]))
        details[algo] = dict(winner=best, candidates=candidates)
    for round_number in range(1, retry_round + 1):
        previous = {algo: result["winner"]["overrides"] for algo, result in details.items()}
        assessment = assess_g2(root, manifest, dict(selected=previous, details=details))
        if assessment["state"] != "FAIL":
            raise ValueError(f"retry {round_number} requires a completed failing G2 check")
        changes = (dict(p_beta_one=.25, gate_train_probability=.5) if round_number == 1
                   else dict(lambda_probe=.3, history_length=30))
        for algo in GATED:
            cfg = {**previous[algo], **changes}
            stats = score(root, manifest, algo, cfg)
            normalized = float(np.mean([stats[t]["mean"] / reference[t] for t in C.TASKS]))
            tail = float(np.mean([stats[t]["worst10"] / reference[t] for t in C.TASKS]))
            candidate = dict(overrides=cfg, score=normalized, worst10=tail, tasks=stats)
            details[algo]["winner"] = candidate
            details[algo]["candidates"].append(candidate)
    selected = {algo: result["winner"]["overrides"] for algo, result in details.items()}
    # The first two ablations share the strict winner's encoder settings.
    strict = selected["sr_strict"]
    selected["sr_c"] = {key: strict[key] for key in ("history_length",) if key in strict}
    selected["sr_ca"] = dict(selected["sr_c"], lambda_probe=strict["lambda_probe"])
    return dict(selected=selected, details=details, dev_commit=base_commits.pop())


def assess_g2(root, manifest, selection):
    selected = selection["selected"]
    details = selection["details"]
    tuned = details["rma_tuned"]["winner"]["tasks"]
    improvements = {}
    for algo in GATED:
        tasks = details[algo]["winner"]["tasks"]
        gains = {t: {"delta": tasks[t]["mean"] - tuned[t]["mean"],
                     "relative": (tasks[t]["mean"] - tuned[t]["mean"])
                     / max(abs(tuned[t]["mean"]), 1e-9)} for t in C.TASKS}
        relative_mean = float(np.mean([item["relative"] for item in gains.values()]))
        improvements[algo] = dict(tasks=gains, mean_relative=relative_mean,
                                  pass_all=all(x["delta"] > 0 for x in gains.values())
                                  and relative_mean >= .05)
    full_cfg = selected["sr_full"]
    sha = config_digest(configuration("sr_full", full_cfg))
    expected_keys = [("sr_full", sha, task, seed, mode) for task in C.TASKS
                     for seed in (100, 101) for mode in ("beta1", "betamin")]
    if any(key not in manifest for key in expected_keys):
        return dict(state="WAITING_FOR_CONTROLS", pass_baseline=improvements, g2_pass=False)
    for key in expected_keys:
        item = manifest[key]
        original = manifest[(*key[:-1], "gated")]
        if (item["checkpoint_sha256"] != original["checkpoint_sha256"]
                or item["commit"] != original["commit"]):
            raise ValueError(f"fixed and gated scores must use the same checkpoint: {key}")
    gated = details["sr_full"]["winner"]["tasks"]
    b1, bmin = (score(root, manifest, "sr_full", full_cfg, mode) for mode in ("beta1", "betamin"))
    controls = {task: dict(gated=gated[task]["mean"], beta1=b1[task]["mean"],
                           betamin=bmin[task]["mean"]) for task in C.TASKS}
    gate_wins = sum(row["gated"] >= max(row["beta1"], row["betamin"])
                    for row in controls.values())
    passed = any(result["pass_all"] for result in improvements.values()) and gate_wins >= 2
    return dict(state="PASS" if passed else "FAIL", pass_baseline=improvements,
                controls=controls, gate_wins=gate_wins, g2_pass=passed)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-root", type=Path, required=True)
    parser.add_argument("--reference", type=Path, required=True)
    parser.add_argument("--selection", type=Path, required=True)
    parser.add_argument("--g1-receipt", type=Path)
    parser.add_argument("--retry-round", type=int, choices=(0, 1, 2), default=0)
    parser.add_argument("--gate", type=Path)
    parser.add_argument("--frozen-commit")
    args = parser.parse_args()
    manifest = read_dev(args.output_root)
    selection = choose(args.output_root, manifest, read_json(args.reference), args.retry_round)
    g2 = assess_g2(args.output_root, manifest, selection)
    selection["g2"] = g2
    args.selection.parent.mkdir(parents=True, exist_ok=True)
    atomic_json(args.selection, selection)
    print(f'G2 {g2["state"]}: {args.selection}', flush=True)
    if args.gate is not None:
        if (not g2["g2_pass"] or args.g1_receipt is None
                or read_json(args.g1_receipt).get("g1_pass") is not True):
            parser.error("both G1 and G2 must pass before producing the formal receipt")
        head = git_rev("HEAD")
        if args.frozen_commit != head or getattr(CF, "SR_RMA_SELECTED", None) != selection["selected"]:
            parser.error("commit SR_RMA_SELECTED in config.py and supply its current commit SHA")
        args.gate.parent.mkdir(parents=True, exist_ok=True)
        atomic_json(args.gate, dict(gate=TAG, g1_pass=True, g2_pass=True, commit=head,
                                    selected=selection["selected"], dev_commit=selection["dev_commit"]))


if __name__ == "__main__":
    main()
