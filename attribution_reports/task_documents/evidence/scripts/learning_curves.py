"""Training-return comparison at equal env steps: original RMA phase-1 (local snapshot logs) vs SR-RMA Full formal (beta=1, no gain episodes)."""
import json, glob
import numpy as np
bins = [(100_000, 200_000), (300_000, 400_000), (500_000, 600_000), (700_000, 800_000), (1_400_000, 1_500_000), (2_900_000, 3_000_000)]
def rma_eps(task):
    out = {}
    for s in range(5):
        eps = []
        for l in open(f"/root/mjbexp/runs/shared/rma/{task}/seed{s}/progress.jsonl"):
            d = json.loads(l)
            if d.get("phase") == 1 and "episode" in d and d.get("episode_return") is not None and "loss" not in d:
                eps.append((d["step"], d["episode_return"]))
        out[s] = eps
    return out
def sr_eps(task, beta_one_only=True):
    out = {}
    for s in range(5):
        eps = []
        for l in open(f"/root/mjbexp-sr-rma-fixed-results/runs/sr_fixed_final/sr_full/{task}/seed{s}/train_episodes.jsonl"):
            d = json.loads(l)
            if beta_one_only and (d["gain_on"] or d["beta"] != 1.0 or d["online_gate"]):
                continue
            eps.append((d["step"], d["episode_return"]))
        out[s] = eps
    return out
for task in ("hopper", "halfcheetah", "walker2d"):
    R, S = rma_eps(task), sr_eps(task)
    line = []
    for lo, hi in bins:
        r = [np.mean([v for st, v in R[s] if lo <= st < hi]) for s in R if any(lo <= st < hi for st, _ in R[s])]
        q = [np.mean([v for st, v in S[s] if lo <= st < hi]) for s in S if any(lo <= st < hi for st, _ in S[s])]
        line.append(f"{lo//1000}-{hi//1000}k: RMA {np.mean(r) if r else float('nan'):7.0f} (n={len(r)}) | SR {np.mean(q) if q else float('nan'):7.0f} (n={len(q)})")
    print(task); [print("   ", x) for x in line]
