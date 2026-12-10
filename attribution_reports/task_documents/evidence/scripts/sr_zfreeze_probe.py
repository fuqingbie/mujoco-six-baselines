"""Does SR-RMA Full use its history representation?  Compare normal vs frozen-z (nominal mean z) on a test-grid subset."""
import sys, json
import numpy as np, torch
sys.path.insert(0, "/root/mjbexp-sr-rma-fixed-final")
from mujoco_baselines.algos import sr_rma
from mujoco_baselines.eval.evaluator import evaluate_condition
from mujoco_baselines import grids as G
torch.set_num_threads(1)
ROOT = "/root/mjbexp-sr-rma-fixed-results/runs/sr_fixed_final/sr_full"
SEEDS = list(range(20000, 20010))

class ZTap(torch.nn.Module):
    def __init__(self, enc):
        super().__init__(); self.enc = enc; self.fixed = None; self.log = []
    def forward(self, h):
        z = self.enc(h)
        if self.fixed is not None:
            return self.fixed.expand(len(h), -1)
        self.log.append(z.detach().cpu().numpy()); return z

def run(task, seed, stride):
    cfg = {"device": "cpu", "eval_mode": "betamin"}
    ad = sr_rma.load_eval_adapter(f"{ROOT}/{task}/seed{seed}", task, seed, cfg)
    tap = ZTap(ad.modules["encoder"]); ad.modules["encoder"] = tap
    conds = G.grid(task, with_nominal=True)
    nominal = conds[-1]; cells = conds[:-1][::stride]
    evaluate_condition(ad, task, nominal, SEEDS)
    z_nom = np.concatenate(tap.log[60:]).mean(0); tap.log.clear()
    res = {"normal": [], "frozen": []}; zc = []
    for c in cells:
        tap.fixed = None; tap.log.clear()
        r = evaluate_condition(ad, task, c, SEEDS)
        res["normal"].append(np.mean([e["return"] for e in r]))
        zc.append(np.concatenate(tap.log[60:]).mean(0) if len(tap.log) > 60 else np.full_like(z_nom, np.nan))
        tap.fixed = torch.tensor(z_nom, dtype=torch.float32)[None]
        r = evaluate_condition(ad, task, c, SEEDS)
        res["frozen"].append(np.mean([e["return"] for e in r]))
    zc = np.array(zc)
    between = np.nanmean(np.nanvar(zc, axis=0))
    n, f = np.array(res["normal"]), np.array(res["frozen"])
    print(json.dumps({"task": task, "seed": seed, "cells": len(cells), "normal": round(n.mean(), 1),
                      "frozen_z": round(f.mean(), 1), "delta": round((f - n).mean(), 1),
                      "cells_frozen_worse_by_>10%": int(((n - f) > 0.1 * np.abs(n)).sum()),
                      "between_condition_z_var": round(float(between), 5)}), flush=True)

if __name__ == "__main__":
    task, seed, stride = sys.argv[1], int(sys.argv[2]), int(sys.argv[3])
    run(task, seed, stride)
