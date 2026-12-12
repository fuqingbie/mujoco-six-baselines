import glob, json, os, sys
import pandas as pd
root = sys.argv[1]
rows = []
for f in glob.glob(f"{root}/runs/sr_dev/*/*/*/seed*/episodes.*.parquet"):
    parts = f.split("/")
    algo, h, task, seed = parts[-5], parts[-4], parts[-3], parts[-2]
    mode = os.path.basename(f).split(".")[1]
    df = pd.read_parquet(f, columns=["condition_id", "return", "terminated", "is_nominal"])
    df = df[~df["is_nominal"]] if "is_nominal" in df else df
    cell = df.groupby("condition_id")["return"].mean()
    term = df["terminated"].mean()
    cfg = json.load(open(os.path.join(os.path.dirname(f), "config.json")))
    cfg = cfg.get("cfg", cfg)
    rows.append(dict(algo=algo, hash=h, task=task, seed=int(seed[4:]), mode=mode,
                     mean=cell.mean(), worst=cell.nsmallest(max(1, round(len(cell) * 0.1))).mean(),
                     term=term, n=len(df), cells=len(cell),
                     pert=cfg.get("action_pert"), bmin=cfg.get("beta_min"), lp=cfg.get("lambda_probe"),
                     p1=cfg.get("p_beta_one"), gtp=cfg.get("gate_train_probability", 0.0),
                     hl=cfg.get("history_length"), bs=cfg.get("batch_size"), alr=cfg.get("adapter_lr")))
out = pd.DataFrame(rows)
out.to_csv("/tmp/rsa_analysis/dev_runs.csv", index=False)
pd.set_option("display.width", 250); pd.set_option("display.max_rows", 500)
print(out.groupby(["algo", "hash", "mode", "task"])[["mean"]].mean().unstack("task").round(0))
print(out[["n", "cells"]].drop_duplicates())
