import pandas as pd, numpy as np
pd.set_option("display.width", 220)
NOM = {"hopper": 3.6651914291880923, "walker2d": 3.6651914291880923, "halfcheetah": 6.25020920502092}
for task in ("hopper", "halfcheetah", "walker2d"):
    sr = pd.read_parquet(f"/root/mjbexp-sr-rma-fixed-results/episodes/sr_fixed_final/sr_full/{task}/episodes.parquet")
    rma = pd.read_parquet(f"/root/sr-rma-fast-handoff/original-rma-episodes/shared/rma/{task}/episodes.parquet")
    def cells(df):
        g = df[~df.is_nominal].groupby(["condition_id", "mass_kg", "friction_multiplier", "is_ood"])
        return g.agg(ret=("return", "mean"), term=("terminated", "mean"), length=("length", "mean")).reset_index()
    a, b = cells(sr), cells(rma)
    m = a.merge(b, on=["condition_id", "mass_kg", "friction_multiplier", "is_ood"], suffixes=("_sr", "_rma"))
    m["mm"] = m.mass_kg / NOM[task]
    m["mass_bin"] = pd.cut(m.mm, [0, 0.7, 0.9, 1.1, 1.4, 3])
    m["fric_bin"] = pd.cut(m.friction_multiplier, [0, 0.7, 0.9, 1.1, 1.5, 4])
    print(f"\n### {task}: cells={len(m)} in-range cells={int((~m.is_ood).sum())}  term-rate SR {a.term.mean():.2f} vs RMA {b.term.mean():.2f}")
    print("delta by mass multiplier bin:", m.groupby("mass_bin", observed=True).apply(lambda d: f"{(d.ret_sr-d.ret_rma).mean():+.0f} (n={len(d)}, RMA {d.ret_rma.mean():.0f})").to_dict())
    print("delta by friction bin:", m.groupby("fric_bin", observed=True).apply(lambda d: f"{(d.ret_sr-d.ret_rma).mean():+.0f} (n={len(d)}, RMA {d.ret_rma.mean():.0f})").to_dict())
    print(f"cells where SR < RMA: {int((m.ret_sr < m.ret_rma).sum())}/{len(m)};  in-range delta {(m.ret_sr-m.ret_rma)[~m.is_ood].mean():+.0f}")
