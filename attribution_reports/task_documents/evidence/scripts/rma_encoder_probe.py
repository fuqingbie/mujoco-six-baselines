"""Probe original-RMA phase-1 experts (local 800k-1M snapshots) for context-encoder collapse."""
import sys, glob, os
import numpy as np, torch
sys.path.insert(0, "/root/mjbexp-sr-rma-fixed-final")
from mujoco_baselines.algos.rma import ExpertPolicy
torch.set_num_threads(1)
rng = np.random.default_rng(0)
train_ctx = torch.tensor(np.stack(np.meshgrid(np.linspace(0.9, 1.1, 5), np.linspace(0.9, 1.1, 5)), -1).reshape(-1, 2), dtype=torch.float32)
wide_ctx = torch.tensor(np.stack(np.meshgrid(np.linspace(0.3, 2.2, 8), np.linspace(0.25, 3.7, 8)), -1).reshape(-1, 2), dtype=torch.float32)
for f in sorted(glob.glob("/root/mjbexp/runs/shared/rma/*/seed*/ckpt/phase1_state.pt")):
    task, seed = f.split("/")[-4], f.split("/")[-3]
    st = torch.load(f, map_location="cpu", weights_only=False)
    a_dim = st["act_dim"]
    pol = ExpertPolicy(st["obs_dim"], st["context_dim"], a_dim, -np.ones(a_dim), np.ones(a_dim))
    pol.load_state_dict(st["expert"]); pol.eval()
    buf = st["buffer"]; size = int(buf["size"])
    obs_all = buf["obs"] if isinstance(buf["obs"], np.ndarray) else buf["obs"].numpy()
    idx = rng.integers(0, size, 512)
    obs = torch.tensor(obs_all[idx], dtype=torch.float32)
    with torch.no_grad():
        z_tr = pol.encoder(train_ctx); z_w = pol.encoder(wide_ctx)
        alive = (z_w.abs().max(0).values > 1e-6).sum().item()
        # action sensitivity: same obs, contexts at train-range corners vs nominal
        def mean_act(ctx):
            m, _ = pol(obs, ctx.expand(len(obs), 2)); return torch.tanh(m)
        a_nom = mean_act(torch.tensor([[1.0, 1.0]]))
        d_ctx = max((mean_act(torch.tensor([[mm, fm]])) - a_nom).abs().mean().item()
                    for mm in (0.9, 1.1) for fm in (0.9, 1.1))
        d_wide = max((mean_act(torch.tensor([[mm, fm]])) - a_nom).abs().mean().item()
                     for mm in (0.3, 2.2) for fm in (0.25, 3.7))
        perm = obs[torch.randperm(len(obs))]
        m2, _ = pol(perm, torch.ones(len(obs), 2)); d_obs = (torch.tanh(m2) - a_nom).abs().mean().item()
    print(f"{task:12s} {seed}: step={st['step']:>8d} |z|train={z_tr.norm(dim=1).mean():.4f} "
          f"|z|wide={z_w.norm(dim=1).mean():.4f} z-std(train ctx)={z_tr.std(0).mean():.5f} "
          f"alive_dims={alive}/32 | mean|Δa| ctx-corner(train)={d_ctx:.4f} ctx-corner(wide)={d_wide:.4f} vs obs-shuffle={d_obs:.4f}")
