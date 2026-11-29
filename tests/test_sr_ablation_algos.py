"""Ablation switches: prediction-gradient blocking, probe removal, fixed beta, gate."""
import json

import numpy as np
import pytest
import torch

from mujoco_baselines import config, grids
from mujoco_baselines.algos import sr_rma
from mujoco_baselines.algos.seq_replay import SeqReplay
from mujoco_baselines.common.running_norm import RunningNorm
from mujoco_baselines.eval.evaluator import evaluate_checkpoint

OBS_DIM, ACT_DIM, LOW, HIGH = 11, 3, np.full(3, -1.0), np.full(3, 1.0)


def make_cfg(**extra):
    cfg = dict(config.SR_RMA_BASE, budget=2_000, learning_starts=600, hidden=16,
               fwd_hidden=16, z_dim=4, batch_size=8, encoder_batch=8,
               num_quantiles=4, history_length=12, obs_norm=False, device="cpu")
    cfg.update(extra)
    return cfg


def make_training(**extra):
    torch.manual_seed(0)
    return sr_rma._Training(make_cfg(**extra), OBS_DIM, ACT_DIM, LOW, HIGH,
                            torch.device("cpu"))


def fill(replay, rows=48, seed=7):
    rng = np.random.default_rng(seed)
    context = rng.uniform(0.9, 1.1, 2)
    for _ in range(rows):
        obs = rng.normal(size=OBS_DIM).astype(np.float32)
        obs2 = obs + 0.1 * rng.normal(size=OBS_DIM).astype(np.float32)
        action = rng.uniform(-1, 1, ACT_DIM).astype(np.float32)
        replay.add(obs, obs2, action, 0.1, False, False, context, 0.5, False)
    return replay


def grad_norm(module):
    total = 0.0
    seen = False
    for parameter in module.parameters():
        if parameter.grad is None:
            continue
        seen = True
        total += float(parameter.grad.abs().sum())
    return total, seen


def test_nodyn_blocks_the_dyn_gradient_to_the_encoder():
    model = make_training(detach_pred_grad=True, lambda_cons=0.0, lambda_probe=0.0)
    replay = fill(SeqReplay(64, OBS_DIM, ACT_DIM))
    dyn, cons, probe = model.update_encoder(replay, np.random.default_rng(3), np.arange(8))
    assert dyn.item() > 0 and np.isfinite([dyn.item(), cons.item(), probe.item()]).all()
    total, seen = grad_norm(model.modules["encoder"])
    assert not seen or total == 0.0  # L_dyn no longer reaches the history encoder
    head_total, head_seen = grad_norm(model.modules["forward_head"])
    assert head_seen and head_total > 0  # the prediction head still trains itself


def test_full_dyn_gradient_still_reaches_the_encoder():
    model = make_training(lambda_cons=0.0, lambda_probe=0.0)
    replay = fill(SeqReplay(64, OBS_DIM, ACT_DIM))
    dyn, _, _ = model.update_encoder(replay, np.random.default_rng(3), np.arange(8))
    assert dyn.item() > 0
    total, seen = grad_norm(model.modules["encoder"])
    assert seen and total > 0  # default behaviour is unchanged


def test_detach_leaves_loss_values_identical():
    full = make_training(lambda_cons=0.0, lambda_probe=0.1)
    nodyn = make_training(detach_pred_grad=True, lambda_cons=0.0, lambda_probe=0.1)
    losses = []
    for model in (full, nodyn):
        replay = fill(SeqReplay(64, OBS_DIM, ACT_DIM))
        losses.append(model.update_encoder(replay, np.random.default_rng(5), np.arange(8)))
    (dyn_f, cons_f, probe_f), (dyn_n, cons_n, probe_n) = losses
    assert torch.equal(dyn_f, dyn_n) and torch.equal(cons_f, cons_n)
    assert torch.equal(probe_f, probe_n)  # probe keeps the plain z


def test_noprobe_skips_only_the_probe_branch():
    full = make_training(lambda_probe=0.1)
    noprobe = make_training(lambda_probe=0.0)
    before = {k: v.clone() for k, v in noprobe.modules["probe"].state_dict().items()}
    losses = []
    for model in (full, noprobe):
        replay = fill(SeqReplay(64, OBS_DIM, ACT_DIM))
        losses.append(model.update_encoder(replay, np.random.default_rng(9), np.arange(8)))
    (dyn_f, cons_f, probe_f), (dyn_n, cons_n, probe_n) = losses
    assert torch.equal(dyn_f, dyn_n) and torch.equal(cons_f, cons_n)  # prediction and consistency unchanged
    assert probe_n.item() == 0.0 and probe_f.item() > 0
    total, seen = grad_norm(noprobe.modules["probe"])
    assert not seen  # the probe branch carries no gradient at all
    after = noprobe.modules["probe"].state_dict()
    assert all(torch.equal(before[k], after[k]) for k in before)  # and never updates
    total, seen = grad_norm(full.modules["probe"])
    assert seen and total > 0  # the Full default still trains the probe


def test_critic_still_consumes_the_true_context():
    losses = []
    for context in (np.array([0.9, 0.9]), np.array([1.1, 1.1])):
        model = make_training(lambda_probe=0.0)
        replay = SeqReplay(64, OBS_DIM, ACT_DIM)
        fill(replay)
        replay.context[:] = context
        torch.manual_seed(11)
        losses.append(float(model.update_policy(replay, np.arange(8), 600)[0]))
    assert losses[0] != losses[1]  # mass/friction still enters the critics


def test_betamin_returns_fixed_beta_from_the_first_step():
    cfg = make_cfg(eval_mode="betamin", beta_min=0.25)
    modules = sr_rma._body(cfg, OBS_DIM, ACT_DIM, LOW, HIGH)
    norms = (RunningNorm(OBS_DIM), RunningNorm(OBS_DIM))
    adapter = sr_rma.SREvalAdapter({name: part for name, part in modules.items()}, cfg,
                                   OBS_DIM, ACT_DIM, torch.device("cpu"), *norms, None)
    adapter._resize(4)
    assert adapter.steps_in_ep[0] == 0  # before any step of the episode
    assert (adapter._betas(np.array([0, 3])) == 0.25).all()


@pytest.mark.parametrize("variant", ("sr_full_nodyn", "sr_full_noprobe"))
def test_variant_smoke_with_online_gate_and_resume(tmp_path, variant):
    seed = 13
    cfg = dict(config.SR_RMA_VARIANTS[variant], **make_cfg(
        action_pert=True, budget=2_500, learning_starts=600, beta_min=0.25,
        p_beta_one=0.25, gate_train_probability=1.0, gate_train_start=1_200,
        gate_train_calib_interval=400, gate_calib_samples=32,
        save_interval=800, log_freq=50,
        **({"detach_pred_grad": True} if variant == "sr_full_nodyn" else {"lambda_probe": 0.0})))
    sr_rma.train(tmp_path, "hopper", seed, dict(cfg, stop_after=1_337))
    assert json.loads((tmp_path / "counters.json").read_text())["real_transitions"] == 1_337
    sr_rma.train(tmp_path, "hopper", seed, cfg)  # crash-resume to the full budget
    assert json.loads((tmp_path / "counters.json").read_text())["real_transitions"] == 2_500
    assert (tmp_path / "ckpt" / "final.pt").is_file()

    progress = [json.loads(line) for line in (tmp_path / "progress.jsonl").read_text().splitlines()]
    losses = [row for row in progress if row.get("L_dyn") is not None]
    assert losses and all(np.isfinite([row["L_dyn"], row["L_cons"], row["L_probe"]]).all()
                          for row in losses)
    episodes = [json.loads(line) for line in (tmp_path / "train_episodes.jsonl").read_text().splitlines()]
    gated = [row for row in episodes if row.get("online_gate")]
    assert gated  # the enabled training gate actually ran after its start step
    assert all(0.25 <= row["beta"] <= 1.0 for row in gated)

    adapter = sr_rma.load_eval_adapter(tmp_path, "hopper", seed,
                                       dict(cfg, eval_mode="betamin"))
    records, _ = evaluate_checkpoint(adapter, "hopper", conditions=grids.dev_grid("hopper")[:2],
                                     seeds=(30000, 30001))
    assert len(records) == 4
    assert all(np.isfinite(row["return"]) and row["length"] > 0 for row in records)


def test_label_loss_rejects_a_missing_probe_term():
    with pytest.raises(ValueError, match="label encoder loss requires the probe term"):
        sr_rma.train("/dev/null-invalid", "hopper", 0,
                     make_cfg(encoder_loss="label", lambda_probe=0.0))
    with pytest.raises(ValueError, match="detach_pred_grad must be a boolean"):
        sr_rma.train("/dev/null-invalid", "hopper", 0, make_cfg(detach_pred_grad="yes"))
