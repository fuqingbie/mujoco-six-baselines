"""Attribution switches of SR-RMA: use_history, critic_context and snapshot_every.

Every switch is off by default and must leave the frozen Full operations
untouched; with the switches on, each arm must do exactly one thing differently.
"""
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
FULL = dict(config.SR_RMA_VARIANTS["sr_full"], beta_min=0.25, p_beta_one=0.25,
            gate_train_probability=0.5, lambda_probe=0.1)


def make_cfg(**extra):
    cfg = dict(config.SR_RMA_BASE, budget=2_400, learning_starts=600, hidden=16,
               fwd_hidden=16, z_dim=4, batch_size=8, encoder_batch=8,
               num_quantiles=4, history_length=12, obs_norm=False, device="cpu",
               save_interval=800, log_freq=100)
    cfg.update(extra)
    return cfg


def make_training(**extra):
    torch.manual_seed(0)
    return sr_rma._Training(make_cfg(**extra), OBS_DIM, ACT_DIM, LOW, HIGH, torch.device("cpu"))


def fill(replay, rows=48, seed=7):
    rng = np.random.default_rng(seed)
    context = rng.uniform(0.9, 1.1, 2)
    for _ in range(rows):
        obs = rng.normal(size=OBS_DIM).astype(np.float32)
        obs2 = obs + 0.1 * rng.normal(size=OBS_DIM).astype(np.float32)
        action = rng.uniform(-1, 1, ACT_DIM).astype(np.float32)
        replay.add(obs, obs2, action, 0.1, False, False, context, 0.5, False)
    return replay


def captured_z(model):
    """z tensors received by the actor and by both critics in one policy update."""
    seen = {}

    def hook(name):
        def record(module, args, kwargs):
            seen.setdefault(name, []).append(args[3] if name.startswith("critic") else args[1])
        return record

    handles = [model.modules["actor"].register_forward_pre_hook(hook("actor"), with_kwargs=True)]
    for name, critic in (("critic1", model.q1), ("critic2", model.q2)):
        handles.append(critic.register_forward_pre_hook(hook(name), with_kwargs=True))
    replay = fill(SeqReplay(64, OBS_DIM, ACT_DIM))
    model.update_policy(replay, np.arange(8), 600)
    for handle in handles:
        handle.remove()
    return seen


def test_default_switches_reproduce_the_frozen_operations():
    model = make_training()
    assert model.use_history and model.critic_context
    hist = model.histories(fill(SeqReplay(64, OBS_DIM, ACT_DIM)), np.arange(8))
    assert torch.equal(model.encode(hist), model.modules["encoder"](hist))  # same operations


def test_no_history_arm_trains_nothing_in_the_encoder_and_feeds_zero_z():
    model = make_training(use_history=False, risk="none", gate_train_probability=0.0)
    before = {name: value.clone() for name, value in model.modules.state_dict().items()}
    replay = fill(SeqReplay(64, OBS_DIM, ACT_DIM))
    dyn, cons, probe = model.update_encoder(replay, np.random.default_rng(3), np.arange(8))
    assert (dyn.item(), cons.item(), probe.item()) == (0.0, 0.0, 0.0)  # L_dyn, L_cons, L_probe
    after = model.modules.state_dict()
    assert all(torch.equal(before[name], after[name]) for name in before)  # encoder and probe frozen
    for name, values in captured_z(model).items():
        assert values and all(torch.equal(z, torch.zeros_like(z)) for z in values), name  # z = 0 everywhere
    # networks are still built, so the parameter count is that of Full
    full = make_training()
    assert [name for name, _ in model.modules.named_parameters()] == [
        name for name, _ in full.modules.named_parameters()]


def test_gated_arm_without_history_still_trains_the_forward_head():
    model = make_training(use_history=False, lambda_probe=0.1)
    before = {name: value.clone() for name, value in model.modules.state_dict().items()}
    replay = fill(SeqReplay(64, OBS_DIM, ACT_DIM))
    dyn, cons, probe = model.update_encoder(replay, np.random.default_rng(3), np.arange(8))
    assert dyn.item() > 0 and cons.item() == 0.0 and probe.item() == 0.0
    after = model.modules.state_dict()
    for part in ("encoder", "probe"):
        assert all(torch.equal(before[name], after[name]) for name in before if name.startswith(part))
    assert any(not torch.equal(before[name], after[name]) for name in before
               if name.startswith("forward_head"))  # the gate's prediction head learns on z = 0


def test_critic_without_privileged_context_does_not_depend_on_it():
    losses = []
    for context in (np.array([0.9, 0.9]), np.array([1.1, 1.1])):
        model = make_training(critic_context=False, lambda_probe=0.0)
        replay = fill(SeqReplay(64, OBS_DIM, ACT_DIM))
        replay.context[:] = context
        torch.manual_seed(11)
        losses.append(float(model.update_policy(replay, np.arange(8), 600)[0]))
    assert losses[0] == losses[1]  # the true mass/friction no longer reaches the critics


def same(left, right):
    """Exact equality of nested states of tensors, arrays and plain values."""
    if isinstance(left, torch.Tensor):
        return torch.equal(left, right)
    if isinstance(left, np.ndarray):
        return np.array_equal(left, right)
    if isinstance(left, dict):
        return left.keys() == right.keys() and all(same(left[key], right[key]) for key in left)
    if isinstance(left, (list, tuple)):
        return len(left) == len(right) and all(same(a, b) for a, b in zip(left, right))
    return left == right


def test_snapshots_are_inference_copies_that_leave_training_untouched(tmp_path):
    plain, snapshotted = tmp_path / "plain", tmp_path / "snapshotted"
    seed = 5
    sr_rma.train(plain, "hopper", seed, make_cfg())
    sr_rma.train(snapshotted, "hopper", seed, make_cfg(snapshot_every=800))

    def trained_state(path):  # the file also embeds the configuration, which differs by one key
        payload = torch.load(path / "ckpt" / "final.pt", weights_only=False)
        return {name: value for name, value in payload.items() if name != "cfg"}

    assert same(trained_state(plain), trained_state(snapshotted))
    files = sorted(path.name for path in (snapshotted / "ckpt" / "snapshots").iterdir())
    assert files == ["snapshot_1600.pt", "snapshot_800.pt"]  # never a copy of the final checkpoint
    snapshot = torch.load(snapshotted / "ckpt" / "snapshots" / "snapshot_1600.pt", weights_only=False)
    assert snapshot["real_transitions"] == 1600 and "critics" not in snapshot  # inference state only
    adapter = sr_rma.load_adapter_file(snapshotted / "ckpt" / "snapshots" / "snapshot_800.pt", "hopper",
                                       seed, {"eval_mode": "betamin"})
    records, _ = evaluate_checkpoint(adapter, "hopper", conditions=grids.dev_grid("hopper")[:1],
                                     seeds=(30000,))
    assert np.isfinite(records[0]["return"])


@pytest.mark.parametrize("arm,expected", [
    (dict(use_history=False, risk="none", gate_train_probability=0.0), "plain"),
    (dict(use_history=False), "no_history"),
])
def test_arm_smoke_resume_and_evaluation(tmp_path, arm, expected):
    seed = 13
    cfg = make_cfg(**{**FULL, **arm})
    sr_rma.train(tmp_path, "hopper", seed, dict(cfg, stop_after=1_337))
    sr_rma.train(tmp_path, "hopper", seed, cfg)  # crash-resume to the full budget
    assert json.loads((tmp_path / "counters.json").read_text())["real_transitions"] == 2_400
    progress = [json.loads(line) for line in (tmp_path / "progress.jsonl").read_text().splitlines()]
    rows = [row for row in progress if row.get("L_dyn") is not None]
    assert rows and all(row["use_history"] is False for row in rows)
    assert all(row["L_probe"] == 0.0 for row in rows)  # the probe is never trained
    if expected == "plain":
        assert all(row["L_dyn"] == 0.0 and row["L_cons"] == 0.0 for row in rows)
        assert all(row["beta"] == 1.0 and row["online_gate"] is False for row in rows)
    else:
        assert all(row["L_dyn"] > 0.0 for row in rows)  # the gated arm keeps its prediction head
        assert any(row["beta"] < 1.0 for row in rows)
    episodes = [json.loads(line) for line in
                (tmp_path / "train_episodes.jsonl").read_text().splitlines()]
    assert any(row["gain_on"] for row in episodes)  # change D stays on in both arms
    for mode in ("beta1", "betamin", "gated"):
        adapter = sr_rma.load_eval_adapter(tmp_path, "hopper", seed, dict(cfg, eval_mode=mode))
        records, _ = evaluate_checkpoint(adapter, "hopper", conditions=grids.dev_grid("hopper")[:1],
                                         seeds=(30000, 30001))
        assert len(records) == 2 and all(np.isfinite(row["return"]) for row in records)


@pytest.mark.parametrize("cfg,message", [
    (dict(use_history=False, detach_pred_grad=True), "no encoder gradient to detach"),
    (dict(use_history="no"), "use_history must be a boolean"),
    (dict(critic_context=0), "critic_context must be a boolean"),
    (dict(snapshot_every=0), "snapshot_every must be a positive integer"),
    (dict(snapshot_every=True), "snapshot_every must be a positive integer"),
    (dict(snapshot_every=500.0), "snapshot_every must be a positive integer"),
])
def test_invalid_switch_values_are_refused(cfg, message):
    with pytest.raises(ValueError, match=message):
        sr_rma.train("/dev/null-invalid", "hopper", 0, make_cfg(**cfg))
