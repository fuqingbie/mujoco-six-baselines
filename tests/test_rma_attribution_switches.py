"""Attribution options of the RMA baseline: context_norm and action-gain perturbation.

Both are off by default.  Off, the default trajectory is bit-identical to the
module before these options existed; on, each changes exactly one mechanism.
"""
import hashlib
import subprocess
import types
from pathlib import Path

import numpy as np
import pytest
import torch

from mujoco_baselines import config
from mujoco_baselines.algos import rma

PRE_OPTIONS_COMMIT = "a414a5b4e4a764a37f63d849cf38abc2c1ec8a3f"


def pre_options_module():
    """The RMA module as frozen before the attribution options."""
    source = subprocess.check_output(
        ["git", "show", f"{PRE_OPTIONS_COMMIT}:mujoco_baselines/algos/rma.py"],
        cwd=Path(__file__).resolve().parents[1])
    before = types.ModuleType("mujoco_baselines.algos._rma_pre_attribution")
    before.__file__ = rma.__file__
    exec(compile(source, before.__file__, "exec"), before.__dict__)
    return before


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def short_cfg(**extra):
    # both phases contain gradient steps: 6,000 steps each with learning_starts 5,000
    cfg = dict(config.RMA, phase1_steps=6_000, phase2_steps=6_000)
    cfg.setdefault("save_interval", 20_000)
    cfg.update(extra)
    return cfg


def test_default_options_leave_both_phase_checkpoints_bit_identical(tmp_path):
    before = pre_options_module()
    for name, module in (("old", before), ("new", rma)):
        module.train(str(tmp_path / name), "hopper", 3, short_cfg())
    for checkpoint in ("expert.pt", "final.pt"):
        old, new = (tmp_path / name / "ckpt" / checkpoint for name in ("old", "new"))
        assert sha(old) == sha(new), checkpoint
    assert not (tmp_path / "new" / "ckpt" / "phase1_state.pt").exists()  # no stray resume state


def test_context_normalization_keeps_the_expert_sensitive_to_context():
    """At initialisation the normalized expert reacts to the context at every training corner."""
    for seed in range(5):
        torch.manual_seed(seed)
        policy = rma.ExpertPolicy(11, 2, 3, -np.ones(3), np.ones(3))
        obs = torch.randn(8, 11)
        for mass, friction in ((0.9, 0.9), (0.9, 1.1), (1.1, 0.9), (1.1, 1.1)):
            context = torch.tensor([[mass, friction]] * 8, dtype=torch.float32, requires_grad=True)
            mean, _ = policy(obs, rma._expert_context(context, {"context_norm": True}))
            (torch.tanh(mean) ** 2).sum().backward()
            assert float(context.grad.abs().sum()) > 0.0


def test_expert_context_rule():
    context = np.array([0.9, 1.1], dtype=np.float32)
    returned = rma._expert_context(context, {})
    assert returned is context and context.dtype == np.float32  # default: untouched raw multipliers
    np.testing.assert_allclose(rma._expert_context(context, {"context_norm": True}), [-1.0, 1.0], rtol=1e-6)


def test_phase_two_targets_use_the_normalized_context(tmp_path, monkeypatch):
    seen, original = [], rma.ContextEncoder.forward

    def capturing_encoder(self, context):
        seen.append(context.detach().clone())
        return original(self, context)

    monkeypatch.setattr(rma.ContextEncoder, "forward", capturing_encoder)
    cfg = short_cfg(context_norm=True, batch_size=8, obs_norm=True)  # the nominal view needs a normalizer
    rma.train(str(tmp_path), "hopper", 0, dict(cfg, stop_after=6_400))
    phase_two = [context for context in seen if context.shape[0] == 8]
    assert phase_two and all(float(context.abs().max()) <= 1.0 for context in phase_two)
    assert all(float(context.abs().max()) > 0.5 for context in phase_two)  # not the raw ~1 +- 0.1
    expert = torch.load(tmp_path / "ckpt" / "expert.pt", weights_only=False)
    assert "context_norm" not in expert  # the saved expert is the same module; only its input changed
    nominal = rma.load_nominal_expert_adapter(tmp_path / "ckpt" / "expert.pt", cfg)
    obs = np.random.default_rng(0).normal(size=(4, 11)).astype(np.float32)
    with torch.no_grad():  # the nominal expert view feeds (0, 0) once the context is normalized
        normalized = obs if nominal.normalizer is None else nominal.normalizer.normalize(obs)
        mean, _ = nominal.policy(torch.as_tensor(normalized), torch.zeros(4, 2))
        expected = torch.tanh(mean)
    np.testing.assert_allclose(nominal.act(obs, [True] * 4), expected.numpy(), rtol=1e-6)
    raw = rma.load_nominal_expert_adapter(tmp_path / "ckpt" / "expert.pt",
                                          dict(cfg, context_norm=False))
    assert not np.allclose(raw.act(obs, [True] * 4), nominal.act(obs, [True] * 4))  # (1, 1) != (0, 0)


def test_action_gain_scales_only_the_executed_action(tmp_path, monkeypatch):
    executed, policy_actions = [], []
    original = rma.make_train_env

    def capture(task, seed, context_out):
        env = original(task, seed, context_out=context_out)
        step = env.step
        env.step = lambda action: (executed.append(np.array(action, copy=True)), step(action))[1]
        return env

    monkeypatch.setattr(rma, "make_train_env", capture)
    get_action = rma.ExpertPolicy.get_action

    def recording(self, obs, context):  # acting calls use one observation, updates use 32
        action, log_prob, mean = get_action(self, obs, context)
        if action.shape[0] == 1:
            policy_actions.append(action.detach().cpu().numpy()[0].copy())
        return action, log_prob, mean

    monkeypatch.setattr(rma.ExpertPolicy, "get_action", recording)
    cfg = short_cfg(action_pert=True, p_pert=1.0, gain_low=0.5, gain_high=0.5)
    rma.train(str(tmp_path), "hopper", 0, dict(cfg, stop_after=5_600))
    assert len(executed) == 5_600 and len(policy_actions) == 600
    np.testing.assert_allclose(np.asarray(executed)[-600:], 0.5 * np.asarray(policy_actions), rtol=1e-6)
    state = torch.load(tmp_path / "ckpt" / "phase1_state.pt", weights_only=False)
    filled = np.asarray(state["buffer"]["actions"])[:int(state["buffer"]["size"])]
    np.testing.assert_array_equal(filled[-600:], np.asarray(policy_actions))  # replay keeps a
    assert state["gain_rng"] is not None  # the gain stream resumes where it stopped


def test_gain_draws_match_the_sr_rule():
    rng = np.random.default_rng(7919)  # SR-RMA draws from default_rng(seed + 7919)
    for _ in range(50):
        if rng.random() < 0.5:
            rng.uniform(0.6, 1.4, 3)
    gains = rma._ActionGain(dict(action_pert=True), 0)
    for _ in range(50):
        gains.reset(3)
    assert gains.state() == rng.bit_generator.state
    action = np.array([0.5, -1.2, 0.9], dtype=np.float32)
    gains.gain = np.array([2.0, 0.5, 1.0], dtype=np.float32)
    np.testing.assert_allclose(gains(action, -np.ones(3), np.ones(3)), [1.0, -0.6, 0.9])  # clip(gain * a)
    off = rma._ActionGain({}, 0)
    off.reset(3)
    assert off(action, -np.ones(3), np.ones(3)) is action and off.state() is None  # off: nothing changes


def test_phase_two_keeps_the_policy_action_in_history_and_buffer(tmp_path, monkeypatch):
    original = rma.make_train_env
    executed = []

    def capture(task, seed, context_out):
        env = original(task, seed, context_out=context_out)
        step = env.step
        env.step = lambda action: (executed.append(np.array(action, copy=True)), step(action))[1]
        return env

    monkeypatch.setattr(rma, "make_train_env", capture)
    cfg = short_cfg(action_pert=True, p_pert=1.0, gain_low=0.5, gain_high=0.5)
    rma.train(str(tmp_path), "hopper", 0, dict(cfg, stop_after=6_600))  # stops inside phase two
    assert len(executed) == 6_600
    state = torch.load(tmp_path / "ckpt" / "phase2_state.pt", weights_only=False)
    buffer = state["buffer"]
    assert int(buffer["size"]) == 600
    actions, history = np.asarray(buffer["actions"])[:600], np.asarray(buffer["history"])[:600]
    np.testing.assert_allclose(np.asarray(executed)[6_000:], 0.5 * actions, rtol=1e-6)  # scaled for the env
    starts = ~history.any(axis=(1, 2))  # the first step of an episode starts from a zero history
    assert starts[0] and not starts[1:].all()
    for step in range(1, 600):  # the history stores the policy's action of the previous step
        if not starts[step]:
            np.testing.assert_array_equal(history[step, -1, 11:], actions[step - 1])
