import numpy as np
import pytest
import torch

from mujoco_baselines.algos.sr_rma import _Training, load_eval_adapter, lower_tail
from mujoco_baselines.config import SR_RMA_BASE
from mujoco_baselines.envs.perturbed import PerturbEnv, make_eval_env
from mujoco_baselines.eval import evaluator


@pytest.fixture
def sr_checkpoint(tmp_path):
    cfg = {**SR_RMA_BASE, "device": "cpu", "hidden": 16, "fwd_hidden": 16}
    env = make_eval_env("hopper", (3.0, 1.0), 0)
    try:
        obs_dim = env.observation_space.shape[0]
        act_dim = env.action_space.shape[0]
        low, high = env.action_space.low, env.action_space.high
    finally:
        env.close()
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(0)
        model = _Training(cfg, obs_dim, act_dim, low, high, torch.device("cpu"))
    model.obs_norm.update(np.stack((np.ones(obs_dim), np.full(obs_dim, 3.0))))
    model.delta_norm.update(np.stack((-np.ones(obs_dim), np.ones(obs_dim))))
    # A known forward model makes the causal gate independently checkable.
    for param in model.modules["forward_head"].parameters():
        param.detach().zero_()
    ckpt_dir = tmp_path / "ckpt"
    ckpt_dir.mkdir()
    torch.save({
        **model.inference_state(), "cfg": cfg, "task": "hopper", "seed": 0,
        "obs_dim": obs_dim, "act_dim": act_dim, "action_low": low, "action_high": high,
        "gate_calib": {"q50": 0.0, "q99": 1.0},
    }, ckpt_dir / "final.pt", pickle_protocol=4)
    return tmp_path


def test_sr_evaluation_never_reads_privileged_context(sr_checkpoint, monkeypatch):
    original_getattribute = PerturbEnv.__getattribute__

    def deny_context(self, name):
        if name in {"current_context", "current_params"}:
            raise AssertionError(f"the frozen evaluator read {name}")
        return original_getattribute(self, name)

    monkeypatch.setattr(PerturbEnv, "__getattribute__", deny_context)
    monkeypatch.setattr(evaluator, "EPISODE_CAP", 12)
    condition = dict(condition_id=0, condition_str="dev", mass_kg=3.0,
                     friction_multiplier=1.0, is_ood=False)
    for mode in ("gated", "beta1", "betamin"):
        adapter = load_eval_adapter(sr_checkpoint, "hopper", 0, {"eval_mode": mode, "trace": True})
        records = evaluator.evaluate_condition(adapter, "hopper", condition, seeds=(30000, 30001))
        assert len(records) == 2
        assert all(np.isfinite(ep["return"]) and 1 <= ep["length"] <= 12 for ep in records)
        assert adapter.obs_norm.count == 2 and adapter.delta_norm.count == 2
        assert all(np.isfinite(row["u"]) for row in adapter.traces)
        if mode != "gated":
            expected_beta = 1.0 if mode == "beta1" else SR_RMA_BASE["beta_min"]
            assert all(row["beta"] == expected_beta for row in adapter.traces)
        with pytest.raises(ValueError, match="privileged data"):
            adapter.set_oracle_distance(0.5)


def test_eval_gate_and_history_are_causal(sr_checkpoint):
    adapter = load_eval_adapter(sr_checkpoint, "hopper", 0, {})
    adapter.reset_episodes([True, True])
    obs = np.zeros((2, adapter.obs_dim), dtype=np.float32)
    previous_actions = adapter.act(obs, [True, True])
    assert not adapter.history.any()
    assert adapter.steps_in_ep.tolist() == [0, 0]
    for step in range(1, adapter.window + 1):
        obs[0] += 1
        obs[1] += 50
        actions = adapter.act(obs, [True, False])
        assert adapter.steps_in_ep.tolist() == [step, 0]
        np.testing.assert_allclose(adapter.history[0, -1, :adapter.obs_dim],
                                   adapter.obs_norm.normalize(obs[0]))
        np.testing.assert_array_equal(adapter.history[0, -1, adapter.obs_dim:], previous_actions[0])
        assert not adapter.history[1].any() and not actions[1].any()
        assert adapter.beta[0] == 1.0 or step == adapter.window
        previous_actions = actions
    expected_u = 1 - (1 - SR_RMA_BASE["gate_ema"]) ** adapter.window
    assert adapter.u[0] == pytest.approx(expected_u)
    assert adapter.beta[0] == pytest.approx(1 - (1 - SR_RMA_BASE["beta_min"]) * expected_u)
    adapter.reset_episodes([True, False])
    assert not adapter.history[0].any() and not adapter.errors[0].any()
    assert adapter.steps_in_ep[0] == 0 and adapter.beta[0] == 1.0


def test_oracle_gate_requires_analysis_flag(sr_checkpoint):
    with pytest.raises(ValueError, match="analysis protocol"):
        load_eval_adapter(sr_checkpoint, "hopper", 0, {"eval_mode": "oracle_gate"})


def test_cvar_uses_smallest_quantile_values():
    quantiles = torch.tensor([[6.0, 10.0, -9.0, 1.0]]).repeat(3, 1)
    beta = torch.tensor([[0.01], [0.5], [1.0]])
    tau = (torch.arange(4) + 0.5) / 4
    torch.testing.assert_close(lower_tail(quantiles, beta, tau), torch.tensor([[-9.0], [-4.0], [2.0]]))
