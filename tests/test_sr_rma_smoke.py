"""Three MuJoCo tasks, counted steps, recovery, sampling and frozen DEV evaluation."""
import json

import numpy as np
import pytest

from mujoco_baselines import config, constants, grids
from mujoco_baselines.algos import sr_rma
from mujoco_baselines.envs.perturbed import PhysSampler
from mujoco_baselines.eval.evaluator import evaluate_checkpoint
from mujoco_baselines.run.sr import _validate, parser


@pytest.mark.parametrize("task", constants.TASKS)
def test_sr_rma_smoke(task, tmp_path, monkeypatch):
    seed = 13
    real_env = sr_rma.make_train_env
    contexts = []
    expected = PhysSampler(seed)

    def observe_resets(*args, **kwargs):
        env = real_env(*args, **kwargs)
        do_reset = env.reset

        def reset(**kw):
            obs, info = do_reset(**kw)
            contexts.append(env.current_context)
            return obs, info

        env.reset = reset
        return env

    monkeypatch.setattr(sr_rma, "make_train_env", observe_resets)
    cfg = dict(config.SR_RMA_BASE, action_pert=True, budget=3000,
               learning_starts=2850, hidden=32, fwd_hidden=32, z_dim=8,
               batch_size=16, encoder_batch=16, num_quantiles=8,
               gate_calib_samples=32, save_interval=1200, log_freq=25)
    counter_path = tmp_path / "counters.json"
    sr_rma.train(tmp_path, task, seed, dict(cfg, stop_after=1537))
    assert json.loads(counter_path.read_text())["real_transitions"] == 1537
    before = tuple(contexts)
    assert before == tuple(expected.sample() for _ in before)
    sr_rma.train(tmp_path, task, seed, cfg)
    assert json.loads(counter_path.read_text())["real_transitions"] == 3000
    assert (tmp_path / "ckpt" / "final.pt").is_file()

    adapter = sr_rma.load_eval_adapter(tmp_path, task, seed, cfg)
    cond = grids.dev_grid(task)[:3]
    records, _ = evaluate_checkpoint(adapter, task, conditions=cond, seeds=(30000, 30001))
    assert len(records) == 6
    assert all(np.isfinite(row["return"]) and row["length"] > 0 for row in records)


def test_disjoint_grid_and_protocol_guards():
    for task in constants.TASKS:
        def points(conditions):
            return {(cell["mass_kg"], cell["friction_multiplier"]) for cell in conditions}

        dev = points(grids.dev_grid(task))
        assert len(dev) == 16
        assert dev.isdisjoint(points(grids.grid(task, with_nominal=True)))
    for protocol, grid in (("sr_dev", "test"), ("sr_final", "dev")):
        args = parser().parse_args([protocol, "sr_full", "hopper", "0", "--grid", grid])
        with pytest.raises(ValueError, match="requires test"):
            _validate(args, {}, "test")
