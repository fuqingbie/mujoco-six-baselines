"""Protect final tables from partial and repeated test evaluations."""
import itertools

import numpy as np
import pandas as pd
import pytest

from mujoco_baselines.constants import BUDGET_SHARED, EVAL_RESET_SEEDS, TRAIN_SEEDS
from mujoco_baselines.report_sr import formal_batch, metric_values, validate_episodes, verdict


def test_episode_validation_uses_locked_grid_keys():
    episodes, conditions, _ = batch()
    assert validate_episodes(episodes, conditions) is None
    assert validate_episodes(episodes.iloc[:-1], conditions).startswith("4/5")
    with pytest.raises(ValueError, match="duplicate"):
        validate_episodes(pd.concat([episodes, episodes.iloc[:1]]), conditions)
    invalid = episodes.copy()
    invalid.loc[0, "eval_seed"] = 30_000
    with pytest.raises(ValueError, match="unexpected eval_seed"):
        validate_episodes(invalid, conditions)


def test_formal_evaluations_require_a_unique_matching_manifest():
    episodes, conditions, manifest = batch()
    assert formal_batch(episodes, "sr_full", "hopper", "gated", conditions, manifest) is None
    key = ("sr_full", "hopper", 0, "gated")
    record = manifest[key][0]
    manifest[key] = [record, record]
    assert "重复" in formal_batch(episodes, "sr_full", "hopper", "gated", conditions, manifest)
    manifest[key] = [{**record, "checkpoint_sha256": "9" * 64}]
    assert "不符" in formal_batch(episodes, "sr_full", "hopper", "gated", conditions, manifest)


def test_nominal_is_excluded_and_absent_models_make_sota_provisional(monkeypatch):
    episodes, _, _ = batch()
    monkeypatch.setattr("mujoco_baselines.report.G.n_conditions", lambda _task: 2)
    metrics = metric_values(episodes)
    np.testing.assert_allclose(metrics["full"], np.arange(5) + 15)
    np.testing.assert_allclose(metrics["ood"], np.arange(5) + 10)
    np.testing.assert_allclose(metrics["low_tail"], np.arange(5) + 10)
    np.testing.assert_allclose(metrics["nominal"], np.arange(5) + 100)
    out = verdict({("sr_full", "hopper", "gated"): {"metrics": metrics}})
    assert out["sr_full"]["status"] == "暂定"
    assert out["sr_full"]["tasks"]["hopper"]["full"]["passed"] is None


def batch():
    conditions = [
        dict(condition_id=0, condition_str="ood", mass_kg=8, friction_multiplier=1.0,
             is_ood=True, is_nominal=False),
        dict(condition_id=1, condition_str="id", mass_kg=3, friction_multiplier=1.0,
             is_ood=False, is_nominal=False),
        dict(condition_id=-1, condition_str="nominal", mass_kg=3.2, friction_multiplier=1.0,
             is_ood=False, is_nominal=True),
    ]
    ids = dict(zip((0, 1, -1), (10, 20, 100)))
    config = "a" * 64
    records = [
        dict(cond, algo="sr_full", task="hopper", train_seed=seed, eval_seed=reset,
             length=1000, terminated=False, truncated=True, checkpoint=f"{seed}/final.pt",
             checkpoint_sha256=str(seed) * 64, config_hash=config,
             **{"return": float(seed + ids[cond["condition_id"]])})
        for seed, cond, reset in itertools.product(TRAIN_SEEDS, conditions, EVAL_RESET_SEEDS)
    ]
    manifest = {
        ("sr_full", "hopper", seed, "gated"): [
            dict(protocol="sr_final", eval_grid="test", real_transitions=BUDGET_SHARED,
                 state="DONE", n_eval_episodes=len(conditions) * len(EVAL_RESET_SEEDS),
                 started_at="started", finished_at="finished", config_hash=config,
                 checkpoint_sha256=str(seed) * 64, commit="1" * 40)
        ]
        for seed in TRAIN_SEEDS
    }
    return pd.DataFrame(records), conditions, manifest


def test_oracle_analysis_supplies_only_fixed_condition_distance(monkeypatch):
    from tools import analyze_sr_oracle as oracle

    class Adapter:
        traces = []

        def __init__(self):
            self.distances = []

        def set_oracle_distance(self, value):
            self.distances.append(value)

        def reset_trace(self):
            self.traces = []

    seen = []

    def evaluate(adapter, task, condition, seeds):
        seen.append((task, condition["condition_id"], seeds, adapter.distances[-1]))
        return [{"condition_id": condition["condition_id"]}]

    monkeypatch.setattr(oracle.grids, "nominal_torso_mass", lambda _task: 4.0)
    monkeypatch.setattr(oracle, "evaluate_condition", evaluate)
    conditions = [dict(condition_id=0, mass_kg=4.0, friction_multiplier=1.0),
                  dict(condition_id=1, mass_kg=6.0, friction_multiplier=1.2)]
    records, trace = oracle.evaluate_oracle(Adapter(), "hopper", conditions, (20_000,))
    assert [item["condition_id"] for item in records] == [0, 1]
    assert [item[1] for item in seen] == [0, 1]
    assert [item[3] for item in seen] == pytest.approx([0.0, 0.4])
    assert trace == []
