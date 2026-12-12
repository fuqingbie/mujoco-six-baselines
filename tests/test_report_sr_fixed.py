"""Fixed-beta reports accept only their isolated budget, mode and test grid."""

import itertools

import pandas as pd

from mujoco_baselines.constants import BUDGET_SHARED, EVAL_RESET_SEEDS, TRAIN_SEEDS
from mujoco_baselines.report_sr_fixed import PROTOCOL, validate_fixed


def test_fixed_beta_does_not_require_a_second_gated_evaluation():
    conditions = [
        dict(condition_id=0, condition_str="ood", mass_kg=8, friction_multiplier=1.0,
             is_ood=True, is_nominal=False),
        dict(condition_id=-1, condition_str="nominal", mass_kg=3.2, friction_multiplier=1.0,
             is_ood=False, is_nominal=True),
    ]
    config = "a" * 64
    records = []
    rows = {}
    for seed in TRAIN_SEEDS:
        fields = dict(checkpoint=f"seed{seed}/ckpt/final.pt", checkpoint_sha256=str(seed) * 64,
                      config_hash=config)
        rows[("sr_full", "hopper", seed, "betamin")] = [
            dict(fields, protocol=PROTOCOL, eval_grid="test", state="DONE", commit="1" * 40,
                 real_transitions=BUDGET_SHARED, started_at="start", finished_at="finish",
                 n_eval_episodes=len(conditions) * len(EVAL_RESET_SEEDS)),
        ]
        for cond, reset in itertools.product(conditions, EVAL_RESET_SEEDS):
            records.append(dict(cond, **fields, train_seed=seed, eval_seed=reset, length=1000,
                                terminated=False, truncated=True, **{"return": 1.0}))
    data = pd.DataFrame(records)
    assert validate_fixed(data, "sr_full", "hopper", conditions, rows, config) is None
    assert "4/5" in validate_fixed(data.iloc[:-1], "sr_full", "hopper", conditions, rows, config)
    assert "冻结" in validate_fixed(data, "sr_full", "hopper", conditions, rows, "b" * 64)

    one = rows[("sr_full", "hopper", 0, "betamin")]
    one.append(one[0].copy())
    assert "重复" in validate_fixed(data, "sr_full", "hopper", conditions, rows, config)
