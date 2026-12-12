"""Known-answer checks of the attribution statistics (Welch, paired t, Holm, IQM, bootstrap)."""
import numpy as np
import pandas as pd
import pytest
from scipy import stats

from mujoco_baselines import stats_attr as S


def test_welch_matches_scipy():
    a = np.array([2415.2, 2300.7, 2551.0, 2398.3, 2410.9])
    b = np.array([1391.5, 1300.2, 1502.8, 1255.0, 1516.1])
    result = S.welch(a, b)
    reference = stats.ttest_ind(a, b, equal_var=False)
    interval = reference.confidence_interval(0.95)
    assert result["difference"] == pytest.approx(a.mean() - b.mean())
    assert result["t"] == pytest.approx(reference.statistic)
    assert result["p"] == pytest.approx(reference.pvalue)
    assert result["df"] == pytest.approx(reference.df)
    assert (result["ci_low"], result["ci_high"]) == pytest.approx((interval.low, interval.high))
    assert result["ci_low"] > 0  # the interval excludes zero


def test_paired_matches_scipy():
    a = np.array([9965.1, 9870.4, 10020.7])
    b = np.array([9863.2, 9992.6, 10194.4])
    result = S.paired(a, b)
    reference = stats.ttest_rel(a, b)
    interval = reference.confidence_interval(0.95)
    assert result["per_seed"] == pytest.approx((a - b).tolist())
    assert result["difference"] == pytest.approx(np.mean(a - b))
    assert result["t"] == pytest.approx(reference.statistic)
    assert result["p"] == pytest.approx(reference.pvalue)
    assert (result["ci_low"], result["ci_high"]) == pytest.approx((interval.low, interval.high))
    with pytest.raises(ValueError, match="one value per seed"):
        S.paired(a, b[:2])


def test_holm_step_down():
    result = S.holm([0.01, 0.04, 0.03, 0.5])
    assert result["adjusted"] == pytest.approx([0.04, 0.09, 0.09, 0.5])
    assert result["rejected"] == [True, False, False, False]
    assert S.holm([0.2, 0.9])["rejected"] == [False, False]
    assert S.holm([0.001, 0.002, 0.003])["rejected"] == [True, True, True]


def test_iqm_and_small_sample_rules():
    assert S.iqm(np.arange(1, 9)) == pytest.approx(4.5)  # mean of 3, 4, 5, 6
    assert S.iqm([1, 2, 3, 4]) == pytest.approx(2.5)
    constant = S.stratified_bootstrap({"hopper": [1.0] * 5, "walker2d": [2.0] * 5})
    assert (constant["estimate"], constant["ci_low"], constant["ci_high"]) == pytest.approx(
        [1.5, 1.5, 1.5])
    assert constant["n_bootstrap"] == 10_000 and constant["seed"] == 0
    assert S.stratified_bootstrap({"hopper": [1.0, 2.0, 3.0]}) is None  # fewer than five seeds


def episode(algo, seed, cell, reset, value, ood=False, nominal=False, length=100, ended=False):
    return dict(algo=algo, eval_mode="betamin", task="hopper", train_seed=seed, condition_id=cell,
                eval_seed=reset, **{"return": value}, length=length, terminated=ended,
                is_ood=ood, is_nominal=nominal)


def test_seed_metrics_on_a_small_frame():
    rows = []
    cells = [(0, True), (1, True), (2, False)]  # two out-of-range cells, one in range
    for seed, scale in ((0, 1.0), (1, 3.0)):
        for cell, ood in cells:
            for reset, value in enumerate((10.0, 20.0)):
                rows.append(episode("a", seed, cell, reset, scale * (value + 10 * cell), ood=ood,
                                    length=100 + 10 * reset, ended=reset == 0))
        rows.append(episode("a", seed, -1, 0, scale * 50.0, nominal=True, length=1000))
    metrics = S.seed_metrics(pd.DataFrame(rows))
    seed0 = metrics.loc[("a", "betamin", "hopper", 0)]
    # cell means 15, 25, 35 -> full 25, out of range 20, in range 35, worst 10% = worst cell 15
    assert seed0[["full", "ood", "in_range", "worst10", "nominal"]].tolist() == pytest.approx(
        [25.0, 20.0, 35.0, 15.0, 50.0])
    assert seed0["termination_rate"] == pytest.approx(0.5)
    assert seed0["episode_length"] == pytest.approx(105.0)
    doubled = metrics.loc[("a", "betamin", "hopper", 1)]
    assert doubled["full"] == pytest.approx(75.0)
    full = metrics["full"]  # two per-seed values
    comparison = S.compare(full, 2 * full, same_checkpoint=False)
    assert comparison["test"] == "welch" and comparison["small_sample"] is True
    assert S.compare(full, full + 1.0, same_checkpoint=True)["test"] == "paired"


def test_invalid_inputs_are_refused():
    with pytest.raises(ValueError, match="at least two"):
        S.welch([1.0], [1.0, 2.0])
    with pytest.raises(ValueError, match="finite"):
        S.welch([1.0, float("nan")], [1.0, 2.0])
    with pytest.raises(ValueError, match="p-values"):
        S.holm([1.5])
    row = episode("a", 0, 0, 0, 1.0)
    with pytest.raises(ValueError, match="duplicate"):
        S.seed_metrics(pd.DataFrame([row, row]))
