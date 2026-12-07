"""Statistical conventions of the attribution round (task 02, A6).

Between trainings (two independently trained arms) a Welch two-sample t test
with a 95% t interval is reported.  Pairing such arms by seed number is
descriptive only: two trainings share no randomness.  Two evaluations of the
same checkpoint (beta=1 versus beta=0.25, a representation intervention) are
paired over the training seeds.  Percentile bootstrap intervals are not
reported below five seeds, because with three seeds the interval is [min, max].
Holm's step-down correction is applied over task x contrast inside one table.

seed_metrics(frame) reduces an episode frame to one row per
(algo, eval_mode, task, train_seed):
  full              mean over grid cells of the per-cell mean return
  ood, in_range     the same over out-of-range and in-training-range cells
  nominal           mean return of the nominal condition
  worst10           mean of the worst ceil(10% of cells) cells
  termination_rate  mean fraction of terminated episodes over the grid cells
  episode_length    mean episode length over the grid cells
"""
from __future__ import annotations

import math

import numpy as np
import pandas as pd
from scipy import stats

METRICS = ("full", "ood", "in_range", "nominal", "worst10", "termination_rate", "episode_length")
REQUIRED = {"algo", "task", "train_seed", "condition_id", "eval_seed", "return", "length",
            "terminated", "is_ood", "is_nominal"}
ALPHA = 0.05
MIN_BOOTSTRAP_SEEDS = 5


def seed_metrics(frame: pd.DataFrame, eval_mode: str | None = None) -> pd.DataFrame:
    """One row of metrics per training seed; `eval_mode` labels frames without that column."""
    data = frame.copy()
    if missing := REQUIRED - set(data.columns):
        raise ValueError(f"episode frame lacks columns {sorted(missing)}")
    if "eval_mode" not in data.columns:
        data["eval_mode"] = eval_mode or "primary"
    if data.duplicated(["algo", "eval_mode", "task", "train_seed", "condition_id",
                        "eval_seed"]).any():
        raise ValueError("duplicate episodes in the frame")
    if not np.isfinite(data["return"].to_numpy()).all():
        raise ValueError("non-finite episode return")
    keys = ["algo", "eval_mode", "task", "train_seed"]
    grid = data[~data["is_nominal"]]
    cells = grid.groupby(keys + ["condition_id", "is_ood"]).agg(
        cell_return=("return", "mean"), cell_terminated=("terminated", "mean"),
        cell_length=("length", "mean"))
    by_range = cells.groupby(level=keys + ["is_ood"])["cell_return"].mean().unstack("is_ood")
    out = cells.groupby(level=keys).agg(
        full=("cell_return", "mean"), termination_rate=("cell_terminated", "mean"),
        episode_length=("cell_length", "mean"))
    out["in_range"] = by_range.get(False, np.nan)
    out["ood"] = by_range.get(True, np.nan)
    worst = {}
    for seed_key, group in cells.groupby(level=keys):
        count = min(len(group), math.ceil(0.10 * len(group)))
        worst[seed_key] = float(group["cell_return"].nsmallest(count).mean())
    out["worst10"] = pd.Series(worst)
    out["nominal"] = data[data["is_nominal"]].groupby(keys)["return"].mean()
    return out[list(METRICS)]


def _check(values, name):
    array = np.asarray(values, dtype=float)
    if array.ndim != 1 or len(array) < 2 or not np.isfinite(array).all():
        raise ValueError(f"{name} needs at least two finite per-seed values")
    return array


def welch(left, right):
    """Welch test of mean(left) - mean(right) with a 95% t interval."""
    a, b = _check(left, "left"), _check(right, "right")
    variance = a.var(ddof=1) / len(a) + b.var(ddof=1) / len(b)
    difference = float(a.mean() - b.mean())
    if variance == 0:
        if difference == 0:
            raise ValueError("zero variance in both arms with equal means")
        return dict(difference=difference, ci_low=difference, ci_high=difference, t=float("inf"),
                    df=float(len(a) + len(b) - 2), p=0.0, n_left=len(a), n_right=len(b), test="welch")
    error = math.sqrt(variance)
    degrees = variance ** 2 / ((a.var(ddof=1) / len(a)) ** 2 / (len(a) - 1)
                               + (b.var(ddof=1) / len(b)) ** 2 / (len(b) - 1))
    t_value = difference / error
    half = float(stats.t.ppf(1 - ALPHA / 2, degrees)) * error
    return dict(difference=difference, ci_low=difference - half, ci_high=difference + half,
                t=float(t_value), df=float(degrees),
                p=float(2 * stats.t.sf(abs(t_value), degrees)),
                n_left=len(a), n_right=len(b), test="welch")


def paired(left, right):
    """Paired t test of the per-seed differences left - right with a 95% t interval."""
    a, b = _check(left, "left"), _check(right, "right")
    if len(a) != len(b):
        raise ValueError("paired comparisons need one value per seed on both sides")
    differences = a - b
    mean = float(differences.mean())
    deviation = differences.std(ddof=1)
    degrees = len(a) - 1
    if deviation == 0:
        if mean == 0:
            raise ValueError("all per-seed differences are zero")
        return dict(difference=mean, ci_low=mean, ci_high=mean, t=float("inf"), df=float(degrees),
                    p=0.0, n=len(a), per_seed=differences.tolist(), test="paired")
    error = deviation / math.sqrt(len(a))
    t_value = mean / error
    half = float(stats.t.ppf(1 - ALPHA / 2, degrees)) * error
    return dict(difference=mean, ci_low=mean - half, ci_high=mean + half, t=float(t_value),
                df=float(degrees), p=float(2 * stats.t.sf(abs(t_value), degrees)), n=len(a),
                per_seed=differences.tolist(), test="paired")


def holm(pvalues, alpha: float = ALPHA):
    """Holm step-down adjusted p-values and rejections, in the order of the input."""
    values = [float(value) for value in pvalues]
    if any(not 0 <= value <= 1 for value in values):
        raise ValueError("p-values must lie in [0, 1]")
    order = sorted(range(len(values)), key=lambda index: values[index])
    adjusted, running = [0.0] * len(values), 0.0
    for rank, index in enumerate(order):
        running = max(running, (len(values) - rank) * values[index])
        adjusted[index] = min(1.0, running)
    rejected = [False] * len(values)
    for rank in range(len(values)):  # reject in order of increasing p, stopping at the first miss
        index = order[rank]
        if adjusted[index] > alpha:
            break
        rejected[index] = True
    return dict(adjusted=adjusted, rejected=rejected)


def iqm(values):
    """Interquartile mean: the mean of the values between the 25th and 75th percentiles."""
    array = _check(values, "values")
    return float(stats.trim_mean(array, 0.25))


def stratified_bootstrap(deltas, n_bootstrap: int = 10_000, seed: int = 0, alpha: float = ALPHA):
    """Percentile interval of the mean over tasks of per-task mean deltas.

    `deltas` maps a task to the per-seed differences of one contrast.  Each
    replicate resamples seeds with replacement inside every task (the same
    seed positions for every task is not assumed, tasks are resampled
    independently) and averages the per-task means, the stratified bootstrap
    of Agarwal et al. (2021).  None below five seeds per task.
    """
    if any(len(values) < MIN_BOOTSTRAP_SEEDS for values in deltas.values()):
        return None
    rng = np.random.default_rng(seed)
    columns = [np.asarray(values, dtype=float) for values in deltas.values()]
    means = np.zeros(n_bootstrap)
    for values in columns:
        index = rng.integers(0, len(values), size=(n_bootstrap, len(values)))
        means += values[index].mean(axis=1)
    means /= len(columns)
    return dict(estimate=float(np.mean([values.mean() for values in columns])),
                ci_low=float(np.percentile(means, 100 * alpha / 2)),
                ci_high=float(np.percentile(means, 100 * (1 - alpha / 2))), n_bootstrap=n_bootstrap,
                seed=seed)


def compare(left, right, same_checkpoint: bool):
    """The test that fits the comparison, plus a note on how many seeds it rests on."""
    result = paired(left, right) if same_checkpoint else welch(left, right)
    return dict(result, small_sample=len(np.asarray(left)) < MIN_BOOTSTRAP_SEEDS)
