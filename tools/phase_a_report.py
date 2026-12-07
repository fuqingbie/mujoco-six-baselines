#!/usr/bin/env python3
"""Phase-A attribution report: existing tables under the attribution conventions
(task A6) and the tables of the supplementary evaluations.

    python -B tools/phase_a_report.py [--analysis ANALYSIS] [--out DIR]

Reads (every source is treated as read-only):
  archived primary evaluations   <root>/runs/<protocol>/<algo>/<task>/seed<N>/episodes.<mode>.parquet
                                  Full (sr_fixed_final), the two ablations (sr_fixed_ablation),
                                  RMA+ (sr_rma_plus); the original RMA is one file per task
  supplementary evaluations      ANALYSIS/analysis_manifest.jsonl and the episode files it names
  z decodability                 ANALYSIS/z_decode_manifest.jsonl, or the per-checkpoint
                                  z_decode.json files while the manifest is still being written
  RMA context sensitivity        the encoder-probe evidence log (parsed, not recomputed)

Writes --out/phaseA_existing_tables.md, --out/phaseA_report.md, --out/phaseA_report.json.

Conventions (mujoco_baselines/stats_attr.py):
  * primary metric `full`: mean over grid cells of the per-cell mean return, one value per
    training seed; `ood, in_range, nominal, worst10, termination_rate, episode_length` alongside;
  * two independently trained arms: Welch test with a 95% t interval; two evaluations of the
    same checkpoint: paired t test over training seeds with the per-seed differences;
  * no bootstrap or percentile interval below five training seeds: the per-seed values are
    printed instead;
  * Holm's correction over every (task x contrast) pair of a table, adjusted p next to raw p.

Absent data is printed as "—" and listed under "Gaps"; inconsistent data (duplicate episodes,
non-finite returns, a file that does not contain what its name claims) raises.
"""
from __future__ import annotations

import argparse
import json
import math
import re
import sys
from dataclasses import dataclass, field, fields
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from attribution_common import atomic_json, job_dir, read_json, timestamp  # noqa: E402
from mujoco_baselines import stats_attr as S  # noqa: E402

TASKS = ("hopper", "halfcheetah", "walker2d")
GRID_CELLS = {"hopper": 90, "halfcheetah": 154, "walker2d": 64}
EPISODES_PER_CELL = 30
METRICS = S.METRICS
PRIMARY = "full"
SECONDARY = ("ood", "in_range", "nominal", "worst10", "termination_rate")
DEPLOYMENT = ("betamin", "beta1", "gated")
INTERVENTIONS = ("zfreeze", "zzero", "zcell", "zshuffle")
EXTERNAL = ("ext_gain", "ext_damping", "ext_gravity")
LEVELS = {"ext_gain": ("gain",), "ext_damping": ("damping_mult", "friction_multiplier"),
          "ext_gravity": ("gravity_mult", "mass_mult")}
NOMINAL_LEVEL = {"ext_gain": (1.0,), "ext_damping": (1.0, 1.0), "ext_gravity": (1.0, 1.0)}
FAMILY_TITLE = {"ext_gain": "uniform action gain (executed action = clip(gain x a)), 7 levels",
                "ext_damping": "joint damping x {0.25, 0.5, 1, 2, 4} and friction x {0.5, 1, 2}",
                "ext_gravity": "gravity x {0.7, 0.85, 1, 1.15, 1.3} and torso mass x {0.7, 1, 1.3}"}
MISSING = "—"
ABLATION_SEEDS = (0, 1, 2)
ABLATIONS = (("sr_full_nodyn", "nodyn"), ("sr_full_noprobe", "noprobe"))
DEFAULT_OUT = Path("/root/sr-attribution/reports")
IDENTITY_FILES = ("tools/phase_a_report.py", "mujoco_baselines/stats_attr.py",
                  "tools/attribution_common.py")
PROBE_LINE = re.compile(
    r"^\s*(?P<task>\S+)\s+seed(?P<seed>\d+)\s*:\s*step=\s*(?P<step>\d+).*?"
    r"ctx-corner\(train\)\s*=\s*(?P<train>[-+0-9.eE]+)\s+ctx-corner\(wide\)\s*=\s*"
    r"(?P<wide>[-+0-9.eE]+)\s+vs\s+obs-shuffle\s*=\s*(?P<shuffle>[-+0-9.eE]+)")
PRIOR_RMA_PLUS = ("the earlier report quoted -102 [-174, -2], 'interval excludes 0', "
                  "from a three-seed percentile bootstrap")
GAP_KIND = dict(archived="archived evaluation absent", analysis="analysis receipt absent",
                episodes="episode file of a recorded receipt absent",
                decodability="decodability row absent", probe_log="evidence log absent")


@dataclass(frozen=True)
class Sources:
    full_root: Path = Path("/root/mjbexp-sr-rma-fixed-results")
    abl_root: Path = Path("/root/mjbexp-sr-rma-ablation-results")
    rmap_root: Path = Path("/root/rma-plus-h20/results")
    rma_root: Path = Path("/root/sr-rma-fast-handoff/original-rma-episodes")
    analysis: Path = Path("/root/sr-attribution/analysis")
    probe_log: Path = Path("/root/code/1117动力学/markdown文件-opus/evidence/rma_encoder_probe.log")
    expected_cells: dict | None = field(default_factory=lambda: GRID_CELLS)  # None disables the check


@dataclass(frozen=True)
class Arm:
    algo: str
    label: str
    root: Path
    protocol: str
    seeds: tuple
    modes: tuple  # archived evaluations that are looked up

    @property
    def analysis_modes(self):
        """Supplementary evaluations expected for every archived checkpoint of the arm."""
        if self.algo == "sr_rma_plus":  # beta1 and betamin are archived; gated was never requested
            return INTERVENTIONS + EXTERNAL
        return ("beta1", "gated") + INTERVENTIONS + EXTERNAL


def arms_of(sources: Sources):
    return (
        Arm("sr_full", "Full", sources.full_root, "sr_fixed_final", (0, 1, 2, 3, 4), ("betamin",)),
        Arm("sr_full_nodyn", "nodyn", sources.abl_root, "sr_fixed_ablation", ABLATION_SEEDS,
            ("betamin",)),
        Arm("sr_full_noprobe", "noprobe", sources.abl_root, "sr_fixed_ablation", ABLATION_SEEDS,
            ("betamin",)),
        Arm("sr_rma_plus", "RMA+", sources.rmap_root, "sr_rma_plus", ABLATION_SEEDS,
            ("beta1", "betamin")),
    )


@dataclass
class Store:
    """Everything the report needs, in memory."""
    evaluations: dict = field(default_factory=dict)   # (algo, task, mode) -> {seed: {metrics, source}}
    receipts: dict = field(default_factory=dict)      # (algo, task, seed, mode) -> manifest receipt
    external: dict = field(default_factory=dict)      # (algo, task, family) -> {seed: {level: mean}}
    decode: dict = field(default_factory=dict)        # (algo, task, seed) -> decodability row
    primary_rule: dict = field(default_factory=dict)  # (algo, task, seed) -> rule named by status.json
    gaps: list = field(default_factory=list)
    notes: list = field(default_factory=list)

    def evaluation(self, algo, task, mode):
        return self.evaluations.get((algo, task, mode), {})

    def rule(self, algo, task, seed):
        """The arm's own evaluation rule of a checkpoint, or None when unknown."""
        if (algo, task, seed) in self.primary_rule:
            return self.primary_rule[(algo, task, seed)]
        modes = {row.get("base_mode") for (a, t, s, _), row in self.receipts.items()
                 if (a, t, s) == (algo, task, seed)}
        modes.discard(None)
        return modes.pop() if len(modes) == 1 else None

    def gap(self, kind, algo, task, mode, seed, **details):
        self.gaps.append(dict(kind=kind, algo=algo, task=task, mode=mode, seed=seed, **details))

    def note(self, scope, text):
        """A data note: `scope` is 'archived' (the existing tables) or 'analysis' (supplementary)."""
        self.notes.append(dict(scope=scope, text=text))


# --------------------------------------------------------------------------- #
# formatting                                                                   #
# --------------------------------------------------------------------------- #
def plain(value):
    """JSON-able copy: numpy scalars to Python, non-finite numbers to None, paths to text."""
    if isinstance(value, dict):
        return {str(key): plain(item) for key, item in value.items()}
    if isinstance(value, (list, tuple, np.ndarray)):
        return [plain(item) for item in value]
    if isinstance(value, (bool, np.bool_)):
        return bool(value)
    if isinstance(value, np.integer):
        return int(value)
    if isinstance(value, (float, np.floating)):
        return float(value) if math.isfinite(value) else None
    if isinstance(value, Path):
        return str(value)
    return value


def fmt(value):
    return MISSING if value is None or not math.isfinite(value) else f"{value:,.1f}"


def fmt_signed(value):
    return MISSING if value is None or not math.isfinite(value) else f"{value:+,.1f}"


def fmt_metric(metric, value):
    if value is None or not math.isfinite(value):
        return MISSING
    return f"{100 * value:.1f}%" if metric == "termination_rate" else f"{value:,.1f}"


def fmt_metric_signed(metric, value):
    if value is None or not math.isfinite(value):
        return MISSING
    return f"{100 * value:+.1f}%" if metric == "termination_rate" else f"{value:+,.1f}"


def fmt_p(value):
    if value is None or not math.isfinite(value):
        return MISSING
    return "<0.0001" if value < 1e-4 else f"{value:.4f}"


def fmt_df(value):
    if value is None or not math.isfinite(value):
        return MISSING
    return f"{value:.0f}" if float(value).is_integer() else f"{value:.1f}"


def fmt_t(value):
    if value is None:
        return MISSING
    return "inf" if math.isinf(value) else f"{value:.2f}"


def fmt_small(value):  # fractions and R^2 values
    return MISSING if value is None or not math.isfinite(value) else f"{value:.3g}"


def mean_cell(mean, count, metric=PRIMARY):
    return f"{fmt_metric(metric, mean)} (n={count})" if mean is not None else MISSING


def join_seeds(values):
    return " / ".join(fmt(value) for value in values)


def table(headers, rows):
    return ["| " + " | ".join(headers) + " |", "|" + "---|" * len(headers),
            *("| " + " | ".join(map(str, row)) + " |" for row in rows), ""]


def write_text(path: Path, lines) -> None:
    path.write_text("\n".join(lines).rstrip() + "\n", encoding="utf-8")


def code_identity():
    try:
        from attribution_common import code_identity as identity
        return identity(ROOT, IDENTITY_FILES)
    except Exception as err:  # git may be unavailable; the report does not depend on it
        return dict(error=f"{type(err).__name__}: {err}")


# --------------------------------------------------------------------------- #
# reading                                                                      #
# --------------------------------------------------------------------------- #
def check_frame(frame, where, algo, task, mode=None, protocol=None, seeds=None):
    """Raise when an episode file does not contain what its name claims."""
    for column, expected in (("algo", algo), ("task", task)):
        if column not in frame or not frame[column].eq(expected).all():
            raise ValueError(f"{where}: column {column!r} is not {expected!r} throughout")
    if seeds is not None and not frame["train_seed"].isin(list(seeds)).all():
        raise ValueError(f"{where}: unexpected train seeds {sorted(set(frame['train_seed']))}")
    if protocol is not None and "protocol" in frame and not frame["protocol"].eq(protocol).all():
        raise ValueError(f"{where}: protocol column is not {protocol!r}")
    if mode is not None and "eval_mode" in frame and not frame["eval_mode"].eq(mode).all():
        raise ValueError(f"{where}: eval_mode column is not {mode!r}")
    if {"train_seed", "condition_id", "eval_seed"} <= set(frame.columns) and frame.duplicated(
            ["train_seed", "condition_id", "eval_seed"]).any():
        raise ValueError(f"{where}: duplicate episodes")
    if "return" not in frame or not np.isfinite(
            pd.to_numeric(frame["return"], errors="coerce").to_numpy(dtype=float)).all():
        raise ValueError(f"{where}: non-finite episode return")


def seed_values(frame, mode=None):
    """{train_seed: {metric: value}} of a test-grid frame (stats_attr.seed_metrics)."""
    metrics = S.seed_metrics(frame, eval_mode=mode)
    return {int(key[3]): {name: float(row[name]) for name in METRICS}
            for key, row in metrics.iterrows()}


def series(evaluation, metric, seeds=None):
    """{seed: value} of one metric, without seeds that have no finite value."""
    if not evaluation:
        return {}
    out = {}
    for seed, entry in evaluation.items():
        if seeds is not None and seed not in seeds:
            continue
        value = entry["metrics"].get(metric)
        if value is not None and math.isfinite(value):
            out[seed] = float(value)
    return out


def check_grid(frame, where, task, store, expected_cells, scope="analysis"):
    """Note (not raise) a test-grid file whose grid is not the locked one."""
    if expected_cells is None:
        return
    grid = frame[~frame["is_nominal"].astype(bool)]
    per_cell = grid.groupby(["train_seed", "condition_id"]).size()
    cells = per_cell.groupby(level="train_seed").size()
    wrong = {int(seed): int(count) for seed, count in cells.items()
             if count != expected_cells.get(task)}
    nominal = int(frame["is_nominal"].sum())
    if wrong or (len(per_cell) and per_cell.min() != EPISODES_PER_CELL) or not nominal:
        store.note(scope,
                   f"{where}: grid differs from the locked test grid (cells per seed "
                   f"{wrong or 'as expected'}, fewest episodes in a cell "
                   f"{int(per_cell.min()) if len(per_cell) else 0} vs {EPISODES_PER_CELL}, "
                   f"nominal episodes {nominal})")


def status_rule(job: Path):
    """The evaluation rule recorded by the job's own primary evaluation, when there is one."""
    path = Path(job) / "status.json"
    if not path.is_file():
        return None
    try:
        recorded = read_json(path).get("manifest", {}).get("eval_mode")
    except (OSError, ValueError, AttributeError):
        return None
    return recorded if recorded in ("beta1", "betamin") else None


def read_jsonl(path: Path, store):
    """Rows of a JSON-lines file; an unreadable line is noted and skipped."""
    if not path.is_file():
        return None
    rows = []
    with path.open(encoding="utf-8") as handle:
        for number, line in enumerate(handle, 1):
            if not line.strip():
                continue
            try:
                row = json.loads(line)
            except ValueError as err:
                store.note("analysis", f"{path.name}:{number}: unreadable line skipped ({err})")
                continue
            if isinstance(row, dict):
                rows.append(row)
    return rows


def load_archived(store: Store, sources: Sources, arms) -> None:
    for arm in arms:
        for task in TASKS:
            for mode in arm.modes:
                for seed in arm.seeds:
                    job = job_dir(arm.root, arm.protocol, arm.algo, task, seed)
                    path = job / f"episodes.{mode}.parquet"
                    if not path.is_file():
                        store.gap("archived", arm.algo, task, mode, seed, path=str(path))
                        continue
                    frame = pd.read_parquet(path)
                    check_frame(frame, path, arm.algo, task, mode, arm.protocol, (seed,))
                    check_grid(frame, path, task, store, sources.expected_cells, "archived")
                    values = seed_values(frame, mode)
                    if seed not in values:
                        raise ValueError(f"{path}: no test-grid episodes of training seed {seed}")
                    store.evaluations.setdefault((arm.algo, task, mode), {})[seed] = dict(
                        metrics=values[seed], source=f"archived:{path.name}")
                    rule = status_rule(job)
                    if rule:
                        store.primary_rule[(arm.algo, task, seed)] = rule
    for task in TASKS:  # the original RMA: five seeds in one file, no eval_mode column
        path = sources.rma_root / "shared" / "rma" / task / "episodes.parquet"
        if not path.is_file():
            store.gap("archived", "rma", task, "primary", None, path=str(path))
            continue
        frame = pd.read_parquet(path)
        check_frame(frame, path, "rma", task, None, "shared", range(5))
        check_grid(frame, path, task, store, sources.expected_cells, "archived")
        for seed, metrics in seed_values(frame, "primary").items():
            store.evaluations.setdefault(("rma", task, "primary"), {})[seed] = dict(
                metrics=metrics, source="archived:episodes.parquet")


def level_means(frame, columns):
    """Plain mean return at every perturbation level of an external-grid frame."""
    if missing := set(columns) - set(frame.columns):
        raise ValueError(f"external grid lacks the level columns {sorted(missing)}")
    out = {}
    for key, value in frame.groupby(list(columns), sort=True)["return"].mean().items():
        key = key if isinstance(key, tuple) else (key,)
        out[tuple(float(level) for level in key)] = float(value)
    return out


def load_analysis(store: Store, sources: Sources, arms) -> None:
    root = sources.analysis
    rows = read_jsonl(root / "analysis_manifest.jsonl", store)
    if rows is None:
        store.note("analysis", f"{root / 'analysis_manifest.jsonl'} is absent: no supplementary evaluations")
        rows = []
    latest = {}
    for row in rows:
        if row.get("state") != "DONE":
            store.note("analysis", f"analysis receipt {row.get('algo')} {row.get('task')} "
                               f"seed{row.get('train_seed')} {row.get('eval_mode')}: state "
                               f"{row.get('state')}")
            continue
        key = (row["algo"], row["task"], int(row["train_seed"]), row["eval_mode"])
        previous = latest.get(key)
        if previous is not None and previous.get("checkpoint_sha256") != row.get("checkpoint_sha256"):
            raise ValueError(f"analysis manifest has conflicting receipts for {key}")
        if previous is None or str(row.get("finished_at", "")) > str(previous.get("finished_at", "")):
            latest[key] = row
    for key in sorted(latest):
        algo, task, seed, mode = key
        row = latest[key]
        path = root / str(row.get("episodes_file", ""))
        if not row.get("episodes_file") or not path.is_file():
            store.gap("episodes", algo, task, mode, seed, path=str(path))
            continue
        frame = pd.read_parquet(path)
        check_frame(frame, path, algo, task, mode, None, (seed,))
        store.receipts[key] = row
        if mode in EXTERNAL:
            store.external.setdefault((algo, task, mode), {})[seed] = level_means(frame, LEVELS[mode])
            continue
        check_grid(frame, path, task, store, sources.expected_cells)
        values = seed_values(frame, mode)
        if seed not in values:
            raise ValueError(f"{path}: no episodes of training seed {seed}")
        known = store.evaluation(algo, task, mode)
        if seed not in known or not known[seed]["source"].startswith("archived:"):
            store.evaluations.setdefault((algo, task, mode), {})[seed] = dict(
                metrics=values[seed], source=f"analysis:{row['episodes_file']}")
    # the receipts the tables expect for every checkpoint that has an archived evaluation
    for arm in arms:
        for task in TASKS:
            seeds = sorted({seed for mode in arm.modes for seed in store.evaluation(arm.algo, task, mode)})
            for seed in seeds:
                for mode in arm.analysis_modes:
                    if (arm.algo, task, seed, mode) not in store.receipts:
                        store.gap("analysis", arm.algo, task, mode, seed)


def load_decode(store: Store, sources: Sources, arms) -> None:
    root = sources.analysis
    rows = {}
    manifest = read_jsonl(root / "z_decode_manifest.jsonl", store)
    if manifest is None:
        store.note("analysis", f"{root / 'z_decode_manifest.jsonl'} is absent")
    elif not manifest:
        store.note("analysis", f"{root / 'z_decode_manifest.jsonl'} is empty "
                               "(still being generated?)")
    else:
        for row in manifest:
            try:
                rows[(row["algo"], row["task"], int(row["train_seed"]))] = row
            except (KeyError, TypeError, ValueError) as err:
                store.note("analysis", f"z_decode_manifest.jsonl: unreadable row skipped ({err})")
    for path in sorted(root.glob("*/*/seed*/z_decode.json")):  # written before the manifest
        algo, task, folder = path.parts[-4], path.parts[-3], path.parts[-2]
        if not folder.startswith("seed") or not folder[4:].isdigit():
            continue
        seed = int(folder[4:])
        if (algo, task, seed) in rows:
            continue
        try:
            rows[(algo, task, seed)] = read_json(path)
        except (OSError, ValueError) as err:
            store.note("analysis", f"{path}: unreadable ({err})")
    store.decode = rows
    for arm in arms:
        for task in TASKS:
            for seed in sorted({seed for mode in arm.modes for seed in store.evaluation(arm.algo, task, mode)}):
                if (arm.algo, task, seed) not in rows:
                    store.gap("decodability", arm.algo, task, "z_decode", seed)


def parse_probe_log(path: Path):
    """Rows of the RMA encoder-probe evidence log, one per (task, seed)."""
    if not path.is_file():
        return None
    rows = []
    with path.open(encoding="utf-8", errors="replace") as handle:
        for line in handle:
            match = PROBE_LINE.match(line)
            if match:
                rows.append(dict(task=match["task"], seed=int(match["seed"]), step=int(match["step"]),
                                 **{name: float(match[name]) for name in ("train", "wide", "shuffle")}))
    return rows


# --------------------------------------------------------------------------- #
# statistics                                                                   #
# --------------------------------------------------------------------------- #
def contrast(left, right, metric, same_checkpoint, seeds=None, **labels):
    """One comparison of two evaluations (each {seed: {metrics}}).

    Independently trained arms (`same_checkpoint` False) get the Welch test on their
    own seeds; two evaluations of the same checkpoint get the paired test on the seeds
    both have.  `seeds` restricts both sides (a seed-matched baseline).  Fewer than two
    seeds on a side leaves the test empty; nothing is invented.
    """
    left_series, right_series = series(left, metric, seeds), series(right, metric, seeds)
    if same_checkpoint:
        common = sorted(set(left_series) & set(right_series))
        left_series = {seed: left_series[seed] for seed in common}
        right_series = {seed: right_series[seed] for seed in common}
    row = dict(metric=metric, same_checkpoint=same_checkpoint,
               left_n=len(left_series), right_n=len(right_series),
               left_seeds=sorted(left_series), right_seeds=sorted(right_series),
               left_values=[left_series[seed] for seed in sorted(left_series)],
               right_values=[right_series[seed] for seed in sorted(right_series)],
               left_mean=float(np.mean(list(left_series.values()))) if left_series else None,
               right_mean=float(np.mean(list(right_series.values()))) if right_series else None,
               difference=None, ci_low=None, ci_high=None, t=None, df=None, p=None, p_holm=None,
               rejected=None, test=None, small_sample=None, n=None, per_seed=None, differences=None,
               reason=None, **labels)
    if left_series and right_series:
        row["difference"] = row["left_mean"] - row["right_mean"]
    if same_checkpoint and left_series:
        row["differences"] = {seed: left_series[seed] - right_series[seed] for seed in sorted(left_series)}
        row["per_seed"] = list(row["differences"].values())
    if not left_series or not right_series:
        row["reason"] = "no data on one side"
    elif len(left_series) < 2 or len(right_series) < 2:
        row["reason"] = (f"needs at least two seeds per side (left {len(left_series)}, "
                         f"right {len(right_series)})")
    else:
        try:
            outcome = S.compare(row["left_values"], row["right_values"], same_checkpoint)
        except ValueError as err:
            row["reason"] = str(err)
        else:
            row.update({name: outcome[name] for name in (
                "difference", "ci_low", "ci_high", "t", "df", "p", "test") if name in outcome})
            row.update(n=outcome.get("n"), per_seed=outcome.get("per_seed"))
    row["small_sample"] = min(len(left_series), len(right_series)) < S.MIN_BOOTSTRAP_SEEDS \
        if left_series and right_series else None
    return row


def holm_family(rows, suffix=""):
    """Holm over the p-values of `rows`; the adjusted p and the rejection are stored on each row
    (None for a row without a test)."""
    for row in rows:
        row["p_holm" + suffix], row["rejected" + suffix] = None, None
    with_p = [row for row in rows if row.get("p") is not None]
    if with_p:
        result = S.holm([row["p"] for row in with_p])
        for row, adjusted, rejected in zip(with_p, result["adjusted"], result["rejected"]):
            row["p_holm" + suffix], row["rejected" + suffix] = adjusted, bool(rejected)
    return len(with_p)


def holm_over(rows):
    """Holm over every p-value of one table: the table's own family."""
    return holm_family(rows)


def secondary_effects(left, right, same_checkpoint, seeds=None):
    """The other metrics of a primary comparison: difference and interval only."""
    return {metric: contrast(left, right, metric, same_checkpoint, seeds)
            for metric in (*SECONDARY, "episode_length")}


def evaluation_summary(evaluation, metric=PRIMARY, seeds=None):
    """Per-seed values of one evaluation, their number and their mean."""
    values = series(evaluation, metric, seeds)
    return dict(seeds=sorted(values), n=len(values),
                values=[values[seed] for seed in sorted(values)],
                mean=float(np.mean(list(values.values()))) if values else None)


def arm_summary(store: Store, algo, task, mode, seeds=None, **labels):
    return dict(algo=algo, task=task, mode=mode, label=labels.pop("label", algo),
                **evaluation_summary(store.evaluation(algo, task, mode), seeds=seeds), **labels)


# --------------------------------------------------------------------------- #
# table 1 of the conventions: the existing tables                              #
# --------------------------------------------------------------------------- #
def reference_means(store: Store):
    rows = []
    for algo, label, mode in (("sr_full", "Full", "betamin"), ("rma", "original RMA", "primary")):
        for task in TASKS:
            for subset, seeds in (("all archived seeds", None), ("seeds 0-2", ABLATION_SEEDS)):
                rows.append(arm_summary(store, algo, task, mode, seeds, label=label, subset=subset))
    return rows


def existing_full_vs_rma(store: Store):
    rows = []
    for metric in METRICS:
        for task in TASKS:
            rows.append(contrast(store.evaluation("sr_full", task, "betamin"),
                                 store.evaluation("rma", task, "primary"), metric, False,
                                 arm="Full", contrast="Full − original RMA", task=task))
    family = holm_over(rows)
    # the primary metric alone, for readers who take the six other metrics as secondary
    within = holm_family([row for row in rows if row["metric"] == PRIMARY], "_within_metric")
    deltas = {}
    for task in TASKS:
        left = series(store.evaluation("sr_full", task, "betamin"), PRIMARY)
        right = series(store.evaluation("rma", task, "primary"), PRIMARY)
        common = sorted(set(left) & set(right))
        if common:
            deltas[task] = [left[seed] - right[seed] for seed in common]
    return dict(rows=rows, holm_n=family, holm_within_metric_n=within, test="welch",
                stratified_bootstrap=S.stratified_bootstrap(deltas) if len(deltas) == len(TASKS) else None,
                per_task_mean_difference={task: float(np.mean(values)) for task, values in deltas.items()},
                arm_summary={algo: [arm_summary(store, algo, task, mode) for task in TASKS]
                             for algo, mode in (("sr_full", "betamin"), ("rma", "primary"))})


def existing_ablation(store: Store):
    rows = []
    for algo, label in ABLATIONS:
        for task in TASKS:
            left, right = store.evaluation(algo, task, "betamin"), store.evaluation("sr_full", task, "betamin")
            row = contrast(left, right, PRIMARY, False, ABLATION_SEEDS, arm=label, algo=algo,
                           contrast=f"{label} − Full", task=task, left_title=label, right_title="Full")
            row["secondary"] = secondary_effects(left, right, False, ABLATION_SEEDS)
            rows.append(row)
    arms = [arm_summary(store, algo, task, "betamin", ABLATION_SEEDS)
            for algo in ("sr_full_nodyn", "sr_full_noprobe", "sr_full") for task in TASKS]
    return dict(rows=rows, holm_n=holm_over(rows), test="welch", seeds=list(ABLATION_SEEDS),
                arm_summary=arms)


def existing_rma_plus(store: Store):
    welch, paired, arms = [], [], []
    for task in TASKS:
        beta1, betamin = (store.evaluation("sr_rma_plus", task, mode) for mode in ("beta1", "betamin"))
        seeds = sorted(series(beta1, PRIMARY))
        for right_algo, right_mode, label in (("sr_full", "betamin", "Full"),
                                              ("rma", "primary", "original RMA")):
            right = store.evaluation(right_algo, task, right_mode)
            row = contrast(beta1, right, PRIMARY, False, seeds, arm="RMA+", algo="sr_rma_plus",
                           contrast=f"RMA+ − {label}", task=task, left_title="RMA+", right_title=label)
            row["secondary"] = secondary_effects(beta1, right, False, seeds)
            welch.append(row)
        row = contrast(beta1, betamin, PRIMARY, True, arm="RMA+", algo="sr_rma_plus",
                       contrast="RMA+ beta1 − betamin", task=task,
                       left_title="beta1", right_title="betamin")
        row["secondary"] = secondary_effects(beta1, betamin, True)
        paired.append(row)
        arms += [arm_summary(store, "sr_rma_plus", task, mode, label=title)
                 for mode, title in (("beta1", "RMA+ beta1"), ("betamin", "RMA+ betamin"))]
        arms += [arm_summary(store, algo, task, mode, seeds, label=title)
                 for algo, mode, title in (("sr_full", "betamin", "Full, same seeds"),
                                           ("rma", "primary", "original RMA, same seeds"))]
    return dict(welch=welch, paired=paired, holm_n=holm_over(welch + paired), arm_summary=arms)


def sign_counts(row):
    """(positive, negative) per-seed differences left − right over the seed numbers both have."""
    right = dict(zip(row["right_seeds"], row["right_values"]))
    diffs = [value - right[seed] for seed, value in zip(row["left_seeds"], row["left_values"])
             if seed in right]
    return sum(value > 0 for value in diffs), sum(value < 0 for value in diffs)


def statements(tables):
    """Earlier statements re-evaluated under the conventions; every verdict is computed."""
    out = []

    def add(name, text, holds=None, **details):
        out.append(dict(id=name, text=text, holds=holds, **details))

    for row in tables["full_vs_rma"]["rows"]:
        if row["metric"] == PRIMARY:
            interval = f"[{fmt(row['ci_low'])}, {fmt(row['ci_high'])}]"
            add("full_beats_original_rma",
                f"Full − original RMA on {row['task']} ({row['left_n']} vs {row['right_n']} training "
                f"seeds, Welch): difference {fmt_signed(row['difference'])}, 95% t interval {interval}, "
                f"raw p {fmt_p(row['p'])}; Holm-adjusted p {fmt_p(row['p_holm'])} over the "
                f"{tables['full_vs_rma']['holm_n']} pairs of table 1 "
                f"({'rejected' if row['rejected'] else 'not rejected'} at 0.05) and "
                f"{fmt_p(row['p_holm_within_metric'])} over the three tasks of the primary metric "
                f"alone ({'rejected' if row['rejected_within_metric'] else 'not rejected'}).",
                bool(row["rejected"]), task=row["task"], difference=row["difference"], p=row["p"],
                p_holm=row["p_holm"], p_holm_within_metric=row["p_holm_within_metric"],
                rejected_within_metric=row["rejected_within_metric"])
    readings = {"nodyn": "no consistent directional effect of removing the next-step prediction "
                         "supervision",
                "noprobe": "a consistent loss from removing the mass/friction probe supervision"}
    for algo, label in ABLATIONS:
        rows = [row for row in tables["ablation_vs_full"]["rows"] if row["arm"] == label]
        parts = []
        for row in rows:
            if row["difference"] is None:
                parts.append(f"{row['task']} no data")
                continue
            positive, negative = sign_counts(row)
            parts.append(f"{row['task']} {fmt_signed(row['difference'])} "
                         f"[{fmt(row['ci_low'])}, {fmt(row['ci_high'])}], seeds positive/negative "
                         f"{positive}/{negative}, p {fmt_p(row['p'])}")
        tested = [row for row in rows if row["test"]]
        known = [row for row in rows if row["difference"] is not None]
        if label == "nodyn":
            holds = all(row["ci_low"] <= 0 <= row["ci_high"] for row in tested) if tested else None
            verdict = ("every Welch interval covers zero, as stated" if holds else
                       "not every Welch interval covers zero" if tested else
                       "no task has enough seeds to test")
        else:
            holds = all(sign_counts(row)[0] == 0 and row["difference"] < 0 for row in known) \
                if known else None
            verdict = ("every seed of every task is negative, as stated" if holds else
                       "not every seed of every task is negative" if known else
                       "no task has enough seeds to test")
        rejected = [row["task"] for row in rows if row["rejected"]]
        add(f"ablation_{label}",
            f"{label} − Full (seeds 0–2, Welch): {'; '.join(parts)}. The earlier reading was "
            f"'{readings[label]}': {verdict}; {len(rejected)}/{len(rows)} contrasts rejected after "
            f"Holm. The earlier table paired the two arms by seed number; they are independent "
            f"trainings, so that pairing is descriptive only and the intervals above are Welch's.",
            holds, rejected=rejected)
    for row in tables["rma_plus"]["paired"]:
        per_seed = " / ".join(fmt_signed(value) for value in (row["differences"] or {}).values())
        if row["difference"] is None:
            add("rma_plus_beta_interval", f"RMA+ beta=1 − beta=0.25 on {row['task']}: no archived "
                "pair on this machine; the statement cannot be evaluated.", task=row["task"])
        elif row["test"] is None:
            add("rma_plus_beta_interval", f"RMA+ beta=1 − beta=0.25 on {row['task']}: "
                f"{row['reason']} (per-seed difference {per_seed}); no interval and no p-value are "
                "reported.", task=row["task"])
        else:
            excludes = row["ci_low"] > 0 or row["ci_high"] < 0
            add("rma_plus_beta_interval",
                f"RMA+ beta=1 − beta=0.25 on {row['task']}, the same {row['n']} checkpoints (paired "
                f"t): difference {fmt_signed(row['difference'])}, per-seed differences {per_seed}, 95% "
                f"t interval [{fmt(row['ci_low'])}, {fmt(row['ci_high'])}], t({fmt_df(row['df'])}) = "
                f"{fmt_t(row['t'])}, raw p {fmt_p(row['p'])}, Holm-adjusted p {fmt_p(row['p_holm'])}. "
                f"The interval {'excludes' if excludes else 'includes'} zero, so the earlier statement "
                f"({PRIOR_RMA_PLUS}) is {'consistent with' if excludes else 'not supported by'} the "
                f"paired t test.", excludes, task=row["task"])
    for row in tables["rma_plus"]["welch"]:
        if row["difference"] is None:
            add("rma_plus_vs_baseline", f"{row['contrast']} on {row['task']}: no RMA+ checkpoint on "
                "this machine; no test.", task=row["task"])
        elif row["test"] is None:
            add("rma_plus_vs_baseline", f"{row['contrast']} on {row['task']}: difference "
                f"{fmt_signed(row['difference'])} from {row['left_n']} RMA+ seed(s); no test "
                f"({row['reason']}).", task=row["task"])
        else:
            add("rma_plus_vs_baseline",
                f"{row['contrast']} on {row['task']} (Welch, {row['left_n']} vs {row['right_n']} "
                f"seeds): difference {fmt_signed(row['difference'])}, 95% t interval "
                f"[{fmt(row['ci_low'])}, {fmt(row['ci_high'])}], raw p {fmt_p(row['p'])}, "
                f"Holm-adjusted p {fmt_p(row['p_holm'])}; "
                f"{'rejected' if row['rejected'] else 'not rejected'} after Holm.",
                bool(row["rejected"]))
    small = [row for group in (tables["ablation_vs_full"]["rows"], tables["rma_plus"]["welch"],
                               tables["rma_plus"]["paired"]) for row in group if row["small_sample"]]
    add("small_samples", f"{len(small)} contrasts of the tables above rest on fewer than five "
        "training seeds; they are reported with their per-seed values and a t interval, without any "
        "bootstrap or percentile interval.", n_contrasts=len(small))
    return out


def existing_tables(store: Store):
    tables = dict(reference=reference_means(store), full_vs_rma=existing_full_vs_rma(store),
                  ablation_vs_full=existing_ablation(store), rma_plus=existing_rma_plus(store))
    tables["statements"] = statements(tables)
    return tables


# --------------------------------------------------------------------------- #
# the supplementary tables                                                     #
# --------------------------------------------------------------------------- #
def deployment_table(store: Store, arms):
    groups, rows = [], []
    for arm in arms:
        if arm.algo == "sr_rma_plus":
            continue
        for task in TASKS:
            cells = {mode: store.evaluation(arm.algo, task, mode) for mode in DEPLOYMENT}
            if not any(cells.values()):
                continue
            groups.append(dict(arm=arm.label, algo=arm.algo, task=task,
                               summaries={mode: evaluation_summary(evaluation)
                                          for mode, evaluation in cells.items()}))
            for left, right in (("betamin", "beta1"), ("gated", "betamin")):
                row = contrast(cells[left], cells[right], PRIMARY, True, arm=arm.label, algo=arm.algo,
                               task=task, contrast=f"{left} − {right}", left_title=left, right_title=right)
                row["secondary"] = secondary_effects(cells[left], cells[right], True)
                rows.append(row)
    return dict(rows=rows, holm_n=holm_over(rows), groups=groups)


def interventions_table(store: Store, arms):
    groups, rows, variance = [], [], []
    for arm in arms:
        for task in TASKS:
            receipts = {(seed, mode): row for (algo, t, seed, mode), row in store.receipts.items()
                        if algo == arm.algo and t == task and mode in INTERVENTIONS}
            if not receipts:
                continue
            normal, rules = {}, {}
            for (seed, _mode), receipt in sorted(receipts.items()):
                base = receipt.get("base_mode") or store.rule(arm.algo, task, seed)
                evaluation = store.evaluation(arm.algo, task, base) if base else {}
                if seed in evaluation:
                    normal[seed], rules[seed] = evaluation[seed], base
                if base and base != store.rule(arm.algo, task, seed):
                    store.note("analysis",
                        f"{arm.algo} {task} seed{seed}: {', '.join(sorted(m for s, m in receipts if s == seed))} "
                        f"were evaluated under {base!r}; the checkpoint's own rule is "
                        f"{store.rule(arm.algo, task, seed)!r}")
            cells = {"normal": normal,
                     **{mode: store.evaluation(arm.algo, task, mode) for mode in INTERVENTIONS}}
            groups.append(dict(arm=arm.label, algo=arm.algo, task=task,
                               summaries={name: evaluation_summary(evaluation)
                                          for name, evaluation in cells.items()},
                               rules=sorted(set(rules.values()))))
            for mode in INTERVENTIONS:
                row = contrast(cells[mode], normal, PRIMARY, True, arm=arm.label, algo=arm.algo,
                               task=task, contrast=f"{mode} − normal", left_title=mode, right_title="normal")
                row["secondary"] = secondary_effects(cells[mode], normal, True)
                rows.append(row)
            spread = {}
            for (_seed, _mode), receipt in receipts.items():  # same measurement for the four modes
                value = (receipt.get("z") or {}).get("between_cell_variance")
                if value is not None:
                    spread.setdefault(_seed, value)
                if (receipt.get("z") or {}).get("fallback_cells"):
                    store.note("analysis", f"{arm.algo} {task} seed{receipt['train_seed']} "
                                       f"{receipt['eval_mode']}: {receipt['z']['fallback_cells']} "
                                       "cells fell back to another z")
            variance.append(dict(arm=arm.label, algo=arm.algo, task=task, seeds=sorted(spread),
                                 n=len(spread), values=[spread[seed] for seed in sorted(spread)],
                                 mean=float(np.mean(list(spread.values()))) if spread else None))
    return dict(rows=rows, holm_n=holm_over(rows), groups=groups, between_cell_variance=variance)


def decodability_table(store: Store):
    groups = {}
    for (algo, task, seed), row in sorted(store.decode.items()):
        groups.setdefault((algo, task), []).append((seed, row))

    def average(members, getter):
        values = [getter(row) for _, row in members]
        values = [value for value in values if value is not None and math.isfinite(value)]
        return float(np.mean(values)) if values else None

    rows = []
    for (algo, task), members in sorted(groups.items()):
        def ridge(row, name):
            entry = (row.get("ridge_r2") or {}).get(name)
            return entry.get("test_r2_mean") if isinstance(entry, dict) else None

        def head(row, name):
            return (row.get("probe_head_r2") or {}).get(name)

        trained = [bool(row.get("probe_trained")) for _, row in members]
        rows.append(dict(
            algo=algo, task=task, seeds=[seed for seed, _ in members], n_seeds=len(members),
            probe_trained=all(trained),
            flag="" if all(trained) else "probe head untrained (lambda_probe = 0): its R² is not informative"
            if not any(trained) else "probe head trained for some seeds only",
            between_variance_fraction=average(members, lambda row: row.get("between_variance_fraction")),
            ridge_r2={name: average(members, lambda row: ridge(row, name))
                      for name in ("all", "in_range", "out_of_range")},
            probe_head_r2={name: average(members, lambda row: head(row, name))
                           for name in ("mass", "friction", "mean")},
            samples=average(members, lambda row: row.get("samples")),
            base_modes=sorted({str(row.get("base_mode")) for _, row in members})))
    return rows


def external_tables(store: Store):
    groups = []
    for (algo, task, family), per_seed in sorted(store.external.items()):
        seeds = sorted(per_seed)
        common = sorted(set.intersection(*[set(per_seed[seed]) for seed in seeds])) if seeds else []
        for seed in seeds:
            if set(per_seed[seed]) != set(common):
                store.note("analysis", f"{algo} {task} seed{seed} {family}: perturbation levels differ "
                                   "from the other seeds")
        groups.append(dict(
            algo=algo, task=task, family=family, seeds=seeds, n_seeds=len(seeds),
            levels=[list(level) for level in common],
            cells=[dict(level=list(level), n_seeds=len(seeds),
                        mean=float(np.mean([per_seed[seed][level] for seed in seeds])))
                   for level in common],
            rules=sorted({store.receipts[(algo, task, seed, family)].get("base_mode") for seed in seeds}
                         - {None}),
            primary_rules=sorted({store.rule(algo, task, seed) for seed in seeds} - {None})))
        rules = groups[-1]["rules"]
        if rules and rules != groups[-1]["primary_rules"]:
            store.note("analysis", f"{algo} {task} {family}: evaluated under {', '.join(rules)}; the "
                       f"checkpoints' own evaluation rule is {', '.join(groups[-1]['primary_rules']) or 'unknown'}")
        nominal = NOMINAL_LEVEL[family]
        for seed in seeds:
            rule = store.receipts[(algo, task, seed, family)].get("base_mode")
            reference = series(store.evaluation(algo, task, rule), "nominal").get(seed) if rule else None
            if nominal in per_seed[seed] and reference is not None and \
                    abs(reference - per_seed[seed][nominal]) > 1e-6:
                store.note("analysis",
                    f"{algo} {task} seed{seed} {family}: all-nominal cell return "
                    f"{per_seed[seed][nominal]:.3f} differs from the archived nominal return "
                    f"under {rule} ({reference:.3f})")
    return groups


def rma_sensitivity(sources: Sources, store: Store):
    rows = parse_probe_log(sources.probe_log)
    if rows is None:
        store.gap("probe_log", "rma", None, "rma_encoder_probe.log", None, path=str(sources.probe_log))
        return dict(source=str(sources.probe_log), per_seed=[], per_task=[])
    per_task = []
    for task in sorted({row["task"] for row in rows}):
        members = [row for row in rows if row["task"] == task]
        per_task.append(dict(
            task=task, n=len(members), seeds=[row["seed"] for row in members],
            steps=sorted({row["step"] for row in members}),
            **{name: float(np.mean([row[name] for row in members]))
               for name in ("train", "wide", "shuffle")}))
    return dict(source=str(sources.probe_log), per_seed=rows, per_task=per_task)


def aggregate_gaps(gaps):
    grouped = {}
    for gap in gaps:
        grouped.setdefault((gap["kind"], gap["algo"], gap["task"]), {}).setdefault(gap["mode"], set())
        if gap["seed"] is not None:
            grouped[(gap["kind"], gap["algo"], gap["task"])][gap["mode"]].add(gap["seed"])
    out = []
    for (kind, algo, task), modes in sorted(grouped.items(), key=lambda item: (item[0][0], str(item[0][1]), str(item[0][2]))):
        out.append(dict(kind=kind, algo=algo, task=task,
                        modes={mode: sorted(seeds) for mode, seeds in sorted(modes.items())}))
    return out


def build(sources: Sources):
    store = Store()
    arms = arms_of(sources)
    load_archived(store, sources, arms)
    load_analysis(store, sources, arms)
    load_decode(store, sources, arms)
    result = dict(
        generated_at=timestamp(), code=code_identity(),
        sources={item.name: getattr(sources, item.name) for item in fields(Sources)},
        conventions=dict(primary=PRIMARY, metrics=list(METRICS), independent_arms="welch",
                         same_checkpoint="paired", min_bootstrap_seeds=S.MIN_BOOTSTRAP_SEEDS,
                         alpha=S.ALPHA, holm="over all (task x contrast) pairs of each table",
                         ablation_seeds=list(ABLATION_SEEDS)),
        existing_tables=existing_tables(store), deployment=deployment_table(store, arms),
        interventions=interventions_table(store, arms), decodability=decodability_table(store),
        external=external_tables(store), rma_sensitivity=rma_sensitivity(sources, store),
        gaps=aggregate_gaps(store.gaps), anomalies=list(store.notes))
    return plain(result)




# --------------------------------------------------------------------------- #
# rendering                                                                    #
# --------------------------------------------------------------------------- #
def header_lines(result, title):
    code = result.get("code") or {}
    identity = ""
    if "commit" in code:
        identity = f" (commit {code['commit'][:8]}" + (", uncommitted changes)" if code.get("code_dirty") else ")")
    sources = result["sources"]
    return [f"# {title}", "",
            f"Generated {result['generated_at']} by `tools/phase_a_report.py`{identity}.", "",
            f"Archived evaluations: {sources['full_root']}, {sources['abl_root']}, "
            f"{sources['rmap_root']}, {sources['rma_root']}.", "",
            "* `full` is the mean over grid cells of the per-cell mean return, one value per training "
            "seed; `ood` and `in_range` restrict the cells to those outside/inside the training "
            "range, `nominal` is the nominal condition, `worst10` the worst tenth of the cells, "
            "`termination_rate` the fraction of terminated episodes.",
            "* Two independently trained arms: Welch test with a 95% t interval (pairing them by "
            "seed number is descriptive only). Two evaluations of the same checkpoint: paired t "
            "test over the training seeds, with the per-seed differences.",
            "* Below five training seeds no bootstrap or percentile interval is printed; the "
            "per-seed values are printed instead.",
            "* Holm's adjustment is applied inside each table over all (task × contrast) pairs; "
            "the adjusted p is printed next to the raw p.",
            f"* {MISSING} marks absent data; every absence is listed under Gaps at the end."]


def effect_cells(row, metric):
    """difference, interval, t (df), raw p, Holm p -- or dashes where there is no test."""
    if row["difference"] is None:
        return [MISSING] * 5
    if row["test"] is None:
        return [fmt_metric_signed(metric, row["difference"]), MISSING, MISSING, MISSING, MISSING]
    return [fmt_metric_signed(metric, row["difference"]),
            f"[{fmt_metric(metric, row['ci_low'])}, {fmt_metric(metric, row['ci_high'])}]",
            f"{fmt_t(row['t'])} ({fmt_df(row['df'])})", fmt_p(row["p"]), fmt_p(row["p_holm"])]


def effect_text(effect, metric):
    if effect["difference"] is None:
        return MISSING
    if effect["test"] is None:
        return f"{fmt_metric_signed(metric, effect['difference'])} (no test)"
    return (f"{fmt_metric_signed(metric, effect['difference'])} "
            f"[{fmt_metric(metric, effect['ci_low'])}, {fmt_metric(metric, effect['ci_high'])}]")


def per_seed_text(row):
    if row["same_checkpoint"]:
        if not row["differences"]:
            return MISSING
        return "Δ " + " / ".join(fmt_signed(value) for value in row["differences"].values())
    if not row["small_sample"]:
        return MISSING
    parts = [f"{row.get(side + '_title', side)} " + join_seeds(row[side + "_values"])
             for side in ("left", "right") if row[side + "_values"]]
    return " · ".join(parts) or MISSING


def contrast_table(rows):
    body = [[row["arm"], row["contrast"], row["task"], mean_cell(row["left_mean"], row["left_n"]),
             mean_cell(row["right_mean"], row["right_n"]), *effect_cells(row, row["metric"]),
             per_seed_text(row)] for row in rows]
    return table(["arm", "contrast", "task", "left mean (n)", "right mean (n)", "difference",
                  "95% t interval", "t (df)", "p", "p Holm", "per-seed"], body)


def untested_lines(rows):
    return [f"- No test for {row['arm']} / {row['contrast']} / {row['task']}"
            f"{' / ' + row['metric'] if row['metric'] != PRIMARY else ''}: {row['reason']}."
            for row in rows if row["difference"] is not None and row["test"] is None]


def holm_note(rows, what):
    count = sum(1 for row in rows if row.get("p") is not None)
    rejected = sum(1 for row in rows if row.get("rejected"))
    return (f"Holm over all {count} (task × contrast) pairs with a test in this table "
            f"({what}); {rejected} rejected at 0.05 after adjustment.")


def secondary_table(rows, note):
    body = [[row["arm"], row["contrast"], row["task"],
             *(effect_text(row["secondary"][metric], metric) for metric in SECONDARY)]
            for row in rows]
    return [note, "", *table(["arm", "contrast", "task", *SECONDARY], body)]


def with_per_seed(summary_):
    """mean (n), with the per-seed values inside the parentheses below five seeds."""
    if not summary_ or not summary_["n"]:
        return MISSING
    if summary_["n"] < S.MIN_BOOTSTRAP_SEEDS:
        return f"{fmt(summary_['mean'])} (n={summary_['n']}: {join_seeds(summary_['values'])})"
    return f"{fmt(summary_['mean'])} (n={summary_['n']})"


def summary_table(groups, columns):
    body = [[group["arm"], group["task"],
             *(with_per_seed(group["summaries"][key]) for key, _ in columns)] for group in groups]
    return table(["arm", "task", *(title for _, title in columns)], body)


def per_seed_table(groups, columns):
    body = []
    for group in groups:
        seeds = sorted({seed for key, _ in columns for seed in group["summaries"][key]["seeds"]})
        for seed in seeds:
            body.append([group["arm"], group["task"], seed, *(
                fmt(dict(zip(group["summaries"][key]["seeds"], group["summaries"][key]["values"])).get(seed))
                for key, _ in columns)])
    return table(["arm", "task", "seed", *(title for _, title in columns)], body)


def reference_table(rows):
    body = []
    for algo, subset, title in (("sr_full", "all archived seeds", "Full, all archived seeds"),
                                ("sr_full", "seeds 0-2", "Full, seeds 0–2"),
                                ("rma", "all archived seeds", "original RMA, all archived seeds"),
                                ("rma", "seeds 0-2", "original RMA, seeds 0–2")):
        by_task = {row["task"]: row for row in rows if row["algo"] == algo and row["subset"] == subset}
        body.append([title, *(with_per_seed(by_task[task]) if task in by_task else MISSING
                              for task in TASKS)])
    return table(["arm", *TASKS], body)


def gap_lines(result, archived_only=False):
    """The gaps of a file and the data notes of the same scope (the existing tables rest on
    archived evaluations only; the supplementary tables also use the analysis receipts)."""
    lines = ["## Gaps", ""]
    gaps = [gap for gap in result["gaps"] if not archived_only or gap["kind"] == "archived"]
    if not gaps:
        lines.append("None.")
    for gap in gaps:
        modes = "; ".join(f"{mode}: seeds {', '.join(map(str, seeds))}" if seeds else f"{mode}: absent"
                          for mode, seeds in gap["modes"].items())
        where = "/".join(str(part) for part in (gap["algo"], gap["task"]) if part is not None)
        lines.append(f"- {GAP_KIND[gap['kind']]} — {where}: {modes}.")
    notes = [note["text"] for note in result["anomalies"]
             if not archived_only or note["scope"] == "archived"]
    if notes:
        lines += ["", "Data notes (not errors):", "", *(f"- {note}" for note in notes)]
    return lines + [""]


def external_label(group):
    label = f"{group['algo']} (n={group['n_seeds']})"
    if group["rules"] and group["rules"] != group["primary_rules"]:
        label += f" [evaluated under {', '.join(group['rules'])}]"
    return label


def external_cell(group, level):
    cell = next((item for item in group["cells"] if tuple(item["level"]) == level), None)
    if cell is None:
        return MISSING
    return fmt(cell["mean"]) + (" *" if tuple(level) == NOMINAL_LEVEL[group["family"]] else "")


def render_existing(result) -> str:
    tables = result["existing_tables"]
    lines = header_lines(result, "Phase A — existing tables under the attribution conventions")
    lines += ["", "## Reference means of `full`", "",
              "Mean over training seeds of the full-grid return, each arm under its own evaluation "
              "rule (Full: beta = 0.25).", "", *reference_table(tables["reference"])]
    full_rows = tables["full_vs_rma"]["rows"]
    body = [[row["metric"], row["task"], mean_cell(row["left_mean"], row["left_n"], row["metric"]),
             mean_cell(row["right_mean"], row["right_n"], row["metric"]),
             *effect_cells(row, row["metric"])] for row in full_rows]
    lines += ["## 1. Full vs original RMA (five training seeds each, Welch)", "",
              "difference = Full − original RMA.", "",
              *table(["metric", "task", "Full mean (n)", "original RMA mean (n)", "difference",
                      "95% t interval", "t (df)", "p", "p Holm"], body),
              holm_note(full_rows, "3 tasks × 7 metrics"), "",
              *untested_lines(full_rows), ""]
    within = [row for row in full_rows if row["metric"] == PRIMARY]
    lines += ["Holm over the three tasks of the primary metric alone: "
              + "; ".join(f"{row['task']} {fmt_p(row['p_holm_within_metric'])}" for row in within)
              + f"; {sum(1 for row in within if row['rejected_within_metric'])} of {len(within)} "
              "rejected at 0.05.", ""]
    boot = tables["full_vs_rma"]["stratified_bootstrap"]
    if boot:
        per_task = ", ".join(f"{task} {fmt(value)}" for task, value in
                             tables["full_vs_rma"]["per_task_mean_difference"].items())
        lines += [f"Mean over the three tasks of the per-task mean difference of `full` ({per_task}): "
                  f"{fmt(boot['estimate'])}, stratified bootstrap 95% interval "
                  f"[{fmt(boot['ci_low'])}, {fmt(boot['ci_high'])}] ({boot['n_bootstrap']:,} "
                  "resamples of the seeds inside every task; reported because every task has five "
                  "seeds).", ""]
    body = []
    for position, task in enumerate(TASKS):
        left = tables["full_vs_rma"]["arm_summary"]["sr_full"][position]
        right = tables["full_vs_rma"]["arm_summary"]["rma"][position]
        other = dict(zip(right["seeds"], right["values"]))
        for seed, value in zip(left["seeds"], left["values"]):
            body.append([task, seed, fmt(value), fmt(other.get(seed))])
        body.append([task, f"mean / IQM over {left['n']} and {right['n']} seeds",
                     f"{fmt(left['mean'])} / {fmt(S.iqm(left['values']) if left['n'] >= 2 else None)}",
                     f"{fmt(right['mean'])} / {fmt(S.iqm(right['values']) if right['n'] >= 2 else None)}"])
    lines += ["Per-seed values of `full`.", "", *table(["task", "seed", "Full", "original RMA"], body)]

    abl = tables["ablation_vs_full"]
    body = [["Full (seeds 0–2)" if entry["algo"] == "sr_full" else entry["label"], entry["task"],
             with_per_seed(entry)] for entry in abl["arm_summary"]]
    lines += ["## 2. Ablations vs Full (training seeds 0–2, Welch)", "",
              "Full is restricted to the seeds of the ablations. The arms are independent trainings, "
              "so the test is Welch's; pairing them by seed number is descriptive only.", "",
              *table(["arm", "task", "full, mean over seeds"], body),
              *contrast_table(abl["rows"]), *untested_lines(abl["rows"]),
              holm_note(abl["rows"], "3 tasks × 2 contrasts"), "",
              *secondary_table(abl["rows"], "Other metrics of the same contrasts "
                              "(ablation − Full: difference [95% t interval]).")]
    plus = tables["rma_plus"]
    body = [[entry["label"], entry["task"], with_per_seed(entry)] for entry in plus["arm_summary"]]
    lines += ["## 3. RMA+ (only where at least two seeds exist on this machine)", "",
              "### 3a. RMA+ (beta = 1) vs Full and vs original RMA — Welch", "",
              "Full and original RMA are restricted to the seeds RMA+ has on the task.", "",
              *table(["arm", "task", "full, mean over seeds"], body), *contrast_table(plus["welch"]),
              "### 3b. RMA+ beta = 1 vs beta = 0.25 on the same checkpoints — paired", "",
              *contrast_table(plus["paired"]), *untested_lines(plus["paired"]),
              holm_note(plus["welch"] + plus["paired"], "the tasks and contrasts with a test"), "",
              *secondary_table(plus["welch"] + plus["paired"],
                               "Other metrics of the same contrasts (difference [95% t interval]).")]
    lines += ["## Statements to correct", "",
              "Every verdict below is computed from the data under the conventions above.", "",
              *(f"- {item['text']}" for item in tables["statements"]), "",
              *gap_lines(result, archived_only=True)]
    return "\n".join(lines)


def render_report(result) -> str:
    lines = header_lines(result, "Phase A — supplementary evaluations of the frozen checkpoints")
    dep = result["deployment"]
    columns = (("betamin", "betamin (archived primary evaluation)"), ("beta1", "beta1"), ("gated", "gated"))
    lines += ["", "## T-deployment — three evaluation rules of the same checkpoints", "",
              "Full, nodyn and noprobe, per task. `betamin` (beta = 0.25) is the archived primary "
              "evaluation; `beta1` (beta = 1) and `gated` (adaptive gate) are supplementary "
              "evaluations of the same checkpoints. Cells are seed-averaged full-grid returns.", "",
              *summary_table(dep["groups"], columns),
              "Paired contrasts over the training seeds (difference = left − right).", "",
              *contrast_table(dep["rows"]), *untested_lines(dep["rows"]),
              holm_note(dep["rows"], "3 arms × 3 tasks × 2 contrasts"), "",
              *secondary_table(dep["rows"], "Other metrics of the same contrasts "
                              "(difference [95% t interval])."),
              "Per-seed values of `full` under each rule.", "", *per_seed_table(dep["groups"], columns)]
    itv = result["interventions"]
    spread = {(entry["algo"], entry["task"]): entry for entry in itv["between_cell_variance"]}
    columns = tuple((mode, mode) for mode in ("normal", *INTERVENTIONS))
    body = []
    for group in itv["groups"]:
        entry = spread.get((group["algo"], group["task"]))
        rule = f" [rule: {', '.join(group['rules'])}]" if group["rules"] else ""
        body.append([group["arm"] + rule, group["task"],
                     *(with_per_seed(group["summaries"][key]) for key, _ in columns),
                     f"{fmt_small(entry['mean'])} (n={entry['n']})" if entry and entry["n"] else MISSING])
    lines += ["## T-interventions — representation interventions", "",
              "Full, nodyn, noprobe and RMA+, per task. `normal` is the archived evaluation that "
              "matches each receipt's `base_mode` (the arm's own evaluation rule). Each intervention "
              "replaces the history representation z by a constant: `zfreeze` the mean z of the "
              "nominal condition, `zzero` zeros, `zcell` the cell's own mean z, `zshuffle` the mean z "
              "of the grid cell farthest in context space. Cells are seed-averaged full-grid returns; "
              "the last column is the mean over seeds of the between-cell variance of z measured in "
              "the first pass.", "",
              *table(["arm", "task", *(title for _, title in columns), "z between-cell variance"],
                     body),
              "Paired contrasts of each intervention against the normal evaluation of the same "
              "checkpoints (difference = intervention − normal).", "",
              *contrast_table(itv["rows"]), *untested_lines(itv["rows"]),
              holm_note(itv["rows"], "every arm × task × intervention with a test"), "",
              *secondary_table(itv["rows"], "Other metrics of the same contrasts "
                              "(difference [95% t interval])."),
              "Per-seed values of `full`.", "", *per_seed_table(itv["groups"], columns)]
    headers = ["arm", "task", "seeds", "between-cell variance fraction", "ridge R², all cells",
               "ridge R², in-range cells", "ridge R², out-of-range cells", "probe-head R², mass",
               "probe-head R², friction", "note"]
    body = [[row["algo"], row["task"], ", ".join(map(str, row["seeds"])),
             fmt_small(row["between_variance_fraction"]), fmt_small(row["ridge_r2"]["all"]),
             fmt_small(row["ridge_r2"]["in_range"]), fmt_small(row["ridge_r2"]["out_of_range"]),
             fmt_small(row["probe_head_r2"]["mass"]), fmt_small(row["probe_head_r2"]["friction"]),
             row["flag"]] for row in result["decodability"]]
    lines += ["## T-decodability — is the context decodable from z?", "",
              "Per arm and task, mean over the training seeds: the between-cell share of the variance "
              "of z; the out-of-sample R² of a ridge probe from z to the normalized (mass, friction) "
              "context, over all held-out cells, the in-range cells and the out-of-range cells; and "
              "the R² of the checkpoint's own probe head. Source: `z_decode_manifest.jsonl` (or the "
              "per-checkpoint files while the manifest is still being written).", "",
              *table(headers, body or [[MISSING] * len(headers)])]
    if not result["decodability"]:
        lines += ["No decodability row was found; see Gaps.", ""]
    lines += ["## T-external — perturbation families outside the training distribution", "",
              "Cells: seed-averaged plain mean return at the perturbation level (n seeds in the row "
              "label). `*` marks the all-nominal cell of the family."]
    for family in EXTERNAL:
        lines += ["", f"### {family} — {FAMILY_TITLE[family]}"]
        for task in TASKS:
            members = [g for g in result["external"] if g["family"] == family and g["task"] == task]
            if not members:
                lines += ["", f"{task}: {MISSING}"]
                continue
            first = sorted({cell["level"][0] for g in members for cell in g["cells"]})
            if family == "ext_gain":
                body = [[external_label(g), *(external_cell(g, (level,)) for level in first)]
                        for g in members]
                lines += ["", f"**{task}**", "",
                          *table(["arm", *(f"gain {level:g}" for level in first)], body)]
                continue
            second = sorted({cell["level"][1] for g in members for cell in g["cells"]})
            row_title, column_title = ("damping", "friction") if family == "ext_damping" \
                else ("gravity", "mass")
            body = [[external_label(g), f"{level:g}",
                     *(external_cell(g, (level, other)) for other in second)]
                    for g in members for level in first]
            lines += ["", f"**{task}**", "",
                      *table(["arm", row_title, *(f"{column_title} {other:g}" for other in second)],
                             body)]
    sens = result["rma_sensitivity"]
    lines += ["", "## RMA sensitivity — context sensitivity of the original RMA encoder", "",
              f"Parsed from `{sens['source']}`. Mean |Δa| is the mean absolute change of the action "
              "when the context input is replaced: by the corners of the training range "
              "(ctx-corner(train)), by the corners of a wider range (ctx-corner(wide)), and by "
              "shuffled observations (obs-shuffle).", ""]
    body = [[row["task"], row["seed"], f"{row['step']:,}", f"{row['train']:.4f}", f"{row['wide']:.4f}",
             f"{row['shuffle']:.4f}"] for row in sens["per_seed"]]
    if body:
        lines += table(["task", "seed", "step", "ctx-corner(train)", "ctx-corner(wide)", "obs-shuffle"],
                       body)
    body = [[row["task"], row["n"], ", ".join(map(str, row["seeds"])),
             ", ".join(f"{step:,}" for step in row["steps"]), f"{row['train']:.4f}",
             f"{row['wide']:.4f}", f"{row['shuffle']:.4f}"] for row in sens["per_task"]]
    if body:
        steps = [step for row in sens["per_task"] for step in row["steps"]]
        lines += ["Mean over the seeds of each task.", "",
                  *table(["task", "n", "seeds", "steps", "ctx-corner(train)", "ctx-corner(wide)",
                          "obs-shuffle"], body),
                  f"These numbers describe local phase-1 snapshots taken at {min(steps):,}–"
                  f"{max(steps):,} training steps, not the final 3M-step checkpoints; they are "
                  "tabulated from the evidence log, not recomputed."]
    else:
        lines += [f"{MISSING} The evidence log was not found or has no readable line."]
    lines += ["", *gap_lines(result)]
    return "\n".join(lines)


def summary(result) -> str:
    lines = []
    for algo, title in (("sr_full", "Full"), ("rma", "original RMA")):
        for subset, name in (("all archived seeds", "all seeds"), ("seeds 0-2", "seeds 0-2")):
            by_task = {row["task"]: row for row in result["existing_tables"]["reference"]
                       if row["algo"] == algo and row["subset"] == subset}
            cells = [f"{task} {fmt(by_task[task]['mean'])} (n={by_task[task]['n']})"
                     if task in by_task and by_task[task]["mean"] is not None else f"{task} —"
                     for task in TASKS]
            lines.append(f"{title} [{name}] full: " + " / ".join(cells))
    tables = result["existing_tables"]
    effect = lambda row: (f"{row['task']} {fmt_signed(row['difference'])} [{fmt(row['ci_low'])}, "
                          f"{fmt(row['ci_high'])}] p {fmt_p(row['p'])} Holm {fmt_p(row['p_holm'])}"
                          if row["test"] else f"{row['task']} —")
    lines.append("Full − original RMA (Welch): " + "; ".join(
        effect(row) for row in tables["full_vs_rma"]["rows"] if row["metric"] == PRIMARY))
    lines.append("Ablation − Full (seeds 0–2, Welch): " + "; ".join(
        f"{row['arm']}/{effect(row)}" for row in tables["ablation_vs_full"]["rows"]))
    for kind, title in (("welch", "RMA+ vs baselines (Welch)"), ("paired", "RMA+ beta1 − betamin (paired)")):
        lines.append(title + ": " + "; ".join(
            f"{row['contrast']}/{effect(row)}" for row in tables["rma_plus"][kind]))
    for name, title in (("deployment", "T-deployment"), ("interventions", "T-interventions")):
        rows = result[name]["rows"]
        lines.append(f"{title}: {len(rows)} paired contrasts, "
                     f"{sum(1 for row in rows if row['difference'] is not None)} with data, "
                     f"{sum(1 for row in rows if row['rejected'])} rejected after Holm")
    lines.append(f"T-decodability: {len(result['decodability'])} (arm, task) rows; T-external: "
                 f"{len(result['external'])} (arm, task, family) groups; RMA sensitivity: "
                 f"{len(result['rma_sensitivity']['per_seed'])} snapshots")
    missing = sum(len(seeds) for gap in result["gaps"] for seeds in gap["modes"].values())
    lines.append(f"gaps: {len(result['gaps'])} entries ({missing} seeds); data notes: "
                 f"{len(result['anomalies'])}")
    return "\n".join(lines)


def write_outputs(out: Path, result) -> None:
    out.mkdir(parents=True, exist_ok=True)
    write_text(out / "phaseA_existing_tables.md", [render_existing(result)])
    write_text(out / "phaseA_report.md", [render_report(result)])
    atomic_json(out / "phaseA_report.json", result)


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    defaults = Sources()
    parser.add_argument("--analysis", type=Path, default=defaults.analysis,
                        help="analysis output root holding analysis_manifest.jsonl, the episode "
                             "files it names and z_decode_manifest.jsonl (default: %(default)s)")
    parser.add_argument("--out", type=Path, default=DEFAULT_OUT,
                        help="report directory (default: %(default)s)")
    for name in ("full_root", "abl_root", "rmap_root", "rma_root", "probe_log"):
        parser.add_argument("--" + name.replace("_", "-"), type=Path, default=getattr(defaults, name),
                            help=argparse.SUPPRESS)
    args = parser.parse_args(argv)
    sources = Sources(**{item.name: getattr(args, item.name) for item in fields(Sources)
                         if hasattr(args, item.name)})
    try:
        result = build(sources)
    except (OSError, ValueError, KeyError) as err:
        print(f"ERROR: {type(err).__name__}: {err}", file=sys.stderr)
        return 2
    write_outputs(args.out, result)
    print(summary(result))
    print(f"\nwritten: {args.out / 'phaseA_existing_tables.md'}, {args.out / 'phaseA_report.md'}, "
          f"{args.out / 'phaseA_report.json'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
