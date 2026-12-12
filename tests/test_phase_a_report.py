"""The phase-A report on small synthetic parquet files (no real result directory is read).

The synthetic world mirrors the layout of the real inputs on a four-cell grid (two cells
out of range) with two reset episodes per cell: archived evaluations for Full (five seeds),
two ablations (three seeds), RMA+ (three seeds, two rules) and the original RMA (one file
per task); an analysis manifest with deployment, intervention and external-grid receipts; a
z-decode manifest; and the encoder-probe evidence log.

Every evaluation is built from one target: the four cells return target + (-60, -20, 20, 60),
the nominal condition returns 2 x target, so `full` is the target, `ood` target - 40,
`in_range` target + 40, `worst10` target - 60, `nominal` 2 x target, `termination_rate` 0.125
and `episode_length` 115.5.
"""
import json
from pathlib import Path
import shutil
import sys

import numpy as np
import pandas as pd
import pytest
from scipy import stats

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import phase_a_report as P  # noqa: E402
from mujoco_baselines import stats_attr as S  # noqa: E402

OFFSETS = (-60.0, -20.0, 20.0, 60.0)
FULL_SEEDS, ABLATION_SEEDS = range(5), range(3)
INTERVENTION_SHIFT = dict(zfreeze=-100.0, zzero=-800.0, zcell=-10.0, zshuffle=-300.0)
Z = dict(between_cell_variance=0.001, fallback_cells=0)


def full_target(task, seed):
    return {"hopper": 1000.0, "halfcheetah": 5000.0, "walker2d": 3000.0}[task] + 100.0 * seed


def rma_plus_beta1(seed):
    return full_target("hopper", seed) - 200.0 + 40.0 * seed


def frame(algo, task, seed, target, mode="betamin", with_mode=True, protocol=None):
    rows = []
    for cell, offset in enumerate(OFFSETS):
        for reset in range(2):
            rows.append(dict(
                algo=algo, task=task, train_seed=seed, condition_id=cell, eval_seed=20000 + reset,
                protocol=protocol, **{"return": target + offset}, length=100 + 10 * cell + reset,
                terminated=(cell == 0 and reset == 0), is_ood=cell < 2, is_nominal=False))
    rows.append(dict(
        algo=algo, task=task, train_seed=seed, condition_id=-1, eval_seed=20000, protocol=protocol,
        **{"return": 2.0 * target}, length=1000, terminated=False, is_ood=False, is_nominal=True))
    if with_mode:
        rows = [dict(row, eval_mode=mode) for row in rows]
    return pd.DataFrame(rows)


def external_frame(algo, task, seed, family, target):
    """Three (or 2 x 2) levels with two episodes each; the nominal cell returns 2 x target."""
    if family == "ext_gain":
        cells = [(dict(gain=gain), gain == 1.0) for gain in (0.5, 1.0, 1.5)]
    elif family == "ext_damping":
        cells = [(dict(damping_mult=d, friction_multiplier=f), d == 1.0 and f == 1.0)
                 for d in (0.5, 1.0) for f in (0.5, 1.0)]
    else:
        cells = [(dict(gravity_mult=g, mass_mult=m), g == 1.0 and m == 1.0)
                 for g in (0.7, 1.0) for m in (0.7, 1.0)]
    rows = []
    for index, (levels, nominal) in enumerate(cells):
        scale = float(np.prod(list(levels.values())))
        for reset in range(2):
            rows.append(dict(
                algo=algo, task=task, train_seed=seed, condition_id=index, eval_seed=20000 + reset,
                protocol="p", **{"return": 2.0 * target if nominal else 2.0 * target * scale + reset},
                length=100, terminated=False, is_ood=not nominal, is_nominal=nominal,
                eval_mode=family, **levels))
    return pd.DataFrame(rows)


def decode_row(algo, seed, trained=True):
    ridge = dict(test_r2=[0.5, 0.6], test_r2_mean=0.55, fitted_cells=2, test_cells=2)
    return dict(algo=algo, task="hopper", train_seed=seed, base_mode="betamin",
                ridge_r2=dict(all=ridge, in_range=dict(ridge, test_r2_mean=0.7), out_of_range=None),
                between_variance_fraction=(0.1 + 0.01 * seed) if trained else 0.001,
                probe_head_r2=dict(mass=0.9, friction=0.8, mean=0.85) if trained
                else dict(mass=-0.5, friction=-0.2, mean=-0.35),
                probe_trained=trained, samples=100 + seed)


PROBE_LOG = [
    "hopper       seed0: step=  800000 |z|train=0.0000 |z|wide=0.3222 z-std(train ctx)=0.00000 "
    "alive_dims=23/32 | mean|Δa| ctx-corner(train)=0.0000 ctx-corner(wide)=0.0100 vs obs-shuffle=0.7927",
    "hopper       seed1: step= 1000000 |z|train=0.0001 |z|wide=0.2308 z-std(train ctx)=0.00000 "
    "alive_dims=23/32 | mean|Δa| ctx-corner(train)=0.0020 ctx-corner(wide)=0.0300 vs obs-shuffle=0.8000",
    "a line the parser must skip",
    "halfcheetah  seed0: step=  800000 |z|train=1.8873 |z|wide=1.9363 z-std(train ctx)=0.00092 "
    "alive_dims=21/32 | mean|Δa| ctx-corner(train)=0.0100 ctx-corner(wide)=0.2000 vs obs-shuffle=0.9000",
]


def job(base, protocol, algo, task, seed):
    return base / "runs" / protocol / algo / task / f"seed{seed}"


def make_world(root: Path, drop=(), lose=(), decode="manifest", short_rma=False, probe_log=True):
    """Write the synthetic inputs under `root`.

    `drop` removes episode files together with their receipts (a missing receipt), `lose`
    removes episode files whose receipt stays (an interrupted evaluation), `decode` selects
    "manifest", "files" (per-checkpoint z_decode.json only), "empty" (an empty manifest) or
    "none", and `short_rma` leaves walker2d's original RMA with three seeds.
    """
    full, abl, rmap, rma, an = (root / name for name in ("full", "abl", "rmap", "rma", "analysis"))
    receipts = []

    def kept(path):
        return not any(str(path).endswith(suffix) for suffix in (*drop, *lose))

    def put(path, data):
        if not kept(path):
            return False
        path.parent.mkdir(parents=True, exist_ok=True)
        if isinstance(data, str):
            path.write_text(data)
        else:
            data.to_parquet(path, index=False)
        return True

    def add(algo, task, seed, mode, base_mode, kind, data, z=None):
        relative = f"{algo}/{task}/seed{seed}/episodes.{mode}.parquet"
        if put(an / relative, data) or any(str(an / relative).endswith(s) for s in lose):
            receipts.append(dict(
                algo=algo, task=task, train_seed=seed, eval_mode=mode, base_mode=base_mode,
                analysis_kind=kind, analysis_grid="test", state="DONE", n_eval_episodes=len(data),
                episodes_file=relative, z=z, checkpoint_sha256="a" * 64,
                finished_at="2026-12-07T00:00:00+00:00"))

    for task in P.TASKS:  # archived evaluations of Full and of the original RMA on every task
        for seed in FULL_SEEDS:
            put(job(full, "sr_fixed_final", "sr_full", task, seed) / "episodes.betamin.parquet",
                frame("sr_full", task, seed, full_target(task, seed), protocol="sr_fixed_final"))
        seeds = ABLATION_SEEDS if short_rma and task == "walker2d" else FULL_SEEDS
        put(rma / "shared" / "rma" / task / "episodes.parquet", pd.concat(
            [frame("rma", task, seed, 0.5 * full_target(task, seed), with_mode=False,
                   protocol="shared") for seed in seeds], ignore_index=True))

    task = "hopper"  # everything else lives on one task
    for algo, shift in (("sr_full_nodyn", lambda s: 30.0 * (s + 1)),
                        ("sr_full_noprobe", lambda s: -100.0 * (s + 1))):
        for seed in ABLATION_SEEDS:
            target = full_target(task, seed) + shift(seed)
            put(job(abl, "sr_fixed_ablation", algo, task, seed) / "episodes.betamin.parquet",
                frame(algo, task, seed, target, protocol="sr_fixed_ablation"))
            for mode, delta in dict(beta1=-50.0 - 10.0 * seed, **INTERVENTION_SHIFT).items():
                add(algo, task, seed, mode, "betamin",
                    "deployment" if mode == "beta1" else "representation_intervention",
                    frame(algo, task, seed, target + delta, mode),
                    z=dict(Z, between_cell_variance=0.001 * (seed + 1)) if mode in P.INTERVENTIONS else None)
            for family in P.EXTERNAL:
                add(algo, task, seed, family, "betamin", "external_grid",
                    external_frame(algo, task, seed, family, target))
    for seed in FULL_SEEDS:  # supplementary evaluations of Full (no betamin receipt: it is archived)
        target = full_target(task, seed)
        for mode, delta in dict(beta1=-50.0 - 10.0 * seed, gated=-20.0 * seed,
                                **INTERVENTION_SHIFT).items():
            add("sr_full", task, seed, mode, "betamin",
                "deployment" if mode in ("beta1", "gated") else "representation_intervention",
                frame("sr_full", task, seed, target + delta, mode),
                z=dict(Z, between_cell_variance=0.01 * (seed + 1)) if mode in P.INTERVENTIONS else None)
        for family in P.EXTERNAL:
            add("sr_full", task, seed, family, "betamin", "external_grid",
                external_frame("sr_full", task, seed, family, target))
    for seed in ABLATION_SEEDS:  # RMA+: archived under both rules, own rule beta=1
        base = rma_plus_beta1(seed)
        folder = job(rmap, "sr_rma_plus", "sr_rma_plus", task, seed)
        for mode, value in (("beta1", base), ("betamin", base + 10.0 * (seed + 1))):
            put(folder / f"episodes.{mode}.parquet",
                frame("sr_rma_plus", task, seed, value, mode, protocol="sr_rma_plus"))
        put(folder / "status.json", json.dumps(dict(state="DONE", manifest=dict(eval_mode="beta1"))))
        for mode, delta in INTERVENTION_SHIFT.items():
            add("sr_rma_plus", task, seed, mode, "beta1", "representation_intervention",
                frame("sr_rma_plus", task, seed, base + delta, mode), z=dict(Z, between_cell_variance=1e-12))
        for family in P.EXTERNAL:  # as on the machine: evaluated under betamin, not the own rule
            add("sr_rma_plus", task, seed, family, "betamin", "external_grid",
                external_frame("sr_rma_plus", task, seed, family, base + 10.0 * (seed + 1)))
    (an / "analysis_manifest.jsonl").write_text(
        "".join(json.dumps(row) + "\n" for row in receipts))

    decoded = [decode_row("sr_full", seed) for seed in FULL_SEEDS] + \
        [decode_row("sr_full_noprobe", seed, trained=False) for seed in ABLATION_SEEDS]
    if decode == "manifest":
        (an / "z_decode_manifest.jsonl").write_text("".join(json.dumps(row) + "\n" for row in decoded))
    elif decode == "empty":
        (an / "z_decode_manifest.jsonl").write_text("")
    elif decode == "files":
        for row in decoded:
            put(an / row["algo"] / row["task"] / f"seed{row['train_seed']}" / "z_decode.json",
                json.dumps(row))
    if probe_log:
        (root / "probe.log").write_text("\n".join(PROBE_LOG) + "\n", encoding="utf-8")


def sources_of(root: Path):
    return P.Sources(full_root=root / "full", abl_root=root / "abl", rmap_root=root / "rmap",
                     rma_root=root / "rma", analysis=root / "analysis", probe_log=root / "probe.log",
                     expected_cells=None)


def clone(source: Path, target: Path) -> Path:
    shutil.copytree(source, target)
    return target


@pytest.fixture(scope="module")
def world(tmp_path_factory):
    root = tmp_path_factory.mktemp("phase-a-world")
    make_world(root)
    return dict(root=root, sources=sources_of(root))


def row_of(rows, **where):
    found = [row for row in rows if all(row[key] == value for key, value in where.items())]
    assert len(found) == 1, where
    return found[0]


# --------------------------------------------------------------------------- #
def test_metrics_aggregate_cells_first_then_seeds():
    values = P.seed_values(frame("sr_full", "hopper", 0, 1000.0))
    assert values[0] == pytest.approx(dict(
        full=1000.0, ood=960.0, in_range=1040.0, nominal=2000.0, worst10=940.0,
        termination_rate=0.125, episode_length=115.5))
    uneven = frame("sr_full", "hopper", 0, 1000.0).drop(index=7)  # one cell keeps a single episode
    assert P.seed_values(uneven)[0]["full"] == pytest.approx(1000.0)   # every cell weighs the same
    assert uneven.loc[uneven["condition_id"] >= 0, "return"].mean() == pytest.approx(991.4, abs=0.1)


def test_reference_means_and_sanity_values(world):
    result = P.build(world["sources"])
    reference = {(row["algo"], row["task"], row["subset"]): row
                 for row in result["existing_tables"]["reference"]}
    assert reference["sr_full", "hopper", "all archived seeds"]["mean"] == pytest.approx(1200.0)
    assert reference["sr_full", "hopper", "seeds 0-2"]["mean"] == pytest.approx(1100.0)
    assert reference["rma", "hopper", "seeds 0-2"]["mean"] == pytest.approx(550.0)
    assert reference["sr_full", "walker2d", "all archived seeds"]["n"] == 5
    worst = row_of(result["existing_tables"]["full_vs_rma"]["rows"], metric="worst10", task="hopper")
    assert (worst["left_mean"], worst["right_mean"]) == pytest.approx((1140.0, 540.0))
    nominal = row_of(result["existing_tables"]["full_vs_rma"]["rows"], metric="nominal", task="hopper")
    assert nominal["difference"] == pytest.approx(1200.0)


def test_independent_arms_get_welch_and_the_same_checkpoint_gets_paired(world):
    result = P.build(world["sources"])
    rows = result["existing_tables"]["ablation_vs_full"]["rows"]
    assert {row["test"] for row in rows if row["difference"] is not None} == {"welch"}
    assert all(row["difference"] is None and row["test"] is None for row in rows
               if row["task"] != "hopper")  # no ablation data on the other tasks: no numbers
    nodyn = row_of(rows, arm="nodyn", task="hopper")
    assert nodyn["difference"] == pytest.approx(60.0)  # +30, +60, +90 against the same three seeds
    assert nodyn["left_seeds"] == nodyn["right_seeds"] == [0, 1, 2]
    reference = stats.ttest_ind(nodyn["left_values"], nodyn["right_values"], equal_var=False)
    assert (nodyn["t"], nodyn["df"], nodyn["p"]) == pytest.approx(
        (reference.statistic, reference.df, reference.pvalue))
    assert nodyn["per_seed"] is None  # pairing independent arms is not a statistic here

    paired = row_of(result["existing_tables"]["rma_plus"]["paired"], task="hopper")
    assert paired["test"] == "paired"
    assert paired["differences"] == pytest.approx({"0": -10.0, "1": -20.0, "2": -30.0})
    assert paired["per_seed"] == pytest.approx([-10.0, -20.0, -30.0])
    reference = stats.ttest_rel(paired["left_values"], paired["right_values"])
    assert (paired["t"], paired["p"]) == pytest.approx((reference.statistic, reference.pvalue))
    assert paired["ci_low"] < 0 < paired["ci_high"]
    statement = row_of(result["existing_tables"]["statements"], id="rma_plus_beta_interval",
                       task="hopper")
    assert statement["holds"] is False and "not supported" in statement["text"]

    assert {row["test"] for row in result["deployment"]["rows"] if row["test"]} == {"paired"}
    assert {row["test"] for row in result["interventions"]["rows"] if row["test"]} == {"paired"}
    welch = row_of(result["existing_tables"]["rma_plus"]["welch"], contrast="RMA+ − Full",
                   task="hopper")
    assert welch["test"] == "welch" and welch["right_seeds"] == [0, 1, 2]


def test_holm_adjusts_every_p_value_of_its_table(world):
    result = P.build(world["sources"])
    families = dict(
        table1=result["existing_tables"]["full_vs_rma"]["rows"],
        ablation=result["existing_tables"]["ablation_vs_full"]["rows"],
        rma_plus=result["existing_tables"]["rma_plus"]["welch"] + result["existing_tables"]["rma_plus"]["paired"],
        deployment=result["deployment"]["rows"], interventions=result["interventions"]["rows"])
    for rows in families.values():
        tested = [row for row in rows if row["p"] is not None]
        assert [row["p_holm"] for row in tested] == pytest.approx(S.holm([row["p"] for row in tested])["adjusted"])
        assert all((row["p_holm"] >= row["p"]) for row in tested)
    assert result["existing_tables"]["ablation_vs_full"]["holm_n"] == 2  # two arms, one task with data
    assert result["existing_tables"]["rma_plus"]["holm_n"] == 3  # two Welch pairs and the paired one
    assert result["deployment"]["holm_n"] == sum(1 for row in result["deployment"]["rows"] if row["p"] is not None)
    primary = row_of(families["table1"], metric="full", task="hopper")
    assert primary["p_holm"] >= primary["p_holm_within_metric"]  # 21 pairs vs the three tasks
    text = P.render_existing(result)
    assert "| p | p Holm |" in text and "Holm over all" in text


def test_missing_data_is_a_dash_with_a_gap_entry(world, tmp_path):
    root = clone(world["root"], tmp_path / "variant")
    analysis = root / "analysis"
    # an interrupted evaluation (receipt kept), a receipt that was never written, a mode nobody ran
    (analysis / "sr_full/hopper/seed3/episodes.gated.parquet").unlink()
    (analysis / "sr_rma_plus/hopper/seed1/episodes.zfreeze.parquet").unlink()
    for path in analysis.glob("sr_full_nodyn/hopper/seed*/episodes.zzero.parquet"):
        path.unlink()
    kept = [line for line in (analysis / "analysis_manifest.jsonl").read_text().splitlines()
            if not ("sr_full_nodyn" in line and "episodes.zzero.parquet" in line)
            and "sr_rma_plus/hopper/seed1/episodes.zfreeze.parquet" not in line]
    (analysis / "analysis_manifest.jsonl").write_text("\n".join(kept) + "\n")

    result = P.build(sources_of(root))  # nothing raises
    gated = row_of(result["deployment"]["rows"], arm="Full", contrast="gated − betamin", task="hopper")
    assert (gated["left_n"], gated["test"]) == (4, "paired")  # the four checkpoints that have both
    zfreeze = row_of(result["interventions"]["rows"], arm="RMA+", contrast="zfreeze − normal",
                     task="hopper")
    assert zfreeze["n"] == 2
    zzero = row_of(result["interventions"]["rows"], arm="nodyn", contrast="zzero − normal",
                   task="hopper")
    assert (zzero["left_n"], zzero["difference"], zzero["test"]) == (0, None, None)
    text = P.render_report(result)
    assert "| nodyn | zzero − normal | hopper | — | — | — | — | — | — | — | — |" in text
    gaps = {(gap["kind"], gap["algo"], gap["task"]): gap["modes"] for gap in result["gaps"]}
    assert gaps["episodes", "sr_full", "hopper"]["gated"] == [3]
    assert gaps["analysis", "sr_full_nodyn", "hopper"]["zzero"] == [0, 1, 2]
    assert gaps["analysis", "sr_rma_plus", "hopper"]["zfreeze"] == [1]
    assert "analysis receipt absent — sr_full_nodyn/hopper" in text
    # the existing tables rest on archived evaluations only: they list no analysis gap
    existing = P.render_existing(result)
    assert "analysis receipt absent" not in existing
    assert "archived evaluation absent — sr_rma_plus/walker2d" in existing


def test_inconsistent_data_is_refused(world, tmp_path):
    good = frame("sr_full", "hopper", 0, 1000.0)
    with pytest.raises(ValueError, match="duplicate episodes"):
        P.check_frame(pd.concat([good, good.iloc[[0]]], ignore_index=True), "f", "sr_full", "hopper")
    broken = good.copy()
    broken.loc[3, "return"] = float("nan")
    with pytest.raises(ValueError, match="non-finite"):
        P.check_frame(broken, "f", "sr_full", "hopper")
    with pytest.raises(ValueError, match="algo"):
        P.check_frame(good, "f", "sr_full_noprobe", "hopper")
    root = clone(world["root"], tmp_path / "broken")
    path = root / "full/runs/sr_fixed_final/sr_full/hopper/seed2/episodes.betamin.parquet"
    data = pd.read_parquet(path)
    pd.concat([data, data.iloc[[4]]], ignore_index=True).to_parquet(path, index=False)
    with pytest.raises(ValueError, match="duplicate"):
        P.build(sources_of(root))
    data.to_parquet(path, index=False)  # repaired; now two receipts claim one key with two digests
    conflicts = [json.loads(line) for line in
                 (root / "analysis/analysis_manifest.jsonl").read_text().splitlines()]
    conflicts.append(dict(conflicts[0], checkpoint_sha256="b" * 64))
    (root / "analysis/analysis_manifest.jsonl").write_text(
        "".join(json.dumps(row) + "\n" for row in conflicts))
    with pytest.raises(ValueError, match="conflicting receipts"):
        P.build(sources_of(root))


def test_external_grids_report_plain_level_means(world, tmp_path):
    result = P.build(world["sources"])
    group = row_of(result["external"], algo="sr_full", task="hopper", family="ext_gain")
    cells = {tuple(cell["level"]): cell["mean"] for cell in group["cells"]}
    nominal = np.mean([2.0 * full_target("hopper", seed) for seed in FULL_SEEDS])
    assert group["n_seeds"] == 5
    assert cells[(0.5,)] == pytest.approx(0.5 * nominal + 0.5)  # mean over the two episodes of the level
    assert cells[(1.0,)] == pytest.approx(nominal)  # the all-nominal cell
    damping = row_of(result["external"], algo="sr_rma_plus", task="hopper", family="ext_damping")
    assert sorted(tuple(cell["level"]) for cell in damping["cells"]) == [
        (0.5, 0.5), (0.5, 1.0), (1.0, 0.5), (1.0, 1.0)]
    assert damping["rules"] == ["betamin"] and damping["primary_rules"] == ["beta1"]
    assert any("evaluated under betamin" in note["text"] for note in result["anomalies"])
    assert not any("all-nominal cell return" in note["text"] for note in result["anomalies"])
    moved = clone(world["root"], tmp_path / "moved")
    path = moved / "analysis/sr_full/hopper/seed0/episodes.ext_gain.parquet"
    data = pd.read_parquet(path)
    data.loc[data["is_nominal"], "return"] += 1.0
    data.to_parquet(path, index=False)
    shifted = P.build(sources_of(moved))
    assert any("all-nominal cell return" in note["text"] and "sr_full hopper seed0 ext_gain" in note["text"]
               for note in shifted["anomalies"])
    means = P.level_means(external_frame("a", "hopper", 0, "ext_gravity", 1000.0),
                          P.LEVELS["ext_gravity"])
    assert means[(1.0, 1.0)] == 2000.0 and means[(0.7, 0.7)] == pytest.approx(980.5)
    text = P.render_report(result)
    assert "**hopper**" in text and "[evaluated under betamin]" in text


def test_rma_sensitivity_is_parsed_from_the_log(world):
    result = P.build(world["sources"])
    per_task = {row["task"]: row for row in result["rma_sensitivity"]["per_task"]}
    assert len(result["rma_sensitivity"]["per_seed"]) == 3  # the unparsable line is skipped
    assert (per_task["hopper"]["n"], per_task["hopper"]["train"], per_task["hopper"]["wide"]) == \
        pytest.approx((2, 0.001, 0.02))
    assert per_task["hopper"]["shuffle"] == pytest.approx((0.7927 + 0.8000) / 2)
    assert per_task["halfcheetah"]["steps"] == [800000]
    text = P.render_report(result)
    assert "not the final 3M-step checkpoints" in text and "800,000–1,000,000" in text


def test_fewer_than_five_seeds_print_values_without_a_bootstrap_interval(world, tmp_path):
    result = P.build(world["sources"])
    assert result["existing_tables"]["full_vs_rma"]["stratified_bootstrap"] is not None
    small = [row for row in result["deployment"]["rows"] if row["n"] is not None and row["n"] < 5]
    assert small and all(row["small_sample"] for row in small)
    text = P.render_report(result)
    nodyn = row_of(result["deployment"]["rows"], arm="nodyn", contrast="betamin − beta1",
                   task="hopper")
    assert "Δ " + " / ".join(f"{value:+,.1f}" for value in nodyn["per_seed"]) in text

    root = clone(world["root"], tmp_path / "short")
    path = root / "rma/shared/rma/walker2d/episodes.parquet"
    pd.concat([frame("rma", "walker2d", seed, 0.5 * full_target("walker2d", seed), with_mode=False,
                     protocol="shared") for seed in ABLATION_SEEDS],
              ignore_index=True).to_parquet(path, index=False)
    short = P.build(sources_of(root))
    assert short["existing_tables"]["full_vs_rma"]["stratified_bootstrap"] is None


def test_decodability_flags_an_untrained_probe_head(world, tmp_path):
    result = P.build(world["sources"])
    full = row_of(result["decodability"], algo="sr_full", task="hopper")
    assert (full["n_seeds"], full["between_variance_fraction"], full["ridge_r2"]["all"]) == \
        pytest.approx((5, 0.12, 0.55))
    assert full["ridge_r2"]["out_of_range"] is None and full["flag"] == ""
    noprobe = row_of(result["decodability"], algo="sr_full_noprobe", task="hopper")
    assert noprobe["probe_trained"] is False and "untrained" in noprobe["flag"]
    assert noprobe["between_variance_fraction"] == pytest.approx(0.001)
    text = P.render_report(result)
    assert "probe head untrained" in text and "| 0.55 |" in text

    root = clone(world["root"], tmp_path / "files")
    (root / "analysis/z_decode_manifest.jsonl").unlink()
    for path in (root / "analysis").glob("*/*/seed*/z_decode.json"):
        path.unlink()
    make_files = tmp_path / "files2"
    shutil.copytree(root, make_files)
    for row in [decode_row("sr_full", seed) for seed in ABLATION_SEEDS]:
        path = make_files / "analysis/sr_full/hopper" / f"seed{row['train_seed']}" / "z_decode.json"
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(row))
    from_files = P.build(sources_of(make_files))
    assert row_of(from_files["decodability"], algo="sr_full", task="hopper")["n_seeds"] == 3
    absent = P.build(sources_of(root))
    assert absent["decodability"] == []
    assert "No decodability row was found" in P.render_report(absent)
    assert any(gap["kind"] == "decodability" for gap in absent["gaps"])


def test_grid_shape_and_probe_log_absence_are_noted(world, tmp_path):
    store = P.Store()
    P.check_grid(frame("sr_full", "hopper", 0, 1000.0), "f", "hopper", store, {"hopper": 4})
    assert len(store.notes) == 1 and "2 vs 30" in store.notes[0]["text"]
    assert P.check_grid(frame("sr_full", "hopper", 0, 1000.0), "f", "hopper", store, None) is None
    root = clone(world["root"], tmp_path / "nolog")
    (root / "probe.log").unlink()
    result = P.build(sources_of(root))
    assert result["rma_sensitivity"]["per_task"] == []
    assert any(gap["kind"] == "probe_log" for gap in result["gaps"])


def test_cli_writes_the_three_files_and_never_touches_the_inputs(world, tmp_path, capsys):
    out = tmp_path / "reports"
    sources = world["sources"]
    before = sorted((str(path), path.stat().st_mtime_ns)
                    for path in world["root"].rglob("*") if path.is_file())
    code = P.main(["--analysis", str(sources.analysis), "--out", str(out),
                   "--full-root", str(sources.full_root), "--abl-root", str(sources.abl_root),
                   "--rmap-root", str(sources.rmap_root), "--rma-root", str(sources.rma_root),
                   "--probe-log", str(sources.probe_log)])
    assert code == 0
    after = sorted((str(path), path.stat().st_mtime_ns)
                   for path in world["root"].rglob("*") if path.is_file())
    assert before == after
    for name in ("phaseA_existing_tables.md", "phaseA_report.md", "phaseA_report.json"):
        assert (out / name).is_file()
    stored = json.loads((out / "phaseA_report.json").read_text())
    # 21 pairs, of which termination_rate and episode_length are equal in both arms: 15 tests
    assert stored["existing_tables"]["full_vs_rma"]["holm_n"] == 15
    assert "Full [all seeds] full: hopper 1,200.0 (n=5)" in capsys.readouterr().out
    nowhere = tmp_path / "nowhere"
    assert P.main(["--analysis", str(nowhere / "analysis"), "--out", str(tmp_path / "empty"),
                   "--full-root", str(nowhere / "full"), "--abl-root", str(nowhere / "abl"),
                   "--rmap-root", str(nowhere / "rmap"), "--rma-root", str(nowhere / "rma"),
                   "--probe-log", str(nowhere / "probe.log")]) == 0
    empty = json.loads((tmp_path / "empty/phaseA_report.json").read_text())
    assert empty["existing_tables"]["full_vs_rma"]["rows"][0]["difference"] is None
    assert "## Gaps" in (tmp_path / "empty/phaseA_report.md").read_text()
