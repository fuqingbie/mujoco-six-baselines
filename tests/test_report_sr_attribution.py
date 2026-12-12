"""The attribution report on small synthetic result roots (no real result directory is read).

The synthetic world mirrors the layout of the real inputs on a four-cell grid (two cells out
of range, plus the nominal condition) with two reset episodes per cell, so one evaluation of
a training seed holds 10 episodes.  It has, under tmp_path: the frozen Full root, the
ablation root (seeds 0-1 of nodyn and noprobe), the OUT root (seed 3 of nodyn and noprobe,
the P0 attribution arms, the repaired RMA arms), the RMA+ root, the no-beta root with one
trained but unevaluated job, the original RMA files and an analysis root with deployment,
intervention, external-grid and z-decode receipts.

Every evaluation is built from one target mean: the four cells return target + (-60, -20,
20, 60), the nominal condition 2 x target, so `full` equals the target, `ood` target - 40,
`in_range` target + 40, `worst10` target - 60, `nominal` 2 x target and `termination_rate`
0.25.  The target of a training seed carries a little seed-dependent noise.
"""
import hashlib
import json
from pathlib import Path
import shutil
import sys

import numpy as np
import pandas as pd
import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from mujoco_baselines import report_sr_attribution as R  # noqa: E402
from mujoco_baselines import stats_attr as S  # noqa: E402
from mujoco_baselines.run import sr  # noqa: E402

OFFSETS = (-60.0, -20.0, 20.0, 60.0)
BASE = {"hopper": 1000.0, "halfcheetah": 5000.0, "walker2d": 3000.0}
COMMITS = dict(full="c" * 40, abl="a" * 40, out="b" * 40, rmap="d" * 40, nobeta="e" * 40)
GAP = 400.0                                   # attr_plain_pert trails Full by this much (C3)
BETA1_SHIFT = lambda seed: -50.0 - 10.0 * seed  # noqa: E731  Full evaluated under beta1
GATED_SHIFT = lambda seed: -20.0 * seed         # noqa: E731  Full evaluated under the gate
INTERVENTION_SHIFT = dict(zfreeze=-100.0, zzero=-800.0, zcell=-10.0, zshuffle=-300.0)
Z = dict(between_cell_variance=0.001, fallback_cells=0)
SEEDS_5 = (0, 1, 2, 3, 4)
ROOT_NAMES = ("full", "abl", "out", "rmap", "nobeta", "rma", "analysis")
A, F, N, P = sr.ATTRIBUTION_PROTOCOL, sr.FIXED_PROTOCOL, sr.NO_BETA_PROTOCOL, sr.RMA_PLUS_PROTOCOL


def target(task, seed):
    return BASE[task] + 100.0 * seed + 15.0 * ((seed * 7) % 3) - 15.0


def reduced_grid(resets=2):
    conditions = {}
    for task in R.TASKS:
        rows = [dict(condition_id=index, mass_kg=2.0 + 0.5 * index, friction_multiplier=0.5 + 0.25 * index,
                     is_ood=index < 2, is_nominal=False, condition_str=f"m{index}_f{index}") for index in range(4)]
        rows.append(dict(condition_id=-1, mass_kg=3.0, friction_multiplier=1.0, is_ood=False,
                         is_nominal=True, condition_str="nominal"))
        conditions[task] = rows
    return R.Grid(conditions, tuple(range(20000, 20000 + resets)))


GRID = reduced_grid()


def config_hash_of(algo):
    return hashlib.sha256(f"config/{algo}".encode()).hexdigest()


def digest_of(algo, task, seed):
    return hashlib.sha256(f"{algo}/{task}/{seed}".encode()).hexdigest()


def episodes(algo, task, seed, mean, mode, protocol, config_hash, checkpoint, grid=GRID):
    rows = []
    for condition in grid.conditions[task]:
        for reset in grid.reset_seeds:
            nominal = condition["is_nominal"]
            value = 2.0 * mean if nominal else mean + OFFSETS[condition["condition_id"]]
            fallen = not nominal and condition["condition_id"] == 0
            rows.append(dict(
                algo=algo, task=task, train_seed=seed, condition_id=condition["condition_id"],
                condition_str=condition["condition_str"], mass_kg=condition["mass_kg"],
                friction_multiplier=condition["friction_multiplier"], is_ood=condition["is_ood"],
                is_nominal=nominal, eval_seed=reset, **{"return": value}, length=100,
                terminated=fallen, truncated=not fallen, protocol=protocol, eval_mode=mode,
                config_hash=config_hash, checkpoint_sha256=digest_of(algo, task, seed),
                checkpoint=checkpoint))
    return pd.DataFrame(rows)


def external_frame(algo, task, seed, family, mean):
    """Three gain levels (or 2 x 2 levels) with two episodes each; the nominal cell returns 2 x mean."""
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
        for reset in GRID.reset_seeds:
            rows.append(dict(
                algo=algo, task=task, train_seed=seed, condition_id=index, eval_seed=reset,
                protocol="analysis", **{"return": 2.0 * mean if nominal else 2.0 * mean * scale},
                length=100, terminated=False, truncated=True, is_ood=not nominal, is_nominal=nominal,
                eval_mode=family, checkpoint_sha256=digest_of(algo, task, seed),
                config_hash=config_hash_of(algo), **levels))
    return pd.DataFrame(rows)


def checkpoint_payload(algo):
    """An SR payload (encoder, forward head, probe, actor with one buffer) or an RMA one."""
    linear = lambda rows, cols: {"weight": torch.zeros(rows, cols), "bias": torch.zeros(rows)}  # noqa: E731
    if algo.startswith("rma"):
        return {"state_dict": {"encoder.0.weight": torch.zeros(4, 6), "policy.0.weight": torch.zeros(3, 8),
                               "action_scale": torch.ones(3)}}
    return {"encoder": linear(4, 4), "forward_head": linear(6, 5), "probe": linear(2, 4),
            "actor": {"net.0.weight": torch.zeros(6, 4), "action_scale": torch.ones(3)},
            "cfg": {"device": "cpu"}}


def job_of(root, protocol, algo, task, seed):
    return Path(root) / "runs" / protocol / algo / task / f"seed{seed}"


def write_job(root, manifests, protocol, algo, task, seed, modes, mean, device="cpu", state="DONE"):
    """One formal job folder: config, training receipt, metrics, checkpoint and its evaluations.

    `state` is "DONE" (every rule of `modes` evaluated), "TRAINED" (training finished, no
    evaluation yet) or "TRAINING" (no training receipt, no checkpoint).
    """
    root = Path(root)
    job = job_of(root, protocol, algo, task, seed)
    job.mkdir(parents=True)
    config_hash, commit = config_hash_of(algo), commit_of(root)
    config = dict(R.static_config(algo) if not algo.startswith("rma") else dict(batch_size=32),
                  device=device, config_hash=config_hash, code_sha=commit)
    (job / "config.json").write_text(json.dumps(config))
    if state == "TRAINING":
        (job / "status.json").write_text(json.dumps(dict(state="TRAINING", pid=1)))
        return
    digest = digest_of(algo, task, seed)
    (job / "trained.json").write_text(json.dumps(dict(
        protocol=protocol, algo=algo, task=task, train_seed=seed, commit=commit, config_hash=config_hash,
        real_transitions=3_000_000, checkpoint_sha256=digest)))
    (job / "train_metrics.json").write_text(json.dumps(dict(
        train_wall_s=3600.0 * (seed + 1), peak_rss_bytes=(2 ** 30) * (1 + seed % 3))))
    (job / "ckpt").mkdir()
    torch.save(checkpoint_payload(algo), job / "ckpt" / "final.pt")
    if state == "TRAINED":
        (job / "status.json").write_text(json.dumps(dict(state="TRAINED", real_transitions=3_000_000)))
        return
    primary = sr.RECIPE_SPECS[protocol]["modes"][algo]
    for mode in modes:
        frame = episodes(algo, task, seed, mean, mode, protocol, config_hash,
                         f"runs/{protocol}/{algo}/{task}/seed{seed}/ckpt/final.pt")
        frame.to_parquet(job / f"episodes.{mode}.parquet", index=False)
        receipt = dict(
            protocol=protocol, algo=algo, task=task, train_seed=seed, eval_mode=mode,
            config_hash=config_hash, real_transitions=3_000_000, device="cpu",
            checkpoint=f"runs/{protocol}/{algo}/{task}/seed{seed}/ckpt/final.pt", checkpoint_sha256=digest,
            commit=commit, started_at="2026-12-07T00:00:00+00:00", eval_grid="test", state="DONE",
            episodes_file=f"runs/{protocol}/{algo}/{task}/seed{seed}/episodes.{mode}.parquet",
            n_eval_episodes=len(frame), eval_wall_s=1.0, finished_at="2026-12-07T01:00:00+00:00")
        (job / f"evaluation.{mode}.json").write_text(json.dumps(receipt))
        (job / (f"status.{mode}.json" if mode != primary else "status.json")).write_text(
            json.dumps(dict(state="DONE")))
        manifests.setdefault((root, protocol), []).append(receipt)


def commit_of(root):
    return dict(full=COMMITS["full"], abl=COMMITS["abl"], out=COMMITS["out"], rmap=COMMITS["rmap"],
                nobeta=COMMITS["nobeta"])[Path(root).name]


def write_analysis(root, receipts, algo, task, seed, mode, mean, kind, protocol, z=None):
    """One supplementary evaluation: its episode file and its manifest receipt."""
    folder = Path(root) / algo / task / f"seed{seed}"
    folder.mkdir(parents=True, exist_ok=True)
    checkpoint = f"/elsewhere/{algo}/{task}/seed{seed}/ckpt/final.pt"
    if kind == "external_grid":
        frame = external_frame(algo, task, seed, mode, mean)
    else:
        frame = episodes(algo, task, seed, mean, mode, protocol, config_hash_of(algo), checkpoint)
    path = folder / f"episodes.{mode}.parquet"
    frame.to_parquet(path, index=False)
    receipts.append(dict(
        protocol=protocol, algo=algo, task=task, train_seed=seed, eval_mode=mode,
        analysis_grid=mode if kind == "external_grid" else "test", analysis_kind=kind,
        base_mode=sr.RECIPE_SPECS[protocol]["modes"][algo], config_hash=config_hash_of(algo),
        checkpoint_sha256=digest_of(algo, task, seed), real_transitions=3_000_000, state="DONE",
        n_eval_episodes=len(frame), episodes_file=str(path.relative_to(root)), z=z,
        checkpoint=checkpoint, device="cpu", threads=1, started_at="2026-12-07T02:00:00+00:00",
        finished_at="2026-12-07T03:00:00+00:00", reproduction=None,
        code=dict(commit="f" * 40, code_dirty=False, file_sha256={})))


def decode_row(algo, task, seed):
    ridge = dict(test_r2=[0.5, 0.6], test_r2_mean=0.55, fitted_cells=2, test_cells=2)
    return dict(algo=algo, task=task, train_seed=seed, base_mode="betamin", state="DONE",
                checkpoint_sha256=digest_of(algo, task, seed), config_hash=config_hash_of(algo),
                ridge_r2=dict(all=ridge, in_range=None, out_of_range=dict(ridge, test_r2_mean=0.4)),
                between_variance_fraction=0.02 + 0.01 * seed,
                probe_head_r2=dict(mass=0.9, friction=0.8, mean=0.85), probe_trained=True, samples=100 + seed)


def make_world(root, omit=(), gap=GAP):
    """Write the synthetic inputs under `root`; `omit` drops whole arms, `gap` sets the C3 difference."""
    root = Path(root)
    full, abl, out, rmap, nobeta, rma, analysis = (root / name for name in ROOT_NAMES)
    manifests, receipts = {}, []
    present = lambda algo: algo not in omit  # noqa: E731

    def arm(algo, protocol, base, seeds, tasks=R.TASKS, shift=0.0, modes=None, **options):
        if not present(algo):
            return
        modes = modes or (sr.RECIPE_SPECS[protocol]["modes"][algo],)
        for task in tasks:
            for seed in seeds:
                write_job(base, manifests, protocol, algo, task, seed, modes, target(task, seed) + shift,
                          **options)

    arm("sr_full", F, full, SEEDS_5, device="cuda")
    arm("sr_full_nodyn", sr.ABLATION_PROTOCOL, abl, (0, 1), shift=30.0)
    arm("sr_full_noprobe", sr.ABLATION_PROTOCOL, abl, (0, 1), shift=-100.0)
    arm("sr_full_nodyn", sr.ABLATION_V2_PROTOCOL, out, (3,), shift=30.0)
    arm("sr_full_noprobe", sr.ABLATION_V2_PROTOCOL, out, (3,), tasks=("hopper",), shift=-100.0)
    arm("attr_plain_pert", A, out, (0, 1, 2), shift=-gap)
    arm("attr_plain", A, out, (0, 1, 2), shift=300.0)  # C2 = attr_plain_pert − attr_plain = −700
    arm("attr_nopert", A, out, (0, 1))
    arm("attr_nohist", A, out, (0, 1), tasks=("hopper",))
    for task in R.TASKS:  # one trained-but-unevaluated and one still-training job of the P0 arm
        write_job(out, manifests, A, "attr_nopert", task, 2, ("betamin",), 0.0, state="TRAINED")
        write_job(out, manifests, A, "attr_nopert", task, 3, ("betamin",), 0.0, state="TRAINING")
    write_job(out, manifests, A, "attr_labelenc", "hopper", 0, ("betamin",), 0.0, state="TRAINING")
    arm("rma_fixed", sr.RMA_FIXED_PROTOCOL, out, (0, 1, 2), shift=-500.0)
    arm("rma_fixed_pert", sr.RMA_FIXED_PROTOCOL, out, (0, 1, 2), shift=-450.0)
    arm("sr_rma_plus", P, rmap, (1,), tasks=("hopper",), shift=-200.0, modes=("beta1", "betamin"), device="cuda")
    arm("sr_rma_plus", P, rmap, (0, 1), tasks=("halfcheetah",), shift=-200.0, modes=("beta1", "betamin"),
        device="cuda")
    arm(sr.NO_BETA_ALGO, N, nobeta, (0, 1), tasks=("hopper",), shift=-300.0, device="cuda")
    write_job(nobeta, manifests, N, sr.NO_BETA_ALGO, "hopper", 2, ("beta1",), 0.0, state="TRAINED", device="cuda")

    for task in R.TASKS:  # the original RMA: five seeds in one file, no eval_mode column
        frame = pd.concat([episodes("rma", task, seed, 0.5 * target(task, seed), "primary", "shared", "",
                                    f"/data/jobs/shared/rma/{task}/seed{seed}/ckpt/final.pt").drop(
            columns=["eval_mode", "config_hash", "checkpoint_sha256"]) for seed in SEEDS_5], ignore_index=True)
        path = rma / "shared" / "rma" / task / "episodes.parquet"
        path.parent.mkdir(parents=True, exist_ok=True)
        frame.to_parquet(path, index=False)

    if present("sr_full"):  # supplementary evaluations of Full: every rule, the gate on hopper only
        for task in R.TASKS:
            for seed in SEEDS_5:
                write_analysis(analysis, receipts, "sr_full", task, seed, "beta1",
                               target(task, seed) + BETA1_SHIFT(seed), "deployment", F)
                for family in R.EXTERNAL:
                    write_analysis(analysis, receipts, "sr_full", task, seed, family, target(task, seed),
                                   "external_grid", F)
            for seed in SEEDS_5[:3]:
                for mode, shift in INTERVENTION_SHIFT.items():
                    write_analysis(analysis, receipts, "sr_full", task, seed, mode, target(task, seed) + shift,
                                   "representation_intervention", F,
                                   z=dict(Z, between_cell_variance=0.01 * (seed + 1)))
        for seed in SEEDS_5[:3]:
            write_analysis(analysis, receipts, "sr_full", "hopper", seed, "gated",
                           target("hopper", seed) + GATED_SHIFT(seed), "deployment", F)
    if present("sr_rma_plus"):
        for mode, shift in INTERVENTION_SHIFT.items():
            write_analysis(analysis, receipts, "sr_rma_plus", "hopper", 1, mode,
                           target("hopper", 1) - 200.0 + shift, "representation_intervention", P,
                           z=dict(Z, between_cell_variance=1e-12))
    (analysis / "analysis_manifest.jsonl").write_text("".join(json.dumps(row) + "\n" for row in receipts))
    decoded = [decode_row("sr_full", task, seed) for task in R.TASKS for seed in SEEDS_5]
    decoded += [decode_row("sr_full_nodyn", task, seed) for task in R.TASKS for seed in (0, 1)]
    decoded += [decode_row("sr_rma_plus", "hopper", 1)]
    (analysis / "z_decode_manifest.jsonl").write_text("".join(json.dumps(row) + "\n" for row in decoded))
    for (base, protocol), rows in manifests.items():
        folder = base / "reports" / "sr_rma"
        folder.mkdir(parents=True, exist_ok=True)
        (folder / f"{sr.RECIPE_SPECS[protocol]['manifest']}.jsonl").write_text(
            "".join(json.dumps(row) + "\n" for row in rows))
        (folder / sr.RECIPE_SPECS[protocol]["freeze"]).write_text(json.dumps(dict(
            protocol=protocol, tag=sr.RECIPE_SPECS[protocol]["tag"], commit=commit_of(base))))
    return root


KEY_OF = {"out": "root", "full": "full_root", "abl": "ablation_root", "rmap": "rma_plus_root",
          "nobeta": "no_beta_root", "rma": "rma_episodes_root", "analysis": "analysis_root"}


def roots_of(root):
    root = Path(root)
    return {**{key: root / name for name, key in KEY_OF.items()}, "out": root / "report"}


def argv_of(roots, archived=()):
    """The command line for `roots`; the archived verdict is off unless `archived` gives its arguments."""
    return [item for key, value in roots.items() for item in ("--" + key.replace("_", "-"), str(value))] + (
        list(archived) or ["--no-archived-verdict"])


def clone(source, target):
    shutil.copytree(source, target)
    return target


@pytest.fixture(scope="module")
def world(tmp_path_factory):
    return make_world(tmp_path_factory.mktemp("attribution-world"))


def row_of(rows, **where):
    found = [row for row in rows if all(row[key] == value for key, value in where.items())]
    assert len(found) == 1, where
    return found[0]


# --------------------------------------------------------------------------- #
def test_receipt_validation_rejects_a_mismatched_checkpoint_digest(world, tmp_path):
    root = clone(world, tmp_path / "digest")
    trained = job_of(root / "full", F, "sr_full", "hopper", 0) / "trained.json"
    receipt = json.loads(trained.read_text())
    receipt["checkpoint_sha256"] = "0" * 64
    trained.write_text(json.dumps(receipt))
    with pytest.raises(ValueError, match="trained.json has checkpoint_sha256"):
        R.build(roots_of(root), GRID)
    root = clone(world, tmp_path / "digest2")
    done = job_of(root / "full", F, "sr_full", "hopper", 0) / "evaluation.betamin.json"
    receipt = json.loads(done.read_text())
    receipt["checkpoint_sha256"] = "1" * 64
    done.write_text(json.dumps(receipt))
    with pytest.raises(ValueError, match="not the same finished evaluation"):
        R.build(roots_of(root), GRID)


@pytest.mark.parametrize("damage, message", [
    ("shard", "episode file of a DONE receipt is missing"),
    ("analysis_file", "the episode file of analysis receipt .* is missing"),
    ("duplicate", "duplicate episodes"),
    ("nonfinite", "non-finite episode return"),
    ("short_rma", "not five seeds on the full grid"),
    ("two_commits", "more than one commit"),
    ("orphan_done", "is DONE but the sr_no_beta manifest has no row"),
    ("count", "n_eval_episodes=9"),
])
def test_inconsistent_data_is_refused(world, tmp_path, damage, message):
    root = clone(world, tmp_path / damage)
    full_job = job_of(root / "full", F, "sr_full", "hopper", 0)
    if damage == "shard":
        (full_job / "episodes.betamin.parquet").unlink()
    elif damage == "analysis_file":
        manifest = root / "analysis" / "analysis_manifest.jsonl"
        first = json.loads(manifest.read_text().splitlines()[0])
        (root / "analysis" / first["episodes_file"]).unlink()
    elif damage == "duplicate":
        path = full_job / "episodes.betamin.parquet"
        pd.concat([pd.read_parquet(path), pd.read_parquet(path).head(1)]).to_parquet(path, index=False)
    elif damage == "nonfinite":
        path = full_job / "episodes.betamin.parquet"
        frame = pd.read_parquet(path)
        frame.loc[0, "return"] = float("inf")
        frame.to_parquet(path, index=False)
    elif damage == "short_rma":
        path = root / "rma" / "shared" / "rma" / "walker2d" / "episodes.parquet"
        pd.read_parquet(path).query("train_seed != 4").to_parquet(path, index=False)
    elif damage == "two_commits":  # one job made consistent with another commit
        job = job_of(root / "out", A, "attr_plain_pert", "hopper", 0)
        for name in ("trained.json", "evaluation.beta1.json"):
            path = job / name
            path.write_text(path.read_text().replace(COMMITS["out"], "9" * 40))
        manifest = root / "out" / "reports" / "sr_rma" / f"{sr.RECIPE_SPECS[A]['manifest']}.jsonl"
        manifest.write_text(manifest.read_text().replace(COMMITS["out"] + "\"", "9" * 40 + "\"", 1))
    elif damage == "orphan_done":
        shutil.copytree(job_of(root / "nobeta", N, sr.NO_BETA_ALGO, "hopper", 1),
                        job_of(root / "nobeta", N, sr.NO_BETA_ALGO, "hopper", 2), dirs_exist_ok=True)
    elif damage == "count":
        manifest = root / "full" / "reports" / "sr_rma" / f"{sr.RECIPE_SPECS[F]['manifest']}.jsonl"
        rows = [json.loads(line) for line in manifest.read_text().splitlines()]
        rows[0]["n_eval_episodes"] = 9
        manifest.write_text("".join(json.dumps(row) + "\n" for row in rows))
    with pytest.raises(ValueError, match=message):
        R.build(roots_of(root), GRID)


def test_two_rules_of_one_checkpoint_must_share_the_digest(world, tmp_path):
    root = clone(world, tmp_path / "rules")
    manifest = root / "analysis" / "analysis_manifest.jsonl"
    rows = [json.loads(line) for line in manifest.read_text().splitlines()]
    beta1 = next(row for row in rows if row["eval_mode"] == "beta1" and row["task"] == "hopper")
    beta1["checkpoint_sha256"] = "2" * 64
    shard = root / "analysis" / Path(beta1["episodes_file"]).parent / "episodes.beta1.parquet"
    frame = pd.read_parquet(shard)
    frame["checkpoint_sha256"] = "2" * 64
    frame.to_parquet(shard, index=False)
    manifest.write_text("".join(json.dumps(row) + "\n" for row in rows))
    with pytest.raises(ValueError, match="evaluated different checkpoints"):
        R.build(roots_of(root), GRID)


def test_main_table_intervals_and_small_samples(world):
    result = R.build(roots_of(world), GRID)
    full = row_of(result["t1"], algo="sr_full", task="hopper")
    assert full["metrics"]["full"]["n"] == 5 and full["metrics"]["full"]["ci_low"] < full["metrics"]["full"]["mean"]
    assert full["sources"] == ["archived:full_root"] and full["mode"] == "betamin"
    rma = row_of(result["t1"], algo="rma", task="walker2d")
    assert rma["metrics"]["full"]["seeds"] == [0, 1, 2, 3, 4]
    assert rma["metrics"]["termination_rate"]["mean"] == pytest.approx(0.25)
    plus = row_of(result["t1"], algo="sr_rma_plus", task="hopper")
    assert plus["metrics"]["full"]["n"] == 1 and plus["metrics"]["full"]["ci_low"] is None
    noprobe = row_of(result["t1"], algo="sr_full_noprobe", task="hopper")
    assert noprobe["metrics"]["full"]["seeds"] == [0, 1, 3]
    assert noprobe["sources"] == ["archived:ablation_root", "archived:root"]
    text = R.render(result)
    line = next(item for item in text.splitlines() if item.startswith("| RMA+ | hopper |"))
    assert "n<3" in line and "[" not in line.split("|")[4]
    line = next(item for item in text.splitlines() if item.startswith("| Full | hopper |"))
    stat = R.seed_interval([target("hopper", seed) for seed in SEEDS_5])
    assert stat["mean"] == pytest.approx(1197.0) and stat["n"] == 5
    assert line.split("|")[4].strip() == f"1,197.0 (n=5) [{stat['ci_low']:,.1f}, {stat['ci_high']:,.1f}]"


def test_seeds_of_one_arm_are_merged_from_two_roots(world):
    result = R.build(roots_of(world), GRID)
    nodyn = row_of(result["t2"]["supervision"]["members"], algo="sr_full_nodyn", task="hopper")
    assert nodyn["seeds"] == [0, 1, 3] and nodyn["n"] == 3
    assert nodyn["where"] == "0,1←ablation_root; 3←root"
    assert nodyn["position"].startswith("probe only") and "config_source" in nodyn
    gaps = [gap for gap in result["gaps"] if gap["algo"] == "sr_full_nodyn" and gap["task"] == "hopper"
            and gap["kind"] == "formal"]
    assert sorted((gap["seed"], gap["root"]) for gap in gaps) == [(2, "ablation_root"), (4, "root")]
    contrast = row_of(result["t2"]["supervision"]["rows"], algo="sr_full_nodyn", task="hopper")
    assert contrast["test"] == "welch" and (contrast["left_n"], contrast["right_n"]) == (3, 5)
    # Welch over the seeds each arm has: nodyn 0, 1, 3 (merged) against Full 0-4, not a seed-matched subset
    expected = (np.mean([target("hopper", seed) + 30.0 for seed in (0, 1, 3)])
                - np.mean([target("hopper", seed) for seed in SEEDS_5]))
    assert contrast["difference"] == pytest.approx(expected)
    positions = {member["algo"]: member["switches"] for member in result["t2"]["factorial"]["members"]
                 if member["task"] == "hopper"}
    assert [tuple(positions[algo][key] for key in ("z", "D", "beta")) for algo in R.FACTORIAL] == [
        (1, 1, 1), (1, 1, 0), (1, 0, 1), (1, 0, 0), (0, 1, 1), (0, 1, 0), (0, 0, 1), (0, 0, 0)]
    assert [member["position"] for member in result["t2"]["supervision"]["members"] if member["task"] == "hopper"
            and member["algo"] != "sr_full"][:2] == ["probe only (λ_dyn 1, λ_probe 0.1, λ_cons 0.1; privileged critic)",
                                                    "prediction only (λ_dyn 1, λ_probe 0, λ_cons 0.1; privileged critic)"]


def test_holm_adjusts_every_p_value_of_its_table(world):
    result = R.build(roots_of(world), GRID)
    for rows in (result["contrasts"], result["t2"]["supervision"]["rows"], result["t3"]["rows"],
                 result["t4"]["rows"]):
        tested = [row for row in rows if row["p"] is not None]
        adjusted = S.holm([row["p"] for row in tested])
        assert [row["p_holm"] for row in tested] == pytest.approx(adjusted["adjusted"])
        assert [row["rejected"] for row in tested] == adjusted["rejected"]
        assert all(row["p_holm"] is None for row in rows if row["p"] is None)
    text = R.render(result)
    assert text.count("| p Holm |") >= 5 and "Holm over all" in text


def test_gate_waits_for_missing_arms_and_reads_the_branch(world, tmp_path):
    gate = R.build(roots_of(world), GRID)["gate"]
    assert gate["state"] == "READY" and gate["branch"] == "I" and gate["missing_inputs"] == []
    assert gate["c3_tasks_passing"] == ["hopper", "halfcheetah", "walker2d"]
    assert set(gate["c3"]) == set(R.TASKS) and all(item["p_holm_tasks"] < 0.05 for item in gate["c3"].values())
    expected = (np.mean([target("hopper", seed) for seed in SEEDS_5])
                - np.mean([target("hopper", seed) - GAP for seed in (0, 1, 2)]))
    assert gate["c3"]["hopper"]["difference"] == pytest.approx(expected) and expected > 0
    assert gate["c3"]["hopper"]["test"] == "welch"
    assert not gate["complete"] and gate["seeds"]["rma_fixed/hopper"] == 3
    assert gate["c1"]["evaluated"] and gate["c1"]["significant_tasks"] == [] and gate["c1"]["any_significant"] is False
    assert gate["c2"]["evaluated"] and gate["c2"]["significant_tasks"] == ["hopper", "halfcheetah", "walker2d"]
    assert gate["rule"]["branch_i"]["when"].startswith("C3 = Full - attr_plain_pert")

    root = clone(world, tmp_path / "waiting")
    gate = R.build(dict(roots_of(root), root=root / "nowhere"), GRID)["gate"]
    assert gate["state"] == "WAITING_FOR_DATA" and gate["branch"] is None and "c3_tasks_passing" not in gate
    assert {(item["algo"], item["seeds"]) for item in gate["missing_inputs"]} == {
        ("attr_plain_pert", 0), ("rma_fixed", 0), ("rma_fixed_pert", 0)}
    assert len(gate["missing_inputs"]) == 9
    assert gate["c1"]["evaluated"] is False and gate["c2"]["evaluated"] is False

    gate = R.build(roots_of(make_world(tmp_path / "neutral", gap=3.0)), GRID)["gate"]
    assert gate["state"] == "READY" and gate["branch"] == "II" and gate["c3_tasks_passing"] == []


def test_c7_is_welch_and_c8_is_paired(world):
    result = R.build(roots_of(world), GRID)
    c7 = row_of(result["contrasts"], id="C7", task="hopper")
    assert (c7["test"], c7["same_checkpoint"]) == ("welch", False)
    assert (c7["left_algo"], c7["right_algo"], c7["left_mode"], c7["right_mode"]) == (
        "sr_full", sr.NO_BETA_ALGO, "betamin", "beta1")
    assert (c7["left_n"], c7["right_n"]) == (5, 2) and c7["per_seed"] is None and c7["differences"] is None
    expected = (np.mean([target("hopper", seed) for seed in SEEDS_5])
                - np.mean([target("hopper", seed) - 300.0 for seed in (0, 1)]))
    assert c7["difference"] == pytest.approx(expected) and expected > 0
    missing = row_of(result["contrasts"], id="C7", task="walker2d")
    assert missing["difference"] is None and missing["test"] is None and missing["right_n"] == 0
    for part, n in (("betamin - beta1", 5), ("gated - betamin", 3)):  # the gate exists on seeds 0-2
        c8 = row_of(result["contrasts"], id="C8", task="hopper", contrast=part)
        assert (c8["test"], c8["same_checkpoint"], c8["n"]) == ("paired", True, n)
        assert c8["per_seed"] == pytest.approx([left - right for left, right in zip(c8["left_values"], c8["right_values"])])
    beta = row_of(result["contrasts"], id="C8", task="hopper", contrast="betamin - beta1")
    assert beta["difference"] == pytest.approx(70.0)  # mean of 50 + 10 s over seeds 0-4
    gated = row_of(result["contrasts"], id="C8", task="hopper", contrast="gated - betamin")
    assert gated["difference"] == pytest.approx(np.mean([GATED_SHIFT(seed) for seed in (0, 1, 2)]))
    elsewhere = row_of(result["contrasts"], id="C8", task="walker2d", contrast="gated - betamin")
    assert elsewhere["difference"] is None
    assert len([row for row in result["contrasts"] if row["id"] == "C9"]) == 6
    text = R.render(result)
    assert "| C7 | Full - sr_full_nobeta | hopper |" in text and "data missing" in text
    assert "| welch |" in text and "| paired |" in text


def test_deployment_interventions_and_decodability(world):
    result = R.build(roots_of(world), GRID)
    full = row_of(result["t3"]["groups"], algo="sr_full", task="hopper")
    assert full["summaries"]["betamin"]["values"] == pytest.approx([target("hopper", seed) for seed in SEEDS_5])
    assert full["summaries"]["beta1"]["n"] == 5 and full["summaries"]["gated"]["n"] == 3
    plus = row_of(result["t3"]["groups"], algo="sr_rma_plus", task="hopper")
    assert plus["primary"] == "beta1" and plus["summaries"]["gated"]["n"] == 0
    assert "rma_fixed" not in {group["algo"] for group in result["t3"]["groups"]}
    assert row_of(result["t3"]["rows"], algo="sr_full", task="hopper", contrast="betamin − beta1")["n"] == 5
    zzero = row_of(result["t4"]["rows"], algo="sr_full", task="hopper", contrast="zzero − normal")
    assert zzero["test"] == "paired" and zzero["n"] == 3
    assert zzero["difference"] == pytest.approx(INTERVENTION_SHIFT["zzero"])
    plus_z = row_of(result["t4"]["rows"], algo="sr_rma_plus", task="hopper", contrast="zfreeze − normal")
    assert (plus_z["left_n"], plus_z["test"]) == (1, None) and plus_z["n"] is None
    assert "at least two seeds" in plus_z["reason"]
    decoded = row_of(result["t4"]["decodability"], algo="sr_full", task="hopper")
    assert decoded["n_seeds"] == 5 and decoded["ridge_r2"]["in_range"] is None
    assert decoded["ridge_r2"]["out_of_range"] == pytest.approx(0.4)
    variance = row_of(result["t4"]["between_cell_variance"], algo="sr_full", task="hopper")
    assert variance["values"] == pytest.approx([0.01, 0.02, 0.03])
    # every archived checkpoint is expected to have the four interventions, the three external grids
    # and a decodability row: Full has them for seeds 0-2 only (the gate rule is not expected)
    full_gaps = {(gap["task"], gap["seed"], gap["mode"]) for gap in result["gaps"]
                 if gap["kind"] in ("analysis", "decodability") and gap["algo"] == "sr_full"}
    assert full_gaps == {(task, seed, mode) for task in R.TASKS for seed in (3, 4)
                         for mode in R.INTERVENTIONS}
    nodyn_gaps = [gap for gap in result["gaps"] if gap["kind"] in ("analysis", "decodability")
                  and gap["algo"] == "sr_full_nodyn"]
    assert {(gap["task"], gap["seed"], gap["mode"]) for gap in nodyn_gaps} == {
        (task, seed, mode) for task in R.TASKS for seed in (0, 1, 3)
        for mode in (*R.INTERVENTIONS, *R.EXTERNAL, *(("z_decode",) if seed == 3 else ()))}
    text = R.render(result)
    assert "| Full | betamin − beta1 | hopper |" in text and "| Full | zzero − normal | hopper |" in text


def test_compute_table_counts_the_inference_parameters(world):
    result = R.build(roots_of(world), GRID)
    full = row_of(result["t5"], algo="sr_full", task="hopper")
    assert (full["devices"], full["n_jobs"], full["n_trained"]) == (["cuda"], 5, 5)
    assert full["mean_train_wall_s"] == pytest.approx(3600.0 * 3) and full["max_peak_rss_bytes"] == 3 * 2 ** 30
    assert full["parameters"] == dict(encoder=20, forward_head=36, probe=10, actor=24, inference_total=90)
    assert R.parameters_text(full) == "encoder 20 + forward_head 36 + probe 10 + actor 24 = 90"
    repaired = row_of(result["t5"], algo="rma_fixed", task="hopper")
    assert repaired["parameters"] == dict(state_dict=48, inference_total=48)
    assert R.parameters_text(repaired) == "48 (adapter state_dict)"
    training = row_of(result["t5"], algo="attr_labelenc", task="hopper")
    assert (training["n_jobs"], training["n_trained"], training["parameters"]) == (1, 0, None)
    assert training["devices"] == ["cpu"] and R.parameters_text(training) == R.MISSING
    original = row_of(result["t5"], algo="rma", task="hopper")
    assert original["n_jobs"] == 0 and original["devices"] == []


def test_external_grids_report_plain_level_means(world):
    result = R.build(roots_of(world), GRID)
    gain = row_of(result["t6"], algo="sr_full", task="hopper", family="ext_gain")
    assert gain["n_seeds"] == 5 and [cell["level"] for cell in gain["cells"]] == [[0.5], [1.0], [1.5]]
    nominal = next(cell for cell in gain["cells"] if cell["level"] == [1.0])
    assert nominal["mean"] == pytest.approx(np.mean([2.0 * target("hopper", seed) for seed in SEEDS_5]))
    damping = row_of(result["t6"], algo="sr_full", task="hopper", family="ext_damping")
    assert len(damping["cells"]) == 4 and all(len(cell["level"]) == 2 for cell in damping["cells"])
    # RMA+ has no external-grid receipt in this world: no row, and a gap per family
    assert not [group for group in result["t6"] if group["algo"] == "sr_rma_plus"]
    assert {gap["mode"] for gap in result["gaps"] if gap["algo"] == "sr_rma_plus" and gap["task"] == "hopper"
            and gap["kind"] == "analysis"} == set(R.EXTERNAL)
    text = R.render(result)
    assert "### ext_gain" in text and "### ext_gravity" in text


def test_cli_writes_three_files_and_never_touches_the_inputs(world, tmp_path, capsys):
    roots = roots_of(world)
    before = {path: path.stat().st_mtime_ns for path in world.rglob("*") if path.is_file()}
    out = tmp_path / "report"
    roots["out"] = out
    assert R.main(argv_of(roots), grid=GRID) == 0
    for name in ("attribution_tables.md", "attribution_verdict.json", "attribution_gate.json"):
        assert (out / name).is_file()
    assert before == {path: path.stat().st_mtime_ns for path in world.rglob("*") if path.is_file()}
    assert sorted(path.name for path in world.iterdir()) == sorted(ROOT_NAMES)  # nothing written into the inputs
    verdict = json.loads((out / "attribution_verdict.json").read_text())
    gate = json.loads((out / "attribution_gate.json").read_text())
    assert gate == verdict["gate"] and gate["state"] == "READY" and gate["branch"] == "I"
    assert set(verdict) >= {"t1", "t2", "t3", "t4", "t5", "t6", "contrasts", "gaps", "anomalies", "gate"}
    assert verdict["conventions"]["cells"] == {task: 4 for task in R.TASKS}
    text = (out / "attribution_tables.md").read_text()
    for heading in ("## T1", "## T2", "## T3", "## T4", "## T5", "## T6", "## C1-C9", "## G-P0 gate", "## Gaps"):
        assert heading in text
    assert "**State: READY** — branch I." in text and "job state TRAINING" in text
    assert "trained, evaluation not finished" in text
    assert "batch 256" in text and "batch 32" in text
    assert "gate: READY, branch I" in capsys.readouterr().out


def test_absent_roots_are_gaps_not_errors(tmp_path):
    roots = {name: tmp_path / "nowhere" / name for name in R.DEFAULTS}
    result = R.build(roots, GRID)
    assert result["gate"]["state"] == "WAITING_FOR_DATA" and result["gate"]["branch"] is None
    assert all(row["metrics"]["full"]["n"] == 0 for row in result["t1"])
    assert not result["t3"]["groups"] and not result["t4"]["groups"] and not result["t6"]
    missing = {(gap["algo"], gap["task"], gap["seed"], gap["mode"]) for gap in result["gaps"]}
    assert ("sr_full", "hopper", 0, "betamin") in missing and ("rma", "walker2d", 4, "primary") in missing
    assert len(missing) == len(result["gaps"])
    text = R.render(result)
    assert text.count("| — |") > 100 and "## Gaps" in text
    roots["out"] = tmp_path / "empty"
    assert R.main(argv_of(roots), grid=GRID) == 0
    assert json.loads((tmp_path / "empty" / "attribution_gate.json").read_text())["state"] == "WAITING_FOR_DATA"


def test_recipe_contrasts_are_read_from_the_committed_recipe():
    recipe = json.loads((R.ROOT / sr.ATTRIBUTION_RECIPE).read_text())
    specs = R.parse_contrasts(recipe)
    assert [spec["id"] for spec in specs] == [f"C{index}" for index in range(1, 10)]
    assert specs[7]["parts"] == [
        dict(text="betamin - beta1", left="betamin", right="beta1", same_checkpoint=True),
        dict(text="gated - betamin", left="gated", right="betamin", same_checkpoint=True)]
    assert specs[0]["parts"] == [dict(text="Full - attr_nopert", left="Full", right="attr_nopert", same_checkpoint=False)]
    assert (R.resolve("Full"), R.resolve("original RMA"), R.resolve("attr_nopert")) == (
        "sr_full", "rma", "attr_nopert")
    with pytest.raises(ValueError, match="does not know"):
        R.resolve("nobody")
    with pytest.raises(ValueError, match="unreadable comparison"):
        R.parse_contrasts(dict(contrasts=[dict(id="C0", comparison="A and B")]))
    broken = dict(recipe, contrasts=[dict(recipe["contrasts"][0], comparison="Full - nobody")])
    with pytest.raises(ValueError, match="does not know"):
        R.contrast_rows(R.Store(), R.parse_contrasts(broken))


def test_learning_curve_receipts_are_tabulated_by_training_step(world, tmp_path):
    root = clone(world, tmp_path / "world")
    analysis = root / "analysis"
    manifest = analysis / "analysis_manifest.jsonl"
    lines = manifest.read_text().splitlines()
    template = next(json.loads(line) for line in lines
                    if json.loads(line)["analysis_kind"] == "deployment")
    for step in (500_000, 1_000_000):
        frame = pd.read_parquet(analysis / template["episodes_file"])
        frame["eval_mode"] = f"lc{step}"
        path = analysis / Path(template["episodes_file"]).parent / f"episodes.lc{step}.parquet"
        frame.to_parquet(path, index=False)
        lines.append(json.dumps(dict(
            template, eval_mode=f"lc{step}", analysis_kind="learning_curve",
            analysis_grid="test_third", step=step, real_transitions=step,
            n_eval_episodes=len(frame), episodes_file=str(path.relative_to(analysis)))))
    manifest.write_text("\n".join(lines) + "\n")
    result = R.build(roots_of(root), GRID)
    points = [row for row in result["t7"] if (row["algo"], row["task"]) == (template["algo"], template["task"])]
    assert [row["step"] for row in points] == [500_000, 1_000_000]
    assert all(row["n"] == 1 and row["cells"] == [GRID.cells(template["task"])] for row in points)
    assert "## T7 Learning curves" in R.render(result)
    # a receipt whose step disagrees with its rule is inconsistent data, not a gap
    lines[-1] = json.dumps(dict(json.loads(lines[-1]), step=999_999))
    manifest.write_text("\n".join(lines) + "\n")
    with pytest.raises(ValueError, match="matching step"):
        R.build(roots_of(root), GRID)


# --------------------------------------------------------------------------- #
# the archived verdict: the result roots of the first container are gone        #
# --------------------------------------------------------------------------- #
def verdict_of(result, path):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(result))
    return path


def effects(rows):
    return [{key: row.get(key) for key in R.EFFECT} for row in rows]


def external_receipts(root, algo, protocol, seeds, shift):
    """Append the external grids of `seeds` to the analysis manifest of a world."""
    analysis, receipts = Path(root) / "analysis", []
    for task in R.TASKS:
        for seed in seeds:
            for family in R.EXTERNAL:
                write_analysis(analysis, receipts, algo, task, seed, family, target(task, seed) + shift,
                               "external_grid", protocol)
    with (analysis / "analysis_manifest.jsonl").open("a") as handle:
        handle.write("".join(json.dumps(row) + "\n" for row in receipts))


LOST = ("full", "abl", "rmap", "nobeta", "rma")


def test_the_archived_verdict_stands_in_for_the_lost_result_roots(world, tmp_path):
    before = clone(world, tmp_path / "before")
    first = R.build(roots_of(before), GRID)
    archived = verdict_of(first, tmp_path / "archived" / "attribution_verdict.json")
    after = clone(world, tmp_path / "after")
    for name in LOST:  # the first container is gone: its roots and its analysis root
        shutil.rmtree(after / name)
    shutil.rmtree(after / "analysis")
    (after / "analysis").mkdir()
    roots = roots_of(after)
    lost = R.build(roots, GRID)
    assert row_of(lost["t1"], algo="sr_full", task="hopper")["metrics"]["full"]["n"] == 0
    assert lost["gate"]["state"] == "WAITING_FOR_DATA"
    result = R.build(roots, GRID, archived=archived)
    # every table of the archive is reproduced over its own seeds
    without = lambda rows: [{key: value for key, value in row.items() if key != "sources"} for row in rows]  # noqa: E731
    assert without(result["t1"]) == without(first["t1"])
    assert row_of(result["t1"], algo="sr_full", task="hopper")["sources"] == \
        ["archived:verdict-" + first["generated_at"][:10]]
    for name in ("factorial", "supervision"):
        assert [{k: v for k, v in m.items() if k not in ("where", "config_source", "sources")}
                for m in result["t2"][name]["members"]] == \
               [{k: v for k, v in m.items() if k not in ("where", "config_source", "sources")}
                for m in first["t2"][name]["members"]]
        assert effects(result["t2"][name]["rows"]) == effects(first["t2"][name]["rows"])
    assert effects(result["t3"]["rows"]) == effects(first["t3"]["rows"])
    assert effects(result["t4"]["rows"]) == effects(first["t4"]["rows"])
    assert effects(result["contrasts"]) == effects(first["contrasts"])
    assert result["t4"]["decodability"] == \
        [dict(row, archived_seeds=row["seeds"]) for row in first["t4"]["decodability"]]
    assert result["t4"]["between_cell_variance"] == first["t4"]["between_cell_variance"]
    assert result["gate"] == first["gate"]
    for new, old in zip(result["t6"], first["t6"]):
        assert new["n_seeds"] == old["n_seeds"] and new["archived_seeds"] == old["seeds"]
        assert new["cells"] == old["cells"]
    compute = {(row["algo"], row["task"]): row for row in result["t5"]}
    full = row_of(first["t5"], algo="sr_full", task="hopper")
    assert compute["sr_full", "hopper"]["train_wall_s"] == full["train_wall_s"]
    assert compute["sr_full", "hopper"]["archived_seeds"] == [0, 1, 2, 3, 4]
    assert compute["sr_full", "hopper"]["devices"] == full["devices"]
    assert compute["sr_full", "hopper"]["parameters"] == full["parameters"]
    assert result["archived"]["rows_checked"] > 100
    # the provenance is visible, and what the archive holds is no gap
    member = row_of(result["t2"]["factorial"]["members"], algo="sr_full", task="hopper")
    assert member["where"] == "0,1,2,3,4←verdict-" + first["generated_at"][:10]
    assert not [gap for gap in result["gaps"] if gap["kind"] in ("formal", "archived", "supplementary")
                and gap["algo"] in ("sr_full", "rma")]
    # what the archive lacked is still a gap: no seed of rma_fixed beyond the first three
    assert {gap["seed"] for gap in result["gaps"] if gap["kind"] == "formal" and gap["algo"] == "rma_fixed"
            and gap["task"] == "hopper"} == {3, 4}
    text = R.render(result)
    assert "Archived verdict" in text and "5 archived" in text and "5 seed(s) archived" in text
    # the original RMA files are gone as well: their five seeds come from the archive too
    assert row_of(result["t1"], algo="rma", task="walker2d")["metrics"]["full"]["n"] == 5


def test_a_seed_of_the_archive_and_a_seed_of_this_container_form_one_arm(world, tmp_path):
    reference_world = clone(world, tmp_path / "reference")
    external_receipts(reference_world, "sr_full_nodyn", sr.ABLATION_PROTOCOL, (0, 1), 30.0)
    external_receipts(reference_world, "sr_full_nodyn", sr.ABLATION_V2_PROTOCOL, (3,), 30.0)
    before = clone(world, tmp_path / "before")
    external_receipts(before, "sr_full_nodyn", sr.ABLATION_PROTOCOL, (0, 1), 30.0)
    archived = verdict_of(R.build(roots_of(before), GRID), tmp_path / "archived" / "attribution_verdict.json")
    after = clone(world, tmp_path / "after")
    for name in LOST:
        shutil.rmtree(after / name)
    # the seeds 3 of this container bring their own analysis root: external grids and decodability.
    # The decodability of seeds 0 and 1 survives with the analysis root of this container, so the
    # archived average of the same seeds is not added to it.
    (after / "analysis" / "analysis_manifest.jsonl").write_text("")
    external_receipts(after, "sr_full_nodyn", sr.ABLATION_V2_PROTOCOL, (3,), 30.0)
    seed3 = decode_row("sr_full_nodyn", "hopper", 3)
    decode = reference_world / "analysis" / "z_decode_manifest.jsonl"
    decode.write_text(decode.read_text() + json.dumps(seed3) + "\n")
    reference = R.build(roots_of(reference_world), GRID)
    # the decodability of the other seeds was lost with the analysis root of the first container
    (after / "analysis" / "z_decode_manifest.jsonl").write_text(json.dumps(seed3) + "\n")
    result = R.build(roots_of(after), GRID, archived=archived)
    member = row_of(result["t2"]["supervision"]["members"], algo="sr_full_nodyn", task="hopper")
    assert member["seeds"] == [0, 1, 3] and member["n"] == 3
    assert member["where"] == "3←root; 0,1←verdict-" + json.loads(archived.read_text())["generated_at"][:10]
    for task in R.TASKS:
        new = row_of(result["t6"], algo="sr_full_nodyn", task=task, family="ext_gain")
        old = row_of(reference["t6"], algo="sr_full_nodyn", task=task, family="ext_gain")
        assert new["seeds"] == [0, 1, 3] and new["n_seeds"] == 3
        for merged, expected in zip(new["cells"], old["cells"]):
            assert merged["n_seeds"] == 3 and merged["mean"] == pytest.approx(expected["mean"])
    merged = row_of(result["t4"]["decodability"], algo="sr_full_nodyn", task="hopper")
    old = row_of(reference["t4"]["decodability"], algo="sr_full_nodyn", task="hopper")
    assert merged["seeds"] == [0, 1, 3] and merged["n_seeds"] == 3
    assert merged["between_variance_fraction"] == pytest.approx(old["between_variance_fraction"])
    assert merged["ridge_r2"] == pytest.approx(old["ridge_r2"])
    kept = row_of(result["t4"]["decodability"], algo="sr_full", task="walker2d")
    assert kept["seeds"] == [0, 1, 2, 3, 4] and kept["archived_seeds"] == [0, 1, 2, 3, 4]
    # a seed of the archive beside a seed of this container: Welch over the three
    row = row_of(result["t2"]["supervision"]["rows"], algo="sr_full_nodyn", task="hopper")
    assert row["left_seeds"] == [0, 1, 3] and row["left_n"] == 3
    assert row["left_mean"] == pytest.approx(row_of(reference["t2"]["supervision"]["rows"], algo="sr_full_nodyn",
                                                    task="hopper")["left_mean"])


def test_an_archived_verdict_that_is_not_reproduced_is_refused(world, tmp_path, monkeypatch):
    before = clone(world, tmp_path / "before")
    first = R.build(roots_of(before), GRID)
    after = clone(world, tmp_path / "after")
    for name in LOST:
        shutil.rmtree(after / name)
    shutil.rmtree(after / "analysis")
    (after / "analysis").mkdir()
    roots = roots_of(after)
    assert R.build(roots, GRID, archived=verdict_of(first, tmp_path / "fine.json"))
    # a statistic that no longer comes out as in the archive: the report refuses to mix them
    real = R.seed_interval

    def moved(values):
        row = real(values)
        return dict(row, mean=None if row["mean"] is None else row["mean"] + 1.0)

    with monkeypatch.context() as patch:
        patch.setattr(R, "seed_interval", moved)
        with pytest.raises(ValueError, match=r"T1 rma hopper full .*: 599\.5 here, 598\.5 in the archived verdict"):
            R.build(roots, GRID, archived=verdict_of(first, tmp_path / "moved.json"))
    # one per-seed value changed in a single table: the archive disagrees with itself
    moved = json.loads(json.dumps(first))
    row_of(moved["t1"], algo="sr_full", task="hopper")["metrics"]["full"]["values"][0] += 1.0
    with pytest.raises(ValueError, match="disagrees with itself"):
        R.build(roots, GRID, archived=verdict_of(moved, tmp_path / "selfish.json"))
    with pytest.raises(ValueError, match="not an attribution verdict"):
        R.build(roots, GRID, archived=verdict_of(dict(t1=[]), tmp_path / "other.json"))


def test_an_evaluation_of_this_container_wins_over_the_archived_one(world, tmp_path):
    live = clone(world, tmp_path / "live")
    expected = R.build(roots_of(live), GRID)
    first = R.build(roots_of(clone(world, tmp_path / "before")), GRID)
    moved = json.loads(json.dumps(first))
    next(row for row in moved["t6"] if row["algo"] == "sr_full")["cells"][0]["mean"] += 1.0
    result = R.build(roots_of(live), GRID, archived=verdict_of(moved, tmp_path / "archived.json"))
    assert result["archived"]["rows_checked"] == 0
    for table in ("t1", "t2", "t3", "t4", "t5", "t6", "t7", "contrasts", "gate"):
        assert result[table] == expected[table]
    assert "archived:verdict-" not in json.dumps(result["t1"] + result["t2"]["factorial"]["members"])
    assert "no evaluation is read from the archived verdict" in result["anomalies"][-1]["text"]
    assert "## T6" in R.render(result) and "[archived]" not in R.render(result)


def test_the_cli_reads_the_committed_verdict_unless_it_is_switched_off(world, tmp_path, monkeypatch):
    roots = roots_of(world)
    plain = tmp_path / "plain"
    roots["out"] = plain
    assert R.main(argv_of(roots), grid=GRID) == 0
    # on a world that holds every evaluation, the archived verdict adds nothing but its note
    first = R.build(roots_of(clone(world, tmp_path / "before")), GRID)
    archived = tmp_path / "archived" / "attribution_verdict.json"
    verdict_of(first, archived)
    roots["out"] = tmp_path / "report"
    assert R.main(argv_of(roots, ["--archived-verdict", str(archived)]), grid=GRID) == 0
    verdict = json.loads((tmp_path / "report" / "attribution_verdict.json").read_text())
    assert verdict["archived"]["generated_at"] == first["generated_at"] and verdict["archived"]["rows_checked"] == 0
    before = json.loads((plain / "attribution_verdict.json").read_text())
    for table in ("t1", "t2", "t3", "t4", "t5", "t6", "t7", "contrasts", "gate"):
        assert verdict[table] == before[table]
    assert "archived_verdict" not in verdict["sources"]
    # without a switch the committed verdict is read
    committed = tmp_path / "repo"
    (committed / "attribution_reports" / "report").mkdir(parents=True)
    (committed / "configs").symlink_to(R.ROOT / "configs")
    shutil.copy(archived, committed / "attribution_reports" / "report" / "attribution_verdict.json")
    monkeypatch.setattr(R, "ROOT", committed)
    assert R.main(argv_of(roots, ["--archived-verdict", str(tmp_path / "nowhere.json")]), grid=GRID) == 2
    roots["out"] = tmp_path / "default"
    argv = [item for key, value in roots.items() for item in ("--" + key.replace("_", "-"), str(value))]
    assert R.main(argv, grid=GRID) == 0
    verdict = json.loads((tmp_path / "default" / "attribution_verdict.json").read_text())
    assert verdict["archived"]["path"].startswith(str(committed)) and verdict["archived"]["rows_checked"] == 0
