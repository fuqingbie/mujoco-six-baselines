"""The ablation report: locked seeds 0-2, receipt checks, gaps and paired diffs."""
import itertools
import json
from pathlib import Path

import pandas as pd
import pytest

from mujoco_baselines import grids
from mujoco_baselines.constants import BUDGET_SHARED, EVAL_RESET_SEEDS, TRAIN_SEEDS
from mujoco_baselines.report_sr_ablation import (
    ABLATION_MODES, ABLATION_PROTOCOL, METHODS, SEEDS, main, task_results,
    frozen_ablation_digests, read_ablation_manifest, validate_manifest_rows,
)
from mujoco_baselines.run.sr import (
    ABLATION_RECIPE, FIXED_PROTOCOL, FIXED_RECIPE, config_digest, configuration,
)

FULL_HASH = "9a7f0af0165ce1c9d07eedb8895f25762defbfee6333ac6b4246dd66fc6e8756"
COMMIT = "1" * 40
CONDITIONS = [
    dict(condition_id=0, condition_str="ood", mass_kg=8.0, friction_multiplier=1.0,
         is_ood=True, is_nominal=False),
    dict(condition_id=1, condition_str="in", mass_kg=3.0, friction_multiplier=1.0,
         is_ood=False, is_nominal=False),
    dict(condition_id=-1, condition_str="nominal", mass_kg=3.2, friction_multiplier=1.0,
         is_ood=False, is_nominal=True),
]
BASE_RETURNS = {"rma": 100.0, "sr_full": 200.0, "sr_full_nodyn": 190.0, "sr_full_noprobe": 210.0}


def recipes(root):
    fixed = dict(
        protocol=FIXED_PROTOCOL, fixed_beta=0.25, train_seeds=list(TRAIN_SEEDS),
        evaluation_modes={"sr_full": "betamin", "rma_tuned": "gated"},
        selected={"sr_full": {"beta_min": 0.25, "gate_train_probability": 0.5,
                              "lambda_probe": 0.1, "p_beta_one": 0.25},
                  "rma_tuned": {"adapter_lr": 0.001, "batch_size": 256,
                                "history_length": 30}})
    ablation = dict(
        protocol=ABLATION_PROTOCOL, fixed_beta=0.25, train_seeds=list(SEEDS),
        evaluation_modes=dict(ABLATION_MODES),
        selected={"sr_full_nodyn": {"beta_min": 0.25, "gate_train_probability": 0.5,
                                    "lambda_probe": 0.1, "p_beta_one": 0.25,
                                    "detach_pred_grad": True},
                  "sr_full_noprobe": {"beta_min": 0.25, "gate_train_probability": 0.5,
                                      "lambda_probe": 0.0, "p_beta_one": 0.25}},
        baseline={"protocol": FIXED_PROTOCOL, "commit": COMMIT,
                  "sr_full_config_hash": FULL_HASH})
    (root / "configs" / "sr_rma").mkdir(parents=True)
    fixed_path = root / "configs" / "sr_rma" / "fixed_final_v1.json"
    ablation_path = root / "configs" / "sr_rma" / "fixed_ablation_v1.json"
    fixed_path.write_text(json.dumps(fixed))
    ablation_path.write_text(json.dumps(ablation))
    return ablation_path, fixed_path


def episodes_frame(algo, base, seeds, task, protocol, config_hash):
    rows = []
    for seed in seeds:
        checkpoint = f"runs/{protocol}/{algo}/{task}/seed{seed}/ckpt/final.pt"
        fields = dict(checkpoint=checkpoint, checkpoint_sha256=str(seed) * 64,
                      config_hash=config_hash)
        for cond, reset in itertools.product(CONDITIONS, EVAL_RESET_SEEDS):
            value = base + 3.0 * seed + (5.0 if cond["is_ood"] else 0.0) \
                + (7.0 if cond["is_nominal"] else 0.0)
            rows.append(dict(cond, **fields, task=task, protocol=protocol, algo=algo,
                             train_seed=seed, eval_seed=reset, eval_mode="betamin",
                             length=1000, terminated=False, truncated=True,
                             **{"return": value}))
    return pd.DataFrame(rows)


def manifest_rows(algo, config_hash, seeds, task, protocol):
    rows = []
    for seed in seeds:
        rows.append(dict(protocol=protocol, algo=algo, task=task, train_seed=seed,
                         eval_mode="betamin", eval_grid="test", state="DONE", device="cpu",
                         real_transitions=BUDGET_SHARED,
                         n_eval_episodes=len(CONDITIONS) * len(EVAL_RESET_SEEDS),
                         config_hash=config_hash, checkpoint_sha256=str(seed) * 64,
                         checkpoint=f"runs/{protocol}/{algo}/{task}/seed{seed}/ckpt/final.pt",
                         commit=COMMIT, started_at="start", finished_at="finish"))
    return rows


TASKS = ("hopper", "halfcheetah", "walker2d")


def build_tree(tmp_path, *, noprobe_seeds=SEEDS, rma_seeds=SEEDS, tampered_config=False):
    out, fixed, rma = tmp_path / "out", tmp_path / "fixed", tmp_path / "rma"
    ablation_recipe, fixed_recipe = recipes(tmp_path / "source")
    digests = frozen_ablation_digests(ablation_recipe, fixed_recipe)
    nodyn_hash, noprobe_hash = digests[0]["sr_full_nodyn"], digests[0]["sr_full_noprobe"]

    folders = {"rma": rma / "shared", "sr_full": fixed / "episodes" / FIXED_PROTOCOL,
               "sr_full_nodyn": out / "episodes" / ABLATION_PROTOCOL,
               "sr_full_noprobe": out / "episodes" / ABLATION_PROTOCOL}
    frames = {"rma": ("shared", "x" * 64, rma_seeds, BASE_RETURNS["rma"]),
              "sr_full": (FIXED_PROTOCOL, FULL_HASH, SEEDS, BASE_RETURNS["sr_full"]),
              "sr_full_nodyn": (ABLATION_PROTOCOL, nodyn_hash, SEEDS, BASE_RETURNS["sr_full_nodyn"]),
              "sr_full_noprobe": (ABLATION_PROTOCOL,
                                  "b" * 64 if tampered_config else noprobe_hash,
                                  noprobe_seeds, BASE_RETURNS["sr_full_noprobe"])}
    fixed_manifest_rows, ablation_manifest_rows = [], []
    for task in TASKS:
        for algo, (protocol, config_hash, seeds, base) in frames.items():
            frame = episodes_frame(algo, base, seeds, task, protocol, config_hash)
            (folders[algo] / algo / task).mkdir(parents=True, exist_ok=True)
            frame.to_parquet(folders[algo] / algo / task / "episodes.parquet", index=False)
            rows = manifest_rows(algo, config_hash, seeds, task, protocol)
            if algo == "sr_full":
                fixed_manifest_rows.extend(rows)
            elif algo in ABLATION_MODES:
                ablation_manifest_rows.extend(rows)

    (fixed / "reports" / "sr_rma").mkdir(parents=True)
    (fixed / "reports" / "sr_rma" / "fixed_test_eval_manifest.jsonl").write_text(
        "\n".join(json.dumps(row) for row in fixed_manifest_rows) + "\n")
    (out / "reports" / "sr_rma").mkdir(parents=True)
    (out / "reports" / "sr_rma" / "fixed_ablation_eval_manifest.jsonl").write_text(
        "\n".join(json.dumps(row) for row in ablation_manifest_rows) + "\n")
    return out, fixed, rma, ablation_recipe, fixed_recipe, digests


@pytest.fixture(autouse=True)
def small_grid(monkeypatch):
    monkeypatch.setattr(grids, "grid", lambda task, with_nominal=False: list(CONDITIONS))


def test_complete_batch_reports_all_four_rows(tmp_path):
    out, fixed, rma, ablation_recipe, fixed_recipe, digests = build_tree(tmp_path)
    assert main(["--output-root", str(out), "--fixed-root", str(fixed),
                 "--rma-episodes-root", str(rma), "--recipe", str(ablation_recipe),
                 "--fixed-recipe", str(fixed_recipe)]) == 0
    table = (out / "reports" / "sr_rma" / "sr_fixed_ablation_table.md").read_text(encoding="utf-8")
    for name in METHODS.values():
        assert name in table
    report = json.loads((out / "reports" / "sr_rma" / "sr_fixed_ablation_report.json")
                        .read_text(encoding="utf-8"))
    assert report["status"] == "已完成"
    assert report["train_seeds"] == list(SEEDS)

    def mean_of(algo):
        values = report["methods"][algo]["hopper"]["per_seed"]["full"]
        return sum(values) / len(values)

    # cell means are base+3s+5 (ood) and base+3s (in); per-seed grid mean is
    # base+3s+2.5, so the three-seed row equals base+3+2.5.
    assert mean_of("rma") == pytest.approx(BASE_RETURNS["rma"] + 5.5)
    assert mean_of("sr_full") == pytest.approx(BASE_RETURNS["sr_full"] + 5.5)
    assert mean_of("sr_full_nodyn") == pytest.approx(BASE_RETURNS["sr_full_nodyn"] + 5.5)
    assert mean_of("sr_full_noprobe") == pytest.approx(BASE_RETURNS["sr_full_noprobe"] + 5.5)
    nodyn = report["paired_vs_full"]["sr_full_nodyn"]["hopper"]
    assert nodyn["mean"] == pytest.approx(-10.0)
    assert nodyn["per_seed_diff"] == [-10.0, -10.0, -10.0]
    assert nodyn["ci95"] == [-10.0, -10.0]
    noprobe = report["paired_vs_full"]["sr_full_noprobe"]["hopper"]
    assert noprobe["mean"] == pytest.approx(+10.0)
    assert report["extend_to_seeds_3_4"]["recommended"] is False
    assert f"{BASE_RETURNS['sr_full'] + 5.5:,.0f}" in table
    assert "（-10）" in table and "（+10）" in table
    assert "种子0 -10 / 种子1 -10 / 种子2 -10；0/3 为正" in table


def test_missing_seed_leaves_the_cell_blank_with_a_gap(tmp_path):
    out, fixed, rma, ablation_recipe, fixed_recipe, _ = build_tree(
        tmp_path, noprobe_seeds=(0, 1))
    assert main(["--output-root", str(out), "--fixed-root", str(fixed),
                 "--rma-episodes-root", str(rma), "--recipe", str(ablation_recipe),
                 "--fixed-recipe", str(fixed_recipe)]) == 0
    report = json.loads((out / "reports" / "sr_rma" / "sr_fixed_ablation_report.json")
                        .read_text(encoding="utf-8"))
    assert report["status"] == "待完成"
    assert report["methods"]["sr_full_noprobe"]["hopper"]["reason"] is not None
    assert "2/3 完整种子" in report["methods"]["sr_full_noprobe"]["hopper"]["reason"]
    assert report["methods"]["sr_full_nodyn"]["hopper"]["reason"] is None
    assert report["paired_vs_full"]["sr_full_noprobe"]["hopper"] is None
    assert report["extend_to_seeds_3_4"]["recommended"] is True
    table = (out / "reports" / "sr_rma" / "sr_fixed_ablation_table.md").read_text(encoding="utf-8")
    row = [line for line in table.splitlines() if METHODS["sr_full_noprobe"] in line][0]
    assert row.count("—") >= 1 and "（" not in row.split("|")[2]


def test_config_hash_mismatch_and_duplicate_manifest_rows(tmp_path):
    out, fixed, rma, ablation_recipe, fixed_recipe, digests = build_tree(
        tmp_path, tampered_config=True)
    manifest = read_ablation_manifest(out / "reports" / "sr_rma"
                                      / "fixed_ablation_eval_manifest.jsonl")
    data = pd.read_parquet(out / "episodes" / ABLATION_PROTOCOL / "sr_full_noprobe"
                           / "hopper" / "episodes.parquet")
    reason = validate_manifest_rows(data, "sr_full_noprobe", "hopper", CONDITIONS, manifest,
                                    digests[0]["sr_full_noprobe"], "betamin")
    assert "配置与冻结文件不符" in reason
    row = manifest[("sr_full_noprobe", "hopper", 0, "betamin")]
    manifest[("sr_full_noprobe", "hopper", 0, "betamin")] = [row[0], row[0]]
    reason = validate_manifest_rows(data, "sr_full_noprobe", "hopper", CONDITIONS, manifest,
                                    digests[0]["sr_full_noprobe"], "betamin")
    assert "重复" in reason


def test_task_results_flags_a_foreign_full_hash(tmp_path):
    out, fixed, rma, ablation_recipe, fixed_recipe, digests = build_tree(tmp_path)
    # Corrupt the Full episode provenance: its config hash no longer matches the freeze.
    frame = pd.read_parquet(fixed / "episodes" / FIXED_PROTOCOL / "sr_full" / "hopper"
                            / "episodes.parquet")
    frame["config_hash"] = "c" * 64
    frame.to_parquet(fixed / "episodes" / FIXED_PROTOCOL / "sr_full" / "hopper"
                     / "episodes.parquet", index=False)
    manifest = read_ablation_manifest(out / "reports" / "sr_rma"
                                      / "fixed_ablation_eval_manifest.jsonl")
    roots = [out / "episodes", fixed / "episodes", rma]
    result, notes = task_results(out, roots, fixed, manifest, digests)
    assert "Full 逐回合配置哈希与冻结值不符" in result[("sr_full", "hopper")]["reason"]
    assert result[("rma", "hopper")]["reason"] is None
    assert result[("sr_full_nodyn", "hopper")]["reason"] is None
