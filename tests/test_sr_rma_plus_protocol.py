"""RMA+ freezes two training changes and separates its paired evaluation modes."""

import json
from pathlib import Path
import subprocess
from types import SimpleNamespace

import pandas as pd
import pytest

from mujoco_baselines.run import sr


@pytest.fixture
def frozen(tmp_path, monkeypatch):
    source = Path(sr.C.EXP_ROOT)
    checkout = tmp_path / "source"
    for recipe in (sr.FIXED_RECIPE, sr.RMA_PLUS_RECIPE):
        path = checkout / recipe
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes((source / recipe).read_bytes())

    def git(*args):
        subprocess.run(["git", "-c", "user.name=Test", "-c", "user.email=test@example.invalid",
                        *args], cwd=checkout, check=True, capture_output=True)

    git("init", "--quiet")
    git("add", "configs")
    git("commit", "--quiet", "-m", "Freeze RMA+")
    git("tag", sr.RMA_PLUS_TAG)
    monkeypatch.setattr(sr.C, "EXP_ROOT", str(checkout))
    return tmp_path / "results", checkout, git


def request(root, mode="beta1", *, seed=0, grid="test", extra=()):
    return sr.parser().parse_args([
        sr.RMA_PLUS_PROTOCOL, sr.RMA_PLUS_ALGO, "hopper", str(seed), "--grid", grid,
        "--eval-mode", mode, "--output-root", str(root), *extra,
    ])


def test_recipe_keeps_the_full_baseline_and_rejects_added_changes(frozen):
    root, checkout, git = frozen
    path = checkout / sr.RMA_PLUS_RECIPE
    recipe = sr.read_json(path)
    overrides = sr._recipe_overrides(request(root), sr.git_rev("HEAD"))
    baseline = sr.read_json(checkout / sr.FIXED_RECIPE)["selected"]["sr_full"]
    full = sr.configuration("sr_full", baseline)
    change = sr.configuration(sr.RMA_PLUS_ALGO, overrides)
    assert {k: v for k, v in change.items() if full.get(k) != v} == {
        "detach_pred_grad": True, "lambda_probe": 0.0,
    }
    assert set(full) - set(change) == set()
    assert change["action_pert"] is True and change["budget"] == 3_000_000
    recipe["selected"][sr.RMA_PLUS_ALGO]["gate_train_probability"] = .7
    path.write_text(json.dumps(recipe))
    git("add", sr.RMA_PLUS_RECIPE)
    git("commit", "--quiet", "-m", "Change training recipe")
    git("tag", "--force", sr.RMA_PLUS_TAG)
    with pytest.raises(ValueError, match="only the two encoder-supervision changes"):
        sr.run(request(root))
    assert not root.exists()


@pytest.mark.parametrize("params,message", [
    ({"grid": "dev"}, "sr_rma_plus requires test"),
    ({"seed": 3}, "held-out train seed"),
    ({"mode": "gated"}, "requires beta1"),
    ({"mode": "betamin", "extra": ("--train-only",)}, "betamin with --eval-only"),
    ({"extra": ("--stop-after", "100")}, "full budget"),
])
def test_rma_plus_rejects_invalid_protocol_arguments(frozen, params, message):
    root, _, _ = frozen
    with pytest.raises(ValueError, match=message):
        sr.run(request(root, **params))
    assert not root.exists()


def test_both_modes_use_one_sealed_checkpoint_and_separate_status(frozen, monkeypatch):
    root, _, _ = frozen
    calls = []

    def train(job, task, seed, cfg):
        path = Path(job) / "ckpt" / "final.pt"
        path.parent.mkdir()
        path.write_bytes(b"frozen policy")
        sr.atomic_json(Path(job) / "counters.json", {"real_transitions": cfg["budget"]})

    def evaluate(adapter, task, conditions, seeds, trace):
        calls.append(adapter["eval_mode"])
        rows = [dict(task=task, condition_id=c["condition_id"], eval_seed=seed, **{"return": 2.0})
                for c in conditions for seed in seeds]
        return rows, 0.01, []

    module = SimpleNamespace(train=train, load_eval_adapter=lambda job, task, seed, cfg: cfg)
    monkeypatch.setattr(sr, "importlib", SimpleNamespace(import_module=lambda name: module))
    monkeypatch.setattr(sr.grids, "grid", lambda task, with_nominal: [{"condition_id": -1}])
    monkeypatch.setattr(sr, "_evaluate", evaluate)
    assert sr.run(request(root, extra=("--train-only",))) == 0
    assert sr.run(request(root, extra=("--eval-only",))) == 0
    job = root / "runs" / sr.RMA_PLUS_PROTOCOL / sr.RMA_PLUS_ALGO / "hopper" / "seed0"
    original_status = (job / "status.json").read_bytes()
    spl = request(root, "betamin", extra=("--eval-only",))
    assert sr.run(spl) == sr.run(spl) == 0
    assert calls == ["beta1", "betamin"]
    assert (job / "status.json").read_bytes() == original_status
    assert sr.read_json(job / "status.betamin.json")["manifest"]["eval_mode"] == "betamin"
    manifest = sr._manifest_path(root, sr.RMA_PLUS_PROTOCOL)
    assert manifest.name == "rma_plus_eval_manifest.jsonl"
    entries = [json.loads(line) for line in manifest.read_text().splitlines()]
    assert len(entries) == 2 and len({r["checkpoint_sha256"] for r in entries}) == 1
    primary = [json.loads(line) for line in (root / "runs.jsonl").read_text().splitlines()]
    assert [r["eval_mode"] for r in primary] == ["beta1"]
    frame = pd.read_parquet(root / "episodes" / sr.RMA_PLUS_PROTOCOL / sr.RMA_PLUS_ALGO
                            / "hopper" / "episodes.parquet")
    assert set(frame["eval_mode"]) == {"beta1", "betamin"}

    assert sr.run(request(root, seed=1)) == 0
    second = job.with_name("seed1")
    primary_status = (second / "status.json").read_bytes()

    def fail(*args):
        raise RuntimeError("supplementary evaluation interrupted")

    monkeypatch.setattr(sr, "_evaluate", fail)
    failing = request(root, "betamin", seed=1, extra=("--eval-only",))
    with pytest.raises(RuntimeError, match="evaluation interrupted"):
        sr.run(failing)
    assert (second / "status.json").read_bytes() == primary_status
    assert sr.read_json(second / "status.betamin.json") == {"state": "FAILED", "phase": "eval"}
    with pytest.raises(RuntimeError, match="already claimed"):
        sr.run(failing)
