"""The no-beta experiment keeps frozen Full training settings outside risk."""

import json
from pathlib import Path
import subprocess
from types import SimpleNamespace

import pytest

from mujoco_baselines.run import sr


@pytest.fixture
def frozen(tmp_path, monkeypatch):
    source = Path(sr.C.EXP_ROOT)
    checkout = tmp_path / "source"
    for recipe in (sr.FIXED_RECIPE, sr.NO_BETA_RECIPE):
        path = checkout / recipe
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes((source / recipe).read_bytes())

    def git(*args):
        subprocess.run(["git", "-c", "user.name=Test", "-c", "user.email=test@example.invalid",
                        *args], cwd=checkout, check=True, capture_output=True)

    git("init", "--quiet")
    git("add", "configs")
    git("commit", "--quiet", "-m", "Freeze Full without beta")
    git("tag", sr.NO_BETA_TAG)
    monkeypatch.setattr(sr.C, "EXP_ROOT", str(checkout))
    return tmp_path / "results", checkout, git


def arguments(root, *, protocol=sr.NO_BETA_PROTOCOL, mode="beta1", grid="test", seed=0, extra=()):
    return sr.parser().parse_args([
        protocol, sr.NO_BETA_ALGO, "hopper", str(seed), "--grid", grid,
        "--eval-mode", mode, "--output-root", str(root), *extra,
    ])


def test_only_risk_and_gate_change_from_frozen_full(frozen):
    root, checkout, git = frozen
    expected = {"risk": "none", "gate_train_probability": 0.0}
    selected = sr._recipe_overrides(arguments(root), sr.git_rev("HEAD"))
    full = sr.configuration("sr_full", sr.read_json(checkout / sr.FIXED_RECIPE)["selected"]["sr_full"])
    changed = sr.configuration(sr.NO_BETA_ALGO, selected)
    assert changed == {**full, **expected}
    assert sr.NO_BETA_ALGO not in sr.VARIANTS

    path = checkout / sr.NO_BETA_RECIPE
    recipe = sr.read_json(path)
    recipe["selected"][sr.NO_BETA_ALGO]["lambda_probe"] = 0
    path.write_text(json.dumps(recipe))
    git("add", sr.NO_BETA_RECIPE)
    git("commit", "--quiet", "-m", "Change an encoder loss")
    git("tag", "--force", sr.NO_BETA_TAG)
    with pytest.raises(ValueError, match="only risk and gate_train_probability changed"):
        sr.run(arguments(root))


@pytest.mark.parametrize("params,message", [
    ({"grid": "dev"}, "sr_no_beta requires test"),
    ({"seed": 5}, "held-out train seed"),
    ({"mode": "betamin", "extra": ("--eval-only",)}, "requires beta1"),
    ({"extra": ("--stop-after", "100")}, "full budget"),
    ({"protocol": "sr_dev", "grid": "dev", "mode": "gated", "seed": 100}, "requires sr_no_beta"),
])
def test_unsupported_mode_and_dev_routes(frozen, params, message):
    root, _, _ = frozen
    with pytest.raises(ValueError, match=message):
        sr.run(arguments(root, **params))
    assert not root.exists()


def test_disposable_train_only_pilot(frozen, monkeypatch):
    root, checkout, _ = frozen
    config = root.parent / "pilot.json"
    config.write_text(json.dumps(sr.read_json(checkout / sr.NO_BETA_RECIPE)["selected"][sr.NO_BETA_ALGO]))
    received = []
    monkeypatch.setattr(sr, "_run_locked", lambda *args: received.append(args))
    options = dict(protocol="sr_smoke", grid="dev", mode="gated")
    sr.run(arguments(root, **options, extra=("--config", str(config), "--train-only", "--stop-after", "5600")))
    cfg = received[0][3]
    assert (cfg["risk"], cfg["gate_train_probability"], cfg["budget"], cfg["stop_after"]) == (
        "none", 0.0, 3_000_000, 5600,
    )
    with pytest.raises(ValueError, match="requires sr_no_beta"):
        sr.run(arguments(root, **options, extra=("--config", str(config), "--stop-after", "5600")))


def test_frozen_beta1_uses_new_receipts(frozen, monkeypatch):
    root, _, _ = frozen

    def train(job, task, seed, cfg):
        path = Path(job) / "ckpt" / "final.pt"
        path.parent.mkdir()
        path.write_bytes(b"frozen no-beta policy")
        sr.atomic_json(Path(job) / "counters.json", {"real_transitions": cfg["budget"]})

    def evaluate(adapter, task, conditions, seeds, trace):
        assert adapter["risk"] == "none" and adapter["eval_mode"] == "beta1"
        return ([dict(task=task, condition_id=-1, eval_seed=seed, **{"return": 4.0}) for seed in seeds],
                0.01, [])

    module = SimpleNamespace(train=train, load_eval_adapter=lambda job, task, seed, cfg: cfg)
    monkeypatch.setattr(sr, "importlib", SimpleNamespace(import_module=lambda name: module))
    monkeypatch.setattr(sr.grids, "grid", lambda task, with_nominal: [{"condition_id": -1}])
    monkeypatch.setattr(sr, "_evaluate", evaluate)
    train_args = arguments(root, seed=4, extra=("--train-only",))
    eval_args = arguments(root, seed=4, extra=("--eval-only",))
    assert sr.run(train_args) == sr.run(eval_args) == sr.run(eval_args) == 0
    manifest = sr._manifest_path(root, sr.NO_BETA_PROTOCOL)
    assert manifest.name == "no_beta_eval_manifest.jsonl"
    assert (manifest.parent / "no_beta_freeze.json").is_file()
    item = json.loads(manifest.read_text())
    assert (item["train_seed"], item["eval_mode"], item["real_transitions"]) == (4, "beta1", 3_000_000)
    assert (root / item["episodes_file"]).is_file()
