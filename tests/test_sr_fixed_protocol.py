import json
from pathlib import Path
import subprocess
from types import SimpleNamespace

import pandas as pd
import pytest

from mujoco_baselines.run import sr


@pytest.fixture
def frozen(tmp_path, monkeypatch):
    checkout = tmp_path / "source"
    checkout.mkdir()
    recipe = checkout / sr.FIXED_RECIPE
    recipe.parent.mkdir(parents=True)
    selected = {
        "sr_full": {"beta_min": 0.25, "gate_train_probability": 0.5,
                    "lambda_probe": 0.1, "p_beta_one": 0.25},
        "rma_tuned": {"adapter_lr": 0.001, "batch_size": 256, "history_length": 30},
    }
    recipe.write_text(json.dumps(dict(protocol=sr.FIXED_PROTOCOL, selected=selected,
                                      train_seeds=list(sr.C.TRAIN_SEEDS), fixed_beta=0.25,
                                      evaluation_modes=sr.FIXED_MODES)))

    def git(*args):
        subprocess.run(["git", "-c", "user.name=Test", "-c", "user.email=test@example.invalid",
                        *args], cwd=checkout, check=True, capture_output=True)

    git("init", "--quiet")
    git("add", sr.FIXED_RECIPE)
    git("commit", "--quiet", "-m", "Freeze recipe")
    git("tag", sr.FIXED_TAG)
    monkeypatch.setattr(sr.C, "EXP_ROOT", str(checkout))
    return tmp_path / "results", recipe


def args(root, algo="sr_full", mode="betamin", extras=(), grid="test", seed=0):
    return sr.parser().parse_args([
        sr.FIXED_PROTOCOL, algo, "hopper", str(seed), "--grid", grid,
        "--eval-mode", mode, "--output-root", str(root), *extras,
    ])


@pytest.mark.parametrize("kwargs,message", [
    ({"grid": "dev"}, "requires test"),
    ({"seed": 100}, "held-out train seed"),
    ({"extras": ("--budget", "2")}, "only available for smoke"),
    ({"extras": ("--stop-after", "100")}, "full budget"),
    ({"mode": "gated"}, "requires betamin"),
    ({"algo": "rma_tuned", "mode": "betamin"}, "requires betamin"),
    ({"algo": "sr_strict"}, "supports only"),
    ({"extras": ("--gate-file", "unused.json")}, "uses only the committed recipe"),
])
def test_fixed_validation(frozen, kwargs, message):
    root, _ = frozen
    with pytest.raises(ValueError, match=message):
        sr.run(args(root, **kwargs))
    assert not root.exists()


def test_fixed_requires_clean_tag_and_matching_overrides(frozen, tmp_path):
    root, recipe = frozen
    explicit = tmp_path / "overrides.json"
    explicit.write_text('{"beta_min":0.5}')
    with pytest.raises(ValueError, match="--config must match"):
        sr.run(args(root, extras=("--config", str(explicit))))
    recipe.write_text(recipe.read_text() + "\n")
    with pytest.raises(ValueError, match="code must match"):
        sr.run(args(root))
    assert not root.exists()


@pytest.fixture
def fake_work(monkeypatch):
    training, evaluation = [], []

    def train(job, task, seed, cfg):
        training.append((task, seed, cfg))
        ckpt = Path(job) / "ckpt" / "final.pt"
        ckpt.parent.mkdir()
        ckpt.write_bytes(b"test checkpoint")
        sr.atomic_json(Path(job) / "counters.json", {"real_transitions": cfg["budget"]})

    def load_eval_adapter(job, task, seed, cfg):
        return cfg

    def test_grid(task, with_nominal):
        assert with_nominal
        return [{"condition_id": condition} for condition in (0, 1, 2)]

    def eval_fn(adapter, task, conditions, seeds, trace):
        evaluation.append((adapter, task))
        assert tuple(seeds) == sr.C.EVAL_RESET_SEEDS
        return [dict(task=task, condition_id=cell["condition_id"], eval_seed=seed,
                     **{"return": 12.0}) for cell in conditions for seed in seeds], 0.1, []

    mock_algo = SimpleNamespace(train=train, load_eval_adapter=load_eval_adapter)
    monkeypatch.setattr(sr, "importlib", SimpleNamespace(import_module=lambda name: mock_algo))
    monkeypatch.setattr(sr.grids, "grid", test_grid)
    monkeypatch.setattr(sr, "_evaluate", eval_fn)
    return training, evaluation


@pytest.mark.parametrize("eval_device", ("cpu", "cuda"))
def test_fixed_split_and_combined_publish_only_once(frozen, fake_work, eval_device):
    root, _ = frozen
    training, evaluation = fake_work
    assert sr.run(args(root, extras=("--train-only",))) == 0
    assert len(training) == 1 and not evaluation
    assert training[0][2]["gate_train_probability"] == 0.5
    evaluate = args(root, extras=("--eval-only", "--device", eval_device))
    assert sr.run(evaluate) == sr.run(evaluate) == 0
    assert len(evaluation) == 1
    assert evaluation[0][0]["device"] == eval_device
    assert sr.run(args(root, algo="rma_tuned", mode="gated")) == 0
    assert len(training) == len(evaluation) == 2
    assert training[1][2]["history_length"] == 30

    for algo, mode in sr.FIXED_MODES.items():
        job = root / "runs" / sr.FIXED_PROTOCOL / algo / "hopper" / "seed0"
        trained = sr.read_json(job / "trained.json")
        expected_hash = sr.sha_file(job / "ckpt" / "final.pt")
        assert trained["real_transitions"] == 3_000_000
        assert trained["checkpoint_sha256"] == expected_hash
        shard = pd.read_parquet(job / f"episodes.{mode}.parquet")
        combined = pd.read_parquet(root / "episodes" / sr.FIXED_PROTOCOL / algo / "hopper" / "episodes.parquet")
        pd.testing.assert_frame_equal(shard, combined)
        assert set(shard["checkpoint_sha256"]) == {expected_hash}

    records = [json.loads(line) for line in sr._manifest_path(root, sr.FIXED_PROTOCOL).read_text().splitlines()]
    assert {entry["algo"]: entry["eval_mode"] for entry in records} == sr.FIXED_MODES
    assert len(records) == 2
    assert records == [json.loads(line) for line in (root / "runs.jsonl").read_text().splitlines()]
    assert not sr._manifest_path(root, "sr_final").exists()
    freeze_stamp = sr._manifest_path(root, sr.FIXED_PROTOCOL).with_name("fixed_freeze.json")
    assert sr.read_json(freeze_stamp)["commit"] == sr.git_rev("HEAD")


def test_fixed_rejects_changed_checkpoint_and_failed_one_shot(frozen, fake_work, monkeypatch):
    root, _ = frozen
    assert sr.run(args(root, extras=("--train-only",))) == 0
    job = root / "runs" / sr.FIXED_PROTOCOL / "sr_full" / "hopper" / "seed0"
    checkpoint = job / "ckpt" / "final.pt"
    original = checkpoint.read_bytes()
    checkpoint.write_bytes(b"changed checkpoint")
    evaluate = args(root, extras=("--eval-only",))
    with pytest.raises(ValueError, match="checkpoint or training provenance changed"):
        sr.run(evaluate)
    checkpoint.write_bytes(original)

    def fail(*args):
        raise RuntimeError("synthetic scoring failure")

    monkeypatch.setattr(sr, "_evaluate", fail)
    with pytest.raises(RuntimeError, match="synthetic scoring failure"):
        sr.run(evaluate)
    assert sr.read_json(job / "status.json")["phase"] == "eval"
    with pytest.raises(RuntimeError, match="already claimed"):
        sr.run(evaluate)
