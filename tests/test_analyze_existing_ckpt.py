"""Supplementary evaluation of read-only checkpoints: reproduction self-check, single manifest,
refusal of tampered checkpoints, and learning-curve points of inference-only snapshots."""
import hashlib
import json
from pathlib import Path
import sys

import numpy as np
import pandas as pd
import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))
import analyze_existing_ckpt as A  # noqa: E402

from mujoco_baselines import grids  # noqa: E402
from mujoco_baselines.algos import sr_rma  # noqa: E402
from mujoco_baselines.eval.evaluator import evaluate_condition  # noqa: E402

TASK, SEED, PROTO, ALGO = "hopper", 3, "sr_attribution", "attr_plain"


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


@pytest.fixture(scope="module")
def source(tmp_path_factory):
    """A tiny trained job with an archived primary evaluation and two snapshots."""
    root = tmp_path_factory.mktemp("source")
    job = root / "runs" / PROTO / ALGO / TASK / f"seed{SEED}"
    cfg = dict(sr_rma._configuration(dict()), budget=2_400, learning_starts=600, hidden=16,
               fwd_hidden=16, z_dim=4, batch_size=8, encoder_batch=8, num_quantiles=4,
               history_length=12, obs_norm=False, device="cpu", save_interval=800, log_freq=100,
               snapshot_every=800, use_history=False, risk="none", gate_train_probability=0.0)
    sr_rma.train(str(job), TASK, SEED, cfg)
    assert sorted(path.name for path in (job / "ckpt" / "snapshots").iterdir()) == [
        "snapshot_1600.pt", "snapshot_800.pt"]
    (job / "counters.json").write_text(json.dumps({"real_transitions": 3_000_000}))
    (job / "trained.json").write_text(json.dumps(dict(
        protocol=PROTO, algo=ALGO, task=TASK, train_seed=SEED, commit="0" * 40,
        config_hash="1" * 64, real_transitions=3_000_000,
        checkpoint_sha256=sha(job / "ckpt" / "final.pt"))))
    (job / "config.json").write_text(json.dumps(dict(cfg, config_hash="1" * 64)))
    adapter = sr_rma.load_eval_adapter(str(job), TASK, SEED, {"eval_mode": "beta1"})
    records = []
    for condition in grids.grid(TASK, with_nominal=True)[:3]:  # the archived primary evaluation
        records.extend(evaluate_condition(adapter, TASK, condition, tuple(range(20000, 20030))))
    frame = pd.DataFrame.from_records(records)
    for key in ("protocol", "algo", "config_hash", "checkpoint_sha256"):
        frame[key] = {"protocol": PROTO, "algo": ALGO, "config_hash": "1" * 64,
                      "checkpoint_sha256": sha(job / "ckpt" / "final.pt")}[key]
    frame["train_seed"], frame["eval_mode"] = SEED, "beta1"
    frame.to_parquet(job / "episodes.beta1.parquet", index=False)
    return root, job


def out_root(tmp_path):
    return tmp_path / "analysis"


def test_learning_curve_points_of_every_snapshot(source, tmp_path):
    root, job = source
    out = out_root(tmp_path)
    argv = ["--source-root", str(root), "--protocol", PROTO, "--algo", ALGO, "--tasks", TASK,
            "--seeds", str(SEED), "--output-root", str(out), "--workers", "1"]
    assert A.main(argv + ["--snapshots", "--plan-only"]) == 0
    assert A.main(argv + ["--snapshots"]) == 0
    folder = out / ALGO / TASK / f"seed{SEED}"
    manifest = [json.loads(line) for line in (out / "analysis_manifest.jsonl").read_text().splitlines()]
    assert sorted(row["eval_mode"] for row in manifest) == ["lc1600", "lc800"]
    assert all(row["analysis_kind"] == "learning_curve" and row["analysis_grid"] == "test_third"
               for row in manifest)
    assert [row["step"] for row in sorted(manifest, key=lambda r: r["step"])] == [800, 1600]
    curve = pd.read_parquet(folder / "episodes.lc800.parquet")
    assert len(curve) == A.episode_count(TASK, "lc800") == (30 + 1) * 10
    assert curve["eval_seed"].nunique() == 10 and curve["is_nominal"].sum() == 10
    assert np.isfinite(curve["return"]).all()
    receipt = json.loads((folder / "evaluation.lc800.json").read_text())
    assert receipt["checkpoint_sha256"] == sha(job / "ckpt" / "final.pt")  # the sealed checkpoint
    # recorded keys are never evaluated twice; --resume skips them
    with pytest.raises(SystemExit):
        A.main(argv + ["--snapshots"])
    assert A.main(argv + ["--snapshots", "--resume"]) == 0
    assert len((out / "analysis_manifest.jsonl").read_text().splitlines()) == 2


def test_tampered_checkpoint_or_snapshot_is_refused(source, tmp_path):
    root, job = source
    out = out_root(tmp_path)
    argv = ["--source-root", str(root), "--protocol", PROTO, "--algo", ALGO, "--tasks", TASK,
            "--seeds", str(SEED), "--output-root", str(out), "--workers", "1", "--snapshots"]
    payload = torch.load(job / "ckpt" / "snapshots" / "snapshot_800.pt", weights_only=False)
    payload["real_transitions"] = 1_234  # a snapshot that is not what its name says
    torch.save(payload, job / "ckpt" / "snapshots" / "snapshot_800.pt")
    assert A.main(argv) == 1
    assert not (out / ALGO / TASK / f"seed{SEED}" / "evaluation.lc800.json").exists()
    digest = json.loads((job / "trained.json").read_text())
    digest["checkpoint_sha256"] = "2" * 64
    (job / "trained.json").write_text(json.dumps(digest))
    assert A.main(argv + ["--resume"]) == 1  # refused: the checkpoint no longer matches its receipt
    rows = (out / "analysis_manifest.jsonl").read_text().splitlines()
    assert len(rows) == 1 and json.loads(rows[0])["eval_mode"] == "lc1600"  # only the honest snapshot
