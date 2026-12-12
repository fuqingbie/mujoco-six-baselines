"""The handoff package of the GPU server: ledger, evidence tiers, gaps and publication."""
import collections
import hashlib
import json
import os
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools"))
sys.path.insert(0, str(ROOT))

import handoff_gpu as H  # noqa: E402


@pytest.fixture
def tmp(tmp_path):
    return tmp_path
from mujoco_baselines.run import sr  # noqa: E402

ARCHIVE = ROOT / "attribution_reports" / "report" / "attribution_verdict.json"
MANIFESTS = ROOT / "attribution_reports" / "analysis_manifests"
WEIGHT = b"the weights of the test job"


def digest(data):
    return hashlib.sha256(data).hexdigest()


def parquet(path, rows):
    import pyarrow as pa
    import pyarrow.parquet as pq
    path.parent.mkdir(parents=True, exist_ok=True)
    pq.write_table(pa.table({"episode_return": pa.array([1.0] * rows)}), path)


def context(tmp, root=None, analysis=None, backup=None):
    return dict(
        root=Path(root or tmp / "results"), analysis_root=Path(analysis or tmp / "analysis"),
        backup_root=backup, node="test", digests=H.Digests(), gpus={},
        grids={task: {"test": "g" * 64, "test_third": "t" * 64} for task in H.TASKS},
        commits={},
        archived=H.archive_tables(json.loads(ARCHIVE.read_text())),
        archived_manifest=H.combine_manifests(MANIFESTS / "analysis_manifest.jsonl",
                                              MANIFESTS / "z_decode_manifest.jsonl"),
        analysis=H.combine_manifests(Path(analysis or tmp / "analysis") / "analysis_manifest.jsonl",
                                     Path(analysis or tmp / "analysis") / "z_decode_manifest.jsonl"))


def training_job(tmp, algo="attr_nopert", task="hopper", seed=0, step=20_000, durable=20_000, device="cuda"):
    """A job folder of a training stage: logs up to ``step``, a resume state at ``durable``."""
    protocol = H.ROUND_PROTOCOL.get(algo, sr.ATTRIBUTION_PROTOCOL)
    folder = H.job_folder(tmp / "results", protocol, algo, task, seed)
    (folder / "ckpt").mkdir(parents=True, exist_ok=True)
    (folder / "config.json").write_text(json.dumps(
        dict(device=device, code_sha="c" * 40, config_hash="h" * 64)))
    rows = [dict(step=s, elapsed=s / 17.0) for s in range(1000, step + 1, 1000)]
    (folder / "progress.jsonl").write_text("".join(json.dumps(row) + "\n" for row in rows))
    (folder / "counters.json").write_text(json.dumps(dict(real_transitions=durable)))
    if durable < H.BUDGET:
        (folder / "ckpt" / "train_state.pt").write_bytes(b"resume state")
    (folder / "status.json").write_text(json.dumps(dict(state="TRAINING", pid=os.getpid())))
    return folder, protocol


def sealed_job(tmp, algo="attr_nopert", task="hopper", seed=0, weight=WEIGHT, episodes=None,
               skip_items=(), wrong_snapshot=False):
    """A trained job with every evaluation of its arm verified, and its supplementary files."""
    folder, protocol = training_job(tmp, algo, task, seed, step=H.BUDGET, durable=H.BUDGET)
    (folder / "status.json").write_text(json.dumps(dict(state="DONE")))
    (folder / "ckpt" / "final.pt").write_bytes(weight)
    receipt = dict(protocol=protocol, algo=algo, task=task, train_seed=seed, real_transitions=H.BUDGET,
                   commit="c" * 40, config_hash="h" * 64, checkpoint_sha256=digest(weight))
    (folder / "trained.json").write_text(json.dumps(receipt))
    arm = H.ARM_OF[algo]
    for mode in arm.modes(protocol):
        shard = f"runs/{protocol}/{algo}/{task}/seed{seed}/episodes.{mode}.parquet"
        parquet(tmp / "results" / shard, episodes or H.EPISODES[task])
        (folder / f"evaluation.{mode}.json").write_text(json.dumps(dict(
            receipt, eval_mode=mode, state="DONE", eval_grid="test", n_eval_episodes=H.EPISODES[task],
            episodes_file=shard)))
    analysis = tmp / "analysis"
    lines = []
    for kind, mode, step in H.expected_items(arm):
        if (kind, mode) in skip_items:
            continue
        if kind == "learning_curve":
            snapshot = f"snapshot of {mode}".encode()
            (folder / "ckpt" / "snapshots").mkdir(exist_ok=True)
            (folder / "ckpt" / "snapshots" / f"snapshot_{step}.pt").write_bytes(snapshot)
            named = digest(b"another snapshot" if wrong_snapshot else snapshot)
            shard, count = f"{algo}/{task}/seed{seed}/episodes.{mode}.parquet", 160
            parquet(analysis / shard, count)
        elif kind == "decodability":
            named, shard, count = digest(weight), None, None
        else:
            named, shard, count = digest(weight), f"{algo}/{task}/seed{seed}/episodes.{mode}.parquet", 210
            parquet(analysis / shard, count)
        row = dict(algo=algo, task=task, train_seed=seed, protocol=protocol, config_hash="h" * 64,
                   eval_mode=mode, analysis_kind=kind, analysis_grid="test", state="DONE",
                   checkpoint_sha256=named, real_transitions=H.BUDGET, step=step, n_eval_episodes=count,
                   episodes_file=shard, output_root=str(analysis))
        lines.append(json.dumps(row))
    (analysis / "analysis_manifest.jsonl").write_text("".join(line + "\n" for line in lines))


def test_round_table_is_the_one_of_the_task_book():
    """108 jobs (30 on CUDA, 78 on the CPU), 108 main and 81 same-weight evaluations."""
    assert len(H.ROUND_DEVICE) == 9
    jobs = [(algo, task, seed, H.ROUND_DEVICE[algo], H.ARM_OF[algo].modes(protocol))
            for algo, protocol in {**dict.fromkeys(H.ROUND_DEVICE, sr.ATTRIBUTION_PROTOCOL),
                                   **H.ROUND_PROTOCOL}.items()
            for task in H.TASKS for seed in H.ARM_OF[algo].seeds(protocol)]
    assert len(jobs) == 108
    assert collections.Counter(device for *_, device, _ in jobs) == {"cuda": 30, "cpu": 78}
    main = sum(H.EPISODES[task] for _, task, _, _, _ in jobs)
    extra = sum(H.EPISODES[task] for _, task, _, _, modes in jobs if len(modes) == 2)
    assert (main, extra, main + extra) == (335_880, 251_910, 587_790)
    assert sum(len(modes) == 2 for *_, modes in jobs) == 81
    assert {algo for algo, _, _, _, modes in jobs if len(modes) == 2} == {
        "attr_nopert", "attr_nopriv", "attr_labelenc", "attr_nohist", "attr_plain_beta", "sr_rma_plus"}
    assert H.ARM_OF["sr_rma_plus"].modes(sr.RMA_PLUS_V2_PROTOCOL) == ("beta1", "betamin")
    assert H.ARM_OF["attr_nopert_nobeta"].modes(sr.ATTRIBUTION_PROTOCOL) == ("beta1",)


def test_grid_digests_match_the_test_grid():
    grids = H.grid_digests(ROOT, sys.executable)
    assert set(grids) == set(H.TASKS) and set(grids["hopper"]) == {"test", "test_third"}
    assert len({grids[task]["test"] for task in H.TASKS}) == 3


def test_training_job_reports_its_steps_and_waits(tmp):
    training_job(tmp, step=592_000, durable=400_000)
    row, evaluations = H.live_job(context(tmp), H.ARM_OF["attr_nopert"], "sr_attribution", "hopper", 0)
    assert (row["state"], row["logged_step"], row["durable_step"]) == ("training", 592_000, 400_000)
    assert row["steps_per_s"] == pytest.approx(17.0)
    assert row["eta_hours"] == pytest.approx((H.BUDGET - 592_000) / 17 / 3600)
    assert row["evidence"] == {"weights": "missing", "betamin": "missing", "beta1": "missing"}
    assert row["items"]["external_grids"] == dict(tier="missing", held=0, expected=3)
    assert evaluations == [] and row["problems"] == []
    gaps = H.gap_rows([row], [])
    assert [(gap["kind"], gap["item"]) for gap in gaps] == [("pending", "all_evaluations")]
    assert "592,000" in gaps[0]["reason"]


def test_parked_job_is_named_parked(tmp):
    folder, _ = training_job(tmp, device="cpu")
    (folder / "status.json").write_text(json.dumps(dict(state="PAUSED", pid=os.getpid())))
    row, _ = H.live_job(context(tmp), H.ARM_OF["attr_nopert"], "sr_attribution", "hopper", 0)
    assert row["state"] == "parked"
    (folder / "status.json").write_text(json.dumps(dict(state="FAILED", phase="train")))
    row, _ = H.live_job(context(tmp), H.ARM_OF["attr_nopert"], "sr_attribution", "hopper", 0)
    assert row["state"] == "failed"


def test_training_on_another_device_than_planned_is_a_problem(tmp):
    training_job(tmp, device="cpu")       # attr_nopert is planned on CUDA in this round
    row, _ = H.live_job(context(tmp), H.ARM_OF["attr_nopert"], "sr_attribution", "hopper", 0)
    assert row["problems"] == ["trains on cpu, the plan of this round says cuda"]


def test_sealed_job_is_verified_once_its_weight_is_in_the_backup(tmp):
    sealed_job(tmp)
    backup = tmp / "backup"
    folder = H.job_folder(tmp / "results", "sr_attribution", "attr_nopert", "hopper", 0)
    copy = H.job_folder(backup / "results", "sr_attribution", "attr_nopert", "hopper", 0) / "ckpt" / "final.pt"
    copy.parent.mkdir(parents=True)
    shutil.copy2(folder / "ckpt" / "final.pt", copy)
    ctx = context(tmp, backup=backup)
    row, evaluations = H.live_job(ctx, H.ARM_OF["attr_nopert"], "sr_attribution", "hopper", 0)
    assert row["state"] == "sealed" and row["sealed"] and row["problems"] == []
    assert set(row["evidence"].values()) == {"raw_verified"}
    assert all(group["held"] == group["expected"] for group in row["items"].values())
    kinds = collections.Counter((item["kind"], item["eval_mode"]) for item in evaluations)
    assert kinds[("formal", "betamin")] == 1 and kinds[("formal", "beta1")] == 1
    assert kinds[("learning_curve", "lc500000")] == 1 and kinds[("decodability", "z")] == 1
    assert all(item["grid_hash"] == "g" * 64 for item in evaluations)
    assert all(item["episodes"] == item["episodes_rows"] for item in evaluations
               if item["kind"] != "decodability")
    assert H.gap_rows([row], []) == []
    files = H.payload_files(ctx, [row])
    assert "results/runs/sr_attribution/attr_nopert/hopper/seed0/ckpt/final.pt" in files
    assert "results/runs/sr_attribution/attr_nopert/hopper/seed0/episodes.betamin.parquet" in files
    assert "analysis/attr_nopert/hopper/seed0/episodes.ext_gain.parquet" in files
    assert "results/reports/sr_rma/attribution_freeze.json" not in files    # absent from the fixture
    assert not any("train_state" in name for name in files)


def test_supplementary_gap_keeps_a_trained_job_short_of_sealed(tmp):
    sealed_job(tmp, skip_items=(("external_grid", "ext_gravity"), ("decodability", "z")))
    row, _ = H.live_job(context(tmp, backup=tmp / "none"), H.ARM_OF["attr_nopert"], "sr_attribution", "hopper", 0)
    assert row["state"] == "main_eval_done" and not row["sealed"]
    assert row["items"]["external_grids"] == dict(tier="raw_verified", held=2, expected=3)
    gaps = H.gap_rows([row], [])
    assert sorted(gap["item"] for gap in gaps) == ["decodability", "external_grids"]


def test_broken_chain_is_reported_not_trusted(tmp):
    sealed_job(tmp, weight=b"replaced")
    folder = H.job_folder(tmp / "results", "sr_attribution", "attr_nopert", "hopper", 0)
    (folder / "ckpt" / "final.pt").write_bytes(WEIGHT)            # another file than the receipts name
    row, _ = H.live_job(context(tmp), H.ARM_OF["attr_nopert"], "sr_attribution", "hopper", 0)
    assert set(row["evidence"].values()) == {"missing"}
    assert any("is not the checkpoint of the receipt" in text for text in row["problems"])
    assert any("another checkpoint than the one on disk" in text for text in row["problems"])
    sealed_job(tmp, weight=WEIGHT, wrong_snapshot=True)
    row, _ = H.live_job(context(tmp), H.ARM_OF["attr_nopert"], "sr_attribution", "hopper", 0)
    assert row["items"]["learning_curve"] == dict(tier="missing", held=0, expected=5)


def test_episodes_are_counted(tmp):
    sealed_job(tmp, episodes=H.EPISODES["hopper"] - 10)
    row, _ = H.live_job(context(tmp), H.ARM_OF["attr_nopert"], "sr_attribution", "hopper", 0)
    assert any("holds" in text and "rows" in text for text in row["problems"])


def test_archived_key_lists_only_what_the_archive_holds(tmp):
    row, evaluations = H.archived_job(context(tmp), H.ARM_OF["sr_full"], sr.FIXED_PROTOCOL, "hopper", 0)
    assert row["state"] == "archived" and row["owner"] == "gpu" and not row["weight_available"]
    assert row["evidence"] == {"weights": "missing", "betamin": "archived_seed"}
    assert row["items"]["interventions"] == dict(tier="archived_seed", held=4, expected=4)
    assert row["items"]["external_grids"] == dict(tier="aggregate_only", held=3, expected=3)
    assert row["items"]["learning_curve"] == dict(tier="missing", held=0, expected=5)
    assert row["items"]["decodability"] == dict(tier="aggregate_only", held=1, expected=1)
    assert row["train_commit"] and row["config_hash"]
    sources = collections.Counter((item["kind"], item["source"]) for item in evaluations)
    assert sources[("formal", "archived:verdict-2026-12-10")] == 1
    assert sources[("external_grid", "archived:manifest-2026-12-10")] == 3
    formal = next(item for item in evaluations if item["kind"] == "formal")
    assert formal["episodes"] is None and formal["receipt"] is None    # nothing is invented
    gaps = H.gap_rows([row], [])
    assert sorted(gap["item"] for gap in gaps) == ["learning_curve", "weights_and_episodes"]


def test_ledger_without_a_live_root_counts_the_archive(tmp):
    jobs, evaluations = H.ledger(context(tmp, root=tmp / "absent", analysis=tmp / "absent"))
    states = collections.Counter((job["algo"], job["state"]) for job in jobs)
    assert sum(job["state"] == "archived" for job in jobs) == 118
    assert sum(job["state"] == "missing" for job in jobs) == 15          # rma_fixed_long only
    assert sum(job["state"] == "queued" for job in jobs) == 108          # the round, not started
    assert states[("sr_rma_plus", "queued")] == 6                        # its seed extension
    assert all(job["logged_step"] == 0 and job["owner"] == "gpu" for job in jobs if job["state"] == "queued")
    assert states[("sr_rma_plus", "inbound_pending")] == 5 and states[("sr_rma_plus", "archived")] == 4
    assert states[("rma", "inbound_pending")] == 15
    assert all(job["owner"] == "cpu" for job in jobs if job["state"] == "inbound_pending")
    keys = [job["key"] for job in jobs]
    assert len(keys) == len(set(keys))                                  # one row per training key
    assert not any(job["weight_available"] for job in jobs)
    assert len({(item["algo"], item["task"], item["train_seed"], item["kind"], item["eval_mode"])
                for item in evaluations}) == len(evaluations)


def test_live_keys_reach_the_ledger(tmp):
    training_job(tmp, algo="sr_rma_plus", seed=3)
    training_job(tmp, algo="sr_rma_plus", seed=4, task="walker2d")
    jobs, _ = H.ledger(context(tmp))
    plus = {job["key"]: job for job in jobs if job["algo"] == "sr_rma_plus"}
    assert plus["sr_rma_plus.hopper.seed3"]["state"] == "training"
    assert plus["sr_rma_plus.hopper.seed3"]["protocol"] == sr.RMA_PLUS_V2_PROTOCOL
    inbound = plus["sr_rma_plus.hopper.seed0"]
    assert inbound["state"] == "inbound_pending" and set(inbound["evidence"].values()) == {"missing"}
    assert plus["sr_rma_plus.hopper.seed1"]["state"] == "archived"
    assert plus["sr_rma_plus.hopper.seed1"]["state"] == "archived"


def test_package_publishes_once_and_refuses_a_file_that_changes(tmp, monkeypatch):
    source = tmp / "source.txt"
    source.write_text("stable")
    ready = dict(producer="gpu", node="test")
    revision, status = H.package(tmp / "handoff", {"source.txt": source}, ready)
    final = tmp / "handoff" / "gpu" / revision
    assert status == "published" and sorted(os.listdir(final)) == ["READY.json", "SHA256SUMS", "source.txt"]
    assert (final / "SHA256SUMS").read_text() == f"{digest(b'stable')}  source.txt\n"
    body = json.loads((final / "READY.json").read_text())
    assert body["revision"] == revision and body["files"] == 1 and body["bytes"] == 6
    assert H.package(tmp / "handoff", {"source.txt": source}, ready) == (revision, "exists")
    assert not list((tmp / "handoff" / "gpu").glob(".staging-*"))

    moving = tmp / "moving.txt"
    moving.write_text("before")
    copy2 = shutil.copy2

    def copy_and_change(src, dst, *args, **kwargs):
        copy2(src, dst, *args, **kwargs)
        Path(src).write_text("after")
    monkeypatch.setattr(shutil, "copy2", copy_and_change)
    with pytest.raises(RuntimeError, match="changed while it was copied"):
        H.package(tmp / "handoff", {"moving.txt": moving}, ready)
    assert not list((tmp / "handoff" / "gpu").glob(".staging-*"))    # nothing half-written is left


def test_fleet_keys_separate_the_handed_off_from_the_lost(tmp):
    rows = H.fleet_rows({"jobs": [dict(protocol="shared", algo="rma", task="hopper", seed=1,
                                             target="any7", checkpoint_step=800_000)]}, "2026-12-12")
    assert len(rows) == 23
    lost = [row for row in rows if row["state"] == "not_recovered"]
    assert len(lost) == 21 and {row["algo"] for row in lost} == {"mbpo", "rmbpo"}
    again = next(row for row in rows if row["state"] == "rerun_elsewhere")
    assert (again["algo"], again["task"], again["train_seed"], again["owner"]) == ("mbpo", "walker2d", 4, "cpu")
    assert rows[0]["state"] == "handed_off_20261119" and rows[0]["evidence"] == "archived_seed"


def test_takeover_is_needed_only_when_the_scheduler_is_gone(tmp, monkeypatch):
    seen = []

    def pgrep(*args, **kwargs):
        return subprocess.CompletedProcess(args, 0, stdout=" ".join(seen) + "\n", stderr="")
    monkeypatch.setattr(H.subprocess, "run", pgrep)
    lock = tmp / "results" / ".launcher.lock"
    lock.parent.mkdir()
    lock.touch()
    seen[:] = ["4242"]
    assert H.takeover_text(lock.parent).startswith("否。调度器在运行（进程 4242）")
    lock.unlink()
    assert H.takeover_text(lock.parent).startswith("否。调度器在运行，但调度锁文件不在")
    seen[:] = []
    assert H.takeover_text(lock.parent).startswith("是。调度器进程已不在")
