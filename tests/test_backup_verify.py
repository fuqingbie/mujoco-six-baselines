"""The backup pass: resume generations, sealing of formal endpoints, verification against the source."""
import collections
import json
import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))

import backup_verify as B  # noqa: E402
import pytest  # noqa: E402


@pytest.fixture
def tmp(tmp_path):
    return tmp_path


def job(root, algo="attr_nopert", seed=0, step=600_000, final=None):
    """A job folder under root with a resume state at ``step`` and, with ``final``, a formal endpoint."""
    folder = root / "runs" / "sr_attribution" / algo / "hopper" / f"seed{seed}"
    (folder / "ckpt").mkdir(parents=True)
    (folder / "config.json").write_text("{}")
    (folder / "progress.jsonl").write_text(f'{{"step": {step}}}\n')
    if final is None:
        (folder / "ckpt" / "train_state.pt").write_bytes(f"state at {step}".encode())
        (folder / "counters.json").write_text(json.dumps(dict(real_transitions=step)))
        return folder, None
    (folder / "ckpt" / "final.pt").write_bytes(final)
    (folder / "counters.json").write_text(json.dumps(dict(real_transitions=3_000_000)))
    digest = B.sha256_file(folder / "ckpt" / "final.pt")
    (folder / "trained.json").write_text(json.dumps(dict(checkpoint_sha256=digest, real_transitions=3_000_000)))
    return folder, digest


def touch(path, later=0):
    stat = os.stat(path)
    os.utime(path, ns=(stat.st_atime_ns + later, stat.st_mtime_ns + later))


def run(source, dest, skip_states=False):
    findings, hashes = collections.defaultdict(list), B.Hashes(dest / "manifests" / "sha_cache.json")
    if not skip_states:
        findings["resume"] = B.resume_states(source, dest, hashes, findings)
    findings["sealed"] = B.seal(source, dest, hashes, findings)
    checked = B.verify(dest, source, hashes)
    return findings, checked


def test_resume_states_keep_two_generations_and_link_the_newest(tmp):
    source, dest = tmp / "results", tmp / "backup"
    folder, _ = job(source)
    job(source, seed=1, step=400_000)
    findings = collections.defaultdict(list)
    first = B.resume_states(source, dest, B.Hashes(dest / "manifests" / "sha_cache.json"), findings)
    assert first["states_copied"] == 2 and not findings
    held = dest / "resume" / "runs" / "sr_attribution" / "attr_nopert" / "hopper" / "seed0" / "ckpt"
    assert sorted(path.name for path in held.glob("*.pt")) == ["train_state-600000.pt"]
    live = dest / "results" / folder.relative_to(source) / "ckpt" / "train_state.pt"
    assert live.samefile(held / "train_state-600000.pt")          # a restore from results/ resumes from it
    assert live.read_bytes() == b"state at 600000"

    # the job saves a newer state: a second generation is copied, the link follows, the older one stays
    (folder / "ckpt" / "train_state.pt").write_bytes(b"state at 800000")
    (folder / "counters.json").write_text(json.dumps(dict(real_transitions=800_000)))
    second = B.resume_states(source, dest, B.Hashes(dest / "manifests" / "sha_cache.json"), findings)
    assert second["states_copied"] == 1 and not findings
    assert sorted(path.name for path in held.glob("*.pt")) == ["train_state-600000.pt", "train_state-800000.pt"]
    assert live.samefile(held / "train_state-800000.pt")

    for step in (1_000_000, 1_200_000):
        (folder / "ckpt" / "train_state.pt").write_bytes(f"state at {step}".encode())
        (folder / "counters.json").write_text(json.dumps(dict(real_transitions=step)))
        touch(folder / "counters.json", later=2_000_000_000)     # written after its state
        B.resume_states(source, dest, B.Hashes(dest / "manifests" / "sha_cache.json"), findings)
    assert sorted(path.name for path in held.glob("*.pt")) == ["train_state-1000000.pt", "train_state-1200000.pt"]

    # a state newer than its counters is being replaced: it waits and nothing is copied
    (folder / "ckpt" / "train_state.pt").write_bytes(b"state at 1400000")
    touch(folder / "ckpt" / "train_state.pt", later=5_000_000_000)
    waited = B.resume_states(source, dest, B.Hashes(dest / "manifests" / "sha_cache.json"), findings)
    assert waited["states_copied"] == 0 and len(findings["state_waited_for_its_counters"]) == 1
    assert not (held / "train_state-1400000.pt").exists()

    # the job finishes: its state is gone from the source, the link goes, the generations stay
    (folder / "ckpt" / "train_state.pt").unlink()
    B.resume_states(source, dest, B.Hashes(dest / "manifests" / "sha_cache.json"), findings)
    assert not live.exists() and len(list(held.glob("*.pt"))) == 2


def test_sealing_copies_an_endpoint_once_and_refuses_a_replaced_weight(tmp):
    source, dest = tmp / "results", tmp / "backup"
    folder, digest = job(source, final=b"the weights")
    findings, _ = run(source, dest, skip_states=True)
    sealed = dest / "sealed" / folder.relative_to(source)
    assert findings["sealed"]["endpoints_sealed"] == 1 and (sealed / "ckpt" / "final.pt").read_bytes() == b"the weights"
    assert json.loads((sealed / "SEALED.json").read_text())["checkpoint_sha256"] == digest
    assert not (sealed / "status.json").exists()            # only the files the recipe lists

    (folder / "evaluation.betamin.json").write_text(json.dumps(dict(state="DONE")))
    (folder / "episodes.betamin.parquet").write_bytes(b"episodes")
    (folder / "evaluation.beta1.json").write_text(json.dumps(dict(state="EVALUATING")))
    findings, _ = run(source, dest, skip_states=True)
    assert (sealed / "episodes.betamin.parquet").read_bytes() == b"episodes"    # a completed evaluation joins
    assert not (sealed / "evaluation.beta1.json").exists()                      # an unfinished one does not
    assert findings["sealed"]["endpoints_sealed"] == 0

    (folder / "ckpt" / "final.pt").write_bytes(b"replaced")
    findings, _ = run(source, dest, skip_states=True)
    assert findings["sealed"]["endpoints_sealed"] == 0 and len(findings["seal_refused"]) == 1
    assert (sealed / "ckpt" / "final.pt").read_bytes() == b"the weights"        # the sealed copy is never replaced


def test_verification_compares_with_a_source_that_stood_still(tmp):
    source, dest = tmp / "results", tmp / "backup"
    folder, _ = job(source)
    results = dest / "results"
    (results / folder.relative_to(source) / "ckpt").mkdir(parents=True)
    for name in ("config.json", "progress.jsonl"):
        B.copy_atomic(folder / name, results / folder.relative_to(source) / name)
    B.copy_atomic(folder / "ckpt" / "train_state.pt", results / folder.relative_to(source) / "ckpt" / "train_state.pt")
    hashes = B.Hashes(dest / "manifests" / "sha_cache.json")
    checked = B.verify(dest, source, hashes)
    assert checked["files"] == 3 and checked["mismatches"] == 0
    assert checked["equal_to_source"] == 2 and checked["without_a_source_here"] == 1   # the state is a generation

    (folder / "progress.jsonl").write_text('{"step": 601000}\n')                 # the live log moved on
    touch(folder / "progress.jsonl", later=3_000_000_000)
    checked = B.verify(dest, source, hashes)
    assert checked["source_moved_on"] == 1 and checked["mismatches"] == 0

    held = results / folder.relative_to(source) / "config.json"
    held.write_text("[]")                                                     # same size, other bytes ...
    stat = os.stat(held)
    os.utime(folder / "config.json", ns=(stat.st_atime_ns, stat.st_mtime_ns))   # ... and the same time as its source
    checked = B.verify(dest, source, hashes)
    assert checked["mismatches"] == 1 and checked["mismatched_files"] == [
        "results/runs/sr_attribution/attr_nopert/hopper/seed0/config.json"]


def test_hashes_are_remembered_while_size_and_time_stay(tmp):
    path = tmp / "file"
    path.write_bytes(b"first")
    hashes = B.Hashes(tmp / "cache.json")
    first = hashes.of(path)
    assert first == B.sha256_file(path) and hashes.of(path) == first
    path.write_bytes(b"other")
    os.utime(path, ns=(1_700_000_000_000_000_000, 1_700_000_000_000_000_000))   # same size, another time
    assert hashes.of(path) != first and B.Hashes(tmp / "cache.json").of(path) == hashes.of(path)
