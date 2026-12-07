"""Phase one of a repaired-RMA job before the DEV selection (document 03, step 1)."""
import hashlib
import json
from pathlib import Path
import sys
from types import SimpleNamespace

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))
import prefetch_rma_phase1 as P  # noqa: E402

from mujoco_baselines.run import sr  # noqa: E402

ROOT = Path(sr.C.EXP_ROOT)


@pytest.mark.parametrize("algo", ("rma_fixed", "rma_fixed_pert"))
def test_phase_one_is_the_same_for_every_dev_candidate(algo):
    cfg, _, _ = P.build(ROOT, algo)
    assert cfg["phase1_steps"] == 1_500_000 and cfg["context_norm"] and cfg["obs_norm"]
    assert cfg["batch_size"] == 256
    # the selection keys are there but nothing of phase one reads them
    assert {"adapter_lr", "history_length"}.isdisjoint(P.phase1_view(cfg))
    assert cfg.get("action_pert", False) is (algo == "rma_fixed_pert")  # off unless set


def test_phase_one_differs_between_the_two_arms_only_by_the_gain_perturbation():
    plain, perturbed = (P.build(ROOT, algo)[0] for algo in ("rma_fixed", "rma_fixed_pert"))
    left, right = P.phase1_view(plain), P.phase1_view(perturbed)
    assert {key for key in left.keys() | right.keys() if left.get(key) != right.get(key)} == {
        "action_pert", "p_pert", "gain_low", "gain_high"}  # the two arms need separate experts


def test_phase_one_is_independent_of_the_selection_keys_in_the_trainer(monkeypatch):
    """Neither training phase-one step nor its resume signature reads the selection keys."""
    from mujoco_baselines.algos import rma
    source = Path(rma.__file__).read_text()
    phase1 = source[source.index("def _run_phase1("):source.index("def _run_phase2(")]
    assert "adapter_lr" not in phase1 and "history_length" not in phase1
    phase2 = source[source.index("def _run_phase2("):source.index("def train(")]
    assert phase2.index("_seed_everything(seed)") < phase2.index("for global_step in range(start_step, stop_step)")


def test_a_selected_formal_run_trains_the_same_phase_one(tmp_path):
    receipt = tmp_path / "selection.json"
    recipe = sr.read_json(ROOT / sr.RMA_FIXED_RECIPE)
    receipt.write_text(json.dumps(dict(
        protocol=sr.RMA_FIXED_PROTOCOL, commit=sr.git_rev("HEAD"), dev_seeds=[100, 101],
        selected={name: values[-1] for name, values in recipe["candidates"].items()})))
    cfg, _, _ = P.build(ROOT, "rma_fixed", receipt)
    formal = sr.configuration("rma_fixed", sr._rma_fixed_overrides(
        SimpleNamespace(algo="rma_fixed", selection_file=receipt), recipe))
    assert formal["adapter_lr"] != cfg["adapter_lr"]  # a different candidate...
    assert P.phase1_view(formal) == P.phase1_view(cfg)  # ...and the same phase one


def test_phase_one_writes_only_the_expert_and_its_counter(tmp_path, monkeypatch):
    """A real (tiny) phase one: what lands in the formal folder, and what must not."""
    from mujoco_baselines.algos import rma
    monkeypatch.setattr(P, "SHORT", dict(
        phase1_steps=1_300, phase2_steps=1_300, learning_starts=1_100, batch_size=8,
        save_interval=5_000))
    seen = {}
    original = rma.train

    def recording(job_dir, task, seed, cfg):
        seen.update(cfg)
        return original(job_dir, task, seed, cfg)

    monkeypatch.setattr(rma, "train", recording)
    monkeypatch.setenv("OMP_NUM_THREADS", "1")
    argv = ["--code-root", str(ROOT), "--output-root", str(tmp_path / "results"),
            "--algo", "rma_fixed_pert", "--task", "hopper", "--seed", "1"]
    assert P.main(argv) == 0
    assert seen["stop_after"] == seen["phase1_steps"] == 1_300 and seen["action_pert"] is True
    job = tmp_path / "results" / "runs" / "rma_fixed" / "rma_fixed_pert" / "hopper" / "seed1"
    assert (job / "ckpt" / "expert.pt").is_file()
    assert json.loads((job / "counters.json").read_text()) == dict(
        phase1_steps=1_300, phase2_steps=0, real_transitions=1_300)
    for name in ("config.json", "status.json", "trained.json", "ckpt/final.pt"):
        assert not (job / name).exists(), name
    receipt = json.loads((job / "prefetch_metrics.json").read_text())
    assert receipt["expert_sha256"] == hashlib.sha256((job / "ckpt" / "expert.pt").read_bytes()).hexdigest()
    assert receipt["phase1_steps"] == 1_300 and receipt["wall_s"] >= 0

    # the formal run that follows skips phase one: counters reach the full budget
    rma.train(str(job), "hopper", 1, dict(seen, stop_after=2_600))
    counters = json.loads((job / "counters.json").read_text())
    assert counters == dict(phase1_steps=1_300, phase2_steps=1_300, real_transitions=2_600)
    assert (job / "ckpt" / "final.pt").is_file()
    assert hashlib.sha256((job / "ckpt" / "expert.pt").read_bytes()).hexdigest() == receipt["expert_sha256"]


def test_a_formal_folder_is_never_reused(tmp_path, monkeypatch):
    job = tmp_path / "results" / "runs" / "rma_fixed" / "rma_fixed" / "hopper" / "seed0"
    job.mkdir(parents=True)
    (job / "config.json").write_text("{}")
    monkeypatch.setenv("OMP_NUM_THREADS", "1")
    argv = ["--code-root", str(ROOT), "--output-root", str(tmp_path / "results"),
            "--algo", "rma_fixed", "--task", "hopper", "--seed", "0"]
    assert P.main(argv) == 1


def test_thread_rule_is_enforced(tmp_path, monkeypatch):
    monkeypatch.setenv("OMP_NUM_THREADS", "8")
    argv = ["--code-root", str(ROOT), "--output-root", str(tmp_path / "results"),
            "--algo", "rma_fixed", "--task", "hopper", "--seed", "0"]
    assert P.main(argv) == 1
    assert not (tmp_path / "results").exists()
