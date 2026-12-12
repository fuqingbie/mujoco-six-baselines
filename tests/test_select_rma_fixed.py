"""RMA selection on DEV: sensitivity gate of the selected configuration's experts."""
import math
from pathlib import Path
import sys

import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))
import select_rma_fixed as SEL  # noqa: E402

from mujoco_baselines import config  # noqa: E402
from mujoco_baselines import constants as C  # noqa: E402
from mujoco_baselines.algos import rma  # noqa: E402
from mujoco_baselines.run import sr  # noqa: E402

# Tunable keys only: the DEV job folder is named by the digest of the tunable overrides.
FIXED = dict(context_norm=True, obs_norm=True, batch_size=8, adapter_lr=0.001, history_length=10)
SHORT = dict(config.RMA_TUNED, **FIXED, phase1_steps=1_300, phase2_steps=1, learning_starts=1_100,
             save_interval=5_000)


@pytest.fixture(scope="module")
def dev_root(tmp_path_factory):
    root = tmp_path_factory.mktemp("dev")
    digest = sr.config_digest(sr.configuration("rma_tuned", FIXED))[:8]
    for task in C.TASKS:
        for seed in (100, 101):
            rma.train(str(root / "runs" / "sr_dev" / "rma_tuned" / digest / task / f"seed{seed}"),
                      task, seed, SHORT)
    return root


def recipe():
    return dict(fixed=FIXED, candidates=dict(adapter_lr=[0.001], history_length=[10]),
                selection=dict(train_seeds=[100, 101]))


def test_gate_measures_the_context_pathway(dev_root):
    chosen = dict(overrides=FIXED)
    gate = SEL.sensitivity(dev_root, recipe(), chosen)
    assert len(gate["rows"]) == 6 and {row["task"] for row in gate["rows"]} == set(C.TASKS)
    assert all(math.isfinite(row["mean_action_change"]) and row["mean_action_change"] >= 0
               for row in gate["rows"])
    assert gate["verdict"] in ("context pathway active",
                               "the context pathway carries no information under the narrow training range")
    assert gate["mean_action_change"] == pytest.approx(
        sum(row["mean_action_change"] for row in gate["rows"]) / 6)


def test_dead_context_encoder_scores_zero(dev_root, monkeypatch):
    original = rma.ExpertPolicy.load_state_dict

    def dead(self, state, *args, **kwargs):
        original(self, state, *args, **kwargs)
        with torch.no_grad():  # what a collapsed encoder looks like: every ReLU output is zero
            self.encoder.enc1.weight.zero_()
            self.encoder.enc1.bias.zero_()

    monkeypatch.setattr(rma.ExpertPolicy, "load_state_dict", dead)
    gate = SEL.sensitivity(dev_root, recipe(), dict(overrides=FIXED))
    assert max(row["mean_action_change"] for row in gate["rows"]) == 0.0
    assert gate["verdict"].startswith("the context pathway carries no information")


def test_incomplete_sweep_gives_no_selection(tmp_path):
    recipe_full = sr.read_json(Path(sr.C.EXP_ROOT) / sr.RMA_FIXED_RECIPE)
    results, _ = SEL.candidate_scores(tmp_path, recipe_full)
    assert len(results) == 4 and all(r["state"] == "INCOMPLETE" for r in results)
    assert SEL.choose(results) is None
    done = [dict(state="DONE", normalized_mean=value, normalized_worst10=value)
            for value in (1.0, 1.02, 1.025, 1.5)]
    assert SEL.choose(done)["normalized_mean"] == 1.5
    tied = [dict(state="DONE", normalized_mean=a, normalized_worst10=b)
            for a, b in ((1.00, 1.0), (1.009, 0.5), (1.005, 0.9))]
    assert SEL.choose(tied)["normalized_mean"] == 1.00  # inside the 1% band the tail decides
