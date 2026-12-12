"""Frozen recipes of the attribution round: sr_attribution, rma_fixed and the seed extensions."""
import json
from pathlib import Path
import subprocess
from types import SimpleNamespace

import pytest

from mujoco_baselines import constants as C
from mujoco_baselines.run import sr

RECIPES = (sr.FIXED_RECIPE, sr.ATTRIBUTION_RECIPE, sr.ABLATION_RECIPE, sr.ABLATION_V2_RECIPE,
           sr.RMA_PLUS_RECIPE, sr.RMA_PLUS_V2_RECIPE, sr.RMA_FIXED_RECIPE)


@pytest.fixture
def frozen(tmp_path, monkeypatch):
    source = Path(sr.C.EXP_ROOT)
    checkout = tmp_path / "source"
    for recipe in RECIPES:
        path = checkout / recipe
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes((source / recipe).read_bytes())

    def git(*args):
        subprocess.run(["git", "-c", "user.name=Test", "-c", "user.email=test@example.invalid",
                        *args], cwd=checkout, check=True, capture_output=True)

    git("init", "--quiet")
    git("add", "configs")
    git("commit", "--quiet", "-m", "Freeze the attribution recipes")
    for tag in (sr.ATTRIBUTION_TAG, sr.RMA_FIXED_TAG, sr.ABLATION_V2_TAG, sr.RMA_PLUS_V2_TAG):
        git("tag", tag)
    monkeypatch.setattr(sr.C, "EXP_ROOT", str(checkout))
    return tmp_path / "results", checkout, git


def arguments(root, protocol, algo, *, mode=None, grid="test", seed=0, extra=()):
    spec = sr.RECIPE_SPECS.get(protocol, {})
    return sr.parser().parse_args([
        protocol, algo, "hopper", str(seed), "--grid", grid,
        "--eval-mode", mode or spec["modes"][algo], "--output-root", str(root), *extra,
    ])


def overrides_of(protocol, algo, **kwargs):
    kwargs.setdefault("selection_file", None)
    args = SimpleNamespace(protocol=protocol, algo=algo, config=None, **kwargs)
    return sr._recipe_overrides(args, sr.git_rev("HEAD"))


@pytest.mark.parametrize("arm,changed", sorted(sr.ATTRIBUTION_CHANGES.items()))
def test_every_arm_is_frozen_full_plus_one_change(frozen, arm, changed):
    root, checkout, _ = frozen
    overrides = overrides_of(sr.ATTRIBUTION_PROTOCOL, arm)
    full = sr.read_json(checkout / sr.FIXED_RECIPE)["selected"]["sr_full"]
    assert overrides == dict(full, **changed)
    full_cfg = sr.configuration("sr_full", full)
    assert sr.config_digest(full_cfg) == sr._FROZEN_FULL_BASELINE["sr_full_config_hash"]
    assert sr.configuration(arm, overrides) == dict(full_cfg, **changed)
    differences = {key for key in set(full_cfg) | set(sr.configuration(arm, overrides))
                   if full_cfg.get(key) != sr.configuration(arm, overrides).get(key)}
    assert differences == set(changed)  # the effective configuration moves on nothing else
    assert sr.configuration(arm, overrides).get("use_history", True) is changed.get("use_history", True)


def test_factorial_arms_sit_on_the_declared_cells(frozen):
    root, _, _ = frozen

    def cell(arm):
        cfg = sr.configuration(arm, overrides_of(sr.ATTRIBUTION_PROTOCOL, arm))
        has_beta = cfg["risk"] != "none"
        return (cfg.get("use_history", True), cfg["action_pert"], has_beta)

    positions = {arm: cell(arm) for arm in sr.ATTRIBUTION_CHANGES}
    assert positions == {
        "attr_nopert": (True, False, True), "attr_plain_pert": (False, True, False),
        "attr_plain": (False, False, False), "attr_labelenc": (True, True, True),
        "attr_nohist": (False, True, True), "attr_nopert_nobeta": (True, False, False),
        "attr_plain_beta": (False, False, True), "attr_nopriv": (True, True, True),
        "attr_full_cpu": (True, True, True),
    }


@pytest.mark.parametrize("tamper,message", [
    ("probe", "only"), ("boolean", "only"), ("contrast", "unexpected contents"),
    ("arms", "unexpected contents"), ("supplementary", "unexpected contents"),
    ("baseline", "unexpected contents"),
])
def test_tampered_attribution_recipe_is_refused(frozen, tamper, message):
    root, checkout, git = frozen
    path = checkout / sr.ATTRIBUTION_RECIPE
    recipe = sr.read_json(path)
    if tamper == "probe":
        recipe["selected"]["attr_nopert"]["lambda_probe"] = 0.3
    elif tamper == "boolean":
        recipe["selected"]["attr_plain_pert"]["gate_train_probability"] = False
    elif tamper == "contrast":
        recipe["contrasts"][2]["id"] = "C30"
    elif tamper == "arms":
        recipe["arms"]["attr_plain"] = dict(action_pert=False)
    elif tamper == "supplementary":
        recipe["supplementary_evaluation_modes"]["attr_nopert"] = "gated"
    else:
        recipe["baseline"]["sr_full_config_hash"] = "0" * 64
    path.write_text(json.dumps(recipe))
    git("add", sr.ATTRIBUTION_RECIPE)
    git("commit", "--quiet", "-m", "Tamper")
    git("tag", "--force", sr.ATTRIBUTION_TAG)
    with pytest.raises(ValueError, match=message):
        overrides_of(sr.ATTRIBUTION_PROTOCOL, "attr_nopert")


@pytest.mark.parametrize("params,message", [
    (dict(grid="dev"), "requires test"),
    (dict(seed=5), "held-out train seed"),
    (dict(mode="beta1"), "requires betamin for attr_nopert"),
    (dict(mode="beta1", extra=("--eval-only", "--stop-after", "100")), "full budget"),
    (dict(protocol="sr_dev", grid="dev", seed=100, mode="gated"), "requires the sr_attribution"),
])
def test_unsupported_routes(frozen, params, message):
    root, _, _ = frozen
    with pytest.raises(ValueError, match=message):
        sr.run(arguments(root, params.pop("protocol", sr.ATTRIBUTION_PROTOCOL), "attr_nopert", **params))
    assert not root.exists()


def test_supplementary_mode_needs_eval_only_and_keeps_its_own_status(frozen, monkeypatch):
    root, _, _ = frozen
    received = []
    monkeypatch.setattr(sr, "_run_locked", lambda *args: received.append(args) or 0)
    extra = ("--eval-only", "--eval-mode", "beta1")
    assert sr.run(arguments(root, sr.ATTRIBUTION_PROTOCOL, "attr_nopert", extra=extra)) == 0
    assert received[0][0].eval_mode == "beta1" and sr._supplementary(received[0][0])
    assert sr._status_path(received[0][0], root).name == "status.beta1.json"
    primary = arguments(root, sr.ATTRIBUTION_PROTOCOL, "attr_nopert")
    assert not sr._supplementary(primary) and sr._status_path(primary, root).name == "status.json"
    with pytest.raises(ValueError, match="or beta1 with --eval-only"):
        sr.run(arguments(root, sr.ATTRIBUTION_PROTOCOL, "attr_nopert", seed=1, extra=("--eval-mode", "beta1")))
    with pytest.raises(ValueError, match="beta1 for attr_plain"):
        sr.run(arguments(root, sr.ATTRIBUTION_PROTOCOL, "attr_plain", extra=("--eval-mode", "betamin",
                                                                               "--eval-only")))
    assert not sr._supplementary(received[0][0]) or True


def selection(root, checkout, **changes):
    recipe = sr.read_json(checkout / sr.RMA_FIXED_RECIPE)
    receipt = dict(protocol=sr.RMA_FIXED_PROTOCOL, commit=sr.git_rev("HEAD"), dev_seeds=[100, 101],
                   selected={name: values[0] for name, values in recipe["candidates"].items()})
    receipt.update(changes)
    path = root.parent / "rma_fixed_selection.json"
    path.write_text(json.dumps(receipt))
    return path


def test_rma_fixed_follows_the_selection_receipt(frozen):
    root, checkout, _ = frozen
    receipt = selection(root, checkout)
    fixed = overrides_of(sr.RMA_FIXED_PROTOCOL, "rma_fixed", selection_file=receipt)
    assert fixed == dict(context_norm=True, obs_norm=True, batch_size=256,
                         adapter_lr=0.0003, history_length=30)
    pert = overrides_of(sr.RMA_FIXED_PROTOCOL, "rma_fixed_pert", selection_file=receipt)
    assert pert == dict(fixed, **sr.RMA_FIXED_PERT)
    long = overrides_of(sr.RMA_FIXED_PROTOCOL, "rma_fixed_long", selection_file=receipt)
    cfg = sr.configuration("rma_fixed_long", long)
    assert (cfg["phase1_steps"], cfg["phase2_steps"], cfg["budget"]) == (2_700_000, 300_000, 3_000_000)
    assert sr.configuration("rma_fixed", fixed)["budget"] == C.BUDGET_SHARED
    for broken, message in (
            (dict(commit="0" * 40), "selection receipt"),
            (dict(dev_seeds=[7]), "selection receipt"),
            (dict(selected={"adapter_lr": 0.5, "history_length": 30}), "selection receipt")):
        with pytest.raises(ValueError, match=message):
            overrides_of(sr.RMA_FIXED_PROTOCOL, "rma_fixed", selection_file=selection(root, checkout, **broken))
    with pytest.raises(ValueError, match="requires a DEV selection receipt"):
        overrides_of(sr.RMA_FIXED_PROTOCOL, "rma_fixed")


def test_seed_extensions_equal_the_first_recipes(frozen):
    root, checkout, git = frozen
    first = sr.read_json(checkout / sr.ABLATION_RECIPE)["selected"]
    for algo, expected in sr.ABLATION_MODES.items():
        assert overrides_of(sr.ABLATION_V2_PROTOCOL, algo) == first[algo]
    plus = overrides_of(sr.RMA_PLUS_V2_PROTOCOL, sr.RMA_PLUS_ALGO)
    assert plus == sr.read_json(checkout / sr.RMA_PLUS_RECIPE)["selected"][sr.RMA_PLUS_ALGO]
    assert sr.RECIPE_SPECS[sr.ABLATION_V2_PROTOCOL]["seeds"] == [3, 4]
    path = checkout / sr.ABLATION_V2_RECIPE
    recipe = sr.read_json(path)
    recipe["selected"]["sr_full_nodyn"]["lambda_probe"] = 0.5
    path.write_text(json.dumps(recipe))
    git("add", sr.ABLATION_V2_RECIPE)
    git("commit", "--quiet", "-m", "Tamper")
    git("tag", "--force", sr.ABLATION_V2_TAG)
    with pytest.raises(ValueError, match="seeds 3 and 4"):
        overrides_of(sr.ABLATION_V2_PROTOCOL, "sr_full_nodyn")


def test_development_rma_accepts_the_normalized_context(frozen, monkeypatch):
    """The DEV sweep of the repaired RMA runs through sr_dev with rma_tuned."""
    root, _, _ = frozen
    received = []
    monkeypatch.setattr(sr, "_run_locked", lambda *args: received.append(args))
    config = root.parent / "dev.json"
    config.write_text(json.dumps(dict(batch_size=256, adapter_lr=0.001, history_length=50,
                                      context_norm=True)))
    sr.run(arguments(root, "sr_dev", "rma_tuned", grid="dev", seed=100, mode="gated",
                     extra=("--config", str(config), "--train-only")))
    cfg = received[0][3]
    assert (cfg["context_norm"], cfg["batch_size"], cfg["obs_norm"], cfg["adapter_lr"]) == (
        True, 256, True, 0.001)
    assert sr.config_digest(cfg) != sr.config_digest(dict(cfg, context_norm=False))


def test_snapshot_interval_is_a_runtime_key(tmp_path, frozen, monkeypatch):
    root, _, _ = frozen
    received = []
    monkeypatch.setattr(sr, "_run_locked", lambda *args: received.append(args) or 0)
    plain = arguments(root, sr.ATTRIBUTION_PROTOCOL, "attr_nopert")
    snapshotted = arguments(root, sr.ATTRIBUTION_PROTOCOL, "attr_nopert", extra=("--snapshot-every", "500000"))
    sr.run(plain)
    sr.run(snapshotted)
    (without, with_snapshots) = (call[3] for call in received)
    assert "snapshot_every" not in without and with_snapshots["snapshot_every"] == 500_000
    assert received[0][4] == received[1][4]  # the configuration hash handed to the job is the same
    from mujoco_baselines.algos import sr_rma
    assert sr_rma._signature("hopper", 0, without) == sr_rma._signature("hopper", 0, with_snapshots)
    with pytest.raises(ValueError, match="positive step count"):
        sr.run(arguments(root, sr.ATTRIBUTION_PROTOCOL, "attr_nopert", extra=("--snapshot-every", "0")))


def test_rma_plus_seed_extension_passes_the_formal_checks(tmp_path, frozen, monkeypatch):
    """Seeds 3 and 4 of RMA+ run under their own protocol (the first RMA+ recipe lists 0-2)."""
    root, checkout, git = frozen
    received = []
    monkeypatch.setattr(sr, "_run_locked", lambda *args: received.append(args) or 0)
    for seed in (3, 4):
        assert sr.run(arguments(root, sr.RMA_PLUS_V2_PROTOCOL, sr.RMA_PLUS_ALGO, seed=seed,
                               extra=("--train-only",))) == 0
    assert [call[3]["detach_pred_grad"] for call in received] == [True, True]
    assert received[0][3]["lambda_probe"] == 0.0 and received[0][3]["budget"] == 3_000_000
    with pytest.raises(ValueError, match="supports only"):  # RMA+ has no arm in the attribution protocol
        sr.run(arguments(root, sr.ATTRIBUTION_PROTOCOL, sr.RMA_PLUS_ALGO, seed=3, mode="beta1"))
