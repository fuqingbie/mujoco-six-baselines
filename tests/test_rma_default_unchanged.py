"""Check the old RMA default trajectory against the pre-SR commit."""
import subprocess
import types
from pathlib import Path

import numpy as np
import torch

from mujoco_baselines import config
from mujoco_baselines.algos import rma


def test_rma_default_unchanged(tmp_path, monkeypatch):
    root = Path(__file__).resolve().parents[1]
    source = subprocess.check_output(
        ["git", "show", "b8a91c99ef4ce28dc2baf76d6cc58f4978c8fc50:mujoco_baselines/algos/rma.py"],
        cwd=root,
    )
    before = types.ModuleType("mujoco_baselines.algos._rma_before_sr")
    before.__file__ = rma.__file__
    exec(compile(source, before.__file__, "exec"), before.__dict__)
    cfg = dict(config.RMA, phase1_steps=2000, phase2_steps=1,
               learning_starts=1900, save_interval=2500)
    recorded = []
    for name, module in (("old", before), ("new", rma)):
        actions = []
        train_env = module.make_train_env

        def capture_env(*args, **kwargs):
            env = train_env(*args, **kwargs)
            step = env.step

            def capture_step(action):
                actions.append(np.array(action, dtype=np.float32, copy=True))
                return step(action)

            env.step = capture_step
            return env

        with monkeypatch.context() as patch:
            patch.setattr(module, "make_train_env", capture_env)
            module.train(str(tmp_path / name), "hopper", 0, cfg)
        recorded.append(np.asarray(actions[:2000]))
    assert recorded[0].shape == recorded[1].shape == (2000, 3)
    assert recorded[0].tobytes() == recorded[1].tobytes()


def test_tuned_rma_snapshot_resume(tmp_path):
    cfg = dict(config.RMA_TUNED, phase1_steps=120, phase2_steps=120,
               learning_starts=16, save_interval=80, batch_size=8)
    job = str(tmp_path)
    rma.train(job, "hopper", 1, dict(cfg, stop_after=61))
    expert = rma.load_nominal_expert_adapter(tmp_path / "ckpt" / "expert_preview.pt", cfg)
    assert expert.normalizer.state_dict()["count"] == 61
    rma.train(job, "hopper", 1, dict(cfg, stop_after=181))
    rma.train(job, "hopper", 1, cfg)
    final = torch.load(tmp_path / "ckpt" / "final.pt", weights_only=False)
    assert final["obs_norm"]["count"] == 120
    adapter = rma.load_eval_adapter(job, "hopper", 1, cfg)
    assert np.isfinite(adapter.act(np.zeros((1, 11), dtype=np.float32), [True])).all()
