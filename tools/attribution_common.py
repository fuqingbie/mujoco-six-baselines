"""Shared helpers for the attribution analysis tools.

Every function here treats the source result roots as read-only.  A checkpoint
is loaded only after its SHA-256 has been checked against the training receipt
of its job, so an analysis can never score a checkpoint that is not the one
whose archived episodes it will be compared with.
"""
from __future__ import annotations

from contextlib import contextmanager
import fcntl
import hashlib
import json
from pathlib import Path
import re
from types import SimpleNamespace

import numpy as np
import pandas as pd
import torch
from torch import nn

EPISODES = {"hopper": 2_730, "halfcheetah": 4_650, "walker2d": 1_950}
BUDGET = 3_000_000
_SHA256 = re.compile(r"[0-9a-f]{64}").fullmatch


def sha_file(path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def read_json(path):
    return json.loads(Path(path).read_text())


def atomic_json(path, value) -> None:
    path = Path(path)
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(json.dumps(value, indent=2, sort_keys=True, allow_nan=False) + "\n")
    tmp.replace(path)


@contextmanager
def locked(path):
    """Exclusive advisory lock shared by every process using one output root."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a") as handle:
        fcntl.flock(handle, fcntl.LOCK_EX)
        yield


def timestamp():
    from datetime import datetime, timezone
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def job_dir(source_root, protocol, algo, task, seed) -> Path:
    return Path(source_root) / "runs" / protocol / algo / task / f"seed{seed}"


def family_of(algo: str) -> str:
    """`sr` checkpoints expose a history representation; `rma` checkpoints do not."""
    if algo.startswith(("sr_", "attr_")):
        return "sr"
    if algo.startswith("rma"):
        return "rma"
    raise ValueError(f"unknown checkpoint family for algorithm {algo!r}")


def training_receipt(job: Path):
    """Sealed digest of a finished checkpoint, with the file that vouches for it."""
    path = job / "trained.json"
    if path.is_file():
        row = read_json(path)
        digest = row.get("checkpoint_sha256")
        if (row.get("real_transitions") != BUDGET or not isinstance(digest, str)
                or not _SHA256(digest)):
            raise ValueError(f"{path}: not a sealed 3M-step training receipt")
        return digest, "trained.json"
    manifest = job.parents[4] / "runs.jsonl"
    if manifest.is_file():
        digests = set()
        with manifest.open() as handle:
            for line in handle:
                row = json.loads(line)
                if (row.get("algo") == job.parts[-3] and row.get("task") == job.parts[-2]
                        and str(row.get("train_seed")) == job.name[4:]
                        and row.get("state") == "DONE"):
                    digests.add(row.get("checkpoint_sha256"))
        if len(digests) == 1 and _SHA256(str(next(iter(digests)))):
            return next(iter(digests)), "runs.jsonl"
        raise ValueError(f"{job}: no single sealed checkpoint digest in {manifest}")
    raise FileNotFoundError(f"{job}: no training receipt to verify the checkpoint against")


def verified_checkpoint(source_root, protocol, algo, task, seed):
    """Return (job, digest, config) after checking the checkpoint against its receipt."""
    job = job_dir(source_root, protocol, algo, task, seed)
    checkpoint = job / "ckpt" / "final.pt"
    if not checkpoint.is_file():
        raise FileNotFoundError(f"{job}: no final checkpoint on this machine")
    expected, origin = training_receipt(job)
    digest = sha_file(checkpoint)
    if digest != expected:
        raise ValueError(f"{checkpoint}: SHA-256 {digest} disagrees with {origin} ({expected})")
    config = read_json(job / "config.json")
    return job, digest, config


def load_adapter(job: Path, algo: str, task: str, seed: int, mode: str | None = None):
    """Frozen CPU adapter of a verified checkpoint: (adapter, action bounds, base mode).

    `base_mode` is the arm's own evaluation rule: fixed beta=1 for checkpoints
    trained without risk (risk="none"), fixed beta_min otherwise.  It is the
    beta used by every representation intervention.
    """
    family = family_of(algo)
    if family == "rma":
        from mujoco_baselines.algos import rma
        config = read_json(job / "config.json")
        adapter = rma.load_eval_adapter(str(job), task, seed, dict(config, device="cpu"))
        policy = adapter.policy
        low = (policy.action_bias - policy.action_scale).detach().cpu().numpy().astype(np.float32)
        high = (policy.action_bias + policy.action_scale).detach().cpu().numpy().astype(np.float32)
        return adapter, (low, high), None
    from mujoco_baselines.algos import sr_rma
    payload = torch.load(job / "ckpt" / "final.pt", map_location="cpu", weights_only=False)
    status = job / "status.json"
    recorded = read_json(status).get("manifest", {}).get("eval_mode") if status.is_file() else None
    if recorded in ("beta1", "betamin"):  # the rule of the arm's own (primary) evaluation
        base = recorded
    else:  # not yet evaluated under its protocol
        base = "beta1" if payload["cfg"]["risk"] == "none" else "betamin"
    adapter = sr_rma.load_eval_adapter(str(job), task, seed,
                                       {"device": "cpu", "eval_mode": mode or base})
    low = np.asarray(payload["action_low"], dtype=np.float32)
    high = np.asarray(payload["action_high"], dtype=np.float32)
    return adapter, (low, high), base


def archived_episodes(job: Path, preferred: str | None = None):
    """An archived evaluation of the job: the `preferred` mode when it exists, else the first.

    Returns a namespace (mode, frame, path), or None when nothing is archived.
    """
    found = []
    for path in sorted(job.glob("episodes.*.parquet")):
        name = path.name[len("episodes."):-len(".parquet")]
        if not name.startswith("trace"):
            found.append((name, path))
    chosen = [item for item in found if item[0] == preferred] or found
    if not chosen:
        return None
    mode, path = chosen[0]
    return SimpleNamespace(mode=mode, frame=pd.read_parquet(path), path=path)


def compare_with_archive(records, archive, columns=("return", "length", "terminated", "truncated")):
    """Bit-for-bit comparison of new episodes with archived ones (same keys)."""
    if archive is None:
        return None
    new = pd.DataFrame.from_records(records)
    ids = set(new["condition_id"])
    old = archive.frame[archive.frame["condition_id"].isin(ids)]
    keys = ["condition_id", "eval_seed"]
    merged = new.merge(old, on=keys, how="outer", suffixes=("", "_old"), indicator=True)
    if not (merged["_merge"] == "both").all() or merged.duplicated(keys).any():
        return dict(bitwise_equal=False, episodes=int(len(merged)), conditions=len(ids),
                    reason="episode keys differ from the archive")
    fields = {name: bool(np.array_equal(merged[name].to_numpy(), merged[f"{name}_old"].to_numpy()))
              for name in columns}
    return dict(bitwise_equal=all(fields.values()), episodes=int(len(merged)), conditions=len(ids),
                fields=fields)


class ZTap(nn.Module):
    """Stand-in for the history encoder of a frozen SR adapter.

    With `fixed` set, every consumer of z (actor and forward head) receives the
    constant instead.  Otherwise the encoder runs unchanged and, when `log` is
    a list, each call appends (z, history rows filled) for later statistics.
    """

    def __init__(self, encoder):
        super().__init__()
        self.encoder = encoder
        self.fixed = None
        self.log = None

    def forward(self, history):
        if self.fixed is not None:
            return self.fixed.expand(len(history), -1)
        z = self.encoder(history)
        if self.log is not None:
            filled = (history != 0).any(dim=-1).sum(dim=1).cpu().numpy()
            self.log.append((z.detach().cpu().numpy(), filled))
        return z

    def mean_z(self, length: int):
        """Mean z over the calls whose history was complete; None if there were none."""
        if not self.log:
            return None
        values = np.concatenate([z[filled >= length] for z, filled in self.log], axis=0)
        return values.mean(axis=0) if len(values) else None


def code_identity(root: Path, files):
    """HEAD, cleanliness and digests of the files that produce an analysis result."""
    import subprocess
    root = Path(root)
    commit = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=root, text=True).strip()
    dirty = bool(subprocess.check_output(["git", "status", "--porcelain"], cwd=root, text=True).strip())
    return dict(commit=commit, code_dirty=dirty,
                file_sha256={name: sha_file(root / name) for name in files})
