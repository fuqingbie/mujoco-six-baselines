#!/usr/bin/env python3
"""Verify the backup copy, keep generations of the resume states, seal the formal endpoints.

    python -B backup_verify.py --source /root/sr-attribution/results --dest DIR [--log FILE]

Called by backup_results.sh after rsync.  DIR holds:
  results/     the result tree as rsync copied it (small files, no resume state)
  resume/<runs/...>/ckpt/train_state-<step>.pt   the last generations of every resume state
  sealed/<runs/...>/                            every formal endpoint with its receipts and episodes
  manifests/verification-<time>.json, READY.json, sha_cache.json

1. Resume states.  counters.json is rewritten right after every resume state, so it names the
   step of the state beside it; a state newer than its counters is being replaced and waits for
   the next pass.  Each state is copied under its step, hashed on both sides, and the two newest
   generations of a key are kept; the file in results/ is a hard link to the newest, so a restore
   from results/ resumes from the newest generation the backup holds.
2. Sealing.  A job with trained.json has its weight, receipts and episodes copied to sealed/
   once the weight hashes to the digest of its training receipt; sealed files are never replaced.
   Evaluation receipts and episode files join when they are complete.
3. Verification.  Every file under DIR is hashed (remembered by size and modification time) and,
   when the file it was copied from has not changed since, compared with it.  Files whose source
   moved on (live logs, progress) are counted apart; a mismatch is reported, never repaired here.
"""
from __future__ import annotations

import argparse
import collections
import hashlib
import json
import os
import shutil
import time
from pathlib import Path

KEEP = 2
SEALED_FILES = ("config.json", "trained.json", "counters.json", "train_metrics.json",
                "progress.jsonl", "train_episodes.jsonl")


def read_json(path):
    try:
        return json.loads(Path(path).read_text())
    except (OSError, ValueError):
        return None


def sha256_file(path):
    digest = hashlib.sha256()
    try:
        with Path(path).open("rb") as handle:
            for block in iter(lambda: handle.read(1 << 20), b""):
                digest.update(block)
    except OSError:
        return None
    return digest.hexdigest()


class Hashes:
    """SHA-256 of files, remembered while their size and modification time stay the same."""

    def __init__(self, path):
        self.path, self.seen = Path(path), read_json(path) or {}

    def of(self, path):
        path = Path(path)
        try:
            stat = path.stat()
        except OSError:
            return None
        key, stamp = str(path), [stat.st_size, stat.st_mtime_ns]
        held = self.seen.get(key)
        if held is None or held[:2] != stamp:
            held = self.seen[key] = stamp + [sha256_file(path)]
        return held[2]

    def save(self):
        self.path.parent.mkdir(parents=True, exist_ok=True)
        temporary = self.path.with_name(f".{self.path.name}.tmp-{os.getpid()}")
        temporary.write_text(json.dumps(self.seen))
        os.replace(temporary, self.path)


def copy_atomic(source, target):
    """Copy a file through a temporary name in the destination directory."""
    target.parent.mkdir(parents=True, exist_ok=True)
    temporary = target.with_name(f".{target.name}.tmp-{os.getpid()}")
    try:
        with open(source, "rb") as reading, open(temporary, "wb") as writing:
            shutil.copyfileobj(reading, writing, 1 << 20)
            writing.flush()
            os.fsync(writing.fileno())
        shutil.copystat(source, temporary)          # the copy carries the time of its source
        os.replace(temporary, target)
    finally:
        if temporary.exists():
            temporary.unlink()


def link_replace(generation, live):
    """Make ``live`` a hard link of ``generation`` through a temporary name."""
    live.parent.mkdir(parents=True, exist_ok=True)
    temporary = live.with_name(f".{live.name}.tmp-{os.getpid()}")
    if temporary.exists():
        temporary.unlink()
    os.link(generation, temporary)
    os.replace(temporary, live)


def stamp(path):
    try:
        stat = Path(path).stat()
    except OSError:
        return None
    return [stat.st_size, stat.st_mtime_ns]


def resume_states(source, dest, hashes, findings):
    """Copy every resume state under its step, keep the newest generations, link the newest."""
    counts = collections.Counter()
    for state in sorted(source.glob("runs/*/*/*/seed*/ckpt/train_state.pt")):
        job = state.parents[1]
        name = str(job.relative_to(source))
        counters = job / "counters.json"
        step = (read_json(counters) or {}).get("real_transitions")
        before = stamp(state)
        if not isinstance(step, int) or stamp(counters) is None or state.stat().st_mtime > counters.stat().st_mtime + 1:
            findings["state_waited_for_its_counters"].append(name)     # being replaced right now
            continue
        folder = dest / "resume" / job.relative_to(source) / "ckpt"
        target = folder / f"train_state-{step}.pt"
        if not target.is_file():
            try:
                copy_atomic(state, target)
            except OSError as error:
                findings["state_copy_failed"].append(f"{name}: {error}")
                continue
            if stamp(state) != before or hashes.of(target) != hashes.of(state):
                target.unlink()
                findings["state_waited_for_its_counters"].append(name)
                continue
            counts["states_copied"] += 1
        generations = sorted(folder.glob("train_state-*.pt"),
                             key=lambda path: int(path.stem.rsplit("-", 1)[1]))
        for old in generations[:-KEEP]:
            old.unlink()
            counts["generations_dropped"] += 1
        live = dest / "results" / job.relative_to(source) / "ckpt" / "train_state.pt"
        newest = generations[-1]
        if not live.exists() or not newest.samefile(live):
            link_replace(newest, live)
        counts["states_held"] += 1
    for live in sorted((dest / "results").glob("runs/*/*/*/seed*/ckpt/train_state.pt")):
        job = live.parents[1]
        if not (source / job.relative_to(dest / "results") / "ckpt" / "train_state.pt").exists():
            live.unlink()                                                  # the job finished; its generations stay
            counts["links_of_finished_jobs_removed"] += 1
    return counts


def seal(source, dest, hashes, findings):
    """Copy the immutable files of every trained job to sealed/, once, with verified digests."""
    counts = collections.Counter()
    for receipt in sorted(source.glob("runs/*/*/*/seed*/trained.json")):
        job = receipt.parent
        name = str(job.relative_to(source))
        folder = dest / "sealed" / job.relative_to(source)
        weight = job / "ckpt" / "final.pt"
        digest = hashes.of(weight)
        if digest is None or digest != (read_json(receipt) or {}).get("checkpoint_sha256"):
            findings["seal_refused"].append(f"{name}: the weight is not the checkpoint of the training receipt")
            continue
        marker = folder / "SEALED.json"
        if read_json(marker) is None:
            counts["endpoints_sealed"] += 1
        files = [job / item for item in SEALED_FILES] + [weight]
        files += sorted((job / "ckpt" / "snapshots").glob("*.pt"))
        for path in sorted(job.glob("evaluation.*.json")):
            shard = job / f"episodes{path.name[len('evaluation'):-len('.json')]}.parquet"
            if (read_json(path) or {}).get("state") == "DONE" and shard.is_file():
                files += [path, shard]
        held = {}
        for path in files:
            if not path.is_file():
                continue
            relative = str(path.relative_to(job))
            target = folder / relative
            source_digest = hashes.of(path)
            if target.is_file():
                if hashes.of(target) == source_digest:
                    held[relative] = source_digest
                    continue
                findings["seal_conflict"].append(f"{name}/{relative}: the sealed copy differs from the source")
                continue
            try:
                copy_atomic(path, target)
            except OSError as error:
                findings["seal_copy_failed"].append(f"{name}/{relative}: {error}")
                continue
            if hashes.of(target) != source_digest or hashes.of(path) != source_digest:
                findings["seal_copy_failed"].append(f"{name}/{relative}: changed while it was copied")
                continue
            held[relative] = source_digest
            counts["files_sealed"] += 1
        body = dict(job=name, checkpoint_sha256=digest, real_transitions=(read_json(receipt) or {}).get("real_transitions"),
                    files=held, sealed_at=(read_json(marker) or {}).get("sealed_at") or time.strftime("%Y-%m-%dT%H:%M:%S%z"))
        temporary = marker.with_name(f".{marker.name}.tmp-{os.getpid()}")
        temporary.write_text(json.dumps(body, indent=1, sort_keys=True) + "\n")
        os.replace(temporary, marker)
    return counts


def verify(dest, source, hashes):
    """Hash every file of the backup and compare it with its source where that has not moved on."""
    counts = collections.Counter()
    mismatches, moved = [], []
    bytes_held = 0
    for path in sorted(dest.rglob("*")):
        if not path.is_file() or path.parent.name == "manifests" or path.name.startswith("."):
            continue
        relative = path.relative_to(dest)
        digest = hashes.of(path)
        bytes_held += path.stat().st_size
        counts["files"] += 1
        if relative.parts[0] == "resume":
            counts["resume_generations"] += 1
            continue
        origin = None
        if relative.parts[0] == "results":
            origin = source / Path(*relative.parts[1:])
        elif relative.parts[0] == "sealed":
            origin = source / "runs" / Path(*relative.parts[2:])
        elif relative.parts[0] in ("tools", "logs", "invariance"):
            origin = Path(source).parent / relative
        if origin is None or relative.as_posix().endswith("ckpt/train_state.pt"):
            counts["without_a_source_here"] += 1            # code bundle, linked generations
            continue
        if not origin.is_file():
            counts["source_gone"] += 1
            continue
        if stamp(origin) == stamp(path):
            if hashes.of(origin) == digest:
                counts["equal_to_source"] += 1
            else:
                mismatches.append(relative.as_posix())
        else:
            moved.append(relative.as_posix())
    counts["bytes"] = bytes_held
    counts["mismatches"] = len(mismatches)
    return dict(counts, mismatched_files=mismatches[:50], source_moved_on=len(moved))


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--source", required=True)
    parser.add_argument("--dest", required=True)
    parser.add_argument("--log", default=None, help="append one summary line here")
    parser.add_argument("--skip-states", action="store_true")
    args = parser.parse_args()
    source, dest = Path(args.source), Path(args.dest)
    started, findings = time.time(), collections.defaultdict(list)
    hashes = Hashes(dest / "manifests" / "sha_cache.json")
    if not args.skip_states:
        findings["resume"] = dict(resume_states(source, dest, hashes, findings))
    findings["sealed"] = dict(seal(source, dest, hashes, findings))
    checked = verify(dest, source, hashes)
    hashes.save()
    body = dict(checked_at=time.strftime("%Y-%m-%dT%H:%M:%S%z"), seconds=round(time.time() - started, 1),
                resume=findings.pop("resume"), sealed=findings.pop("sealed"), findings=dict(findings))
    name = time.strftime("%Y%m%dT%H%M%S")
    manifests = dest / "manifests"
    manifests.mkdir(exist_ok=True)
    text = json.dumps(dict(body, verification=checked), indent=1, sort_keys=True) + "\n"
    for path in (manifests / f"verification-{name}.json", manifests / "READY.json.tmp"):
        path.write_text(text)
    os.replace(manifests / "READY.json.tmp", manifests / "READY.json")
    line = (f"{time.strftime('%F %T')} verified {checked['files']} files ({checked['bytes'] / 2**30:.1f} GiB): "
            f"{checked.get('equal_to_source', 0)} equal to the source, {checked.get('source_moved_on', 0)} whose source moved on, "
            f"{checked['mismatches']} mismatches; resume {json.dumps(body['resume'])}; sealed {json.dumps(body['sealed'])}; "
            f"findings {json.dumps({k: len(v) for k, v in body['findings'].items()})}; {body['seconds']} s")
    print(line)
    if args.log:
        with open(args.log, "a") as handle:
            handle.write(line + "\n")
    return 1 if checked["mismatches"] or any(k in findings for k in ("seal_refused", "seal_conflict", "seal_copy_failed", "state_copy_failed")) else 0


if __name__ == "__main__":
    raise SystemExit(main())
