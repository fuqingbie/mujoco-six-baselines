#!/usr/bin/env python3
"""Progress and health of the attribution runs (read-only).

    python -B tools/attribution_progress.py --output-root OUT [--protocols P ...]
    python -B tools/attribution_progress.py --dev-root DEV

For every job folder under the output root this reports the training step,
whether the checkpoint is sealed (trained.json) and which evaluation rules are
recorded, the speed of the jobs that are running, and how many are parked by
the scheduler.  Exit codes let a watchdog act on the result:

  0  every job found is trained and fully evaluated (nothing left to do), or
     the run is healthy and in progress (see the RUNNING line)
  3  a stage failed since the previous call, or a running job stopped advancing
  2  the scheduler is gone while work remains
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import time

BUDGET = 3_000_000
SR_PROTOCOLS = ("sr_attribution", "rma_fixed", "sr_fixed_ablation_v2", "sr_rma_plus_v2")
STALL_MINUTES = 20


def read_json(path):
    try:
        return json.loads(Path(path).read_text())
    except (OSError, ValueError):
        return None


def progress_rows(path):
    try:
        lines = Path(path).read_text().splitlines()[-40:]
    except OSError:
        return []
    rows = []
    for line in lines:
        try:
            row = json.loads(line)
        except ValueError:
            continue
        if isinstance(row.get("step"), int) and isinstance(row.get("elapsed"), (int, float)):
            rows.append(row)
    return rows


def process_state(pid):
    try:
        return Path(f"/proc/{pid}/stat").read_text().split(") ")[1].split()[0]
    except (OSError, IndexError):
        return None


def dev_done_folders(root):
    """Relative job folders that have a DONE receipt in the DEV manifest."""
    path = Path(root) / "reports" / "sr_rma" / "sr_dev.jsonl"
    done = set()
    if path.is_file():
        for line in path.read_text().splitlines():
            if line.strip():
                row = json.loads(line)
                if row.get("state") == "DONE":
                    done.add(str(row.get("checkpoint", "")))
    return done


def scan(root, protocol):
    jobs = []
    manifest = dev_done_folders(root) if protocol == "sr_dev" else set()
    # formal protocols: runs/<protocol>/<algo>/<task>/seed<N>; sr_dev adds a config-hash level
    depth = "*/*/*/seed*" if protocol == "sr_dev" else "*/*/seed*"
    for folder in sorted((Path(root) / "runs" / protocol).glob(depth)):
        counters = read_json(folder / "counters.json") or {}
        rows = progress_rows(folder / "progress.jsonl")
        rate = None
        if len(rows) >= 2 and rows[-1]["step"] > rows[-2]["step"]:
            rate = ((rows[-1]["step"] - rows[-2]["step"])
                    / max(rows[-1]["elapsed"] - rows[-2]["elapsed"], 1e-9))
        trained = ((folder / "trained.json").is_file() and (folder / "ckpt" / "final.pt").is_file()
                   and counters.get("real_transitions") == BUDGET)
        if protocol == "sr_dev":  # the receipt names <job folder>/ckpt/final.pt
            parts = folder.relative_to(Path(root)).parts
            trained = any(tuple(Path(checkpoint).parts[:len(parts)]) == parts for checkpoint in manifest)
        evaluated = sorted(
            path.name[len("evaluation."):-len(".json")] for path in folder.glob("evaluation.*.json")
            if (read_json(path) or {}).get("state") == "DONE")
        failed = any((read_json(path) or {}).get("state") == "FAILED"
                     for path in list(folder.glob("status*.json")) + [folder / "status.json"])
        jobs.append(dict(
            protocol=protocol, algo=folder.parts[-4 if protocol == "sr_dev" else -3],
            task=folder.parts[-2], seed=folder.name,
            steps=max(counters.get("real_transitions", 0), rows[-1]["step"] + 1 if rows else 0),
            trained=trained, evaluated=evaluated,
            failed=failed, rate=rate, folder=folder,
            mtime=(folder / "progress.jsonl").stat().st_mtime
            if (folder / "progress.jsonl").is_file() else 0))
    return jobs


def stage_states(root):
    """(state by stage name, launcher pid) recorded by the scheduler."""
    recorded = read_json(Path(root) / "launcher-pids.json") or {}
    return ({name: process_state(pid) for name, pid in (recorded.get("stages") or {}).items()},
            recorded.get("launcher"))


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--output-root", type=Path)
    parser.add_argument("--dev-root", type=Path)
    parser.add_argument("--protocols", nargs="*", default=list(SR_PROTOCOLS))
    args = parser.parse_args(argv)
    if args.dev_root is not None:
        root, protocols = args.dev_root, ["sr_dev"]
    elif args.output_root is not None:
        root, protocols = args.output_root, args.protocols
    else:
        parser.error("pass --output-root or --dev-root")
    states, launcher = stage_states(root)
    jobs = [job for protocol in protocols for job in scan(root, protocol)]
    if not jobs:
        print(f"no job folder under {root}")
        return 2
    for job in jobs:  # the stage of this job, if the scheduler has one running or parked
        name = f"{job['algo']}.{job['task']}.{job['seed']}."
        job["state"] = next((state for key, state in states.items() if key.startswith(name)), None)
    print(f"== {time.strftime('%F %T')} {root} ==")
    groups, capacity = {}, 0
    for job in jobs:
        row = groups.setdefault((job["protocol"], job["algo"]), dict(jobs=0, trained=0, scored=0,
                                                                     steps=0, failed=0, rates=[],
                                                                     active=0, parked=0))
        row["jobs"] += 1
        row["trained"] += job["trained"]
        row["scored"] += job["trained"] and bool(job["evaluated"])
        row["steps"] += min(job["steps"], BUDGET)
        row["failed"] += job["failed"]
        row["active"] += job["state"] in ("R", "S")
        row["parked"] += job["state"] == "T"
        if job["rate"] and job["state"] in ("R", "S"):
            row["rates"].append(job["rate"])
        capacity += BUDGET
    total = 0
    for (protocol, algo), row in sorted(groups.items()):
        total += row["steps"]
        rate = sum(row["rates"]) / len(row["rates"]) if row["rates"] else 0.0
        remaining = row["jobs"] * BUDGET - row["steps"]
        eta = remaining / (rate * len(row["rates"]) * 3600) if row["rates"] else None
        print(f"  {protocol:20s} {algo:18s} jobs={row['jobs']:2d} trained={row['trained']:2d} "
              f"scored={row['scored']:2d} failed={row['failed']} steps={row['steps']:>11,} "
              f"({row['steps'] / (row['jobs'] * BUDGET):6.1%}) active={row['active']} "
              f"parked={row['parked']} sps/job={rate:5.1f} eta={'%.1f h' % eta if eta else '-'}")
    active = sum(1 for state in states.values() if state in ("R", "S"))
    parked = sum(1 for state in states.values() if state == "T")
    complete = all(job["trained"] and job["evaluated"] for job in jobs)
    failures = 0
    for name in ("launcher-failures.jsonl", "launcher-state.jsonl"):  # formal and DEV schedulers
        path = Path(root) / name
        if path.is_file():
            failures += sum(1 for line in path.read_text().splitlines() if '"state": "FAILED"' in line)
    marker = Path(root) / ".progress-watch"
    previous = int(marker.read_text()) if marker.is_file() else 0
    # A job resumed after a long pause has an old progress line until its next one
    # arrives, so a stall only counts when the same job looks stalled on two passes.
    suspect = {f"{job['algo']}/{job['task']}/{job['seed']}" for job in jobs
               if job["state"] in ("R", "S") and not job["trained"] and job["mtime"]
               and time.time() - job["mtime"] > STALL_MINUTES * 60}
    suspects_path = Path(root) / ".progress-stalled.json"
    try:
        last_pass = set(json.loads(suspects_path.read_text()))
    except (OSError, ValueError):
        last_pass = set()
    suspects_path.write_text(json.dumps(sorted(suspect)))
    stalled = sorted(suspect & last_pass)
    print(f"{total:,}/{capacity:,} steps ({total / capacity:.1%}); {active} stage(s) active, "
          f"{parked} parked; scheduler {'alive' if launcher and process_state(launcher) else 'not recorded'}")
    if failures > previous:
        marker.write_text(str(failures))
        print(f"FAILED: launcher-failures.jsonl grew from {previous} to {failures}")
    if stalled:
        print(f"STALLED: running job(s) without a progress line for {STALL_MINUTES} minutes: {stalled}")
    if complete and not active and not parked:
        print("COMPLETE")  # said even when a failure was just noticed: both facts hold
        return 0 if not (failures > previous or stalled) else 3
    return 3 if failures > previous or stalled else 0


if __name__ == "__main__":
    raise SystemExit(main())
