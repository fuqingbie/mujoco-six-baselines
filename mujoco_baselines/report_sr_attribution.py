"""Attribution study report (task 02): the frozen Full recipe against its one-change arms.

    python -B -m mujoco_baselines.report_sr_attribution --root OUT --full-root FULL \\
        --ablation-root ABL --rma-plus-root RMAP --no-beta-root NOBETA \\
        --rma-episodes-root RMA_EP --analysis-root ANA --out DIR

Writes DIR/attribution_tables.md, DIR/attribution_verdict.json (every table with its
per-seed values and the list of gaps) and DIR/attribution_gate.json (the G-P0 gate).

Reads, all read-only:
  formal evaluations   <root>/runs/<protocol>/<algo>/<task>/seed<N>/ with the protocol's
                       manifest and freeze receipt under <root>/reports/sr_rma/
  original RMA         <rma-episodes-root>/shared/rma/<task>/episodes.parquet (no receipts)
  supplementary        <analysis-root>/analysis_manifest.jsonl and z_decode_manifest.jsonl
  archived verdict     --archived-verdict: an attribution_verdict.json of an earlier run.  The
                       evaluations it holds per seed (those of a result root that no longer
                       exists) stand in for episodes that cannot be read, under the source
                       `archived:verdict-<date>`; an evaluation of a live root always wins.
                       Its seed-averaged tables (external grids, learning curves, decodability,
                       compute) are carried over for the arms it alone evaluated and merged
                       by seed count with the arms that have seeds on both sides.
  recipe               configs/sr_rma/attribution_v1.json (contrasts C1-C9 and the gate rule)

Conventions (mujoco_baselines/stats_attr.py): the primary metric is `full`, the mean over
grid cells of the per-cell mean return, one value per training seed; `ood`, `nominal`,
`worst10` and `termination_rate` are reported alongside.  Two independently trained arms are
compared with Welch's test; two evaluation rules of the same checkpoint with the paired test
over the training seeds.  From three seeds on a mean carries a 95% t interval; below five
seeds no percentile interval is printed and the per-seed values are shown instead.  Holm's
adjustment runs over every (task x contrast) pair of a table.

Missing data is a gap ("-" in the tables, listed in the verdict JSON); inconsistent data
(a receipt whose checkpoint digest disagrees with its training receipt, duplicate episodes,
non-finite returns, a manifest row whose files are missing) raises.  A row recomputed from
the archived per-seed values over exactly the seeds of the archived verdict must equal
that row; anything else raises.
"""
from __future__ import annotations

import argparse
from dataclasses import dataclass, field
from datetime import datetime, timezone
import json
import math
from pathlib import Path
import re
import sys

import numpy as np
import pandas as pd
from scipy import stats

from . import config as CF
from . import grids
from . import stats_attr as S
from .constants import BUDGET_SHARED, EVAL_RESET_SEEDS, TASKS
from .report_sr import json_lines, validate_episodes
from .run import sr

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "tools") not in sys.path:  # loading helpers and table constants of the phase-A report
    sys.path.append(str(ROOT / "tools"))
import phase_a_report as PA  # noqa: E402

PRIMARY = "full"
TABLE_METRICS = ("full", "ood", "nominal", "worst10", "termination_rate")
DEPLOYMENT, INTERVENTIONS, EXTERNAL = PA.DEPLOYMENT, PA.INTERVENTIONS, PA.EXTERNAL
MISSING = PA.MISSING
REPORTS = Path("reports") / "sr_rma"
SHA256 = re.compile(r"[0-9a-f]{64}").fullmatch
COMMIT = re.compile(r"[0-9a-f]{40}").fullmatch
DEFAULTS = dict(
    root=Path("/root/sr-attribution/results"), full_root=Path("/root/mjbexp-sr-rma-fixed-results"),
    ablation_root=Path("/root/mjbexp-sr-rma-ablation-results"),
    rma_plus_root=Path("/root/rma-plus-h20/results"),
    no_beta_root=Path("/root/sr-rma-no-beta-h20/results"),
    rma_episodes_root=Path("/root/sr-rma-fast-handoff/original-rma-episodes"),
    analysis_root=Path("/root/sr-attribution/analysis"), out=Path("/root/sr-attribution/report"))
RMA_SEEDS = (0, 1, 2, 3, 4)
GATE_ARMS = ("sr_full", "attr_plain_pert", "rma_fixed", "rma_fixed_pert")  # the P0 arms and the repaired RMA
REFERENCE = "sr_full"      # the arm whose checkpoint the same-checkpoint contrasts (C8) evaluate
REFNAMES = {"Full": "sr_full", "original RMA": "rma"}   # names of the recipe text that are not algo names
MAIN_TABLE = ("rma", "rma_fixed", "rma_fixed_pert", "attr_plain", "attr_plain_pert", "attr_nopert",
              "sr_full", sr.NO_BETA_ALGO, "sr_full_nodyn", "sr_full_noprobe", sr.RMA_PLUS_ALGO)
FACTORIAL = ("sr_full", sr.NO_BETA_ALGO, "attr_nopert", "attr_nopert_nobeta", "attr_nohist",
             "attr_plain_pert", "attr_plain_beta", "attr_plain")
SUPERVISION = ("sr_full", "sr_full_nodyn", "sr_full_noprobe", sr.RMA_PLUS_ALGO, "attr_labelenc",
               "attr_nopriv")
ABLATION_OVERRIDES = {"sr_full_nodyn": dict(detach_pred_grad=True), "sr_full_noprobe": dict(lambda_probe=0)}
RECIPE_FACTS = ("Recipe facts: SR arms use batch 256 with one critic update, one actor update and one "
                "encoder update per environment step; the original RMA baseline used batch 32.")


# --------------------------------------------------------------------------- #
# the inputs                                                                   #
# --------------------------------------------------------------------------- #
@dataclass(frozen=True)
class Grid:
    """The test grid: the conditions of every task (nominal last) and the reset seeds of a cell."""
    conditions: dict
    reset_seeds: tuple

    @classmethod
    def locked(cls):
        return cls({task: grids.grid(task, with_nominal=True) for task in TASKS},
                   tuple(EVAL_RESET_SEEDS))

    def cells(self, task):
        return len(self.conditions[task]) - 1

    def episodes(self, task):
        return len(self.conditions[task]) * len(self.reset_seeds)


@dataclass(frozen=True)
class Arm:
    algo: str
    label: str
    sources: tuple            # (root key, protocol) pairs; empty for the original RMA
    family: str = "sr"        # "sr" checkpoints expose a history representation z, "rma" ones do not

    @property
    def primary_mode(self):
        return sr.RECIPE_SPECS[self.sources[0][1]]["modes"][self.algo] if self.sources else "primary"

    def modes(self, protocol):
        """(primary rule, *supplementary rules) the committed recipe of the protocol declares."""
        spec = sr.RECIPE_SPECS[protocol]
        extra = spec.get("supplementary", {}).get(self.algo)
        return (spec["modes"][self.algo], *((extra,) if extra and extra != spec["modes"][self.algo] else ()))

    def seeds(self, protocol):
        if self.algo == sr.ATTRIBUTION_DEVICE_CONTROL[0]:
            return tuple(sr.ATTRIBUTION_DEVICE_CONTROL[1])
        return tuple(sr.RECIPE_SPECS[protocol]["seeds"])

    def analysis_modes(self):
        """Supplementary evaluations expected for every archived checkpoint of the arm."""
        return () if self.family != "sr" else INTERVENTIONS + EXTERNAL


def registry():
    attribution, fixed, no_beta, plus = (sr.ATTRIBUTION_PROTOCOL, sr.FIXED_PROTOCOL, sr.NO_BETA_PROTOCOL,
                                         sr.RMA_PLUS_PROTOCOL)
    rma = tuple(Arm(algo, algo, (("root", sr.RMA_FIXED_PROTOCOL),), family="rma")
                for algo in sr.RMA_FIXED_ALGOS)
    arm = lambda algo: Arm(algo, algo, (("root", attribution),))  # noqa: E731
    merged = (("ablation_root", sr.ABLATION_PROTOCOL), ("root", sr.ABLATION_V2_PROTOCOL))
    return (
        Arm("rma", "original RMA", (), family="rma"), *rma,
        arm("attr_plain"), arm("attr_plain_pert"), arm("attr_nopert"),
        Arm("sr_full", "Full", (("full_root", fixed),)),
        Arm(sr.NO_BETA_ALGO, "no-beta", (("no_beta_root", no_beta),)),
        Arm("sr_full_nodyn", "nodyn", merged), Arm("sr_full_noprobe", "noprobe", merged),
        Arm(sr.RMA_PLUS_ALGO, "RMA+", (("rma_plus_root", plus), ("root", sr.RMA_PLUS_V2_PROTOCOL))),
        arm("attr_nopert_nobeta"), arm("attr_plain_beta"), arm("attr_nohist"), arm("attr_labelenc"),
        arm("attr_nopriv"), arm("attr_full_cpu"))


ARMS = registry()
ARM_OF = {arm.algo: arm for arm in ARMS}


@dataclass
class Store:
    """Everything the report needs, in memory."""
    evaluations: dict = field(default_factory=dict)   # (algo, task, mode) -> {seed: {metrics, checkpoint_sha256, source}}
    receipts: dict = field(default_factory=dict)      # (algo, task, seed, mode) -> analysis receipt
    external: dict = field(default_factory=dict)      # (algo, task, family) -> {seed: {level: mean}}
    decode: dict = field(default_factory=dict)        # (algo, task, seed) -> decodability row
    curves: dict = field(default_factory=dict)        # (algo, task) -> {(seed, step): point}
    jobs: dict = field(default_factory=dict)          # (algo, task, seed) -> {root, protocol, path}
    provenance: dict = field(default_factory=dict)    # (root, protocol) -> {commits, config_hashes: {algo: set}}
    gaps: list = field(default_factory=list)
    notes: list = field(default_factory=list)
    archived: dict = field(default_factory=dict)      # what only the archived verdict holds:
    # generated_at, external {(algo, task, family): row}, curves {(algo, task, step): row},
    # decodability {(algo, task): row}, compute {(algo, task): row}, decoded {(algo, task, seed)}

    def evaluation(self, algo, task, mode):
        return self.evaluations.get((algo, task, mode), {})

    def add(self, algo, task, mode, seed, metrics, digest, source):
        known = self.evaluation(algo, task, mode)
        if seed in known:
            raise ValueError(f"duplicate evaluation of {algo}/{task}/seed{seed} under {mode}: "
                             f"{known[seed]['source']} and {source}")
        self.evaluations.setdefault((algo, task, mode), {})[seed] = dict(
            metrics=metrics, checkpoint_sha256=digest, source=source)

    def gap(self, kind, algo, task, mode, seed, **details):
        self.gaps.append(dict(kind=kind, algo=algo, task=task, mode=mode, seed=seed, **details))

    def note(self, scope, text):
        self.notes.append(dict(scope=scope, text=text))

    def rule(self, algo, task, seed):
        """The arm's own evaluation rule of an archived checkpoint, or None."""
        arm = ARM_OF.get(algo)
        if arm is not None and seed in self.evaluation(algo, task, arm.primary_mode):
            return arm.primary_mode
        return None


def read_required(path):
    if not path.is_file():
        raise ValueError(f"{path}: file of a formal receipt is missing")
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except ValueError as exc:
        raise ValueError(f"{path}: unreadable JSON ({exc})") from exc


# --------------------------------------------------------------------------- #
# formal arms: receipt chain, episodes, gaps                                   #
# --------------------------------------------------------------------------- #
def unfinished(job, mode):
    """Why an evaluation is not usable yet, or None when it is DONE without a manifest row."""
    done = job / f"evaluation.{mode}.json"
    if done.is_file():
        state = read_required(done).get("state")
        return None if state == "DONE" else f"evaluation state {state}"
    if (job / "trained.json").is_file():
        return "trained, evaluation not finished"
    for status in (job / f"status.{mode}.json", job / "status.json"):
        if status.is_file():
            return f"job state {read_required(status).get('state')}"
    if not job.is_dir():
        return "no job folder"
    return "job folder without status"


def formal_episodes(root, protocol, algo, task, seed, mode, row, grid):
    """The episode shard of one formal receipt, after checking the whole chain of the receipt."""
    job = Path("runs") / protocol / algo / task / f"seed{seed}"
    expected = dict(
        protocol=protocol, algo=algo, task=task, train_seed=seed, eval_mode=mode, state="DONE",
        eval_grid="test", real_transitions=BUDGET_SHARED, n_eval_episodes=grid.episodes(task),
        episodes_file=str(job / f"episodes.{mode}.parquet"), checkpoint=str(job / "ckpt/final.pt"))
    where = f"{root}: receipt {protocol}/{algo}/{task}/seed{seed}/{mode}"
    for name, value in expected.items():
        if row.get(name) != value:
            raise ValueError(f"{where} has {name}={row.get(name)!r}, expected {value!r}")
    for name, pattern in (("checkpoint_sha256", SHA256), ("config_hash", SHA256), ("commit", COMMIT)):
        if not isinstance(row.get(name), str) or not pattern(row[name]):
            raise ValueError(f"{where} has an invalid {name}")
    if not row.get("started_at") or not row.get("finished_at"):
        raise ValueError(f"{where} lacks its evaluation timestamps")
    trained = read_required(root / job / "trained.json")
    for name in ("protocol", "algo", "task", "train_seed", "commit", "config_hash",
                 "real_transitions", "checkpoint_sha256"):
        if trained.get(name) != row[name]:
            raise ValueError(f"{where}: trained.json has {name}={trained.get(name)!r}, "
                             f"the evaluation receipt {row[name]!r}")
    done = read_required(root / job / f"evaluation.{mode}.json")
    if (done.get("state") != "DONE" or done.get("eval_mode") != mode
            or done.get("checkpoint_sha256") != row["checkpoint_sha256"]
            or done.get("n_eval_episodes") != expected["n_eval_episodes"]):
        raise ValueError(f"{where}: evaluation.{mode}.json is not the same finished evaluation")
    path = root / row["episodes_file"]
    if not path.is_file():
        raise ValueError(f"{path}: the episode file of a DONE receipt is missing")
    frame = pd.read_parquet(path)
    PA.check_frame(frame, path, algo, task, mode, protocol, (seed,))
    for name in ("checkpoint_sha256", "config_hash", "checkpoint"):
        if name not in frame or frame[name].isna().any() or not frame[name].eq(row[name]).all():
            raise ValueError(f"{path}: episode {name} differs from the receipt")
    reason = validate_episodes(frame, grid.conditions[task], train_seeds=(seed,), reset_seeds=grid.reset_seeds)
    if reason is not None:
        raise ValueError(f"{path}: {reason}")
    return frame


def load_source(store, root_key, root, arm, protocol, grid):
    """One (root, protocol) of a formal arm: every receipt of its manifest, and a gap per missing seed."""
    spec = sr.RECIPE_SPECS[protocol]
    primary, *extra = arm.modes(protocol)
    seeds, algo = arm.seeds(protocol), arm.algo
    manifest = root / REPORTS / f"{spec['manifest']}.jsonl"
    rows = {}
    for row in json_lines(manifest):
        if row.get("algo") != algo:
            continue
        key = (row.get("task"), row.get("train_seed"), row.get("eval_mode"))
        if (row.get("protocol") != protocol or key[0] not in TASKS or key[2] not in (primary, *extra)
                or type(key[1]) is not int or key[1] not in seeds):
            raise ValueError(f"{manifest}: unexpected {protocol} receipt {key}")
        if key in rows:
            raise ValueError(f"{manifest}: duplicate receipt {key}")
        rows[key] = row
    provenance = store.provenance.setdefault(
        (str(root), protocol), dict(commits=set(), config_hashes={}))
    for row in rows.values():
        provenance["commits"].add(row.get("commit"))
        provenance["config_hashes"].setdefault(algo, set()).add(row.get("config_hash"))
    freeze = root / REPORTS / spec["freeze"]
    if rows and freeze.is_file():
        metadata = read_required(freeze)
        if (metadata.get("protocol") != protocol or metadata.get("tag") != spec["tag"]
                or metadata.get("commit") not in provenance["commits"]):
            raise ValueError(f"{freeze}: the freeze receipt does not match the {protocol} receipts")
    for task in TASKS:
        for seed in seeds:
            job = root / "runs" / protocol / algo / task / f"seed{seed}"
            if (job / "config.json").is_file():
                store.jobs.setdefault((algo, task, seed), dict(root=root_key, protocol=protocol, path=job))
            for mode in (primary, *extra):
                row = rows.get((task, seed, mode))
                if row is None:
                    reason = unfinished(job, mode)
                    if reason is None:
                        raise ValueError(f"{job}: evaluation.{mode}.json is DONE but the "
                                         f"{protocol} manifest has no row for it")
                    store.gap("formal" if mode == primary else "supplementary", algo, task, mode, seed,
                              root=root_key, protocol=protocol, reason=reason)
                    continue
                frame = formal_episodes(root, protocol, algo, task, seed, mode, row, grid)
                store.add(algo, task, mode, seed, PA.seed_values(frame, mode)[seed],
                          row["checkpoint_sha256"], f"archived:{root_key}")


def load_original_rma(store, root, grid):
    """The original RMA baseline: one file per task, five seeds, the full grid, no receipts."""
    for task in TASKS:
        path = root / "shared" / "rma" / task / "episodes.parquet"
        if not path.is_file():
            for seed in RMA_SEEDS:
                store.gap("archived", "rma", task, "primary", seed, root=str(root), reason="no episode file")
            continue
        frame = pd.read_parquet(path)
        PA.check_frame(frame, path, "rma", task, None, "shared", RMA_SEEDS)
        reason = validate_episodes(frame, grid.conditions[task], train_seeds=RMA_SEEDS,
                                   reset_seeds=grid.reset_seeds)
        if reason is not None:
            raise ValueError(f"{path}: the original RMA baseline is not five seeds on the full grid: {reason}")
        for seed, metrics in PA.seed_values(frame, "primary").items():
            checkpoint = frame.loc[frame["train_seed"].eq(seed), "checkpoint"].iloc[0]
            store.add("rma", task, "primary", seed, metrics, str(checkpoint), f"archived:{path.name}")


def check_provenance(store):
    for (root, protocol), item in store.provenance.items():
        if len(item["commits"]) > 1:
            raise ValueError(f"{root}: {protocol} receipts come from more than one commit: "
                             f"{sorted(item['commits'])}")
        for algo, hashes in item["config_hashes"].items():
            if len(hashes) > 1:
                raise ValueError(f"{root}: {protocol}/{algo} receipts carry more than one config hash")
    by_arm = {}
    for (root, protocol), item in store.provenance.items():
        for algo, hashes in item["config_hashes"].items():
            by_arm.setdefault(algo, set()).update(hashes)
    for algo, hashes in sorted(by_arm.items()):
        if len(hashes) > 1:
            store.note("archived", f"{algo}: its seeds come from jobs with different config hashes "
                       f"{sorted(hashes)}; they are merged into one arm all the same")


# --------------------------------------------------------------------------- #
# supplementary evaluations                                                    #
# --------------------------------------------------------------------------- #
def load_analysis(store, root, grid):
    rows = PA.read_jsonl(root / "analysis_manifest.jsonl", store)
    if rows is None:
        store.note("analysis", f"{root / 'analysis_manifest.jsonl'} is absent: no supplementary evaluations")
        rows = []
    latest = {}
    for row in rows:
        if row.get("state") != "DONE":
            store.note("analysis", f"analysis receipt {row.get('algo')} {row.get('task')} "
                       f"seed{row.get('train_seed')} {row.get('eval_mode')}: state {row.get('state')}")
            continue
        try:
            key = (row["algo"], row["task"], int(row["train_seed"]), row["eval_mode"])
        except (KeyError, TypeError, ValueError) as exc:
            raise ValueError(f"{root / 'analysis_manifest.jsonl'}: unreadable receipt key ({exc})") from exc
        if key[0] not in ARM_OF:
            store.note("analysis", f"analysis receipt {key}: {key[0]} is not an arm of this report")
            continue
        previous = latest.get(key)
        if previous is not None and previous.get("checkpoint_sha256") != row.get("checkpoint_sha256"):
            raise ValueError(f"analysis manifest has conflicting receipts for {key}")
        if previous is None or str(row.get("finished_at", "")) > str(previous.get("finished_at", "")):
            latest[key] = row
    for key in sorted(latest):
        algo, task, seed, mode = key
        row = latest[key]
        if not row.get("episodes_file"):
            raise ValueError(f"analysis receipt {key} names no episode file")
        path = root / str(row["episodes_file"])
        if not path.is_file():
            raise ValueError(f"{path}: the episode file of analysis receipt {key} is missing")
        frame = pd.read_parquet(path)
        PA.check_frame(frame, path, algo, task, mode, None, (seed,))
        for name in ("checkpoint_sha256", "config_hash"):
            if name in frame and (frame[name].isna().any() or not frame[name].eq(row.get(name)).all()):
                raise ValueError(f"{path}: episode {name} differs from the receipt")
        if row.get("n_eval_episodes") is not None and row["n_eval_episodes"] != len(frame):
            raise ValueError(f"{path}: {len(frame)} episodes, the receipt claims {row['n_eval_episodes']}")
        kind = row.get("analysis_kind") or ("external_grid" if mode in EXTERNAL else
                                           "representation_intervention" if mode in INTERVENTIONS else
                                           "deployment")
        if kind == "learning_curve":  # a snapshot scored on every third cell: no full-grid validation
            step = row.get("step")
            if isinstance(step, bool) or not isinstance(step, int) or mode != f"lc{step}":
                raise ValueError(f"{path}: learning-curve receipt {key} carries no matching step")
            sealed = store.evaluation(algo, task, ARM_OF[algo].primary_mode).get(seed)
            if sealed is not None and sealed["checkpoint_sha256"] != row["checkpoint_sha256"]:
                raise ValueError(f"{path}: snapshot of another checkpoint than the archived evaluation")
            cells = frame[~frame["is_nominal"]]
            nominal = frame.loc[frame["is_nominal"], "return"] if frame["is_nominal"].any() else None
            store.curves.setdefault((algo, task), {})[(seed, step)] = dict(
                mean=float(cells.groupby("condition_id")["return"].mean().mean()),
                nominal=float(nominal.mean()) if nominal is not None and len(nominal) else None,
                cells=int(cells["condition_id"].nunique()))
            store.receipts[key] = row
            continue
        if kind == "external_grid":
            if mode not in EXTERNAL:
                raise ValueError(f"{path}: external grid recorded under {mode}")
            store.external.setdefault((algo, task, mode), {})[seed] = PA.level_means(frame, PA.LEVELS[mode])
            store.receipts[key] = row
            continue
        reason = validate_episodes(frame, grid.conditions[task], train_seeds=(seed,), reset_seeds=grid.reset_seeds)
        if reason is not None:
            raise ValueError(f"{path}: {reason}")
        store.receipts[key] = row
        if mode not in DEPLOYMENT and mode not in INTERVENTIONS:
            store.note("analysis", f"analysis receipt {key}: {kind} under an unknown rule, tabulated as is")
        archived = store.evaluation(algo, task, mode).get(seed)
        if archived is not None and archived["checkpoint_sha256"] != row["checkpoint_sha256"]:
            raise ValueError(f"{path}: evaluates another checkpoint than the archived {mode} evaluation")
        if archived is None:
            store.add(algo, task, mode, seed, PA.seed_values(frame, mode)[seed],
                      row["checkpoint_sha256"], f"analysis:{row['episodes_file']}")
    identities = {}
    for (algo, task, seed, mode), row in store.receipts.items():
        identities.setdefault((algo, mode), set()).add(json.dumps(row.get("code"), sort_keys=True))
    for (algo, mode), codes in sorted(identities.items()):
        if len(codes) > 1:
            store.note("analysis", f"{algo} {mode}: receipts were produced by {len(codes)} different code identities")
    load_decode(store, root)


def load_decode(store, root):
    rows = {}
    manifest = PA.read_jsonl(root / "z_decode_manifest.jsonl", store)
    if manifest is None:
        store.note("analysis", f"{root / 'z_decode_manifest.jsonl'} is absent")
    for row in manifest or ():
        try:
            key = (row["algo"], row["task"], int(row["train_seed"]))
        except (KeyError, TypeError, ValueError) as exc:
            raise ValueError(f"{root / 'z_decode_manifest.jsonl'}: unreadable row ({exc})") from exc
        if key in rows and rows[key].get("checkpoint_sha256") != row.get("checkpoint_sha256"):
            raise ValueError(f"z_decode_manifest.jsonl: conflicting rows for {key}")
        rows[key] = row
    for path in sorted(root.glob("*/*/seed*/z_decode.json")):  # written before the manifest
        algo, task, folder = path.parts[-4], path.parts[-3], path.parts[-2]
        if not folder.startswith("seed") or not folder[4:].isdigit():
            continue
        if (algo, task, int(folder[4:])) in rows:
            continue
        try:
            rows[(algo, task, int(folder[4:]))] = read_required(path)
        except ValueError as exc:
            store.note("analysis", f"{path}: unreadable ({exc})")
    for key, row in rows.items():
        if row.get("state") not in (None, "DONE"):
            store.note("analysis", f"z-decode row {key}: state {row.get('state')}")
        if key[0] in ARM_OF:
            archived = store.evaluation(key[0], key[1], ARM_OF[key[0]].primary_mode).get(key[2])
            if archived is not None and row.get("checkpoint_sha256") != archived["checkpoint_sha256"]:
                raise ValueError(f"z-decode row {key} describes another checkpoint than the archived evaluation")
    store.decode = rows


def curve_table(store):
    """Seed-averaged return of the inference-only snapshots, per arm, task and training step.

    The points of this container come from its analysis manifest.  The archived verdict keeps
    only the seed averages of its own, for the seeds it still holds; where both exist for a
    step they are merged by seed count.
    """
    rows = {}
    for (algo, task), points in sorted(store.curves.items()):
        for step in sorted({position[1] for position in points}):
            chosen = [point for (seed, at), point in points.items() if at == step]
            nominal = [point["nominal"] for point in chosen if point["nominal"] is not None]
            rows[(algo, task, step)] = dict(
                algo=algo, task=task, step=step, n=len(chosen),
                mean=sum(point["mean"] for point in chosen) / len(chosen),
                nominal=sum(nominal) / len(nominal) if nominal else None,
                cells=sorted({point["cells"] for point in chosen}))
    for (algo, task, step), old in sorted(store.archived.get("curves", {}).items()):
        if not archived_seeds(store, algo, task):
            continue  # the snapshots of these seeds are scored on this container
        live = rows.get((algo, task, step))
        if live is None:
            rows[(algo, task, step)] = dict(old, archived=True)
        else:
            rows[(algo, task, step)] = dict(
                live, n=old["n"] + live["n"],
                mean=merge_mean(live["mean"], live["n"], old["mean"], old["n"]),
                nominal=merge_mean(live["nominal"], live["n"], old["nominal"], old["n"]),
                cells=sorted(set(old["cells"]) | set(live["cells"])), archived_seeds=old["n"])
    return [rows[key] for key in sorted(rows)]


def expected_analysis(store):
    """The supplementary evaluations every archived SR checkpoint should have."""
    decoded = store.archived.get("decoded", set())
    listed = {(gap["kind"], gap["algo"], gap["task"], gap["mode"], gap["seed"]) for gap in store.gaps}

    def lack(kind, algo, task, mode, seed):
        if (kind, algo, task, mode, seed) not in listed:
            listed.add((kind, algo, task, mode, seed))
            store.gap(kind, algo, task, mode, seed)

    for arm in ARMS:
        for task in TASKS:
            for seed in sorted(store.evaluation(arm.algo, task, arm.primary_mode)):
                for mode in arm.analysis_modes():
                    if (arm.algo, task, seed, mode) not in store.receipts:
                        lack("analysis", arm.algo, task, mode, seed)
                if arm.family == "sr" and (arm.algo, task, seed) not in store.decode \
                        and (arm.algo, task, seed) not in decoded:
                    lack("decodability", arm.algo, task, "z_decode", seed)


# --------------------------------------------------------------------------- #
# the archived verdict: evaluations whose episodes no longer exist             #
# --------------------------------------------------------------------------- #
def archived_values(verdict):
    """{(algo, task, mode): {seed: {metric: value}}}: every per-seed value of an archived verdict.

    The verdict of an earlier run keeps the per-seed values in its tables: T1, the members
    and the contrast rows of T2-T4, the summaries of T3 and T4, and C1-C9.  A value that two
    tables hold must agree, which checks the archive against itself.
    """
    values = {}

    def put(algo, task, mode, seeds, vals, metric, where):
        for seed, value in zip(seeds, vals):
            if value is None:
                continue
            known = values.setdefault((algo, task, mode), {}).setdefault(seed, {})
            if metric in known and known[metric] != value:
                raise ValueError(f"the archived verdict disagrees with itself on {algo}/{task}/{mode}"
                                 f"/seed{seed} {metric}: {known[metric]} and {value} ({where})")
            known[metric] = value

    def sides(row, left, right, task, where):
        for algo, mode, seeds, vals in ((left[0], left[1], row["left_seeds"], row["left_values"]),
                                        (right[0], right[1], row["right_seeds"], row["right_values"])):
            put(algo, task, mode, seeds, vals, "full", where)
        for metric, effect in (row.get("secondary") or {}).items():
            put(left[0], task, left[1], effect["left_seeds"], effect["left_values"], metric, where)
            put(right[0], task, right[1], effect["right_seeds"], effect["right_values"], metric, where)

    def rule(algo):
        return ARM_OF[algo].primary_mode

    for row in verdict["t1"]:
        for metric, stat in row["metrics"].items():
            put(row["algo"], row["task"], row["mode"], stat["seeds"], stat["values"], metric, "T1")
    for name in ("factorial", "supervision"):
        group = verdict["t2"][name]
        for member in group["members"]:
            put(member["algo"], member["task"], member["mode"], member["seeds"], member["values"],
                "full", f"T2 {name}")
        for row in group["rows"]:
            sides(row, (row["algo"], rule(row["algo"])), (REFERENCE, rule(REFERENCE)), row["task"],
                  f"T2 {name}")
    for group in verdict["t3"]["groups"]:
        for mode, stat in group["summaries"].items():
            put(group["algo"], group["task"], mode, stat["seeds"], stat["values"], "full", "T3")
    for row in verdict["t3"]["rows"]:
        left, right = row["contrast"].split(" − ")
        sides(row, (row["algo"], left), (row["algo"], right), row["task"], "T3")
    for group in verdict["t4"]["groups"]:
        for mode, stat in group["summaries"].items():
            put(group["algo"], group["task"], rule(group["algo"]) if mode == "normal" else mode,
                stat["seeds"], stat["values"], "full", "T4")
    for row in verdict["t4"]["rows"]:
        left, right = (rule(row["algo"]) if name == "normal" else name
                       for name in row["contrast"].split(" − "))
        sides(row, (row["algo"], left), (row["algo"], right), row["task"], "T4")
    for row in verdict["contrasts"]:
        sides(row, (row["left_algo"], row["left_mode"]), (row["right_algo"], row["right_mode"]),
              row["task"], row["id"])
    return values


def load_verdict(store, path):
    """An archived verdict stands in for the evaluations whose result root no longer exists.

    Every per-seed evaluation it holds and the live roots do not enters the store without a
    checkpoint digest; an evaluation read from a live root always wins.  Its supplementary
    evaluations survive only as seed averages (external grids, learning curves, decodability,
    compute): those are kept apart in `store.archived` and merged by the table builders.
    """
    verdict = read_required(Path(path))
    absent = [name for name in ("generated_at", "t1", "t2", "t3", "t4", "t5", "t6", "t7", "contrasts")
              if name not in verdict]
    absent += [f"t4.{name}" for name in ("rows", "groups", "between_cell_variance", "decodability")
               if name not in (verdict.get("t4") or {})]
    if absent:
        raise ValueError(f"{path}: not an attribution verdict ({', '.join(absent)} is absent)")
    date = str(verdict["generated_at"])[:10]
    source = f"archived:verdict-{date}"
    store.archived.update(generated_at=verdict["generated_at"], path=str(Path(path)))
    filled = 0
    for (algo, task, mode), seeds in sorted(archived_values(verdict).items()):
        for seed, metrics in sorted(seeds.items()):
            if seed not in store.evaluation(algo, task, mode):
                lacking = [metric for metric in S.METRICS if metrics.get(metric) is None]
                if lacking:
                    store.note("archived", f"{algo} {task} {mode} seed{seed}: the archived verdict "
                               f"keeps no {', '.join(lacking)}")
                store.add(algo, task, mode, seed, dict(metrics), None, source)
                filled += 1
    # the supplementary evaluations of the archive belong to checkpoints of seeds whose
    # primary evaluation it supplies; a seed evaluated on this container has another checkpoint
    from_archive = {(algo, task, seed) for algo in ARM_OF for task in TASKS
                    for seed in archived_seeds(store, algo, task)}
    # a gap recorded by a live root whose evaluation the archived verdict holds is no gap
    store.gaps = [gap for gap in store.gaps
                  if gap["kind"] not in ("formal", "archived", "supplementary")
                  or gap["seed"] not in store.evaluation(gap["algo"], gap["task"], gap["mode"])]
    archived = store.archived
    for group in verdict["t4"]["groups"]:  # the interventions of an archived checkpoint
        for mode, stat in group["summaries"].items():
            if mode != "normal":
                for seed in stat["seeds"]:
                    if (group["algo"], group["task"], seed) in from_archive:
                        store.receipts.setdefault((group["algo"], group["task"], seed, mode), dict(
                            archived=True, checkpoint_sha256=None, base_mode=ARM_OF[group["algo"]].primary_mode))
    for entry in verdict["t4"]["between_cell_variance"]:
        for seed, value in zip(entry["seeds"], entry["values"]):
            if (entry["algo"], entry["task"], seed) not in from_archive:
                continue
            for mode in INTERVENTIONS:
                receipt = store.receipts.get((entry["algo"], entry["task"], seed, mode))
                if receipt is not None and receipt.get("archived"):
                    receipt["z"] = dict(between_cell_variance=value, fallback_cells=0)
    for row in verdict["t6"]:  # an external grid of an archived checkpoint
        for seed in row["seeds"]:
            if (row["algo"], row["task"], seed) in from_archive:
                store.receipts.setdefault((row["algo"], row["task"], seed, row["family"]), dict(archived=True))
    archived["external"] = {(row["algo"], row["task"], row["family"]): row for row in verdict["t6"]}
    archived["curves"] = {(row["algo"], row["task"], row["step"]): row for row in verdict["t7"]}
    archived["decodability"] = {(row["algo"], row["task"]): row for row in verdict["t4"]["decodability"]}
    archived["decoded"] = {(row["algo"], row["task"], seed) for row in verdict["t4"]["decodability"]
                           for seed in row["seeds"]} & from_archive
    archived["compute"] = {(row["algo"], row["task"]): row for row in verdict["t5"]}
    store.notes += [dict(scope=f"archived {date}", text=note["text"]) for note in verdict.get("anomalies", [])]
    archived["verdict"] = verdict
    for gap in verdict.get("gaps", []):  # what the archive already lacked is still lacking
        if gap["kind"] not in ("analysis", "decodability"):
            continue
        algo, task, seed, mode = gap["algo"], gap["task"], gap["seed"], gap["mode"]
        entry = store.evaluation(algo, task, ARM_OF[algo].primary_mode).get(seed)
        done = ((algo, task, seed, mode) in store.receipts if gap["kind"] == "analysis"
                else (algo, task, seed) in store.decode)
        if entry is not None and entry["source"] == source and not done:
            store.gaps.append(dict(gap, reason=f"absent already in the archived verdict of {date}"))
    return filled


def archived_seeds(store, algo, task):
    """The seeds of an (arm, task) whose primary evaluation is read from the archived verdict."""
    evaluation = store.evaluation(algo, task, ARM_OF[algo].primary_mode)
    return {seed for seed, entry in evaluation.items() if entry["source"].startswith("archived:verdict-")}


def archived_part(store, algo, task, seeds, live, what):
    """The seeds of an archived seed average that this container does not evaluate itself.

    None when nothing is left to merge: either every seed of the average is evaluated here
    (the live value stands), or a seed of it is evaluated here while its formal evaluation is
    not (the average mixes another checkpoint's evaluations, so it is left out with a note).
    """
    left = set(seeds) - set(live)
    if not left:
        return None
    if left != set(seeds) or not set(seeds) <= archived_seeds(store, algo, task):
        store.note("archived", f"{what}: the archived seed average is left out because some of its "
                   "seeds are evaluated on this container")
        return None
    return left


def merge_mean(new, new_n, old, old_n):
    """The mean over the seeds of two seed averages; a side without a value contributes nothing."""
    if new is None and old is None:
        return None
    if new is None:
        return old
    if old is None:
        return new
    return (new * new_n + old * old_n) / (new_n + old_n)


def external_tables(store):
    """The external grids of this container, merged with the archived ones per arm and task."""
    archived = store.archived.get("external", {})
    groups, seen = PA.external_tables(store), set()
    for group in groups:
        row = archived.get((group["algo"], group["task"], group["family"]))
        seen.add((group["algo"], group["task"], group["family"]))
        if row is None:
            continue
        if archived_part(store, group["algo"], group["task"], row["seeds"], group["seeds"],
                         f"{group['algo']} {group['task']} {group['family']}") is None:
            continue
        old = {tuple(cell["level"]): cell for cell in row["cells"]}
        cells = []
        for cell in group["cells"]:
            before = old.get(tuple(cell["level"]))
            cells.append(cell if before is None else dict(
                cell, n_seeds=before["n_seeds"] + cell["n_seeds"],
                mean=merge_mean(cell["mean"], cell["n_seeds"], before["mean"], before["n_seeds"])))
        group.update(cells=cells, n_seeds=row["n_seeds"] + group["n_seeds"],
                     seeds=sorted(set(row["seeds"]) | set(group["seeds"])), archived_seeds=list(row["seeds"]),
                     rules=sorted(set(group["rules"]) | set(row["rules"])),
                     primary_rules=sorted(set(group["primary_rules"]) | set(row["primary_rules"])))
    groups += [dict(row, archived_seeds=list(row["seeds"])) for key, row in sorted(archived.items())
               if key not in seen
               and archived_part(store, *key[:2], row["seeds"], (), f"{key[0]} {key[1]} {key[2]}") is not None]
    return sorted(groups, key=lambda group: (group["algo"], group["task"], group["family"]))


def decodability_table(store):
    """Decodability of this container, merged with the archived seed averages per arm and task."""
    archived = store.archived.get("decodability", {})
    rows = []
    for row in PA.decodability_table(store):
        old = archived.get((row["algo"], row["task"]))
        if old is None:
            rows.append(row)
            continue
        if archived_part(store, row["algo"], row["task"], old["seeds"], row["seeds"],
                         f"{row['algo']} {row['task']} decodability") is None:
            rows.append(row)
            continue
        new_n, old_n = row["n_seeds"], old["n_seeds"]
        trained = bool(old["probe_trained"]) and row["probe_trained"]
        rows.append(dict(
            row, seeds=sorted(set(old["seeds"]) | set(row["seeds"])), n_seeds=new_n + old_n,
            probe_trained=trained, archived_seeds=list(old["seeds"]),
            flag=row["flag"] if row["flag"] == old["flag"] else
            "probe head trained for some seeds only",
            between_variance_fraction=merge_mean(row["between_variance_fraction"], new_n,
                                                 old["between_variance_fraction"], old_n),
            ridge_r2={name: merge_mean(row["ridge_r2"][name], new_n, old["ridge_r2"][name], old_n)
                      for name in ("all", "in_range", "out_of_range")},
            probe_head_r2={name: merge_mean(row["probe_head_r2"][name], new_n, old["probe_head_r2"][name], old_n)
                           for name in ("mass", "friction", "mean")},
            samples=merge_mean(row["samples"], new_n, old["samples"], old_n),
            base_modes=sorted(set(row["base_modes"]) | set(old["base_modes"]))))
    seen = {(row["algo"], row["task"]) for row in rows}
    rows += [dict(row, archived_seeds=list(row["seeds"])) for key, row in sorted(archived.items())
             if key not in seen
             and archived_part(store, *key, row["seeds"], (), f"{key[0]} {key[1]} decodability") is not None]
    return sorted(rows, key=lambda row: (row["algo"], row["task"]))


def merge_compute(row, old):
    """One (arm, task) of the compute table: the job folders of this container and the archived
    seeds; a seed trained again counts its new training."""
    archived = set(old["seeds"])
    if archived <= set(row["seeds"]):
        return row
    walls, rss = dict(old["train_wall_s"]), dict(old["peak_rss_bytes"])
    walls.update(row["train_wall_s"])
    rss.update(row["peak_rss_bytes"])
    seeds = sorted(archived | set(row["seeds"]))
    prefetched = dict(old["phase1_prefetched_wall_s"])
    prefetched.update(row["phase1_prefetched_wall_s"])
    return dict(row, seeds=seeds, n_jobs=len(seeds), n_trained=len(walls),
                train_wall_s=walls, peak_rss_bytes=rss,
                mean_train_wall_s=float(np.mean(list(walls.values()))) if walls else None,
                max_peak_rss_bytes=max(rss.values()) if rss else None,
                phase1_prefetched_wall_s=prefetched,
                devices=sorted(set(old["devices"]) | set(row["devices"])),
                parameters=row["parameters"] if row["parameters"] is not None else old["parameters"],
                archived_seeds=sorted(archived - set(row["seeds"])))


# --------------------------------------------------------------------------- #
# statistics                                                                   #
# --------------------------------------------------------------------------- #
def seed_interval(values):
    """Mean over seeds and, from three seeds on, the 95% t interval mean ± t·SE."""
    array = np.asarray(list(values), dtype=float)
    if array.size == 0:
        return dict(n=0, mean=None, sd=None, ci_low=None, ci_high=None)
    mean = float(array.mean())
    if array.size < 3:
        return dict(n=int(array.size), mean=mean, sd=None, ci_low=None, ci_high=None)
    sd = float(array.std(ddof=1))
    half = float(stats.t.ppf(1 - S.ALPHA / 2, array.size - 1)) * sd / math.sqrt(array.size)
    return dict(n=int(array.size), mean=mean, sd=sd, ci_low=mean - half, ci_high=mean + half)


def paired_inputs(store, algo, task, left_mode, right_mode):
    """Two evaluation rules of one checkpoint; the seeds both rules scored, with equal digests.

    An evaluation read from the archived verdict carries no digest: two such evaluations
    of one seed were checked against each other when that verdict was built.
    """
    left, right = store.evaluation(algo, task, left_mode), store.evaluation(algo, task, right_mode)
    for seed in set(left) & set(right):
        digests = (left[seed]["checkpoint_sha256"], right[seed]["checkpoint_sha256"])
        if None not in digests and digests[0] != digests[1]:
            raise ValueError(f"{algo}/{task}/seed{seed}: {left_mode} and {right_mode} "
                             "evaluated different checkpoints")
    return left, right


def paired_contrast(store, algo, task, left_mode, right_mode, **labels):
    left, right = paired_inputs(store, algo, task, left_mode, right_mode)
    row = PA.contrast(left, right, PRIMARY, True, algo=algo, task=task,
                      contrast=f"{left_mode} − {right_mode}", left_title=left_mode, right_title=right_mode,
                      **labels)
    row["secondary"] = PA.secondary_effects(left, right, True)
    return row


def summary(evaluation):
    """Per-seed values of `full`, their seeds, the mean with its t interval, and where they come from."""
    values = PA.series(evaluation, PRIMARY)
    seeds = sorted(values)
    return dict(seeds=seeds, values=[values[seed] for seed in seeds],
                **seed_interval([values[seed] for seed in seeds]),
                sources={str(seed): evaluation[seed]["source"] for seed in seeds})


def parse_contrasts(recipe):
    """The pre-registered contrasts, mapped from the recipe's comparison text to arms and rules."""
    out = []
    for item in recipe["contrasts"]:
        text = item["comparison"].strip()
        same = text.lower().startswith("same checkpoint")
        if same:
            text = text.split(":", 1)[1]
        parts = []
        for piece in text.split(";"):
            names = [name.strip() for name in piece.strip().split(" - ")]
            if len(names) != 2 or not all(names):
                raise ValueError(f"recipe contrast {item['id']}: unreadable comparison {item['comparison']!r}")
            parts.append(dict(text=piece.strip(), left=names[0], right=names[1], same_checkpoint=same))
        out.append(dict(id=item["id"], comparison=item["comparison"], meaning=item.get("meaning"), parts=parts))
    return out


def resolve(name):
    """The algorithm behind a name of the recipe's comparison text."""
    if name in REFNAMES:
        return REFNAMES[name]
    if name in ARM_OF:
        return name
    raise ValueError(f"the recipe names an arm this report does not know: {name!r}")


def contrast_rows(store, specs):
    rows = []
    for spec in specs:
        for part in spec["parts"]:
            for task in TASKS:
                if part["same_checkpoint"]:
                    left_algo = right_algo = REFERENCE
                    left, right = paired_inputs(store, REFERENCE, task, part["left"], part["right"])
                    left_mode, right_mode = part["left"], part["right"]
                    left_title, right_title = f"Full {part['left']}", f"Full {part['right']}"
                else:
                    left_algo, right_algo = resolve(part["left"]), resolve(part["right"])
                    left_mode, right_mode = ARM_OF[left_algo].primary_mode, ARM_OF[right_algo].primary_mode
                    left = store.evaluation(left_algo, task, left_mode)
                    right = store.evaluation(right_algo, task, right_mode)
                    left_title, right_title = ARM_OF[left_algo].label, ARM_OF[right_algo].label
                row = PA.contrast(left, right, PRIMARY, part["same_checkpoint"], arm=spec["id"],
                                  algo=left_algo, contrast=part["text"], task=task,
                                  left_title=left_title, right_title=right_title)
                row.update(id=spec["id"], comparison=spec["comparison"], meaning=spec["meaning"],
                           same_checkpoint=part["same_checkpoint"], left_algo=left_algo,
                           right_algo=right_algo, left_mode=left_mode, right_mode=right_mode)
                row["secondary"] = PA.secondary_effects(left, right, part["same_checkpoint"])
                rows.append(row)
    return rows


# --------------------------------------------------------------------------- #
# the tables                                                                   #
# --------------------------------------------------------------------------- #
def main_table(store):
    rows = []
    for algo in MAIN_TABLE:
        arm = ARM_OF[algo]
        for task in TASKS:
            evaluation = store.evaluation(algo, task, arm.primary_mode)
            metrics = {}
            for metric in TABLE_METRICS:
                values = PA.series(evaluation, metric)
                # in seed order whatever order the seeds were loaded in (a sum depends on its order
                # at the last digit)
                metrics[metric] = dict(seeds=sorted(values), values=[values[s] for s in sorted(values)],
                                       **seed_interval([values[s] for s in sorted(values)]))
            rows.append(dict(algo=algo, label=arm.label, task=task, mode=arm.primary_mode,
                             sources=sorted({entry["source"] for entry in evaluation.values()}),
                             metrics=metrics))
    return rows


def static_config(algo):
    """The effective configuration of an arm without a job folder (for the factorial position)."""
    variant = dict(CF.SR_RMA_VARIANTS["sr_full"])
    if algo == sr.RMA_PLUS_ALGO:
        variant = dict(CF.SR_RMA_PLUS)
    elif algo == sr.NO_BETA_ALGO:
        variant = dict(CF.SR_FULL_NO_BETA)
    overrides = {**ABLATION_OVERRIDES.get(algo, {}), **sr.ATTRIBUTION_CHANGES.get(algo, {})}
    return {**CF.SR_RMA_BASE, **variant, **overrides}


def positions(config):
    """What an arm's configuration switches on: history representation z, action-gain perturbation
    D, beta, the two encoder supervisions and the privileged critic."""
    return dict(
        z=int(bool(config.get("use_history", True))), D=int(bool(config.get("action_pert", False))),
        beta=int(config.get("risk", "gated") != "none"),
        prediction=int(not config.get("detach_pred_grad", False) and float(config.get("lambda_dyn", 1.0)) > 0),
        probe=int(float(config.get("lambda_probe", 0.1)) > 0),
        privileged_critic=int(bool(config.get("critic_context", True))))


def arm_config(store, algo):
    """The trained configuration of an arm (its first job folder), else the recipe's static one."""
    for (a, _task, _seed), item in sorted(store.jobs.items()):
        if a == algo and (item["path"] / "config.json").is_file():
            return read_required(item["path"] / "config.json"), str(item["path"] / "config.json")
    return static_config(algo), None


def where_text(sources):
    """'0,1,2←ablation_root; 3,4←root' from the per-seed provenance."""
    grouped = {}
    for seed, source in sources.items():
        grouped.setdefault(source.split(":")[-1], []).append(int(seed))
    return "; ".join(f"{','.join(map(str, sorted(seeds)))}←{name}" for name, seeds in sorted(grouped.items()))


def factorial_tables(store, recipe):
    declared = recipe.get("factorial_position", {})

    def describe(algo, config):
        pos = positions(config)
        if algo in FACTORIAL:
            text = f"({pos['z']}, {pos['D']}, {pos['beta']})"
        else:
            text = {(1, 1): "prediction + probe", (0, 1): "probe only", (1, 0): "prediction only",
                    (0, 0): "none"}[(pos["prediction"], pos["probe"])]
            text += (f" (λ_dyn {config.get('lambda_dyn', 1.0):g}, λ_probe {config.get('lambda_probe', 0.1):g},"
                     f" λ_cons {config.get('lambda_cons', 0.1):g}; "
                     + ("privileged critic" if pos["privileged_critic"] else "no privileged critic") + ")")
        if algo in declared:
            text += f"; recipe: {declared[algo]}"
        return text, pos

    groups = {}
    for name, algos in (("factorial", FACTORIAL), ("supervision", SUPERVISION)):
        rows, members = [], []
        for algo in algos:
            arm = ARM_OF[algo]
            config, source = arm_config(store, algo)
            text, pos = describe(algo, config)
            for task in TASKS:
                left = store.evaluation(algo, task, arm.primary_mode)
                members.append(dict(algo=algo, label=arm.label, task=task, mode=arm.primary_mode,
                                    position=text, switches=pos, config_source=source,
                                    where=where_text(summary(left)["sources"]), **summary(left)))
                if algo == REFERENCE:
                    continue
                right = store.evaluation(REFERENCE, task, ARM_OF[REFERENCE].primary_mode)
                row = PA.contrast(left, right, PRIMARY, False, arm=arm.label, algo=algo, task=task,
                                  contrast=f"{arm.label} − Full", left_title=arm.label, right_title="Full")
                row["secondary"] = PA.secondary_effects(left, right, False)
                rows.append(row)
        PA.holm_family(rows)
        groups[name] = dict(rows=rows, members=members)
    return groups


def deployment_table(store):
    groups, rows = [], []
    for arm in ARMS:
        if arm.family != "sr":
            continue
        for task in TASKS:
            cells = {mode: store.evaluation(arm.algo, task, mode) for mode in DEPLOYMENT}
            if not any(cells.values()):
                continue
            groups.append(dict(arm=arm.label, algo=arm.algo, label=arm.label, task=task, primary=arm.primary_mode,
                               summaries={mode: summary(cells[mode]) for mode in DEPLOYMENT}))
            for left, right in (("betamin", "beta1"), ("gated", "betamin")):
                rows.append(paired_contrast(store, arm.algo, task, left, right, arm=arm.label))
    PA.holm_family(rows)
    return dict(rows=rows, groups=groups)


def mechanism_tables(store):
    groups, rows, variance = [], [], []
    for arm in ARMS:
        if arm.family != "sr":
            continue
        for task in TASKS:
            by_seed = {}
            for (algo, t, seed, mode), receipt in store.receipts.items():
                if algo == arm.algo and t == task and mode in INTERVENTIONS:
                    by_seed.setdefault(seed, {})[mode] = receipt
            if not by_seed:
                continue
            normal, rules = {}, {}
            cells = {mode: {} for mode in INTERVENTIONS}
            for seed, receipts in sorted(by_seed.items()):
                digests = {receipt["checkpoint_sha256"] for receipt in receipts.values()}
                if len(digests) != 1:
                    raise ValueError(f"{arm.algo}/{task}/seed{seed}: the interventions evaluated "
                                     "different checkpoints")
                digest = digests.pop()
                base = store.rule(arm.algo, task, seed) or receipts[next(iter(receipts))].get("base_mode")
                entry = store.evaluation(arm.algo, task, base).get(seed) if base else None
                if entry is None or entry["checkpoint_sha256"] != digest:
                    raise ValueError(f"{arm.algo}/{task}/seed{seed}: the interventions evaluated checkpoint "
                                     f"{str(digest)[:12]}, not the archived one under {base!r}")
                normal[seed], rules[seed] = entry, base
                for mode, receipt in receipts.items():
                    entry = store.evaluation(arm.algo, task, mode).get(seed)
                    if entry is not None and entry["checkpoint_sha256"] == digest:
                        cells[mode][seed] = entry
            cells = {"normal": normal, **cells}
            groups.append(dict(algo=arm.algo, label=arm.label, task=task,
                               summaries={name: summary(cell) for name, cell in cells.items()},
                               rules=sorted(set(rules.values()))))
            for mode in INTERVENTIONS:
                row = PA.contrast(cells[mode], normal, PRIMARY, True, arm=arm.label, algo=arm.algo,
                                  task=task, contrast=f"{mode} − normal", left_title=mode, right_title="normal")
                row["secondary"] = PA.secondary_effects(cells[mode], normal, True)
                rows.append(row)
            spread = {}
            for seed, receipts in by_seed.items():  # the same measurement for the four modes
                for mode, receipt in receipts.items():
                    value = (receipt.get("z") or {}).get("between_cell_variance")
                    if value is not None:
                        spread.setdefault(seed, value)
                    if (receipt.get("z") or {}).get("fallback_cells"):
                        store.note("analysis", f"{arm.algo} {task} seed{seed} {mode}: "
                                   f"{receipt['z']['fallback_cells']} cells fell back to another z")
            variance.append(dict(algo=arm.algo, label=arm.label, task=task, seeds=sorted(spread), n=len(spread),
                                 values=[spread[seed] for seed in sorted(spread)],
                                 mean=float(np.mean(list(spread.values()))) if spread else None))
    PA.holm_family(rows)
    return dict(rows=rows, groups=groups, between_cell_variance=variance,
                decodability=decodability_table(store))


def inference_parameters(path):
    """Weight and bias elements of the inference networks a checkpoint file holds."""
    import torch
    payload = torch.load(path, map_location="cpu", weights_only=False)
    if not isinstance(payload, dict):
        raise ValueError(f"{path}: not a checkpoint dictionary")
    counts = {}
    for name in ("encoder", "forward_head", "probe", "actor", "critics", "state_dict"):
        if name not in payload:
            continue
        value = payload[name]
        states = value if isinstance(value, (list, tuple)) else [value]
        counts[name] = sum(int(tensor.numel()) for state in states if isinstance(state, dict)
                           for key, tensor in state.items()
                           if key.rsplit(".", 1)[-1] in ("weight", "bias") and hasattr(tensor, "numel"))
    counts["inference_total"] = sum(counts[name] for name in ("encoder", "forward_head", "probe", "actor", "state_dict")
                                    if name in counts)
    return counts


def compute_table(store):
    archived = store.archived.get("compute", {})
    rows = []
    for arm in ARMS:
        for task in TASKS:
            jobs = sorted((seed, item) for (algo, t, seed), item in store.jobs.items()
                          if algo == arm.algo and t == task)
            devices, walls, rss, parameters, problem = {}, {}, {}, None, None
            prefetched = {}  # phase one trained before the DEV selection (document 03)
            for seed, item in jobs:
                if (item["path"] / "config.json").is_file():
                    devices[seed] = read_required(item["path"] / "config.json").get("device")
                if (item["path"] / "train_metrics.json").is_file():
                    metrics = read_required(item["path"] / "train_metrics.json")
                    walls[seed], rss[seed] = metrics.get("train_wall_s"), metrics.get("peak_rss_bytes")
                if (item["path"] / "prefetch_metrics.json").is_file():
                    prefetched[seed] = read_required(item["path"] / "prefetch_metrics.json").get("wall_s")
            for seed, first in prefetched.items():  # the formal wall time covers phase two only
                if first is not None and walls.get(seed) is not None:
                    walls[seed] += first
            for _seed, item in jobs:  # the first loadable checkpoint of the arm on this task
                path = item["path"] / "ckpt" / "final.pt"
                if path.is_file():
                    try:
                        parameters = inference_parameters(path)
                    except Exception as exc:  # an unreadable checkpoint is reported, not fatal
                        problem = f"{path}: {type(exc).__name__}: {exc}"
                    break
            row = dict(
                algo=arm.algo, label=arm.label, task=task, n_jobs=len(jobs), seeds=[seed for seed, _ in jobs],
                devices=sorted({str(value) for value in devices.values()}), n_trained=len(walls),
                train_wall_s={str(seed): value for seed, value in walls.items()},
                peak_rss_bytes={str(seed): value for seed, value in rss.items()},
                mean_train_wall_s=float(np.mean(list(walls.values()))) if walls else None,
                phase1_prefetched_wall_s={str(seed): value for seed, value in prefetched.items()},
                max_peak_rss_bytes=max(rss.values()) if rss else None,
                parameters=parameters, checkpoint_problem=problem)
            old = archived.get((arm.algo, task))
            rows.append(merge_compute(row, old) if old is not None else row)
    return rows


# --------------------------------------------------------------------------- #
# the archived verdict must be reproduced wherever its seeds are the same       #
# --------------------------------------------------------------------------- #
EFFECT = ("metric", "same_checkpoint", "left_n", "right_n", "left_seeds", "right_seeds", "left_values",
          "right_values", "left_mean", "right_mean", "difference", "ci_low", "ci_high", "t", "df", "p",
          "test", "per_seed", "differences", "reason")
SUMMARY = ("seeds", "values", "mean", "sd", "ci_low", "ci_high")


def agree(new, old, what):
    """Raise unless two plain structures are equal, number for number."""
    if isinstance(new, dict) and isinstance(old, dict):
        if set(new) != set(old):
            raise ValueError(f"{what}: keys differ from the archived verdict: {sorted(set(new) ^ set(old))}")
        for key in new:
            agree(new[key], old[key], f"{what}.{key}")
    elif isinstance(new, list) and isinstance(old, list):
        if len(new) != len(old):
            raise ValueError(f"{what}: {len(new)} items here, {len(old)} in the archived verdict")
        for index, (first, second) in enumerate(zip(new, old)):
            agree(first, second, f"{what}[{index}]")
    elif isinstance(new, float) and isinstance(old, float):
        if not (new == old or math.isclose(new, old, rel_tol=1e-12, abs_tol=1e-12)):
            raise ValueError(f"{what}: {new!r} here, {old!r} in the archived verdict")
    elif new != old:
        raise ValueError(f"{what}: {new!r} here, {old!r} in the archived verdict")


def check_archived(result, store):
    """Every row rebuilt from the archived per-seed values must equal the row of the archive.

    Only rows whose every seed is read from the archived verdict are compared: a row with a
    seed evaluated on this container is a new row.  Holm-adjusted p-values depend on the whole
    table, so they are not compared (the gate's C3 adjusts over its own three tasks only, and
    is).  The seed averages only the archive holds (external grids, learning curves,
    decodability) are carried over as they are: nothing is left to recompute them from.
    """
    verdict, count = store.archived["verdict"], 0
    date = verdict["generated_at"][:10]

    def one(rows, what, **keys):
        found = [row for row in rows if all(row[key] == value for key, value in keys.items())]
        if len(found) != 1:
            raise ValueError(f"{what}: {len(found)} rows here, the archived verdict has one")
        return found[0]

    def archived(algo, task, seeds):
        return set(seeds) <= archived_seeds(store, algo, task)

    def summary(new, old, algo, task, what):
        nonlocal count
        if old["n"] and new["seeds"] == old["seeds"] and archived(algo, task, old["seeds"]):
            agree({key: new[key] for key in SUMMARY}, {key: old[key] for key in SUMMARY}, what)
            count += 1

    def effect(new, old, left, right, task, what):
        nonlocal count
        if old["difference"] is None or (new["left_seeds"], new["right_seeds"]) != (
                old["left_seeds"], old["right_seeds"]):
            return
        if not (archived(left, task, old["left_seeds"]) and archived(right, task, old["right_seeds"])):
            return
        agree({key: new.get(key) for key in EFFECT}, {key: old.get(key) for key in EFFECT}, what)
        for metric, held in (old.get("secondary") or {}).items():
            agree({key: new["secondary"][metric].get(key) for key in EFFECT},
                  {key: held.get(key) for key in EFFECT}, f"{what} {metric}")
        count += 1

    for old in verdict["t1"]:
        new = one(result["t1"], f"T1 {old['algo']} {old['task']} {date}", algo=old["algo"], task=old["task"])
        for metric, stat in old["metrics"].items():
            summary(new["metrics"][metric], stat, old["algo"], old["task"],
                    f"T1 {old['algo']} {old['task']} {metric} {date}")
    for name in ("factorial", "supervision"):
        for old in verdict["t2"][name]["members"]:
            new = one(result["t2"][name]["members"], f"T2 {name} {old['algo']} {old['task']} {date}",
                      algo=old["algo"], task=old["task"])
            summary(new, old, old["algo"], old["task"], f"T2 {name} {old['algo']} {old['task']} {date}")
        for old in verdict["t2"][name]["rows"]:
            new = one(result["t2"][name]["rows"], f"T2 {name} {old['algo']} {old['task']} {date}",
                      algo=old["algo"], task=old["task"])
            effect(new, old, old["algo"], REFERENCE, old["task"], f"T2 {name} {old['algo']} {old['task']} {date}")
    for name, short in (("t3", "T3"), ("t4", "T4")):
        for old in verdict[name]["groups"]:
            new = one(result[name]["groups"], f"{short} {old['algo']} {old['task']} {date}",
                      algo=old["algo"], task=old["task"])
            for mode, stat in old["summaries"].items():
                summary(new["summaries"][mode], stat, old["algo"], old["task"],
                        f"{short} {old['algo']} {old['task']} {mode} {date}")
        for old in verdict[name]["rows"]:
            new = one(result[name]["rows"], f"{short} {old['algo']} {old['task']} {old['contrast']} {date}",
                      algo=old["algo"], task=old["task"], contrast=old["contrast"])
            effect(new, old, old["algo"], old["algo"], old["task"],
                   f"{short} {old['algo']} {old['task']} {old['contrast']} {date}")
    for old in verdict["t4"]["between_cell_variance"]:
        new = one(result["t4"]["between_cell_variance"], f"T4 {old['algo']} {old['task']} z {date}",
                  algo=old["algo"], task=old["task"])
        if old["n"] and new["seeds"] == old["seeds"] and archived(old["algo"], old["task"], old["seeds"]):
            agree([new["values"], new["mean"]], [old["values"], old["mean"]],
                  f"T4 {old['algo']} {old['task']} between-cell variance {date}")
            count += 1
    for old in verdict["t5"]:
        new = one(result["t5"], f"T5 {old['algo']} {old['task']} {date}", algo=old["algo"], task=old["task"])
        seeds = set(new.get("archived_seeds", []))  # a seed with a job folder here has new timings
        for field in ("train_wall_s", "peak_rss_bytes"):
            agree({seed: new[field][seed] for seed in old[field] if int(seed) in seeds},
                  {seed: value for seed, value in old[field].items() if int(seed) in seeds},
                  f"T5 {old['algo']} {old['task']} {field} {date}")
    for old in verdict["contrasts"]:
        new = one(result["contrasts"], f"{old['id']} {old['task']} {old['contrast']} {date}",
                  id=old["id"], task=old["task"], contrast=old["contrast"])
        effect(new, old, old["left_algo"], old["right_algo"], old["task"],
               f"{old['id']} {old['task']} {old['contrast']} {date}")
    gate, old = result["gate"], verdict["gate"]
    if old["state"] == "READY" and gate["state"] == "READY":
        for cid, name in (("C3", "c3"), ("C1", "c1"), ("C2", "c2")):
            flags = old["c3"].items() if name == "c3" else old[name]["per_task"].items()
            for task, flag in flags:
                row = one(result["contrasts"], f"gate {cid} {task} {date}", id=cid, task=task)
                if archived(row["left_algo"], task, row["left_seeds"]) and archived(
                        row["right_algo"], task, row["right_seeds"]):
                    agree(gate["c3"][task] if name == "c3" else gate[name]["per_task"][task], flag,
                          f"gate {cid} {task} {date}")
    return count


# --------------------------------------------------------------------------- #
# the gate                                                                     #
# --------------------------------------------------------------------------- #
def gate_state(store, rows, recipe):
    minimum, decision = 3, 5
    seeds, missing = {}, []
    for algo in GATE_ARMS:
        for task in TASKS:
            n = len(store.evaluation(algo, task, ARM_OF[algo].primary_mode))
            seeds[f"{algo}/{task}"] = n
            if n < minimum:
                missing.append(dict(algo=algo, task=task, seeds=n, required=minimum))
    gate = dict(
        state="WAITING_FOR_DATA" if missing else "READY", minimum_seeds=minimum, decision_seeds=decision,
        required_arms=list(GATE_ARMS), seeds=seeds, missing_inputs=missing,
        complete=all(n >= decision for n in seeds.values()),
        rule={name: recipe["gate"].get(name) for name in ("rule", "branch_i", "branch_ii", "always")},
        branch=None, c3={}, c1=None, c2=None)
    flags = {}
    for cid in ("C3", "C1", "C2"):
        members = [row for row in rows if row["id"] == cid and row.get("p") is not None]
        PA.holm_family(members, "_tasks")  # Holm over the tasks of this contrast alone
        flags[cid] = {row["task"]: dict(
            difference=row["difference"], ci_low=row["ci_low"], ci_high=row["ci_high"], p=row["p"],
            p_holm_tasks=row["p_holm_tasks"], rejected_tasks=row["rejected_tasks"],
            positive=row["difference"] > 0,
            # significant whatever the sign (the recipe's "always" clause); C3 also needs the sign
            significant=bool(row["rejected_tasks"]),
            n_left=row["left_n"], n_right=row["right_n"], test=row["test"]) for row in members}
    gate["c3"] = flags["C3"]
    if not missing:  # branch I: C3 positive on at least 2 of 3 tasks with Holm-adjusted p < 0.05
        gate["c3_tasks_passing"] = [task for task in TASKS
                                    if gate["c3"].get(task, {}).get("significant") and gate["c3"][task]["positive"]]
        gate["branch"] = "I" if len(gate["c3_tasks_passing"]) >= 2 else "II"
    for cid in ("C1", "C2"):
        spec = next(row for row in rows if row["id"] == cid)
        gate[cid.lower()] = dict(
            left=spec["left_algo"], right=spec["right_algo"], evaluated=bool(flags[cid]),
            tasks_without_data=[row["task"] for row in rows if row["id"] == cid and row["difference"] is None],
            per_task=flags[cid],
            significant_tasks=[task for task in TASKS if flags[cid].get(task, {}).get("significant")],
            any_significant=any(item["significant"] for item in flags[cid].values()) if flags[cid] else None)
    return gate


def build(roots, grid, recipe_path=None, archived=None):
    """The whole report.  `archived` is the attribution_verdict.json of an earlier run, if any."""
    store = Store()
    recipe = read_required(Path(recipe_path) if recipe_path else ROOT / sr.ATTRIBUTION_RECIPE)
    specs = parse_contrasts(recipe)
    load_original_rma(store, roots["rma_episodes_root"], grid)
    for arm in ARMS:
        for root_key, protocol in arm.sources:
            load_source(store, root_key, roots[root_key], arm, protocol, grid)
    check_provenance(store)
    load_analysis(store, roots["analysis_root"], grid)
    if archived is not None:
        load_verdict(store, archived)
    expected_analysis(store)
    rows = contrast_rows(store, specs)
    PA.holm_family(rows)
    result = PA.plain(dict(
        generated_at=datetime.now(timezone.utc).isoformat(timespec="seconds"),
        sources={name: str(path) for name, path in roots.items()},
        recipe=dict(path=str(Path(recipe_path) if recipe_path else ROOT / sr.ATTRIBUTION_RECIPE),
                    contrasts=specs, gate=recipe["gate"]),
        conventions=dict(
            primary=PRIMARY, metrics=list(S.METRICS), table_metrics=list(TABLE_METRICS),
            independent_arms="welch", same_checkpoint="paired", min_bootstrap_seeds=S.MIN_BOOTSTRAP_SEEDS,
            interval="95% t interval over training seeds from three seeds on; n<3 otherwise",
            alpha=S.ALPHA, holm="over every (task x contrast) pair with a test, inside each table",
            cells={task: grid.cells(task) for task in TASKS}, episodes_per_cell=len(grid.reset_seeds)),
        t1=main_table(store), t2=factorial_tables(store, recipe), t3=deployment_table(store),
        t4=mechanism_tables(store), t5=compute_table(store), t6=external_tables(store),
        t7=curve_table(store),
        contrasts=rows, gate=gate_state(store, rows, recipe),
        gaps=store.gaps, anomalies=store.notes))
    if archived is not None:
        verdict = store.archived["verdict"]
        result["archived"] = dict(path=str(Path(archived)), generated_at=verdict["generated_at"],
                                  rows_checked=check_archived(result, store))
        checked = result["archived"]["rows_checked"]
        result["anomalies"].append(dict(
            scope="archived", text=f"{checked} row(s) recomputed over exactly the seeds of the archived verdict "
            f"of {verdict['generated_at'][:10]} equal its rows" if checked else
            "no evaluation is read from the archived verdict: every evaluation it holds exists on this container"))
    return result


# --------------------------------------------------------------------------- #
# rendering                                                                    #
# --------------------------------------------------------------------------- #
def fmt_interval(stat, metric):
    """mean (n) [95% t interval], or mean (n) n<3."""
    if stat is None or not stat["n"]:
        return MISSING
    text = f"{PA.fmt_metric(metric, stat['mean'])} (n={stat['n']})"
    if stat["ci_low"] is None:
        return text + " n<3"
    return f"{text} [{PA.fmt_metric(metric, stat['ci_low'])}, {PA.fmt_metric(metric, stat['ci_high'])}]"


def effect_cells(row):
    """difference, interval, t (df), raw p, Holm p -- or dashes where there is no test."""
    if row["difference"] is None:
        return [MISSING] * 5
    if row["test"] is None:
        return [PA.fmt_metric_signed(PRIMARY, row["difference"]), MISSING, MISSING, MISSING, MISSING]
    return [PA.fmt_metric_signed(PRIMARY, row["difference"]),
            f"[{PA.fmt(row['ci_low'])}, {PA.fmt(row['ci_high'])}]",
            f"{PA.fmt_t(row['t'])} ({PA.fmt_df(row['df'])})", PA.fmt_p(row["p"]), PA.fmt_p(row["p_holm"])]


def contrast_table(rows, lead=(), with_test=False, missing=MISSING):
    """difference, interval, t (df), raw p and Holm p of contrast rows, behind the `lead` label columns."""
    headers = [*lead, "contrast", "task", "left mean (n)", "right mean (n)", "difference", "95% t interval",
               "t (df)", "p", "p Holm", *(["test"] if with_test else []), "per-seed values"]
    body = []
    for row in rows:
        cells = effect_cells(row)
        if row["difference"] is None:
            cells[0] = missing
        body.append([*(row.get(key) or MISSING for key in lead), row["contrast"], row["task"],
                     PA.mean_cell(row["left_mean"], row["left_n"]), PA.mean_cell(row["right_mean"], row["right_n"]),
                     *cells, *([row["test"] or MISSING] if with_test else []), PA.per_seed_text(row)])
    return PA.table(headers, body)


def with_data(rows):
    """The rows with a value on both sides, and how many pairs lack one side entirely."""
    shown = [row for row in rows if row["difference"] is not None]
    return shown, len(rows) - len(shown)


def holm_note(rows, what):
    count = sum(1 for row in rows if row.get("p") is not None)
    rejected = sum(1 for row in rows if row.get("rejected"))
    return (f"Holm over all {count} (task × contrast) pairs with a test in this table ({what}); "
            f"{rejected} rejected at 0.05 after adjustment.")


def untested(rows):
    return [f"- No test for {row['contrast']} on {row['task']}: {row['reason']}." for row in rows
            if row["difference"] is not None and row["test"] is None]


def header(result):
    return [
        "# Attribution study: frozen Full against its one-change arms", "",
        f"Generated {result['generated_at']} by `mujoco_baselines.report_sr_attribution`.", "",
        *(f"- {name}: `{path}`" for name, path in result["sources"].items()), "",
        f"Recipe: `{result['recipe']['path']}`; its contrasts "
        f"{', '.join(c['id'] for c in result['recipe']['contrasts'])} and the G-P0 gate rule are read from it.", "",
        *([f"* Archived verdict `{result['archived']['path']}` (generated {result['archived']['generated_at']}): the "
           "result roots of the arms it evaluated are gone, so their evaluations are read from it as per-seed "
           "values without episodes, with the provenance "
           f"`archived:verdict-{result['archived']['generated_at'][:10]}`. Its seed-averaged tables are marked "
           f"`archived`. {result['archived']['rows_checked']} rows recomputed over exactly the seeds of the "
           "archived verdict equal its rows."]
          if result.get("archived") else []), "",
        "* `full` is the mean over grid cells of the per-cell mean return, one value per training seed; "
        "`ood` restricts the cells to those outside the training range, `nominal` is the nominal condition, "
        "`worst10` the worst tenth of the cells, `termination_rate` the fraction of terminated episodes.",
        "* Two independently trained arms: Welch test with a 95% t interval (pairing them by seed number is "
        "descriptive only). Two evaluation rules of the same checkpoint: paired t test over the training "
        "seeds, with the per-seed differences.",
        "* From three seeds on, a mean carries the 95% t interval mean ± t·SE over the seeds and the cell "
        "reads `mean (n) [low, high]`; below three seeds it reads `mean (n) n<3`. Below five seeds no "
        "bootstrap or percentile interval is printed and the per-seed values are shown.",
        "* Holm's adjustment runs inside each table over every (task × contrast) pair with a test.",
        f"* `{MISSING}` marks absent data; every absence is listed under Gaps and in `attribution_verdict.json`.",
        ""]


def render(result):
    lines = header(result)
    lines += ["## T1 Main table — `full` and the secondary metrics, one row per arm and task", "",
              "Each arm under its own evaluation rule. Cells: mean over training seeds (n) [95% t interval].", ""]
    body = [[row["label"], row["task"], ", ".join(map(str, row["metrics"]["full"]["seeds"])) or MISSING,
             *(fmt_interval(row["metrics"][metric], metric) for metric in TABLE_METRICS)] for row in result["t1"]]
    lines += [*PA.table(["arm", "task", "seeds", *TABLE_METRICS], body), ""]

    t2 = result["t2"]
    lines += ["## T2 Factorial (2×2×2) and encoder-supervision arms", "",
              "Position = (history representation z, action-gain perturbation D, beta), read from the trained "
              "configuration, or from the committed recipe when the arm has no job folder yet. Supervision = "
              "the encoder losses that train the encoder. `where` names the result root of every seed.", ""]
    for name, title in (("factorial", "2×2×2 cells"), ("supervision", "encoder supervision")):
        group = t2[name]
        lines += [f"### {title}", ""]
        body = [[member["label"], member["position"], member["task"],
                 PA.with_per_seed(member) if member["n"] else MISSING,
                 ", ".join(map(str, member["seeds"])) or MISSING, member["where"] or MISSING]
                for member in group["members"]]
        lines += [*PA.table(["arm", "position / supervision", "task", "full, mean over seeds", "seeds", "where"], body),
                  "", "Contrast against Full (Welch; difference = arm − Full; the per-seed values are printed "
                  "below five seeds on either side).", "",
                  *contrast_table(group["rows"]), *untested(group["rows"]),
                  holm_note(group["rows"], "the arms of this sub-table × 3 tasks"), "",
                  *PA.secondary_table(group["rows"], "Other metrics of the same contrasts (difference [95% t interval]).")]

    t3 = result["t3"]
    columns = (("gated", "gated"), ("beta1", "beta1"), ("betamin", "betamin"))
    lines += ["## T3 Deployment modes of one checkpoint", "",
              "Full under gated / beta1 / betamin: betamin is the archived primary rule, beta1 and gated are "
              "supplementary evaluations from the analysis manifest. Every other arm with more than one "
              "evaluation rule follows, RMA+ with its archived beta1 and betamin. Paired contrasts over the "
              "training seeds whose checkpoint both rules scored; difference = left − right.", "",
              *PA.summary_table(t3["groups"], columns)]
    shown, hidden = with_data(t3["rows"])
    lines += [*contrast_table(shown, lead=("arm",)), *untested(shown)]
    if hidden:
        lines.append(f"{hidden} arm × task × rule pairs have no evaluation on one side and are not listed.")
    lines += [holm_note(t3["rows"], "every arm × task × rule pair with a test"), "",
              *PA.secondary_table(shown, "Other metrics of the same contrasts (difference [95% t interval])."),
              "Per-seed values of `full` under each rule.", "",
              *PA.per_seed_table(t3["groups"], columns)]

    t4 = result["t4"]
    spread = {(entry["algo"], entry["task"]): entry for entry in t4["between_cell_variance"]}
    columns = tuple((mode, mode) for mode in ("normal", *INTERVENTIONS))
    body = []
    for group in t4["groups"]:
        entry = spread.get((group["algo"], group["task"]))
        rule = f" [rule: {', '.join(group['rules'])}]" if group["rules"] else ""
        body.append([group["label"] + rule, group["task"],
                     *(PA.with_per_seed(group["summaries"][key]) if group["summaries"][key]["n"] else MISSING
                       for key, _ in columns),
                     f"{PA.fmt_small(entry['mean'])} (n={entry['n']})" if entry and entry["n"] else MISSING])
    lines += ["## T4 Mechanism: representation interventions and decodability", "",
              "`normal` is the archived evaluation under each receipt's `base_mode` (the arm's own rule) of the "
              "same checkpoint. Each intervention replaces z by a constant: `zfreeze` the mean z of the nominal "
              "condition, `zzero` zeros, `zcell` the cell's own mean z, `zshuffle` the mean z of the farthest "
              "grid cell. Paired contrasts over the training seeds; difference = intervention − normal.", "",
              *PA.table(["arm", "task", *(title for _, title in columns), "z between-cell variance"], body)]
    shown, hidden = with_data(t4["rows"])
    lines += ["", *contrast_table(shown, lead=("arm",)), *untested(shown)]
    if hidden:
        lines.append(f"{hidden} arm × task × intervention pairs have no evaluation on one side and are not listed.")
    lines += [holm_note(t4["rows"], "every arm × task × intervention with a test"), ""]
    headers = ["arm", "task", "seeds", "between-cell variance fraction", "ridge R², all cells",
               "ridge R², in-range cells", "ridge R², out-of-range cells", "probe-head R², mass",
               "probe-head R², friction", "note"]
    body = [[row["algo"], row["task"], ", ".join(map(str, row["seeds"])),
             PA.fmt_small(row["between_variance_fraction"]), PA.fmt_small(row["ridge_r2"]["all"]),
             PA.fmt_small(row["ridge_r2"]["in_range"]), PA.fmt_small(row["ridge_r2"]["out_of_range"]),
             PA.fmt_small(row["probe_head_r2"]["mass"]), PA.fmt_small(row["probe_head_r2"]["friction"]),
             archived_note(row, row["flag"])] for row in t4["decodability"]]
    lines += ["Decodability of the context from z, mean over the training seeds.", "",
              *PA.table(headers, body or [[MISSING] * len(headers)]), ""]

    lines += ["## T5 Compute", "",
              "From the job folders: the training device, the wall-clock training time and peak RSS of the "
              "finished trainings, and the parameter count (weight and bias elements) of the inference "
              "networks of a loadable `ckpt/final.pt`. Action scale/bias buffers and normaliser statistics "
              "are not counted; `critics` are training-only. Seeds marked `archived` were trained before "
              "the result roots were lost: their device and times come from the archived verdict, measured "
              "on the earlier container.", "",
              *PA.table(["arm", "task", "device", "job folders (seeds)", "trained",
                         "train wall, h (mean; per seed)", "peak RSS, GiB (max)", "inference parameters"],
                        [[row["label"], row["task"], ", ".join(row["devices"]) or MISSING,
                          job_seeds(row),
                          row["n_trained"] if row["n_jobs"] else MISSING,
                          (f"{row['mean_train_wall_s'] / 3600:.2f} (" + " / ".join(
                              f"{row['train_wall_s'][seed] / 3600:.2f}"
                              for seed in sorted(row["train_wall_s"], key=int)) + ")")
                          if row["mean_train_wall_s"] is not None else MISSING,
                          f"{row['max_peak_rss_bytes'] / 1024**3:.2f}" if row["max_peak_rss_bytes"] else MISSING,
                          parameters_text(row)] for row in result["t5"]]),
              *([f"Unreadable checkpoint: {row['checkpoint_problem']}" for row in result["t5"]
                 if row["checkpoint_problem"]]),
              "", RECIPE_FACTS, ""]

    lines += ["## T6 External validity — perturbation families outside the training distribution", "",
              "From the analysis manifest: seed-averaged plain mean return at each perturbation level "
              "(n seeds in the row label). `*` marks the all-nominal cell of the family; `archived` "
              "counts the seeds whose average comes from the archived verdict.", ""]
    for family in EXTERNAL:
        lines += ["", f"### {family} — {PA.FAMILY_TITLE[family]}"]
        for task in TASKS:
            members = [g for g in result["t6"] if g["family"] == family and g["task"] == task]
            if not members:
                lines += ["", f"{task}: {MISSING}"]
                continue
            first = sorted({cell["level"][0] for g in members for cell in g["cells"]})
            if family == "ext_gain":
                lines += ["", f"**{task}**", "", *PA.table(
                    ["arm", *(f"gain {level:g}" for level in first)],
                    [[external_label(g), *(PA.external_cell(g, (level,)) for level in first)] for g in members])]
                continue
            second = sorted({cell["level"][1] for g in members for cell in g["cells"]})
            row_title, column_title = ("damping", "friction") if family == "ext_damping" else ("gravity", "mass")
            lines += ["", f"**{task}**", "", *PA.table(
                ["arm", row_title, *(f"{column_title} {other:g}" for other in second)],
                [[external_label(g), f"{level:g}", *(PA.external_cell(g, (level, other)) for other in second)]
                 for g in members for level in first])]

    rows = result["contrasts"]
    lines += ["", "## T7 Learning curves — return of the inference-only snapshots", "",
              "From the analysis manifest: every third test cell and the nominal condition, 10 "
              "episodes per cell, scored at the training step of each snapshot. `mean` averages "
              "the per-cell means over the grid cells and then over the training seeds. Points of "
              "the archived verdict are seed averages and are marked `archived`.", ""]
    if result.get("t7"):
        lines += PA.table(["arm", "task", "step", "n", "cells", "mean", "nominal"],
                          [[archived_note(row, row["algo"]), row["task"], f"{row['step']:,}", row["n"],
                            ", ".join(map(str, row["cells"])), PA.fmt(row["mean"]),
                            PA.fmt(row["nominal"]) if row["nominal"] is not None else MISSING]
                           for row in result["t7"]])
    else:
        lines += [f"{MISSING} no learning-curve receipt in the analysis manifest yet."]
    lines += ["", "## C1-C9 — the pre-registered contrasts", "",
              "Difference = left − right on `full`. Welch between two trainings, the paired test for two rules "
              "of the same checkpoint (C8, evaluated on Full). A contrast whose arm is absent on a task reads "
              "`data missing`.", ""]
    lines += [f"- **{spec['id']}** `{spec['comparison']}` — {spec['meaning']}" for spec in result["recipe"]["contrasts"]]
    lines += ["", *contrast_table(rows, lead=("id",), with_test=True, missing="data missing"),
              *untested(rows), holm_note(rows, "the task × contrast pairs of this table"), "",
              *PA.secondary_table(rows, "Other metrics of the same contrasts (difference [95% t interval]).")]

    gate = result["gate"]
    lines += ["## G-P0 gate", "", f"Rule (recipe): {gate['rule']['rule']}", "",
              f"- Branch I when: {gate['rule']['branch_i']['when']}",
              f"- Branch II when: {gate['rule']['branch_ii']['when']}",
              f"- Always: {gate['rule']['always']}", "",
              f"**State: {gate['state']}**" + (f" — branch {gate['branch']}." if gate["branch"] else "."), ""]
    if gate["missing_inputs"]:
        lines += [f"Missing inputs (the gate needs at least {gate['minimum_seeds']} seeds of Full, "
                  f"attr_plain_pert, rma_fixed and rma_fixed_pert on every task; {gate['decision_seeds']} for "
                  "the decision):", "",
                  *(f"- {item['algo']} / {item['task']}: {item['seeds']} seed(s) evaluated, "
                    f"{item['required']} needed" for item in gate["missing_inputs"]), ""]
    else:
        lines += [f"Inputs complete: every required arm has at least {gate['minimum_seeds']} seeds on every task"
                  + (" (all five)." if gate["complete"] else f" ({gate['decision_seeds']} for the decision: provisional)."),
                  ""]
    lines += ["C3 = Full − attr_plain_pert per task (Holm over the three tasks of C3; a task counts "
              "towards branch I when the difference is positive and rejected after Holm):", ""]
    body = [[task, PA.fmt_signed(item["difference"]), f"[{PA.fmt(item['ci_low'])}, {PA.fmt(item['ci_high'])}]",
             PA.fmt_p(item["p"]), PA.fmt_p(item["p_holm_tasks"]), "yes" if item["positive"] else "no",
             "yes" if item["significant"] else "no",
             "yes" if item["positive"] and item["significant"] else "no", f"{item['n_left']} vs {item['n_right']}"]
            for task, item in ((task, gate["c3"][task]) for task in TASKS if task in gate["c3"])]
    lines += [*PA.table(["task", "difference", "95% t interval", "p", "p Holm (tasks of C3)", "positive",
                         "rejected after Holm", "counts for branch I", "seeds left vs right"], body or [[MISSING] * 9]), ""]
    for cid, name in (("c1", "C1"), ("c2", "C2")):
        flag = gate[cid]
        pair = f"{ARM_OF[flag['left']].label} − {ARM_OF[flag['right']].label}"
        if not flag["evaluated"]:
            lines += [f"{name} ({pair}): not evaluated, an arm has no data on "
                      f"{', '.join(flag['tasks_without_data']) or 'any task'}."]
        else:
            lines += [f"{name} ({pair}), Holm over its tasks: significant after "
                      f"Holm on {', '.join(flag['significant_tasks']) or 'no task'}"
                      + (" — by the recipe's 'always' clause, D is then written up as a core component."
                         if flag["any_significant"] else ".")]
    lines += ["", *gap_lines(result)]
    return "\n".join(lines)


def job_seeds(row):
    """Job folders with their seeds, and how many of the seeds come from the archived verdict."""
    if not row["n_jobs"]:
        return MISSING
    text = f"{row['n_jobs']} ({', '.join(map(str, row['seeds']))})"
    if row.get("archived_seeds"):
        text += f"; {len(row['archived_seeds'])} archived"
    return text


def external_label(group):
    text = PA.external_label(group)
    if group.get("archived_seeds"):
        text += f" [{len(group['archived_seeds'])} archived]"
    return text


def archived_note(row, flag):
    """A label with what the archived verdict contributes to the row."""
    count = row.get("archived_seeds", row.get("archived"))
    if not count:
        return flag
    note = "archived" if count is True else \
        f"{count if isinstance(count, int) else len(count)} seed(s) archived"
    return f"{flag} [{note}]" if flag else note


def parameters_text(row):
    counts = row["parameters"]
    if not counts:
        return MISSING
    if "state_dict" in counts and not {"encoder", "actor"} & set(counts):
        return f"{counts['inference_total']:,} (adapter state_dict)"
    text = " + ".join(f"{name} {counts[name]:,}" for name in ("encoder", "forward_head", "probe", "actor")
                      if name in counts)
    text += f" = {counts['inference_total']:,}"
    if "critics" in counts:
        text += f"; critics {counts['critics']:,} (training only)"
    return text


def gap_lines(result):
    lines = ["## Gaps", "",
             "Every missing (arm, task, seed, rule) is listed in `attribution_verdict.json` under `gaps`."]
    grouped = {}
    for gap in result["gaps"]:
        key = (gap["kind"], gap["algo"], gap["mode"], gap.get("reason") or "")
        grouped.setdefault(key, {}).setdefault(gap["task"], []).append(gap["seed"])
    if not grouped:
        lines.append("None.")
    for (kind, algo, mode, reason), tasks in sorted(grouped.items()):
        detail = "; ".join(f"{task}: seeds {','.join(map(str, sorted(seeds)))}"
                           for task, seeds in sorted(tasks.items()))
        lines.append(f"- {kind}: {algo} / {mode}: {detail}" + (f" ({reason})" if reason else ""))
    notes = [note["text"] for note in result["anomalies"]]
    if notes:
        lines += ["", "Data notes (not errors):", "", *(f"- {note}" for note in notes)]
    return lines + [""]


def write_outputs(out, result):
    out.mkdir(parents=True, exist_ok=True)
    PA.write_text(out / "attribution_tables.md", [render(result)])
    for name, payload in (("attribution_verdict.json", result), ("attribution_gate.json", result["gate"])):
        tmp = out / (name + ".tmp")
        tmp.write_text(json.dumps(payload, indent=2, allow_nan=False) + "\n", encoding="utf-8")
        tmp.replace(out / name)


def console_summary(result):
    lines = []
    for row in result["t1"]:
        if row["task"] == TASKS[0]:
            lines.append(row["label"] + f" [{row['mode']}]: " + " / ".join(
                f"{item['task']} {PA.fmt(item['metrics']['full']['mean'])} (n={item['metrics']['full']['n']})"
                if item["metrics"]["full"]["n"] else f"{item['task']} —"
                for item in result["t1"] if item["algo"] == row["algo"]))

    def effect(row):
        if row["test"] is None:
            return "no test"
        return (f"{PA.fmt_signed(row['difference'])} [{PA.fmt(row['ci_low'])}, {PA.fmt(row['ci_high'])}] "
                f"p {PA.fmt_p(row['p'])} Holm {PA.fmt_p(row['p_holm'])}")
    lines.append("Contrasts: " + "; ".join(f"{row['id']} {row['task']} {effect(row)}" for row in result["contrasts"]))
    gate = result["gate"]
    lines.append(f"gate: {gate['state']}" + (f", branch {gate['branch']}" if gate["branch"] else "")
                 + f"; C1 significant on {', '.join(gate['c1']['significant_tasks']) or 'no task'}, "
                 f"C2 on {', '.join(gate['c2']['significant_tasks']) or 'no task'}")
    lines.append(f"gaps: {len(result['gaps'])} entries; data notes: {len(result['anomalies'])}")
    return "\n".join(lines)


def main(argv=None, grid=None):
    """The CLI; `grid` replaces the locked test grid (synthetic result roots in tests)."""
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    for name in ("root", "full_root", "ablation_root", "rma_plus_root", "no_beta_root", "rma_episodes_root",
                 "analysis_root", "out"):
        parser.add_argument("--" + name.replace("_", "-"), type=Path, default=DEFAULTS[name],
                            help=f"default: {DEFAULTS[name]}")
    parser.add_argument("--archived-verdict", type=Path,
                        default=ROOT / "attribution_reports" / "report" / "attribution_verdict.json",
                        help="attribution_verdict.json of an earlier run: its per-seed evaluations stand in "
                             "for result roots that no longer exist; default: the one committed with the reports")
    parser.add_argument("--no-archived-verdict", action="store_true", help="read the live roots only")
    args = parser.parse_args(argv)
    roots = {name: getattr(args, name) for name in DEFAULTS}
    archived = None if args.no_archived_verdict else args.archived_verdict
    try:
        if archived is not None and not archived.is_file():
            raise ValueError(f"{archived}: the archived verdict is missing (or pass --no-archived-verdict)")
        result = build(roots, grid or Grid.locked(), archived=archived)
    except (OSError, ValueError, KeyError, TypeError) as exc:
        print(f"ERROR: {type(exc).__name__}: {exc}", file=sys.stderr)
        return 2
    write_outputs(args.out, result)
    print(console_summary(result))
    print(f"\nwritten: {args.out / 'attribution_tables.md'}, {args.out / 'attribution_verdict.json'}, "
          f"{args.out / 'attribution_gate.json'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
