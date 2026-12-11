"""The attribution launcher: plan, scheduling with receipts, failure isolation and resume."""
import hashlib
import json
import os
from pathlib import Path
import signal
import subprocess
import sys
import time
from types import SimpleNamespace

import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))
import launch_sr_attribution as L  # noqa: E402


def read_counters(directory):
    try:
        return json.loads((directory / "counters.json").read_text())
    except (OSError, ValueError):
        return {}


class FakeProcess:
    pid = None  # no signal is ever sent for a fake stage

    def __init__(self, code):
        self.code = code

    def wait(self):
        time.sleep(0.4)  # long enough for the scheduler to rotate parked stages
        return self.code


def fake_tools(failures, calls):
    """Stands in for real stages: writes the receipts the scheduler validates."""
    execute = fake_execute(failures, calls)

    def spawn(args, cmd, device, name, cwd=None):
        code, log = execute(args, cmd, device, name)
        return L.Stage(FakeProcess(code), SimpleNamespace(close=lambda: None), log)

    return execute, spawn


def fake_execute(failures, calls):

    def run(args, cmd, device, name):
        if "--algo" in cmd:  # the phase-one tool of the repaired RMA
            algo, task, seed = cmd[cmd.index("--algo") + 1], cmd[cmd.index("--task") + 1], int(
                cmd[cmd.index("--seed") + 1])
            directory = args.output_root / "runs" / "rma_fixed" / algo / task / f"seed{seed}"
            (directory / "ckpt").mkdir(parents=True, exist_ok=True)
            (directory / "ckpt" / "expert.pt").write_bytes(f"{algo}:{task}:{seed}".encode())
            (directory / "counters.json").write_text(json.dumps(dict(
                phase1_steps=1_500_000, phase2_steps=0, real_transitions=1_500_000)))
            calls.append((algo, task, seed, "prefetch", "cpu"))
            return 0, Path("fake.log")
        protocol, algo, task, seed = cmd[4], cmd[5], cmd[6], int(cmd[7])
        train = "--train-only" in cmd
        mode = cmd[cmd.index("--eval-mode") + 1] if not train else None
        calls.append((algo, task, seed, "train" if train else mode, device))
        if (algo, task, seed, "train" if train else mode) in failures:
            failures.remove((algo, task, seed, "train" if train else mode))
            return 1, Path("fake.log")
        directory = args.output_root / "runs" / protocol / algo / task / f"seed{seed}"
        (directory / "ckpt").mkdir(parents=True, exist_ok=True)
        if train:
            (directory / "ckpt" / "final.pt").write_bytes(b"checkpoint")
            digest = hashlib.sha256(b"checkpoint").hexdigest()
            # the receipt records the class, not the GPU id
            (directory / "config.json").write_text(json.dumps(
                {"device": "cpu" if device == "cpu" else "cuda"}))
            existing = read_counters(directory)  # the real run keeps phase1_steps
            (directory / "counters.json").write_text(json.dumps(
                dict(existing, real_transitions=L.BUDGET)))
            (directory / "trained.json").write_text(json.dumps(dict(
                protocol=protocol, algo=algo, task=task, train_seed=seed, commit=args.commit,
                real_transitions=L.BUDGET, checkpoint_sha256=digest)))
        else:
            pd.DataFrame({"return": [1.0] * L.EPISODES[task]}).to_parquet(
                directory / f"episodes.{mode}.parquet", index=False)
            trained = json.loads((directory / "trained.json").read_text())
            (directory / f"evaluation.{mode}.json").write_text(json.dumps(dict(
                protocol=protocol, algo=algo, task=task, train_seed=seed, commit=args.commit,
                real_transitions=L.BUDGET, checkpoint_sha256=trained["checkpoint_sha256"],
                eval_mode=mode, eval_grid="test", state="DONE", device="cpu",
                n_eval_episodes=L.EPISODES[task])))
        return 0, Path("fake.log")

    return run


def launcher(tmp_path, **extra):
    args = SimpleNamespace(
        python=Path(sys.executable), output_root=tmp_path, commit="f" * 40, max_cpu=3, slots={},
        later_device="cpu", priorities="P0", selection_file=None, run=True, share=0,
        slice_minutes=30.0, snapshot_every=500_000, group_device=[], code_roots={},
        commits={}, arms=None, arm_device=[])
    for key, value in extra.items():
        setattr(args, key, value)
    return args


def test_the_gate_arms_come_first_and_the_rest_follow(tmp_path):
    jobs = L.formal_plan(launcher(tmp_path, priorities=None))  # every group
    order = []
    for job in jobs:
        if not order or order[-1] != job.priority:
            order.append(job.priority)
    assert order == ["P0", "device", "rma", "P0-rest", "P1", "rma-rest", "seeds", "P2", "P2-gpu",
                     "P1-late", "rma-long"]  # the order that followed the branch II reading of the gate
    first = L.formal_plan(launcher(tmp_path, priorities="P0"))
    assert len(first) == 15 and {job.algo for job in first} == {"attr_plain_pert"}
    assert all(job.modes == ("beta1",) and job.device == "cpu" for job in first)
    assert len(L.formal_plan(launcher(tmp_path, priorities="P0-rest"))) == 30
    assert len(L.formal_plan(launcher(tmp_path, priorities="device"))) == 6
    # phase one of the gate's three seeds does not wait for the DEV selection receipt
    gate = L.formal_plan(launcher(tmp_path, priorities="rma"))
    assert len(gate) == 18 and {job.seed for job in gate} == {0, 1, 2}
    assert all(job.selection is None for job in gate)
    assert all(L.initial_units(job, tmp_path) == [L.unit_for(job, "prefetch")] for job in gate)
    rest = L.formal_plan(launcher(tmp_path, priorities="rma-rest", selection_file=tmp_path / "s.json"))
    assert len(rest) == 12 and {job.seed for job in rest} == {3, 4}
    assert all(job.selection == tmp_path / "s.json" for job in rest)
    long = L.formal_plan(launcher(tmp_path, priorities="rma-long", selection_file=tmp_path / "s.json"))
    assert len(long) == 15 and all(
        L.initial_units(job, tmp_path) == [L.unit_for(job, "train")] for job in long)
    assert [L.GROUP_INDEX[name] for name in ("P0", "device", "rma", "P0-rest")] == [0, 1, 2, 3]


def test_scheduler_trains_then_evaluates_and_isolates_a_failure(tmp_path, monkeypatch, capsys):
    args = launcher(tmp_path, max_cpu=2)
    jobs = L.formal_plan(args)[:5]
    failed = jobs[1]
    failing = (failed.algo, failed.task, failed.seed, "train")
    calls = []
    execute, spawn = fake_tools({failing}, calls)
    monkeypatch.setattr(L, "execute", execute)
    monkeypatch.setattr(L, "spawn", spawn)
    assert L.schedule(args, jobs) == 1
    assert not (failed.directory(tmp_path) / "trained.json").exists()
    for job in jobs[:1] + jobs[2:]:
        assert L.trained(job, tmp_path) and all(L.evaluated(job, tmp_path, m) for m in job.modes)
    assert (tmp_path / "launcher-failures.jsonl").read_text().count(failed.key) == 1
    # a restart with the same code and root completes only what is missing
    calls.clear()
    assert L.schedule(args, jobs) == 0
    assert sorted(calls) == sorted(
        [(failed.algo, failed.task, failed.seed, "train", "cpu"),
         (failed.algo, failed.task, failed.seed, "beta1", "cpu")])  # its only evaluation rule


def test_trained_but_unscored_job_only_needs_its_evaluations(tmp_path, monkeypatch):
    args = launcher(tmp_path)
    jobs = L.formal_plan(args)[:3]
    execute, spawn = fake_tools(set(), [])
    monkeypatch.setattr(L, "execute", execute)
    monkeypatch.setattr(L, "spawn", spawn)
    for job in jobs:
        L.run_unit(args, L.unit_for(job, "train"))
        L.run_unit(args, L.unit_for(job, "eval", job.modes))
    (jobs[0].directory(tmp_path) / "evaluation.beta1.json").unlink()
    units = [L.initial_units(job, tmp_path) for job in jobs]
    assert [u["kind"] for u in units[0]] == ["eval"] and units[0][0]["modes"] == ["beta1"]
    assert units[1] == [] and units[2] == []


def test_arm_must_keep_one_training_device(tmp_path):
    args = launcher(tmp_path)
    job = L.formal_plan(args)[0]
    folder = job.directory(tmp_path)
    folder.mkdir(parents=True)
    (folder / "config.json").write_text(json.dumps({"device": "cuda"}))
    other = L.Job(job.protocol, job.algo, job.task, 1, job.modes, device="cpu")
    assert L.device_conflict(args, other)
    assert L.run_unit(args, L.unit_for(other, "train"))["ok"] is False
    assert L.device_conflict(args, L.Job(job.protocol, job.algo, "hopper", 2, (), device="cuda")) is None


def test_pilot_estimators_and_slot_parsing():
    per_task = {"hopper": 20.0, "halfcheetah": 20.0, "walker2d": 20.0}
    assert L.estimate_batch(per_task, 15) == pytest.approx(3 * L.BUDGET / 20.0 / 3600)  # 3 rounds of 15
    assert L.estimate_batch(per_task, 45) == pytest.approx(L.BUDGET / 20.0 / 3600)
    assert L.parse_slots("0=4,1=4") == {"0": 4, "1": 4}
    assert L.parse_slots("20") == {"cpu": 20}
    for bad in ("a=1", "0=0", "0=4,0=1", "0=4,x=2"):
        with pytest.raises(Exception):
            L.parse_slots(bad)


def test_parked_jobs_take_turns_above_the_cpu_limit(tmp_path, monkeypatch):
    args = launcher(tmp_path, max_cpu=2)
    args.share, args.slice_minutes = 4, 0.0  # rotate at every tick
    jobs = L.formal_plan(args)[:5]
    calls = []
    execute, spawn = fake_tools(set(), calls)
    monkeypatch.setattr(L, "execute", execute)
    monkeypatch.setattr(L, "spawn", spawn)
    seen = {}
    original = L.Stage.park

    def park(self):
        seen[id(self)] = seen.get(id(self), 0) + 1
        original(self)

    monkeypatch.setattr(L.Stage, "park", park)
    assert L.schedule(args, jobs) == 0
    assert all(L.trained(job, tmp_path) for job in jobs)
    assert len(seen) >= 1  # at least one training stage was parked above the limit of two
    assert (tmp_path / "launcher-pids.json").is_file()
    # A fake stage is not really stopped by a park, so it may finish while "parked";
    # the resume path itself is covered with a real process by the preemption test below.
    # a dead scheduler leaves nothing behind: the recorded pids are gone
    assert L.alive(list(json.loads((tmp_path / "launcher-pids.json").read_text())["stages"].values())) == []


def test_stage_park_and_resume_only_touch_its_own_process():
    stage = L.Stage(SimpleNamespace(pid=None, wait=lambda: 0), SimpleNamespace(close=lambda: None), None)
    stage.park()
    assert stage.state == "parked"  # no signal without a real pid
    stage.resume()
    assert stage.state == "active" and stage.served() >= 0.0
    assert stage.wait() == 0


def test_running_stages_of_an_earlier_scheduler_are_adopted(tmp_path, monkeypatch):
    """A restarted scheduler attaches to live stages instead of starting them twice."""
    args = launcher(tmp_path, max_cpu=2)
    jobs = L.formal_plan(args)[:2]
    folder = jobs[0].directory(tmp_path)
    folder.mkdir(parents=True)
    (folder / "config.json").write_text(json.dumps({"device": "cpu"}))
    sleeper = subprocess.Popen(  # stands in for a training process of an earlier scheduler
        [sys.executable, "-c", "import time; time.sleep(4)", "-m", "mujoco_baselines.run.job",
         "sr_attribution", jobs[0].algo, jobs[0].task, str(jobs[0].seed)])
    try:
        (tmp_path / "launcher-pids.json").write_text(json.dumps(
            {"launcher": None, "stages": {f"{jobs[0].key}.train": sleeper.pid}}))
        assert L.live_stages(tmp_path) == {f"{jobs[0].key}.train": sleeper.pid}
        calls = []
        execute, spawn = fake_tools(set(), calls)
        monkeypatch.setattr(L, "execute", execute)
        monkeypatch.setattr(L, "spawn", spawn)
        assert L.schedule(args, jobs) == 1  # the sleeper ends without a receipt: one failure
    finally:
        sleeper.kill()
    started = [call for call in calls if call[3] == "train"]
    assert [call[:3] for call in started] == [(jobs[1].algo, jobs[1].task, jobs[1].seed)]
    failures = [json.loads(line) for line in (tmp_path / "launcher-failures.jsonl").read_text().splitlines()]
    assert [row["job"] for row in failures] == [jobs[0].key]
    assert L.live_stages(tmp_path) == {}  # the pid is gone: nothing is adopted twice


def test_a_live_stage_outside_the_plan_is_refused(tmp_path, monkeypatch):
    args = launcher(tmp_path)
    jobs = L.formal_plan(args)[:1]
    folder = jobs[0].directory(tmp_path)
    folder.mkdir(parents=True)
    (folder / "config.json").write_text("{}")
    sleeper = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(30)",
                                "mujoco_baselines.run.job"])
    try:
        (tmp_path / "launcher-pids.json").write_text(json.dumps(
            {"stages": {"attr_plain.hopper.seed1.train": sleeper.pid}}))
        with pytest.raises(ValueError, match="not in this plan"):
            L.schedule(args, jobs)
    finally:
        sleeper.kill()


def test_a_more_urgent_group_parks_a_lower_priority_training_job(tmp_path, monkeypatch):
    args = launcher(tmp_path, max_cpu=1, priorities="P0,device")
    plan = L.formal_plan(args)
    urgent, background = plan[0], next(job for job in plan if job.priority == "device")
    folder = background.directory(tmp_path)
    folder.mkdir(parents=True)
    (folder / "config.json").write_text(json.dumps({"device": "cpu"}))
    sleeper = subprocess.Popen(  # the background job, already training
        [sys.executable, "-c", "import time; time.sleep(12)", "mujoco_baselines.run.job"])
    try:
        (tmp_path / "launcher-pids.json").write_text(json.dumps(
            {"stages": {f"{background.key}.train": sleeper.pid}}))
        calls = []
        execute, spawn = fake_tools(set(), calls)
        monkeypatch.setattr(L, "execute", execute)
        monkeypatch.setattr(L, "spawn", spawn)
        assert L.schedule(args, [urgent, background]) == 1  # the sleeper leaves no receipt
    finally:
        sleeper.kill()
    assert [(call[0], call[3]) for call in calls if call[3] == "train"] == [(urgent.algo, "train")]
    states = [json.loads(line)["state"] for line in
              (tmp_path / "launcher-state.jsonl").read_text().splitlines()]
    assert "PARKED" in states and states.count("RESUMED") >= 1


def test_training_stages_leave_snapshots_for_sr_arms_only(tmp_path):
    args = launcher(tmp_path)
    plan = L.formal_plan(launcher(tmp_path, priorities="P0,rma", selection_file=tmp_path / "s.json"))
    for job in plan:
        command = L.command(args, job, "train")
        assert ("--snapshot-every" in command) == job.algo.startswith(("sr_", "attr_"))
    fixed = L.formal_plan(launcher(tmp_path, priorities="rma", selection_file=tmp_path / "s.json"))
    assert not any("--snapshot-every" in L.command(args, job, "train") for job in fixed)


def test_one_group_can_wait_for_the_gpus_while_the_others_use_cpus(tmp_path):
    args = launcher(tmp_path, priorities="P1,seeds,P2", later_device="cpu",
                    group_device=["seeds=cuda"])
    jobs = L.formal_plan(args)
    assert {job.device for job in jobs if job.priority == "seeds"} == {"cuda"}
    assert {job.device for job in jobs if job.priority != "seeds"} == {"cpu"}
    with pytest.raises(ValueError, match="choose cpu or cuda"):
        L.formal_plan(launcher(tmp_path, group_device=["seeds=gpu"]))


def test_an_auto_limit_follows_the_quota_and_the_load_of_other_processes(tmp_path, monkeypatch):
    args = launcher(tmp_path, max_cpu="auto", slots={"0": 8})
    (tmp_path / "launcher-control.json").write_text(json.dumps({"max_cpu": "auto"}))
    monkeypatch.setattr(L, "cpu_quota", lambda: 188)
    monkeypatch.setattr(L, "cgroup_cores", lambda window=2.0: 118.0)
    # 118 cores busy, 78 of them this scheduler's: 8 cores stay free and 80% of the rest
    assert L.control(args, 78)[0] == int((188 - 40 - 8) * 0.8)
    monkeypatch.setattr(L, "cgroup_cores", lambda window=2.0: 150.0)
    assert L.control(args, 78)[0] == int((188 - 72 - 8) * 0.8)
    monkeypatch.setattr(L, "cgroup_cores", lambda window=2.0: 400.0)  # a full container
    assert L.control(args, 78)[0] == 0
    args.max_cpu = 60
    monkeypatch.setattr(L, "cgroup_cores", lambda window=2.0: 150.0)
    assert L.control(args, 78)[0] == int((188 - 72 - 8) * 0.8)  # the control file wins
    (tmp_path / "launcher-control.json").unlink()
    assert L.control(args, 78) == (60, {"0": 8}, 0)  # an integer is used as given


def test_a_smaller_limit_parks_the_surplus_and_a_larger_one_resumes_it(tmp_path, monkeypatch):
    args = launcher(tmp_path, max_cpu=3)
    args.slice_minutes = 1e9  # no time-slice rotation: only the limit drives parking
    jobs = L.formal_plan(args)[:3]
    calls, stages = [], []
    execute, spawn = fake_tools(set(), calls)
    original_wait = FakeProcess.wait

    def slow_wait(self):
        time.sleep(22)  # long enough for the scheduler to react to the control file twice
        return self.code

    monkeypatch.setattr(FakeProcess, "wait", slow_wait)
    monkeypatch.setattr(L, "execute", execute)
    monkeypatch.setattr(L, "spawn", spawn)
    real_spawn = L.spawn
    seen = {}

    def tracking_spawn(*a, **k):
        stage = real_spawn(*a, **k)
        seen[stage.log.name] = stage
        return stage

    monkeypatch.setattr(L, "spawn", tracking_spawn)
    # lower the limit once all three stages are running; raise it again afterwards
    changes = []

    def after_three_starts():
        time.sleep(3)  # in force at the five-second tick; back to three before the stages end
        (tmp_path / "launcher-control.json").write_text(json.dumps({"max_cpu": 1}))
        changes.append(time.monotonic())
        time.sleep(9)
        (tmp_path / "launcher-control.json").write_text(json.dumps({"max_cpu": 3}))

    import threading
    thread = threading.Thread(target=after_three_starts); thread.start()
    try:
        assert L.schedule(args, jobs) == 0
    finally:
        thread.join()
    states = [json.loads(line) for line in (tmp_path / "launcher-state.jsonl").read_text().splitlines()]
    parked = [row for row in states if row["state"] == "PARKED" and row.get("reason") == "cpu limit"]
    resumed = [row for row in states if row["state"] == "RESUMED"]
    assert len(parked) == 2 and len(resumed) >= 2  # two parked at the limit of one, then resumed
    assert all(L.trained(job, tmp_path) for job in jobs)


def test_phase_one_runs_before_the_selection_and_phase_two_waits_for_it(tmp_path, monkeypatch):
    args = launcher(tmp_path, max_cpu=3, priorities="rma")
    jobs = L.formal_plan(args)[:4]
    calls = []
    execute, spawn = fake_tools(set(), calls)
    monkeypatch.setattr(L, "execute", execute)
    monkeypatch.setattr(L, "spawn", spawn)
    selection = tmp_path / "rma_fixed_selection.json"
    args.selection_file = selection

    def late_receipt():  # the DEV selection lands after the first phase has been trained
        time.sleep(14)
        selection.write_text("{}")

    import threading
    threading.Thread(target=late_receipt).start()
    assert L.schedule(args, jobs) == 0
    kinds = [(call[0], call[2], call[3]) for call in calls]
    first = [position for position, call in enumerate(calls) if call[3] == "train"]
    assert all(kinds.index((job.algo, job.seed, "prefetch")) < kinds.index((job.algo, job.seed, "train"))
               for job in jobs)  # phase one precedes phase two for every job
    assert first[0] > 2  # and no phase two started before the receipt existed
    assert all(L.trained(job, tmp_path) and L.phase1_done(job, tmp_path) for job in jobs)
    assert not any((job.directory(tmp_path) / "config.json").exists() for job in jobs[:0])


def test_prefetch_stages_rank_with_their_group_not_as_evaluations(tmp_path):
    args = launcher(tmp_path, priorities=None)
    plan = L.formal_plan(args)
    gate = L.unit_for(next(job for job in plan if job.priority == "rma"), "prefetch")
    rest = L.unit_for(next(job for job in plan if job.priority == "rma-rest"), "prefetch")
    behind = L.unit_for(next(job for job in plan if job.priority == "P0-rest"), "train")
    ahead = L.unit_for(next(job for job in plan if job.priority == "device"), "train")
    assert L.rank(ahead, 0) < L.rank(gate, 1) < L.rank(behind, 2) < L.rank(rest, 3)
    assert L.group_rank(rest) > L.group_rank(behind) and L.group_rank(gate) == L.GROUP_INDEX["rma"]


def test_phase_one_processes_are_adopted_even_without_a_pid_file(tmp_path, monkeypatch):
    """A scheduler replaced before it adopted its phase-one stages leaves them running."""
    args = launcher(tmp_path, priorities="rma", max_cpu=1)
    args.selection_file = tmp_path / "selection.json"
    args.selection_file.write_text("{}")  # phase two may start once phase one is trained
    jobs = L.formal_plan(args)[:3]
    orphan = subprocess.Popen(  # started by the earlier scheduler, absent from its pid file
        [sys.executable, "-c", "import time; time.sleep(14)",
         "/somewhere/else/tools/prefetch_rma_phase1.py",  # a full path, as the scheduler starts it
         "--code-root", "/somewhere/frozen", "--output-root", str(tmp_path),
         "--algo", jobs[0].algo, "--task", jobs[0].task, "--seed", str(jobs[0].seed)])
    try:
        (tmp_path / "launcher-pids.json").write_text(json.dumps({"stages": {}}))
        assert L.live_stages(tmp_path) == {f"{jobs[0].key}.prefetch": orphan.pid}
        calls = []
        execute, spawn = fake_tools(set(), calls)
        monkeypatch.setattr(L, "execute", execute)
        monkeypatch.setattr(L, "spawn", spawn)
        assert L.schedule(args, jobs) == 1  # the sleeper ends without an expert: one failure
    finally:
        orphan.kill()
    started = [call for call in calls if call[3] == "prefetch"]
    assert [call[:3] for call in started] == [(job.algo, job.task, job.seed) for job in jobs[1:]]


def test_a_dev_job_is_done_when_its_checkpoint_has_a_receipt(tmp_path):
    (tmp_path / "c.json").write_text(json.dumps(dict(  # a DEV candidate
        batch_size=256, adapter_lr=0.001, history_length=50, context_norm=True, obs_norm=True)))
    job = L.Job("sr_dev", "rma_tuned", "hopper", 100, config=tmp_path / "c.json")
    assert not L.dev_evaluated(job, tmp_path)
    manifest = tmp_path / "reports" / "sr_rma" / "sr_dev.jsonl"
    manifest.parent.mkdir(parents=True)
    scored = job.directory(tmp_path) / "ckpt" / "final.pt"  # the receipt names the scored file
    manifest.write_text(json.dumps(dict(
        state="DONE", algo="rma_tuned", task="hopper", train_seed=100,
        checkpoint=str(scored.relative_to(tmp_path)))) + "\n")
    assert L.dev_evaluated(job, tmp_path)
    assert not L.dev_evaluated(L.Job("sr_dev", "rma_tuned", "hopper", 101, config=tmp_path / "c.json"), tmp_path)


def test_a_throttled_quota_parks_only_the_jobs_the_gate_does_not_need(tmp_path, monkeypatch):
    args = launcher(tmp_path, max_cpu=4, priorities="P0,P0-rest")
    plan = L.formal_plan(args)
    jobs = [next(job for job in plan if job.algo == "attr_plain_pert")] + [
        job for job in plan if job.algo == "attr_plain"][:2] + [
        next(job for job in plan if job.algo == "attr_nopert")]
    monkeypatch.setattr(FakeProcess, "wait", lambda self: (time.sleep(22), self.code)[1])
    calls = []
    execute, spawn = fake_tools(set(), calls)
    monkeypatch.setattr(L, "execute", execute)
    monkeypatch.setattr(L, "spawn", spawn)
    hot, clock = [True], time.monotonic()
    monkeypatch.setattr(L, "throttled_share", lambda previous: (
        (1.0, {}) if hot[0] and time.monotonic() - clock < 9 else (0.0, {})))
    monkeypatch.setattr(L, "GUARD_HOLD_S", 4)
    real_wait = L.wait
    monkeypatch.setattr(L, "wait", lambda futures, timeout, return_when: real_wait(
        futures, 0.5, return_when))  # fast ticks
    assert L.schedule(args, jobs) == 0
    assert all(L.trained(job, tmp_path) for job in jobs)
    states = [json.loads(line) for line in (tmp_path / "launcher-state.jsonl").read_text().splitlines()]
    yielded = {row["job"] for row in states if row.get("reason") == "container quota throttled"}
    gate = {job.key for job in jobs if job.algo == "attr_plain_pert"}
    assert yielded and not (yielded & gate)  # lower-priority jobs gave way, never the gate arm
    assert yielded <= {job.key for job in jobs} - gate
    assert all(any(row["job"] == key and row["state"] == "RESUMED" for row in states) for key in yielded)


def test_one_protocol_can_run_from_a_second_checkout(tmp_path):
    """A tag that had to move sends only its own protocol to the second checkout."""
    second = tmp_path / "second"
    (second / "mujoco_baselines").mkdir(parents=True)
    subprocess.run(["git", "init", "--quiet"], cwd=second, check=True)
    subprocess.run(["git", "-c", "user.name=Test", "-c", "user.email=test@example.invalid",
                    "commit", "--quiet", "--allow-empty", "-m", "second freeze"], cwd=second, check=True)
    args = launcher(tmp_path)
    args.code_roots = {"sr_rma_plus_v2": second}
    args.commits = {"sr_rma_plus_v2": L.git_head(second)}
    plan = L.formal_plan(launcher(tmp_path, priorities="rma,seeds", selection_file=tmp_path / "s.json"))
    plus = next(job for job in plan if job.protocol == "sr_rma_plus_v2")
    fixed = next(job for job in plan if job.protocol == "rma_fixed")
    assert L.code_root(args, plus) == second and L.code_root(args, fixed) == L.ROOT
    assert L.commit_of(args, plus) == L.git_head(second)
    assert L.commit_of(args, fixed) == args.commit  # every other protocol keeps the first


def test_only_named_arms_run_and_one_arm_can_choose_its_device(tmp_path):
    # the output root of the first batch was lost: train again only the arms that had not completed
    args = launcher(tmp_path, priorities=None, arms="attr_nopert,attr_nopriv,attr_labelenc",
                    arm_device=["attr_nopert=cuda", "attr_labelenc=cuda"])
    jobs = L.formal_plan(args)
    assert len(jobs) == 45 and {job.algo for job in jobs} == {
        "attr_nopert", "attr_nopriv", "attr_labelenc"}
    assert [job.priority for job in jobs[:15]] == ["P0-rest"] * 15  # the groups keep their order
    assert {job.device for job in jobs if job.algo == "attr_nopert"} == {"cuda"}
    assert {job.device for job in jobs if job.algo == "attr_labelenc"} == {"cuda"}
    assert {job.device for job in jobs if job.algo == "attr_nopriv"} == {"cpu"}  # untouched
    # the same arms without the filter: only their devices differ
    plain = L.formal_plan(launcher(tmp_path, priorities=None, arms="attr_nopert,attr_labelenc"))
    assert [job.key for job in plain] == [job.key for job in jobs if job.algo != "attr_nopriv"]
    assert {job.device for job in plain} == {"cpu"}
    with pytest.raises(ValueError, match="not in the plan"):
        L.formal_plan(launcher(tmp_path, priorities=None, arms="attr_nopert,attr_nosucharm"))
    with pytest.raises(ValueError, match="choose cpu or cuda"):
        L.formal_plan(launcher(tmp_path, priorities=None, arm_device=["attr_nopert=gpu"]))


def test_the_unstarted_privileged_critic_arm_can_take_the_gpus(tmp_path):
    jobs = L.formal_plan(launcher(tmp_path, priorities="P2,P2-gpu", later_device="cpu",
                                  group_device=["P2-gpu=cuda"]))
    assert {job.device for job in jobs if job.algo == "attr_nopriv"} == {"cuda"}
    assert len([job for job in jobs if job.algo == "attr_nopriv"]) == 15
    assert {job.device for job in jobs if job.algo != "attr_nopriv"} == {"cpu"}


def test_cpu_jobs_and_gpu_jobs_do_not_crowd_each_other_out(tmp_path, monkeypatch):
    """GPU stages are admitted by GPU slots, CPU stages by the CPU budget set aside for them."""
    args = launcher(tmp_path, max_cpu=3, priorities="P2,P2-gpu", later_device="cpu",
                    group_device=["P2-gpu=cuda"])
    args.slots = {"0": 1, "1": 1}  # one GPU slot each: the CPU budget is 3 - 2 = 1
    plan = L.formal_plan(args)
    jobs = ([job for job in plan if job.algo == "attr_nopriv"][:2]
            + [job for job in plan if job.algo == "attr_nopert_nobeta"][:2])
    monkeypatch.setattr(FakeProcess, "wait", lambda self: (time.sleep(12), self.code)[1])
    calls = []
    execute, spawn = fake_tools(set(), calls)
    monkeypatch.setattr(L, "execute", execute)
    monkeypatch.setattr(L, "spawn", spawn)
    assert L.schedule(args, jobs) == 0
    assert all(L.trained(job, tmp_path) for job in jobs)
    started = [call for call in calls if call[3] == "train"]
    assert {call[4] for call in started if call[0] == "attr_nopriv"} == {"0", "1"}
    states = [json.loads(line) for line in (tmp_path / "launcher-state.jsonl").read_text().splitlines()]
    preempted = [row["job"] for row in states if row["state"] == "PARKED" and "for_job" in row]
    assert not [key for key in preempted if key.startswith("attr_nopriv")]  # never for a CPU job


def test_a_parked_gpu_stage_does_not_hold_its_slot_and_is_resumed(tmp_path, monkeypatch):
    """A GPU stage parked by an earlier scheduler is adopted as parked and resumes."""
    args = launcher(tmp_path, max_cpu=3, priorities="P2-gpu", later_device="cpu",
                    group_device=["P2-gpu=cuda"])
    args.slots = {"0": 1, "1": 1}
    plan = L.formal_plan(args)
    jobs = [job for job in plan if job.algo == "attr_nopriv"][:2]
    parked_job, other = jobs
    folder = parked_job.directory(tmp_path)
    folder.mkdir(parents=True)
    (folder / "config.json").write_text(json.dumps({"device": "cuda"}))
    sleeper = subprocess.Popen(  # a phase-two stage of an earlier scheduler, parked
        [sys.executable, "-c", "import time; time.sleep(14)", "-m", "mujoco_baselines.run.job",
         "sr_attribution", parked_job.algo, parked_job.task, str(parked_job.seed)],
        env=dict(os.environ, CUDA_VISIBLE_DEVICES="0"))
    time.sleep(1)
    os.kill(sleeper.pid, signal.SIGSTOP)
    try:
        (tmp_path / "launcher-pids.json").write_text(json.dumps(
            {"stages": {f"{parked_job.key}.train": sleeper.pid}}))
        calls = []
        execute, spawn = fake_tools(set(), calls)
        monkeypatch.setattr(L, "execute", execute)
        monkeypatch.setattr(L, "spawn", spawn)
        assert L.schedule(args, jobs) == 1  # the sleeper ends without a receipt: one failure
    finally:
        sleeper.kill()
    assert [call[4] for call in calls if call[3] == "train"] == ["1"]  # the free GPU, at once
    states = [json.loads(line) for line in (tmp_path / "launcher-state.jsonl").read_text().splitlines()]
    resumed = [row for row in states if row["state"] == "RESUMED" and row["job"] == parked_job.key]
    assert len(resumed) == 1
    unit = dict(device="0", stage=SimpleNamespace(state="parked"))
    active = dict(unit, stage=SimpleNamespace(state="active"))
    assert L.gpu_in_use({"a": unit}) == {} and L.gpu_in_use({"a": active}) == {"0": 1}
