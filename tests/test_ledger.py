"""The machine-wide ledger: all-or-nothing requests, ordering, crash release, and its use.

The ordering tests use threads: ``flock`` locks belong to open files, so two requests of one
process exclude each other exactly as two processes do. The crash tests use real processes
killed with SIGKILL, since only the kernel's release on exit is being tested there.
"""

from __future__ import annotations

import itertools
import json
import os
import signal
import subprocess
import sys
import threading
import time
from collections.abc import Callable, Iterator
from pathlib import Path

import pytest

from expqueue.cli import main
from expqueue.ledger import (
    GIB,
    Grant,
    Ledger,
    LedgerError,
    Request,
    TooBigError,
    Waiter,
    WaitTimeoutError,
    init_ledger,
    load_budget,
    parse_priority,
)
from expqueue.queuefile import QueueError, load_queue
from expqueue.state import RunnerLock, read_state, write_json_atomic
from tests.conftest import Sandbox, py_job

Wait = Callable[..., None]
BUDGET = 'cpu = 4\nmemory = "8G"\ngpu = "30G"\ngpu_device = "32G"\n'
# Appends "<id> <start> <end>" to the file in argv[1] after sleeping argv[3] seconds.
TRACE = (
    "import sys, time; t0 = time.time(); time.sleep(float(sys.argv[3])); "
    "open(sys.argv[1], 'a').write(f'{sys.argv[2]} {{t0}} {time.time()}\\n')"
)
# A separate process that holds units ("hold") or leaves a waiting ticket ("wait").
CHILD = """
import sys, time
from pathlib import Path
from expqueue.ledger import Ledger, Request, Waiter
ledger = Ledger(Path(sys.argv[1]))
request = Request(gpu=int(sys.argv[3]))
if sys.argv[2] == "hold":
    grant = ledger.acquire(request, label="child", timeout=10)
else:
    waiter = Waiter(ledger, request, label="child")
    assert waiter.attempt() is None
print("ready", flush=True)
time.sleep(60)
"""


def make_ledger(directory: Path, config: str = BUDGET) -> Ledger:
    init_ledger(directory)
    (directory / "ledger.toml").write_text(config)
    return Ledger(directory)


@pytest.fixture
def ledger(tmp_path: Path) -> Ledger:
    """A ledger of 4 CPUs, 8 GiB of memory and 30 GiB of GPU (card of 32 GiB)."""
    return make_ledger(tmp_path / "ledger")


@pytest.fixture
def child(ledger: Ledger) -> Iterator[Callable[[str, int], subprocess.Popen[str]]]:
    """Start CHILD processes against ``ledger``; they are killed at the end of the test."""
    procs: list[subprocess.Popen[str]] = []

    def start(mode: str, gpu: int) -> subprocess.Popen[str]:
        proc = subprocess.Popen(
            [sys.executable, "-c", CHILD, str(ledger.directory), mode, str(gpu)],
            stdout=subprocess.PIPE,
            text=True,
        )
        procs.append(proc)
        assert proc.stdout is not None
        assert proc.stdout.readline().strip() == "ready"
        return proc

    yield start
    for proc in procs:
        proc.kill()
        proc.wait()


def free_gpu(ledger: Ledger) -> int:
    return int(ledger.snapshot()["free"]["gpu"])


# --- budget and requests ----------------------------------------------------------------------


def test_budget_from_ledger_toml(tmp_path: Path) -> None:
    ledger = make_ledger(
        tmp_path / "l",
        BUDGET + '[[fixed]]\nname = "encoder"\ngpu = "2.3G"\n[[fixed]]\nname = "api"\ncpu = 1\n',
    )
    budget = ledger.budget()
    assert (budget.total("cpu"), budget.total("memory"), budget.total("gpu")) == (4, 8, 30)
    # a fixed holder's size is rounded up to whole units and taken out of the budget
    assert budget.available() == {"cpu": 3, "memory": 8, "gpu": 27}
    assert budget.gpu_device_bytes == 32 * GIB
    snap = ledger.snapshot()
    assert snap["fixed"] == [
        {"name": "encoder", "cpu": 0, "memory": 0, "gpu": 3},
        {"name": "api", "cpu": 1, "memory": 0, "gpu": 0},
    ]
    assert snap["free"] == {"cpu": 3, "memory": 8, "gpu": 27}


def test_default_budget_keeps_the_gpu_below_32_gib(tmp_path: Path) -> None:
    (tmp_path / "l").mkdir()
    budget = load_budget(tmp_path / "l")
    assert 0 < budget.gpu < 32
    assert budget.gpu_device_bytes == 32 * GIB
    assert budget.cpu >= 1


@pytest.mark.parametrize(
    ("config", "message"),
    [
        ("cpus = 4\n", "unknown key"),
        ('gpu = "lots"\n', "gpu"),
        ("cpu = -1\n", "cpu"),
        ("cpu = [\n", "Invalid"),
        ("[[fixed]]\ngpu = '1G'\n", "name is required"),
        ("[[fixed]]\nname = 'x'\nvram = '1G'\n", "unknown key"),
        ("fixed = 3\n", "[[fixed]]"),
    ],
)
def test_invalid_budget(tmp_path: Path, config: str, message: str) -> None:
    (tmp_path / "ledger.toml").write_text(config)
    with pytest.raises(LedgerError, match=message.replace("[", r"\[")):
        load_budget(tmp_path)


def test_ledger_directory_must_exist(tmp_path: Path) -> None:
    with pytest.raises(LedgerError, match="expq ledger init"):
        Ledger(tmp_path / "missing")


def test_an_invalid_edit_keeps_the_last_valid_budget(ledger: Ledger) -> None:
    (ledger.directory / "ledger.toml").write_text("cpu = 'many'\n")
    assert ledger.budget().allocatable("gpu") == 30


def test_request_sizes_and_priorities() -> None:
    assert Request.for_job(2, 1, 24 * GIB) == Request(2, 1, 24)  # rounded up to whole GiB
    assert Request.for_job(1, None, None) == Request(1, 0, 0)
    assert Request(1, 2, 24).describe() == "1 CPU, 2 GiB memory, 24 GiB GPU"
    assert Request().describe() == "nothing"
    assert parse_priority("production") > parse_priority("dev") == 0
    assert parse_priority("7") == 7
    with pytest.raises(LedgerError, match="priority"):
        parse_priority("urgent")


def test_a_request_above_the_budget_is_refused(ledger: Ledger) -> None:
    with pytest.raises(TooBigError, match="31 gpu > 30"):
        ledger.acquire(Request(gpu=31))
    assert not list(ledger.tickets_dir.glob("*.json"))


def test_gpu_fraction_is_the_grant_over_the_card(ledger: Ledger) -> None:
    grant = ledger.acquire(Request(gpu=24))
    assert grant.gpu_fraction == "0.7500"
    assert grant.gpu_bytes == 24 * GIB
    grant.release()
    grant.release()  # idempotent


# --- all or nothing, ordering -------------------------------------------------------------


def test_a_request_takes_all_its_units_or_none(ledger: Ledger) -> None:
    first = ledger.acquire(Request(cpu=1, gpu=20), label="first")
    waiter = Waiter(ledger, Request(cpu=1, gpu=20), label="second")
    assert waiter.attempt() is None
    snap = ledger.snapshot()
    # the waiting request holds nothing: the 10 free units stay free, its CPU is not taken
    assert snap["free"]["gpu"] == 10
    assert snap["free"]["cpu"] == 3
    assert [h["label"] for h in snap["holders"]] == ["first"]
    assert [w["label"] for w in snap["waiting"]] == ["second"]
    first.release()
    grant = waiter.attempt()
    assert grant is not None
    assert len(grant.units["gpu"]) == 20
    assert not list(ledger.tickets_dir.glob("*.json"))  # the ticket is gone once served
    grant.release()
    assert free_gpu(ledger) == 30


def test_two_requests_of_two_thirds_never_deadlock(ledger: Ledger) -> None:
    in_use, peak, done = [0], [0], []
    lock = threading.Lock()
    start = threading.Barrier(2)

    def worker(name: str) -> None:
        start.wait()
        for _ in range(5):
            grant = ledger.acquire(
                Request(gpu=20), label=name, poll=0.005, max_poll=0.02, timeout=20
            )
            with lock:
                in_use[0] += 20
                peak[0] = max(peak[0], in_use[0])
            time.sleep(0.02)
            with lock:
                in_use[0] -= 20
            grant.release()
        done.append(name)

    threads = [threading.Thread(target=worker, args=(n,)) for n in ("a", "b")]
    t0 = time.monotonic()
    for t in threads:
        t.start()
    for t in threads:
        t.join(30)
    assert sorted(done) == ["a", "b"]  # both finished: no deadlock, no timeout
    assert peak[0] == 20  # never both at once
    assert time.monotonic() - t0 < 15
    assert free_gpu(ledger) == 30


def test_a_24_slot_request_is_served_under_a_stream_of_small_jobs(ledger: Ledger) -> None:
    stop = threading.Event()
    served = [0]

    def small() -> None:
        while not stop.is_set():
            grant = ledger.acquire(Request(gpu=3), poll=0.005, max_poll=0.02, timeout=20)
            served[0] += 1
            time.sleep(0.05)
            grant.release()

    threads = [threading.Thread(target=small) for _ in range(6)]  # up to 18 of 30 busy
    for t in threads:
        t.start()
    try:
        time.sleep(0.3)
        before = served[0]
        t0 = time.monotonic()
        big = ledger.acquire(Request(gpu=24), label="big", poll=0.005, max_poll=0.02, timeout=10)
        waited = time.monotonic() - t0
        big.release()
    finally:
        stop.set()
        for t in threads:
            t.join(30)
    assert before > 6  # the stream was flowing when the large request arrived
    assert waited < 3.0  # bounded: a few small holds, not "whenever the stream pauses"


def test_the_head_reserves_what_it_needs(ledger: Ledger) -> None:
    holder = ledger.acquire(Request(gpu=20))
    big = Waiter(ledger, Request(gpu=24), label="big")
    assert big.attempt() is None
    # 10 GPU units are free, but they are the head's: a later small request does not get them
    small = Waiter(ledger, Request(gpu=2), label="small")
    assert small.attempt() is None
    assert small.ahead == 1
    # a request that needs nothing the head waits for is served at once (backfilling)
    cpu_only = Waiter(ledger, Request(cpu=1, memory=2), label="cpu")
    grant = cpu_only.attempt()
    assert grant is not None
    holder.release()
    # 30 free: the head's 24 are set aside for it, and the small request fits in the 6 left
    small_grant = small.attempt()
    assert small_grant is not None
    big_grant = big.attempt()
    assert big_grant is not None
    for g in (grant, big_grant, small_grant):
        g.release()


def test_a_production_request_passes_a_waiting_dev_one(ledger: Ledger) -> None:
    holder = ledger.acquire(Request(gpu=30))
    dev = Waiter(ledger, Request(gpu=20), priority=parse_priority("dev"), label="dev")
    assert dev.attempt() is None
    prod = Waiter(ledger, Request(gpu=20), priority=parse_priority("production"), label="prod")
    assert prod.attempt() is None
    assert prod.ahead == 0  # it arrived later but is first
    assert [w["label"] for w in ledger.snapshot()["waiting"]] == ["prod", "dev"]
    holder.release()
    assert dev.attempt() is None
    prod_grant = prod.attempt()
    assert prod_grant is not None
    assert dev.attempt() is None
    prod_grant.release()
    dev_grant = dev.attempt()
    assert dev_grant is not None
    dev_grant.release()


def test_wait_timeout_withdraws_the_ticket(ledger: Ledger) -> None:
    holder = ledger.acquire(Request(gpu=30))
    with pytest.raises(WaitTimeoutError):
        ledger.acquire(Request(gpu=1), timeout=0.1, poll=0.01)
    assert not list(ledger.tickets_dir.glob("*.json"))
    holder.release()


def test_lowering_the_budget_counts_units_held_above_it(ledger: Ledger) -> None:
    holder = ledger.acquire(Request(gpu=20))
    (ledger.directory / "ledger.toml").write_text(BUDGET.replace('"30G"', '"16G"'))
    assert free_gpu(ledger) == 0  # 20 units still held, more than the new budget
    with pytest.raises(TooBigError):
        Waiter(ledger, Request(gpu=20)).attempt()
    holder.release()
    assert free_gpu(ledger) == 16


# --- crash release --------------------------------------------------------------------------


def test_a_killed_holders_units_are_released(
    ledger: Ledger, child: Callable[[str, int], subprocess.Popen[str]]
) -> None:
    proc = child("hold", 30)
    snap = ledger.snapshot()
    assert snap["free"]["gpu"] == 0
    assert [h["label"] for h in snap["holders"]] == ["child"]
    proc.send_signal(signal.SIGKILL)
    proc.wait()
    grant = ledger.acquire(Request(gpu=30), timeout=5)  # no cleanup needed: the kernel did it
    assert ledger.snapshot()["holders"][0]["pid"] == os.getpid()  # the dead holder's record dropped
    grant.release()


def test_a_dead_waiters_ticket_is_dropped(
    ledger: Ledger, child: Callable[[str, int], subprocess.Popen[str]]
) -> None:
    holder = ledger.acquire(Request(gpu=30))
    proc = child("wait", 30)  # first in line
    mine = Waiter(ledger, Request(gpu=30))
    assert mine.attempt() is None
    assert mine.ahead == 1
    proc.send_signal(signal.SIGKILL)
    proc.wait()
    holder.release()
    grant = mine.attempt()  # the dead ticket at the head no longer reserves anything
    assert grant is not None
    assert not list(ledger.tickets_dir.glob("*.json"))
    grant.release()


# --- the queue file -------------------------------------------------------------------------


def test_queue_cpus_and_gpu(sandbox: Sandbox) -> None:
    sandbox.write([py_job("a", "pass"), py_job("b", "pass", cpus=2, gpu="24G")])
    q = load_queue(sandbox.queue)
    assert (q.job("a").cpus, q.job("a").gpu_bytes) == (1, None)
    assert (q.job("b").cpus, q.job("b").gpu_bytes) == (2, 24 * GIB)
    # scheduling keys do not change the job's definition
    sandbox.write([py_job("a", "pass", gpu="1G"), py_job("b", "pass")])
    assert load_queue(sandbox.queue).job("a").spec_hash == q.job("a").spec_hash
    for bad, message in (
        (py_job("a", "pass", cpus=0), "cpus"),
        (py_job("a", "pass", cpus=True), "cpus"),
        (py_job("a", "pass", gpu="24"), "gpu"),
        (py_job("a", "pass", "{gpu_fraction}"), "declares no gpu"),
    ):
        sandbox.write([bad])
        with pytest.raises(QueueError, match=message):
            load_queue(sandbox.queue)


def test_defaults_cpus_and_gpu(sandbox: Sandbox) -> None:
    sandbox.write([py_job("a", "pass")])
    text = sandbox.queue.read_text().replace("[defaults]\n", '[defaults]\ncpus = 2\ngpu = "1G"\n')
    sandbox.queue.write_text(text)
    job = load_queue(sandbox.queue).job("a")
    assert (job.cpus, job.gpu_bytes) == (2, GIB)


# --- the runner -----------------------------------------------------------------------------

# Writes the cap variables it sees and its argv to argv[1] as JSON.
SHOW_CAP = (
    "import json, os, sys; json.dump({'env': {k: v for k, v in os.environ.items() "
    "if k.startswith('EXPQ_')}, 'argv': sys.argv[2:]}, open(sys.argv[1], 'w'))"
)


def test_a_job_gets_its_cap(sandbox: Sandbox, ledger: Ledger, tmp_path: Path) -> None:
    out = tmp_path / "cap.json"
    sandbox.write(
        [
            py_job(
                "vllm",
                SHOW_CAP,
                str(out),
                "--gpu-memory-utilization",
                "{gpu_fraction}",
                "{gpu_mib}",
                "{cpus}",
                cpus=2,
                memory="1500M",
                gpu="24G",
                env={"EXPQ_GPU_FRACTION": "1.0"},  # the queue cannot raise its own cap
            )
        ]
    )
    args = ["--ledger-dir", str(ledger.directory), *sandbox.args("run", "--priority", "production")]
    assert main(args) == 0
    seen = json.loads(out.read_text())
    assert seen["argv"] == ["--gpu-memory-utilization", "0.7500", "24576", "2"]
    env = seen["env"]
    assert env["EXPQ_CPUS"] == "2"
    assert env["EXPQ_MEMORY_BYTES"] == str(2 * GIB)  # whole GiB, as granted
    assert env["EXPQ_GPU_MEMORY_BYTES"] == str(24 * GIB)
    assert env["EXPQ_GPU_MEMORY_MIB"] == "24576"
    assert env["EXPQ_GPU_FRACTION"] == "0.7500"
    resources = sandbox.job_meta("vllm")["resources"]
    assert resources["request"] == {"cpu": 2, "memory": 2, "gpu": 24}
    assert resources["priority"] == 10
    assert len(resources["units"]["gpu"]) == 24
    assert free_gpu(ledger) == 30  # released when the job ended


def test_without_a_ledger_a_job_still_learns_its_cap(sandbox: Sandbox, tmp_path: Path) -> None:
    out = tmp_path / "cap.json"
    sandbox.write([py_job("a", SHOW_CAP, str(out), memory="1500M")])
    assert main(sandbox.args("run")) == 0
    env = json.loads(out.read_text())["env"]
    assert env["EXPQ_CPUS"] == "1"
    assert env["EXPQ_MEMORY_BYTES"] == str(1500 * 2**20)
    assert "EXPQ_GPU_FRACTION" not in env
    assert sandbox.job_meta("a")["resources"]["ledger"] is None


def test_a_gpu_job_needs_a_ledger(sandbox: Sandbox, capsys: pytest.CaptureFixture[str]) -> None:
    sandbox.write([py_job("a", "pass"), py_job("g", "pass", gpu="4G")])
    assert main(sandbox.args("run")) == 2
    assert "EXPQ_LEDGER_DIR" in capsys.readouterr().err
    assert read_state(sandbox.paths)["jobs"] == {}
    assert main(sandbox.args("run", "--only", "a")) == 0


def test_a_job_above_the_ledger_budget_fails_without_starting(
    sandbox: Sandbox, ledger: Ledger
) -> None:
    sandbox.write([py_job("huge", "pass", gpu="31G"), py_job("small", "pass")])
    assert main(["--ledger-dir", str(ledger.directory), *sandbox.args("run")]) == 1
    jobs = read_state(sandbox.paths)["jobs"]
    assert jobs["huge"]["status"] == "failed"
    assert "exceeds the ledger's budget" in jobs["huge"]["reason"]
    assert jobs["small"]["status"] == "done"


def test_a_missing_ledger_directory_is_an_error(
    sandbox: Sandbox, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    sandbox.write([py_job("a", "pass")])
    monkeypatch.setenv("EXPQ_LEDGER_DIR", str(tmp_path / "nowhere"))
    assert main(sandbox.args("run")) == 2
    monkeypatch.setenv("EXPQ_PRIORITY", "urgent")
    monkeypatch.delenv("EXPQ_LEDGER_DIR")
    assert main(sandbox.args("run")) == 2


def spans(trace: Path) -> list[tuple[str, float, float]]:
    rows = map(str.split, trace.read_text().splitlines())
    return [(r[0], float(r[1]), float(r[2])) for r in rows]


def test_two_runners_share_the_machine_wide_cpus(
    sandbox: Sandbox, tmp_path: Path, wait_for: Wait
) -> None:
    # One CPU for the whole machine: the jobs of two projects never overlap.
    ledger = make_ledger(tmp_path / "ledger", 'cpu = 1\nmemory = "4G"\ngpu = "4G"\n')
    trace = tmp_path / "trace.txt"
    sandbox.write([py_job(f"a{i}", TRACE, str(trace), f"a{i}", "0.3") for i in range(2)])
    other = Sandbox(tmp_path / "repo2", tmp_path / "results2", tmp_path / "repo2" / "queue.toml")
    other.root.mkdir()
    other.write([py_job(f"b{i}", TRACE, str(trace), f"b{i}", "0.3") for i in range(2)])
    runner2 = subprocess.Popen(
        [sys.executable, "-m", "expqueue", "--ledger-dir", str(ledger.directory),
         *other.args("run")],
        stdout=subprocess.DEVNULL,
    )  # fmt: skip
    try:
        assert main(["--ledger-dir", str(ledger.directory), *sandbox.args("run")]) == 0
        assert runner2.wait(30) == 0
    finally:
        runner2.kill()
    rows = sorted(spans(trace), key=lambda r: r[1])
    assert {r[0] for r in rows} == {"a0", "a1", "b0", "b1"}
    for (_, _, end), (_, start, _) in itertools.pairwise(rows):
        assert end <= start + 0.01  # never two jobs at once on the machine


def test_units_outlive_a_crashed_runner_until_its_job_ends(
    sandbox: Sandbox, ledger: Ledger, tmp_path: Path, wait_for: Wait
) -> None:
    marker = tmp_path / "started"
    code = "import pathlib, sys, time; pathlib.Path(sys.argv[1]).touch(); time.sleep(60)"
    sandbox.write([py_job("long", code, str(marker), gpu="4G")], timeout="2m")
    runner = subprocess.Popen(
        [sys.executable, "-m", "expqueue", "--ledger-dir", str(ledger.directory),
         *sandbox.args("run")],
        stdout=subprocess.DEVNULL,
    )  # fmt: skip
    try:
        wait_for(marker.exists, what="the job to start")
        runner.send_signal(signal.SIGKILL)
        runner.wait()
        # the runner is gone, its job is not: the job's units stay taken
        assert free_gpu(ledger) == 26
        pid = read_state(sandbox.paths)["jobs"]["long"]["pid"]
        os.killpg(pid, signal.SIGKILL)
        wait_for(lambda: free_gpu(ledger) == 30, what="the units to be released")
    finally:
        runner.kill()


def test_a_v010_state_resumes_under_a_ledger(sandbox: Sandbox, ledger: Ledger) -> None:
    sandbox.write([py_job("a", "pass"), py_job("b", "pass")])
    # A state file as v0.1.0 writes it: a done job and one interrupted by a dead runner.
    write_json_atomic(
        sandbox.paths.state_file,
        {
            "version": 1,
            "jobs": {
                "a": {"status": "done", "attempts": 1},
                "b": {"status": "running", "attempts": 1, "pid": None, "boot_id": None},
            },
        },
    )
    assert main(["--ledger-dir", str(ledger.directory), *sandbox.args("run")]) == 0
    jobs = read_state(sandbox.paths)["jobs"]
    assert jobs["a"]["attempts"] == 1  # not rerun
    assert (jobs["b"]["status"], jobs["b"]["attempts"]) == ("done", 2)


# --- run-once ------------------------------------------------------------------------------


def test_run_once_reruns_a_done_job(sandbox: Sandbox, ledger: Ledger) -> None:
    sandbox.write([py_job("tick", "pass", gpu="2G"), py_job("other", "pass")])
    base = ["--ledger-dir", str(ledger.directory)]
    assert main([*base, *sandbox.args("run-once", "tick")]) == 0
    assert main([*base, *sandbox.args("run-once", "tick", "--wait", "0.001s")]) == 0
    jobs = read_state(sandbox.paths)["jobs"]
    assert (jobs["tick"]["status"], jobs["tick"]["attempts"]) == ("done", 2)
    assert "other" not in jobs  # only the named job ran
    assert (sandbox.results / "tick" / "attempts" / "1").is_dir()


def test_run_once_gives_up_after_its_wait(sandbox: Sandbox, ledger: Ledger) -> None:
    sandbox.write([py_job("tick", "pass", gpu="2G")])
    holder = ledger.acquire(Request(gpu=30))
    base = ["--ledger-dir", str(ledger.directory)]
    t0 = time.monotonic()
    assert main([*base, *sandbox.args("run-once", "tick", "--wait", "0.3s")]) == 6
    assert time.monotonic() - t0 < 5
    assert read_state(sandbox.paths)["jobs"] == {}  # the job's record is untouched
    assert not list(ledger.tickets_dir.glob("*.json"))  # and its ticket withdrawn
    holder.release()


def test_run_once_waits_for_the_runner_lock(sandbox: Sandbox, wait_for: Wait) -> None:
    sandbox.write([py_job("tick", "pass")])
    lock = RunnerLock(sandbox.paths)
    lock.acquire()
    assert main(sandbox.args("run-once", "tick", "--wait", "0.2s")) == 3
    timer = threading.Timer(0.3, lock.release)
    timer.start()
    assert main(sandbox.args("run-once", "tick", "--wait", "10s")) == 0
    timer.join()


def test_run_once_refusals_and_outcomes(
    sandbox: Sandbox, capsys: pytest.CaptureFixture[str]
) -> None:
    sandbox.write(
        [
            py_job("fails", "import sys; sys.exit(3)"),
            py_job("needs", "pass", after=["fails"]),
            py_job("gpu", "pass", gpu="1G"),
        ]
    )
    assert main(sandbox.args("run-once", "nope")) == 2
    assert main(sandbox.args("run-once", "gpu")) == 2  # gpu without a ledger
    assert main(sandbox.args("run-once", "fails", "--wait", "-")) == 2
    assert main(sandbox.args("run-once", "fails", "--nice", "40")) == 2
    assert main(sandbox.args("run-once", "fails")) == 1
    assert main(sandbox.args("run-once", "needs")) == 5  # its 'after' job is not done
    assert main(sandbox.args("skip", "needs")) == 0
    capsys.readouterr()
    assert main(sandbox.args("run-once", "needs")) == 2
    assert "skipped" in capsys.readouterr().err


# --- the ledger command ---------------------------------------------------------------------


def test_ledger_command(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    directory = tmp_path / "shared" / "ledger"
    assert main(["ledger"]) == 2  # no ledger set
    assert main(["--ledger-dir", str(directory), "ledger", "init"]) == 0
    assert "created" in capsys.readouterr().out
    assert directory.stat().st_mode & 0o070 == 0o070  # the group may use it
    assert (directory / "ledger.toml").exists()
    assert len(list((directory / "gpu").iterdir())) == 28
    assert main(["--ledger-dir", str(directory), "ledger", "init"]) == 0  # idempotent
    grant: Grant = Ledger(directory).acquire(Request(cpu=1, gpu=4), label="holder-job")
    waiter = Waiter(Ledger(directory), Request(gpu=28), label="waiting-job")
    assert waiter.attempt() is None
    capsys.readouterr()
    assert main(["--ledger-dir", str(directory), "ledger"]) == 0
    out = capsys.readouterr().out
    assert "holder-job" in out and "waiting-job" in out
    assert main(["--ledger-dir", str(directory), "ledger", "--json"]) == 0
    snap = json.loads(capsys.readouterr().out)
    assert snap["held"]["gpu"] == 4
    assert snap["free"]["gpu"] == 24
    waiter.cancel()
    grant.release()
    assert main(["--ledger-dir", str(directory), "ledger"]) == 0
    assert "nobody waiting" in capsys.readouterr().out
    assert main(["--ledger-dir", str(directory), "ledger", "init", "--group", "no-such-g"]) == 2


def test_stop_while_waiting_for_the_ledger(sandbox: Sandbox, ledger: Ledger) -> None:
    sandbox.write([py_job("a", "pass", gpu="2G")])
    holder = ledger.acquire(Request(gpu=30))
    timer = threading.Timer(0.3, main, args=(sandbox.args("stop"),))
    timer.start()
    assert main(["--ledger-dir", str(ledger.directory), *sandbox.args("run")]) == 4
    timer.join()
    assert not list(ledger.tickets_dir.glob("*.json"))  # the ticket was withdrawn
    holder.release()
