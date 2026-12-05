"""Machine-wide ledgers: the CPUs, memory and GPU memory shared by every runner on a machine.

Each runner's 50 % cap counts only its own jobs, so two runners with different results
directories would take the whole machine. A ledger is one directory that every runner of the
machine points at (``--ledger-dir`` or ``$EXPQ_LEDGER_DIR``), whatever its user or project::

    <ledger>/ledger.toml       the budget (optional, defaults below)
    <ledger>/alloc.lock        the allocation lock, held only while a request is decided
    <ledger>/cpu/000 ...       one unit file per CPU of the budget
    <ledger>/memory/000 ...    one unit file per GiB of host memory
    <ledger>/gpu/000 ...       one unit file per GiB of GPU memory
    <ledger>/tickets/*.json    the requests waiting for their turn
    <ledger>/holders/*.json    who holds what (for ``expq ledger``)

**Units are lock files.** A holder keeps one ``flock`` per unit it was granted (``fcntl.flock``:
per open file, so two requests of one process exclude each other too). The kernel drops the
locks when the last process holding them exits, so a crashed holder's units are free again
without anyone cleaning up. The runner passes its unit descriptors to the job, so a job
orphaned by a crashed runner keeps its units until the job itself ends.

**A request is all or nothing.** Taking units one at a time is hold-and-wait: two jobs that
each need two thirds of the GPU could each hold part of it and wait for the rest forever. A
request takes the allocation lock, tries every unit with a non-blocking lock, keeps the ones
it needs only if *all* of them are free and it is its turn, releases the rest and the
allocation lock, and otherwise backs off and tries again.

**Order comes from tickets, not from the locks** (``flock`` has no queue). A request that
cannot be served at once leaves a ticket, itself locked by its owner, so a ticket whose owner
died is detected and dropped. Tickets are ordered by priority (``production`` before
``dev``), then by arrival. The ticket at the head **reserves** what it needs out of what is
free: later requests only get what is left after that reservation, so a stream of small jobs
cannot keep refilling the units a large request is waiting for. Requests behind the head that
fit in what is left start at once (backfilling).

**Fixed holders.** Long-lived users outside any queue (a server that keeps a model loaded)
are declared in ``ledger.toml`` as ``[[fixed]]`` entries; their units are subtracted from the
budget. Budget (all optional)::

    cpu = 8                  # CPUs (default: half of the machine's)
    memory = "30G"           # host memory (default: half of the physical memory)
    gpu = "28G"              # GPU memory handed out (default 28G: below a 32 GB card, since
                             # a desktop OS or WSL2 keeps part of the VRAM)
    gpu_device = "32G"       # the card's total memory, for EXPQ_GPU_FRACTION (default 32G)

    [[fixed]]
    name = "query-encoder"
    gpu = "3G"

Each job is told its cap in its environment (``EXPQ_CPUS``, ``EXPQ_MEMORY_BYTES``,
``EXPQ_GPU_MEMORY_BYTES``, ``EXPQ_GPU_MEMORY_MIB``, ``EXPQ_GPU_FRACTION``) and enforces it
itself: ``EXPQ_GPU_FRACTION`` is what ``vllm serve --gpu-memory-utilization`` and
``torch.cuda.set_per_process_memory_fraction`` take. Nothing here reads the GPU: the ledger
is accounting that every cooperating program follows.
"""

from __future__ import annotations

import contextlib
import fcntl
import grp
import json
import math
import os
import random
import secrets
import time
import tomllib
from collections.abc import Iterator
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from expqueue.queuefile import QueueError, parse_size

GIB = 2**30
MIB = 2**20
RESOURCES = ("cpu", "memory", "gpu")
# Environment variable naming the ledger directory when ``--ledger-dir`` is not given.
LEDGER_DIR_ENV = "EXPQ_LEDGER_DIR"
# Environment variable with the default priority of a runner (a name or an integer).
PRIORITY_ENV = "EXPQ_PRIORITY"
PRIORITIES = {"production": 10, "dev": 0}
DEFAULT_GPU_BUDGET = 28 * GIB
DEFAULT_GPU_DEVICE = 32 * GIB
CAPACITY_SHARE = 0.5
CONFIG_NAME = "ledger.toml"
# How long a request waits for the allocation lock before it counts as "not this time".
ALLOC_LOCK_WAIT_S = 10.0
_CONFIG_KEYS = {"cpu", "memory", "gpu", "gpu_device", "fixed"}
_FIXED_KEYS = {"name", "cpu", "memory", "gpu"}
_DIR_MODE = 0o2775  # group-writable, setgid: files keep the directory's group
_FILE_MODE = 0o664

CONFIG_TEMPLATE = """\
# Budget of the machine-wide ledger of expqueue. Every key is optional.
# cpu = 8              # CPUs (default: half of the machine's)
# memory = "30G"       # host memory (default: half of the physical memory)
# gpu = "28G"          # GPU memory handed out, in units of 1 GiB (default 28G)
# gpu_device = "32G"   # the card's total memory, for EXPQ_GPU_FRACTION (default 32G)

# Long-lived holders outside any queue; their units are subtracted from the budget.
# [[fixed]]
# name = "model-server"
# gpu = "3G"
"""


class LedgerError(ValueError):
    """The ledger directory or its configuration is unusable, or a request cannot be served."""


class TooBigError(LedgerError):
    """A request exceeds the whole budget: it could never be served."""


class WaitTimeoutError(LedgerError):
    """A request was not served before its deadline."""


def cpu_count() -> int:
    """CPUs this process may run on (the affinity mask where the OS has one), at least 1."""
    if hasattr(os, "sched_getaffinity"):
        return max(1, len(os.sched_getaffinity(0)))
    return max(1, os.cpu_count() or 1)


def physical_memory() -> int | None:
    """Physical memory in bytes (``sysconf``), or None where it cannot be read."""
    try:
        return int(os.sysconf("SC_PAGE_SIZE")) * int(os.sysconf("SC_PHYS_PAGES"))
    except (ValueError, OSError, AttributeError):
        return None


def ledger_dir_from_env() -> Path | None:
    """``$EXPQ_LEDGER_DIR`` if set and non-empty, else None (no ledger: per-runner caps)."""
    env = os.environ.get(LEDGER_DIR_ENV)
    return Path(env).expanduser() if env else None


def parse_priority(value: str) -> int:
    """``production`` (10), ``dev`` (0) or an integer; higher is served first."""
    text = value.strip()
    if text in PRIORITIES:
        return PRIORITIES[text]
    try:
        return int(text)
    except ValueError:
        raise LedgerError(
            f"priority must be one of {sorted(PRIORITIES)} or an integer, got {value!r}"
        ) from None


def priority_from_env() -> int:
    """``$EXPQ_PRIORITY`` parsed by :func:`parse_priority`; ``dev`` (0) when unset."""
    env = os.environ.get(PRIORITY_ENV)
    return parse_priority(env) if env else PRIORITIES["dev"]


@dataclass(frozen=True)
class Request:
    """Units asked for: CPUs, GiB of host memory, GiB of GPU memory."""

    cpu: int = 0
    memory: int = 0
    gpu: int = 0

    @classmethod
    def for_job(cls, cpus: int, memory_bytes: int | None, gpu_bytes: int | None) -> Request:
        """The units of a job: its CPUs, and its memory and GPU estimates rounded up to GiB."""
        return cls(
            cpus,
            math.ceil(memory_bytes / GIB) if memory_bytes else 0,
            math.ceil(gpu_bytes / GIB) if gpu_bytes else 0,
        )

    def get(self, resource: str) -> int:
        """Units of ``resource`` (one of :data:`RESOURCES`)."""
        return int(getattr(self, resource))

    def as_dict(self) -> dict[str, int]:
        """``{"cpu": n, "memory": n, "gpu": n}``."""
        return {r: self.get(r) for r in RESOURCES}

    def fits(self, available: dict[str, int]) -> bool:
        """True if every resource of the request is within ``available``."""
        return all(self.get(r) <= available[r] for r in RESOURCES)

    def describe(self) -> str:
        """``1 CPU, 2 GiB memory, 24 GiB GPU`` (zero resources left out)."""
        parts = [f"{self.cpu} CPU"] if self.cpu else []
        if self.memory:
            parts.append(f"{self.memory} GiB memory")
        if self.gpu:
            parts.append(f"{self.gpu} GiB GPU")
        return ", ".join(parts) or "nothing"


@dataclass(frozen=True)
class Budget:
    """Units of each resource on the machine, the fixed holders and the GPU's total memory."""

    cpu: int
    memory: int
    gpu: int
    gpu_device_bytes: int = DEFAULT_GPU_DEVICE
    fixed: tuple[tuple[str, Request], ...] = ()

    def total(self, resource: str) -> int:
        """Units of ``resource`` in the budget, fixed holders included."""
        return int(getattr(self, resource))

    def allocatable(self, resource: str) -> int:
        """Units of ``resource`` the ledger hands out: the budget less the fixed holders."""
        return max(0, self.total(resource) - sum(req.get(resource) for _, req in self.fixed))

    def available(self) -> dict[str, int]:
        """:meth:`allocatable` for every resource."""
        return {r: self.allocatable(r) for r in RESOURCES}

    def check(self, request: Request) -> None:
        """Raise :class:`TooBigError` if ``request`` exceeds what the ledger hands out."""
        over = [
            f"{request.get(r)} {r} > {self.allocatable(r)}"
            for r in RESOURCES
            if request.get(r) > self.allocatable(r)
        ]
        if over:
            raise TooBigError(
                f"request ({request.describe()}) exceeds the ledger's budget: {', '.join(over)}"
            )


def _size_units(value: Any, where: str, *, round_up: bool) -> int:
    size = parse_size(value, where)
    return math.ceil(size / GIB) if round_up else size // GIB


def _count(value: Any, where: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value < 0:
        raise LedgerError(f"{where}: expected a non-negative integer, got {value!r}")
    return value


def default_budget() -> Budget:
    """Half of the CPUs, half of the physical memory (whole GiB) and 28 GiB of GPU."""
    memory = physical_memory()
    return Budget(
        max(1, int(cpu_count() * CAPACITY_SHARE)),
        int(memory * CAPACITY_SHARE) // GIB if memory else 0,
        DEFAULT_GPU_BUDGET // GIB,
    )


def load_budget(directory: Path) -> Budget:
    """The budget of ``<directory>/ledger.toml``; :func:`default_budget` for missing keys.

    Raises :class:`LedgerError` for invalid TOML, unknown keys or bad values.
    """
    base = default_budget()
    path = directory / CONFIG_NAME
    try:
        data = tomllib.loads(path.read_text())
    except FileNotFoundError:
        return base
    except (tomllib.TOMLDecodeError, OSError) as exc:
        raise LedgerError(f"{path}: {exc}") from exc
    try:
        unknown = sorted(set(data) - _CONFIG_KEYS)
        if unknown:
            raise LedgerError(f"{path}: unknown key(s) {unknown}; allowed: {sorted(_CONFIG_KEYS)}")
        cpu = _count(data["cpu"], f"{path}: cpu") if "cpu" in data else base.cpu
        memory = (
            _size_units(data["memory"], f"{path}: memory", round_up=False)
            if "memory" in data
            else base.memory
        )
        gpu = (
            _size_units(data["gpu"], f"{path}: gpu", round_up=False) if "gpu" in data else base.gpu
        )
        device = (
            parse_size(data["gpu_device"], f"{path}: gpu_device")
            if "gpu_device" in data
            else DEFAULT_GPU_DEVICE
        )
        fixed = _parse_fixed(data.get("fixed", []), path)
    except QueueError as exc:  # from parse_size
        raise LedgerError(str(exc)) from exc
    return Budget(cpu, memory, gpu, device, fixed)


def _parse_fixed(raw: Any, path: Path) -> tuple[tuple[str, Request], ...]:
    if not isinstance(raw, list):
        raise LedgerError(f"{path}: fixed holders must be written as [[fixed]] tables")
    fixed = []
    for i, entry in enumerate(raw, 1):
        where = f"{path}: [[fixed]] #{i}"
        if not isinstance(entry, dict):
            raise LedgerError(f"{where}: must be a table")
        unknown = sorted(set(entry) - _FIXED_KEYS)
        if unknown:
            raise LedgerError(f"{where}: unknown key(s) {unknown}; allowed: {sorted(_FIXED_KEYS)}")
        name = entry.get("name")
        if not isinstance(name, str) or not name:
            raise LedgerError(f"{where}: name is required")
        request = Request(
            _count(entry.get("cpu", 0), f"{where}.cpu"),
            _size_units(entry["memory"], f"{where}.memory", round_up=True)
            if "memory" in entry
            else 0,
            _size_units(entry["gpu"], f"{where}.gpu", round_up=True) if "gpu" in entry else 0,
        )
        fixed.append((name, request))
    return tuple(fixed)


# --- files -----------------------------------------------------------------------------------


def _make_dir(path: Path) -> None:
    """Create ``path`` group-writable and setgid (the bit is dropped where it is refused)."""
    if path.is_dir():
        return
    path.mkdir(parents=True, exist_ok=True)
    try:
        os.chmod(path, _DIR_MODE)
    except PermissionError:
        with contextlib.suppress(OSError):
            os.chmod(path, _DIR_MODE & 0o777)


def _create_file(path: Path) -> None:
    """Create an empty group-writable file at ``path`` unless it exists."""
    try:
        fd = os.open(path, os.O_CREAT | os.O_EXCL | os.O_WRONLY, _FILE_MODE)
    except FileExistsError:
        return
    try:
        os.fchmod(fd, _FILE_MODE)  # the umask may have removed the group's write bit
    finally:
        os.close(fd)


def _try_lock(fd: int, mode: int) -> bool:
    try:
        fcntl.flock(fd, mode | fcntl.LOCK_NB)
    except BlockingIOError:
        return False
    return True


def _close_all(fds: list[int]) -> None:
    for fd in fds:
        with contextlib.suppress(OSError):
            os.close(fd)


@dataclass
class _Record:
    """A ticket or holder file: a JSON body, locked by its owner for as long as it lives."""

    path: Path
    fd: int

    def close(self) -> None:
        """Unlink and unlock (idempotent). Unlinking first: nobody sees an unlocked ticket."""
        with contextlib.suppress(FileNotFoundError):
            self.path.unlink()
        if self.fd >= 0:
            with contextlib.suppress(OSError):
                os.close(self.fd)
            self.fd = -1


@dataclass
class Grant:
    """Units held for one job. Close it with :meth:`release` (or let the process exit)."""

    request: Request
    units: dict[str, list[int]]
    gpu_device_bytes: int
    unit_fds: list[int]
    holder: _Record

    @property
    def fds(self) -> list[int]:
        """Every descriptor that keeps the grant alive (pass them to the job's process)."""
        return [*self.unit_fds, *([self.holder.fd] if self.holder.fd >= 0 else [])]

    def release(self) -> None:
        """Close every descriptor (idempotent); the units are free once no process has them.

        The holder file is left for the next allocation to drop: a process that inherited
        the descriptors may still be alive, and then the units are still in use.
        """
        _close_all(self.unit_fds)
        self.unit_fds = []
        if self.holder.fd >= 0:
            with contextlib.suppress(OSError):
                os.close(self.holder.fd)
            self.holder.fd = -1

    @property
    def gpu_bytes(self) -> int:
        """GPU memory granted, in bytes."""
        return self.request.gpu * GIB

    @property
    def gpu_fraction(self) -> str:
        """The granted share of the card, rounded down to 4 decimals (``"0.7500"``)."""
        fraction = math.floor(self.gpu_bytes / self.gpu_device_bytes * 10_000) / 10_000
        return f"{min(fraction, 1.0):.4f}"


@dataclass
class _Entry:
    name: str
    priority: int
    seq: int
    request: Request
    data: dict[str, Any]

    @property
    def key(self) -> tuple[int, int, str]:
        return (-self.priority, self.seq, self.name)


@dataclass
class Ledger:
    """One ledger directory. Use :class:`Waiter` (or :meth:`acquire`) to take units."""

    directory: Path
    _budget: Budget = field(init=False, repr=False)

    def __post_init__(self) -> None:
        self.directory = self.directory.expanduser()
        if not self.directory.is_dir():
            raise LedgerError(
                f"ledger directory {self.directory} does not exist (create it with "
                f"'expq ledger init', shared by every runner of the machine)"
            )
        if not os.access(self.directory, os.R_OK | os.W_OK | os.X_OK):
            raise LedgerError(
                f"ledger directory {self.directory} is not writable by this user "
                "(every user of the ledger must be in its group)"
            )
        self._budget = load_budget(self.directory)

    @property
    def tickets_dir(self) -> Path:
        """Waiting requests."""
        return self.directory / "tickets"

    @property
    def holders_dir(self) -> Path:
        """Who holds which units."""
        return self.directory / "holders"

    def budget(self) -> Budget:
        """The budget, read again from ``ledger.toml``; the last valid one if it became invalid."""
        with contextlib.suppress(LedgerError):
            self._budget = load_budget(self.directory)
        return self._budget

    @contextlib.contextmanager
    def _alloc_lock(self, wait_s: float = ALLOC_LOCK_WAIT_S) -> Iterator[bool]:
        """Hold the allocation lock; yields False if it could not be taken within ``wait_s``.

        Polls a non-blocking lock instead of blocking, so a signal to the waiting runner is
        handled at once and a stopped holder cannot freeze every runner of the machine.
        """
        path = self.directory / "alloc.lock"
        _create_file(path)
        fd = os.open(path, os.O_RDONLY)
        try:
            deadline = time.monotonic() + wait_s
            while not _try_lock(fd, fcntl.LOCK_EX):
                if time.monotonic() >= deadline:
                    yield False
                    return
                time.sleep(0.005)
            try:
                yield True
            finally:
                fcntl.flock(fd, fcntl.LOCK_UN)
        finally:
            os.close(fd)

    # --- records ---------------------------------------------------------------------------

    def _create_record(self, directory: Path, body: dict[str, Any]) -> _Record:
        """Write ``body`` to a new file of ``directory`` and keep it locked (alloc lock held)."""
        _make_dir(directory)
        seq = time.time_ns()
        path = directory / f"{seq:020d}-{os.getpid()}-{secrets.token_hex(4)}.json"
        fd = os.open(path, os.O_CREAT | os.O_EXCL | os.O_RDWR, _FILE_MODE)
        with contextlib.suppress(OSError):
            os.fchmod(fd, _FILE_MODE)
        fcntl.flock(fd, fcntl.LOCK_EX)
        os.write(fd, json.dumps({**body, "seq": seq}, sort_keys=True).encode())
        return _Record(path, fd)

    @staticmethod
    def _live_records(directory: Path) -> list[_Entry]:
        """The records of ``directory`` whose owner is alive; dead ones are deleted.

        A record is alive while some process holds its lock. Call with the allocation lock
        held, so that no record is between its creation and its lock.
        """
        entries = []
        for path in sorted(directory.glob("*.json")):
            try:
                fd = os.open(path, os.O_RDONLY)
            except FileNotFoundError:
                continue
            try:
                if _try_lock(fd, fcntl.LOCK_SH):  # nobody holds it: its owner is gone
                    with contextlib.suppress(OSError):
                        path.unlink()
                    continue
                with os.fdopen(os.dup(fd)) as f:
                    data = json.loads(f.read() or "{}")
            except (OSError, ValueError):
                continue
            finally:
                os.close(fd)
            if not isinstance(data, dict):
                continue
            request = data.get("request", {})
            try:
                entries.append(
                    _Entry(
                        path.name,
                        int(data.get("priority", 0)),
                        int(data.get("seq", 0)),
                        Request(*(int(request.get(r, 0)) for r in RESOURCES)),
                        data,
                    )
                )
            except (TypeError, ValueError, AttributeError):
                continue
        return entries

    # --- units -----------------------------------------------------------------------------

    def _probe(self, budget: Budget) -> tuple[dict[str, list[tuple[int, int]]], dict[str, int]]:
        """Lock every free unit (alloc lock held): ``({resource: [(index, fd)]}, held counts)``.

        Only units below the allocatable count are kept; a unit file above it (the budget was
        lowered while it was held) still counts as held.
        """
        free: dict[str, list[tuple[int, int]]] = {}
        held: dict[str, int] = {}
        for resource in RESOURCES:
            directory = self.directory / resource
            _make_dir(directory)
            limit = budget.allocatable(resource)
            for i in range(limit):
                _create_file(directory / f"{i:03d}")
            free[resource], held[resource] = [], 0
            for path in sorted(directory.iterdir()):
                if not path.name.isdigit():
                    continue
                fd = os.open(path, os.O_RDONLY)
                if not _try_lock(fd, fcntl.LOCK_EX):
                    held[resource] += 1
                    os.close(fd)
                elif int(path.name) < limit:
                    free[resource].append((int(path.name), fd))
                else:
                    os.close(fd)
        return free, held

    @staticmethod
    def _available(
        budget: Budget, free: dict[str, list[tuple[int, int]]], held: dict[str, int]
    ) -> dict[str, int]:
        return {r: max(0, min(len(free[r]), budget.allocatable(r) - held[r])) for r in RESOURCES}

    @staticmethod
    def _turn(mine: str, entries: list[_Entry], available: dict[str, int], budget: Budget) -> bool:
        """Whether the ticket ``mine`` may take its units now.

        Walk the tickets in order: the head reserves what it needs out of what is free; a
        later ticket is served if it fits in what is left after the head's reservation and
        the requests ahead of it that fit.
        """
        left = dict(available)
        allowed = budget.available()
        head = True
        for entry in sorted(entries, key=lambda e: e.key):
            if not entry.request.fits(allowed):
                continue  # can never be served (budget lowered): its owner gives up
            if entry.request.fits(left):
                if entry.name == mine:
                    return True
                left = {r: left[r] - entry.request.get(r) for r in RESOURCES}
            elif entry.name == mine:
                return False
            elif head:
                left = {r: left[r] - min(left[r], entry.request.get(r)) for r in RESOURCES}
            head = False
        return False

    def attempt(self, waiter: Waiter) -> Grant | None:
        """One non-blocking try for ``waiter``; see :class:`Waiter`."""
        with self._alloc_lock() as locked:
            if not locked:
                return None
            budget = self.budget()
            budget.check(waiter.request)
            if waiter.ticket is None:
                waiter.ticket = self._create_record(self.tickets_dir, waiter.body())
            entries = self._live_records(self.tickets_dir)
            mine = waiter.ticket.path.name
            if not any(e.name == mine for e in entries):  # removed by hand: still counts
                entries.append(_Entry(mine, waiter.priority, 0, waiter.request, waiter.body()))
            free, held = self._probe(budget)
            spare = [fd for units in free.values() for _, fd in units]
            try:
                available = self._available(budget, free, held)
                ordered = sorted(entries, key=lambda e: e.key)
                waiter.ahead = next(i for i, e in enumerate(ordered) if e.name == mine)
                if not self._turn(mine, entries, available, budget):
                    return None
                units: dict[str, list[int]] = {}
                kept: list[int] = []
                for resource in RESOURCES:
                    taken = free[resource][: waiter.request.get(resource)]
                    units[resource] = [i for i, _ in taken]
                    kept += [fd for _, fd in taken]
                spare = [fd for fd in spare if fd not in kept]
                try:
                    holder = self._create_record(
                        self.holders_dir, {**waiter.body(), "units": units}
                    )
                except OSError:
                    _close_all(kept)
                    raise
                waiter.ticket.close()
                waiter.ticket = None
                return Grant(waiter.request, units, budget.gpu_device_bytes, kept, holder)
            finally:
                _close_all(spare)

    def acquire(
        self,
        request: Request,
        *,
        priority: int = 0,
        label: str = "",
        timeout: float | None = None,
        poll: float = 0.05,
        max_poll: float = 1.0,
    ) -> Grant:
        """Wait for ``request`` (backing off from ``poll`` to ``max_poll``) and return the grant.

        Raises :class:`TooBigError` if it exceeds the budget and :class:`WaitTimeoutError`
        if ``timeout`` seconds pass first; the ticket is withdrawn either way.
        """
        waiter = Waiter(self, request, priority=priority, label=label)
        deadline = None if timeout is None else time.monotonic() + timeout
        delay = poll
        try:
            while (grant := waiter.attempt()) is None:
                if deadline is not None and time.monotonic() >= deadline:
                    raise WaitTimeoutError(
                        f"request ({request.describe()}) not served within {timeout:g} s"
                    )
                time.sleep(delay * random.uniform(0.5, 1.0))  # noqa: S311 (jitter, not crypto)
                delay = min(delay * 2, max_poll)
            return grant
        finally:
            waiter.cancel()

    # --- status ----------------------------------------------------------------------------

    def snapshot(self) -> dict[str, Any]:
        """Budget, free and held units, holders and waiting tickets (in order), as a dict."""
        with self._alloc_lock() as locked:
            if not locked:
                raise LedgerError(f"the allocation lock of {self.directory} is held too long")
            budget = self.budget()
            free, held = self._probe(budget)
            try:
                available = self._available(budget, free, held)
            finally:
                _close_all([fd for units in free.values() for _, fd in units])
            tickets = sorted(self._live_records(self.tickets_dir), key=lambda e: e.key)
            holders = sorted(self._live_records(self.holders_dir), key=lambda e: e.seq)
        return {
            "ledger_dir": str(self.directory),
            "budget": {r: budget.total(r) for r in RESOURCES},
            "fixed": [{"name": n, **req.as_dict()} for n, req in budget.fixed],
            "allocatable": budget.available(),
            "held": held,
            "free": available,
            "gpu_device_bytes": budget.gpu_device_bytes,
            "holders": [e.data for e in holders],
            "waiting": [e.data for e in tickets],
        }


@dataclass
class Waiter:
    """A request that keeps its place in the order while it waits.

    Each :meth:`attempt` is one all-or-nothing try under the allocation lock; the first one
    leaves a ticket, so later attempts keep the request's place. :meth:`cancel` withdraws
    it. ``ahead`` is the number of tickets before this one at the last attempt.
    """

    ledger: Ledger
    request: Request
    priority: int = 0
    label: str = ""
    ticket: _Record | None = None
    ahead: int = 0
    since: str = field(default_factory=lambda: time.strftime("%Y-%m-%dT%H:%M:%S%z"))

    def body(self) -> dict[str, Any]:
        """What the ticket and the holder file record."""
        return {
            "pid": os.getpid(),
            "uid": os.getuid(),
            "priority": self.priority,
            "label": self.label,
            "request": self.request.as_dict(),
            "since": self.since,
        }

    def attempt(self) -> Grant | None:
        """Take every unit of the request now, or none of them (None: try again later).

        Raises :class:`TooBigError` if the request exceeds the budget.
        """
        return self.ledger.attempt(self)

    def cancel(self) -> None:
        """Withdraw the ticket (idempotent)."""
        if self.ticket is not None:
            self.ticket.close()
            self.ticket = None


def init_ledger(directory: Path, group: str | None = None) -> list[str]:
    """Create (or complete) a ledger directory; return what was done, one line each.

    The directory and its subdirectories get mode 2775 (group-writable, setgid) and, with
    ``group``, that group, so the runners of every user in it share the ledger. A commented
    ``ledger.toml`` is written if there is none. Raises :class:`LedgerError` for an unknown
    group or a group the caller may not give.
    """
    directory = directory.expanduser()
    lines = []
    if not directory.is_dir():
        directory.mkdir(parents=True)
        lines.append(f"created {directory}")
    if group is not None:
        try:
            gid = grp.getgrnam(group).gr_gid
        except KeyError:
            raise LedgerError(f"unknown group {group!r}") from None
        try:
            os.chown(directory, -1, gid)
        except PermissionError as exc:
            raise LedgerError(f"cannot give {directory} to group {group!r}: {exc}") from exc
        lines.append(f"group {group}")
    try:
        os.chmod(directory, _DIR_MODE)
        lines.append("mode 2775 (group-writable, setgid)")
    except PermissionError:
        os.chmod(directory, _DIR_MODE & 0o777)
        lines.append("mode 775 (the setgid bit was refused)")
    config = directory / CONFIG_NAME
    if not config.exists():
        config.write_text(CONFIG_TEMPLATE)
        os.chmod(config, _FILE_MODE)
        lines.append(f"wrote {config} (defaults, commented)")
    for sub in (*RESOURCES, "tickets", "holders"):
        _make_dir(directory / sub)
    ledger = Ledger(directory)
    ledger.snapshot()  # creates alloc.lock and the unit files of the budget
    budget = ledger.budget()
    lines.append(
        "budget: "
        + ", ".join(f"{r} {budget.allocatable(r)} of {budget.total(r)}" for r in RESOURCES)
    )
    return lines
