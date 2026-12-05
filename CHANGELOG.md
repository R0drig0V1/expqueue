# Changelog

Releases are pinned by commit SHA (`uv tool install git+https://github.com/R0drig0V1/expqueue@<sha>`).

## v0.2.0 (unreleased)

The commit SHA is recorded here when the release is tagged.

Machine-wide ledgers: the CPUs, memory and GPU memory of a machine shared by every runner on
it, whatever its project or user, and `expq run-once` for jobs started by a timer.

### Added

- **The ledger** (`--ledger-dir DIR` or `$EXPQ_LEDGER_DIR`; optional). One directory per
  machine with one lock file per unit: a CPU, a GiB of memory, a GiB of GPU memory. A job
  takes its units in one all-or-nothing request (one allocation lock, non-blocking tries,
  everything released and a back-off when one unit is missing), so two large requests can
  never deadlock. Units are kernel `flock` locks inherited by the job's processes: the
  kernel frees them when the last process of the job exits, even after a crash of the
  runner.
- **Turns**: a request that cannot start leaves a ticket. Tickets are served by priority
  (`--priority production|dev|N` or `$EXPQ_PRIORITY`; production first), then by arrival.
  The head reserves what it needs out of what is free, so a stream of small jobs cannot
  starve a large one; later requests only backfill what is left. Tickets of dead processes
  are dropped.
- **The budget** in `<ledger>/ledger.toml`: `cpu` (default half of the CPUs), `memory`
  (default half of the physical memory), `gpu` (default 28 GiB, below a 32 GB card whose
  VRAM a desktop OS or WSL2 also uses), `gpu_device` (the card's memory, default 32 GiB) and
  `[[fixed]]` long-lived holders outside the queue, subtracted from the budget.
- Queue file keys `cpus` (default 1) and `gpu` (a size), per job or in `[defaults]`. A
  selected job with `gpu` needs a ledger (`expq run` exits 2 without one). Neither key
  changes a job's `spec_hash`.
- The cap reaches each job in its environment: `EXPQ_CPUS`, `EXPQ_MEMORY_BYTES` and, with a
  GPU grant, `EXPQ_GPU_MEMORY_BYTES`, `EXPQ_GPU_MEMORY_MIB` and `EXPQ_GPU_FRACTION` (for vLLM's
  `--gpu-memory-utilization` or torch's per-process fraction); also as the placeholders
  `{cpus}`, `{gpu_mib}` and `{gpu_fraction}`. The queue file cannot override them.
- `expq run-once ID [--wait 1h] [--priority P] [--nice N]`: run one job now, whatever its
  status, waiting up to `--wait` for the runner lock and its turn. New exit code 6: the
  wait ran out (nothing was run or recorded).
- `expq ledger [--json]` (budget, held and free units, holders, waiting tickets in order) and
  `expq ledger init [--group G]` (creates the directory with mode 2775, setgid, and a
  commented `ledger.toml`). `ledger` does not need a results directory.
- `job.json` has a `resources` entry: the ledger, the priority, the units requested and
  granted, and the cap variables.
- Python API: `expqueue.ledger` (`Ledger`, `Waiter`, `Request`, `Grant`, `init_ledger`, ...),
  `expqueue.runner.run_once()`, `run_queue(..., ledger_dir=, priority=)`.

### Changed

- With a ledger, its memory budget replaces the per-runner cap of half the physical memory.
  Without one, the cap is as in v0.1.0.
- `cpu_count()` and `physical_memory()` moved to `expqueue.ledger`; `expqueue.runner` still
  exports them.

### Unchanged (compatibility)

The queue file format (v0.1.0 files load as they are), the commands, their options and exit
codes 0-5, the results directory's layout, `state.json` (version 1), the resume rules and
durable outputs. A queue in progress under v0.1.0 resumes under v0.2.0, with or without a
ledger. A runner without a ledger behaves as v0.1.0, except that jobs now also see
`EXPQ_CPUS` and, with a memory estimate, `EXPQ_MEMORY_BYTES`.

## v0.1.0 (2026-11-21)

Commit `83e362be4afbc9a69bf18cf61b5feca0f237597c`:

```bash
uv tool install git+https://github.com/R0drig0V1/expqueue@83e362be4afbc9a69bf18cf61b5feca0f237597c
```

First release as a repository of its own. The code was extracted from a research project
that used it as an internal package, with a fresh history. The behaviour of the runner is
unchanged; the settings that were specific to that project became generic and required.

### Renamed or changed settings (action needed when switching from the internal package)

| Before | Now |
| --- | --- |
| Results directory from a project-specific environment variable | `$EXPQ_RESULTS_DIR` (or `--results-dir`, unchanged) |
| Default results directory under `~/.cache/<project>/results` when nothing was set | **No default.** `expq` exits 2 unless `--results-dir` or `$EXPQ_RESULTS_DIR` is set |
| `{data_dir}` from a project-specific environment variable | `{data_dir}` from `$EXPQ_DATA_DIR` |
| Default data directory under `~/.cache/<project>` when nothing was set | **No default.** `expq run` exits 2, before any job starts, if a selected job or `provenance` uses `{data_dir}` and `$EXPQ_DATA_DIR` is not set. A queue that never uses `{data_dir}` needs nothing |
| Default queue file: `experiments/queue.toml` of the nearest parent | `queue.toml` of the current directory or of the nearest parent that has one (`--queue` unchanged) |

To keep an existing results directory, its state and its lock, set `EXPQ_RESULTS_DIR` to the
path that was used before. The layout of the results directory, `state.json` (version 1) and
`job.json` did not change, so a queue in progress resumes where it was.

### Renamed in the Python API

| Before | Now |
| --- | --- |
| `expqueue.state.default_results_dir()` (always a path) | `expqueue.state.results_dir_from_env()` (`None` when unset); `expqueue.cli.resolve_results_dir()` raises `QueueError` when nothing is set |
| `expqueue.runner.default_data_dir()` (always a path) | `expqueue.runner.data_dir_from_env()` (`None` when unset) |

### Added

- `expqueue.queuefile.PLACEHOLDER_ENV` and `uses_placeholder()`.
- `expand()` raises `QueueError` for a known placeholder that has no value.
- A job added to the queue file while the runner works, and that needs `{data_dir}` without
  `$EXPQ_DATA_DIR`, is recorded `failed` without starting.

### Unchanged

The queue file format, the commands and their options, the exit codes, the capacity cap, the
resume rules, durable outputs and the dependency check.

### Not included

Machine-wide CPU, memory and GPU ledgers shared by every runner on a machine: planned for
v0.2.0. Until then the capacity cap is per runner.
