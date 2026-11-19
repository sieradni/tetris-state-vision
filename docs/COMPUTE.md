# Compute policy: the limits, where they live, and how to spend the machine

Status: **binding, 2026-11-19.** This is the single source of truth for resource limits. It
supersedes the numbers in older cards where they disagree; the four entry points
(`DIRECTION.md`, `CORE_GOALS.md`, `README.md`, `CONTINUATION_STATE.md`) point here rather than
restating them.

The intent is one sentence: **bound the damage, not the work.** Enforce what stops a crash; do
not ration what the machine can do. V-217 records what rationing cost — the worker refused
anything above `2 GiB` for the entire registration campaign while `AGENTS.md` and the supervisor
both said `8 GiB`, so every training run was sized by a number no document named.

## 1. The machine

| | Value |
|---|---|
| CPU | 16 logical cores |
| RAM | 31.2 GiB physical, commit limit ~46.9 GB |
| Accelerator | NVIDIA RTX 4060 Laptop, 8,188 MiB VRAM, driver 617.42 |
| `.venv` | `torch 2.14.1+cpu` — CPU only |
| `.venv-cuda` | `torch 2.14.1+cu126`, CUDA 12.6, GPU verified visible |

Measured throughput, full joint model (7,694,010 parameters), batch 4 at 512 px, forward +
backward + AdamW: **14,003 ms/step** on one CPU thread versus **328 ms/step** on the GPU —
**43x**. A 4,096-step fit is 15.9 hours on the old policy and 22.4 minutes on the accelerator.

## 2. The limits

| Limit | Value | Enforced by | Enforced in |
|---|---|---|---|
| Aggregate commit per job | `min(physical/3, 8 GiB)` | Windows Job Object + worker readback | `run_bounded.arm_job`, `policy_ceiling_bytes`, `probe_model.require_bounded_job` |
| Wall clock per job | `<= 6 h` | supervisor kills the job tree | `run_bounded.MAX_WALL_SECONDS` |
| Work/step/sample budget | declared per job | child interface + supervisor receipt | `--work-items` |
| CPU-library threads | 1 by default, `N` on request | pre-import environment override | `run_bounded.thread_environment` |
| Accelerator memory | `--gpu-mib`, default none declared | `set_per_process_memory_fraction` before allocation | `probe_model.apply_accelerator_budget` |
| Ambient system pressure | refuses at 90% of the OS commit limit, or when free physical falls below `min(2 GiB, physical/8)` | 0.2 s supervisor poll + admission | `run_bounded.pressure_status` |
| Heavy jobs in flight | one at a time; a GPU job and a CPU job may overlap when their declared limits do not | hygiene, not enforced | this page |
| Retained artifacts | `<= 1.5 GiB` per card | declared in the card | `docs/SPACE_PLAN.md` |
| Disk | 36 GiB tree ceiling | `du` audit | `docs/SPACE_PLAN.md` |

Nothing else is a limit. "One heavy job at a time" remains a hygiene rule for CPU contention, not
a cap on throughput: a GPU job and a CPU job may run together when their limits do not overlap.
Per-arm resource plans that say "one heavy job at a time" mean exactly this rule for their CPU
arms; the GPU/CPU exception applies to them too.

One sizing rule follows from the limits rather than adding to them: **an accelerator job's ceiling
must cover the CUDA context**, which the job object charges before the first training step. A
2-step EXP-001 smoke peaked at `2,150,248,448` bytes of commit under a `2 GiB` ceiling and died as
`cudaErrorUnknown`; the same command at `6144 MiB` passed (V-218). Declare at least `4 GiB` for any
`.venv-cuda` job; the EXP-001 accelerator runs declare `6 GiB`.

## 3. Launch forms

CPU job, giving it the cores it can use:

```
.venv/Scripts/python.exe scripts/run_bounded.py --memory-mib 6144 --wall-seconds 7200 \
  --work-items 4096 --threads 12 --receipt runs/<name>-job.json -- \
  "C:/.../.venv/Scripts/python.exe" scripts/<harness>.py --flags
```

Accelerator job, with its own memory limit and the CUDA environment:

```
.venv/Scripts/python.exe scripts/run_bounded.py --memory-mib 8192 --wall-seconds 21600 \
  --work-items 100000 --gpu-mib 7000 --receipt runs/<name>-job.json -- \
  "C:/.../.venv-cuda/Scripts/python.exe" scripts/<harness>.py --device cuda --flags
```

Device selection is a flag on the harness, not a separate script: `exp001_corner_probe.py`,
`exp001b_render_compare.py` and `exp006_family_search.py` all take `--device {cpu,cuda}`, and
`cpu` is the default in each one. A flagged run resolves the device through
`probe_model.select_device()`, which validates it, refuses `cuda` in an interpreter that cannot
see an accelerator, and on the accelerator calls `probe_model.apply_accelerator_budget()` so the
declared `--gpu-mib` binds **before the first allocation**. The same call returns the budget
block that goes into the receipt.

What the flags do and do not change:

- Scheduling, hyperparameters, seeds, population, thresholds and every pricing constant are
  untouched by `--device`; only where the tensors live changes.
- The CPU path keeps the strict determinism every published receipt was produced under. On the
  accelerator the harness asks for deterministic algorithms with `warn_only=True`, because the
  warp (`grid_sample`) and `adaptive_avg_pool2d` backwards have no deterministic CUDA kernel; a
  strict mode would refuse to run rather than report the run.
- The thread count is read from the runner's declared `OMP_NUM_THREADS`, so a receipt cannot
  disagree with the policy that produced it. The default is still one.
- **A run is comparable only with a receipt produced on the same device and the same thread
  count.** Parity is never assumed, and it does not hold over a long fit. Same code, same seed
  `20261026`, same `4,096` steps, EXP-001's held-out `corner_mean`:

  | device | threads | corner_mean | corner_p95 | wall |
  |---|---|---|---|---|
  | cpu | 1 (the published basis) | `2.6722805` | `6.5739991` | 623 s |
  | cpu | 8 | `2.9108361` | `7.4526863` | 596 s |
  | cuda | 8 | `2.2019467` | `4.9879630` | 329 s |

  A 2-step smoke agrees to `8.7e-05` cells between CPU and CUDA, so this is not a per-step error:
  it is float-order rounding accumulated through `4,096` Adam updates. Read the three rows as three
  trajectories, not a ranking - one seed each, and a claim about the difference needs a three-seed
  paired block. The one-thread row reproducing the published `2.672281` is the reproducibility
  check; the other two rows are not improvements on it and must not be quoted as such.
  `exp006` separates even on a 2-case smoke (`0.0760220` CPU against `0.0714030` CUDA), because a
  rounding difference flips its argmin over the candidate sieve.
- Accelerating is therefore a **re-baseline**, not a free speedup: the wall clock falls, and any
  comparison against a published number needs that number re-measured on the new device/thread
  policy first.
- A harness may declare a budget *tighter* than the engine cap - the M2 trainers take
  `<= 1,800` s because their lever receipts were priced at that wall - and must record it in its
  receipt. It may **not** refuse a budget the engine allows: the `3,500` s bound in `exp001` and
  `exp001b` was an artefact of the old one-hour cap and would have rejected a legitimate six-hour
  run, so both now bound their own `--wall-seconds` by `run_bounded.MAX_WALL_SECONDS`.

## 4. What the receipts now carry

`thread_policy` (threads and single/multi mode), `accelerator.gpu_mib` (the declared budget), and
the policy ceiling are recorded beside `memory_bytes`, `wall_seconds` and `work_items`. Harness
receipts carry the same facts about their own execution: `device`, `threads` and the
`accelerator` block (`exp001`, `exp001b`), or those three grouped under `compute` (`exp006`). A
receipt that cannot say what thread count and device budget produced it is not evidence for a
timing claim, and a result whose device is missing cannot be compared with a published one.

## 5. Where a limit may be stated

Only this file states a limit. Everything else either defers to it or records one specific run:

- `AGENTS.md` states the rules an agent must follow; it repeats the ceiling and the wall cap
  because a rulebook has to be readable on its own, and points here for everything else. Its two
  numbers are the ones in this table.
- `RESOURCE_GUARD.md` explains the pressure guard; the values it enforces are this table's.
- `DECISION_AUDIT.md` row 15 summarises the same set for review.
- `EXPERIMENT_CARDS.md` cost lines (`<= 2 GiB` peak, `<= 1 h` wall) are frozen pre-registrations
  describing the run they admit. A card is not edited after its run, so a cost line is a record of
  what that run declared, never the current policy.
- Receipts and run documents quote the ceiling *their own run declared*. Those are measurements.
  Mentions of the pre-V-217 `2 GiB` engine cap are dated: they explain why an arm was sized as it
  was, and `BUG_LOG` V-217 records the fix.

If a document needs a limit, it names this section instead of restating a number.

## 6. Changing this document

The numbers here are checked by `tests/test_resources.py` (`policy_ceiling_bytes`, thread
declaration, wall cap, and the live child-environment tripwire that V-004/V-011/V-012 require for
any runner change). A change to a limit is a change to this table plus that test, in the same
commit.
