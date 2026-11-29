# The policy: hard limits, and what a change costs

Status: **binding, 2026-11-19.** This is the single canonical statement of the resource limits and
of the workflow they imply. No other page states a limit figure: every other page either points
here or records one specific run. If a document disagrees with this page, this page wins and the
other one is a defect.

The intent is one sentence: **bound the damage, not the work.** Enforce what stops a crash; do not
ration what the machine can do, and do not charge ordinary edits for ceremony they do not need.
V-217 records what rationing cost — the worker refused anything above `2 GiB` for the entire
registration campaign while this page and the supervisor both said `8 GiB`, so every training run
was sized by a number no document named.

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
| Declared launch budget | `>= 1.25x` the measured cost of the same command, priced by default; a command with no record is admitted only with an explicit `unpriced` verdict in its receipt | `scripts/launch_budget.py` at admission | `run_bounded`, no flag needed |
| CPU-library threads | 1 by default, `N` on request | pre-import environment override | `run_bounded.thread_environment` |
| Accelerator memory | `--gpu-mib`, default none declared | `set_per_process_memory_fraction` before allocation | `probe_model.apply_accelerator_budget` |
| Ambient system pressure | refuses at 90% of the OS commit limit, or when free physical falls below `min(2 GiB, physical/8)` | 0.2 s supervisor poll + admission | `run_bounded.pressure_status` |
| Retained artifacts | `<= 1.5 GiB` per card | declared in the card | this page; measured in `docs/SPACE_PLAN.md` |
| Disk | 36 GiB tree ceiling | `du` audit against this value | `docs/SPACE_PLAN.md` records the measurement |

These nine rows are the whole policy. Everything in the table is either enforced by the runner or
declared before a run starts; nothing in it can be discovered to have been violated only after the
fact.

**A declaration is priced before the job is armed, by default (V-317, V-318).** `scripts/launch_budget.py`
identifies a command by its executable, its script and its workload flags - the path form, the card commit and the
declared ceiling are ignored, because two attempts at one question differ in exactly those - and reads every runner
receipt under `runs/` that carries that argv, plus the instrument report named by the `--output` in the receipt's own
command. A budget is admitted only at `>= 1.25x` the largest measured peak commit and `>= 1.25x` the measured length
of the passing pass; `run_bounded` applies that rule at admission with no flag and refuses with status `underpriced`
and exit `126` before anything is armed. The two recorded declarations are the check: EXP-104's `1,280` MiB /
`3,300` s is refused - a `1,282.7` MiB census build raised `MemoryError` against that cap, and the fit alone measured
`2,015.682` s against a `3,578.115` s requirement - while EXP-105's `3,072` MiB / `5,400` s is admitted at a
`2,069,757,952` B peak and `2,862.492` s. A command with no record at all is admitted, and its receipt carries the
verdict `launch-budget-unpriced` with a reason naming that no receipt under `runs/` carries its argv; the only way
past a record is `--unpriced REASON`, recorded as `launch-budget-bypassed` with that reason, and an empty reason is a
parser error. The margin is measured, not chosen: it is the smallest one this record supports, so a quieter host
lowers the requirement and never the reverse.

Two of them are hygiene rather than enforcement, and are labelled so:

- **Heavy jobs in flight.** One at a time for CPU contention, with one exception: a GPU job and a
  CPU job may run together when their declared limits do not overlap. This is not a cap on
  throughput and the runner does not police it. Contention from outside this repository counts too:
  the neighbouring `tetrguide` eval sweep once held the host at `100%` with `14`-`18` Python workers,
  and a timing-sensitive suite test then failed because a child could not start inside its `0.8` s
  wall cap - the test was right and the host was busy. Read a timing failure as host evidence until
  an idle re-run says otherwise, and never widen a wall cap to make a loaded host pass.
- **Retained artifacts.** A per-card budget for what a run keeps, not a job memory limit.

**The full suite runs at the default `--threads 1`.** Five test modules assert the bounded pre-import
CPU policy (`OMP_NUM_THREADS == "1"`) at import and raise without it, so a `--threads 2` run cannot
collect them: the first EXP-040 gate attempt reported five loader errors and exit `1` in `825.091` s
(`runs/exp040-suite-r1-job.json`), while the same suite at `--threads 1` passed `2,969` tests in
`499.360` s (`runs/exp040-suite-r2-job.json`). `--threads N` is a declaration for harness runs whose
CPU pools are the thing under test; the suite's own collectors enforce the single-thread assumption.
Gate wall time is host evidence, not a property of the tree: the same suite read `820.051` s at
EXP-039 while a neighbouring benchmark held the host and `506.567` s at EXP-040 on an idle one.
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

## 4. What a change costs

The limits exist so work can run long. They do not imply that every edit pays for every gate.
Match the evidence to the change:

| The change | Required | Not required |
|---|---|---|
| **Docs or prose only** — a page, a card, a log entry, a comment | The documentation contracts (`tests.test_limits_policy`, `tests.test_workflow_contract`) when the change touches a claim they pin; a targeted grep for the numbers it restates | Full suite, run receipt, checkpoint update, new BUG_LOG entry |
| **Local code** — one module, its own tests, a local fix | The touched module's tests; the doc contracts if it touched them | Full suite, receipt, checkpoint, unless the module is one of the shared ones below |
| **Shared machinery** — `run_bounded.py`, receipt writers, generators, frozen-source lists, the doc contracts themselves | Its own tests plus the full suite on a clean tree | Nothing extra; this is the tier the full suite exists for |
| **Evidence, claim or training run** — any run whose numbers can leave the repo | A card, a bounded run with receipt, clean tree at the declared head, full suite at that head, a named green run in `BUG_LOG`; the frozen-source re-issue rule when a digest moved | — |
| **Milestone** — a commit that changes what the program claims or where it is going | Full suite on the clean head, a receipt that names the head, the continuation checkpoint | — |

Three definitions keep the table unambiguous:

- **Short run.** Under 60 s and under 1 GiB of commit: focused tests and one-off inspection may be
  run directly with `-m unittest`. Anything longer, anything detached, and anything whose numbers
  become evidence goes through `scripts/run_bounded.py`. The pre-import thread declaration matters
  for timing claims; a short direct test run makes none.
- **Clean tree.** No uncommitted change to any tracked file at the moment a receipt-bearing run or
  the full suite starts. This is what makes a receipt's head pin meaningful; it is not a rule about
  how you work between commits.
- **Named head.** A receipt written by `run_bounded.py` records its limits but not the commit; a
  receipt that must prove a head is either a harness receipt with `--expect-head` (EXP-013,
  EXP-014) or the small sidecar this page's workflow writes beside a suite receipt.

The full suite is the milestone and shared-machinery gate, not a per-change toll. Re-running 2,400
tests to publish a documentation fix is not evidence of anything the change touched.

## 5. What the receipts carry

`thread_policy` (threads and single/multi mode), `accelerator.gpu_mib` (the declared budget), and
the policy ceiling are recorded beside `memory_bytes`, `wall_seconds` and `work_items`. Harness
receipts carry the same facts about their own execution: `device`, `threads` and the
`accelerator` block (`exp001`, `exp001b`), or those three grouped under `compute` (`exp006`). A
receipt that cannot say what thread count and device budget produced it is not evidence for a
timing claim, and a result whose device is missing cannot be compared with a published one.

## 6. Where a limit may be stated

Only this page states a limit. Everything else either points at it or records one specific run:

- `AGENTS.md` states the rules an agent must follow, points here for the numbers, and keeps only
  the two invariants that must be readable without following a link: any long or detached job is
  bounded by this policy, and guards are never disabled.
- `RESOURCE_GUARD.md` explains the pressure guard's mechanism and history; the values it enforces
  are §2's.
- `DECISION_AUDIT.md` row 15 records that the policy set is sound, by reference.
- `SPACE_PLAN.md` records the disk measurement; the ceiling it measures against is §2's.
- `CONTRIBUTING.md` states the contributor's route through §4 without restating a number.
- `EXPERIMENT_CARDS.md` cost lines are frozen pre-registrations describing the run they admit. A
  card is not edited after its run, so a cost line is a record of what that run declared, never the
  current policy.
- Receipts and run documents quote the ceiling *their own run declared*. Those are measurements.
  Mentions of the pre-V-217 `2 GiB` engine cap are dated: they explain why an arm was sized as it
  was, and `BUG_LOG` V-217 records the fix.

If a document needs a limit, it names §2 instead of restating a number.

## 7. Changing this document

The numbers here are checked by `tests/test_resources.py` (`policy_ceiling_bytes`, thread
declaration, wall cap, and the live child-environment tripwire that V-004/V-011/V-012 require for
any runner change) and by `tests/test_limits_policy.py` (the engine agrees with §2, this page states
the figures, every other page defers, and no page restates them as current). A change to a limit is
a change to this table plus those tests, in the same commit. A change to §4 is a change to this
page plus the doc contracts that read it; it does not need a receipt.
