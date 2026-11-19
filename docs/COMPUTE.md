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
| Ambient system pressure | refuses on low free physical / exhausted commit | 0.2 s supervisor poll + admission | `run_bounded.pressure_status` |
| Retained artifacts | `<= 1.5 GiB` per card | declared in the card | `docs/SPACE_PLAN.md` |
| Disk | 36 GiB tree ceiling | `du` audit | `docs/SPACE_PLAN.md` |

Nothing else is a limit. "One heavy job at a time" remains a hygiene rule for CPU contention, not
a cap on throughput: a GPU job and a CPU job may run together when their limits do not overlap.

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

Every harness that trains or renders on the accelerator calls
`probe_model.apply_accelerator_budget()` before its first allocation and records the returned
block in its receipt. A CPU/GPU comparison is a new measurement with its own declaration; device
parity is never assumed.

## 4. What the receipts now carry

`thread_policy` (threads and single/multi mode), `accelerator.gpu_mib` (the declared budget), and
the policy ceiling are recorded beside `memory_bytes`, `wall_seconds` and `work_items`. A receipt
that cannot say what thread count and device budget produced it is not evidence for a timing
claim.

## 5. Changing this document

The numbers here are checked by `tests/test_resources.py` (`policy_ceiling_bytes`, thread
declaration, wall cap, and the live child-environment tripwire that V-004/V-011/V-012 require for
any runner change). A change to a limit is a change to this table plus that test, in the same
commit.
