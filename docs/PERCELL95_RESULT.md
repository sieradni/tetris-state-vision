# EXP-081 - the per-cell gate, measured: `0.856333` (A), `0.882667` (B), both short of `0.95`

**Status.** Run under [PERCELL95_RULE.md](PERCELL95_RULE.md), rule committed at `a1d77e3` before any
number under it existed. Receipts `runs/percell95/read.json` (`sha256 73d4e4b2…`), its byte-identical
re-run `runs/percell95/read-r2.json`, and `runs/frame_cost/timing.json`; job receipts
`runs/percell95-job-r3.json` / `-r4.json` (`passed`) and `runs/frame_cost-job.json` (`passed`).

**Arm A misses; arm B misses by less.** No threshold, population or rule was touched after the
numbers appeared.

| arm | TP | FP | FN | TN | per-cell accuracy | exact boards | gap to `0.950000` |
| --- | --- | --- | --- | --- | --- | --- | --- |
| **A** deterministic ink read at the stage lattice (`ink >= 0.35`) | `548` | `399` | `32` | `2,021` | **`0.856333`** | `0` / `15` | **`0.093667`** |
| **B** learned reader, same lattice, `0.0` crossing | `549` | `321` | `31` | `2,099` | **`0.882667`** | `0` / `15` | **`0.067333`** |

Population: `15` held-out development boards, `3,000` labelled cells (`580` occupied), clients
`console_tv_v4`, `mobile_dark_v4`, `mobile_light_v4`, no exclusions, no abstention. The stage frame is
`detect_box -> anchor_lattice -> floor_snap`, truth geometry withheld from both arms.

**Sanity checks.** Cell count `3,000 = 15 x 200` with `0` boards off count; arm A predicts `947`
occupied against `580` true (over-prediction, the expected failure mode of an ink threshold at a
misregistered lattice); no NaN; a byte-identical re-run (`73d4e4b2…` both times); and an independent
cross-check on arm B: its counts give `2*549/(2*549+321+31) = 0.757241` F1 at the stage lattice, which
reproduces EXP-044/EXP-045's committed `0.756720` to the third decimal — so the reader is the committed
one and the lattice is shared.

**Per-board spread (arm A):** `0.960, 0.475, 0.810, 0.960, 0.850, 0.945, 0.955, 0.960, 0.975, 0.895,
0.695, 0.770, 0.675, 0.960, 0.960` — the loss is carried by boards whose stage placement is worst, not
evenly.

## The isolated frame cost

`runs/frame_cost/timing.json`, `15` boards, one warm-up discarded, `5` repeats each, CPU, one thread:

| step | median | min | max |
| --- | --- | --- | --- |
| `detect_box` | `0.190955` s | — | — |
| `anchor_lattice` | `0.029708` s | — | — |
| `floor_snap` | `0.000058` s | — | — |
| **total per board** | **`0.217560` s** | `0.137886` s | `0.280479` s |

Per-board median `0.216826` s. This replaces the `0.69` s/board whole-audit proxy: the stage is
`0.218` s/board, of which `88%` is `detect_box`. The spread (`0.138`-`0.280` s) is host contention
from the neighbouring eval sweep, controlled for by discarding a warm-up, repeating five times and
reporting the median and extremes rather than a single sample.

## What this settles and what it does not

- The `95%` per-cell reframe is **measured and missed**: the deterministic read is `9.4` points short
  and the learned reader `6.7` points short, on `3,000` cells at a computed frame. Per-cell `95%` is
  not free either; it is simply a different, smaller gap than `95%` exact boards (`0.026%` per-cell).
- The shipping gate, [AGENTS.md](../AGENTS.md) and every product claim are unchanged. No capture was
  read; no column-profile head was built; nothing was pushed.
- Reproduce: `run_bounded --memory-mib 3072 --wall-seconds 900 --work-items 15 -- percell95_read.py
  --mode read --output …` and `--mode timing --repeats 5`; the exact command lines are in the job
  receipts.
