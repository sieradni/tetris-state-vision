# EXP-113 — the decoder's exact scope on partial known-cell masks, settled by execution

Card: [EXPERIMENT_CARDS.md](EXPERIMENT_CARDS.md) `## EXP-113`, committed `2c69829` **before** any EXP-113
measurement. It changes no threshold, no claim status and no decision rule. What it changes is a *sentence in the
record* that was never executed: V-333's claim about what the committed decoder does on a partial known-cell mask.

Verdict: **`exp113-bounded`** — every one of the `5,184` census rows is classified, with zero unexplained, and the
qualification the decoder's claim needed is now stated where the claim is made.

## What was asked, and what the census actually contains

EXP-112 excluded `1,348` rows from the decode because their target does not name all `200` cells, and V-333 recorded
why. Counted from the committed census before any decode:

| known cells per row | rows |
| --- | --- |
| `0` | `1,348` |
| `200` | `3,836` |

There is **no intermediate mask in this census**. "Partial known-cell mask" here means *no labelled cell at all* —
a row whose scene carried no visible board, not a board seen through a hole. That distinction is the whole finding,
and it was not in the record.

## The committed decoder, executed on real census boards

`runs/exp113/evidence.json` (copied as [`exp113-evidence-r1.json`](exp113-evidence-r1.json)), job
`runs/exp113-evidence-job.json` `passed`, `360.4` s, peak `1,600,187,840` B inside the declared `1,536` MiB.

The instrument carries a faithful copy of `exact_decode.solve` (`solve_pinned`, nothing pinned) with a
`150,000`-state frontier cap, so a runaway frontier is a recorded refusal instead of a killed job. Fidelity was
checked **first**, on `12` real full-mask census boards: **`12/12` identical score and identical board** to the
committed `decode_exact`. No partial-mask number below rests on an unverified copy.

| boards | known cells | outcome | frontier | wall |
| --- | --- | --- | --- | --- |
| `12` partial | `0` | terminated, returned a supported board, `12/12` | `34,507` | `29.2`–`31.0` s each |
| `34` full | `200` | terminated | worst `64` | — |

**`0/12` partial boards exceeded the cap.** The frontier does not grow without bound. It stops at `34,507` — which
is not a pruning artefact but the whole population of supported profiles for a board whose weights are all zero —
and the DP returns one of them.

So V-333 was **half right and half wrong**:

- right about the symptom (`MemoryError` at the job's own cap, `runs/exp112-score-job.json`, `failed`, `136.0` s,
  peak `1,611,456,512` B) and about the fix (never send such a row to the decoder);
- wrong about the mechanism. The frontier is *bounded*; memory is spent on the **backtrack trace**: `solve` retains
  one `{profile: (previous, branch)}` mapping per cell, so retention is `CELLS x frontier` ≈ `200 x 34,507` entries
  ≈ `1.3` GB for a single unlabelled row. That is what crossed the cap. Corrected in
  [BUG_LOG.md](BUG_LOG.md) `V-333` rather than left in prose.

## Why those rows are undecodable, proved rather than asserted

With zero labelled cells the objective `sum(margin)` is identically zero, so **every supported board is
co-optimal** — `34,507` of them at the end of the DP. The board the decoder returns is decided by dictionary
iteration order. There is no unique maximum, so "exact decode" has no content on such a row, and the per-cell
metric has `0` cells to score (`0/0`). That is a boundary in what the input can express, not a capacity limit, and
no amount of memory, tie-breaking or re-running changes it. A tie-break rule would be a *choice rule* and would be
a claim change, which this pass is not authorised to make.

The bounded path in `scripts/exp113_partial_decode.py` (`decode_partial`) exists for the case the census does not
contain — a mask with some but not all cells labelled — and pins the unlabelled cells to EXP-047's support descent,
the completion rule that instrument has always had ("unknown cells carry `margin == 0` and are never scored, but
may be used as support"), then stays exact over the labelled cells. It decoded `0` rows here because there is no
such row; it is not a claim that such boards decode exactly in general.

## Reconciliation: `5,184` rows, zero unexplained

`runs/exp113/reconcile.json` (copied as [`exp113-reconcile-r1.json`](exp113-reconcile-r1.json)), job
`runs/exp113-reconcile-job.json` `passed`, `60.5` s, peak `266,567,680` B.

| class | rows | detail |
| --- | --- | --- |
| decoded, full mask, scored | `3,812` | re-decoded by the committed `decode_exact`; `3,407` exact |
| decoded, full mask, unsupported truth | `24` | decode succeeds; the *truth* is not a supported board, so the row is out of the metric (EXP-112's rule, unchanged) |
| undecodable, `no-labelled-cells` | `1,348` | objective identically zero; `34,507` co-optimal boards; `0/0` cells to score |
| undecodable, any other reason | `0` | — |
| **unexplained** | **0** | — |

`1,348 + 3,836 = 5,184`, and every row is in exactly one class.

## The interval on what decodes: unchanged

Re-running the decode over everything that decodes reproduces EXP-112 exactly:

| quantity | EXP-112 | EXP-113 re-run |
| --- | --- | --- |
| point | `0.000953568` | `0.000953568` |
| interval | `[0.000849379, 0.001061330]` | `[0.000849379, 0.001061330]` |
| half-width | `0.000105975` | `0.000105975` |
| states / boards | `1,728` / `3,812` | `1,728` / `3,812` |
| exact boards | `3,407` | `3,407` |

The difference is `<= 2.7e-10` on each bound, which is float summation order in the bootstrap, not a measurement
change; to nine decimal places the interval is identical. **No newly decoded row moves the interval, because the
undecodable rows carry no labelled cell to score** — their contribution is `0/0`, and adding `1,348` of them cannot
move a per-cell rate.

## The decoder claim, as it now reads

Before: the exact decoder was carried as *validated* on the held-out margins.

Now: **validated on full-mask boards — every ground-truth board supported, `+12/-12` margins decoding back to the
truth, and a one-cell corruption decoding to a valid board that differs from the corruption — and on partial masks
it is defined only over the labelled cells; a row with no labelled cell has `34,507` co-optimal boards, no unique
maximum, and is excluded from the decode with that reason rather than decoded.** The committed decoder is not
edited; it never receives such a row, and the exclusion is by index filter, stated in every report.

## Deviations and defects, recorded

- **The card's admission required the frontier cap to fire; it did not fire** (`0/12`). That criterion presupposed
  the unboundedness the pass was testing, and the test refuted it. Recorded as a deviation, not smoothed over; the
  kill criterion `exp113-bounded` is met on the classification, which does not depend on the cap firing.
- **The `12` sampled partial boards were all `known == 0`**, because the census contains no intermediate mask. This
  is why the `12`-board sample is representative of the *actual* class rather than of a hypothetical one.
- **Cost**: evidence `360.4` s and reconcile `60.5` s, both inside the declared `2,800` s; peaks `1.60` GB and
  `0.27` GB inside the declared `1,536` MiB. The evidence job ran close to its cap (`1.60` of `1.61` GB) on the
  `34,507`-profile trace — measured, not assumed, and it is the same retention that killed EXP-112's first score.
- **Launch budget**: both launches carried `launch-budget-bypassed` with a written reason on argv
  (`runs/exp113-evidence-job.json`, `runs/exp113-reconcile-job.json`), exactly as before. Nothing here relabels a
  bypass as priced, and no staged pricing was implemented.

## What this closes, and what it does not

Closes: V-333's unverified claim is replaced by an executed one, `1,348` rows stop being an unexplained exclusion
and become a classified boundary with a reason, and the decoder's scope is written down where the claim is made.

Does not close: `n* = 2,824` vs `1,728` states, the `exp112-unresolved` status, `exp111-indeterminate`,
`read103b-unadmitted`, and the one-sided/sequential decision-rule question. Those stay with the owner. **Queue,
hold and `all_three` are not measured** by this pass and the board figure is not substituted for them.
