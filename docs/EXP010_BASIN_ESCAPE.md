# EXP-010 - does a modest escape from the committed answer reach the truth's basin?

Status: **`basin-escape-stalls`, explanation `ridge-blocked`, 2026-11-18.** Receipt
[exp010-basin-escape.json](exp010-basin-escape.json), card
[EXPERIMENT_CARDS.md](EXPERIMENT_CARDS.md#exp-010---does-a-modest-escape-from-the-committed-answer-reach-the-truths-basin),
instrument `src/tetris_vision/basin_escape.py`, harness `scripts/exp010_basin_escape.py`,
contracts `tests/test_basin_escape.py` and `tests/test_exp010_receipt.py`.

## The question

EXP-009 closed the objective-side explanation: the terminal objective's minimum is the truth in
`32/32` cases and every committed answer is a local minimum of that same loss. The surviving
explanation is **basin selection** - the descent leaves the straight line and stops in a basin of a
sound loss - and the cheap follow-up it named is this card: no search, EXP-008's committed answers,
and a declared escape from each answer. Two things had to be measured rather than asserted:

1. **Is there really a ridge between the answer's basin and the truth's?** A straight translation
   line from the answer to the truth, scored on the terminal objective, gives the crest's distance,
   the barrier's height as a fraction of the answer's own excess, and `2 x crest distance` as the
   1-D proxy for how far apart the two basins' edges sit.
2. **Does a modest escape cross it?** Eight directions at `0.75` and `1.5` cell, the best seed, then
   a bounded coordinate descent on the ladder `0.5 -> 0.25 -> 0.125 -> 0.0625` cell, two sweeps per
   step, inside a `2.5`-cell box. The escaped point is priced in the campaign's own unit - corner
   errors in effective cells against the same `0.25` fail bar - so it is directly comparable with
   EXP-005 through EXP-009.

A third reading licenses the shortcut at all: the committed answers are rebuilt from EXP-008's
receipt and their corner errors compared with that receipt's published per-case numbers. If the
profile-only reconstruction diverges from the search-run picture, the card publishes the divergence
and no basin claim follows. The instrument is **translation-only** - rotation and scale are held at
the answer's own values - and that limit is in the card before the run.

## Result

| Measurement | `heldout_mobile_dark` | `heldout_custom_same` | `heldout_handheld_1bit` | pooled |
|---|---|---|---|---|
| Cases | 10 | 10 | 12 | 32 |
| Committed answer mean cell error | 0.027 | 0.060 | 1.281 | 0.507 |
| **Escaped mean cell error** | **0.025** | **0.055** | **0.421** | **0.183** |
| Escaped p95 | 0.079 | 0.199 | 1.301 | 0.697 |
| Escaped cases inside `0.25` | 10/10 | 10/10 | **5/12** | **25/32** |
| Escaped cases inside `0.10` | - | - | - | 18/32 |
| Cases whose escape lowered the objective | 1/10 | 3/10 | **12/12** | 16/32 |
| Cases whose escape moved nearer the truth | 1/10 | 2/10 | **12/12** | 15/32 |
| Mean distance to truth: answer -> escaped | 0.018 -> 0.012 | 0.045 -> 0.036 | **1.254 -> 0.199** | 0.490 -> 0.090 |
| Barrier ratio (mean over defined cases) | 1.000 (4 defined) | 1.000 (9 defined) | **2.274** (11 defined) | 1.584 (24 defined) |
| Cases with barrier ratio > `1.05` | 0/10 | 0/10 | **11/12** | 11/32 |
| Boundary separation (1-D proxy), mean cells | 0.016 | 0.016 | **1.197** | 0.459 |
| Blind-control escaped mean cell error | - | - | - | 1.922 (0/32 inside `0.25`) |

- **The card does not pass: `basin-escape-stalls`.** The escaped mean is `0.183` cell (inside the
  `0.25` fail bar, better than EXP-009's `0.507` baseline), but p95 is **`0.697`** against the `0.40`
  bar and **`25/32`** cases are inside `0.25` against the required `29`; max `1.534`. The blind
  control is clean (`0/32` inside `0.25`, `1.922` cells mean) and the mean latency is `1.951` s
  against the `5.0` s bar, so the fail is accuracy, not cost, not control.
- **P3 is met: the shortcut is faithful.** Every committed answer's corner errors reproduce EXP-008's
  published per-case numbers to a maximum deviation of **`4.9e-11`** cell, and the re-derived
  per-client means are exactly EXP-008's (`1.281` / `0.060` / `0.027`, pooled `0.507`). The
  profile-only route reads the search-run picture; it does not diverge from it.
- **P2 is met: a real ridge separates the two basins on the client that fails.** `11/12` aliased
  cases have a barrier ratio above `1.05` (mean **`2.274`**, i.e. the objective climbs to more than
  twice the answer's own excess before it can descend to the truth), with a mean boundary separation
  of **`1.20`** cell and `0.875` interior minima per pooled line. On the two solved clients the
  barrier is undefined (`1.000` where defined) because the answer already sits on the truth - the
  declared `null` rule, with the counts published.
- **P1 is missed: the escape crosses part of the gap, not the bar.** `5/12` aliased cases escape to
  `<= 0.25` cell with a strictly lower objective, against the pre-registered `8/12`. What the escape
  does do is unambiguous and one-directional: **`12/12`** aliased answers lower the objective and
  **`12/12`** move nearer the truth, cutting the client's mean from `1.281` to **`0.421`** (`3.0x`)
  and its p95 from `1.633` to `1.301`, at a mean escape distance of `0.199` cell from a starting
  distance of `1.254`.
- **Cost is reported separately and does not bind on this run.** Latency mean `1.951` s (`1.961`
  median, `2.159` p95, `2.248` max) against the `5.0` s bar, phases line `0.566` / escape `0.593` /
  control `0.586` / case build `0.193` s, `124.4` terminal-objective evaluations per case, job
  `182.0` s wall and `378,036,224` B peak commit (`360` MiB against the `1.5` GiB ceiling). That is
  **`6.7x` cheaper per case than EXP-009's `12.988` s** and `2.7x` cheaper than EXP-006's `5.201` s,
  entirely because the `9.7` s search is not re-run. The shortcut's latency win is real, and it is
  only usable because P3 shows the reading is faithful.

## What this means

1. **Basin selection is supported as the cause of the registration gap, with one clause left open.**
   Two measurements carry it: the ridge is real and large on the failing client (`11/12` cases above
   `1.05`, mean `2.27`, separation `1.20` cell), and a declared escape improves every one of those
   cases and moves it toward the truth. That is the picture the card was built to distinguish from
   "the loss is wrong" (EXP-009 refuted) and from "the answer is already the best point" (refuted by
   the `12/12` improvements). The open clause is the pre-declared one: this escape family does not
   cross far enough, so basin selection is the *cause* but this *instrument* does not close the bar.
2. **The card's decision branch applies verbatim.** `basin-escape-stalls` with P2 met says the ridge
   is real and this family cannot cross it, so the next instrument is **a stronger escape** - more
   seeds, a wider box, or a second ladder - and explicitly **not** a new objective, a new renderer or
   a learned registration head. EXP-002 stays unstarted and registration stays unsolved.
3. **The escape costs almost nothing and is safe on solved cases.** `1.95` s per case, `0/32` blind
   control, and on the two solved clients it changes the answer in only four of twenty cases: mobile
   is untouched in nine of ten and improves one (`0.109` -> `0.095`), custom improves two and moves
   one by `+0.005` cell, so the means go `0.027` -> `0.025` and `0.060` -> `0.055` with no case
   leaving `0.25`. A stronger escape can therefore be added to the pipeline without risking the
   clients that already pass.
4. **What the reading does not say.** It is translation-only: a basin displaced by rotation or scale
   would look like a ridge this instrument cannot climb, so the `11/12` ridge counts are consistent
   with rotation/scale error and are not evidence against it. It is a 1-D line proxy for a boundary
   separation, one declared escape family, and one draw. The card named these limits before the run;
   they bound the claim to "a translation ridge of about `1.2` cell separates answer from truth on
   this client, and one declared escape spends `0.199` cell of a `1.254`-cell gap".

## Post-hoc diagnostics (labelled, outside the verdict)

- The five aliased cases that reach `0.25` land at `0.215`-`0.250` cell, and the seven that do not
  land at `0.291`-`1.036` cell (case means): all twelve improve and all twelve move toward the truth,
  so the escape is uniformly partial rather than bimodal, and the misses are not a different
  population from the hits.
- Mean boundary separation (`1.20` cell) is close to the mean answer distance (`1.254` cell): the
  crest sits almost exactly halfway, which is what a ridge between two basins of comparable size
  looks like, and it is consistent with the escape's `0.199`-cell travel being roughly one sixth of
  the distance it would need to cover.
- The barrier ratios on the solved clients (`1.000` where defined) are not a second reading of the
  ridge; they are the `null`-rule's complement, published so the table has no silent gaps.

## Defects fixed in this pass

- **V-208** - the harness imported `offset_px` from `basin_escape`, where it does not live, inside
  the per-case function, so the first declared launch died after `104.6` s with no case measured. All
  harness imports are now at module scope, and `HarnessImportTests` asserts the harness's import
  surface.
- **V-209** - the harness passed a point where `offset_cells` takes a quad, and the second launch
  died after `105.5` s with no case measured. Both offsets now go through
  `basin_escape.offset_of(point_px, quad_px)`, whose signature states which argument is which, with
  `OffsetOfTests` pinning its contracts.
- Both failures are disclosed in the card's pre-run amendments, and the third launch
  (`runs/exp010-r3-job.json`, `passed`, `184.9` s) is the one this receipt reports. Neither failed
  launch produced a receipt or a case reading.

## Reproduction

```
$ .venv/Scripts/python.exe scripts/run_bounded.py --memory-mib 1536 --wall-seconds 1200 \
    --work-items 32 --receipt runs/exp010-r3-job.json -- bash -c \
    '.venv/Scripts/python.exe scripts/exp010_basin_escape.py \
       --receipt docs/exp010-basin-escape.json --cases 32'
```

The receipt carries the population and draw indices, the answers' source receipt, the declaration
(line sampling, the escape ring and ladder, the box, the translation-only flag, the control, the bars,
the fidelity tolerance and both predictors), the per-case committed-answer corner errors and their
deviation from EXP-008, the answer's offset, the full line trace with its crest, barrier ratio,
separation, interior minima and truth-minimum flag, the escape's seeds, seed values, escaped point,
improvement and distances, the escaped point's corner errors, the blind control's readings and corner
errors, the evaluation counts and per-phase latencies, the pooled and per-client summaries including
the fidelity block, the wall and commit bound, and the SHA-256 of `render_v3.py`,
`render_compare.py`, `family_search.py`, `appearance_match.py`, `blur_continuation.py`,
`objective_profile.py`, `basin_escape.py`, `refine.py`, the harness, the EXP-003 builder and the
EXP-008 receipt it re-reads. `tests/test_exp010_receipt.py` re-derives every published summary number
from the per-case rows, re-decides both basin predictors and the fidelity clause, re-decides the
reading from the bars, re-checks the control, the line arithmetic and the escape's own bookkeeping,
and asserts the committed answers are EXP-008's.
