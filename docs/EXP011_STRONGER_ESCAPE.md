# EXP-011 - can a stronger escape cross the ridge EXP-010 measured?

Status: **`basin-escape2-stalls`, explanation `ridge-not-crossed`, 2026-11-18.** Receipt
[exp011-stronger-escape.json](exp011-stronger-escape.json), card
[EXPERIMENT_CARDS.md](EXPERIMENT_CARDS.md#exp-011---can-a-stronger-escape-cross-the-ridge-exp-010-measured),
instrument `src/tetris_vision/stronger_escape.py`, harness `scripts/exp011_stronger_escape.py`,
contracts `tests/test_stronger_escape.py` and `tests/test_exp011_receipt.py`.

## The question

EXP-010 measured a ridge on the aliased client (barrier ratio `2.274` in `11/12` cases, boundary
separation `1.20` cell) and showed its declared ring (`0.75`, `1.5` cell) travelled `0.199` cell of a
`1.254`-cell gap, reaching the `0.25` bar in `5/12` cases. The branch it declared is this card: the
**same committed answers** re-read from EXP-008's receipt, the same eight directions at **`2.0` and
`2.5` cell**, the same halving descent ladder in a `3.5`-cell box, profile-only, with no search, no new
objective and no learned head. The pre-registered claims were that the wider ring reaches the bar in
`8/12` aliased cases (P1), that `8/12` escaped points end nearer the truth than their measured crest
(P2), and that the shortcut stays faithful (P3). All four outcomes were fixed in the card before the
run: crossing into the bar, crossing short, overshooting into a worse or unhelpful basin, and stalling
- with what each would mean for registration.

## Result

| Measurement | `heldout_mobile_dark` | `heldout_custom_same` | `heldout_handheld_1bit` | pooled |
|---|---|---|---|---|
| Cases | 10 | 10 | 12 | 32 |
| Committed answer mean cell error | 0.027 | 0.060 | 1.281 | 0.507 |
| **Wide-escape mean cell error** | **0.125** | **0.142** | **1.325** | **0.580** |
| Wide-escape p95 | 0.148 | 0.195 | 1.696 | 1.590 |
| Wide-escape cases inside `0.25` | 10/10 | 10/10 | **0/12** | **20/32** |
| Wide-escape cases inside `0.10` | - | - | - | **1/32** |
| Cases whose escape lowered the objective | 1/10 | 1/10 | 9/12 | 11/32 |
| Cases whose escape moved nearer the truth | 1/10 | 2/10 | **2/12** | 5/32 |
| Cases past their measured crest | 0/10 | 1/10 | **1/12** | **2/32** |
| Mean distance to truth: answer -> escaped | 0.018 -> 0.118 | 0.045 -> 0.122 | **1.254 -> 1.290** | 0.490 -> 0.559 |
| Barrier ratio (mean over defined cases) | 1.000 (4) | 1.000 (9) | **2.274** (11) | 1.584 (24) |
| Boundary separation, mean cells | 0.016 | 0.016 | **1.197** | 0.459 |
| Blind-control escaped mean cell error | - | - | - | 2.309 (0/32 inside `0.25`) |

- **The card does not pass: `basin-escape2-stalls`.** The wide ring's pooled mean is **`0.580`**
  against the `0.25` fail bar and *worse than the committed answers'* `0.507`; p95 `1.590` against
  `0.40`; **`20/32`** cases inside `0.25` against the required `29`; `1/32` inside `0.10` where
  EXP-010's narrow ring had `18/32`; max `1.789`. Every one of those numbers is a miss, and the blind
  control is clean (`0/32`, `2.309` cells), so it is not a control artefact.
- **The wide ring makes every client worse than the answers it started from**, not just the failing
  one: mobile `0.027` -> **`0.125`**, custom `0.060` -> **`0.142`**, aliased `1.281` -> **`1.325`**.
  EXP-010's narrow ring reduced all three (`0.025`, `0.055`, `0.421`). Widening the ring is not a
  neutral experiment that merely fails to help; it is actively harmful in the campaign's own unit.
- **P1 is missed outright: `0/12` aliased cases** reach `0.25` with a lower objective, against the
  pre-registered `8/12`. **P2 is missed as well: `1/12`** escaped points end nearer the truth than
  their crest, against `8/12` - so the wider ring did not cross the ridge either. The mechanism claim
  fails together with the accuracy claim, which is what makes the reading unambiguous.
- **P3 is met: the shortcut is still faithful.** The committed answers reproduce EXP-008's published
  per-case corner errors to a maximum deviation of **`4.9e-11`** cell and its per-client means exactly
  (`1.281` / `0.060` / `0.027`), so this result is about the escape, not about a drifted baseline.
- **The declared branch is `stalls`, and it applies verbatim:** ridge crossing is not a cheap
  escape-side fix, so the next instrument must change the **search** - a multi-start or a coarse
  global sweep over the five-parameter family - rather than the escape budget. Registration stays
  unsolved and EXP-002 stays unstarted.
- **The overshoot rule did not trigger, and that is reported as measured rather than re-scored.** The
  declared rule needed the aliased mean to rise *and* fewer than `6/12` cases to improve; the mean did
  rise (`1.281` -> `1.325`) but `9/12` cases lowered the objective, so the rule fell through to the
  accuracy bars. What the receipt shows plainly is the shape the rule was written to catch: the
  objective fell in `9/12` aliased cases while only `2/12` moved nearer the truth and the mean
  distance to truth *rose* (`1.254` -> `1.290`). Outside the neighbourhood EXP-009 profiled, the
  terminal loss prefers points that are further from the truth - a post-hoc description of this
  receipt, labelled as such and outside the verdict.
- **Cost, separately, and it does not bind:** latency mean `1.775` s (`1.785` median, `2.064` p95,
  `2.178` max) against the `5.0` s bar, `126.6` evaluations per case, job `164.7` s wall and
  `377,729,024` B peak commit (`360` MiB against `1.5` GiB). That is cheaper per case than EXP-010's
  `1.951` s and `6.7x` cheaper than EXP-009's `12.988` s - the cost of a wider ring is not the
  problem; the ring's reach is.

## What this means

1. **Widening the escape is the wrong direction, and this card closes it by measurement.** The one
   budget the campaign had named as the cheap fix - a ring that straddles the measured `1.20`-cell
   ridge - is measured and fails on every statistic while making all three clients worse. The
   declared `stalls` branch therefore applies: the next instrument changes the search, not the escape.
2. **EXP-010's narrow ring remains the best escape the campaign has.** `0.183` pooled against `0.580`
   here, `5/12` aliased cases at the bar against `0/12`, and it did not harm the solved clients. Any
   pipeline that wants an escape should keep that ring and treat a wider one as refused.
3. **The ridge is still there and still un-crossed.** The barrier statistics are byte-identical to
   EXP-010's (`24` defined cases, mean `1.584`, `11/32` above `1.05`, `1.197`-cell separation on the
   aliased client) because the line reading is the same instrument on the same answers; what changed
   is only the ring, and it did not get past the crest in more than `1/12` aliased cases.
4. **The objective's preference and the truth diverge outside the profiled box.** EXP-009's profile
   covered `+/-1.5` cell of translation around the truth and found the truth minimal everywhere in it.
   A ring at `2.0`-`2.5` cell from the answer reaches up to `3.7` cell from the truth, and there the
   loss has lower values at wrong geometries on `9/12` aliased cases. That is a description of this
   receipt (post-hoc, outside the verdict), and it tells the search-side instrument where to be
   careful: a global sweep must not simply follow the loss downhill on this client.
5. **What the reading does not say.** It is translation-only, a 1-D line proxy for the ridge, one
   draw and **one ring** - so it bounds the budget, not the space of escapes. A search-side
   instrument is now the named next step precisely because two escape budgets have been measured and
   the second was worse.

## Defects fixed in this pass

- **V-210** - the harness published the per-client crest count as `crossed` while `predictions` read
  `crossed_cases`, so the first launch measured all `32` cases in `163.7` s and then died writing the
  receipt. No receipt exists from that launch; the card discloses it, the key is unified, and
  `tests/test_stronger_escape.py::test_the_summary_block_carries_every_key_the_predictors_read` runs
  the harness's own summary through `predictions` and `verdict` so the class fails in the suite. The
  `16` first-launch case lines that survived its crashed log match this receipt's re-run to printed
  precision (answer/escaped/control means within `5e-4` cell, crest within `5e-3`, fidelity deviation
  identical, crossing flags identical), so the fix changed no measurement; the other `16` lines were
  lost with the process.

## Reproduction

```
$ .venv/Scripts/python.exe scripts/run_bounded.py --memory-mib 1536 --wall-seconds 1200 \
    --work-items 32 --receipt runs/exp011-r2-job.json -- bash -c \
    '.venv/Scripts/python.exe scripts/exp011_stronger_escape.py \
       --receipt docs/exp011-stronger-escape.json --cases 32'
```

The suite on this tree: `2321` tests, `OK`, exit `0`, `310.0` s under `scripts/run_bounded.py`
(`runs/full-suite-r22-job.json`, `685,580,288` B peak commit); the receipt contract is
`tests/test_exp011_receipt.py`, `13` tests, all green.

The receipt carries the population and draw indices, the answers' source receipt, the declaration
(the `2.0`/`2.5`-cell ring, its `3.5`-cell box, the halving ladder, the `41`-sample line, the
translation-only flag, the blind control, the bars, the fidelity tolerance and all three predictors
with the overshoot rule), the per-case committed-answer corner errors and their deviation from
EXP-008, the answer's offset, the full line trace with crest, barrier ratio, separation, interior
minima and truth-minimum flag, the wide escape's seeds, seed values, escaped point, improvement,
distances and crest crossing, the escaped and blind points' corner errors, the evaluation counts and
per-phase latencies, the pooled and per-client summaries, the wall and commit bound, and the SHA-256
of `render_v3.py`, `render_compare.py`, `family_search.py`, `appearance_match.py`,
`blur_continuation.py`, `objective_profile.py`, `basin_escape.py`, `stronger_escape.py`, `refine.py`,
the harness, the EXP-010 build helper, the EXP-003 builder and the EXP-008 receipt it re-reads.
`tests/test_exp011_receipt.py` re-derives every published summary number from the per-case rows
(means, p95, inside-`0.25` and inside-`0.10` counts, per-client blocks, escape travel, crossed counts,
barrier figures, the fidelity clause and the cost block), re-decides both basin predictors, the
overshoot rule, the branch order and the verdict, and checks the committed answers are EXP-008's.
