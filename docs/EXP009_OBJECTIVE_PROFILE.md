# EXP-009 - is the terminal objective's minimum displaced from the truth?

Status: **`objective-profile-stalls`, explanation `descent-lost`, 2026-11-18.** Receipt
[exp009-objective-profile.json](exp009-objective-profile.json), card
[EXPERIMENT_CARDS.md](EXPERIMENT_CARDS.md#exp-009---is-the-terminal-objectives-minimum-displaced-from-the-truth),
instrument `src/tetris_vision/objective_profile.py`, harness `scripts/exp009_objective_profile.py`,
contracts `tests/test_objective_profile.py` and `tests/test_exp009_receipt.py`.

## The question

EXP-008 measured a pattern it could describe but not explain: every one of the `32` cases ended at a
**worse** objective value than the truth's (`1-bit` `5.13x`, mobile `2.51x`, custom-skin `1.25x`), and
the aliased client's answers were a consistent displacement (`1.03`-`1.36` cells) rather than a
scatter. Two explanations were left standing and they point at different work:

1. the **terminal objective's own minimum is displaced** from the truth in the same direction and by
   the same amount as the answers - in which case no search of this loss can register the aliased
   client, and the loss is the wall; or
2. the loss is sound and the **answers already sit at local minima** of it - in which case the
   descent is lost between basins and the next instrument is search-side.

The card states both as refutable predictors before any measurement, and names what each reading
would settle. It also states the instrument's limit before the run: the profile moves the board along
the centre's own lattice axes while **holding rotation and scale fixed**, so it reads a
*translation* profile and cannot attribute an answer's error to rotation or scale. A reading of
"no displacement" therefore excludes displaced *translation*, not displaced geometry in general - and
that is enough to decide between the two explanations above, because the answers' error *is* mostly
translation (mobile `0.027` cell with every rotation and scale box free).

## What the instrument does

EXP-008's continuation search is re-run unchanged - same five-parameter family, nine declared seeds,
sieve, `16 -> 8 -> 4 -> 1` pyramid, box, template rule, EXP-003 re-render seed, `2.5`-cell start and
`1.0/0.5/0.25/0.125`-cell softening schedule - so this experiment's answers and corner errors come
from the instrument that produced the pattern it is asked about. A contract asserts the answers are
EXP-008's (`1,140` warps, the same schedule and levels) and that the draw is EXP-008's case for case.

Around the truth and around the found answer the **terminal objective** - the matched loss at the
finest level's sigma, gain and bias fitted at every point - is evaluated on a declared grid of
translation offsets in cells:

- truth: `13x13` over `+/-1.5` cell at `0.25`-cell spacing (`169` evaluations);
- answer: `9x9` over `+/-0.5` cell at `0.125`-cell spacing (`81` evaluations);

each grid minimum refined by four ternary steps per axis (`0.5` cell -> `0.031` cell), `286`
evaluations per case in total. Per case the receipt publishes both profiles' values, minima and dips,
the answer's centre offset from truth, the cosine between them, their magnitude ratio, and whether a
minimum landed on the declared extent (a lower bound rather than a measurement). `dip` is published
as a fraction of that case's matched start-to-truth gap.

The truth-centred profile is defined through the truth, so it is an **instrument reading** like
EXP-008's path reading; the answer-centred profile is not. Neither is an inference path, neither
feeds a search, and no trainable component exists in this experiment.

## Result

| Client | Cases | Mean corner error | p95 | Cases inside `0.25` | Truth-profile displacement | Answer dip (fraction of gap) | Answers at a local minimum | EXP-006 / EXP-007 / EXP-008 mean |
|---|---|---|---|---|---|---|---|---|
| `heldout_mobile_dark` | 10 | 0.027 | 0.081 | **10/10** | `0.000` `10/10` | 0.003 | 10/10 | 0.011 / 0.020 / 0.027 |
| `heldout_custom_same` | 10 | 0.060 | 0.200 | 9/10 | `0.000` `10/10` | 0.010 | 10/10 | 0.242 / 0.073 / 0.060 |
| `heldout_handheld_1bit` | 12 | **1.281** | 1.633 | **0/12** | **`0.000` `12/12`** | 0.006 | **12/12** | 1.750 / 1.974 / 1.281 |
| **pooled** | **32** | **0.507** | **1.576** | **19/32** | `0.000` `32/32` | 0.006 | **32/32** | 0.735 / 0.769 / 0.507 |

- **The card does not pass: `objective-profile-stalls`.** Mean `0.507` cells against the `0.25` fail
  bar, p95 `1.576` against `0.40`, `19/32` inside `0.25` against the required `29` (`17/32` inside
  `0.10`), max `1.709`. All `32/32` improve on the declared `2.508`/`2.551` start, the truth is in the
  family `32/32`, no case finishes on a declared box wall (`0` centre, `0` rotation, `0` scale), gains
  stay at `0.987`-`0.990`, and the geometry-blind control is clean (`0/32` inside `0.25`, `5.244`
  cells mean). The corner numbers are EXP-008's because the search is; that is the point of the
  comparability contract, not a coincidence.
- **P1 is missed outright, in the strongest possible form: the objective's minimum is the truth.**
  `0/12` aliased cases meet the displacement condition against the required `8/12`, and not because
  the direction or magnitude bars were close - the truth profile's minimiser is exactly `(0, 0)` in
  **`32/32`** cases, with a dip of exactly `0.0` in all three clients. The terminal objective, at the
  truth, prefers the truth to every translation within `1.5` cells at `0.25`-cell resolution and
  `0.03`-cell refinement. The answers' `1.09`-`1.34`-cell displacement is therefore **not** mirrored
  by the loss: the objective contains no better place where the answers sit, and none where the
  answers point. That branch of the card's decision - the objective as the wall - is refuted by its
  own instrument.
- **P2 is met: the answers are local minima of that same objective.** `12/12` aliased cases (bar
  `10/12`), `32/32` pooled, have an answer-profile dip below `0.05` of the start-to-truth gap (pooled
  mean `0.0062`, largest single case `0.0423`). The answers are not points part-way down a slope the
  profile can see; they are points the descent cannot improve within `+/-0.5` cell without leaving
  the basin.
- **The card's decision branch applies verbatim: `descent-lost`.** Accuracy missed, P1 missed, P2
  met - the loss is sound and the family search stops at minima of it, so the next instrument is
  search-side rather than objective-side. The verdict is the corner error; the explanation is
  reported beside it and did not make anything pass.
- **Cost is reported separately and, on this run, it binds.** Latency mean `12.988` s (`13.377`
  median, `14.508` p95, `16.610` max) against the `5.0` s bar. Phase means: search `9.662` s, control
  `9.624` s, truth profile `2.175` s, answer profile `1.143` s - the profile itself is `3.3` s, and
  the search is `2.8x` EXP-008's `3.460` s **on identical code and the same `1,140` warps**, so this
  run's clock is partly the host (the machine sat at `24` GB of its `46.9` GB commit charge with a
  browser and a WSL VM resident) and not the instrument. Job `844.9` s wall, peak commit
  `466,825,216` B (`445` MiB against the `1.5` GiB ceiling). `cost_bound: false` because the accuracy
  band is missed, not because the clock is: the card's bars are not re-scored for either.
- **Cheaper comparison, named as the next step.** EXP-008's receipt already holds this draw's answers
  at the unchanged search, so a basin-escape reading can be scored by re-reading those answers and
  profiling only - `3.3` s per case instead of `13.0` s, no search re-run, no new render draw. That is
  the cheaper instrument the next card should use; it is named here and not started.

## What this means

1. **The endpoint-worse-than-truth pattern is not a displaced objective minimum.** Every case's
   terminal objective is minimised at the truth to sub-cell resolution, so the `4.24x`-`6.37x` (per
   case, `1-bit`) residual excess that the answers end at is a property of *where the descent stops*,
   not of the loss's geometry. The objective-side explanation that EXP-008 left standing is retired
   by measurement.
2. **The trap is between basins, and that is now a measured statement rather than a hypothesis.**
   Taken with EXP-008's path reading (the straight line from the start to the truth descends
   everywhere), this card's P2 says the answers are local minima: the descent leaves the straight
   line, arrives at a basin of the same loss, and cannot improve there by translation. The next
   instrument should therefore be a **basin-escape** one over the existing answers - a declared
   multi-start or coarse-grid reading around each answer's basin - not another objective change.
3. **Five mechanisms have now been excluded by measurement on the aliased client:** the family's
   width (EXP-006), the template mismatch (EXP-007), the objective's global separation (EXP-007),
   path roughness (EXP-008), and - with this card - a displaced terminal-objective minimum. What
   survives is the search's own basin selection. Registration stays unsolved, EXP-002 stays
   unstarted, and no learned renderer is commissioned.
4. **The instrument's stated limit matters and is respected.** A translation-only profile cannot
   exclude a displaced *rotation* or *scale*. That is why the reading is reported as excluding
   translated minima only, and why the mobile client - which fits inside `0.027` cell with all boxes
   free - is what makes "the answers' error is translation" a measurement rather than an assumption.
5. **Cost is a design constraint now, not a footnote.** This instrument spends `3.3` s per case to buy
   an explanation and `9.7` s (today) on a search whose answers already exist in a committed receipt.
   Re-using committed answers is the next card's first design rule.

## Post-hoc diagnostics (labelled, outside the verdict)

- Every case's answer still ends above the objective's own value at the truth: per-case ratio of
  matched final to matched truth residual `1.02`-`10.21`, with the aliased client at `4.24`-`6.37`
  (`5.13x` mean in EXP-008). This is a description of the receipt, not a new reading.
- The answer profiles' minima are at the answer's own centre in every case (`32/32`), i.e. moving by
  `0.125` cell in any direction does not reduce the loss; the answer dip fractions are `0.000`-`0.042`
  of the case's gap. It is the same statement as P2, read per case rather than as a count.
- The aliased client's answer magnitudes are `0.670`-`1.339` cells (mean `1.213`), consistent with
  EXP-008's `1.03`-`1.36` and again a displacement rather than a scatter.

## Defects fixed in this pass

- **V-206** - `objective_profile.offset_px` mapped a `v`-axis offset through the wrong sign of the
  lattice's flip (`+sv` where the family's map carries `-sv`), so a declared `(du, dv)` would have
  moved the board along a mirrored axis and every displacement reading would have been measured in
  the wrong frame. Caught before the card's commit by
  `tests/test_objective_profile.py::test_offset_cells_inverts_the_parameterisation`; the mapping is
  now built as the family's own `R @ diag(su, -sv)` and the round trip through
  `corners_from_parameters` is asserted to `1e-4` cell.
- **V-207** - the harness's `predictions()` raised `KeyError` on a summary that lacked a declared
  client, as the one-case smoke did, instead of saying which client was missing. Caught by the
  pre-run smoke; it now raises `ValueError` naming the missing client(s), and the rule is asserted by
  `tests/test_exp009_receipt.py::test_predictions_refuse_a_subset` - the predictors are defined on
  the shared draw, not on a subset.

## Reproduction

```
$ .venv/Scripts/python.exe scripts/run_bounded.py --memory-mib 1536 --wall-seconds 2400 \
    --work-items 32 --receipt runs/exp009-r1-job.json -- bash -c \
    '.venv/Scripts/python.exe scripts/exp009_objective_profile.py \
       --receipt docs/exp009-objective-profile.json --cases 32'
```

The receipt carries the population and draw indices, the declaration (answers-from, terminal sigma,
both profile grids with their refinement, the translation-only flag, family, objective, sigma
schedule, photometric fit, template rule, levels, seeds, sieve, box, start, bars, control and both
predictors), the per-case start/final/control corner errors, both profile value grids with their
minima, dips, edge flags and evaluation counts, the answer offset, cosine and ratio, the plain and
matched residuals at the truth, at the start, at the answer and for the control, the fitted gain and
bias, the per-case parameters, seed winner, sieve ranking and box bindings, the pooled and per-client
summaries including the dip statistics and the per-phase latencies, the wall and commit bound, and
the SHA-256 of `render_v3.py`, `render_compare.py`, `family_search.py`, `appearance_match.py`,
`blur_continuation.py`, `objective_profile.py`, `refine.py`, the harness and the EXP-003 builder it
reuses. `tests/test_exp009_receipt.py` re-derives every published summary from the per-case rows,
re-decides both predictors from their own declared numbers, re-decides the reading from EXP-006's
bars, re-checks the control and the edge flags, asserts the bars are EXP-006's, asserts the draw and
the answers are EXP-008's, and asserts each profile costs exactly what the card declared.
