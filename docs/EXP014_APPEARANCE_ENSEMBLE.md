# EXP-014 — is the aliased client's ridge a template-draw artefact?

Status: **`ensemble-inert`, explanation `draw-noise-is-a-second-order-term`, 2026-11-19.** The ridge
EXP-010 measured between the committed answer and the truth on `heldout_handheld_1bit` (`2.274`) is
**not** a template-draw artefact: the mean over `8` independent appearance draws of the truth state,
all at the capture's own geometry, removes `0.0253` of the answer's `1.2735` excess - **2.0%** of the
ridge - and no aliased case reaches the `1.05` bar. Card
[EXPERIMENT_CARDS.md](EXPERIMENT_CARDS.md#exp-014---is-the-aliased-clients-ridge-a-template-draw-artefact),
instrument `src/tetris_vision/appearance_ensemble.py`, harness
`scripts/exp014_appearance_ensemble.py`, contracts `tests/test_appearance_ensemble.py` and
`tests/test_exp014_receipt.py`, receipt [exp014-appearance-ensemble.json](exp014-appearance-ensemble.json).

## The question

Thirteen experiments in this campaign compared each capture against **one** appearance draw of the
truth state. That draw is one sample from the client's render distribution, and on the aliased client
the residual at the *correct* geometry is `0.009156` against a `0.096` start-to-truth contrast
(EXP-007), so a few per cent of the objective is appearance the capture and the template do not share.
Two explanations fit the `2.274` ridge that survived the escape ring (EXP-010/011), the multi-start
sweep (EXP-012) and the two-raster gate (EXP-013):

- the ridge is **draw noise**, in which case a lower-variance template estimator - the mean over `K`
  draws - should flatten it; or
- the ridge is **state-independent** appearance structure, in which case no estimator over draws can
  move it.

EXP-014 separates those with no search. The estimator is the mean over the first `K` independent draws
of the truth state's appearance, `K in {1, 2, 4, 8}`, each draw reproducing the capture's cell size so
that cell size, icon size, layout, canvas and lattice are identical and only the renderer's stochastic
detail differs. `K = 1` is the published instrument, not a re-implementation: the harness refuses to
start unless the first draw is EXP-003's declared re-render seed and the `K = 1` line reproduces
EXP-010's per-case values.

## Result

**`ensemble-inert`.** On `heldout_handheld_1bit` the mean barrier ratio is **`2.2735`** at `K = 1` and
**`2.2483`** at `K = 8`: a fall of `0.0253`, **`2.0%`** of the ridge's own excess above `1.0`, against a
declared material-fall bar of `0.25`. **No** aliased case is at or below `1.05` in any `K` (`0/12`, bar
`8/12`), `6` of the `11` defined cases fall and `5` rise, and the per-case changes are within a few
hundredths (`5.48 -> 5.51`, `2.75 -> 2.52`, `2.67 -> 2.65`, `1.33 -> 1.33`). The solved clients do not
move at all: their answer-to-truth lines are monotone (`barrier 1.000`) at every `K`, so there is no
ridge for the estimator to act on and nothing to gain or lose.

| Client | Cases | Answer distance | K = 1 | K = 2 | K = 4 | K = 8 | At/below 1.05 | Truth is line minimum |
|---|---|---|---|---|---|---|---|---|
| `heldout_custom_same` | 10 | `0.046` cell | `1.000` | `1.000` | `1.000` | `1.000` | `9/10` | 7 |
| `heldout_mobile_dark` | 10 | `0.018` cell | `1.000` | `1.000` | `1.000` | `1.000` | `4/10` | 0 |
| `heldout_handheld_1bit` | 12 | `1.213` cells | **`2.2735`** | `2.2573` | `2.2546` | **`2.2483`** | **`0/12`** | 10 |
| **pooled** | **32** | - | `1.5837` | `1.5763` | `1.5750` | `1.5721` | `13/24` | 17 |

Barriers are defined only where the answer sits above the truth on the line (`24/32` pooled, `11/12`
on the aliased client); an undefined case is reported as `null` with `gap_positive: false` and is never
scored as if it had a value, exactly as EXP-008 and EXP-010 did.

### The draws do move the landscape - thinly

**P1 is met, and it is met thinly.** The mean per-case barrier range across the `8` draws is `0.2065`
against the declared `0.10` floor, but that mean is carried by one case (`1.289`) and two more
(`0.333`, `0.214`): the **median** range is `0.049` and the remaining eight cases sit between `0.016`
and `0.153`. Averaging still does not lower the barrier even where the draws disagree - the one large
case moves `5.48 -> 5.51`, i.e. *up*.

The reason is visible in the estimator's own noise floor: the residual at the truth on the aliased
client varies by a **coefficient of variation of `0.31%`-`2.31%`** across draws (mean `0.88%`),
*smaller* than on the solved clients (`1.72%` custom, `3.46%` mobile). The aliased client is rendered
with a flat, opaque, deterministic skin whose only stochastic element inside the board is a `7%`-alpha
grain, so independent draws of the same state are nearly the same picture there. There is almost
nothing for an ensemble to average away, and `1 - 1/K` of almost nothing is nothing.

### Predictors against the bars

| Predictor | Bar | Measured | Verdict |
|---|---|---|---|
| P0 the single-draw control is exact | line `<= 1e-9`, identity `<= 1e-9`, answers `<= 1e-6` cell | line **`0.0`**, identity **`0.0`**, answers `4.9e-11` cell | **met** |
| P1 the draws move the landscape | aliased mean range `>= 0.10` | `0.2065` (median `0.049`) | **met, thinly** |
| P2 the mean flattens the ridge | `<= 1.05` on `>= 8/12` | `2.2483`, **`0/12`** | **missed** |
| P3 it does not cost the solved clients | `<= K = 1 + 0.02`, no lost minimum | `1.000` at every `K` for both | **met** |

The card's declared reading rule then applies verbatim: P0 exact, P1 met, P2 missed, fall below the
material bar -> `ensemble-inert`, and P1 met makes the explanation
**`draw-noise-is-a-second-order-term`** - the measured statement that the aliased ridge is
state-independent appearance structure rather than draw noise.

### Cost, published separately

`6.655` s mean per case (`6.667` median, `7.061` p95, `7.225` max), `492` matched-objective
evaluations per case (8 single-draw lines, 4 nested-mean lines), phases `3.997` s draws and `2.011` s
ensembles with `0.173` s case build. Job `318.965` s wall and `402,472,960` B peak commit (`384` MiB
against the `1.5` GiB ceiling), `runs/exp014-r2-job.json`, exit `0`. There is no latency bar on this
card: it is a profile instrument and its cost is reported, not judged.

### Provenance

The receipt records a clean tree - head `835b78fbe1302cc1d4d2d0ce00715822868659cb`, `dirty: false`
- the population and its draw indices, the declaration (`K`, the `4,096`-offset draw scan, the base
XOR, the line, the three controls, every bar and tolerance, the stated bounds and the learning-path
check), each case's draw offsets, eight single-draw lines, four nested-mean lines, the spread block,
the truth quad and the committed-answer corner errors, the pooled and per-client summaries, the wall
and commit bound, and the SHA-256 of every source file. `tests/test_exp014_receipt.py` re-derives the
per-client curve from the per-case rows, re-checks the branch row, and asserts the two fidelity
clauses are inside tolerance.

## What this means

1. **The appearance channel cannot explain the aliased ridge.** A lower-variance template estimator,
   which is the only way appearance draws enter the residual, removes `2.0%` of the ridge. The ridge is
   a property of the *state's* rendering - the client's own discrete pattern at the cell scale - and it
   is present identically in every draw.
2. **Every appearance explanation for that client is now excluded by measurement**: the template
   mismatch as a global residual floor (EXP-007), the objective's roughness along the start-to-truth
   path (EXP-008), a displaced objective minimum (EXP-009), and now draw noise (this card). What
   remains is the search and the compute it costs: EXP-012 measured that the sweep which fits `5.0` s
   cannot beat the committed answers, and EXP-013 measured that re-ranking a published candidate set
   cannot either.
3. **The next decision is the owner's, not another instrument's.** The campaign's `5.0` s registration
   budget is a declared bar, and raising it is a threshold change. Two admissible paths remain and both
   are named here rather than started: (a) a pre-registered **larger registration budget** - a
   `three-seed` block on a fresh draw at, say, `20` s per case, which is the only measured quantity
   EXP-012 identified as binding (`2.3` s of a `4.7` s sweep is spent converging and the fine stage
   that would restore the basin does not fit); or (b) the declared **coverage product** of
   [DIRECTION_REVIEW.md](DIRECTION_REVIEW.md) section 5, which abstains where registration cannot be
   established instead of spending more compute on the aliased client.
4. **What the reading does not say.** It is a **translation-only** line at the answer's own rotation
   and scale, so it bounds a basin's centre and not its shape; the mean is the Gaussian-noise optimum
   and not necessarily the L1 optimum; `K <= 8`; and one draw of one population is the whole
   denominator. A flattening would have admitted a search under the ensemble objective - a flat result
   retires that mechanism before any search is built on it, which is what the card was for.

## Defects recorded

- **V-216** (`tooling-harness`): the first launch measured case `01` and then exited `1` formatting
  `draw_spread["barrier_ratio"]["range"]`, which the card permits to be `null` when the answer sits at
  or below the truth. No receipt existed from that launch. Fixed by one `progress_line()` helper that
  renders every card-nullable field, and
  `tests/test_exp014_receipt.py::test_the_progress_line_survives_a_case_with_no_defined_barrier` runs
  it against a case whose barrier, spread and coefficient of variation are all null. No bar,
  predictor, `K`, tolerance, candidate, draw or branch changed; the relaunch ran the declared card from
  the fix commit.

## Suite

The suite on this tree: `2425` tests, `OK`, exit `0`, `308.9` s in the runner (`312.9` s wall including
admission, `739,086,336` B peak commit against the `2 GiB` admission,
`runs/full-suite-r26-job.json`). The `29` estimator, harness and receipt tests that carry this card's
controls, its nullability instrument and its result are part of that count, and the runner's own
child-identity and pressure guards run inside it, so the green run covers the tree that produced the
receipt.

## Reproduction

```
$ .venv/Scripts/python.exe scripts/run_bounded.py --memory-mib 1536 --wall-seconds 1800 \
    --work-items 32 --receipt runs/exp014-r2-job.json -- \
    .venv\Scripts\python.exe scripts/exp014_appearance_ensemble.py \
       --receipt docs/exp014-appearance-ensemble.json --cases 32 \
       --expect-head 835b78fbe1302cc1d4d2d0ce00715822868659cb
```

The preflight that fixed the cost statement is kept with its log and job at
`runs/exp014-preflight.py`, `runs/exp014-preflight.log` and `runs/exp014-preflight-job.json`; it ran
drawn case `01` (`heldout_custom_same`, `6.53` s, `492` evaluations, line deviation `0.0`) and is
disclosed in the card. The failed first launch's log is kept at `runs/exp014-r1.log`.
