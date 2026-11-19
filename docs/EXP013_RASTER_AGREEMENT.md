# EXP-013 - does two-raster agreement select better quads than one raster's value?

Status: **`control-invalid`, 2026-11-19** - the card's declared override fired, so no gate claim is
published; the diagnostics are reported below and labelled as such. Receipt
[exp013-raster-agreement.json](exp013-raster-agreement.json), card
[EXPERIMENT_CARDS.md](EXPERIMENT_CARDS.md#exp-013---does-two-raster-agreement-select-better-quads-than-one-rasters-value),
instrument `src/tetris_vision/raster_agreement.py`, harness `scripts/exp013_raster_agreement.py`,
contracts `tests/test_raster_agreement.py` and `tests/test_exp013_receipt.py`.

## The question

EXP-012 closed the search side at the `5.0` s ceiling (`0.625` pooled against `0.507` for doing
nothing) and its `stalls` branch says the next instrument must change the **information a selection
rule sees**. This card holds the candidate set fixed - the quads EXP-012's receipt already publishes
per case - and scores each quad under the terminal matched objective (`0.125` cell) and a declared
**soft** raster (`0.75` cell, wider than one canonical cell so a one-cell aliasing pattern cannot
decide the ranking). The rule: publish the fine winner only when the soft raster picks the same
geometry within `0.25` cell, otherwise fall back to the committed answer. Six predictors were fixed
before the run: the candidate set cannot reach the bar (P0), the rasters disagree on at least `8` of
`32` cases (P1), the soft winner is nearer the truth in two thirds of those (P2), the gate costs
nothing against the committed answers (P3), accept-all fails the bar (P4), and the baseline is
faithful (P5).

## Result

**The card's override fires: `control-invalid`.** The blind control - the same gate with a constant
raster at both levels - lands inside `0.25` cell on **5 of 32** cases against the declared bar of `3`,
and the card says that overrides every reading. The reason is a defect in how the card defined the
control, not a failure of the instrument to look at the image: the blind gate's *accepted* answer is
the fallback (the committed answer) whenever the blind rasters disagree, so the control measured the
baseline instead of the instrument. Recomputed from the receipt's own quads, the blind gate's **fine
winner** is `1.410` cell on average with **4/32** inside `0.25` - still above the bar, and the fallback
carries it to 5. This is logged as **V-213** and the next card's control is defined on the gate's
winner with the fallback disabled.

| Measurement | `heldout_mobile_dark` | `heldout_custom_same` | `heldout_handheld_1bit` | pooled |
|---|---|---|---|---|
| Cases | 10 | 10 | 12 | 32 |
| Committed answer mean cell error | 0.027 | 0.060 | 1.281 | 0.507 |
| **Gate's accepted answer mean** | **0.027** | **0.049** | **1.276** | **0.502** |
| Accepted p95 | 0.081 | 0.199 | 1.633 | 1.567 |
| Accepted cases inside `0.25` | 10/10 | 10/10 | **0/12** | **20/32** |
| Accept-all (fine winner, no gate) | 0.027 | 0.049 | 1.310 | 0.530 |
| Soft-only (soft winner published) | 0.027 | 0.049 | 1.276 | 0.479 |
| Cases where the rasters disagreed | 0/10 | 0/10 | **8/12** | **8/32** |
| ... and the soft winner was nearer truth | - | - | **4/8** | 4/8 |
| Cases falling back to the committed answer | 0 | 0 | 8 | 8 |
| Mean distance to truth: answer / accepted | - | - | - | 0.490 / 0.486 |
| Blind control (gate's accepted answer) | - | - | - | 1.316 (5/32 inside `0.25`) |
| Permuted-raster control (accepted) | - | - | - | 0.517 (20/32 inside `0.25`) |

### Predictors against the bars

| Predictor | Bar | Measured | Verdict |
|---|---|---|---|
| P0 candidate set cannot reach the bar | accepted mean > 0.25 | **0.502** | **met** |
| P1 the rasters disagree | ≥ 8/32 | **8/32** (all 8 on the aliased client) | **met** |
| P2 the soft winner is nearer the truth | ≥ 2/3 of disagreements | **4/8 = 50%** | **missed** |
| P3 the gate costs nothing | ≤ baseline + 0.02 pooled, ≤ 1.28 aliased | **0.502 ≤ 0.527**, **1.276 ≤ 1.28** | **met** |
| P4 accept-all fails the bar | accept-all mean > 0.25 | **0.530** | **met** |
| P5 the baseline is faithful | ≤ 1e-6 cell, means exact | **4.9e-11**, `1.281 / 0.060 / 0.027` exact | **met** |

- **The gate changes almost nothing.** The terminal raster already prefers the committed answer over
  every published landing in **27/32** cases, the gate's answer equals the committed answer in
  **30/32**, and the accepted mean is `0.502` against the baseline's `0.507` - a `0.005` cell
  difference, far from the `0.25` bar and inside P3's tolerance by design. The pooled p95 (`1.567`
  against `1.576`) and the inside-`0.25` count (`20` against `19`) move by one case.
- **Where the rasters do disagree, they point neither way.** All eight disagreements are on the
  aliased client; the soft raster's winner is nearer the truth in four and farther in four, exactly
  the coin-flip P2 was written to exclude. P1 is met only in the degenerate sense that the count
  reached the bar, and the pre-declared `inverts` reading does not fire because half is not "fewer
  than half" - so the card's taxonomy reports `not-exercised` for a rule that did fire, which is its
  own defect (**V-214**: there is no label for "exercised, pointing neither way").
- **The permuted control is indistinguishable from the real one.** The same gate with a template
  rolled by a third on each axis accepts answers averaging `0.517` with `20/32` inside the bar,
  against the real gate's `0.502` and `20/32`. A control that breaks geometry correspondence and
  changes nothing is direct evidence that the soft raster is not contributing information here.
- **Cost, separately:** `0.665` s mean latency (`0.698` median, `0.796` p95, `0.833` max) against
  `5.0` s, `35` matched-objective evaluations per case, `7` candidate quads per case, phases `0.171` s
  scoring and `0.294` s controls, job `118.8` s wall and `381,927,424` B peak commit. The instrument
  is `7x` cheaper than EXP-012 and `3x` cheaper than EXP-010; cost never bound.
- **Provenance:** the receipt records the tree it was produced from - head
  `4b777d95afc03d93d4bb9e19ad72c7aad4503621`, the pre-registration commit, `dirty: false` - and the
  SHA-256 of every source file, which the contract checks against this tree. The declared run refused
  to start under any other head, so V-212's orphan class cannot publish here.

## Suite

The suite on this tree: `2384` tests, `OK`, exit `0`, `306.2` s under `scripts/run_bounded.py`
(`runs/full-suite-r24-job.json`, `315.3` s wall including admission, `696,168,448` B peak commit,
status written to `runs/full-suite-r24.status` as `0`). The run's own harness tests are part of the
count, so the child-identity and pressure guards that verified every process tree dead are
exercised on the same tree that produced the receipt.

## What this means

1. **Two-raster agreement is not selection information at this candidate set.** The fine raster
   already prefers the committed answers over every published landing, so the gate has almost nothing
   to decide; where it does decide, the soft raster is right half the time; and a permuted raster
   reproduces the result. The EXP-012 branch that named this instrument is closed by measurement.
2. **The candidate set, not the information, is what this card could reach.** Since the fine raster
   ranks the committed answer first in 27/32 cases and every landing is `0.3`-`0.8` cell coarser, no
   re-ranking of *this* set can approach the bar - P0 said so before the run. If agreement is to be
   tested again it must be tested on candidates that are fine enough to be at the bar, which is
   exactly what the `5.0` s ceiling denies.
3. **The control defect is the real defect of this pass.** A gate with a fallback makes any
   blind control inherit the baseline, so `control-invalid` fired for a reason that says nothing about
   the instrument. That is a metric defect, not a result, and it is recorded as such rather than
   reinterpreted after the fact.
4. **What the reading does not say.** The candidate set is fixed and coarse; the agreement threshold
   `0.25` cell is a declared proxy for "the same geometry"; the soft level is one declared softening,
   not a sweep; and the draw is one. A miss bounds this rule at this candidate set, not the space of
   selection rules.

## Defects recorded

- **V-213** (`pre-registration-metric`): the blind control's acceptance included the gate's fallback,
  so it priced the committed answers rather than the instrument, and `control-invalid` fired for a
  reason unrelated to the claim. Prevention: a control scores the rule's own *winner* with the
  fallback disabled, and the card states that before the run.
- **V-214** (`pre-registration-metric`): the explanation taxonomy had no label for "the information
  exists but points neither way", so an exercised rule is reported as `not-exercised`. Prevention: a
  five-label taxonomy with `raster-agreement-ambiguous`.
- The contract caught three of its own assertions while being written (a source-hash probe that did
  not search `docs/`, a maximum the summary does not publish, and a control check that compared a
  value with itself); all were repaired before the receipt was accepted.

## Reproduction

```
$ .venv/Scripts/python.exe scripts/run_bounded.py --memory-mib 1536 --wall-seconds 1200 \
    --work-items 32 --receipt runs/exp013-r1-job.json -- bash -c \
    '.venv/Scripts/python.exe scripts/exp013_raster_agreement.py \
       --receipt docs/exp013-raster-agreement.json --cases 32 \
       --expect-head 4b777d95afc03d93d4bb9e19ad72c7aad4503621'
```

The receipt carries the tree (head, dirty flag, expected head), the population and draw indices, both
source receipts, the declaration (both softenings, the agreement threshold, the candidate order, the
rule, the three controls, the bars, the tolerance and the predictors), each case's committed-answer
corners and their deviation from EXP-008, the truth quad, every candidate quad with its fine, soft and
permuted scores, the gate decision with both winners and their distances, the accepted, accept-all,
soft-only, shuffled and blind prices, the distances, the evaluation counts and phase latencies, the
pooled and per-client summaries, the wall and commit bound, and the SHA-256 of every source that
produced them. `tests/test_exp013_receipt.py` re-derives every published number and every gate
decision from the per-case rows and quads, re-decides all six predictors, the branch order and the
verdict, and checks both source receipts.
