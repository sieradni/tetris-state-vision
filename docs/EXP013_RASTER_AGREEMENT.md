# EXP-013 - does two-raster agreement select better quads than one raster's value?

Status: **`control-invalid`, 2026-11-19 - verdict of record from the corrected control.** The receipt
[exp013-raster-agreement.json](exp013-raster-agreement.json) prices the blind control on the rule's own
winner with the committed-answer fallback disabled (V-213); the earlier receipt, whose control inherited
the fallback, is preserved byte for byte at
[exp013-raster-agreement-r1-control-invalid.json](exp013-raster-agreement-r1-control-invalid.json) and is
**superseded**. Card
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

**The card's override fires on a correctly priced control: `control-invalid`.** The blind control now
prices the candidate the blind gate itself chooses, with the committed-answer fallback disabled, and it
lands inside the `0.25`-cell bar on **4 of 32** cases against the pre-registered cleanliness allowance
of **3**. The card says that overrides every reading, so no gate claim is published. The defect that
produced the superseded receipt is gone - the fallback's publication would have counted `5` cases
(V-213) - and the four remaining cases are blind *selections*, not inherited answers: three are the
blind raster ranking the committed answer first on `heldout_mobile_dark`, where that answer is `0.003`,
`0.005` and `0.012` cell out, and one is the blind gate choosing `consensus_answer` at `0.135` cell on
`heldout_custom_same`.

**This is the honest negative.** A constant template can reach the campaign's bar on this population by
re-ranking a candidate set that contains the committed answer, so the instrument's own case count
(`20/32` inside `0.25`) cannot be attributed to the template's information while the control is not
clean. The card's numbers stand as pre-registered; the verdict is the override they name.

| Measurement | `heldout_mobile_dark` | `heldout_custom_same` | `heldout_handheld_1bit` | pooled |
|---|---|---|---|---|
| Cases | 10 | 10 | 12 | 32 |
| Committed answer mean cell error | 0.027 | 0.060 | 1.281 | 0.507 |
| **Gate's accepted answer mean** | **0.027** | **0.049** | **1.276** | **0.502** |
| Accepted p95 / max | 0.081 | 0.199 | 1.633 | 1.567 / 1.709 |
| Accepted cases inside `0.25` | 10/10 | 10/10 | **0/12** | **20/32** |
| Accept-all (fine winner, no gate) | 0.027 | 0.049 | 1.310 | 0.530 (20/32) |
| Soft-only (soft winner published) | 0.027 | 0.049 | 1.276 | 0.479 (20/32) |
| Cases where the rasters disagreed | 0/10 | 0/10 | **8/12** | **8/32** |
| ... and the soft winner was nearer truth | - | - | **4/8** | 4/8 |
| Cases falling back to the committed answer | 0 | 0 | 8 | 8 |
| Mean distance to truth: answer / accepted / accept-all | - | - | - | 0.490 / 0.486 / 0.476 |
| **Blind control (rule's own winner)** | 1.091 (3/10) | 1.696 (1/10) | 1.437 (0/12) | **1.410 (4/32)** |
| Permuted-template control (gate's publication) | - | - | - | 0.517 (20/32) |
| ... the same control priced on its winner | - | - | - | 0.530 (20/32) |

### Predictors against the bars

| Predictor | Bar | Measured | Verdict |
|---|---|---|---|
| P0 candidate set cannot reach the bar | accepted mean > 0.25 | **0.502** | **met** |
| P1 the rasters disagree | ≥ 8/32 | **8/32** (all 8 on the aliased client) | **met** |
| P2 the soft winner is nearer the truth | ≥ 2/3 of disagreements | **4/8 = 50%** | **missed** |
| P3 the gate costs nothing | ≤ baseline + 0.02 pooled, ≤ 1.28 aliased | **0.502 ≤ 0.527**, **1.276 ≤ 1.28** | **met** |
| P4 accept-all fails the bar | accept-all mean > 0.25 | **0.530** | **met** |
| P5 the baseline is faithful | ≤ 1e-6 cell, means exact | **4.9e-11**, `1.281 / 0.060 / 0.027` exact | **met** |

- **The control is now the price of the rule's choice.** Instrument and receipt both enforce it: the
  gate's fallback never reaches a control's price, every case records `fallback: false`,
  `fallback_disabled: true`, the winner's index and quad, and whether that winner is the committed
  answer (`3` of `32`), while the fallback's own publication is recorded separately for disclosure
  (`5/32` inside the bar - the superseded reading, one case more than the corrected one).
- **The gate changes almost nothing, and the reason is the candidate set.** The terminal raster already
  prefers the committed answer over every published landing in **27/32** cases, so the gate's answer
  equals the committed answer in **30/32** and the accepted mean moves `0.005` cell from the baseline.
  The pooled p95 (`1.567` against `1.576`) and the inside-`0.25` count (`20` against `19`) move by one
  case.
- **Where the rasters do disagree, they point neither way.** All eight disagreements are on the aliased
  client; the soft raster's winner is nearer the truth in four and farther in four - exactly the
  coin-flip P2 excludes, and neither the pre-declared `inverts` clause (fewer than half) nor
  `supported` (two thirds). The mechanism label is therefore **`raster-agreement-ambiguous`**, added
  post-hoc as a clarification (V-214): the receipt records it under `post_hoc` with `applies: true`,
  and the **reading** - the verdict - is still the card's own row.
- **The permuted control reproduces the gate.** With a template rolled by a third on each axis the
  gate agrees with the fine winner in only `5/32` cases and publishes answers averaging `0.517` with
  `20/32` inside the bar, against the real gate's `0.502` and `20/32`. The receipt prices that control
  on its winner, which by construction equals accept-all (`0.530`, `20/32`) - recorded as **V-215**;
  both forms land the same bar count, so the verdict's permuted check is invariant, and the substantive
  conclusion stands: a geometry-broken soft raster does not change the bar count.
- **Cost, separately:** `0.718` s mean latency (`0.714` median, `0.799` p95, `0.858` max) against
  `5.0` s, `35` matched-objective evaluations per case, `7` candidate quads per case, phases `0.188` s
  scoring and `0.318` s controls, job `142.7` s wall and `382,353,408` B peak commit against the
  `1.5` GiB ceiling. Cost never bound; this is the cheapest instrument of the campaign.
- **Provenance:** the receipt records the clean tree it came from - head
  `03908c1e301e19a2bca7bb35079fe8b88b7a7624`, `dirty: false` - the pre-registration it amends
  (`4b777d9`, an ancestor of that head, checked in the contract), the amendment text, and the SHA-256
  of every source file. The harness refuses to start under any head but the one passed as
  `--expect-head`, so V-212's orphan class cannot publish here.

## Suite

The suite on this tree: `2396` tests, `OK`, exit `0`, `317.5` s under `scripts/run_bounded.py`
(`runs/full-suite-r25-job.json`, `327.4` s wall including admission, `748,810,240` B peak commit,
`runs/full-suite-r25.status` = `0`). The 44 instrument, harness and receipt tests that carry the
control fix and the corrected verdict are part of that count, and the runner's own child-identity
and pressure guards run inside it, so the green run covers the tree that produced the receipt.

## What this means

1. **No gate claim is publishable, and the reason is now the instrument's own control.** With the
   fallback defect removed, a constant template still reaches the campaign's bar on 4 of 32 cases, so
   the instrument's `20/32` cannot be separated from a template that only re-ranks a set containing the
   answers. That is a bound on the control's design for this kind of rule, not a metric accident.
2. **Two-raster agreement still shows no evidence of being selection information.** The fine raster
   already prefers the committed answers over every published landing, the gate's answer changes in
   `2/32` cases, and where the rasters disagree they split four-four. A permuted raster reproduces the
   gate's bar count. Nothing here supports folding the gate into the registration path.
3. **The candidate set is the ceiling.** Every landing is `0.3`-`0.8` cell coarser than the answer, so
   P0 - written before the run - was right that no re-ranking of *this* set approaches the bar.
4. **What the reading does not say.** Translation-only scope does **not** apply: the published quads
   carry all five family parameters, so this is not a translation reading. EXP-011's `1.20`-cell 1-D
   line proxy for the ridge is **not** used as a selection signal anywhere in this instrument and
   stands as a bound on EXP-010/EXP-011 only. The `0.25`-cell agreement threshold is a declared proxy
   for "the same geometry", the soft level is one declared softening rather than a sweep, and the draw
   is one.

## Defects recorded

- **V-213** (`pre-registration-metric`): the blind and permuted controls ran the declared gate *with*
  the committed-answer fallback, so on every disagreement they priced the baseline instead of the rule
  and `control-invalid` fired for a reason unrelated to the claim. Fixed by `gate_winner()` and
  `acceptance(..., fallback=False)`; proven by two instrument tests and re-derived per case by the
  contract, which also checks that the accepted answers are bit-identical to the superseded receipt.
- **V-214** (`pre-registration-metric`): the explanation taxonomy had no label for "exercised and
  pointing neither way", so a coin flip was reported as `not-exercised`. Fixed by the post-hoc
  `raster-agreement-ambiguous` label, recorded in the receipt under `post_hoc`.
- **V-215** (`pre-registration-metric`): pricing the *permuted* control on its winner makes it
  identical to accept-all by construction, because a gate whose fallback is disabled always publishes
  its fine winner. The declared permuted comparison is the gate's own publication, which the contract
  recomputes from the receipt's scores and quads (`0.517`, `20/32`); both forms land the same bar count,
  so the verdict is unaffected, and the narrative reports both numbers.

## Reproduction

```
$ .venv/Scripts/python.exe scripts/run_bounded.py --memory-mib 1536 --wall-seconds 1200 \
    --work-items 32 --receipt runs/exp013-r2-job.json -- bash -c \
    '.venv/Scripts/python.exe scripts/exp013_raster_agreement.py \
       --receipt docs/exp013-raster-agreement.json --cases 32 \
       --expect-head 03908c1e301e19a2bca7bb35079fe8b88b7a7624'
```

The receipt carries the tree (head, dirty flag, expected head), the amendment and the pre-registration
it amends, the population and draw indices, both source receipts, the declaration (both softenings, the
agreement threshold, the candidate order, the rule, the three controls and their pricing, the bars, the
tolerance, the predictors and the stated bounds), each case's committed-answer corners and their
deviation from EXP-008, the truth quad, every candidate quad with its fine, soft and permuted scores,
the gate decision with both winners and their distances, the accepted, accept-all, soft-only, shuffled
and blind prices, both controls' own-winner indices, the distances, evaluation counts and phase
latencies, the pooled and per-client summaries, the wall and commit bound, and the SHA-256 of every
source that produced them. `tests/test_exp013_receipt.py` re-derives every published number, every gate
decision and both controls from the per-case rows and quads, re-decides all six predictors and the
branch row, and pins the superseded receipt's bytes.
