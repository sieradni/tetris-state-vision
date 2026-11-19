# EXP-012 - can a search pick the truth-side basin by consensus instead of by value?

Status: **`search-consensus-stalls`, explanation `selection-rule-not-exercised`, 2026-11-19.**
Receipt [exp012-basin-consensus.json](exp012-basin-consensus.json), card
[EXPERIMENT_CARDS.md](EXPERIMENT_CARDS.md#exp-012---can-a-search-pick-the-truth-side-basin-by-consensus-instead-of-by-value),
instrument `src/tetris_vision/basin_consensus.py`, harness `scripts/exp012_basin_consensus.py`,
contracts `tests/test_basin_consensus.py` and `tests/test_exp012_receipt.py`.

## The question

EXP-011 closed the escape budget (its wide ring scored `0.580` against `0.507` for doing nothing and
was worse on all three clients), and its card's `stalls` branch names the next instrument: a
**multi-start or coarse global sweep over the geometry family**. EXP-011's post-hoc reading is the
design input - on `9/12` aliased cases the sweep's own objective fell while only `2/12` moved nearer
the truth - so the search needs a **decision rule that is not the objective value**. This card
pre-registered one: five declared starts (the committed answer's centre plus `+/-2.0` cell on each
axis, straddling the measured `1.20`-cell ridge), EXP-006's family, loss, optimizer and box unchanged,
and a choice made by the **largest geometric cluster** with the lowest residual, with the same sweep's
lowest-residual landing kept as a paired candidate at identical precision. Four predictors were fixed
before the run: P0 that the budgeted sweep misses the `0.25` bar, P1 that the rule differs from the
value rule in at least `6/12` aliased cases and is nearer the truth in two thirds of those, P2 that the
consensus answer is not worse than the committed `1.281` on that client, P3 that the baseline is
faithful.

## Result

| Measurement | `heldout_mobile_dark` | `heldout_custom_same` | `heldout_handheld_1bit` | pooled |
|---|---|---|---|---|
| Cases | 10 | 10 | 12 | 32 |
| Committed answer mean cell error | 0.027 | 0.060 | 1.281 | 0.507 |
| **Consensus answer mean** | **0.110** | **0.139** | **1.460** | **0.625** |
| Consensus p95 | 0.456 | 0.276 | 2.500 | 2.248 |
| Consensus cases inside `0.25` | 9/10 | 10/10 | **0/12** | **19/32** |
| Committed cases inside `0.25` | - | - | - | 19/32 |
| Lowest-residual landing mean (no polish) | 0.708 | 0.899 | 1.688 | 1.135 |
| Lowest-residual landing cases inside `0.25` | 0 | 0 | 0 | 0/32 |
| Consensus landing mean (same precision) | 0.622 | 0.549 | 1.500 | 0.929 |
| Cases where the two rules disagreed | 2/10 | 4/10 | **5/12** | 11/32 |
| ... and the consensus landing was nearer truth | 0/2 | 4/4 | **1/5** | 5/11 |
| Mean centre distance to truth: answer / consensus / value landing | - | - | - | **0.490 / 0.525 / 0.838** |
| Blind-control answer mean cell error | - | - | - | 3.872 (0/32 inside `0.25`) |

The per-client distances are in the receipt (`per_client[*].answer_distance_cells_mean` and the
consensus/value means); corner errors are the campaign's unit and are what the table compares.

- **The card does not pass: `search-consensus-stalls`.** The consensus answer's pooled mean is
  **`0.625`** cell against the `0.25` bar - *worse than the committed answers' `0.507`* - with p95
  **`2.248`** against `0.40`, **`19/32`** cases inside `0.25` against the required `29`, `9/32` inside
  `0.10` and max `2.625`. Every one of those is a miss, and the blind control is clean (`0/32`,
  `3.872` cells), so the sweep is looking at the board and still landing badly.
- **P0 is met exactly as predicted.** The card said before the run that a sweep sized to fit `5.0` s
  would miss the bar, because EXP-006's *full* search costs `5.201` s for `0.735` pooled. It does:
  `0.625` pooled, and worse than doing nothing on **all three clients** (`0.027` -> `0.110`,
  `0.060` -> `0.139`, `1.281` -> `1.460`). A coarse-start pyramid cannot climb back into the narrow
  fine basin the committed answers already sit in; that risk was declared in the card's limits and is
  now measured.
- **P1 is missed, by one case on the gate and clearly on the direction.** On the aliased client the
  rules disagreed in **`5/12`** cases against a predicted `6`, and among those the consensus landing
  was nearer the truth in **`1/5`** against the required two thirds. The pre-declared `inverts`
  reading therefore does **not** fire either (it needs six differing cases), so the honest label is
  the declared one - the rule was not exercised at the rate the card bet on, and where it fired on
  this client it usually pointed the wrong way.
- **P2 is missed.** The consensus answer is `1.460` on the aliased client against the committed
  `1.281`: the search makes the failing client worse rather than better.
- **P3 is met: the baseline is faithful.** All `32` re-derived answers match EXP-008's published
  per-case corners to **`4.9e-11`** cell and its per-client means exactly (`1.281` / `0.060` /
  `0.027`), so this is a statement about the search and not about a drifted baseline.
- **The rule does beat the value rule at equal precision, pooled - and that is not enough.** Pricing
  both landings (neither polished) gives consensus `0.929` against value `1.135` pooled, and the rule
  chooses a *higher* residual on average (`0.0766` against `0.0737`) while landing nearer: it really
  does refuse the lowest objective. But it wins in only `10/32` cases, and on the aliased client the
  five disagreements went `1/5` towards the truth. That reversal is the second finding: at this
  budget the popular basin on the aliased client is not reliably the truth side.
- **Cost, separately:** latency mean **`4.716`** s (median `4.672`, p95 `4.921`, **max `7.221`**)
  against the `5.0` s bar, `762` residual evaluations per case, phases `2.306` s sweep and `2.194` s
  control, job `258.9` s wall and `448,593,920` B peak commit. The mean stays inside the bar; the
  per-case maximum does not, and that is reported rather than averaged away. This is the most
  expensive instrument the campaign has run inside the bar (`1.95` s for EXP-010, `1.78` s for
  EXP-011, `5.20` s for EXP-006).

## What this means

1. **A sweep that fits the cost ceiling is not a search that can beat the committed answers.** The
   card's own P0 said so before the run and the receipt confirms it on every client. The search-side
   branch both escape cards named is therefore *closed at this budget*: the fine basin is narrow, the
   coarse stage that finds basins is what leaves it, and the fine stage that would restore it costs
   more than the whole budget.
2. **Basin popularity is a real but small effect, and it inverts on the client that matters.** Pooled
   it beats the value rule by `18%` at equal precision with a *higher* objective - exactly the
   behaviour EXP-011's post-hoc observation asked for - but it goes `1/5` on the aliased client, so
   volume alone will not carry the aliased client across.
3. **The next instrument must add information, not starts.** The declared `not-exercised` branch says
   this, and the numbers give it content: the sweep already spends `2.3` s converging, the clusters
   are small (support mean `2.625` of `5`, `3.28` clusters per case, `5/32` single-cluster cases), and
   paying for more starts buys a better popularity estimate of basins that are the wrong basin on the
   failing client. The cheap decisive test is whether the wrong-geometry basins are separable by
   **agreement between two rasterisations of the same capture** rather than by value: the receipt
   already publishes the candidate quads (`sweep.landings[].quad_px`, `sweep.consensus.*`,
   `sweep.value.*`), so that test can be profile-only over these published quads at EXP-010/011 cost
   (about `2` s per case) with no new search.
4. **What the reading does not say.** Five starts is a coverage bound, not a grid; `0.5` cell is a
   proxy for "the same basin"; the paired comparison is at landing precision rather than at bar
   quality; and this is one draw, one rule and one budget. A miss bounds this rule at this cost, not
   the space of selection rules.

## Defects fixed in this pass

- **V-212** - stopping the first launch's supervisor did not stop its python child, which then wrote
  the declared receipt from the **pre-amendment** harness (the receipt's own `sources` hash was
  `63d57ad4...` against the tree's `3c233923...`). The receipt was withdrawn before publication,
  preserved as `runs/exp012-orphan-receipt.json`, and the run relaunched; the clean receipt's `32`
  cases are identical to the orphan's on every published reading, so the additive change moved no
  number. The harness hash and the contract are what caught it.
- The contract also caught two of its own assertions being wrong (a tautological distance check and a
  pass-band test that expected `stalls` where the declared order gives `crosses-short`); both were
  repaired before the receipt was accepted.

## Reproduction

```
$ .venv/Scripts/python.exe scripts/run_bounded.py --memory-mib 1536 --wall-seconds 1200 \
    --work-items 32 --receipt runs/exp012-r1-job.json -- bash -c \
    '.venv/Scripts/python.exe scripts/exp012_basin_consensus.py \
       --receipt docs/exp012-basin-consensus.json --cases 32'
```

The suite on this tree: `2352` tests, `OK`, exit `0`, `304.0` s under `scripts/run_bounded.py`
(`runs/full-suite-r23-job.json`, `807,919,616` B peak commit); the two EXP-012 contracts are
`tests/test_basin_consensus.py` (`15` tests) and `tests/test_exp012_receipt.py` (`16` tests), all green.

Declared run `runs/exp012-r1-job.json`: `passed`, exit `0`, `265.6` s, `448,593,920` B peak against the
`1.5 GiB` ceiling - the receipt's harness hash matches the tree (`3c233923...`).

The receipt carries the population and draw indices, the committed answers' source, the declaration
(five starts, the sweep and polish schedules, the `0.5`-cell clustering, the selection rule, the paired
answer, the box, the blind control, the bars, the fidelity tolerance and all four predictors), each
case's committed-answer corner errors, its deviation from EXP-008, the truth quad, the answer's quad,
every start's landing with its cluster and support, both candidates at landing and polish precision,
the rescued/per-rule prices, the distances, the control's sweep and price, the evaluation counts and
phase latencies, the pooled and per-client summaries, the wall and commit bound, and the SHA-256 of
every source that produced them. `tests/test_exp012_receipt.py` re-derives every published summary
number and every distance from the per-case rows and quads, re-decides all four predictors, the branch
order and the verdict, and checks the committed answers are EXP-008's.
