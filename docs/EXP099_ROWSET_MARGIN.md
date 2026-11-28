# EXP-099 — the whole alphabet is reachable, and the confidence decision collapses among its near-copies

**Verdict `margin-refused`, control reproduced exactly.** Reading all `1536` rows of EXP-096's largest
alphabet - identity plus every training target - and choosing by the reader's own mean `|logit|` read
**`3` of `446`** exact boards, `-31` against the stage's `34`,
at `7.635197` cells against the stage's
`1.954009`. The granted lattice still reads
`301`. The near population gives `2` and the far one
`1`.

The bars were fixed before the run from committed numbers only: EXP-096's truth-chosen `195`
for this alphabet gives `161` boards of headroom over the stage; a carry needed
`115` (`34 + ceil(0.5 * 161)`), the oracle territory `155`
(`34 + ceil(0.75 * 161)`), and the partial floor `70` - one above EXP-098's
measured `69`-board ceiling, so the wider alphabet had to add reach. The run
missed the oracle territory, failed the carry conditions on
`total`, `near`, `far`, and fell **31 boards below
the stage itself**. The declared prediction (`margin-partial`, `70`-`114`) missed, in the opposite direction: the wider set made the decision worse, not better.

Run at clean head `daef830`; card `EXP-099` at `15530b2`; receipt `runs/exp099-score-r1-job.json`
(`passed`, exit `0`, `3656.302` s against the declared `5,400` s ceiling,
`0.98` GiB peak job commit, `git_dirty: false`); report `runs/exp099/report-r1.json`. No fit. Both
agreements were proven before any board was scored: the vectorised emitter against EXP-094's scalar
reference (`48` pairs, max |difference|
`0.000e+00`) and the cached read-out against the committed
`apply_mlp` (`200` logits, max |difference|
`0.000e+00`).

## 1. The measurement

| arm | exact / `446` | per-cell error | mean displacement (cells) |
|---|---|---|---|
| stage (control) | `34` | `0.126491` | `1.954009` |
| **confidence over `1536` rows** | **`3`** | `0.453363` | `7.635197` |
| nearest row (displacement) | `195` | `0.032388` | `0.364203` |
| granted (control) | `301` | `0.003845` | `0.000000` |

Near/far: `2` and `1` against the stage's
`34` and `0` and the granted lattice's
`156` and `145`. Per client, confidence-chosen exact boards:
`console_tv_v4` `0` of `146`, `mobile_dark_v4` `2` of `150`, `mobile_light_v4` `1` of `150`. Training-mix
diagnostic: confidence `7` of `191`, stage
`4`, granted `139`.

## 2. Reach is now measured, and it is real

Reading all `1536` rows gives this set's ceiling directly: **`283` of `446`**
boards have at least one exact candidate (`256` have two or more) and
`38` of `195` far boards carry one. The nearest-row arm reads `195`,
reproducing EXP-096's committed `195` for this alphabet, and `283` exceeds it
because the nearest row under the displacement metric need not be the exact one - the same effect EXP-098
found at `64` rows, at a larger scale. Coverage was never the question this card had to answer twice; it is
answered: the far population has exact candidates here.

## 3. What the confidence decision does with `1536` candidates

It collapses, and the traffic is not close: the choice is exact on `0.007`
of boards, coincides with the nearest row on `0.002`, and never
chooses the identity row (`0` of `446`), so the `34` boards the stage
already read exactly are not kept. The chosen candidate sits at `7.635197` cells on average, and
`432` of `446` choices (0.969) are more than `2` cells off - it is picking wild
corrections, not losing a near-tie.

The margin statistics say why. The mean margin over the `10255` exact candidate reads is
`11.575224` against `8.773122` over the `674801` wrong ones, so exactness
does raise confidence; but the *maximum* is found in the wrong tail, because a lattice that lands off the
board predicts an almost empty grid with very large negative logits, and `|logit|` cannot tell that certainty
from being right. With eight or `64` candidates every lattice was a plausible correction and the effect was
invisible; with `1536` it dominates. The statistic measures how decisively the reader commits, and a
misspecified lattice commits hardest.

## 4. What this decides

`margin-refused`, on the measured reason above: at this coverage the margin statistic converts
`3` of `283` reachable boards (`0.011`) and loses `31` of the boards the
deterministic stage already read exactly. The frame is not reach-limited at the largest declared alphabet -
`283` boards are reachable and the nearest-row arm reads `195` - so this is a decision
failure with a named mechanism, not an information wall.

**What this refuses.** The `|logit|`-magnitude family as a lattice decision, at every reach the record has
tried (`8`, `64` and `1536` candidates), and with it the reading that a bigger alphabet helps a
confidence rule. **What it does not refuse.** That a decision signal exists: the ceiling is now measured
(`283` boards, `38` far) rather than inherited from an oracle, and a signal that
normalises for what it predicts - occupancy, not only the size of the margin - would be scored against that
number, as a new card. **What is unchanged.** The read is `356`-`380` of `446` at a granted lattice and
`2.6x`-`3.1x` the `0.0871%` support requirement; the certified granted-frame read is `0` of `2,986` cells;
no product frame is admissible; and the `166` real captures (`0/166` admissible) and the product-frame
ruling remain the owner's.

## 5. Execution

One bounded scoring pass at `daef830`, `git_dirty: false`: reader refit `69.285` s,
`446` census and `191` training-mix boards at `1536` rows each -
`685056` and `293376` candidate reads - scored in
`3653.669` s, `0.98` GiB peak job commit, one thread, CPU, no training and no weights.
The card's ceiling was `5,400` s and the run used `3653.669` s, inside it, so no cheaper re-entry was
needed. The pricing probe (`runs/exp099-probe-job.json`) and a three-board smoke
(`runs/exp099-smoke-job.json`, `passed`) preceded it; neither is evidence.
