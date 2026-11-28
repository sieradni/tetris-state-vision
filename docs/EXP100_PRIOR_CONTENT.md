# EXP-100 — the predicted row is refused, and it decides nothing at all

**Verdict `content-refused`, control reproduced exactly, and the arm lands `34` boards *below* the stage.**
Choosing among all `1536` rows of EXP-096's alphabet by the content of each candidate's predicted
occupancy - its mean absolute distance from a `192`-board training-split per-cell prior, with
no `|logit|` magnitude anywhere in the decision - read **`0` of `446`** exact boards at
`24.333734` cells, against the stage's `34` at `1.954009` and the granted lattice's
`301` at `0.000000`. Its per-cell error, `0.176637`, is *higher* than the stage's
`0.126491`, and it reads `0` near and `0` far against
a reach of `283` boards and `38` far with an exact row.

The bars were fixed before the run from committed numbers only: EXP-096's truth-chosen
`195` gives `161` boards of headroom over the stage, so a carry needed
`115` (`34 + ceil(0.5 * 161)`), the oracle territory `155`
(`34 + ceil(0.75 * 161)`), the partial floor `70` - one above EXP-098's measured
`69`-board ceiling - and `34` near with `10` far. The run missed the oracle
territory and failed the carry conditions on
`total`, `near`, `far`. The declared prediction
(`content-refused`, `E <= 69`) held, and the direction was stronger than
predicted: the statistic did not merely fail to lift the stage, it demolished it.

Run at clean head `0f494f1`; card `EXP-100` at `2226f01`, carrying two pre-run corrections that are recorded in
it; receipt `runs/exp100-score-r1-job.json` (`passed`, exit `0`, `3516.146` s against
the declared `5,400` s ceiling, `0.99` GiB peak job commit, `git_dirty: false`); report
`runs/exp100/report-r1.json`. No fit. Three checks were proven before any board was scored: the vectorised
emitter against EXP-094's scalar reference (`48` pairs, max |difference|
`0.000e+00`), the cached read-out against the committed
`apply_mlp` (`200` logits, max |difference|
`0.000e+00`), and the prior itself (`200` values,
range `[0.000000, 0.822917]`, mean `0.146823`).

## 1. The measurement

| arm | exact / `446` | per-cell error | mean displacement (cells) |
|---|---|---|---|
| stage (control) | `34` | `0.126491` | `1.954009` |
| **content decision over `1536` rows** | **`0`** | `0.176637` | `24.333734` |
| nearest row (displacement) | `195` | `0.032388` | `0.364203` |
| granted (control) | `301` | `0.003845` | `0.000000` |

Near/far: content `0` and `0` against the stage's
`34` and `0` and the granted lattice's
`156` and `145`. Per client, content-chosen exact boards:
`console_tv_v4` `0` of `146`, `mobile_dark_v4` `0` of `150`, `mobile_light_v4` `0` of `150`. Training-mix
diagnostic: content `20` of `191`, stage `4`, granted `139` - the
only slice where the content arm beats the stage, and still far below the nearest-row arm's `195`.

## 2. Reach, unchanged and re-measured

Reading all `1536` rows gives this set's ceiling on this run again: **`283` of
`446`** boards have an exact candidate (`256` have two
or more) and `38` of `195` far boards carry one, with the nearest-row arm at
`195` at `0.364203` cells. The reach EXP-099 measured is exactly present - `283`, `38`,
`195` - and the content decision converts `0.000` of it.

## 3. What the content signal actually does

The statistic is not tie-dominated and it is not noise: `1.738` candidates tie at the best mismatch
on an average board (maximum `157`), and the decision visits `136` distinct rows, its most
frequent `75` times. It fails for a mechanical reason visible in its own numbers.

A prediction thresholded at logit `0` is binary, and a prior is a frequency. The binary vector that minimises
the mean absolute distance to a prior with mean `0.146823` is the prior's binarisation at `0.5`, whose
fill is `0.069821` - and that is exactly the fill the decision converges on. **The criterion therefore
asks which candidate's prediction looks like "occupied only where most training boards were occupied", and it
selects predictions emptier than any real board by construction:** `0.069821` against the boards' own
`0.207960`. The chosen lattice is consequently `24.333734` cells off on average - past the
whole board - and reads `0` of `446`.

That is the same failure as EXP-099's, arrived at from the opposite direction. The margin reward grew with an
emptier prediction's confidence; the content reward *is* the emptier prediction. Neither statistic contains
any term that compares a candidate with the truth of the board it is scoring: both are functions of the
candidate's own output, and a function of a candidate's own output cannot select a lattice unless the output
varies validly across candidates - which at `1536` near-duplicate rows it does not.

## 4. What this decides

`content-refused`: `0` of `446`, `34` boards below the stage, `0` far,
against a reach of `283` boards and the `70`, `115`, `155` bars.
This closes, on the strongest form available, the whole class of decisions that rank candidate lattices by a
function of their own predicted outputs: the magnitude (EXP-097, EXP-098, EXP-099) and the content against a
population prior (this record). Six arms across four alphabets and two statistics all sit at or below the
stage's `34`, while the set itself carries `283` exact boards and the nearest-row arm reads
`195` - so the information is in the set and the *ranking by output* is what destroys it.

**What remains open, and what it now has to be.** A decision has to introduce evidence the candidate's own
output does not contain: either expensively, per candidate, by re-reading the pixels at that candidate's own
cells and comparing the prediction with what they show - the one content form EXP-039's refusal of
per-board prediction-against-prediction does not cover, needing its own card - or cheaply, by not ranking at
all. **What is unchanged.** The read at a granted lattice, the certified `0` of `2,986` granted-frame read, and
the `166` captures (`0/166` admissible) with the product-frame ruling are all untouched by this pass and
remain as recorded.

## 5. Execution

One bounded scoring pass at `0f494f1`, `git_dirty: false`: reader refit `69.313` s,
`446` census and `191` training-mix boards at `1536` rows each - `685056`
and `293376` candidate reads - scored in `3513.458` s, `0.99` GiB peak job
commit, one thread, CPU, no training and no weights. The declared ceiling was `5,400` s and the run used
`3513.458` s. A three-board smoke (`runs/exp100-smoke-r2-job.json`, `passed`) exercised the same code first;
its earlier attempt (`runs/exp100-smoke-job.json`, `failed` on the prior's range assertion) is retained, and
neither smoke is evidence.

### One pre-registered clause was not met inside the scored run

The card required the vectorised `class_displacements` to agree with EXP-094's scalar `displacement` on at
least `400` sampled pairs. The scoring pass exercised `48`
of them - max |difference| `0.000e+00` - so the clause was not
satisfied there, and this is reported rather than smoothed over. It was then proven separately at
`400` pairs on the same cached population and alphabet, max |difference|
`0.000e+00`, in `runs/exp100-check-r3-job.json` (`passed`, exit `0`,
`git_dirty: false`, report `runs/exp100/check-r3.json`, `0.038` s). Its two earlier attempts (`runs/exp100-check-job.json`, `runs/exp100-check-r2-job.json`) are retained and are not evidence: both were dirty trees - the first with the script untracked, the second with this record's own uncommitted draft - and both agreed at `400` pairs and `0.0` as well.

No scored number depends on that clause: the census builds every candidate with `class_lattice` and measures
every displacement with EXP-094's scalar `displacement`, so the vectorised form is only cross-checked and is
never used to score a board. The read-out and prior clauses were both satisfied inside the scored run
(`0.0` and a `[0, 1)` range at mean `0.146823`).
