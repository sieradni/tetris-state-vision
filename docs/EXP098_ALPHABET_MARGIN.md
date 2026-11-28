# EXP-098 — the whole alphabet offers the confidence decision no board the eight already reached

**Verdict `margin-refused`, control reproduced exactly.** Choosing among all `64` classes of EXP-096's
alphabet by the reader's own mean `|logit|` read **`55` of `446`** exact boards at
`2.313404` cells, against the stage's `34`
at `1.954009` and the granted lattice's
`301` at `0.000000`. That is `+21` over the stage and
no change against EXP-097's eight-candidate arm (`55`), with
`55` of `251` near and `0` of
`195` far.

The bars were fixed before the run from committed numbers only: a carry needed `61` exact
boards (the stage's `34` plus three quarters of the `35`-board headroom the
committed ceiling of `69` implies), `34` near and `10` far; the partial
floor was `56` (strictly above EXP-097's `55`, so the wider set had to add
one board); and the oracle territory was `69` boards, the count EXP-097's eight rows already
reached. The run missed the oracle territory, failed the carry conditions on
`total`, `far`, and missed the partial floor, so the
card's own declared prediction (`margin-partial`, `56`-`60`) is recorded as a miss.

Run at clean head `4aee51f`; card `EXP-098` at `198bf67`; receipt `runs/exp098-score-r1-job.json`
(`passed`, exit `0`, `469.523` s, `1.26` GiB peak job commit,
`git_dirty: false`); report `runs/exp098/report-r1.json`. No fit. The vectorised emitter was proven
against EXP-094's scalar reference **before** any board was scored:
`1024` pairs, maximum absolute difference
`0.000e+00`.

## 1. The measurement

| arm | exact / `446` | per-cell error | mean displacement (cells) |
|---|---|---|---|
| stage (control) | `34` | `0.126491` | `1.954009` |
| **confidence over `64` classes** | **`55`** | `0.151188` | `2.313404` |
| truth-nearest candidate | `67` | `0.072545` | `0.794809` |
| granted (control) | `301` | `0.003845` | `0.000000` |

Near/far: `55` and `0` against the stage's
`34` and `0` and the granted lattice's
`156` and `145`. Per client, confidence-chosen exact boards:
`console_tv_v4` `0` of `146`, `mobile_dark_v4` `9` of `150`, `mobile_light_v4` `46` of `150`. The
training-mix diagnostic: confidence `5` of `191`,
stage `4`, granted `139`.

## 2. What the alphabet itself offers - measured, not carried

This is the first run in the record to measure the `64`-class set's ceiling directly, by reading every
class on every board instead of trusting a nearest-class oracle: **`69` of `446`**
boards have an exact candidate (`17` have two or more), which is
exactly the `69` EXP-097's eight rows already reached - and, because those rows are inside this alphabet,
that equality is the whole finding: the other `56` classes add **no** exact board.

That resolves the discrepancy between EXP-096's committed `67` and EXP-097's measured `69`. EXP-096's committed nearest-class oracle reads `67` for
this alphabet while the set's ceiling is `69`; the nearest class under the alphabet's own displacement
metric is not always an exact one, so a nearest-class arm under-counts the set by two boards. The ceiling
is `69`, and the confidence choice captured `0.797` of it.

The far population is the same story: `1` of `195` far boards offers an exact
class here, precisely as at eight candidates. The far boards' lattices are not near this alphabet's
medoids, so no decision signal over these `64` rows can choose them, whatever it ranks by.

## 3. Whether confidence ranks among `64`

- mean margin over exact candidates `11.498178` against `6.679100` over wrong ones
  (`+4.819078`);
- the confidence choice is the exact choice on `0.123` of boards and the
  truth-nearest candidate on `0.451`, converting `30`
  boards onto an exact non-identity class while still choosing identity on `131`;
- `377` boards have no exact class at all, where no signal can help.

The `56` classes the narrower card did not read changed nothing measurable: the chosen arm is exact on the same `55` boards, no change against EXP-097's `55`. The statistic remains dominated by the identity lattice on `131` of boards,
and its margin gap between right and wrong lattices (`+4.819078`) is small against
the spread of `64` candidates, so a finer alphabet does not give it finer decisions.

## 4. What this decides

The confidence decision over this alphabet is **refused**: `55` of `446` is `+21` over the
control and no change against the narrower arm, below the `56` floor that required
the wider set to add a single board. The measured reason is **reach, not ranking**: reading all `64`
classes leaves the set's ceiling at `69` boards with `1` of `195` far
boards carrying an exact class, so this alphabet cannot represent the far boards and no decision signal
over it could choose them. Widening from eight rows to `64` rows bought nothing because the eight rows
were already the informative ones - the alphabet's medoids are k-medoids of the training targets, and no
medoid lands on a far board's lattice.

This is the third reach measurement pointing the same way: EXP-097's eight rows give `69`, this card's
`64` rows give `69`, and EXP-096's `1,536`-row alphabet - where every training frame is a class -
gives `195`. The decision signal is not the binding term at `64` rows; the alphabet size is, and
EXP-096 already measured that ceiling.

**What is not claimed.** Not that no decision signal can exist: at `69` reachable boards the
statistic converts `55` (`0.797`), and a signal that ranked better would still be capped at
`69`. Not that a larger alphabet is closed - EXP-096's `1,536` rows are measured - and not a
product or real-capture result: no product frame is admitted, the granted lattice is a label-derived
instrument, and the `166` real captures (`0/166` admissible) and the product-frame ruling remain the
owner's.

## 5. Execution

One bounded scoring pass at `4aee51f`, `git_dirty: false`: reader refit `69.479` s,
`446` census and `191` training-mix boards scored in
`466.878` s total, `1.26` GiB peak job commit, one thread, CPU, no training and no
weights written. Two smoke runs preceded it at three boards: the first (`runs/exp098-smoke-job.json`) is a
failed path check whose census-ceiling guard fired at slice scale, and the second
(`runs/exp098-smoke-r2-job.json`, `passed`) exercised the same code end to end. Neither is evidence.
