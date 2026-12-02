# EXP-116: the corpus cannot admit this read, at any size

**Status: `exp116-corpus-cannot-admit`.** The requirement is checked by the clustered interval's **upper**
bound, and a percentile interval brackets its own point, which is `0.000953568` - `1.0952x` the requirement
`0.000870657`. So admission at any `n` needs `point <= requirement - half_width(n)`, which is below the
requirement for every finite `n`. Growing the corpus narrows the interval around a read that already sits above
the bar: it can only ever produce a decisive **miss**. This pass measures that on the record's own estimator,
prices the sizes, and finds the admission arm empty at every one of them - `admits_at: []`.

Card: [EXPERIMENT_CARDS.md](EXPERIMENT_CARDS.md) `## EXP-116`, committed `5385f64` before any measurement.
Instrument: `scripts/exp116_admission_reach.py`, committed `915ae7f`. Receipt: `runs/exp116-job.json`
(`passed`, exit `0`, `75.72` s, peak `283,557,888` B under the declared `1,536` MiB, `git_dirty: false` at
`915ae7f`). Report: [exp116-admission-reach-r1.json](exp116-admission-reach-r1.json)
(`sha256 4ed30192…`). No render, no refit, no decode change.

**Re-issued at the repaired instrument (V-341 extended, V-342).** The instrument now refuses to report when
either control arm misses: it exits `1` naming the failing arm and writes no curve, identity or audit number, so
the card's third verdict (`exp116-control-failed`) is that refusal - a failed receipt, not a report. The figures
above are re-issued at `runs/exp116-job-r3.json` (`passed`, exit `0`, `73.042` s, peak `283,283,456` B under the
declared `1,536` MiB, `git_dirty: false` at `38b89a1`) with report
[exp116-admission-reach-r2.json](exp116-admission-reach-r2.json) (`sha256 32c2e56f...`, identical to r1 apart
from its elapsed field), so every number above stands. The first re-issue attempt was stopped with the tree
dirty (`runs/exp125-suite-r4-job.json`, not cited), and the repaired instrument's first launch was refused by a
quoting defect of mine (`runs/exp116-job-r2.json`, retained, no measurement). The `19.8%` arm is named with its
population here: `19.8084%` at development's `1,728` states, `18.1810%` at the declared `2,304`.

## Control first: both measured endpoints, to the digit

| | recorded | reproduced |
|---|---|---|
| EXP-112 point | `0.000953568` | `0.0009535676810073452` |
| EXP-112 interval (`1,728` clusters) | `[0.000849379, 0.001061330]` | identical |
| EXP-115 interval (`2,304`) | `[0.000865123, 0.001046037]` | identical |
| EXP-115 exponent | `0.5503714665056292` | identical |
| EXP-115 `n*` | `2699.116186378275` | identical |

Both reproductions pass at `1e-6` relative, so the curve below is the record's estimator applied at other sizes,
not an analogue of it.

## The finding, in three statements

**1. No size admits.** `admits_at` is empty. The admission threshold `requirement - half_width(n)` runs
`0.000764682` at `1,728`, `0.000780200` at `2,304`, `0.000792580` at `3,264` and `0.000816370` at `6,737` -
every one of them below the measured point, and the gap does not close as `n` grows: it converges to
`requirement - 0`, i.e. to `0.000870657`, which is still `0.000083` under the point. In improvement terms,
admission needs the read **`19.8084%` better at development's `1,728` states** (`18.1810%` at the declared
`2,304`) and still **`8.6948%` better at infinite corpus**. That is a read property, and no corpus size
changes it.

**2. The added states would have to be a better read than the read.** For a corpus of `n` to reach the
requirement point, its *added* states must read what the record's own read does not:

| corpus states | added states | added states would have to read | vs the measured read |
|---|---|---|---|
| `2,304` (dev + audit) | `576` | `0.000622` | `34.8%` lower |
| `2,699` | `971` | `0.000723` | `24.2%` lower |
| `3,264` | `1,536` | `0.000777` | `18.5%` lower |
| `6,737` | `5,009` | `0.000842` | `11.7%` lower |

Every one of those is below the requirement itself. Corpus growth is therefore not a separate route from a better
read: it *is* a demand for a better read, on states that have not been scored. The extreme form of the same
statement: a corpus of `1,892.55` states would reach the requirement if its `164.55` added states read **exactly
zero error** - so any corpus smaller than `1,893` cannot admit at any reading of its added states, and the
declared block (`2,304`) already clears that size only by assuming perfect new states.

**3. The audit split cannot carry it either.** For the combined `2,304`-state point to reach the requirement, the
audit split would have to read `0.000621925` - `0.652x` the development read, `35%` below it. The two splits draw
from the same generator, so this is a bound on the route rather than a forecast, and it is measured, not assumed.

## The purchase curve, measured

The same bootstrap at each size (states resampled at that count, `10,000` replicates, seed `20261130`,
percentile `2.5`/`97.5`):

| `n` | interval | half-width | decisive miss needs point `>` | `P(miss)` | `P(admitted)` |
|---|---|---|---|---|---|
| `1,728` | `[0.000849379, 0.001061330]` | `0.000106` | `0.000976632` | `0.335` | `2.4e-4` |
| `2,304` | `[0.000865123, 0.001046037]` | `0.0000905` | `0.000961114` | `0.435` | `8.6e-5` |
| `2,699` | `[0.000869166, 0.001041356]` | `0.0000861` | `0.000956752` | `0.471` | `6.0e-5` |
| `3,264` | `[0.000875937, 0.001032091]` | `0.0000781` | `0.000948734` | `0.548` | `2.7e-5` |
| `6,737` | `[0.000899926, 0.001008499]` | `0.0000543` | `0.000924944` | `0.849` | `3.6e-7` |

Prices at EXP-112's measured `1.453` s/board, three views per state: `2,304` costs `1,728` boards (`2,510.8` s);
`3,264` costs `4,608` boards (`6,695.4` s, `1,536` new states, additive `GROUP_SPACE` `10,176`); `6,737` costs
`15,027` boards (`21,834.2` s, `5,009` new states, additive `GROUP_SPACE` `13,649`, plus a drift-pin re-issue and
a re-run of the corpus gate). The probability column is **modelled, not measured** - a percentile endpoint is
approximated by `point -+ 1.96 x SE` with `SE` read from the *measured* half-width at the same size - and it is
labelled that way in the report. What it buys is visible anyway: `~5,000` new states move a decisive miss from
`0.335` to `0.849` and leave admission at `3.6e-7`.

## The calibration finding: `n*` is a lower bound, not the deciding size

The measured half-widths are **wider** than the two-point power law at every size beyond the two endpoints it was
fitted on: `3.70%` at `2,699`, `4.35%` at `3,264`, `7.68%` at `6,737`. That has a consequence for EXP-115's
recorded answer: `n* = 2,699` was the size at which the *extrapolated* lower bound reaches the requirement, and at
that size the **measured** interval is `[0.000869166, 0.001041356]`, which still covers the requirement by
`1.5e-6`. So "`2,699` states decide" is false as measured: the deciding size is larger than `2,699`, `n*` is a
lower bound on it, and the `0.471` measured-prior miss probability at that size agrees - the `50%` point sits at or
just above it. A `~90%` decisive miss lies beyond `6,737`, which this pass did not measure and does not claim.

## One label corrected before it reached the record (V-335)

The approved plan stated "`P(decisive miss)` today, at `1,728`: `~6%`". That figure is
`P(true rate <= requirement) = 0.0626` - the probability mass on the other side of the bar - not the probability
that the rule returns a decisive miss, which this pass measures at `0.335`. They answer different questions (where
the read probably is, versus what the verdict will be), and the plan's estimate of "`~6,700` states for `~90%`" is
`0.849` at `6,737` as measured rather than `0.90`. Both corrections are logged as `V-335` in
[BUG_LOG.md](BUG_LOG.md); the numbers above are the measured ones and the record uses only those.

## What this closes, and what it does not change

**Closes:** the states route, by arithmetic instead of by purchase. `exp112-unresolved` and
`exp115-corpus-cannot-decide` were both framed as "more states would decide"; this pass shows more states can only
decide a **miss**, and that the added states would have to read `11.7%`-`34.8%` better than the read does. The
cheapest corpus purchase (`2,304`, surrendering the audit split) is also the least useful: `P(miss) = 0.435`,
`P(admitted) = 8.6e-5`.

**Does not change:** the requirement `0.000870657`, the decision rule, `exp111-indeterminate`,
`exp112-unresolved`, `exp115-corpus-cannot-decide`, `read103b-unadmitted`, every threshold and every frozen scope.
No `GROUP_SPACE` or `BOARD_BLOCKS` change was made, no generator block was opened, nothing was refitted, and no
rule was chosen from this data.

**Complete state:** queue, hold and `all_three` are **not measured** by this pass - it reads a board census - and
the board figure is not substituted for them.

**Deviations, recorded.** The first launch was refused by the runner's own path guard (`V-030`: a relative child
executable with forward slashes), before any measurement existed; the refused receipt is retained as
`runs/exp116-job-r0-launch-form-failed.json` and the relaunch used a backslash child path. Both launches carried
`launch-budget-bypassed` with a written reason on argv (the record prices corpus and fit tiers, not a read-only
resampling instrument); nothing here relabels a bypass as priced.

## Read this next

The only admission route left is a read that is `>= 19.8084%` better at development's `1,728` states
(`>= 18.1810%`
at the declared `2,304`, `>= 8.6948%` at any corpus). The record's read-side levers - frame families,
candidate selection, covariate selection, invariance,
the exact decoder, the `1,024`-group fit - are each measured and closed. The `2,048`-group tier is not an
unmeasured lever: the same tier was scored at the same granted lattice by EXP-104, and it reads `396` of `444` at
`0.001025` - `1.2300x` the `1,024` tier's `0.000833` there, `1.1773x` the requirement and worse than the `512`
tier's `0.000968` - so what stays unmeasured is its **census** read alone, which the `3,066` s price buys, and it
would have to reverse its measured behaviour by `1.5033x` to matter. Until such a read exists, the honest
deliverable for this requirement is the measured wall, not another corpus block or a fit-size tier.

**Correction (V-340).** The paragraph above named "the one priced lever left (`2,048` groups, `3,066` s)" until
2026-12-02, listing only the `1,024`-group fit among the measured levers. That tier's granted-lattice read is
measured and worse, and the measured curve - `0.000968` (`512`), `0.000833` (`1,024`), `0.001025` (`2,048`) - is
not monotone toward admission. The recheck is `scripts/exp120_lever_recheck.py`, receipt
`runs/exp120-recheck-job.json` (`passed`, exit `0`, `0.336` s, peak `33,931,264` B, `git_dirty: false` at
`c207c88`), report [exp120-lever-recheck.json](exp120-lever-recheck.json) (`4,226` B, `sha256 b4b3c297...`,
verdict `exp120-enlargement-worse`); it recomputes all three reads from `docs/exp103b-enlarged-fit-r1.json`,
`docs/exp111-admission-r1.json` and `docs/exp104-enlarged-fit.json` and refuses unless each is the report's own.
No verdict moves: `exp116-corpus-cannot-admit` stands, and so do `exp112-unresolved`,
`exp115-corpus-cannot-decide`, `exp104-carries`, `read103b-unadmitted` and every frozen number.
