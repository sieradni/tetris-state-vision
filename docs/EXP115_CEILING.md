# EXP-115 — the declared corpus cannot decide the requirement

Card: [EXPERIMENT_CARDS.md](EXPERIMENT_CARDS.md) `## EXP-115`, committed `c366198` before the run. It replaces
`EXP-114`, whose admission it failed honestly (below). No threshold, verdict, claim status or decision rule moves.

Verdict: **`exp115-corpus-cannot-decide`**.

## The question this answers, and why it was worth a job

EXP-112 priced `n* = 2,824` states to separate the `0.000083` gap at a clustered `95%` two-sided interval, and found
`1,728` on the development split. The next object was therefore "more states from a new generator block". Before
spending hours of rendering on that, the cheap decisive question is whether the *declared corpus* can supply the
states at all. It cannot: the whole non-training block is `1,728` development + `576` audit = **`2,304`** groups
(`holdout_v4.BOARD_BLOCKS`, `GROUP_SPACE = 9,216`), so no reallocation inside the declared corpus reaches `n*`.

## Control first: the record, reproduced

`runs/exp115/report.json` (copied as [`exp115-ceiling-r1.json`](exp115-ceiling-r1.json)), job
`runs/exp115-job.json` `passed`, `63.2` s, peak `265,908,224` B inside the declared `1,536` MiB.

The instrument is EXP-112's own estimator — cluster bootstrap over states, `10,000` replicates, seed `20261130`,
percentile `2.5/97.5` — run first at the committed `1,728` clusters, where it must reproduce the record:

| | EXP-112 (record) | EXP-115 re-run |
| --- | --- | --- |
| point | `0.000953568` | `0.000953568` |
| interval | `[0.000849379, 0.001061330]` | `[0.000849379, 0.001061330]` |
| half-width | `0.000105975` | `0.000105975` |

Within `1e-6` relative, so the projection below is the same instrument, not an analogue of it.

## The measurement: at the full declared corpus

The same states resampled as `2,304` clusters (`10,000` replicates, same seed) give the interval that the whole
non-training corpus would produce under this distribution:

| quantity | at `1,728` (development) | at `2,304` (development + audit) |
| --- | --- | --- |
| interval | `[0.000849379, 0.001061330]` | `[0.000865123, 0.001046037]` |
| half-width | `0.000105975` | `0.000090457` |
| covers `0.000870657`? | yes | **yes, by `0.0000055`** |

So even surrendering the entire audit split, the interval still covers the requirement — the lower bound lands
`5.5e-6` short of it, `0.6%` of the gap it was supposed to separate.

`n*` from the measured pair, with the exponent *measured* rather than assumed:

| route | `n*` | vs `2,304` |
| --- | --- | --- |
| measured exponent `0.5504` (predicted `0.5`) | **`2,699`** | short by `395` |
| `1/sqrt(n)` closed form (EXP-112's arithmetic) | `2,824` | short by `520` |

The exponent came out `0.5504` against the `0.5` prediction (half-width ratio `1.1716` vs `1.1547`), which is the
finite-sample behaviour of a percentile interval, not a defect. Both readings exceed the ceiling, so the verdict does
not depend on which extrapolation is used — that is the point of measuring the pair instead of assuming the exponent.

**What would make `2,304` states decide:** a point of `0.000961114` or higher, i.e. `7.55e-6` (`0.79%`) above the
current `0.000953568`. The read is that close, which is why this is a corpus finding rather than a dead end.

## EXP-114: the pass that was refused by its own admission

`runs/exp114/report.json` (`exp114-control-failed`, `63.3` s, `265,773,056` B) computed a closed-form cluster-robust
standard error (`5.472585e-5`, half `0.000107261`, `n*` `2,892`) and required it to reproduce the recorded
`0.000105975` within `1%`. It missed by `1.21%`, because a percentile-bootstrap half-width is not `1.96 x` a
delta-method standard error. The card's rule refused the pass, its numbers are not used here, and the re-run got a
new card — the rule is not edited after a run. Logged as `V-334` in [BUG_LOG.md](BUG_LOG.md).

## What this closes and what it changes

Closes: the question "is another census block enough?" is answered **no** inside the declared corpus, with the
shortfall measured (`395`–`520` states) rather than estimated, and with the point estimate that would have made the
existing ceiling sufficient.

Changes: `exp112-unresolved` now has a *cause* that is not variance alone — the corpus is `520` states too small
under the record's own arithmetic. `exp111-indeterminate`, `read103b-unadmitted`, the requirement, the bar and every
frozen scope are untouched.

## Routes, priced (both owner-level)

1. **A larger declared corpus.** At least `2,700` non-training states (`396` more than development plus audit;
   `520` more under the `1/sqrt(n)` arithmetic, and more still if the gap shrinks with the new states). That is a
   change to `GROUP_SPACE` and `BOARD_BLOCKS` — a corpus declaration of the kind D1 approved at `9,216` groups, and
   it moves the group identities the audit split and every receipt depend on. It is not a card decision and this
   pass does not make it.
2. **A weaker pre-registered rule.** A one-sided or lower-confidence rule would decide at `2,304`. Choosing one now,
   after these numbers exist, is post-hoc and is refused — exactly the failure that made `read103b-unadmitted` what
   it is. A rule can only be set before a read it decides, which means a corpus that has not been scored yet.

**Complete state:** queue, hold and `all_three` are **not measured** by this pass, and the board figure is not
substituted for them.

**Launch budget:** both launches carried `launch-budget-bypassed` with a written reason on argv
(`runs/exp114-job.json`, `runs/exp115-job.json`); nothing here relabels a bypass as priced, and no staged pricing was
implemented.
