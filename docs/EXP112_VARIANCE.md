# EXP-112: the variance read - per-cell error cannot be resolved against the requirement at this census

**Status: `exp112-unresolved`.** The enlarged census cuts the clustered half-width to `0.000106` (from EXP-111's
`0.000283`, `0.3745x`) and the interval **still covers** `0.000870657`. On the whole held-out pool the point is
`0.000953568` - above the requirement - and the lower bound `0.000849379` sits `0.0000213` below it. The read
leans *miss*, but it is not resolved: `2,824` state clusters would be needed and only `1,728` exist.

Card: `EXP-112` at `f5b5cb0`, registered before any row of the enlarged census existed.
Report: [exp112-variance-r1.json](exp112-variance-r1.json) (`sha256 004e76bc…`), from `runs/exp112/score.json`,
receipt `runs/exp112-score-r2-job.json` (`passed`, `340.744` s, `694,919,168` B, `git_dirty: false` at `ae0da1a`).

## What was declared, and what was measured

| Term | Declared (card `f5b5cb0`) | Measured |
|---|---|---|
| Census | every development group: `1,728` states x `3` views = `5,184` rows | `5,184` rows, groups `6,912`–`8,639` |
| Clusters | `1,728` states, pre-registered | `1,728` states contribute to the interval |
| Seed / replicates | `20261130` / `10,000` | same, percentile `2.5`/`97.5` |
| Requirement | `0.000870657` | unchanged, compared by coverage |
| Read | `runs/exp111/model.npz`, **no refit** (`sha256 77013a3e…`) | loaded, `refit: false`, nothing fitted |
| Control | `34/446` stage, `301/446` granted, before any treatment number | passed in `149.7` s, then the treatment ran |
| Half-width vs EXP-111 | predicted `0.0000963` from `0.000283 x sqrt(200/1,728)` | **`0.000105975`** (`0.3745x`), `1.10x` the prediction |

## The decision, stated plainly

- **Point.** `0.000953568` per cell over `3,812` representable boards (`3,407` of them decoded exactly) — `1.095x`
  the requirement, i.e. **above** it.
- **Interval.** `[0.000849379, 0.001061330]` over `1,728` states; half-width `0.000106`. It **covers**
  `0.000870657`: the lower bound is `0.0000213` under the requirement, so the read is unresolved rather than a
  resolved miss. Which side it lands on if forced by the point: **misses** — but the card's rule does not admit a
  point estimate, and neither does this record.
- **Verdict.** `exp112-unresolved`. Quadrupling the cluster count did not resolve the read, so the term EXP-111
  named as binding is confirmed binding and is now priced: separating a `0.000083` gap at this half-width needs
  `n* = 2,824` states, and the held-out pool holds `1,728`.

## What the enlargement also showed, and it matters

The point **moved**: EXP-111 measured `0.000833333` on the first `200` states, this pass measures `0.000953568`
on all `1,728`. The first `200` states are easier than the rest of the pool, by about `0.00012` per cell. That is
not a contradiction - EXP-111's population was a `200`-state subset, declared as such, and its interval was wide
enough to cover both - but it is the substantive finding beside the variance one: **a `200`-state census of this
split overstates the read by roughly a tenth of the requirement**, and any future read on this split should
either use the whole pool or state its subset's bias.

## Population, per client, per displacement

| Population | Boards | Decoded exact | Error |
|---|---|---|---|
| all representable | `3,812` | `3,407` | `0.000953568` |
| `console_tv_v4` | `1,237` | `1,065` | `0.001532` |
| `mobile_dark_v4` | `1,290` | `1,057` | `0.001349` |
| `mobile_light_v4` | `1,285` | `1,285` | `0.000000` |
| near (`≤ 0.25` cells) | `2,088` | `1,869` | — |
| far | `1,724` | `1,538` | — |

Rows: `5,184` total, `3,836` with a full `200`-cell known target, `3,812` representable after the support
invariant, `1,372` unsupported truths (of which `1,348` have a partial mask and `24` a full mask outside the
support invariant). Replay failures: `0`. Stage read `346/3,812`, thresholded read `3,219/3,812`.

Complete-state terms: **queue, hold and `all_three` are not measured** — out of scope for a pass that changes only
the state population of a board read. The board figure is not substituted for them.

## No refit, and what that means

The pass fits nothing. The model is EXP-111's, byte-identical (`sha256 77013a3e…`), and the fit population
(`1,024` groups), seed (`20261026`), `2,000` steps, learning rate and objective are untouched. What changed between
EXP-111 and this pass is exactly one parameter - the number of census **states** - which is what makes the
half-width difference (`0.000283 → 0.000106`) attributable to variance alone.

## Deviations and defects, recorded

- **Unsupported truths: `1,372`, not the `~23` the card extrapolated** from EXP-111's `2/446`. `1,348` boards have
  a target that names fewer than `200` cells, a property of the later development states that EXP-111's first
  `200` groups did not contain. They are counted and never scored, and the report states `rows_total` and
  `rows_with_full_target` beside the scored count. The declared `1,728` clusters are unaffected: every state
  contributes at least one scored board.
- **V-333**: the committed exact decoder cannot decode a row whose target names no cell, and the first attempt to
  score this census died in it (`runs/exp112-score-job.json`, `failed`, `MemoryError`, peak at its own cap). The fix
  is an index filter that never sends such a row to the decoder; the decoder itself is frozen evidence and is not
  edited. **Corrected by execution in EXP-113** ([EXP113_BOUNDARY.md](EXP113_BOUNDARY.md)): the frontier is bounded
  (`34,507` profiles, terminated on `12/12` real boards), the memory fault is the `CELLS x frontier` backtrack
  trace, and these `1,348` rows are `0`-labelled - `34,507` co-optimal boards, `0/0` cells to score, excluded with
  that reason rather than decoded.
- **Cost**: the census was expected at `7,532` s in four shards; measured shards were `1,323.6` s, `1,202.2` s,
  `1,206.5` s and `534.1` s (`1.02` s/board alone, `~1.45` s/board with two shards sharing the host), and the
  score job `340.7` s. Every job stayed inside the declared `2,800` s.
- **Memory**: `1,536` MiB declared and `694,919,168` B peak; the census arrays (`1.31` GB) are memory-mapped, so
  the score job pages them rather than committing them.

## Learning path

The resolution question is now answered **for this census construction**: `1,728` states do not separate a
`0.000083` gap at a clustered `95%` interval, and the required `2,824` does not exist in this split. Two honest
routes remain, and neither is a re-run of this pass:

1. **More states from a new generator block** (a new split), pre-registered with `n*` priced before the run - the
   arithmetic is in this report and does not need to be re-derived.
2. **A sharper comparison than coverage**: if the programme's question is "is the read above or below the
   requirement" rather than "does a `95%` interval exclude it", a pre-registered one-sided or sequential rule
   could decide at this census - but that changes the decision rule, which is an owner-level threshold change,
   not a measurement.
