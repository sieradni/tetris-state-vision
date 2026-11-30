# EXP-111: the enlarged per-cell read, admitted or not

**Status: `exp111-indeterminate` — the enlarged read is *not* admitted.**

This is the pass the ranked plan put first: take the enlargement the record measured at `512` and `2,048`
fit groups ([EXP103_ENLARGED_FIT.md](EXP103_ENLARGED_FIT.md), [EXP104_ENLARGED_FIT.md](EXP104_ENLARGED_FIT.md)),
run it at the one priced size no pass has used, and decide it against the relaxed per-cell requirement
`0.000870657` by whether a **clustered** interval covers that number. The card was registered at `774c489`
before any scored output existed; the numbers below are the pass it declared.

Report: [exp111-admission-r1.json](exp111-admission-r1.json), sha256 `d1c5b328fb648312ffba…`, from
`runs/exp111/score.json`.

## What the card declared, and what ran

| Term | Declared (card `774c489`) | Measured |
|---|---|---|
| Fit population | `1,024` training-split groups, `3,068` boards, `613,600` cells | `3,068` boards, `613,600` cells, groups `0`–`1,023` |
| Census | `200` held-out groups at three client views (`446` boards) | `446` boards, groups `6,912`+, disjoint from the fit |
| Metric | per-cell error on the granted lattice, clustered bootstrap over states | `0.000833333`, interval `[0.000564330, 0.001131243]`, `200` states, `10,000` replicates, seed `20261130` |
| Pass rule | `admitted` iff the clustered **upper** bound ≤ `0.000870657`; `misses` iff the lower bound is above it | upper `0.001131243` > requirement, lower `0.000564330` ≤ requirement → **`indeterminate`** |
| Frozen-read control | refit the committed `192`-board read; require stage `34/446` and granted `301/446` | stage `34/446`, granted `301/446` in `183.6` s — **passed** |
| Wall ceiling | `2,800` s per job | fit shards `1,191.3` s and `1,104.7` s; score job `213.2` s |

The pass ran as three bounded jobs, each inside the card's `2,800` s ceiling, with receipts
`runs/exp111-fit1-job.json` (`passed`, `1,191.317` s, peak `1,139,695,616` B),
`runs/exp111-fit2-job.json` (`passed`, `1,104.652` s, peak `1,140,125,696` B) and
`runs/exp111-score-r11-job.json` (`passed`, `213.205` s, peak `695,099,392` B), all at `git_dirty: false`.

## The decision, stated plainly

- **Point.** `404` of `444` reachable boards decoded exactly, per-cell error **`0.000833333`** — `0.9571x`
  the requirement, i.e. `0.000037324` *below* it, and better than the `512`-group read's `0.000968` and the
  `2,048`-group read's `0.001025`.
- **Interval.** `[0.000564330, 0.001131243]` over `200` census states. It **covers** `0.000870657`.
- **Verdict.** `exp111-indeterminate`. Under the card's rule the read is **not admitted**: admission needs
  the interval's upper bound at or below the requirement, and the half-width here (`±0.000283`) is seven
  times the gap the point clears (`0.000037`).
- **Diagnosis.** Not per-cell error (the point is under the requirement), not population shift (`444` boards
  is exactly EXP-049's census, and the result is monotone in size across `512`→`1,024`→`2,048`), and not a
  failed control (it reproduced to the board). The term that fails is **interval precision**: `200` states
  is too few to exclude a requirement this close to the point at a clustered `95%` interval. The card is not
  widened to chase the number.

The gate's other terms are reported, not substituted:

| Term | Report |
|---|---|
| board (decoded exact) | `404/444` on this population — measured by this pass |
| queue | **not measured** — this read has no queue head |
| hold | **not measured** — this read has no hold head |
| `all_three` | **not measured** — the conjunct needs queue and hold, which this read does not produce |

The only complete-state measurements in the record remain `runs/fullparse-read-r1.json` (`15` cases, board
`0/15`, queue `0/12`, hold `0/15`, `all_three 0/15`) and EXP-080's certified instrument (board `28/28`,
hold `1/25`). Neither is this population, and neither is cited as a gate result here.

## Per client, per displacement

| Population | Boards | Decoded exact | Error |
|---|---|---|---|
| `console_tv_v4` | `145` | `131` | `0.001069` |
| `mobile_dark_v4` | `149` | `123` | `0.001443` |
| `mobile_light_v4` | `150` | `150` | `0.000000` |
| near (`≤ 0.25` cells from the stage) | `250` | `225` | — |
| far | `194` | `179` | — |

Plus the arms the pass carries: thresholded read `387/444`, stage read `46/444`, replay failures `0`, two
census truths outside the support invariant (as committed), and emitter agreement verified before decoding.

## What this replaces, and what it does not touch

- `read103b-unadmitted` is **replaced as the live status of the enlargement** by this verdict: the
  enlargement now has a pre-registered card, a frozen-read control that reproduced, and a decided number.
  EXP-103b's own pass is still unadmitted *as a pass* (its control was chosen after its number was known),
  and that historical fact is unchanged; what changes is that the record no longer says the enlargement
  itself is undecided.
- No threshold, bar, requirement, decoder, corpus or frame moves. The `0.000870657` requirement is the one
  the read was decided against, and it is untouched.
- No frame-family work, no audit split, no three-seed block, and none of the other ranked follow-ups.

## Deviations, recorded rather than hidden

The card declared a single `2,800` s job and a `3,072` MiB memory ceiling. Three things had to move to run
the declared size on this host, and none of them changes what is scored:

1. **Memory `3,072` → `2,048` MiB.** The host's system-commit guard refused the larger reservation while
   ~`38` GB was committed by other processes; `2,048` MiB still clears `1.25x` the job's own measured peak.
2. **The census is rendered once and cached** (`runs/exp111/census.npz`, `648.3` s for `446` boards).
   Features depend on the board, not on the read, so the control and the treatment score from one render.
   Holding all `446` boards' pixels and targets cost over `1.5` GiB and put the pass into the guard.
3. **The fit is sharded behind a checkpoint** (`steps 1–1,000`, then `1,001–2,000`, `2,282.685` s total).
   The whole fit costs about `2,282.7` s here — more than one job's ceiling — because this host's single
   thread runs the committed schedule at `1.05`–`1.16` s/step against the card's extrapolated `0.50`. The
   seed, step count, learning rate, objective, data order and `262,144`-row chunking are unchanged, so the
   resumed fit is the same fit; the card's cost line was wrong and is corrected here rather than by
   shrinking the population.

## Learning path

- The enlargement is not a wall and not a licence: the point cleared the requirement and the interval did
  not. The decisive next instrument is variance, not size — either more census states (more clusters at
  the same `444`-board gate) or a declared, pre-registered cluster count that prices the interval width
  before the run. That is a new card, not a wider version of this one.
- The resolution question this pass priced was measured by EXP-112
  ([EXP112_VARIANCE.md](EXP112_VARIANCE.md)): scored from this pass's model with no refit over all `1,728`
  held-out states, it reads `0.000953568` with interval `[0.000849379, 0.001061330]` and half-width
  `0.000106` - still covering the requirement, so `exp112-unresolved`.
- Anyone re-reading this number must quote the interval with it. `0.000833333` alone is exactly the kind of
  point estimate the clustered rule exists to stop.
