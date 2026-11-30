# EXP-104 - the read fitted on `2,048` groups reads `396` of `444` at `0.001025`, and the curve has flattened

**Decision: `exp104-carries`, as the card predicted** - the census decode is `396` of `444` reachable boards at
`0.001025` per-cell error, above the `341` carry bar and above the committed EXP-102b decode's `315` at `0.003502`.
The card's pre-registered question is answered **no**: at `4x` EXP-103b's fit population the read does not move
toward the `0.000871` requirement. It is `2` boards *below* EXP-103b's `398` and `0.000057` per-cell error *worse*
than its `0.000968` - `1.1768x` the requirement, where the smaller fit was `1.1114x`.

The run is `runs/exp104-score-r3-job.json` (`passed`, exit `0`, `2,862.492` s, `peak_job_commit_bytes`
`2,069,757,952`, `git_dirty: false` at head `4e73e6c`) and its report is [exp104-enlarged-fit.json](exp104-enlarged-fit.json),
copied from `runs/exp104/score.json`. Every number below is read from that JSON; the one figure re-derived by hand
is the error ratio, and its inputs are quoted beside it.

## 1. What ran, under which card, and the two declarations that moved

The question, population, control, admission ladder, bars and prediction are the pre-registered ones
(`EXP-104` at `f50256c`). Two launch declarations moved, and each is named with the run that forced it:

| | card | run | why |
|---|---|---|---|
| memory | `1,280` MiB | `3,072` MiB | `1,280` raised `MemoryError` inside `PIL.Image.alpha_composite` at the census build (`runs/exp104-score-r1-job.json`, `peak_job_commit_bytes` `1,345,028,096`) - the `741.1` MiB float32 cache does not share a `1,280` MiB cap with torch and the renderer (`V-317`) |
| wall | `3,300` s | `5,400` s | at `3,300` s the control reproduced and the fit had not finished after `2,520` s (`runs/exp104-score-r2-job.json`, `wall_timeout`): the ceiling carried about `4%` over the priced total of `3,066.06` s, and this machine's stages spread wider than that (`V-318`); `EXP-105` re-registered the same question under a wall sized from measured stages |

The scored pass used `2,858.802` of the `5,400` s it declared (`52.94%`); the receipt's `2,862.492` adds supervisor
admission and teardown. Nothing was widened to pass:
the failed attempts are retained, and the card that scored is the second registration of the same question.

| stage | seconds | where |
|---|---|---|
| fit population restored from cache | `0.5` | `runs/exp104/cache/fit-2048.npz`, `777,071,322` B float32 |
| census construction, `446` boards | `218.1` | `runs/exp104-score-r3.log` |
| frozen-read control refit, `192` boards | `143.7` | same |
| treatment fit, `6,138` boards | `2,015.682` | `read.fit_seconds` |
| census decode, `444` boards | ends at `2,785.3` cumulative; at most `407.8` (the fit's own end is not printed, so this is a bound) | log |
| training-mix decode, `191` boards | `73.5` (`2,858.8` cumulative) | log |

## 2. The control came first and reproduced exactly

`frozen-read control: stage 34/446 (required 34), granted 301/446 (required 301) -> passed`. The committed
`192`-board read (`runs/exp094/cache/read.npz`) was refitted inside this run from pixels, at this run's feature
width and dtype path, and read the two required counts before any treatment number was computed. The same control
reproduced in the wall-capped attempt (`runs/exp104-score-r2-job.json`), so it is not the treatment fit that made
it pass.

The census construction reproduced too: `446` boards, `444` reachable, `2` unsupported truths, replay `0` failures
on the `444`, the emitter agreement and the read-out agreement at `0` - all inside the report's `admission` block.
`control.granted_this_fit` is `380`, which is this fit's own thresholded count and not a control: the thresholded
arm conditions on the read being scored, which is the finding EXP-103 closed on.

## 3. The result, both arms and both populations

Census (`444` reachable boards, the population every bar is defined on):

| arm | exact | rate | per-cell error |
|---|---|---|---|
| stage lattice (diagnostic) | `47` | `0.105856` | `0.122815` |
| thresholded at the stage lattice (ceiling) | `378` | `0.851351` | `0.001205` |
| **decode, EXP-082's committed support decode** | **`396`** | **`0.891892`** | **`0.001025`** |

Training-mix diagnostic (`191` boards, not a deciding population): decode `163` of `191` at `0.002330`, ceiling
`155` at `0.002801`, stage `6` at `0.145576`. The two populations agree on which arm is better by the same
ordering, and the training mix is harder at both, as every prior pass found.

The decision rule, from the card: `exp104-oracle` needs `E >= 367` **and** `e_c <= 0.000871`; `exp104-carries`
needs `E >= 341` and `e_c < 0.003502`. `E = 396` clears the board side of both and `e_c = 0.001025` clears neither
error side, so the verdict is `exp104-carries`. The board gain over the committed decode is `81`, which is
`1.557692x` the whole `52`-board oracle gap (`367 - 315`) - the count has moved past every bar the committed read
set, while the per-cell error has stopped `1.1768x` short of the requirement (`0.001025 / 0.000871`).

Geometry split (`near` = stage displacement `<= 2` cells): `250` near boards decode `221` exact, `194` far boards
decode `175`. Decoding changes `29` boards, fixes `18`, breaks `0`, and removes `16` wrong cells (`107 -> 91`).
The descent and the decode agree on `436` of `444`.

## 4. The comparison that answers the card's question

| | EXP-103b | EXP-104 |
|---|---|---|
| fit population | `512` groups, `1,535` boards (`307,000` cells) | `2,048` groups, `6,138` boards (`1,227,600` cells) |
| cache dtype | float64 | **float32** |
| census decode | `398` of `444` | `396` of `444` |
| per-cell error | `0.000968` | `0.001025` |
| ratio to the `0.000871` requirement | `1.1114x` | `1.1768x` |
| control attached | census construction only | frozen-read refit (`34`/`301`), passed |
| verdict | `read103b-unadmitted` | `exp104-carries` |

Two boards and `0.000057` of error is not a movement toward the requirement; it is the curve flattening, and the
one confound is declared on the card rather than discovered here: this pass fits float32 where EXP-103b fitted
float64, so the comparison is `float32`-conditional. A float32 fit that is `0.000057` worse on `444` boards does
not by itself prove the census population is saturated - it proves this recipe is, at `4x` the boards, on this
dtype.

That is a direction question, not an experiment question, and it stays open: per [DIRECTION.md](DIRECTION.md)
section 5 a wall needs two independent mechanisms and a measured information or capacity bound, and this pass
supplies one candidate mechanism with its number, not a wall. No further enlargement card is written here.

## 5. What this buys, and what it does not

- **It buys the enlargement's measurement, under a control that reproduces.** The census read at `4x` the fit
  population is `396` of `444` at `0.001025`, against the committed decode's `315` at `0.003502`.
- **It buys no product number.** The requirement is `0.000871`; the read is `1.1768x` it, so exactness remains a
  tail event and no exact-board claim follows from `0.891892`. `read103b-unadmitted` stays unadmitted as a pass,
  and the enlargement is now decided at the smaller `1,024`-group card: EXP-111 read `404` of `444` at
  `0.000833333` with clustered interval `[0.000564330, 0.001131243]`, not admitted
  ([EXP111_ADMISSION.md](EXP111_ADMISSION.md)).
- **Nothing else moves.** The frame admission's measured numbers are untouched (`0.756720` at `11.7667%`),
  abstention is still `coverage-null`, the wall is still `26.417x`, and no threshold, bar or claim changed.
- **The card's prediction held and that is all it held.** `exp104-carries` was predicted as the board count above
  `341` with the per-cell error above `0.000871`; it is also the verdict the numbers give. The prediction named the
  outcome class, not the direction the question asked about.

## 6. Receipts

| receipt | status | what it shows |
|---|---|---|
| `runs/exp104-suite-r31-job.json` | `passed`, exit `0`, `891.6` s | `3,225` tests at `c10defe`, `git_dirty: false` - the gate before scoring |
| `runs/exp104-score-r1-job.json` | `failed`, exit `1`, `113.7` s | `MemoryError` at the census build under a `1,280` MiB cap (`V-317`) |
| `runs/exp104-score-r2-job.json` | `wall_timeout`, exit `124`, `3,300.005` s | control passed; fit unfinished at the projected ceiling (`V-318`) |
| `runs/exp104-score-r3-job.json` | `passed`, exit `0`, `2,862.492` s | the scored pass at `4e73e6c`, `peak_job_commit_bytes` `2,069,757,952` |
| `runs/exp104/probe-final.json` | passed | the `6,138`-board / `1,227,600`-cell population the card was registered from |
