# EXP-108 - the basis-spanning family: the pitch term is real, exactness is capacity-bound

> **Accounting superseded.** This report prints the control with an all-rows numerator (`301`) beside a
> representable census (`444`), which reads as `301/444` - a figure no instrument can produce, because one of
> the two unsupported truths is granted-exact. The corrected accounting (`34`/`444` stage, `300`/`444` granted,
> `34`/`446` and `301`/`446` over rows, per-client rows `146`/`150`/`150` and representable `145`/`149`/`150`)
> is in [EXP108B_POPULATION.md](EXP108B_POPULATION.md) (V-324). The mechanism, the numbers, the verdict and the
> card are unchanged; only the denominator statement was wrong. This page is retained as history.

**Verdict: `basis-inert`, with a reach ceiling of `2` of `145`.** The control reproduced the committed read to
the board, so the pass is scored. The declared family - four pitch pairs crossed with nine origins - **does**
recover boards where EXP-107's translation could not, but only **two** of the tail client's `145`, and the
selector that was meant to choose among the placements recovers two while **regressing `mobile_dark_v4` from
`10` to `2`**. The card makes that a refusal, not a win.

The pass nevertheless answers the question it was built for, and the answer is not "the pitch is wrong": the
family cuts the tail client's mean per-cell error from `0.228310` to `0.164897` and lifts
`mobile_light_v4` from `24` exact boards to `43` with a single axis-pair. What stops it is **resolution**: the
falloff instrument measures exactness collapsing from `106` boards at the granted lattice to `76` at `0.03`
cells, `5` at `0.06` and `0` at `0.12` - so a discrete family must place a candidate within roughly a
twentieth of a cell, and the admitted family's finest origin rung is `0.6`. The residual is a capacity bound on
candidate families, not a pitch term left unaddressed.

Card `EXP-108` at `ff69641`, pre-registered before any EXP-108 receipt existed. Instrument
[exp108_basis_span.py](../scripts/exp108_basis_span.py); contract
[test_exp108_card.py](../tests/test_exp108_card.py).

## What ran

| | |
|---|---|
| receipt | `runs/exp108-job-r1.json` - `passed`, exit `0` |
| clock | `967.190` s of a declared `3,900` s wall (`964.528` s inside the instrument) |
| work | `446` boards, one thread, CPU |
| memory | peak `2,904,186,880` B under a declared `3,072` MiB (`3,221,225,472` B) |
| head | `git_dirty: false` at `ff69641` |
| placements | `36` candidates + `5` falloff steps per board, `41 x 444` census and `41 x 30` selector |
| fits | read `89.510` s on `192` boards; selector `11.208` s, `645` parameters, loss `3.088959` (uniform over `36` is `3.583519`) |

The cost line's estimate was `3,288` s and the run took `967` s: the card's per-placement rate (`0.1475` s,
taken from EXP-107's `13`-placement pass) was conservative for a `41`-placement pass, which measured
`0.0817` s per placement. The ceiling was never at risk, and a ceiling is not a target; the estimate is
recorded here so the next card prices from the `41`-placement rate rather than from the old one.

## The control, to the board

| client | boards | stage exact | stage error | granted exact | granted error |
|---|---|---|---|---|---|
| `console_tv_v4` | `145` | **`0`** | `0.228310` | **`106`** | `0.003172` |
| `mobile_dark_v4` | `149` | **`10`** | `0.066879` | **`44`** | `0.008389` |
| `mobile_light_v4` | `150` | **`24`** | `0.087600` | **`150`** | `0.000000` |
| pooled | `444` | `34` of `446` | `0.126599` | `301` of `446` | `0.003845` |

Census `446` boards, `444` representable, `2` unsupported truths, `2` replay failures - both on the
unsupported truths, `0` on the `444`.

## Per client, at the stage frame

`B` is the family's oracle reach (best of the `36` placements, no fit, no selection); `S` is the selector.

| client | `C` exact | `B` reach | `C` error | best-candidate error | `S` exact | `S` error | decoded (`C` -> `S`) |
|---|---|---|---|---|---|---|---|
| `console_tv_v4` | `0` | **`2`** | `0.228310` | **`0.164897`** | **`2`** | `0.221724` | `0` -> `6` |
| `mobile_dark_v4` | `10` | **`32`** | `0.066879` | **`0.037718`** | **`2`** | `0.100570` | `10` -> `6` |
| `mobile_light_v4` | `24` | **`75`** | `0.087600` | **`0.062800`** | **`44`** | `0.089833` | `24` -> `77` |

The **no-regression clause fails**: `mobile_dark_v4` falls `10 -> 2` and `mobile_light_v4` rises `24 -> 44`, so
the selector trades one control client for another. Per the card the pass is a refusal regardless of the tail
client's count, and `basis-inert` is the verdict because `2 < 14`.

## The whole family, per pitch pair and per radius

`exact` counts are boards; `error` is mean per-board per-cell error over that pair's `9` origins at the radius.

| client | pitch pair | radius `0` exact / error | radius `0.6` exact / error |
|---|---|---|---|
| `console_tv_v4` | identity | `0` / `0.228310` | `0` / `0.240858` |
| | both-axes `(1.017, 1.007)` | **`2`** / **`0.220793`** | `0` / `0.237858` |
| | `u` only `(1.017, 1.000)` | `1` / `0.224552` | `0` / `0.240612` |
| | `v` only `(1.000, 1.007)` | `1` / `0.224862` | `0` / `0.238509` |
| `mobile_dark_v4` | identity | `10` / `0.066879` | `1` / `0.160965` |
| | both-axes | `7` / `0.067584` | `1` / `0.160847` |
| | `u` only | `6` / `0.072785` | `0` / `0.164119` |
| | `v` only | **`15`** / **`0.063154`** | `1` / `0.158729` |
| `mobile_light_v4` | identity | `24` / `0.087600` | `0` / `0.168771` |
| | both-axes | **`43`** / `0.086800` | `0` / `0.166242` |
| | `u` only | `33` / **`0.085433`** | `0` / `0.168888` |
| | `v` only | `26` / `0.089267` | `0` / `0.166038` |

Three readings the table forces:

1. **The pitch term is real and it is the right term.** At the stage's own origin, scaling lifts
   `mobile_light_v4` `24 -> 43` and `mobile_dark_v4` `10 -> 15`, and lowers the tail client's error to
   `0.221` from `0.228`. A one-cell origin shift is strictly worse everywhere (`0.238` to `0.169` error, `0`
   to `1` exact), which is why EXP-107's translation ladder reached nothing.
2. **The two clients want different axes.** `mobile_light_v4` prefers both axes (`43`), `mobile_dark_v4`
   prefers `v` alone (`15`) and is *damaged* by `u` alone (`6`, below its `10`). The anisotropy is per client,
   as EXP-107's probe found (`u` ratio `1.7%` against `v` `0.7%` on the tail client). A selector that cannot
   see which client it is looking at must average those preferences, and averaging is exactly the
   `10 -> 2` failure.
3. **The tail client's two recoveries are its near boards.** Both reached boards have stage displacements of
   `0.116` and `0.125` cells, and both are recovered at radius `0` by the pitch pairs - one by all three
   non-identity pairs, one by `both-axes` alone. That is precisely the mechanism the cause probe predicted,
   operating on precisely the population it named: the `15` boards whose origin was already within a quarter
   cell. Thirteen of those fifteen are not recovered because their per-board pitch error falls between the
   ladder's rungs.

## The capacity bound, measured

The falloff instrument reads the same read at the granted lattice displaced by a fraction of a cell on both
axes at once:

| client | `0` | `0.03` | `0.06` | `0.12` | `0.25` |
|---|---|---|---|---|---|
| `console_tv_v4` | `106` | `76` | `5` | `0` | `0` |
| `mobile_dark_v4` | `44` | `23` | `0` | `0` | `0` |
| `mobile_light_v4` | `150` | `144` | `28` | `0` | `0` |

Exactness survives `0.03` cells and is gone by `0.12`, on every client. So a candidate family must resolve
roughly `0.03`-`0.06` cells to keep half its exactness - and the admitted family's origin rung is `0.6`, ten to
twenty times coarser. A `0.15`-cell grid over the same two-dimensional window would carry `11 x 11 x 4 = 484`
placements, which the card priced at `21,400` s and refused; even that grid would be `2.5`-`5x` too coarse.

This is the finding the pass was built to reach, and it is a bound on the *family*, not on the client: no
discrete candidate set of affordable size can be exact on boards whose truth is unknown to a twentieth of a
cell, because exactness is a threshold event and a grid samples the threshold.

## What the refusal says, and what it does not

It says:

- The pitch correction is the right **direction**: it lowers error on all three clients at the stage origin and
  lifts two of them to more exact boards. Do not read this pass as "pitch is not the term".
- It does not buy exactness on the tail client: `2` of `145` against a bar of `14`, and both recoveries are
  boards already inside a quarter cell.
- The binding constraint is **resolution**: exactness needs a placement within `0.03`-`0.06` cells, and the
  admitted family resolves `0.6`. The residual is a capacity bound on discrete families.
- The selector is refuted as a mechanism at this family: it regresses `mobile_dark_v4` `10 -> 2` because the
  three clients want different axes and it cannot tell them apart.

It does not say:

- That the client is unrecoverable, or that its occupancy is an information deficit - EXP-107 measured `106` of
  `145` exact at the granted lattice, and this pass confirms it.
- That a continuous estimator is closed *by this measurement*. It is closed by the record (EXP-095's pooled
  affine map, EXP-038's ridge), not by this card, and this card's falloff curve is the first measurement of the
  resolution any such estimator would have to reach.
- Anything about populations outside the `200`-group census, seed `20261026`, `36`-placement family and
  `444` representable boards.

**No product claim follows.** EXP-107's ladder, thresholds and verdict are untouched; the granted read
(`396` of `444` at `0.001025`), `read103b-unadmitted`, the `26.417x` wall and the `166` captures are unchanged.

## The next object

The measurement points at exactly one of three doors, and it names which: **the information source**, not the
frame. A continuous estimator of the basis is what the `0.03`-cell resolution demands and is closed; a
client-conditioned selector would fix the `10 -> 2` failure and needs an input the product does not have at
inference (client identity), so it would have to be declared as a new source with its own justification; and a
product claim that scopes per client is the remaining honest route. What this card rules out is a bigger
discrete family: `484` placements is `21,400` s and still five times too coarse.

## Reproducing

```
.venv/Scripts/python.exe -X utf8 scripts/run_bounded.py --memory-mib 3072 --wall-seconds 3900 \
  --work-items 446 --receipt runs/exp108-job-r1.json -- '.venv\Scripts\python.exe' -X utf8 \
  scripts/exp108_basis_span.py --card-commit ff69641 --declared-ceiling 3900 \
  --output runs/exp108/report-r1.json
```

The committed copy of the machine report is [exp108-basis-span-r1.json](exp108-basis-span-r1.json).
