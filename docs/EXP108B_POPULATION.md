# EXP-108b - the basis-spanning family, with the census accounting reconciled

**Verdict: `basis-inert` - the refusal stands, and the control does reproduce the committed baseline.** This pass
re-issues EXP-108's measurement with one thing corrected: how the census is counted. The mechanism, the family,
the bars and the ceiling are unchanged, the control now passes on **both** denominators explicitly, and every
figure below is the sum of its stated parts. EXP-108's report is retained as history with its accounting marked
superseded.

## Which value was wrong, and why

EXP-108 reported the control as `34`/`446` stage and `301`/`446` granted beside a scored census of `444` boards
and per-client granted counts summing to `300`. Read together, those invite `301/444` as the baseline - a number
no instrument can produce. The committed EXP-106 report resolves it:

| | rows | representable | stage exact | granted exact |
|---|---|---|---|---|
| `console_tv_v4` | `146` | `145` | `0` | `106` (of `107` over rows) |
| `mobile_dark_v4` | `150` | `149` | `10` | `44` |
| `mobile_light_v4` | `150` | `150` | `24` | `150` |
| **census** | **`446`** | **`444`** | **`34`** | **`300` (of `301` over rows)** |

The census is `446` rows, of which `444` are representable under the support invariant and `2` are unsupported
truths. **One of those two unsupported truths is granted-exact** - a console board - which is why the granted
count is `301` over all rows and `300` over the `444`. So:

- **`34/444`** stage is correct, and equal to `34/446`, because no stage-exact board is one of the unsupported two.
- **`301` is an all-rows numerator**; against the `444` it is **`300`**. Writing `301/444` is the conflation
  (V-324), and `300` is the value the scored census supports.
- The tail client's denominator is **`145` of its `146` rows**, which is where the bars come from (V-322).

The delivered report's error was therefore not a wrong control: it was **one numerator quoted against two
denominators**. The instrument now carries both, and its admission fails unless all eight control figures, both
denominators and all four per-client sums agree.

## What ran

| | |
|---|---|
| card | `EXP-108b` at `70f5ee0`, replacing `EXP-108` |
| receipt | `runs/exp108b-job-r1.json` - `passed`, exit `0` |
| clock | `977.560` s of a declared `3,900` s wall (`974.873` s inside the instrument, 25% of the ceiling) |
| work | `446` boards, one thread, CPU |
| memory | peak `2,902,179,840` B under a declared `3,072` MiB (`3,221,225,472` B) |
| head | `git_dirty: false` at `70f5ee0` |
| fits | read `93.327` s on `192` boards; selector `11.092` s, `645` parameters, loss `3.088959` |

## The control, on both denominators

| client | rows | representable | stage exact | granted exact | required |
|---|---|---|---|---|---|
| `console_tv_v4` | `146` | `145` | `0` | `106` | `0` / `106` |
| `mobile_dark_v4` | `150` | `149` | `10` | `44` | `10` / `44` |
| `mobile_light_v4` | `150` | `150` | `24` | `150` | `24` / `150` |
| **total** | **`446`** | **`444`** | **`34`** | **`300`** | `34` / `300` |

and over all rows: `34` stage, `301` granted. The instrument's `sums` block reports `446` / `444` / `34` / `300`
and passed. The `2` replay failures are the `2` unsupported truths; on the `444` the count is `0`.

## Per client, at the stage frame

| client | `C` exact (of representable) | family reach | `C` error | best candidate | `S` exact | `S` error | decoded |
|---|---|---|---|---|---|---|---|
| `console_tv_v4` | `0` / `145` | **`2`** | `0.228310` | **`0.164897`** | **`2`** | `0.221724` | `0` -> `6` |
| `mobile_dark_v4` | `10` / `149` | `32` | `0.066879` | `0.037718` | **`2`** | `0.100570` | `10` -> `6` |
| `mobile_light_v4` | `24` / `150` | **`75`** | `0.087600` | `0.062800` | **`44`** | `0.089833` | `24` -> `77` |

The counts sum to the totals they belong to: `2 + 32 + 75 = 109` reached boards of `444`, `2 + 2 + 44 = 48`
selector-exact of `444`, and the control's `0 + 10 + 24 = 34` and `106 + 44 + 150 = 300`.

**No-regression clause, evaluated explicitly:** the tail client recovers `2` boards; `mobile_dark_v4` falls
`10 -> 2` and `mobile_light_v4` rises `24 -> 44`. Because a control client regresses, the pass is a refusal
independently of the bar (`2 < 14`).

## The family, best pitch pair at each declared radius

| client | radius `0` (stage origin): best pair | exact / error | radius `0.6`: best pair | exact / error |
|---|---|---|---|---|
| `console_tv_v4` | both-axes `(1.017, 1.007)` | **`2`** / `0.220793` | any (all tie) | `0` / `0.237858` |
| `mobile_dark_v4` | `v` only `(1.000, 1.007)` | **`15`** / `0.063154` | identity | `1` / `0.158729` |
| `mobile_light_v4` | both-axes | **`43`** / `0.086800` | any (all tie) | `0` / `0.166038` |

The pitch correction works where the origin is already close (`light` `24 -> 43`, `dark` `10 -> 15`, tail error
`0.228310 -> 0.164897`) and is strictly better than any one-cell shift. The clients prefer different axes:
`dark` is damaged by `u` alone (`6`, below its `10`), which is the structural reason the unconditioned selector
regresses it.

## The exactness radius (unchanged, and the bound that decides the card)

| client | `0` | `0.03` | `0.06` | `0.12` | `0.25` |
|---|---|---|---|---|---|
| `console_tv_v4` | `106` | `76` | `5` | `0` | `0` |
| `mobile_dark_v4` | `44` | `23` | `0` | `0` | `0` |
| `mobile_light_v4` | `150` | `144` | `28` | `0` | `0` |

Exactness survives `0.03` cells and is gone by `0.12`, so a family must resolve about a twentieth of a cell
against an admitted rung of `0.6`. The residual is a **capacity bound on discrete families**; a `0.15`-cell grid
is `484` placements at `21,400` s and still `2.5`-`5x` too coarse. `106 + 76 + 5` counts boards of the `145`
representable, and the `150`/`144`/`28` of `light` are counts of its `150`.

## Verdict, scope and what is open

**`basis-inert`.** The mechanism recovers `2` of `145` tail boards, `12` short of the move bar of `14`, and
regresses `mobile_dark_v4` `10 -> 2`. The scale is the right term and the resolution is the binding one.

Scope: the `444` representable boards of the `200`-group census, seed `20261026`, `36` placements plus `5`
falloff steps, `41` placements per board, one read refitted on the committed `192` boards, `30` selector boards,
at a measured `974.873` s and `2,902,179,840` B. Nothing here generalises past those.

Open, unchanged by the reconciliation: a continuous estimator of the basis (what `0.03` cells demands, closed by
EXP-095/EXP-038), client-conditioned selection (needs an inference-time client source the product does not have),
or a per-client product claim. No product claim follows from this pass, and EXP-107's and EXP-108's numbers and
verdicts are untouched.

## Reproducing

```
.venv/Scripts/python.exe -X utf8 scripts/run_bounded.py --memory-mib 3072 --wall-seconds 3900 \
  --work-items 446 --receipt runs/exp108b-job-r1.json -- '.venv\Scripts\python.exe' -X utf8 \
  scripts/exp108_basis_span.py --card-commit 70f5ee0 --declared-ceiling 3900 \
  --output runs/exp108b/report-r1.json
```

The committed copy of the machine report is [exp108b-basis-span-r1.json](exp108b-basis-span-r1.json).

**Correction 2026-11-30 (V-325).** The `decoded` column above is not a recovery: it is compared per client
against the committed stage count, and `mobile_dark_v4`'s `decoded 6` against its stage `10` is a **loss of four
boards**. Read as "the oracle recovers 0 -> 6, 10 -> 6, 24 -> 77" it was wrong twice - those are the client-free
selector's counts, not an oracle's, and one of them regresses. EXP-109 measured the selection route directly: a
geometry-conditioned selector trades dark `10 -> 2` and light `24 -> 3` ([EXP109_SELECTION.md](EXP109_SELECTION.md)).
