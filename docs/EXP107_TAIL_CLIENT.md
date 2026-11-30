# EXP-107 - the tail client: determinable, but not by a translation

**Verdict: `tail-inert`, with a reach ceiling of `0`.** The control reproduced the committed read exactly, so the
pass is scored. The declared mechanism recovered none of the tail client's `145` boards and regressed both
control clients. The reach instrument, which decides nothing but bounds what any selector over the same ladder
could win, recovered none either - and the cause probe says why in one number: on this client the stage's
detected box has the **wrong pitch**, not the wrong origin. Rotation is exactly zero. A candidate ladder that
only moves the origin cannot repair a basis that is scaled wrong, and the ladder's own faithful verdict is
therefore a refusal of *this family*, not a statement that the client is unreadable.

Card `EXP-107` at `02c6939`, pre-registered before any EXP-107 receipt existed. Instrument
[exp107_tail_client.py](../scripts/exp107_tail_client.py); cause probe
[exp107_cause_probe.py](../scripts/exp107_cause_probe.py); contract test
[test_exp107_card.py](../tests/test_exp107_card.py).

## What ran

| | |
|---|---|
| receipt | `runs/exp107-job-r1.json` - `passed`, exit `0` |
| clock | `1,061.527` s of a declared `3,600` s wall |
| work | `446` boards, one thread, CPU |
| memory | peak `2,996,494,336` B under a declared `3,072` MiB (`3,221,225,472` B) |
| head | `git_dirty: false` at `02c6939` |
| fits | read `87.431` s on `192` boards; selector `8.213` s, `645` parameters, loss `2.011116` (uniform over `13` is `2.564949`) |
| cause probe | `runs/exp107-cause-r2.json` - `passed`, `171.406` s, peak `339,996,672` B, `git_dirty: false` at `2320e03`, output identical board-for-board to `runs/exp107-cause-r1.json` (the first run, whose head had the probe script itself untracked) |

The census is the committed one: `446` boards over `200` development groups x `3` views, `444` representable
under the support invariant, `2` unsupported truths. The two replay failures are exactly those two truths; on the
`444` representable boards the count is `0`, which is the card's admission and is met.

## The control, to the board

`C` is the committed read refitted exactly as EXP-106 refitted it and applied at the stage lattice. It
reproduced the committed figures with no tolerance:

| client | boards | stage exact | stage error | granted exact | granted error |
|---|---|---|---|---|---|
| `console_tv_v4` | `145` | **`0`** | `0.228310` | **`106`** | `0.003172` |
| `mobile_dark_v4` | `149` | **`10`** | `0.066879` | **`44`** | `0.008389` |
| `mobile_light_v4` | `150` | **`24`** | `0.087600` | **`150`** | `0.000000` |
| pooled | `444` | `34` of `446` | `0.126599` | `301` of `446` | `0.003845` |

## The question, answered by per-client measurement

The card asked whether the tail is an **information deficit** - occupancy not determinable from the granted
inputs - or a stage term a declared mechanism can recover. The granted column answers the first half on the
client's own boards: `106` of `145` of the tail client's boards are read **exactly** when the lattice is right,
at `0.003172` per cell. The occupancy is present in the granted inputs. **The tail is not an information
deficit.**

The same column also separates the clients in a way the pooled numbers hid: `mobile_dark_v4` reads only `44` of
`149` (`29.5%`) even at the granted lattice, so *that* client is a read/information term; `mobile_light_v4` reads
`150` of `150`. One client is a frame term, one is a read term, one is solved at the truth - and the tail was
never about the read.

## Reach: the ladder recovers nothing

`R` applies the same read at all `13` declared placements (the stage, and `+/-0.5`, `+/-2`, `+/-8` cells along
each axis). A board counts as reached if it is exact at *some* candidate.

| client | reached | of which at the stage itself | reached beyond the stage |
|---|---|---|---|
| `console_tv_v4` | **`0`** of `145` | `0` | **`0`** |
| `mobile_dark_v4` | `10` of `149` | `10` | **`0`** |
| `mobile_light_v4` | `24` of `150` | `24` | **`0`** |

No board on any client is made exact by any declared translation. The best candidate does halve the error -
`0.227774` at the stage to `0.121918` at the best candidate on the tail client - so the placements are not inert
as perturbations; they simply never cross the exactness boundary.

## The selector: refused, and worse than doing nothing

`S` scores the `13` placements from their per-cell features with a learned encoder (it never sees the read's
output) and reads at the argmax.

| client | `C` exact | `S` exact | `C` error | `S` error | decoded exact (`C` -> `S`) |
|---|---|---|---|---|---|
| `console_tv_v4` | `0` | **`0`** | `0.228310` | **`0.259517`** | `0` -> `0` |
| `mobile_dark_v4` | `10` | **`8`** | `0.066879` | `0.124094` | `10` -> `17` |
| `mobile_light_v4` | `24` | **`22`** | `0.087600` | `0.119867` | `24` -> `50` |

It chose a placement other than the stage on `73` of `145` tail boards (`14` at `0.5`, `23` at `2`, `36` at
`8` cells) and made the read worse on all three clients. Both control clients lost boards, so the card's
no-regression clause is violated and the result is a refusal even before the bar is considered. The one place it
helps is the **decode** (`10 -> 17`, `24 -> 50`), which is the support invariant repairing near-misses, not the
read recovering boards - and it does not help the tail client at all.

The selector's null is not, by itself, evidence that no selector exists: its loss (`2.011116` against `2.564949`
uniform) shows it learned little, and with a reach ceiling of `0` on the primary it could not have won. What the
pass establishes is narrower and harder: **this ladder contains nothing worth selecting.**

## The cause: a scaled basis, not a shifted one

The cause probe measures the stage's basis against the granted one on every board (`446`, including the two
unsupported truths).

| client | pitch error median | p95 | max | within the `0.6%` band | rotation median / p95 |
|---|---|---|---|---|---|
| `console_tv_v4` | **`1.8645%`** | **`52.00%`** | `99.36%` | **`27` of `146`** | `0.0` / `0.0` deg |
| `mobile_dark_v4` | `0.7974%` | `36.61%` | `50.51%` | `58` of `150` | `0.0` / `0.0` |
| `mobile_light_v4` | `0.9524%` | `50.63%` | `99.48%` | `55` of `150` | `0.0` / `0.0` |

Three facts make this the explanation rather than a correlation:

1. **Rotation is exactly zero** at the median and the `p95` on all three clients. The stage is not tilting the
   board; it is finding a differently *sized* rectangle. On the tail client the median pitch ratios are
   `0.983017` along `u` and `0.993072` along `v` - the detected cells are about `1.7%` too small.
2. **A `1.86%` pitch error is a shear, not an offset.** Across `20` rows it accumulates `0.373` cells of
   displacement at the far edge - more than the `0.35`-cell band EXP-106 could sample without relabelling, and
   three times the `d_95` the read needs. No origin shift can remove it, which is why the `27` boards already
   inside the pitch band reach `0` just like the `119` outside it, and why the `15` boards whose *origin* is
   within half a cell also reach `0`.
3. **When the basis is right the ladder works.** On `mobile_light_v4`, `20` of its `24` reached boards are
   inside the pitch band. The mechanism's premise is sound; the tail client violates it.

At the `p95` the detected rectangle is roughly `1.5x` the truth in one axis, and the maximum (`99%`) means the
detector has sometimes locked onto a box of about half or twice the board. This is a **detection failure whose
error is a scale**, and it is the reason a translation family - the only family this card declared - cannot see
it.

## What the refusal does and does not say

It says:

- The tail client's boards are determinable from the granted inputs (`106`/`145` exact at the truth). Do not
  re-open the information question for this client.
- No single-axis translation of the stage's basis at `0.5`, `2` or `8` cells makes any of its boards exact, and
  a measured selector over those placements regresses all three clients.
- The residual is a **pitch** error with zero rotation, `1.86%` at the median and `52%` at the `p95`.

It does not say:

- That the client is unrecoverable. The declared ladder is **single-axis in the origin only** - no diagonal,
  and no candidate that changes pitch or rotation. A family that spans the basis was never tested, and the
  `20`-of-`24` result on the in-band boards of `mobile_light_v4` is exactly the premise that such a family
  would rest on.
- That no selector works. With a reach ceiling of `0` on the primary, the selector's null is uninformative about
  selectivity, and its loss (`2.011116`) says it barely learned.

**No product claim follows.** The frame admission's nulls, the granted read (`396` of `444` at `0.001025`,
EXP-104), `read103b-unadmitted`, the `26.417x` wall and the `166` captures (`0/166`) are unchanged.

## The next object

A candidate set that spans the **basis**: pitch multipliers around the stage's own (`1.00` to `1.06`, which
covers the measured median `1.86%` with margin) crossed with a two-dimensional origin offset, scored by the same
supervised selector. Its declared cost is the number of placements times `~1.9` s per board, and its premise is
the `20`-of-`24` in-band reach. That is a new card, not a re-run of this one: this pass's ladder was
translational by pre-registration, and moving it after seeing the reach would be exactly the threshold move the
record forbids.

## Reproducing

```
.venv/Scripts/python.exe -X utf8 scripts/run_bounded.py --memory-mib 3072 --wall-seconds 3600 \
  --work-items 446 --receipt runs/exp107-job-r1.json -- '.venv\Scripts\python.exe' -X utf8 \
  scripts/exp107_tail_client.py --card-commit 02c6939 --declared-ceiling 3600 \
  --output runs/exp107/report-r1.json
```

The committed copy of the machine report is [exp107-tail-client-r1.json](exp107-tail-client-r1.json); the cause
probe's is [exp107-tail-cause-r1.json](exp107-tail-cause-r1.json).
