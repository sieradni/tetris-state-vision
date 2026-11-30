# EXP-110b - the full record-observable covariate set: the clients are separable, and the rule still does not transfer

**Verdict: `covariate-trades`.** With keypoint spread and the record's colour added - `26` covariates in all, every
one of them computed from the raster and the stage lattice - the selector reads `0`/`8`/`8` exact (`16` of `444`)
against the committed stage's `0`/`10`/`24`. `mobile_dark_v4` falls `10 -> 8` and `mobile_light_v4` falls
`24 -> 8`. It is also worse than the committed read's per-cell error on **all three** clients
(`0.232276`/`0.122081`/`0.155933` against `0.228310`/`0.066879`/`0.087600`).

The interesting part is not that it fails. It is *where* it fails: the mobile pair is **separable** in this
covariate set - `hue_sin` alone puts them `20.778` pooled standard deviations apart (`mobile_dark_v4`
`0.157021 +- 0.030534`, `mobile_light_v4` `-0.491248 +- 0.031852`) - and they want **opposite** axes
(`v-only` `15` for dark, `both-axes` `43` for light). So the closure is not "the information is absent". It is that
**separability is not a rule**: the direction each client needs is learned from that client's own labelled boards,
which is the client identity the pass exists to avoid.

Card `EXP-110b` at `db27a1d`; instrument `scripts/exp110_covariates.py`; contract `tests/test_exp110_card.py`;
receipt `runs/exp110b-job-r2.json` (`passed`, exit `0`, `2,393.641` s of a declared `3,300` s wall, peak
`3,147,169,792` B under a declared `3,840` MiB, `git_dirty: false` at `db27a1d`); report
`runs/exp110b/report-r1.json`, committed as [exp110b-covariates-r1.json](exp110b-covariates-r1.json).

## The census, per client

| client | boards | stage | granted | reach | `S` exact | `S` dec. | `G4` exact | `G4` dec. | `G5` exact | `G5` dec. | oracle `P` |
|---|---|---|---|---|---|---|---|---|---|---|---|
| `console_tv_v4` | `145` | `0` | `106` | `2` | `2` | `6` | `0` | `0` | `0` | `0` | `2` |
| `mobile_dark_v4` | `149` | `10` | `44` | `32` | `2` | `6` | `2` | `9` | **`8`** | `13` | `15` |
| `mobile_light_v4` | `150` | `24` | `150` | `75` | `44` | `77` | `3` | `14` | **`8`** | `18` | `43` |
| **sum** | **`444`** | **`34`** | **`300`** | **`109`** | **`48`** | **`89`** | **`5`** | **`23`** | **`16`** | **`31`** | **`60`** |

Every column sums to the total beneath it (`0+10+24 = 34`, `106+44+150 = 300`, `2+32+75 = 109`, `2+2+44 = 48`,
`6+6+77 = 89`, `0+2+3 = 5`, `0+9+14 = 23`, `0+8+8 = 16`, `0+13+18 = 31`, `2+15+43 = 60`). Control on both
denominators: `34`/`444` stage and `300`/`444` granted, `34`/`446` and `301`/`446` over all rows, per-client rows
`146`/`150`/`150` and representable `145`/`149`/`150`, per-client granted `106`/`44`/`150`; `446` census boards,
`444` representable, and the two replay failures are the two unsupported truths.

Arms `S` (`2`/`2`/`44`) and `G4` (`0`/`2`/`3`) are EXP-109b's, reproduced exactly as the admission requires, so
the only thing that changed between `G4` and `G5` is the covariate set.

## What the instrument printed about the covariates

Mobile gap is the pooled-sd separation between `mobile_dark_v4` and `mobile_light_v4`; console gap between the
console client and the mobile pair. The eight largest mobile gaps:

| covariate | mobile gap | console gap | `mobile_dark_v4` | `mobile_light_v4` | `console_tv_v4` |
|---|---|---|---|---|---|
| `hue_sin` | **`20.778`** | `1.629` | `0.1570` | `-0.4912` | `-0.5465` |
| `hue_cos` | **`4.830`** | `0.022` | `-0.3382` | `-0.6861` | — |
| `blue` | `2.493` | `1.168` | `0.2077` | `0.3011` | — |
| `saturation` | `1.644` | `1.303` | `0.1733` | `0.2757` | — |
| `green` | `1.320` | `1.784` | `0.2184` | `0.2685` | — |
| `luma_mean` | `1.295` | `1.724` | `0.2154` | `0.2647` | — |
| `luma_sd` | `0.940` | `2.259` | `0.1471` | `0.1324` | — |
| `origin_y_share` | `0.865` | `0.923` | `0.8386` | `0.7777` | — |

The `11` geometry covariates of EXP-109b are all below `0.865` on the mobile gap; the `6` spread covariates do not
reach the top eight either. **The colour family is the only one that separates the mobile pair**, and it separates
them decisively - by hue, not by geometry.

## Why separability did not become a rule

- **`G5` learned its population better than `G4` and chose worse.** Training accuracy on the same `30` boards:
  `0.633` (`G5`) against `0.500` (`G4`) and `0.167` (`S`); losses `1.465589` / `2.076243` / `3.088959`. The wider
  covariate set *can* express the training clients' choices.
- **It still displaced the boards it should have left alone.** `G5` moved `121` of `150` light boards and `74` of
  `149` dark boards to radius `0.6`, where light's identity rule holds `24` exact boards and dark's holds `10`.
  Console, separable by aspect and worth `0` either way, went to `0.6` on `122` of `145`.
- **The mapping it needed is per client, not per covariate.** The two mobile clients occupy opposite sides of
  `hue_sin` and want opposite pitch pairs; the training population contains neither client, so no function of the
  covariates fitted there can carry "this skin gets `v-only`". The `8`/`8` it does recover are the near boards, not
  the rule.

So the answer to this pass's question is **no**, with a reason the previous pass could not state: the full
record-observable covariate set **can** tell the clients apart, and a selector trained away from them still cannot
learn what each one needs. The route needs per-client labels - the client identity by another name.

## Scope

Covariates tested across EXP-109b and this pass, all record-observable: image width and height, aspect; the stage
lattice's cell pitch `|u|`/`|v|`, anisotropy, board extent, board position, cell area; the raster's grid-line
peaks against that lattice (offset sd per axis, share found, strength); mean R/G/B, luma mean and sd, saturation,
weighted hue cosine and sine, gradient energy. The stage exposes a lattice and not a keypoint list, so "keypoint
spread" here is the line-peak spread and nothing more. Not tested: per-client temporal context, cross-view
agreement (a different information source, and not available from one frame), and any label-derived quantity.

## The closed arithmetic, re-checked in this pass

- **EXP-109's withdrawal** stands: `docs/EXPERIMENT_CARDS.md` keeps its text under a `####` heading, withdrawn, with
  `EXP-109b` as the governing card (V-326).
- **The `301/444` erratum** stands: `301` is an all-rows numerator and `300` its value on the `444` (V-324); every
  surviving mention in the record names it as wrong, and no document asserts it as a baseline.
- **The corrected premise** stands: `6`/`6`/`77` are the client-free selector's decoded counts, not an oracle's,
  and `mobile_dark_v4`'s `10 -> 6` there is a loss of four boards (V-325). This pass reproduces those same
  `6`/`6`/`77` in arm `S`, so the correction is measured again rather than restated.
- No figure in this pass contradicts any of the three.

## Reproduce

```
.venv/Scripts/python.exe -X utf8 scripts/run_bounded.py --memory-mib 3840 --wall-seconds 3300 \
  --work-items 18000 --price-against runs/exp110-job-r2.json --receipt runs/exp110b-job-r2.json -- \
  '.venv\Scripts\python.exe' scripts/exp110_covariates.py --card-commit=db27a1d \
  --declared-ceiling 3300 --output runs/exp110b/report-r1.json
```

Admission fails before any arm is scored unless the control reproduces on both denominators with every per-client
count and sum closing, `S` reproduces `2`/`2`/`44`, `G4` reproduces `0`/`2`/`3`, and the separability table reports
a non-zero mobile gap. The tail client's `138`/`14`/`69` bars and the `106`/`76`/`5`/`0`/`0` falloff carry no
weight in the verdict: it is decided on regression alone.
