# EXP-083 — the pixel channel: the read was never the wall

**Verdict `channel-expands`.** On the held-out client split, a per-cell read of the raster at the true
frame reads **`301` of `446` boards exactly** (`67.5%`) at `0.3845%` per-cell error, and **`10` of the
`15` boards** of the standing deciding population (`66.7%`) at `0.4667%`. The record's previous best
image read was **`0`** exact boards — `0/15` at `0.856333` / `0.882667` / `0.885000` and `0/28` on the
certified population. Two sentences the programme has leaned on are now measured rather than assumed:
`0.54%` is **not** this channel's ceiling (`0.3845%` is measured below it), and the exact-board rate is
**not** the `(1-e)^200` tail (`67.5%` measured against `46.3%` predicted by independence).

The same pass measures what the frame costs, and it is decisive: moving the lattice a **quarter** of a
cell takes the primary reading from `10` exact boards to `1`, and from `0.004667` error to `0.023`. The
deterministic stage's own frame reads `0.074333` with `2` of `15` exact. **The channel is frame-critical
and the frame is the binding term**, which is why EXP-084 prices it.

Run at clean head `afeadfd`, card `EXP-083` at `37c96bb` with its scope note at `afeadfd`; receipt
`runs/exp083-job-r1.json` (`passed`, exit `0`, `719.5` s, `3` GiB declared, `1,400` work items,
`git_dirty: false`); report `runs/exp083/report-r1.json`
(`sha256 cb3cb49322f32d2a6d1024e64c6ae2288e1fc854c2c6d288c61d402523585c1b`), committed here as
[exp083-pixel-channel-r1.json](exp083-pixel-channel-r1.json) whose repository blob digests
`46b23ef07cf802f7c9696141c8dea20c194031c4d785bff4405d74c267e3456a` - the two differ only because
`.gitattributes` normalises line endings on commit, and the JSON content is identical.
`git show HEAD:docs/exp083-pixel-channel-r1.json | sha256sum` reproduces the blob digest, and every
figure below is read from that file.

## 1. The three arms, and what is actually new

| arm | statistic | read-out | why it is here |
|---|---|---|---|
| **A30** | the committed instrument, `pixel_ceiling.cell_features`: a `3x3` grid of interior sRGB means plus interior spread (`30` values) | logistic, ridge `1.0` | the record's own statistic, so the comparison is against the number that defines the "ceiling" |
| **A158** | the same raster sampled harder in the cell's own frame: `7x7` interior means (`147`), the grey step across each of the four cell boundaries (`4`), four neighbour-cell means (`4`), a `9x9` spread (`3`) | the same logistic | does more of the same raster carry less error |
| **A158N** | `A158` | `158 -> 64 -> 1` GELU, `2,000` full-batch Adam steps, lr `1e-3`, seed `20261026` | is a linear read-out the limit |

The read-out is fitted on the **training** split (`64` groups x `3` views = `192` boards, `38,400` cells,
prevalence `0.146823`) at the granted lattice, and applied unchanged to every held-out sampling. No
parameter is fitted on a board it scores.

## 2. The result

**Primary — EXP-045's `15` held-out boards, `3,000` cells, clients `console_tv_v4` / `mobile_dark_v4` /
`mobile_light_v4`:**

| arm | granted: error | granted: F1 at `0.0` | granted: exact | stage: error | stage: exact |
|---|---|---|---|---|---|
| A30 | `0.024667` | `0.935986` | `2` / `15` | `0.085000` | `1` / `15` |
| A158 | `0.026333` | `0.928636` | `2` / `15` | `0.104000` | `0` / `15` |
| **A158N** | **`0.004667`** | **`0.987868`** | **`10` / `15`** | `0.074333` | `2` / `15` |

A158N's granted counts are `570` true positive, `4` false positive, `10` false negative, `2,416` true
negative - `14` wrong cells in `3,000`. By client: `console_tv_v4` `0.004` / `3` of `5`,
`mobile_dark_v4` `0.010` / `2` of `5`, `mobile_light_v4` **`0.000` / `5` of `5`**.

**Census — the first `200` development groups x `3` views, `446` boards, `89,200` cells:**

| arm | error | F1 at `0.0` | exact boards | support-decoded exact |
|---|---|---|---|---|
| A30 | `0.024865` | - | `34` / `446` (`7.6%`) | `185` / `446` (`41.5%`) |
| A158 | `0.032276` | - | `60` / `446` (`13.5%`) | `110` / `446` (`24.7%`) |
| **A158N** | **`0.003845`** | - | **`301` / `446` (`67.5%`)** | **`315` / `446` (`70.6%`)** |

A158N's census counts: `18,323` true positive, `116` false positive, `227` false negative, `70,534` true
negative - `343` wrong cells in `89,200`. By client: `console_tv_v4` `0.003151` / `107` of `146`,
`mobile_dark_v4` `0.008367` / `44` of `150`, `mobile_light_v4` **`0.000000` / `150` of `150`** with no
error at all in `30,000` cells.

## 3. Two things this changes about the programme's arithmetic

**`0.54%` is not a ceiling.** M48's `0.974763` F1 at `0.54%` per-cell error was thirty statistics with a
linear read-out on `28` training-mix boards. The same statistic, fitted on training clients and scored on
unseen clients, reads `0.0249` - `4.6x` worse, which is the transfer cost the record never priced. The
richer statistic with a nonlinear read reaches `0.0038`, i.e. `1.4x` **better** than the number the
record calls the information ceiling. So the ceiling was a read-out limit, not a channel limit.

**Exactness is not a per-cell product.** EXACTNESS_ARITHMETIC and EXP-049 both model a board as `200`
independent bits, so `0.3845%` per-cell error implies `(1-e)^200 = 46.3%` exact boards. The measurement
is `67.5%`, `21` points higher, because the read is exactly right on whole boards - and on one held-out
client on *all* of them. The independence model is therefore **pessimistic at the low-error end**, which
is the end the release gate lives at, and the record's `(1-e)^200` statements about what a given
per-cell error buys have to be replaced by the measured curve.

## 4. The frame, which is the binding term

The read at the stage lattice, on the same boards and weights: `0.074333` and `2` of `15` exact. The
declared displacement sweep (origin moved `d` cells along `+u` and along `+v`, same basis) reads:

| `d` (cells) | error, `+u` | exact, `+u` | error, `+v` | exact, `+v` |
|---|---|---|---|---|
| `0.00` | `0.004667` | `10` | - | - |
| `0.25` | `0.023000` | `1` | `0.039667` | `0` |
| `0.50` | `0.096000` | `0` | `0.099667` | `0` |
| `1.00` | `0.108000` | `0` | `0.069667` | `0` |
| `1.50` | `0.164333` | `0` | `0.126000` | `0` |
| `2.50` | `0.209333` | `0` | `0.143667` | `0` |

`d_90` is `0.0` by the card's rule (a `10%` relative band around a `0.47%` baseline is a fifth of a
point wide), so the informative statement is the raw one: **nine of ten exact boards are lost by a
quarter cell**, and no displacement at or beyond half a cell returns a single one. Support decoding does
not rescue it either - `10` decoded exact at `d = 0`, `4` at `0.25`, `0` beyond.

The deterministic stage reads `1.695` cells on these clients (V-249) and `1.911` for the recovered frame
of EXP-080. At the measured tolerance that is roughly **`7x`** too far out, and the exactness it costs is
the whole gap between `67.5%` and the bar.

## 5. Controls and validity

- **Shuffle control.** The same estimator fitted on within-board permuted labels reads `0.193333`
  (A30) and `0.193333` (A158) against an empty-predictor baseline of `0.146823`; the winning arm is
  `0.188666` better than the shuffled fit (`floor 0.096823`, minimum gap `0.10`). **Collapsed.**
- **Frame monotonicity.** Every arm is strictly better at the granted lattice than at the stage's
  (`0.0247` vs `0.085`, `0.0263` vs `0.104`, `0.0047` vs `0.0743`), so no arm is reading the frame
  rather than the cells.
- **Decode gates.** `truth_supported`, `noise_reproduced` and `decoded_supported` are all true for every
  arm on the primary population - the `15` truth boards are all reachable, `+/-1e3` margins around each
  truth reproduce it, and every decoded board is valid.
- **The branch margin is thin and must be said so.** `e* = 0.004667` clears the card's expansion bar of
  `0.004860` by `0.000193`. The *exact-board* evidence - `301` of `446` where the record had `0` - is the
  robust part of this result; the per-cell crossing of the bar is not.

## 6. What this does not claim, and the gap this pass leaves

- **It is not a product number.** The granted frame is label-derived; FRAME_ADMISSIBILITY still records
  that no admissible product frame exists, and nothing here changes that. What changed is that the frame
  is now the *only* term between this read and the gate, instead of one of two unexplained ones.
- **It is synthetic.** `v4b` development clients, not the `166` captures; the real-domain question is
  untouched and still the owner's.
- **It does not separate feature richness from nonlinearity.** The card declared three arms, and the
  winning one changes both the statistic *and* the read-out, so `A158N`'s gain cannot be attributed to
  the richer sampling alone. `A30` through the same network is the cheap separator and is not run here;
  a card may not be widened after its values exist, so it is named as the next card rather than added.
- **The decoded gain is small and concentrated in the weak arms.** Support decoding adds `3.1` points on
  the census (`301` to `315`) and `7` boards on A30 (`2` to `9`), and changes `0` cells on A158N's
  primary reading. At `0.38%` error the residual is not constraint-visible - the same conclusion EXP-082
  reached at `11.5%`, from the other side.

## 7. Rerun

```
.venv/Scripts/python.exe scripts/run_bounded.py --memory-mib 3072 --wall-seconds 5400 --work-items 1400 \
  --receipt runs/exp083-job-r1.json -- ".venv\Scripts\python.exe" scripts/exp083_pixel_channel.py \
  --output runs/exp083/report-r1.json
```

The features are procedural from seeds and are never stored; the report carries the fit population's
board count, cell count, prevalence and feature digests, every arm's counts at both lattices, the
per-client blocks, the six-branch decode gates, the shuffle control and the full sweep. No checkpoint,
corpus, label, threshold or committed read moved in this pass.
