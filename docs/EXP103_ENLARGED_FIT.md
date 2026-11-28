# EXP-103 — read carries: the reader fitted on eight times the training population

**Verdict `read103b-carries`, and it takes two passes to say it honestly.** EXP-103 fitted the reader on `1,535`
training-split boards (`307,000` cells) instead of the committed `192` (`38,400`) and read `398` of
`444` at `0.000968` - then voided itself, because its card required the *stage arm* to reproduce the
committed `34` and that arm is read-dependent: with a refitted reader it reads `42`. EXP-103b re-registered the
same measurement against the control that does not move, the census construction, with every bar fixed before
the re-run, and it is **`read103b-carries`**: **`398` of `444`** exact at `0.000968` per-cell error, against
the committed EXP-102b decode's `315` at `0.003502` - `+83` boards.

The declared verdict held and the declared bound did not: the card predicted `read103b-carries` with
`341 <= E <= 380` and `0.000871 < e_c < 0.003502`, and the arm read `E = 398` - `18` boards above
the bound, at `0.000968`, which is above the requirement as predicted. The card said before the run that it
was a confirmation, because EXP-103's voided pass had already measured the arm; the bound was the one number in
it that was guesswork, and it is recorded as missed.

## 1. Where the fit population came from

The sampler's training split holds `6,912` groups and its development split `1,728` starting at group
`6912`; the fit uses the first `512` groups at three views,
and the receipt asserts `511 < 6912` before a board is
scored. No capture is read - the `166` captures stay `0/166` admissible and untouched - no evaluation board
enters the fit, and the support invariant, which constrains what a decode may return, leaves the evaluation
ceiling where EXP-102b measured it: `444` reachable of `446`, the two excluded truths being
`development-30268021-v1-mobile_dark_v4-v4` and `development-30268135-v1-console_tv_v4-v4`.

The fit population is `1,535` boards and `307,000` cells, not the
`1,536`/`307,200` the first card wrote: one view's granted lattice leaves a cell unknown and is dropped, as
EXP-083/094 drop such views. EXP-103's admission caught the difference before scoring and the correction is
disclosed in its card.

## 2. The measurement

| arm (of `444` reachable boards) | exact | per-cell error | near / far |
|---|---|---|---|
| stage diagnostic, this fit (read-dependent) | `42` | `0.124122` | `42` / `0` |
| thresholded granted, this fit | `381` | `0.001149` | `220` / `161` |
| **exact decode, this fit** | **`398`** | `0.000968` | `228` / `170` |
| committed EXP-102b decode, `192`-board fit | `315` | `0.003502` | `156` / `144` |

Per client, exact boards under the decode: `console_tv_v4` `125` of `145`, `mobile_dark_v4` `123` of `149`, `mobile_light_v4` `150` of `150`. The out-of-fit training-mix
diagnostic (`191` boards): `164` decoded against `156` thresholded - a training-fit
number, which cannot decide anything.

The committed `34` is quoted here as the historical stage number and conditions nothing. That is the finding
EXP-103's void produced: the stage arm is the scored read at the stage lattice, so every committed `34` since
EXP-083 was the same `192`-board read counted again, and a control that moves with the treatment is not a
control. The census construction - `446` boards, `444` reachable,
`2` unsupported truths - is.

## 3. What the enlargement changed

Against this fit's own thresholded read (`381` at `0.001149`), the decoder changed
cells on `29` boards, recovered `17` to exact, broke `0`, and moved the wrong-cell total
`102` -> `86`. Against the committed read at the same decoder, the enlarged fit is worth
`+83` boards. The two terms separate: at this fit the decoder is worth `17` boards
(`+15` was its worth at `192` boards, EXP-102b), and the population is worth `+83` at the same decoder.

## 4. What this decides

`read103b-carries`: `398` of `444` against the `321`, `341` and `367` bars and the committed
`0.000871` requirement, with the error bar `0.003502`.

**What this means.** The fit population is the largest lever measured on this census so far: the committed decode read `315` of `444` at `0.003502` per-cell error, and the same decoder over the same lattice with the reader fitted on `1,535` boards reads **`398`** at `0.000968` - `+83` boards, past the oracle board count by 31 boards and staying above the committed `0.000871` per-cell requirement. **What it decides, and what it does not.** Boards and per-cell error are not interchangeable: the read now gets more boards exactly right than the requirement permits at this error, so the board count alone cannot be read as reaching the gate - the remaining work is per-cell, not per-board. **The priced next step** is the same lever at the scale the corpus allows: the training split holds `6,912` groups and this pass used `512`, so `1,024` and `2,048` groups are priced by identical probe arithmetic and would test whether the curve is still climbing; behind that stand the two owner decisions, the `166` captures (`0/166` admissible) and the product-frame ruling.

## 5. Admissions and execution

Proven inside the receipt before a census board was believed: the protocol control (`446`
boards, `444` reachable, `2` unsupported truths, all
`446` built); the fit population exactly `1,535` boards and `307,000`
cells at the committed read's feature width, disjoint from the census; the decoder returning the truth on every
reachable board given `+12`/`-12` margins (`0` failures on
`444`); the vectorised emitter agreeing with EXP-094's scalar reference on
`400` pairs and the granted read-out equalling the committed `apply_mlp` on
`200` logits, both at `0.0`.

EXP-103b ran at clean head `536e8d3`: `1.51` GiB peak job commit, `793.841` s inside the declared
`1,500` s ceiling, one thread, no trunk training. The fit cache was restored in `0.284` s and the
`64`-unit head fitted in `529.097` s. EXP-103's voided pass ran at `06d251d` in `766.898` s at
`1.51` GiB; its first attempt (`runs/exp103-score-r1-job.json`, `failed`) is retained: its own fit
admission refused `307,000` cells against a card that had written `307,200`, and no board was scored.
