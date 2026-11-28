# EXP-095 — the bound widened, and the map still reads `0` of `446`

**Verdict `joint-refused`, control reproduced exactly — and this time the refusal decides.**
One feed-forward affine regression, no candidate set and no score, read **`0` of `446`** exact boards at
`16.458` cells of mean displacement, against the deterministic stage's `34` and `1.954` and the granted
lattice's `301` and `0.000`. It was worse than the stage it was given as a prior on `386` of the `446`
boards and more than `10` cells off on `298`. Its own fit population moved `4.154410` -> `3.780314` cells
(`0.37` of a cell, `9.0%`) while its loss halved, so the schedule fit something the census does not
reward.

Run at clean head `f9fd61e`; card `EXP-095` at `f9fd61e` (replacing `EXP-094` at `7783e55`); receipts
`runs/exp094-pop-r1.json` (population, reused), `runs/exp095-fit-c1..c5.json` (fit, five chunks) and
`runs/exp095-score-r1.json` (`passed`, exit `0`, `327.0` s, `1.28` GiB peak job commit,
`git_dirty: false`); report `runs/exp095/report-r1.json`. The instrument is
`scripts/exp094_frame_regression.py` run as three bounded stages, so the report's `card` header still
reads the card it was written for; its `card_commit` (`f9fd61e`) and `replaces` block name `EXP-095`.

## 1. The measurement

| arm | exact / `446` | per-cell error | mean displacement (cells) |
|---|---|---|---|
| stage (control) | `34` | `0.126491` | `1.954009` |
| **joint** | **`0`** | `0.229518` | `16.458035` |
| granted (control) | `301` | `0.003845` | `0.000000` |

Per client, exact boards `stage` -> `joint`: `console_tv_v4` `0` -> `0` of `146`, `mobile_dark_v4`
`10` -> `0` of `150`, `mobile_light_v4` `24` -> `0` of `150`. The joint displacement distribution is a
displacement, not a near miss: median `19.118055`, `p95` `32.13318`, maximum `36.070186`, minimum
`0.118224` - `298` boards beyond `10` cells, against a stage median of `0.159682` and `p95` `7.999833`.
The training-mix diagnostic is the same shape: stage `4`, joint `3`, granted `139` of `192`, mean
displacement `3.733781` -> `3.920169`, joint worse on `100` of the `191` readable boards there.

## 2. Why this refusal decides, where EXP-092's could not

EXP-092 refused the same architecture while `541` of `1,535` fit targets and `75` of `446` census targets
lay outside its `X` in `[0.7, 1.5]` bound, so its loss was trained against unreachable answers (V-314).
This card changed that one thing: `X` in `[0, 3]`, shift `+/- 30` cells. The outside-clip count fell to
**`95` of `1,535`** fit targets and **`17` of `446`** census targets, and the census got `2.9x` worse, not
better - `5.597819` -> `16.458035` cells. The bound was therefore not what made the map fail, and widening
the answer space moved the compromise rather than dissolving it.

The part that never needed the bound decides it on its own: on the `251` near boards - where **`0`**
targets fall outside the bound, and where the stage reads `34` - the map read **`0`**, exactly as it did
under the old clip. A map that gives up every board the prior already read within `0.25` cells, with its
answer space wide enough to hold `94%` of its own supervision, has not been censored by its output.

## 3. The failure mode, measured

The predicted basis is wrong, not merely the origin. In the declared parameterisation the last three
coordinates are `10 (X - I)`:

- the third basis entry has median **`10.9188`** and `|d2| > 1` on **`82.7%`** of boards - a predicted
  pitch of roughly twice the stage's in one direction, up to `23.612`;
- the other two basis entries stay near zero (medians `0.026` and `0.0362`, maxima `0.044` and `0.076`);
- the origin moves too: `origin_u` median `11.9622`, maximum `25.111`, inside the `+/- 30` shift;
- and every magnitude tracks the error - correlation `0.8934` with `|d1... d0|`, `0.8516` with `|d2|`,
  `0.8466` with the in-plane origin - so the displacement is the predicted frame being wrong, read cell
  for cell.

That is what a globally pooled `~53k`-parameter map does when the target is a geometric transform: it can
explain away loss by moving and scaling, and on this population it settled on a frame that is `9%`-`100%`
off the grid. It is not a generalisation gap in the usual sense either - the training-mix slice, drawn
from the same groups the fit saw, is also worse than the stage (`3.920169` against `3.733781`).

## 4. What it refuses, and what still stands

It refuses the mechanism this card named: **one joint per-board feed-forward estimate, globally pooled,
with no discrete grid decision**, from a `192 x 192` canvas and the stage's lattice as a prior at `~53k`
parameters and `3,000` steps. EXP-090 admitted a joint estimate *that can change grid*; this card's
continuous six-coordinate output cannot express a grid change except as a large basis deviation, and the
fit used it as one. Whether the frame needs a selection step is therefore still open, and the answer this
card gives is narrower than "selection or nothing": the continuous pooled map is refused, so a frame card
that survives must either decide a grid discretely or supervise the basis differently.

Still standing: the granted lattice's `301` of `446` as the ceiling and instrument, the stage's `34` and
`1.954` as the standing frame, `d_95 = 0.064` cells as the requirement, and EXP-090's decomposition
(`98` origin, `88` basis, `coupled`). Nothing here reprices the read at `356`-`380` of `446`, and nothing
here touches the exact decoder.

## 5. Execution, and why its shape changed nothing

Three bounded stages at `f9fd61e`, all `git_dirty: false`: population reused from the cache built at
`7783e55` (`1,215.444` s, `512` groups, `resumed: false`), fit `2,916.589` s in five `600`-step chunks
(`889.093`, `498.087`, `521.055`, `507.581`, `500.773` s), score `324.037` s; `4,456.07` s in total,
`1.28` GiB peak, one thread, CPU. The chunking is not a parameter: the net, the Adam state, the batch
generator's bit-generator state and the step counter are checkpointed, and a `2 + 2` chunked smoke fit
reproduced a single-chunk fit to six decimals (`first_loss 1.220986`, `last_loss 3.279789`,
`3.162855` -> `3.134748`). The uninterrupted predecessor reached step `2,130` of `3,000` before its
ceiling, at the same per-step losses this run recorded at steps `250`/`500`/`750`/`1,000`/`1,250`, so the
schedule that produced these weights is the schedule the card registered.

## 6. What this does not claim

Not that the frame is unrecoverable, and not that a frame estimate must select among candidates: one
continuous pooled map at one budget is refused. Not a product or real-capture result, and no product
frame: the granted lattice is label-derived and `docs/FRAME_ADMISSIBILITY.md` still records that no
admissible product frame exists. The `166` real captures (`0/166` admissible) and the product-frame ruling
remain the owner's, and nothing in this pass speaks to either.
