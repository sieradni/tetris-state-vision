# EXP-056 - attributing the joint head's loss: the lattice, not the head

**Verdict: the declared primary arm loses, and the loss is the stage lattice.** A ghost-aware
`30 -> 4` head with uniform weights reads **`28`** locked errors at the M55 stage lattice against the
fixed true-lattice read's **`16`** and r6's **`25`** - `lose` on the card's own rule, and the card's
`>= 25` negative fires. But the same population, the same folds, the same thirty local colour
features and a **`30 -> 3`** head with uniform weights read **`8` locked errors and `22/28`
locked-exact and `22/28` joint-exact at the true lattice**, against the fixed read's `16` and
`19/28`. The weighting and the lattice interact: at the true lattice uniform beats inverse `8` to
`34`; at the stage lattice inverse beats uniform `25` to `31`. The ghost class is a minority of the
r6 false actives (`15` of `67`, `22.4%`), and the active-vs-locked distinction is present in the
cell's own patch at the stage lattice (mean per-fold AUC `0.928`, pooled `0.939`, shuffled control
`0.498`). **The joint head is not the residual; the deployable lattice is.** The granted-lattice
number is a diagnostic, never a shipped reader.

## What was run

`scripts/joint_layer_read.py` was extended after r6 with an eight-arm grid on the fixed `2,986`-cell
anchored population of the `28` v3 training-mix boards: `{stage, true} lattice x {3, 4} classes x
{inverse, uniform} weights`, leave-one-ancestry-group-out over the same `12` groups, `300`-step
LBFGS, seed `20261126`, per-fold standardization and clip `+-8`. The `4`-class label is
`empty/locked/active/ghost`; active takes precedence where a resting active piece coincides with its
ghost. The `3`-class arms keep r6's declaration (ghost scored as empty). The **`stage_3_inverse`**
arm is r6 and must reproduce it before any new number is written: all `11` reproduction gates pass
(locked `25`, active `22/67/13`, legacy false-on-empty `60`, false-on-locked `7`, exact `23`,
joint-exact `15`, the `[[2581,1,60],[16,286,7],[12,1,22]]` confusion, fixed `309/16/0` and fixed-stage
`32`), with the committed `28/28` feature hashes, label equality, the fixed logits' `4.98e-7` maximum
difference and the `0.329292`-cell stage mean intact.

Receipt `runs/joint-layer-read-r8-job.json` at clean head
`174104fe6991c224025c368a08f55a2c0e5dd48b`, `git_dirty: false`, `passed`, exit `0`, `49.103` s, peak
`411,205,632` B; artifact `runs/joint-layer-read-r8.json`. The first attempt
(`runs/joint-layer-read-r7-job.json`) failed on an undefined name before any fit (`18.855` s, exit
`1`) and is retained.

## The eight arms

Locked errors are `predicted locked != anchored locked` on the `2,986` cells. Active `P`/`R` are
against the `35` scored active cells. `forbidden` is locked cells called active (the AGENTS outcome).
Exact and joint-exact are of `28` boards, over each board's scored cells.

| arm | lattice | classes | weights | locked errors (FP/FN) | active P | active R | forbidden | exact | joint exact |
|---|---|---|---|---|---|---|---|---|---|
| `stage_3_inverse` (= r6) | stage | 3 | inverse | `25` (`2`/`23`) | `0.247` | `0.629` | `7` | `23/28` | `15/28` |
| `stage_3_uniform` | stage | 3 | uniform | `31` (`2`/`29`) | `0.463` | `0.714` | `12` | `24/28` | `19/28` |
| `stage_4_inverse` | stage | 4 | inverse | `32` (`3`/`29`) | `0.214` | `0.429` | `1` | `23/28` | `14/28` |
| `stage_4_uniform` (primary) | stage | 4 | uniform | `28` (`0`/`28`) | `0.564` | `0.629` | `11` | `25/28` | `17/28` |
| `true_3_inverse` (= r3) | true | 3 | inverse | `34` (`12`/`22`) | `0.476` | `0.571` | `22` | `16/28` | `16/28` |
| `true_3_uniform` | true | 3 | uniform | **`8`** (`7`/`1`) | **`0.966`** | **`0.800`** | `1` | **`22/28`** | **`22/28`** |
| `true_4_inverse` | true | 4 | inverse | `34` (`12`/`22`) | `0.476` | `0.571` | `22` | `16/28` | `13/28` |
| `true_4_uniform` | true | 4 | uniform | `11` (`10`/`1`) | `0.957` | `0.629` | `1` | `19/28` | `15/28` |

Three readings carry the attribution.

1. **The lattice, not the head.** `true_3_uniform` and `stage_3_uniform` are the same head, features
   and weights; only the sampled basis differs. They read `8` and `31` locked errors - a `23`-error
   swing - and `22/28` against `24/28` exact (the stage arm's fewer, differently clustered errors
   give it the higher exact count despite `23` more cell errors). The fixed read moves `16 -> 32` on
   the same pair, so the sensitivity is the lattice's, not the learned head's.
2. **The weighting is conditional on the lattice.** At the true lattice uniform cuts `34 -> 8` and
   forbidden `22 -> 1`; at the stage lattice the same change goes `25 -> 31` and `7 -> 12`. The
   inference-weighted head over-predicts active on locked cells when the features are clean
   (`22` forbidden at the true lattice); the uniform head trades it for locked cells read empty when
   the features are displaced. Neither weighting is a fix for the lattice.
3. **The ghost class is real but minority.** r6's `67` false actives split `45` on plain empty, `15`
   on ghost cells and `7` on truly locked cells. The ghost class recovers `15/28` ghost cells at the
   stage lattice, but it also calls `188` empty cells ghost (`0` at the true lattice), and the
   primary's locked errors are `28`, worse than r6's `25`. The ghost layer is a required output and
   an identifiable class; it is not where the `16`-error gap lives.

## The ghost decomposition of r6

`runs/joint-layer-read-r6.json`'s `67` false actives are, by truth layer:

| layer | false actives | share |
|---|---|---|
| plain empty | `45` | `67.2%` |
| ghost | `15` | `22.4%` |
| locked | `7` | `10.4%` |

The r6 record's "`60` false on empty" is the plain-empty and ghost rows together, because the `3`-class
declaration forced ghost ink into the empty class. The "broad, not local" statement survives: the
`45` plain-empty cells are not a footprint bleed, and the `15` ghost cells sit where the drop
projection is. The ghost confound was real but it is not the majority of the loss.

## Is the layer distinction in the cell's own patch?

A declared diagnostic: the same thirty local statistics, a binary logistic fit leave-one-group-out
over the same `12` groups, restricted to the two layers named. The ranking statistic is the mean
per-fold AUC over folds holding both classes (V-056/V-091), with the pooled AUC beside it; the
shuffled-label control permutes the labels across the same cells.

| probe | lattice | positive / negative | defined folds | mean fold AUC | pooled AUC | accuracy at 0.5 | shuffled control |
|---|---|---|---|---|---|---|---|
| active vs locked | stage | `35` / `309` | `7` | **`0.928`** | `0.939` | `0.910` | `0.498` |
| ghost vs locked | stage | `28` / `309` | `5` | `0.966` | `0.950` | `0.908` | `0.491` |
| active vs ghost | stage | `35` / `28` | `5` | `1.000` | `0.987` | `0.937` | `0.617` |
| active vs locked | true | `35` / `309` | `7` | `0.683` | `0.896` | `0.974` | `0.546` |
| ghost vs locked | true | `28` / `309` | `5` | `1.000` | `1.000` | `1.000` | `0.432` |
| active vs ghost | true | `35` / `28` | `5` | `1.000` | `1.000` | `1.000` | `0.537` |

The stage active-vs-locked probe is well above chance, so **the thirty-feature support is not the
wall**: the layer cue is in the cell's patch even after the stage lattice. The true-lattice
active-vs-locked mean fold AUC is the unstable one (`3`-positive folds give `0.0` and `0.284`), so its
pooled `0.896` and accuracy `0.974` are the honest summary of that arm; the diagnostic is not used to
rank lattices. The active-vs-ghost shuffled control (`0.617`) is outside the declared `[0.45, 0.55]`
band: with `35` positives over `9` folds of `3`-`6` cells it is a noisy null, and it does not
challenge the probe's `1.000`.

## Where the stage errors are

The stage cost is not the population's mean displacement. `training-20261031-v0` carries `25` of the
fixed read's `32` stage errors and `25` of the primary head's `28`, while its committed mean
displacement is `0.172` cells - below the `0.329` population mean. `training-20261030-v1` (`5.086`
cells displacement) carries `2`, and `24` boards carry `0`. The failing board's committed cell spacing is `12.8` px (the
population spans `11.8`-`17.8` px), with a `480x480` raster, `source: grid`, `wall_support 0.0` and cell uniformity
`0.897`; the same stage lattice breaks the fixed read there, so the failure is in the sampled basis or its interaction
with the appearance, not in the head. The ghost over-prediction
also concentrates on two boards (`training-20261030-v0` and `-v2`, `60` predicted ghost each with `0`
true ghost); both have `0` locked errors, so it is a layer-read defect, not the locked loss.

## Prediction, recorded as missed

Registered before the run: r6's false actives split `20`-`28` on ghost; the primary reads `17`-`23`
locked errors with active recall `<= 0.50`; `stage_3_uniform` lands within `2` of the primary; the
true active-vs-locked mean AUC is `0.70`-`0.85`, the stage value `0.60`-`0.80`, controls in
`[0.45, 0.55]`.

Measured: ghost `15`; primary `28` with recall `0.629`; the uniform 3-class stage arm `31` (`3` from
the primary); true active-vs-locked mean `0.683` (pooled `0.896`) and stage `0.928`; two of three
controls in the band, the active-vs-ghost control `0.617` out. **Five of the six numeric clauses
missed; the qualitative attribution held** - the lattice dominates, the ghost is minority, and the
local features are informative. The card is not edited.

## What this settles, and what it does not

- **Settled for this population:** a linear per-cell softmax over the same thirty statistics reads
  the active layer well enough, when the basis is the board's, to beat the fixed locked read
  (`8` vs `16` errors, `22/28` vs `19/28` exact, active `P 0.966` / `R 0.800`). The joint-head
  mechanism is not the binding term.
- **Settled:** the record's abandonment of the r3 pairing was wrong. `true_3_inverse` reproduces
  r3's `34` errors, `P 0.476`/`R 0.571` and `16/28` exactly under the same gates, and the pairing
  uses the fixed population's own `target` cell (the cell the fixed read scores). r3's number was the
  inverse weighting, not an invalid pairing; r4's `352`-error arm remains a genuinely untrained
  pairing and stays abandoned.
- **Not settled:** a *deployable* read. The stage lattice still loses (`25`-`32` errors across the
  four stage arms), the granted-lattice number is oracle geometry, and the exactness gate is not
  reached: `8/2,986 = 0.268%` per cell is still `3.1x` the `0.0871%` requirement, and `28/2,986 =
  0.938%` is `10.8x`. The `22/28` exact boards are a clustered tail, not the independence law's
  prediction.
- **Not settled:** whether a better stage basis, a larger patch, or an appearance-aware sampler
  recovers the stage read. That is the next card, and it is a geometry card: audit the per-board
  stage basis on the failing boards, starting with `training-20261031-v0`, and measure whether the
  error is scale, orientation, or the thin-ink/outline interaction - not another head shape and not
  a new weighting.

## Gates, cost and scope

All `11` r6 reproduction gates, `28/28` feature hashes, label equality, the `4.98e-7` fixed-logit
reproduction and the committed `0.329292` stage mean are green; the primary arm's verdict is written
only after they pass. Cost: `49.103` s, peak `411,205,632` B, `1,200` MiB ceiling, `900` s cap,
`28` work items, one thread, no accelerator, no checkpoint, no corpus or label write.

Scope: this population (`28` v3 training-mix boards, `2,986` anchored cells of `5,600`), this
population's `12` ancestry groups, these thirty local colour statistics, this linear head and this
eight-arm grid. The true-lattice arm is a diagnostic with granted geometry, not a deployed reader;
the fixed statistic remains the teacher and instrument. Not a complete-state result, not a real-image
result, not a deployable-lattice claim.

## Receipts

- Pre-registration: card EXP-056 registered at `3122147`.
- Failed launch retained: `runs/joint-layer-read-r7-job.json` (`failed`, exit `1`, `18.855` s).
- Measurement: `runs/joint-layer-read-r8.json`, receipt `runs/joint-layer-read-r8-job.json`
  (`passed`, exit `0`, clean head `174104f`, `49.103` s, peak `411,205,632` B).
- Control: `runs/joint-layer-read-r6.json` (reproduced exactly by `stage_3_inverse`).
- Abandoned and retained: `runs/joint-layer-read-r3.json` (`true_3_inverse`, reproduced), `r4`
  (untrained model-cell pairing, not used).
