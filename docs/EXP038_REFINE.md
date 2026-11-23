# EXP-038 - the per-board basis refinement does not transfer

**Verdict: `refined-fails`, margin `0.362814`.** A per-board correction fitted on the training mix
lowers its own training error and then destroys the held-out read: `0.847703 -> 0.504889`, with the
per-cell error rising `0.063 -> 0.185667`. The identity arm reproduced `0.847703` exactly, so the
run is admissible and the failure is the candidate's, not the instrument's.

Aggregate: [docs/evidence/exp038-refine/result.json](evidence/exp038-refine/result.json).
Receipts: `runs/exp038-fit-r4-job.json` and `runs/exp038-read-r3-job.json`, both admitted from the same
clean tree at `4a9a6f6`; `runs/exp038-read-r1-job.json` is the superseded broadcast bug.

## What was fitted, and where

Thirty-six training-mix boards - no held-out board, split or client among them, asserted from the
enumerated rows - and eleven label-free features (the stage basis, the anchor block counts, the image
scale) into a two-output ridge (`lambda = 1.0`, declared on the card) for the correction in cells.
On its own data the rule works: RMSE `3.761328 -> 2.183322` cells. That is the only place it works.

## Why it fell short

The fit learned the *scale* of the training mix's basis error, not a per-board signal. On the fifteen
held-out boards it predicts a mean correction of `3.993308` cells while the measured offsets average
`1.685133` - a `2.369728x` overshoot - and `11` of `15` held-out boards have a true offset under `2`
cells. The shift therefore injects error into boards that the stage had all but right: the four
boards over `2` cells keep most of their offset, six predictions point the right way, and the read
collapses. The correction is not a function of the features a client exposes; that is what EXP-037
measured when it found `61.3%` of the squared error inside a client, and it is now measured again as
a transfer failure rather than a decomposition.

## What this settles

- The per-client term (EXP-037) and the per-board *cross-board regression* (EXP-038) are both refused
  on held-out measurement. Nothing about the stage's basis error is predictable from basis or scale
  features shared across boards.
- The demoted canonicalizer is not resurrected by adding features: its information problem is the
  cross-board fit itself.
- The standing cited read remains `0.847703`; no card may propose another cross-board regression of
  this error without a new decomposition that shows the signal exists at the new feature set.

## The one next hypothesis

**Per-board self-consistency refinement.** Estimate each board's shift from that board's own raster -
a MAP over a fixed `+-1`-cell grid, scored by the reader's occupancy likelihood - with the grid and
steps fixed on the card and validated on the training mix, never on held-out. It is the only shape
the two refusals leave open: per-board information, no cross-client transfer, no new features.
Target: hold the `0.063`-cell read and halve the offset of the four boards over `2` cells.

## Caveats

Synthetic generators only, one checkpoint (`runs/exp026-fit`, `a9fcba2c...`), one raster per board,
one seed. The correction is a declared ridge; its `2,100` s budget was not exceeded (`fit` `~46` s,
`read` `~18` s).
