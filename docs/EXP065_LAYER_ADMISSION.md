# EXP-065 - the learned layer head: it reads the layer elsewhere and not on the five disputed cells

Status: **falsified**, and this is the third independent mechanism refused for the same
three residual cells. The learned head clears half of `20261030-v1`'s locked pair, calls
two of `20261035-v2`'s three active cells `locked` at the same true frame, and returns the
read exactly where it started: fixed `3` / exact `26`. The fixed read stays
`3/2,986 = 0.1005%`.

## 1. The question the card fixed

r11 refused the hand ink rule for one measured reason: it cannot tell a locked cell from
an active one, so it clears the `20261030-v1` pair (`2 -> 0`) and also admits
`20261035-v2`'s three real active cells (`1 -> 2`). The record's next object was the one
mechanism that can carry that distinction - a head that models locked and active occupancy
jointly - and EXP-056 measured the layer cue to exist in the same thirty per-cell
statistics (active-vs-locked mean per-fold AUC `0.928`).

Declared rule, committed before any study receipt (`scripts/regime_layer_head.py`): admit
the granted-frame read for a cell iff its strict patch is background (`ink <= 0.15`), its
granted patch is filled (`ink >= 0.35`) - both EXP-064's committed bounds - and the
held-out `3`-class head's granted-frame argmax is `locked` at the `0.0` crossing. The head
is one linear `30 -> 3` softmax over `empty / locked / active` (ghost scored as empty),
fitted by the committed `joint_layer_read.fit_head` with uniform class weights,
leave-one-ancestry-group out over the `12` groups. Three arms: `board_both` (primary, `60`
board-normalised features), `raw_both` (`60` raw features), `board_granted` (`30`
granted-frame features).

## 2. The measurement

Receipt `runs/regime-layer-r14-job.json` (`passed`, exit `0`, `17.568` s, peak
`418,758,656` B, `28` items, one thread, head `2f62ed5`, `git_dirty: false`), report
`runs/regime-layer-r14.json`. Every gate is green before the numbers: `28/28` committed
feature hashes, fixed logit difference `4.98282851424392e-07`, the operative read
`309/16/0`, the stage mean `0.329292` cells, fixed stage `32` / `24`, strict `7` / `25`,
true `16` / `19`, and the committed 4-class head at `28`/`25`/`17`, `8`/`23`/`21`,
`11`/`19`/`15`.

Two receipts precede it and are retained. `runs/regime-layer-r12-job.json` is a
`launch_refused` receipt (exit `1`, `0.129` s, head `32b3bd9`): the runner's V-030 rule
rejects a relative child executable written with forward slashes, so no child started.
`runs/regime-layer-r13-job.json` (`passed`, exit `0`, `19.745` s, peak `419,102,720` B,
head `03ccee8`) carries every decision number to the digit; it was superseded because its
within-board diagnostic divided its accuracy by all anchored cells rather than the
occupied cells it scores (V-299). r14 changes that field only.

The EXP-064 ink rule is recomputed inside the same run as the control and reproduces r11:
`5` admitted, fixed `2`, exact `27`, `2` FP / `0` FN, `20261035-v2` at `2`.

The primary admission admits `3` of `19` differing cells and returns the read unchanged:

| cell | truth | strict ink | granted ink | head class (locked p) | admitted |
|---|---|---|---|---|---|
| `-v1` `42` | locked | `0.0` | `17.370013` | `active` (`0.0`) | no |
| `-v1` `52` | locked | `0.0` | `14.904214` | `locked` (`1.0`) | yes |
| `v35` `172` | active | `0.0` | `18.938047` | `active` (`0.000007`) | no |
| `v35` `182` | active | `0.0` | `18.96656` | `locked` (`1.0`) | yes |
| `v35` `192` | active | `0.0` | `18.948585` | `locked` (`1.0`) | yes |

Read: fixed `3 -> 3`, exact `26 -> 26`, `2` FP / `1` FN, per-board delta
`{-v1: -1, 20261035-v2: +1}`, group `{-v0 0, -v1 1, -v2 0, v35 2}`, `no_regress: false`,
`accepted: false`, `kill: true`. The head gets the layer right where it can see it
(`v35` `172` active at probability `0.999993`) and wrong on the other four disputed cells,
including the one locked cell it refuses and the two active cells it admits.

## 3. The head's own read, and what it says about the cue

| arm | locked errors | exact | locked recall | active recall |
|---|---|---|---|---|
| `raw_both` | `9` | `22` | `0.993528` | `0.800` |
| `board_both` (primary) | `11` | `22` | `0.993528` | `0.742857` |
| `board_granted` | `9` | `21` | `0.993528` | `0.800` |

The layer cue is real and coarse: locked recall is `0.993528` in every arm and refuses
`2` of `309` locked cells, while active recall is `0.74`-`0.80`. Board normalisation does
not help - it costs two locked errors - so the failure is not a palette confound. Used as
a whole read the head is far worse than the fixed statistic (`11` against `3`), which is
why the card allowed it only as an admission gate.

The controls put a number on each ingredient:

| control | admitted | fixed errors | exact | v35 |
|---|---|---|---|---|
| `ink_only` (EXP-064, reproduced) | `5` | `2` | `27` | `2` |
| `layer_only` (no ink test) | `4` | `4` | `25` | `2` |
| `layer_and_ink` (the declared rule) | `3` | `3` | `26` | `2` |

The sensitivity arms show the same shape from a different feature set: `raw_both` admits
`2` and reads `3` / `26`; `board_granted` admits `3` and reads `2` / `27` with `-v1` at
`0` and `20261035-v2` at `2`. Two of three arms do clear the pair. **None** clears it
without paying the active cells, and the arm that clears both `-v1` cells is the one that
drops the strict frame entirely - so the difference on cell `42` is not stable evidence,
it is a feature-set accident.

## 4. Prediction miss, stated

Registered: fixed `3 -> 1`, `-v1` `0`, `-v0` `0`, `-v2` `0`, v35 `1`, exact `27`, no
regression - accepted. Measured: fixed `3`, `-v1` `1`, `-v0` `0`, `-v2` `0`, v35 `2`,
exact `26`, no regression false. The receipt names all five misses
(`prediction.misses = ["fixed_errors", "v1", "v35", "exact", "no_regress"]`). The
registered risk - that the head would pool palettes and call all five cells `locked` -
did not fire either: it split the five `2`/`3` in the opposite direction, and the one
cell it refused is the locked one.

## 5. Why it fails, in the numbers the receipt carries

- **No feature separates the classes on these cells.** Over the `19` differing cells the
  best single-threshold accuracy is `0.894737` (`strict_ink`, `strict_logit`); the head's
  own `locked` and `active` probabilities are at `0.736842` - below the hand features they
  were meant to replace.
- **Within a board, the locked cells sit closer to the active centroid.** On
  `20261030-v1`, whose anchored subset carries `2` locked and `2` active cells, the
  leave-one-out nearest-centroid layer read scores `0.5`: `active` recall `1.0`, `locked`
  recall `0.0`, and both disputed locked cells are called `active`. The board-level layer
  geometry points the wrong way at exactly the cells that matter.
- **The disputed board cannot host the within-board test at all.** `20261035-v2`'s
  anchored subset is `3` occupied cells and `0` locked cells, so a within-board layer
  model is undefined there (`scored: 0`, reason recorded). The only evidence available for
  its three active cells is the cross-board head, which is the mechanism that fails.
- **The raster does not carry the label here.** `locked_alpha` and `active_alpha` are both
  `255` in this board's appearance, the patch sits inside one block face (granted interior
  std `0.0`), and the granted ink of the gains (`14.904214`, `17.370013`) interleaves with
  that of the losses (`18.938047`-`18.96656`). A head that sees only these thirty
  statistics has nothing left to read.

## 6. The wall statement

Three independent mechanisms have now been refused for the same three cells, on the same
population, with the same gates:

1. **patch spread** (EXP-063, r9): `0` of `19` cells admitted - a filled block and paper
   share an interior std of `0.0`.
2. **ink mass against the board's paper** (EXP-064, r11): `5` of `19` admitted, the pair
   clears and `20261035-v2` regresses `1 -> 2`; best separability `0.894737`.
3. **learned locked-vs-active head** (EXP-065, r14): `3` of `19` admitted, the pair clears
   by one cell and `20261035-v2` regresses `1 -> 2`; the head's active recall is `0.743`
   and its within-board layer geometry on `-v1` points the wrong way.

The measured cause is an information bound at this feature set, not a rule miss: the two
classes are separated by the label, not by these thirty local statistics at these cells,
and the only arm that clears both locked cells is the arm that discards the strict frame.
No admissible combination of the committed evidence clears the pair with zero regressions,
so the residual read stays `3/2,986`.

Two scopes are explicit. The population is the `28`-board training mix, so every number
here is a diagnostic and cannot decide a direction (DIRECTION section 7); and the granted
frame is the board's own lattice, so the admission arm is an instrument and a teacher,
never a shipped reader. At `0.1005%` the fixed read is `1.15x` the `0.0871%` structural
requirement, and closing these three cells would not by itself make it a release read.

## 7. What is next

A head that separates these cells would need evidence these statistics do not hold - the
ghost shadow under an active piece is the obvious candidate - and that is a new
*information* claim, requiring its own card, mechanism and invariance argument. It is not
a re-run of this one. The standing model-side object is unchanged: EXP-053 measured the
`240`/`1,024` baseline as an unstable fit rather than a capacity point, so the capacity
ladder has to be re-derived from a converged fit.

## 8. Limits

- One linear head family on thirty local statistics; a nonlinear or structural head is not
  tested here, and no seed spread is reported.
- The head is fitted on the same `28` boards it is scored on, leave-one-group out; the
  population is the training mix.
- `20261035-v2` carries no locked cell in the anchored subset, so its three active cells
  have no within-board test.
- Three feature arms, one fold protocol, one seed per fold.
- r13 is retained as the superseded attempt; its decision numbers equal r14's to the digit
  and only its within-board accuracy field differs (V-299).

## 9. Reproduce

    python scripts/regime_layer_audit.py --output runs/regime-layer-r14.json
    python scripts/run_bounded.py --memory-mib 1200 --wall-seconds 900 --work-items 28 \
      --threads 1 --receipt runs/regime-layer-r14-job.json -- \
      ".venv\Scripts\python.exe" scripts/regime_layer_audit.py \
      --output runs/regime-layer-r14.json

Module digests in the r14 receipt: `scripts/regime_layer_head.py`,
`scripts/regime_layer_audit.py` and the reused `scripts/regime_cell_admission.py`,
`scripts/joint_layer_read.py`, `scripts/regime_threshold.py`,
`scripts/regime_tie_threshold.py`, `scripts/floor_snap.py`,
`scripts/stage_basis_audit.py`, `scripts/pixel_ceiling.py`,
`scripts/column_consensus.py`, `scripts/m48_geometry_read.py`,
`scripts/pixel_query_deciding_read.py`.
