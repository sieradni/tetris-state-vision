# EXP-060 - the far tie-break, and the 23 px registration kill

Receipt `runs/regime-audit-r4-job.json` (`passed`, exit `0`, `16.266` s, peak
`417,763,328` B, `28` work items, `--threads 1`, `git_head 0033f97`,
`git_dirty: false`); report `runs/regime-audit-r4.json`; instrument
`scripts/regime_registration_audit.py`; module `scripts/regime_tie_threshold.py`.
Baseline is the committed r3 artifact `runs/regime-audit-r3.json` and its receipt
`runs/regime-audit-r3-job.json` (`passed`, `42.039` s, `417,775,616` B).

The read reproduced r3 before it moved anything: `28/28` boards' features equal,
fixed logit max-abs difference `4.98282851424392e-07`, strict `7` / `25/28`,
stage `32` / `24/28`, true `16` / `19/28`, head `8` / `23/28` / `21/28`.

## 1. The far tie-break is accepted: fixed 5 -> 3

The committed calibration (`regime_threshold.select_thresholds`, EXP-059) fits a
`0.05` grid to the *other* three 23 px boards and breaks the fit tie to the
threshold **closest to zero**. `regime_tie_threshold.select_thresholds_far` keeps
the grid and the leave-one-board-out fit and breaks the same tie to the **largest**
threshold. On r4 every one of the three targets selects `1.5` from its fit tie
(`fit_tie_count` `22` / `25` / `22`), not the `9.35` / `9.35` / `1.45` the card
predicted.

| | r3 candidate | r4 far tie | delta |
|---|---|---|---|
| fixed errors | `5` | `3` | `-2` |
| fixed FP / FN | `3` / `2` | `1` / `2` | `-2` / `0` |
| fixed exact | `25/28` | `26/28` | `+1` |
| head errors | `8` | `8` | `0` |
| head exact | `23/28` | `23/28` | `0` |
| head joint | `21/28` | `21/28` | `0` |
| per-board regressions | - | `0` | none |

The two cleared cells are exactly the `20261030-v2` active pair at
`+0.393559` / `+0.407509`; the `-v2` target-local oracle `0.45` also gives `0`
there, and the admitted general rule selects `1.5` and gives `0` as well, so the
`0.45` question is **answered without the oracle**: `v2_admitted_rule_selects_045`
is `false`, `v2_admitted_rule_selects` is `1.5`, `v2_general_target_errors` is `0`.
`0.45` is *not* selectable by an admitted, non-board-specific rule, and it does not
need to be.

**Prediction miss.** The card predicted thresholds `9.35` / `9.35` / `1.45` and a
fixed read of `4` (`1` FP / `3` FN). Measured: `1.5` / `1.5` / `1.5`, fixed `3`
(`1` FP / `2` FN), exact `26`. The far-member *prediction* was wrong; the candidate
it belongs to passed its own acceptance rule. Recorded as a miss, not as a support.

**Field-level caveat.** The report's `verdict.per_board_delta` prints
`{"training-20261030-v2": -2, "training-20261035-v2": -2}`. The per-board tables
in the same artifact read `20261030-v2` `2 -> 0` and `20261035-v2` `1 -> 1`
(`20261035-v2`'s `33` at `9.232493` survives `1.5`), so the true delta is `-2` on
`-v2` and `0` on `20261035-v2`; the total `5 -> 3` is consistent only with that.
The subtotal field is a reporting defect in the instrument, recorded here rather
than repaired by silently re-running a closed receipt. Every figure in this
document and the addenda is taken from the per-board tables and the
`verdict.before`/`after` blocks, not from that field.

## 2. The three remaining fixed errors are structural, not calibration

- `20261030-v1` `42/52`: two locked false negatives.
- `20261035-v2` `33`: one stage-basis empty false positive at `9.232493`.
- everything else: zero.

No threshold in the band clears the `-v1` pair (their logits are `-10.619449` and
the true cells `+2.918732` / `+7.369772` are read on the *wrong lattice*) and none
clears the `33` without taking the `-v2` pair back. The fixed read is
`3/2,986 = 0.1005%` (`1.15x` the `0.0871%` release requirement); the head stays
`8/2,986 = 0.2679%` (`3.08x`) and remains diagnostic only.

## 3. Object one - `-v1`'s displaced lattice is a near-tie, not a clear win

The detector's winning frame is `left 111 / right 289 / top 30 / bottom 386`,
spacing `17.799999999999972`, from source `grid` on a board whose appearance is
`grid:false, border:false` (`no_grid`). Scored with the detector's own `score_box`
objective, the true-basis frame is `94.675926 / 268.879630 / 122.698225 / 471.100592`:

| term | winner | true frame |
|---|---|---|
| score | `1.297856` | `1.375646` |
| wall support | `0.0` | `0.0` |
| grid alignment | - | `0.085794` |
| cell uniformity | `0.959355` | `0.998124` |
| stack containment | `0.495991` | `0.583455` |

The true frame **outscores the winner by `0.077790` in absolute terms**, which is
`-0.059937` relative to the winner - inside the `0.10` near-tie band, so the
scoring rule does not prefer the wrong grid; the wrong grid is preferred only
because the true frame was never generated. `raster_candidate` is `false`
(no board-generic raster-only generator places it), `wall_support_guard` is
`false` (no wall support to guard on), and `correctable` is `false`.

**Correction (EXP-061).** The counts `21` near-ties and `5` flips above were
produced by the r4 instrument's rule `near_tie = relative <= 0.10`, which admits any
margin in the true frame's favour however large (margins down to `-0.518873`). The
declared band is on the absolute margin, `|relative| <= 0.10`; under it the corrected
counts are `9` near-ties and `2` flips (`20261030-v1`, `20261035-v2`), and
`correctable_boards` is still empty. The substantive claim is unaffected and now proven
from code: `score_box` is additive and higher wins (`scored.sort(key=-score)`), the
audit's `margin` is `winner - true`, and both true frames genuinely outscore their
winners (`-0.077790` and `-0.005070`). Only the "near-tie" label was wrong.

Across the 23 px group the displaced lattice is not a single-board accident:
`training-20261031-v0` (`-0.179447`, relative `-0.117879`), `20261031-v1` and
`20261031-v2` also flip to a false frame; `near_tie_boards` lists `21` of `28`
boards and `flip_boards` lists `5`. **`correctable_boards` is empty**: zero of the
`28` boards' true frames are selectable by the admitted detectors, so no admitted,
non-board-specific guard exists that would flip any of them back.

## 4. Object two - `20261035-v2`'s x phase is not placeable

`v35_x_offset_cells = +1.907372`. The column fit is rejected with the committed
reason "the edge phase sits outside the drawing band: not resolvable from block
edges": `5` blocks, left phase `0.074458`, right phase `0.074770`, left spread
`0.058072`, right spread `0.038625`. Every block left is `0.0602` except one at
`0.1325`; the phase is pinned to the *drawn rect*, not to the frame. There is no
quantity here that a frame-level rule could read, and `x_correction.applied` is
`false` with `columns: 0`.

The v35 true frame scores `1.393477` against `1.388407`, relative `-0.003652` -
the tightest near-tie on the population and the clearest evidence that the
residual is *registration of the candidate set*, not of the score.

## 5. Measured kill, with the discriminators

The kill is that neither registration object is correctable under the admitted
rule, and this is discriminated from the competing stories by number:

- **pitch / scale.** Detected spacings are `17.8` (`-v1`) and `16.6` (v35) against
  true `17.420370` / `16.531250`, i.e. within `0.2` px. The stage/true pitch ratios
  are `0.975869`-`1.013233` and the origin offsets `(+0.937068, +4.885190)` /
  `(+1.907372, -0.029976)`; the failure is origin, not pitch.
- **aperture versus stroke.** `appearance` is `grid:false, border:false` on both
  boards, and `skin` is `no_grid`; the detector nevertheless synthesises a `grid`
  candidate. `grid_alignment` for the true frame is `0.085794` / `0.064417`, so
  there is no ink edge to read either.
- **ink appearance.** The `-v0`/`-v2` pair shares exactly the detected `u/v`
  (`17.2` / `17.35`) and the appearance block with `-v1`, yet reads `walls` (and,
  at strict, `2` vs `2` vs `0`); identical ink does not reproduce the flip.
- **fold refit.** `group_stage_features_equal` is `true` on all four 23 px boards
  and the fixed per-board `0/2/2/1` equals the stage read, so no fold refit moves
  these boards at all; the head's `0/2/0/0 -> 2/2/2/1` is its own redistribution.
- **edge / clamp.** All fourteen error patches are unclamped and `96+` px from the
  raster edge, so neither edge behaviour nor clamping touches them.

What the numbers implicate is the **candidate generator**: the admitted detectors
emit a content-driven `grid` frame at a displaced origin and never emit the
true-basis frame, while the scoring rule already prefers the true frame on both
boards. The neighbouring assumption to follow is therefore the generator's
frame-origin coverage, not pitch, aperture, ink, folds or clamping. No new head,
weighting or capacity arm is proposed; the granted-lattice head stays diagnostic.
