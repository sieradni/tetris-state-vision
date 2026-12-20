# Clean confidence verdict on real screenshots: why it refuses clean video frames and what would make it useful (2026-12-20)

This report investigates why the `clean-confidence-r5` envelope refuses every clean
real screenshot of the video-match r1/r2 sets even though the structural read is exact on
all 52 frames. It records measured causes, counterfactual gate removals under the
unchanged model, and the changes needed before the verdict can accept clean real frames
without weakening the zero-false-confident rule. No parser or confidence rule was changed
in this pass. Read-only analysis: [analysis.json](evidence/clean-confidence-real-screenshots/analysis.json),
bounded receipt [analysis-job.json](evidence/clean-confidence-real-screenshots/analysis-job.json)
(`git_dirty: false`, clean HEAD `580de38`, passed, `3.815` s), log
[analysis.log](evidence/clean-confidence-real-screenshots/analysis.log). Scripts:
`scripts/analyze_confidence_real_screens.py` and `scripts/probe_confidence_gates.py`.

## What the verdict does on the 52 exact video frames

The stored clean readings at `885f704` are `20/20` exact (r1,
[after.json](evidence/video-match-r1/after.json)) and `32/32` exact (r2,
[after-refined.json](evidence/video-match-r2/after-refined.json)). Every frame is
refused:

| Gate reason | r1 (20) | r2 (32) | Combined (52) |
|---|---:|---:|---:|
| `envelope-gate:occlusion-boundary` | 20 | 32 | 52 |
| `envelope-gate:active-missing` | 4 | 8 | 12 |
| `envelope-gate:ghost-missing` | 4 | 8 | 12 |

No other gate fires. The 12 active/ghost-missing frames are exactly the frames whose
agent-read labels have no active piece and no ghost (`active`/`ghost` `piece: None`):
`t085_R`, `t160_L`, `t160_R`, `t200_R` (r1) and `t015_R`, `t075_R`, `t100_R`, `t215_R`,
`t300_L`, `t300_R`, `t330_R`, `t410_R` (r2). The read reports `absent` and is exact on all
12.

## Cause 1: the occlusion-boundary feature counts a translucent REPLAY banner, not lost cells

All 52 frames carry the fixed TETR.IO `REPLAY` banner across the top-right of the
playfield. The off-grid feature measures `offgrid_run_max_cells` `3.519`-`4.359` and
`offgrid_long_runs` `5`-`22` (gate: run `> 2.75` cells with `>= 3` long runs, or `>= 16`
long runs). The pixel probe localizes those runs on three frames:

| Frame | Board box (px) | Top off-grid run | Cells | Overlay cells marked |
|---|---|---|---:|---:|
| `t015_L` | x `293..527`, y `95..562` | y `107`, x `427..527` | `4.274` | 0 |
| `t015_R` | x `144..379`, y `96..562` | y `107`, x `278..379` | `4.298` | 0 |
| `t215_L` | x `306..539`, y `96..564` | y `126`, x `457..539` | `3.519` | 0 |

These are the banner's horizontal edges and glyph block, inside the board box and off the
cell lattice. `_overlay_cell_mask` returns no cells on all three frames: it needs a large
flat opaque rectangular region (`center_std < 1.5`, `fill > 0.97`, at least `22` cells of
area, two off-grid borders), and the narrow tinted banner with text does not match. The
parser therefore keeps reading the cells under the banner with the normal cell classifier
and does so correctly, including `t215_L`, whose top row has occupied cells at columns 0,
1 and 9. In other words the feature is doing what it was defined to do - it detects a real
non-grid overlay crossing the playfield - but the gate assumes any such overlay threatens
the read, while here the overlay is translucent enough for the read to stay exact on all
52 frames.

One exact clean calibration row already shows the same shape:
`cal2_clean_20_a76e5aca` (identity, `pitch_px` `25.37`, exact) has run max `4.297`,
`12` long runs and is refused by `occlusion-boundary`.

## Cause 2: active/ghost absence is a normal clean state, but only failures show it in calibration

The r5 calibration population (150 clean-state rows) contains no exact row with a missing
active piece:

| `active_present` | `ghost_present` | Rows | Exact | Inexact | Gated | Transform kinds |
|---|---|---:|---:|---:|---:|---|
| 0 | 0 | 11 | 0 | 11 | 11 | blur 4, perspective 7 |
| 0 | 1 | 5 | 0 | 5 | 5 | blur 1, occlusion 1, pad 1, perspective 1, rotate 1 |
| 1 | 0 | 24 | 17 | 7 | 15 | downscale 5, blur 3, identity 3, JPEG 4, pad 3, perspective 3, rotate 3 |
| 1 | 1 | 110 | 89 | 21 | 53 | downscale 16, blur 12, identity 18, JPEG 17, occlusion 8, pad 12, perspective 10, rotate 17 |

Every calibration row with `active_present = 0` is a degraded failure and is also gated by
another condition. So the presence flags are not measuring "is the read wrong"; they
measure "did the parser find a piece", and in the calibration population a missing active
only happens in failures. The model reflects that: the 12 clean video frames with no
active/ghost have `failure_probability` `0.945`-`0.990`, while the 40 active-present video
frames have median `0.371` and `38/40` below the `0.58` threshold.

## Naive gate removal breaks the no-false-confidence rule

Counterfactual verdicts with the unchanged `clean-confidence-r5` features, model,
threshold `0.58` and all other gates:

| Dataset (rows with features / exact) | Current accepted / false | Drop active-missing only | Drop ghost-missing only | Drop occlusion-boundary | Drop occlusion + active + ghost missing |
|---|---:|---:|---:|---:|---:|
| calibration-r2 (150 / 106) | 66 / 0 | 66 / 0 | 67 / **1** | 78 / **4** | 79 / **5** |
| video-r1 (20 / 20) | 0 / 0 | 0 / 0 | 0 / 0 | 16 / 0 | 16 / 0 |
| video-r2 (32 / 32) | 0 / 0 | 0 / 0 | 0 / 0 | 22 / 0 | 22 / 0 |
| holdout-r1 (32 / 24) | 11 / 0 | 11 / 0 | 11 / 0 | 16 / **2** | 16 / **2** |
| robustness-r1 (30 / 30) | 10 / 0 | 10 / 0 | 10 / 0 | 13 / 0 | 13 / 0 |
| independent-r2 (30 / 28) | 15 / 0 | 15 / 0 | 16 / 0 | 22 / **2** | 23 / **2** |
| independent-r3 (10 / 10) | 2 / 0 | 2 / 0 | 2 / 0 | 2 / 0 | 2 / 0 |
| holdout-r2 (34 of 36 / 19) | 8 / 0 | 8 / 0 | 10 / 0 | 13 / **5** | 15 / **5** |

Values are accepted frames / false-confident frames at clean HEAD `580de38` with stored
r5 features. `holdout-r2` has 34 frames with stored confidence features; two of 36 have
no clean lattice and therefore no feature row.

- Removing only `occlusion-boundary` admits false-confident frames on every population
  that contains occlusions or degraded grid evidence: calibration-r2 `cal2_2_b11850_occ`,
  `cal2_8_8fe9e3_down`, `cal2_8_8fe9e3_occ`, `cal2_c_7_5420d4_down`; holdout-r1
  `hold_blur40_050612`, `hold_occ_d_201529`; independent-r2's two frozen-label errata
  `20260909_215858`, `20261013_211305`; holdout-r2 `h2_clean_3_09215858`,
  `h2_jpeg_2_09215858`, `h2_blur_2_13211305`, `h2_occlude_3_09215858`,
  `h2_theme_pad_square`.
- `ghost-missing` is load-bearing on the current model: dropping it admits the calibration
  JPEG frame `cal2_0_935b03_jpeg` (false-confident, active present, ghost absent,
  `uniform_patch_fraction` `0.125`). Dropping it also accepts two more exact frames on
  holdout-r2, which is not enough to justify removing it.
- `active-missing` alone changes no verdict on any of the seven stored populations with
  the current model and threshold. It is redundant here, but it should be replaced along
  with the model refit, not removed alone while the probability still maps absence to
  failure.
- Even with both occlusion and presence gates removed, the unchanged probability still
  refuses 4/20 r1 and 10/32 r2 frames (`uncertain`, not accepted). The feature
  standardization was fitted on calibration-r2 (pitch mean `45.6` px, video pitch
  `~23.4` px; absence only in failures), so the score itself is not calibrated for this
  real-screenshot population.

## What would make the verdict useful on clean real screenshots

The zero-false-confident rule is kept: no frame may be accepted unless the evidence that
the read is exact is measured, and every acceptance stays at zero observed accepted error
on a population not used to fit the rule. Three changes are needed together.

1. **Replace the overlay-presence feature with an overlay-consequence feature.** The
   useful quantity is not "a non-grid strong edge exists inside the board box", but "an
   overlay covers cells whose occupancy evidence is no longer readable". The parser
   already computes per-cell features, class margins and `_overlay_cell_mask`. Extend the
   cell pass to report which playfield cells are covered by a detected non-grid overlay
   region and whether each such cell is still classified with adequate margin (or is
   cleanly empty/colored through the translucent layer). Refuse when any covered cell is
   ambiguous, and report those cells as unknown rather than empty; accept when the
   overlay is translucent over readable cells and all other state is consistent. For the
   REPLAY banner this makes the current 52 frames measurable by cell evidence instead of
   by banner edges. The gate must still refuse opaque occlusions and any cell whose
   evidence is lost.
2. **Make absence a supported state, not a failure cue.** Add a consistency feature that
   measures whether the read leaves unexplained coloured evidence in the active/ghost
   zone (for example, coloured cells above the locked skyline or outside the panel, hold
   and queue regions) when the active piece is reported absent. A clean between-pieces
   frame has no such evidence; a missed active piece does. Replace the raw
   `active_present`/`ghost_present` gates and coefficients with this evidence-supported
   absence feature, and keep refusing absent active with partial unexplained evidence.
   Keep `ghost-missing` for active-present frames until that feature is measured.
3. **Calibrate on a population that includes clean real screenshots with banners and
   absent pieces, then validate prospectively.** Calibration-r2 has no exact active-absent
   row and only one exact identity row with banner-sized off-grid runs. A revised fit must
   include clean real screenshots with those normal conditions, refit the standardised
   logistic model and gates, and then be scored once on a fresh frozen blind real-screenshot
   set before any accepted coverage is claimed. Existing load-bearing gates
   (`compression-low-sharpness`, `rotation-ambiguity`, `clipped-edge`, `perspective`,
   `blur-support`, `downscale-grid-aliasing`, `queue-missing`, and the opaque-overlay part
   of the occlusion gate) stay unless a new measurement shows they are redundant.

The target for a useful verdict is the same zero accepted error, but with clean real
frames that carry a translucent banner and no active/ghost accepted on cell evidence. The
counterfactual shows simply widening the current gates cannot do it: it buys acceptance
by admitting confident errors on occluded, blurred, downscaled and JPEG frames.

## Limits

- This is a feature-and-gate investigation on stored reports; no parser, feature or rule
  was changed, and no new parser run was done on the 52 frames. The counterfactuals apply
  the unchanged `clean-confidence-r5` model to the stored r5 feature rows.
- The pixel probe covers three representative frames (`t015_L`, `t015_R`, `t215_L`); the
  `52/52` gate counts and feature values cover all 52 video frames from their stored
  reports.
- Proposed features 1 and 2 are not implemented or measured yet. They need a new
  calibration collection, regression tests and a fresh blind real-screenshot validation
  before the confidence verdict can accept clean real frames.
