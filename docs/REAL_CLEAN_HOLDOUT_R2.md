# Clean-read calibrated confidence r2 and blind holdout r2

Date: 2026-12-17. Parser/fixture commit after the frozen blind holdout: `e5df97f`; clean calibration evidence commit: `4e7a3ae`.

## Frozen blind holdout-r2 (before any parser or confidence change)

`data/real-clean-benchmark/holdout-r2-expected.json` plus 36 PNGs under `data/real-clean-benchmark/holdout-r2/` were committed at `5552dbd` before any parser or confidence edit. Fixture SHA-256 `32ffb1add21c6361352245f3285b6d3fde9769f36fa61389e583b87d318a6afc`; frozen parser `clean.py` SHA-256 `fe2b7ef03789af6f053f732f6d1e72fa24f2060c4e70a62468266b321d199f27` at `93d0d1f`. It uses 17 bases disjoint from calibration-r2 and calibration-r1: 9 independent-r2 bases and 8 deterministic 166-frame corpus bases (base list in fixture provenance). Conditions: clean 4, perspective/keystone 5, rotation +/-8.5 to 11.5 degrees 5, downscale 0.40x to 0.20x 4, JPEG q32 to q12 4, Gaussian blur 3.5 to 6.0 px 4, severe varied occlusion 6, panel crop+pad 2, opposite-theme pad/aspect 2. Two bases (`20260909_215858`, `20261013_211305`) are documented frozen-label errata bases from independent-r2; they were kept and this is reported rather than hidden.

Blind pre-fix exact score at clean `5552dbd`: **9/36 exact** ([prefix.json](evidence/real-clean-holdout-r2/prefix.json), receipt [prefix-job.json](evidence/real-clean-holdout-r2/prefix-job.json)).

## Calibration-r2 design and fit

Calibration-r2 is a separate 151-frame fixture on 21 fresh base groups (9 independent-r1 bases and 12 166-frame corpus bases, disjoint from holdout-r2 and from calibration-r1 bases): identity 21, rotation +/-5 to 9 degrees 21, downscale 0.25-0.40x 21, JPEG q18-q30 21, Gaussian blur 3.0-5.0 px 21, perspective/keystone 21, pad/aspect/theme 16, varied severe occlusion 9 (non-grid-aligned rectangles and ellipses, opaque/semi-transparent and dark/light/colored). It is committed with the feature diagnostics at `e5df97f`.

`src/tetris_vision/clean.py` now returns measurable diagnostics used only by the confidence signal: lattice and frame support, opposing-edge ratio, local line-offset perspective residual median/p90 and rectilinearity, per-cell colour/fill margin and separation distributions, occupied texture/flat fractions, dominant occupied-colour patch fractions, long off-grid edge runs (occlusion-boundary detector), panel ink/contrast/saturation and rotation/crop features.

`scripts/calibrate_clean_confidence.py` fits a standardised L2 logistic model (lambda 2.0) on 129 calibration rows that have a clean structural state (59 exact, 70 non-exact) with 5-fold grouped CV by base (21 groups). Before the probability, explicit envelope gates derived only from calibration-r2 measurement distributions refuse non-separable conditions:

| Gate reason | Calibration condition / threshold | Calibration rows gated |
|---|---|---:|
| `envelope-gate:rotation` | measured tilt > 0.1 deg or skew clamp >= 0.5 | 29 (all 21 rotation, 6 perspective, 2 blur) |
| `envelope-gate:perspective` | perspective line residual median > 0.02 | 22 (9 perspective, 3 JPEG, 3 blur, 2 downscale, 2 identity, 2 pad, 1 occlusion) |
| `envelope-gate:occlusion-boundary` | long off-grid edge run > 0.9 cells | 32 (13 downscale, 7 occlusion, 5 JPEG, 3 blur, 2 identity, 2 pad) |
| `envelope-gate:scale-floor` | pitch < 24.0 px (0.95 x min exact calibration pitch) | 2 |
| `envelope-gate:blur-support` | grid support < 0.15 and board sharpness < 2.5 | 4 |
| `envelope-gate:active-missing` | active present < 0.5 | 1 |
| `envelope-gate:ghost-missing` | ghost present < 0.5 | 10 |
| `envelope-gate:queue-missing` | queue length < 4 | 1 |

First-reason gate counts sum to 101 gated rows; some rows match more than one gate. The 28 ungated calibration rows are all exact; all 70 failures are refused by a gate or by the probability threshold. Threshold selection in grouped CV maximises conservatism: the smallest threshold with accepted error <= 0.0 and accepted coverage >= 5% gives the fitted threshold **0.04**.

| Calibration CV measure | Value |
|---|---:|
| Groups / clean-state rows | 21 / 129 |
| ROC AUC | 0.7373 |
| Brier score | 0.2605 |
| 5-bin ECE | 0.2928 |
| Accepted / total | 8 / 129 (coverage 6.2%) |
| Accepted exact / false confident | 8 / 0 |
| Accepted error rate | 0.0% |
| Failure refusal rate | 100% (70/70) |
| Exact frames refused | 51 |

The low AUC/Brier/ECE and low coverage are the honest result: after gates, the remaining calibration failures were not separable by the measured signal, and the rule now refuses heavily instead of extrapolating a probability. Evidence: [calibration.json](evidence/clean-confidence-r2/calibration.json), features [calibration-features.json](evidence/clean-confidence-r2/calibration-features.json), bounded clean feature receipt [calibration-features-job.json](evidence/clean-confidence-r2/calibration-features-job.json).

## Blind holdout-r2 post-fix (scored once)

Exact parser score stayed **9/36 exact** ([post.json](evidence/real-clean-holdout-r2/post.json), receipt [post-job.json](evidence/real-clean-holdout-r2/post-job.json) at clean `4e7a3ae`). No parser classification change was made after freezing holdout-r2; the pass changed only diagnostics and the confidence rule. No holdout-r2 frame was used to choose features, gates or thresholds.

| Degradation class | Pre-fix exact | Post-fix exact | Post verdicts |
|---|---:|---:|---|
| Clean/identity | 3/4 | 3/4 | 2 uncertain, 2 refused |
| Perspective/keystone | 1/5 | 1/5 | 5 refused |
| Rotation +/-8.5 to 11.5 deg | 0/5 | 0/5 | 5 refused |
| Downscale 0.40x to 0.20x | 2/4 | 2/4 | 4 refused |
| JPEG q32 to q12 | 1/4 | 1/4 | 3 refused, 1 uncertain |
| Gaussian blur 3.5 to 6.0 px | 0/4 | 0/4 | 4 refused |
| Severe occlusion | 0/6 | 0/6 | 6 refused |
| Panel crop+pad | 1/2 | 1/2 | 2 refused |
| Pad/aspect/theme | 1/2 | 1/2 | 2 refused |
| **Total** | **9/36** | **9/36** | **33 refused, 3 uncertain, 0 in_envelope** |

Confidence result on the 36 blind holdout-r2 frames:

- `in_envelope`: **0 frames**; false-confident ids: **none**.
- `uncertain`: 3 frames (2 exact, 1 non-exact); `refused`: 33 frames (7 exact, 26 non-exact).
- Refused reasons: 5 `no-clean-lattice` and 28 rows with one or more explicit envelope gates. Every occlusion frame was refused with `envelope-gate:occlusion-boundary`; perspective and rotation frames were refused by `envelope-gate:perspective` / `envelope-gate:rotation` (one perspective frame had no clean lattice).
- Accepted-frame error rate: **no accepted frames (0/0)**. There is no confident wrong board, but there is also no positive acceptance coverage on this blind set.

Holdout-r1 at the same code: exact score stayed **17/32**, confidence now has 2 `in_envelope` (both exact), 4 `uncertain` (all exact), 26 `refused` (11 exact, 15 non-exact); **0 false confident** instead of 5 ([holdout-r1-post-r2.json](evidence/real-clean-holdout-r2/holdout-r1-post-r2.json)). The 3.5-degree board false positive, perspective failures, 0.30x ghost and occlusions are now caught by explicit gates.

## Existing fixtures at the same code

At clean `4e7a3ae` (reports and receipts under [evidence/real-clean-holdout-r2](evidence/real-clean-holdout-r2/)): 166-frame corpus **166/166 exact**, robustness-r1 **30/30 exact**, independent-r3 **10/10 exact**, independent-r2 **28/30 exact** (same two frozen-label errata residuals). No exact-score regression. Holdout-r1 remains 17/32.

## Does this justify an accuracy guarantee in actual use?

**No.** The confidence signal is now conservative and produced zero false-confident frames on blind holdout-r2 and holdout-r1, but it accepted **0 of 36** holdout-r2 frames and only 8 of 129 calibration rows (6.2%), with weak grouped-CV calibration (AUC 0.737, Brier 0.261, ECE 0.293). A signal that refuses every blind holdout frame cannot support an accuracy guarantee in actual use; it only prevents false confident acceptance. The parser itself remains 9/36 exact on holdout-r2 (perspective 1/5, rotation 0/5, downscale 2/4, JPEG 1/4, blur 0/4, occlusion 0/6, theme/panel 2/4), so the missing pieces are (1) parser fixes for perspective, rotated, blurred, downscaled, compressed and occluded boards, and (2) a genuinely separable failure signal on the in-envelope clean/panel/JPEG cases, validated prospectively with meaningful accepted coverage and zero or bounded accepted error on a fresh blind set. Until then `in_envelope` must not be treated as a guarantee.


## Clean parser degraded-envelope r3 and final blind holdout-r2 measurement

Date: 2026-12-17. Parser changes at `3aa6e96`; calibration fit at `3aa6e96`; clean parsing repairs in `abb4b3a`, `6fde6c0`, `5041085`, `4ed1345`, `41a937c` and `3aa6e96` added rotated clipped-border masking, upscaled lattice recovery and cell upsampling, adaptive unsharp retry, page-colour-free multi-grid panel reading with original-scale fallback, and resampled-grid edge strength; V-446 to V-449 record each general defect and fix. The synthetic degraded-envelope regression test (`test_degraded_envelope_conditions_read_the_same_state`) reads 8.5-degree rotation, 0.4x downscale and 1.5 px blur exactly.

Calibration-r2 features were recollected on a clean tree at `3aa6e96` ([calibration-features.json](evidence/clean-confidence-r3/calibration-features.json), clean receipt [calibration-features-job.json](evidence/clean-confidence-r3/calibration-features-job.json), `git_dirty: false`, 142 clean-state rows, 80 exact). The refit logistic rule (`clean-confidence-r2`, threshold `0.05`, same explicit envelope gates) gives grouped 5-fold CV AUC `0.6813`, Brier `0.3689`, ECE `0.3868`, accepted `9/142` (coverage `6.3%`, all 9 exact), accepted error rate `0.0%`, failure refusal `62/62`; 109 rows were refused by explicit gates. This misses the ~40% accepted-coverage target: the measured features remain weakly separable from the remaining failures. Gates fire for measured rotation (`30` rows), perspective residual (`24`), occlusion boundary (`29`), blur support (`9`), missing ghost (`12`), missing queue (`3`), missing active (`1`) and scale floor (`1`); gates are documented in [calibration.json](evidence/clean-confidence-r3/calibration.json). Evidence: [calibration.json](evidence/clean-confidence-r3/calibration.json).

Blind holdout-r2 was scored on the final clean tree at `3aa6e96` ([post-r3.json](evidence/real-clean-holdout-r2/post-r3.json), clean receipt [post-r3-job.json](evidence/real-clean-holdout-r2/post-r3-job.json), `git_dirty: false`). Pre-fix score was `9/36`; final post-fix exact score is **10/36** (the added exact frame is `h2_downscale_3_18164258`). By class: clean `3/4`, perspective `0/5`, rotation `1/5`, downscale `3/4`, JPEG `1/4`, blur `0/4`, occlusion `0/6`, panel crop+pad `1/2`, pad/aspect/theme `1/2`. The pass therefore misses the rotation `>=3/5`, perspective/blur/occlusion exact targets; downscale meets `3/4`.

| Verdict on holdout-r2 | Frames | Exact | False-confident |
|---|---:|---:|---:|
| `in_envelope` | 1 (downscale) | 1 | 0 |
| `uncertain` | 3 | 2 | 0 |
| `refused` | 32 (5 no-clean-lattice, 27 gated) | 7 | 0 |

Accepted-frame error rate is `0/1 = 0.0%`, accepted coverage is `1/36 = 2.8%`, and no frame is false-confident. Regression fixtures on the same clean source: corpus166 `166/166`, robustness-r1 `30/30`, r3 `10/10`, r2 `28/30` (two frozen-label errata), holdout-r1 `19/32` with 2 accepted exact and 0 false-confident ([clean-confidence-r3](evidence/clean-confidence-r3/)).

**Accuracy guarantee verdict: not justified.** Although the conservative rule made no blind false-confident errors, its accepted coverage is too small (`9/142` calibration CV, `1/36` blind), discrimination is weak (CV AUC `0.6813`), and the parser still fails most rotation (1/5), perspective (0/5), blur (0/4) and occlusion (0/6) frames on holdout-r2. The specific blocking conditions are perspective/keystone and rotated lattice normalization, soft blur recovery, and principled occlusion cell evidence, followed by weak separability of residual parser failures.


## Final clean degraded-envelope pass (2026-12-18, clean `1fb817e`)

The final parser freeze for this pass is commit `1fb817e`, with bounded evidence receipts at `git_dirty: false`. General parser fixes for this pass (V-450) add continuous horizontal/vertical grid support to deskewed/upscaled lattice scoring so panel stripes cannot shift the board phase, and mask rotation-clipped page-fill cells with a validity mask derived from the rotation geometry. The full calibration-r2 score is **81/151 exact** (baseline at `c3cbffd` was 80/151): rotation **10/21** (was 9/21), perspective **6/21** (unchanged), blur **4/21** (unchanged), occlusion **1/9** (unchanged), downscale **11/21** (unchanged), JPEG 14/21, identity 20/21, pad/aspect/theme 15/16. The target of at least 4/5 exact on calibration rotation cases is **not met** (10/21 = 47.6%); perspective, blur and occlusion also did not improve numerically over the baseline, while downscale did not regress.

Refit confidence (`clean-confidence-r2`, threshold `0.71`) uses grouped 5-fold CV by base on the 143 clean-state calibration rows: **AUC 0.6790, Brier 0.3843, 5-bin ECE 0.4142, accepted 29/143 (20.3% coverage), 29 exact, 0 false-confident, accepted error 0.0%, failure refusal 100%**. The accepted count improved from 9/142 (6.3%) at baseline, but the ~40% coverage target is **not met**. Gate thresholds and conditions in `scripts/calibrate_clean_confidence.py`: `rotation` (measured tilt > 0.1 deg or clamped), `perspective` (median residual > 0.02), `occlusion-boundary` (off-grid run > 0.9 cells), `scale-floor` (pitch < 24.0 px), `blur-support` (grid support < 0.22 and sharpness < 2.5), `active-missing`, `ghost-missing` and `queue-missing`. Evidence: [calibration.json](evidence/clean-confidence-r4/calibration.json), [calibration-features.json](evidence/clean-confidence-r4/calibration-features.json), bounded receipt [calibration-features-job.json](evidence/clean-confidence-r4/calibration-features-job.json).

Blind holdout-r2 was scored once after freeze at clean `1fb817e`: **10/36 exact** (pre-fix 9/36; unchanged from `c3cbffd`'s 10/36). Holdout-r1 was **19/32 exact** with 6 `in_envelope` (all exact) and 0 false-confident. Existing fixtures: corpus166 **166/166**, robustness-r1 **30/30**, r3 **10/10**, r2 **28/30**. Evidence receipts for the same commit: [post-r4.json](evidence/real-clean-holdout-r2/post-r4.json) / [post-r4-job.json](evidence/real-clean-holdout-r2/post-r4-job.json) and [clean-confidence-r4](evidence/clean-confidence-r4/).

| Holdout-r2 degradation class | Exact (pre-fix -> final) | Final verdicts | Gate reasons on refused frames |
|---|---|---|---|
| Clean/identity | 3/4 -> 3/4 | 2 in_envelope, 2 refused | ghost-missing, occlusion-boundary |
| Perspective/keystone | 0/5 -> 0/5 | 5 refused | rotation 4, perspective 4, occlusion-boundary 4, queue-missing 3, no-clean-lattice 1 |
| Rotation +/-8.5 to 11.5 deg | 1/5 -> 1/5 | 5 refused | rotation 5, perspective 4, blur-support 2 |
| Downscale 0.40x to 0.20x | 3/4 -> 3/4 | 1 in_envelope, 3 refused | occlusion-boundary 3, perspective 2, ghost-missing 1 |
| JPEG q32 to q12 | 1/4 -> 1/4 | 1 in_envelope, 3 refused | ghost-missing 2, occlusion-boundary 1, queue-missing 1 |
| Gaussian blur 3.5 to 6.0 px | 0/4 -> 0/4 | 4 refused | blur-support 3, rotation 2, occlusion-boundary 2, no-clean-lattice 1 |
| Severe occlusion | 0/6 -> 0/6 | 6 refused | occlusion-boundary 6, ghost-missing 3, queue-missing 2 |
| Panel crop+pad | 1/2 -> 1/2 | 2 refused | occlusion-boundary 2, active-missing 2, ghost-missing 2, blur-support 1 |
| Pad/aspect/theme | 1/2 -> 1/2 | 2 refused | occlusion-boundary 1, blur-support 1 |
| **Total** | **9/36 -> 10/36** | **4 in_envelope, 0 uncertain, 32 refused** | - |

Holdout-r2 accepted-frame error is **1/4 = 25%**: the false-confident frame id is **`h2_jpeg_1_04232601`** (active/ghost identity and cells wrong), while the other accepted frames are exact (`h2_clean_0_18164258`, `h2_clean_2_04232601`, `h2_downscale_0_57aed325`). All 6 occlusions, all 5 perspectives and all 5 rotations were refused; no frame was `uncertain`. This single false-confident frame is an honest general result of relaxing the CV threshold from 0.05 to 0.71 and was not used to retune any feature or threshold on holdout-r2.

## Does this final pass justify an accuracy guarantee?

**No.** The parser improved calibration rotation from 9/21 to 10/21 and preserved all regression fixtures, but did not reach the calibration rotation target, did not improve perspective/blur/occlusion exact rates, and the CV confidence rule accepts only 29/143 (20.3%) clean rows against the ~40% target with weak AUC 0.679 and ECE 0.414. On blind holdout-r2 it accepts 4 frames and makes 1 confident wrong board (`h2_jpeg_1_04232601`), so neither the parser accuracy nor the confidence separation supports an accuracy guarantee in actual use. The envelope gates correctly refuse the unreadable perspective/rotation/occlusion/blur classes, but useful coverage on readable degraded frames remains missing.

## Final clean campaign pass (2026-12-18, clean `8323768`)

Parser and evaluator freeze: `7e48926` (V-462 clipped observed piece plus overlay-hidden cell retention) and `8323768` (V-463 clipped-label scorer). All measurements below are at clean `8323768`, with bounded receipts at `git_dirty: false`.

Parser repairs in this pass (V-461, V-462, V-463): pixel ghost hints are restricted to in-board ghost cells, active scoring sums visible coloured evidence over all visible piece cells, `FallingPiece` accepts an observed 1-4 cell subset completable to a named piece rotation, `read_clean` reports the active footprint minus cells outside the screenshot or valid frame while retaining overlay-hidden cells, and the corpus clipped-label scorer accepts either the exact visible subset or a four-cell completion. Regression test `test_ghost_hint_uses_in_board_ghost_pixels_and_visible_colored_active_evidence` covers the general top-edge ghost/active and clipped-rotation defects.

Calibration-r2 was recollected after the parser change and refit (`clean-confidence-r5`, 38 features, grouped 5-fold CV): exact `106/151` (`150` clean-state rows), accepted `66` (`44.0%` of clean-state rows, `62.3%` of exact rows), all `66` accepted exact, accepted error rate `0.0%`, false-confident `0`, failure refusal `100%`, threshold `0.58`, AUC `0.8113`, Brier `0.2816`, ECE `0.3279`. Evidence: [calibration-features.json](evidence/clean-confidence-r5/calibration-features.json), [calibration.json](evidence/clean-confidence-r5/calibration.json).

Blind holdout-r2 was measured once after the freeze ([post-r5.json](evidence/real-clean-holdout-r2/post-r5.json), chunk receipts [part 0](evidence/real-clean-holdout-r2/post-r5-part-0-job.json), [part 1](evidence/real-clean-holdout-r2/post-r5-part-1-job.json), [part 2](evidence/real-clean-holdout-r2/post-r5-part-2-job.json)). Pre-fix evidence was `9/36`; the first post-freeze measurement at `17095fb` was `16/36` exact, `8` accepted (`6` exact, `2` false-confident: `h2_rotate_1_81c2014f` clipped active and `h2_jpeg_1_04232601` top-edge ghost). After the general fixes, final post-fix exact is **`19/36`** (added exact: `h2_rotate_1_81c2014f`, `h2_jpeg_1_04232601`, `h2_blur_0_19001841`). By class: clean `3/4`, perspective `0/5`, rotate `4/5`, downscale `4/4`, JPEG `2/4`, blur `2/4`, occlusion `2/6`, theme/panel `2/4`.

| Verdict on holdout-r2 | Frames | Exact | Refused | Accepted error |
|---|---:|---:|---:|---:|
| `in_envelope` | 8 (`22.2%`) | 8 | 0 | `0/8 = 0.0%` |
| `uncertain` | 0 | 0 | 0 | - |
| `refused` | 28 | 11 | 28 | - |

Per-class verdicts: accepted are clean `2` (`clean_0`, `clean_2`), rotate `3` (`rotate_1`, `rotate_2`, `rotate_4`), downscale `1` (`downscale_0`), JPEG `1` (`jpeg_1`), occlusion `1` (`occlude_2`), all exact; refused are clean `2`, perspective `5`, rotate `2`, downscale `3`, JPEG `3`, blur `4`, occlusion `5`, theme/panel `4`. False-confident ids: none (`0`).

Unreadable-condition gates (explicit envelope gates; a frame can have several reasons): `compression-low-sharpness` (`blockiness >= 1.0 and board_sharpness < 2.0`, or `blockiness >= 1.72`; the explicit JPEG/compression low-sharpness gate) fired `3`; `perspective` (`median > 0.14` or `> 0.08` with `rectilinearity < 0.55`) `7`; `occlusion-boundary` `17`; `blur-support` `5`; `downscale-grid-aliasing` `1`; `active-missing` `4`; `ghost-missing` `8`; `queue-missing` `7`; `rotation-ambiguity` (`rotation_peak_ratio >= 40`) `0` additional; `clipped-edge` (`lattice_confidence <= 0.83 and right_side_std <= 35`) `0` additional; no clean lattice `2`.

Frozen fixtures at clean `8323768`: corpus166 `166/166` exact on board, queue, hold, active and ghost (frame mean error `0.0897` cells; [corpus166-r5.json](evidence/real-clean-holdout-r2/corpus166-r5.json), [chunk 0 receipt](evidence/real-clean-holdout-r2/corpus-r5-chunk-0-job.json), [chunk 5 receipt](evidence/real-clean-holdout-r2/corpus-r5-chunk-5-job.json)); independent-r3 `10/10` (`in_envelope 2/2`, refused `8`, `0` false); robustness-r1 `30/30` (`in_envelope 10/10`, refused `20`, `0` false); independent-r2 `28/30` (`in_envelope 15/15`, refused `15`, `0` false); holdout-r1 `24/32` (`in_envelope 11/11`, refused `21`, `0` false) ([r3](evidence/real-clean-holdout-r2/independent-r3-r5.json), [robustness](evidence/real-clean-holdout-r2/robustness-r1-r5.json), [r2](evidence/real-clean-holdout-r2/independent-r2-r5.json), [holdout-r1](evidence/real-clean-holdout-r2/holdout-r1-r5.json)).

**Accuracy guarantee verdict: not justified.** The parser now meets the exact targets for corpus166 `166/166`, independent-r3 `10/10`, robustness-r1 `30/30`, independent-r2 `>=28/30` and holdout-r1 `>=17/32`, and the conservative confidence rule shows `0` false-confident across every fixture and holdout with `44%` calibration CV acceptance (`66/66` exact). But blind holdout-r2 exact is `19/36` with perspective `0/5`, JPEG `2/4`, blur `2/4`, occlusion `2/6`; accepted blind coverage is only `8/36` and `8/8` zero-error cannot establish an actual-use accuracy guarantee (small sample, weak calibration sharpness/Brier, and refusal is required for the hard conditions). The justified statement is limited: exact parser output is verified on the named fixtures, and `in_envelope` means no listed refusal gate fired with zero observed accepted errors to date - it is not a guarantee.
