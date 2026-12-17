# Clean-read confidence and blind holdout r1

Date: 2026-12-17. Code for the post-fix readings: clean parser commit `bf514bc`; evidence jobs ran at clean commit `855206c` (documentation and calibration-default difference only, same parser code; `git_dirty: false` in every receipt below).

## What was frozen before the parser changed

`data/real-clean-benchmark/holdout-r1-expected.json` plus 32 PNGs under `data/real-clean-benchmark/holdout-r1/` were committed at `df55ebd` (`fixture_sha256` `a412100c0714848df05f47912a1a0a5f1a82060a7160a635e45f91cfe6643db1`). The fixture records each base fixture, base image path and SHA-256, deterministic PIL transform recipe and output SHA-256. Its bases are r2/r3 frames not used in robustness-r1.

Condition classes, never used to tune the clean parser before this pass:

- perspective/keystone skew: 4 frames;
- rotation ±3.5 to 7.0 degrees: 4 frames;
- downscale 0.40x to 0.25x: 4 frames;
- JPEG round-trip q45 to q18: 4 frames;
- Gaussian blur radius 1.6 to 4.0 px: 4 frames;
- severe partial board occlusion (opaque/semi-transparent, rectangle/ellipse, dark/light/colored, 30-50% of board): 6 frames;
- theme/aspect/panel combinations (opposite-theme letterbox/pillarbox, square/wide aspect, NEXT or HOLD cropped then padded): 6 frames.

The blind pre-fix reading was run at clean `df55ebd` with the frozen parser before any parser edit: **15/32 exact**. Report [prefix.json](evidence/real-clean-holdout-r1/prefix.json), receipt [prefix-job.json](evidence/real-clean-holdout-r1/prefix-job.json).

## Calibration design and empirical result

Calibration used a separate 62-frame fixture, `calibration-r1`: all 30 robustness-r1 frames plus 32 deterministic stress variants from 6 robustness-r1 bases, committed in the parser/confidence commit. Holdout-r1 was not read to fit it. Features are measured frame properties returned with every clean read: grid pitch in pixels, skew angle magnitude and clamp flag, lattice confidence, grid and frame support, blockiness, board sharpness, mean cell margin, ghost centre spread, crop margin, right-side room, queue length, hold presence, board-only flag, active and ghost presence, ghost-without-active, queue-missing, partial-cell fraction and off-grid edge fraction.

`scripts/calibrate_clean_confidence.py` fits a standardised L2 logistic model (λ = 2.0) to predict `P(not frame-exact)` on the 61 calibration frames with a clean structural state, grouped 5-fold by base frame. The threshold is selected only from calibration CV: maximise accepted coverage subject to accepted error ≤ 5%. The selected threshold is `0.21`.

| Calibration CV measure | Value |
|---|---|
| Groups / rows with clean state | 14 / 61 |
| ROC AUC | 0.9211 |
| Brier score | 0.0911 |
| 5-bin ECE | 0.0591 |
| Accepted / total | 41 / 61 (coverage 67.2%) |
| Accepted exact / false confident | 39 / 2 |
| Accepted error rate | 4.88% |
| Failure refusal rate | 88.2% |
| Exact frames refused | 5 |

Empirical univariate AUC shows the strongest measured failure predictors are partial-cell fraction (0.812), right-side room (0.793), grid support (0.774), off-grid edge fraction (0.758), lattice confidence (0.747), frame support minimum (0.723) and active presence (0.706). In the fitted model, lower mean cell margin and grid support, missing active/ghost presence, ghost-without-active, larger partial fraction and larger right-side room raise predicted failure; these are joint associations learned from calibration data, not hand-picked per-image thresholds. Details: [calibration.json](evidence/clean-confidence-r1/calibration.json), feature table [calibration-features.json](evidence/clean-confidence-r1/calibration-features.json), receipt [calibration-features-job.json](evidence/clean-confidence-r1/calibration-features-job.json).

Each read now carries a top-level `confidence` block. A clean read below threshold is `uncertain`; a read without a clean lattice (learned fallback) is `refused` with reason `no-clean-lattice` or `learned-read-uncalibrated`. Only reads at or above the threshold are `in_envelope`, and even those are not asserted exact.

## Blind holdout results

First-pass blind score before fixes: **15/32 exact**. Post-fix score after general fixes (see BUG_LOG V-442 and V-443): **17/32 exact**. The pre-fix number stays visible above and in [prefix.json](evidence/real-clean-holdout-r1/prefix.json); the post-fix run is [post.json](evidence/real-clean-holdout-r1/post.json), receipt [post-job.json](evidence/real-clean-holdout-r1/post-job.json).

| Degradation class | Pre-fix exact | Post-fix exact | Post-fix frames/notes |
|---|---:|---:|---|
| Perspective/keystone | 1/4 | 1/4 | 3 board/active failures; `hold_per_172011` is false confident |
| Rotation ±3.5 to 7.0° | 3/4 | 4/4 | V-442 widened skew search from 5° to 8°; `-7°` frame fixed; `hold_rot_173951` remains a board false positive and is false confident |
| Downscale 0.40x to 0.25x | 1/4 | 1/4 | 0.40x exact; 0.35x/0.30x fail fields; 0.25x refused |
| JPEG q45 to q18 | 3/4 | 3/4 | q35 active-piece failure; q25 exact but uncertain |
| Gaussian blur 1.6 to 4.0 px | 3/4 | 3/4 | radii up to 3.0 exact; 4.0 no lattice and refused |
| Severe board occlusion | 0/6 | 0/6 | 3/6 visible-field exact post-fix; all 6 fail full exact; 2 false confident (`occ_d`, `occ_f`) |
| Theme/aspect/panel combos | 5/6 | 6/6 | V-443 fixed padded board-only `hold_pad_square_173951` |
| **Total** | **15/32** | **17/32** | |

Confidence on the 32 blind holdout frames (post-fix):

- `in_envelope`: 20 frames, 15 exact, **5 false confident** (`hold_per_172011`, `hold_rot_173951`, `hold_s030_203401`, `hold_occ_d_201529`, `hold_occ_f_050646`) — accepted error **25%**.
- `uncertain`: 10 frames, 2 exact, 8 failures caught.
- `refused`: 2 frames, 0 exact (downscale 0.25x and blur 4.0 no-lattice).
- Failure refusal rate on holdout: 12/15 non-exact frames were not confidently accepted (80%); exact coverage 15/17.

**Calibration transfer finding.** The calibration CV accepted-error estimate (4.88%) did not transfer to the blind holdout (25% accepted error, 5 false confident). The model refused no-lattice and many degraded frames, but it confidently accepted perspective-induced board errors, one small-angle board error, a 0.30x ghost error, and two occluded frames. The holdout was not used to retune the threshold or model. This is a genuine out-of-distribution calibration gap, driven by the small calibration set (14 base groups, no perspective, occlusion limited to 5 variants) and by features that do not separate those failure modes.

## Existing fixtures at the same clean code commit

All readings are bounded at clean `bf514bc`, receipts and reports under [evidence/real-clean-holdout-r1](evidence/real-clean-holdout-r1/):

- 166-frame corpus: **166/166 exact** ([corpus166.json](evidence/real-clean-holdout-r1/corpus166.json), receipt [corpus166-job.json](evidence/real-clean-holdout-r1/corpus166-job.json));
- robustness-r1: **30/30 exact** ([robustness-r1.json](evidence/real-clean-holdout-r1/robustness-r1.json), receipt [robustness-r1-job.json](evidence/real-clean-holdout-r1/robustness-r1-job.json));
- independent-r3: **10/10 exact** ([r3.json](evidence/real-clean-holdout-r1/r3.json), receipt [r3-job.json](evidence/real-clean-holdout-r1/r3-job.json));
- independent-r2: **28/30 exact**, the same two documented frozen-label errata residuals ([r2.json](evidence/real-clean-holdout-r1/r2.json), receipt [r2-job.json](evidence/real-clean-holdout-r1/r2-job.json)).

No existing fixture regressed.

## Covered, refused, and unproven

**Covered by exact evidence after fixes:** clean real screenshots (166/166), r2 archive frames apart from two label errata (28/30), r3 archive frames including mobile board-only crops (10/10), robustness-r1 including 0.5x/0.75x downscale, JPEG q70, 1.5-2° rotation, panel/board crops and overlays (30/30), and on holdout-r1: rotation to ±7°, 0.40x downscale, JPEG q18-q45, blur to 3.0px, opposite-theme/square/wide aspect and cropped/padded panel layouts.

**Refused or caught as uncertain:** downscale 0.25x, blur 4.0px without a lattice, downscale 0.35x, most JPEG q35 failure, most perspective and occlusion failures, and 0.30x/ghost failure. One exact JPEG q25 frame and one exact opposite-theme frame were conservatively `uncertain`.

**False confident / not covered by the confidence signal:** perspective board failures, the 3.5° small board false positive, 0.30x ghost failure, and two occluded frames. **Unproven conditions:** severe perspective/keystone correction, board occlusion beyond the visible-field assumption, downscale below 0.40x, JPEG below q35, blur beyond 3.0px, rotation beyond ±7-8°, and arbitrary themes/aspects not in these bases.

## Does this justify an accuracy guarantee in actual use?

**No.** The parser now has an empirical refusal signal and genuinely blind holdout evidence, but a 25% accepted-frame error rate on the holdout (5 false confident out of 20 in-envelope) contradicts an accuracy guarantee, even though calibration CV showed 4.88%. The evidence still comes from a small calibration set (14 base groups) and a 32-frame holdout; it does not cover perspective, severe occlusion, or sub-0.40x scale with reliable refusal. What is missing: a larger, base-diverse calibration set spanning every advertised condition (including perspective and occlusion), features or explicit geometric checks that separate those modes, a rule that refuses unvalidated conditions instead of extrapolating, and prospective validation of the claimed error rate on a new untouched blind set. Until those exist, users should treat `in_envelope` as a review priority, not a guarantee.
