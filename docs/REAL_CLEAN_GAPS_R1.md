# Clean-read gap pass r1: holdout, calibration and robustness fixes (2026-12-21)

This report records a clean-read accuracy pass over the existing frozen real-screenshot
fixtures: holdout-r1, holdout-r2, calibration-r2, independent-r1..r3, video-match-r1/r2
and robustness-r1, plus the new `video-match-r3` side-crop set
([REAL_CLEAN_VIDEO_MATCH_R3.md](REAL_CLEAN_VIDEO_MATCH_R3.md)). No frozen fixture label
changed in this pass; all changes are generic rules in `src/tetris_vision/clean.py`, and
the corpus166, video-match-r1/r2 and other already-exact fixtures are re-checked to stay
exact.

## Readings and receipts

| Reading | Commit | clean.py SHA-256 | Reports | Runner receipt |
|---|---|---|---|---|
| Baseline | `00cb84c` (clean) | `6688603c3b...` | `baseline-*.json` | [baseline-calibration-r2-job.json](evidence/clean-gaps-r1/baseline-calibration-r2-job.json) |
| Round 1 (general fixes) | `a27029e` (clean) | `626e3878e7...` | `after-*.json` | [job.json](evidence/clean-gaps-r1/job.json) |
| Intermediate (superseded) | `93f76ee` (clean) | see `runs/clean-gaps-r1/superseded-final-93f76ee/` | `final-*.json` (moved) | superseded `final-job.json` |
| Final (round 1 + refinements) | `df583df` (clean) | `6c79b4fcef...` | `final-*.json` | [final-job.json](evidence/clean-gaps-r1/final-job.json) |
| Closing (same fixture results after the panel follow-up) | `5853e34` (clean) | `f5037e6196...` | `final-*.json` in `docs/evidence/clean-gaps-r1-fix/` | [final-job.json](evidence/clean-gaps-r1-fix/final-job.json) |

The baseline, round-1, intermediate and first final report sets are under
`docs/evidence/clean-gaps-r1/`; the runner logs are `baseline-calibration-r2.log`,
`after.log` and `final.log` there. The panel follow-up re-run is under
`docs/evidence/clean-gaps-r1-fix/` (see below). The baseline reports
were evaluated at clean HEAD `00cb84c` (`git_dirty: false`); the baseline
`video-match-r3` report was evaluated at clean HEAD `239587b` with the round-1 parser
(see the r3 report). The baseline calibration receipt is `passed`, exit `0`, `461.963` s,
peak `840,376,320` B under `2,048` MiB / `900` s / `200` items. The round-1 receipt is
`passed`, exit `0`, `1,189.884` s, peak `824,893,440` B under `2,048` MiB / `1,800` s /
`600` items. The superseded intermediate receipt is `passed`, exit `0`, `1,339.76` s,
peak `833,302,528` B under `3,072` MiB / `3,600` s / `4,000` items at clean `93f76ee`.
The first final receipt is `passed`, exit `0`, `1,107.892` s, peak `831,561,728` B under
`3,072` MiB / `3,600` s / `4,000` items at clean `df583df` (`launch-budget-unpriced`,
first use of this argv). The closing receipt at clean `5853e34` is `passed`, exit `0`,
`1,048.683` s, peak `832,577,536` B under the same ceiling (`launch-budget-unpriced`);
its twelve report sets match the `df583df` reports frame-for-frame.

Unit checks: round 1 [unit.log](evidence/clean-gaps-r1/unit.log) /
`unit-job.json` passed `57` tests in `187.344` s at clean `a27029e`; the first final
[final-unit.log](evidence/clean-gaps-r1/final-unit.log) /
[final-unit-job.json](evidence/clean-gaps-r1/final-unit-job.json) passed `61` tests in
`364.093` s at clean `df583df`; the closing
[unit.log](evidence/clean-gaps-r1-fix/unit.log) /
[unit-job.json](evidence/clean-gaps-r1-fix/unit-job.json) passed `63` tests in
`208.345` s at clean `5853e34`. Failed or superseded attempts are retained under
`runs/clean-gaps-r1/`: `unit-floor34-failed*`, `unit-underpriced-failed*`,
`unit-badpath-failed*`, `unit-pre-lattice-guard.log` and `superseded-final-93f76ee/`.

Bring-up history: the parser at `a27029e` read `video-match-r3` `0/9` (baseline), and
during the gap pass an intermediate parser exposed the short-height / non-square preview
/ hollow glyph clashes at clean `93f76ee`. That run scored `video-match-r3` `9/9` and
`corpus` `163/166`, `calibration-r2` `102/151`, `holdout-r2` `22/36` with `five` frame
regressions against round 1 (`cal2_6_93ee52_blur`, `cal2_8_8fe9e3_blur`,
`frame-00011-4523e5771357`, `frame-00015-22e06460d592`,
`frame-00130-271c1a615b79`). The refinements in `df583df` restore all five. The first
final audit at `df583df` passed all twelve fixtures, but the full suite at the release
candidate `a118eb7` (`runs/suite-checkpoint-r240-job.json`) failed 5 of 4,377 tests:
three synthetic panel-contract subtests (a tall queue strip read 13 of 15 slots, and
neutral outlined previews on dark panels were skipped) and two stale gate-receipt
checks. The panel follow-up commit `5853e34` fixes the two panel rules (V-483); the
closing audit at `5853e34` is the reading reported here and matches every `df583df`
report frame-for-frame.

### Aggregate metrics, baseline to final

| Fixture | Baseline exact | Round 1 exact | Final exact | Final board F1 | Final queue | Final hold |
|---|---:|---:|---:|---:|---:|---:|
| independent | 9 / 9 | 9 / 9 | 9 / 9 | 1.0000 | 9 | 9 |
| independent-r2 | 28 / 30 | 28 / 30 | 28 / 30 | 0.9996 | 30 | 29 |
| independent-r3 | 10 / 10 | 10 / 10 | 10 / 10 | 1.0000 | 10 | 10 |
| video-match-r1 | not in this pass | 20 / 20 | 20 / 20 | 1.0000 | 20 | 20 |
| video-match-r2 | 32 / 32 | 32 / 32 | 32 / 32 | 1.0000 | 32 | 32 |
| video-match-r3 | 0 / 9 | not run | 9 / 9 | 1.0000 | 9 | 9 |
| robustness-r1 | 30 / 30 | 30 / 30 | 30 / 30 | 1.0000 | 30 | 30 |
| holdout-r1 | 25 / 32 | 27 / 32 | 27 / 32 | 0.9698 | 32 | 32 |
| holdout-r2 | 19 / 36 | 21 / 36 | 22 / 36 | 0.8909 | 33 | 30 |
| calibration-r2 | 100 / 151 | 104 / 151 | 104 / 151 | 0.9505 | 141 | 147 |
| corpus | not in this pass | 166 / 166 | 166 / 166 | 1.0000 | 166 | 166 |
| piece-types-r1 | not in this pass | 1421 / 1431 typed, 783 / 783 garbage, 24 / 30 | unchanged | - | - | - |

Additional detail for the fixtures that moved or remain imperfect:

| Fixture | Reading | Exact boards | Visible exact boards | Board P / R | Hold exact | Active exact | Ghost exact | Mean corner error |
|---|---|---:|---:|---|---:|---:|---:|---:|
| calibration-r2 | baseline | 115 | 116 | 0.9520 / 0.9469 | 146 | 0.8146 | 0.8477 | 0.7336 |
| calibration-r2 | round 1 | 115 | 116 | 0.9532 / 0.9473 | 146 | 0.8146 | 0.8477 | 0.7336 |
| calibration-r2 | final | 115 | 116 | 0.9537 / 0.9473 | 147 | 0.8146 | 0.8477 | 0.7336 |
| holdout-r1 | baseline | 27 | 28 | 0.9595 / 0.9700 | 32 | 0.9375 | 0.9062 | 0.1124 |
| holdout-r1 | round 1 / final | 28 | 29 | 0.9599 / 0.9800 | 32 | 0.9375 | 0.9375 | 0.1124 |
| holdout-r2 | baseline | 24 | 25 | 0.8683 / 0.9003 | 29 | 0.8056 | 0.7500 | 1.0366 |
| holdout-r2 | round 1 | 24 | 25 | 0.8729 / 0.9003 | 31 | 0.8333 | 0.7778 | 0.9874 |
| holdout-r2 | final | 25 | 26 | 0.8770 / 0.9051 | 30 | 0.8333 | 0.7778 | 0.9561 |
| independent-r2 | all three | 29 | 29 | 1.0000 / 0.9992 | 29 | 1.0000 | 1.0000 | 0.0701 |

### Baseline failure taxonomy (counted per class)

| Failure class | calibration-r2 (151) | holdout-r1 (32) | holdout-r2 (36) | independent-r2 (30) |
|---|---:|---:|---:|---:|
| `frame_inexact` | 51 | 7 | 17 | 2 |
| `board_false_positive` | 24 | 3 | 8 | 0 |
| `board_false_negative` | 29 | 3 | 11 | 1 |
| `board_occluded_cell_error` | 3 | 2 | 4 | 0 |
| `queue_length` / `queue_piece` | 17 / 17 | 0 / 0 | 7 / 7 | 0 / 0 |
| `hold_status` / `hold_piece` | 2 / 3 | 0 / 0 | 7 / 0 | 1 / 0 |
| `active_identity` / `active_cells` | 23 / 28 | 0 / 2 | 7 / 7 | 0 / 0 |
| `ghost_identity` / `ghost_cells` | 19 / 23 | 1 / 3 | 8 / 9 | 0 / 0 |

Final residual taxonomy: calibration-r2 still has the same board, active and ghost
classes (`frame_inexact` 47, `queue_length` 9, `queue_piece` 10, `hold_status` 2,
`hold_piece` 2); holdout-r1 has `frame_inexact` 5, `board_false_positive` 3,
`board_false_negative` 2, `board_occluded_cell_error` 2, `active_cells` 2,
`ghost_cells` 2; holdout-r2 has `frame_inexact` 14, `board_false_negative` 10,
`board_false_positive` 6, `queue_length`/`queue_piece` 3/3, `active` 6, `ghost` 7-8,
`hold_status` 6, `board_occluded_cell_error` 4; independent-r2 is unchanged
(`frame_inexact` 2, `board_false_negative` 1, `hold_status` 1).

### Frames fixed in this pass (baseline to final)

- calibration-r2: `cal2_c_1_89671f_per`, `cal2_c_4_4e41f6_jpeg`,
  `cal2_c_10_5c8186_jpeg`, `cal2_c_10_5c8186_blur` (queue length/piece - visible queue
  bar with missing or extra entries). Calibration hold exact frames `146 -> 147`.
- holdout-r1: `hold_per_050612` (board false negative, bottom-frame ringing chain) and
  `hold_rot_173951` (ghost identity/cells, pale bright ghost).
- holdout-r2: `h2_downscale_1_4d8bb385` and `h2_jpeg_3_10172708` (queue length/piece on
  dark panel cells), and `h2_theme_crop_left` (board false positive/negative from a
  non-square header word that looked like an I preview). `h2_blur_2_13211305` stayed
  inexact and now also reports `hold_status`.
- video-match-r3: all nine frames (see the r3 report).

No frame in any fixture moved from exact to inexact between round 1 and the final
reading, and none moved from exact to inexact between the baseline and the final reading
for the fixtures that have a baseline report.

## Generalizable root causes and fixes

All adopted changes are image-generic rules in the existing structural clean reader,
`src/tetris_vision/clean.py`; no per-frame code, learned weights or label overrides were
added.

### Round 1 (`a27029e`, "Improve clean read on hold, queue, ghost and bottom-frame gaps")

1. **Bottom-frame ringing hides the inner floor.** `_inner_floor` now climbs chains of
   parallel compression ring lines above the bottom frame to the innermost group within
   `0.50*step`, instead of stopping at the first group above the chosen floor. Fixes
   `hold_per_050612` and frame-00130's lattice neighbour.
2. **Pale bright ghosts on bright boards.** `_is_bright_ghost` lowers the coloured
   fraction floor from `0.05` to `0.005`, so a faint pale ghost over a bright board is
   accepted while flat empty cream stays empty (`hold_rot_173951`).
3. **Long 4x1 I previews and neutral header bars.** `_panel_piece` allows previews up to
   `5.25*pitch` only for near-square strips (`min_dim <= 1.6*pitch`) with a colour
   fraction `>= 0.20` when past the ordinary `4.4/4.8*pitch` limit, checks near-square
   cells for 2x2 previews, near-square cells for trimmed 4x1/1x4 strips, and a minimum
   cell size.
4. **Queue on the left / hold on the right.** `_panel_read` swaps queue and hold sides
   when the multi-slot column is on the left (`right_pieces <= 1`) or the right column
   holds 3+ pieces, trims detached UI icons from the queue column, lowers the
   highlighted queue-bar threshold to `2.8*pitch`, and widens the queue preview band
   (`top - 2.5*pitch`).
5. **Dark-panel small cells and duplicate assemblies.** `_panel_read` allows coloured
   small-cell assembly on dark panels (`0.14..0.65*pitch`, fill `>= 0.65`) and dedupes
   candidate boxes by solidity and colour distance (`<= 28.0`). Fixes the four
   calibration-r2 queue frames and the two holdout-r2 queue frames.
6. **Crisp gray garbage contrast.** `_is_garbage` keeps crisp gray garbage only when its
   centre contrasts with the board background (`center >= max(66, background + 40)`).

### Round 2 refinements (`df583df`, "Read short-height playfields, dim gray holds and overlay glyphs cleanly")

1. **Short-height playfield lattice gate.** `_detect_lattice_array` accepts a
   short-height winner down to `0.55` of frame height (the intermediate value was
   `0.50`; the frozen value was `0.60`), and skips short-board candidates whose border
   is below `0.95`. The r3 side crops win at height ratio `0.564`-`0.583` with border
   `0.995`-`1.0` and `y/H` `0.204`-`0.224`; the corpus frame-00130 false NEXT-panel
   candidate that the `0.50` gate admitted had height ratio `0.518`/`0.529` and border
   `0.982`, so the `0.55` gate plus the border guard restores its true `24.9` pitch.
2. **Non-square I previews need solid centres.** `_panel_piece` replaces the strict
   `0.78 <= cell_aspect <= 1.28` guard for 4x1/1x4 strips with a solid-centre rule:
   when cells are non-square, keep the strip only if all four cell centres (inner
   50%x50% region) have mean mask fill `>= 0.50`. Blurred non-square I previews
   (`cal2_6` aspect `0.714`, min centre `0.66`; `cal2_8` aspect `0.769`, min centre
   `0.88`) stay accepted, while the "NEXT" header bar split into cells has dark glyph
   holes (min centre `0.29`-`0.34`) and stays rejected.
3. **Dimension-specific hold fallback.** `_panel_read` retries the top-left hold band
   with `PANEL_DIM_NEUTRAL_FLOOR = 30.0` (was `34.0`) and full-size guards, so dim gray
   hold pieces are read without admitting panel chrome (calibration hold `146 -> 147`).
4. **Hollow gray combo glyphs are not garbage.** `_is_garbage` requires `strong < 0.45`
   for a flat hollow gray glyph (hollow combo glyphs have strong `0.26`-`0.40`), while
   textured lost garbage cells (strong `0.52`-`0.73`, edge bright `0.06`-`0.11`) remain
   occupied garbage. Restores the corpus garbage frames and the `cal2_8` queue I.

### Panel follow-up (`5853e34`, "Read tall queue strips and neutral outlined previews on dark panels")

1. **Tall queue strips below the board bottom.** The synthetic 15-slot panel contract
   showed that `_panel_read`'s band stopped at `oy + 0.75*pitch`, so slots 14 and 15
   were dropped when a queue column ran past the board bottom. The band now keeps every
   complete preview (box inside the frame) down to the frame height; detached UI icons
   below a column are removed by the existing spacing trim.
2. **Neutral outlined previews on dark panels.** `independent_previews` draws some queue
   previews as neutral gray outlined cells (luminance about `170`). The small-fragment
   filter and the dark-panel neutral guard skipped them, so two T slots were missing.
   Filled near-square cells with luminance `150..215` now enter small-cell assembly and
   can form a piece by shape; dark neutral UI glyphs (`< 170` luminance on the dark-panel
   guard) stay out, and the neutral dark UI filter still applies after assembly.

## Tests and evidence

- `tests/test_clean_read.py` grew from 50 to 63 tests: seven round-1 tests
  (`test_bottom_frame_ringing_chain_climbs_to_the_inner_floor`,
  `test_pale_bright_ghost_is_accepted_but_flat_empty_cream_is_not`,
  `test_long_preview_limit_reads_i_preview_and_rejects_neutral_header_bar`,
  `test_queue_on_the_left_and_single_hold_on_the_right_are_assigned_by_side`,
  `test_dark_panel_outlined_cells_assemble_into_hold_and_queue`,
  `test_a_detached_queue_icon_is_trimmed_from_the_queue_column`,
  `test_ringing_floor_pale_ghost_and_garbage_frames_stay_exact`), four round-2 tests
  (`test_video_match_r3_side_crops_read_full_state`,
  `test_hollow_gray_combo_glyph_is_not_garbage_but_textured_garbage_is`,
  `test_dim_gray_hold_piece_below_the_old_neutral_floor_is_read`,
  `test_short_cell_i_split_from_a_header_word_is_not_an_i_preview`) and two panel
  follow-up tests (`test_tall_queue_strip_below_the_board_bottom_is_read_fully`,
  `test_neutral_outlined_preview_cells_on_a_dark_panel_assemble`).
- Evidence directory [docs/evidence/clean-gaps-r1](evidence/clean-gaps-r1/) holds the
  baseline reports for the nine baseline fixtures and `video-match-r3`, the baseline
  calibration and r3 receipts/logs, the round-1 `after-*` reports/log, the first final
  `final-*` reports/summary/job/log and the unit receipt/log. The r3 evidence is also
  linked from [docs/evidence/video-match-r3](evidence/video-match-r3/). The closing re-run
  at `5853e34` is frozen separately in
  [docs/evidence/clean-gaps-r1-fix](evidence/clean-gaps-r1-fix/) (twelve `final-*`
  reports, `final-summary.json`, `final-job.json`, `final.log`, `unit-job.json`,
  `unit.log`). The intermediate `93f76ee` reports and the failed launch attempts stay
  under `runs/clean-gaps-r1/` where they were produced.
- Limits: holdout-r2 and calibration-r2 still have board, active and ghost failures on
  blur, JPEG, occlusion and theme-crop transforms; holdout-r1's two known residual
  frames and independent-r2's two residual frames are unchanged. The closing audit was
  launched unpriced (new argv, no earlier measured receipt) and passed at clean
  `5853e34` with `git_dirty: false`. No release statement is made beyond the measured
  fixture results.
