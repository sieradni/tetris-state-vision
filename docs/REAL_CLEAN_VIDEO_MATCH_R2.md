# Video-match side-crop clean-read evaluation, set r2 (32 frames, 2026-12-20)

This report records a second frozen side-crop evaluation from the same TETR.IO 1v1 replay
video as [REAL_CLEAN_VIDEO_MATCH.md](REAL_CLEAN_VIDEO_MATCH.md): 16 new overlay-free times,
split into left and right crops (32 PNGs), with agent-read labels. It records provenance,
the five label corrections, the frozen-parser baseline, the failure taxonomy, the generic
parser fixes they motivated, and the clean after-fix reading.

## Fixture, provenance and blinding

- **Source video:** `C:/Users/micha/Downloads/match.mp4`, a 1280x720, 30 fps, 439.68 s
  TETR.IO 1v1 replay, SHA-256
  `19300c56769b1cb38549b6fcccb89c8fb53907985b0b50ea307c4107964e612c`.
- **Frames:** 16 new times (15, 25, 50, 75, 100, 120, 140, 185, 215, 245, 280, 300, 330,
  375, 410, 430 s), each split into left `x 0..657` and right `x 657..1280` unmodified PNG
  side crops: `t015_L.png` ... `t430_R.png` in `data/real-clean-benchmark/video-match-r2/`.
  These 16 times are disjoint from the 10 times in r1 and from the 166-frame corpus manifest.
- **Fixture:** `data/real-clean-benchmark/video-match-r2-expected.json` (SHA-256
  `7a1325e1d53e4d91f73dff31ead97185dbfc07b747006535a1e2af8ea364683a`) records per-frame
  bottom-first board rows (`#` locked, `G` gray garbage), floating and garbage cells, queue,
  hold, active piece/cells, ghost piece/cells, board rectangle, occluded cells, image hashes
  and reading notes.
- **Reading method and provenance:** Freebuff coding agents with image viewing read the
  labels directly from enlarged board-grid overlays with rows extending four rows above the
  playfield, enlarged HOLD and NEXT panel crops, full side crops, and cell-centre colour
  checks to confirm occluded/ghost cells and separate particle streaks from cells. Board
  rectangle rulers: left crop `x=305 y=96 w=235 h=467`, right crop `x=144 y=96 w=235 h=467`,
  adjusted per frame for observed board shake (`t015_L x=292`, `t100_R x=142`, `t280_L x=303`,
  `t330_R x=140`, `t430_L x=307`). Labels came from the agent's own image reading, not from
  the parser or a game log.
- **Frozen parser for the baseline:** `clean.py` SHA-256
  `0a4c407317cd97894c08df6e62f8d91d4a771d1c40d0ab696728b4fa7fdcde49` at published 0.5.6
  HEAD `e474381`; labels were frozen before any parser run on these images.
- **Label corrections (`label_corrections` in the fixture):** five transcription/reading
  errors were found by re-checking enlarged crops and cell-centre RGB, recorded in the
  fixture and applied before the corrected baseline:
  - `t050_R` board row 7 `#..#.#####` -> `#..#######` (blue cell at c4 occupied, RGB 18,98,180);
  - `t075_L` rows 13-14 `..........` -> `.........#` (missed cyan cells at c9, RGB 64-66,172,223);
  - `t215_L` rows 10-11 `GGGG.GGGGG` -> `GGG.GGGGGG` (hole at c3, gray at c4);
  - `t015_R` row 8 `.....#.###` -> `....#.#.##` (purple c4, blue c6, yellow c8-9);
  - `t025_R` active/ghost `null` -> active J `[[0,20],[1,20],[2,20],[0,21]]`, ghost J
    `[[0,8],[1,8],[2,8],[0,9]]` (blue active and dim ghost over bright clouds).
  The original report on the pre-correction labels is preserved as
  [baseline.json](evidence/video-match-r2/baseline.json) (12/32 exact) with its receipt.

## Readings and receipts

| Reading | Commit | clean.py SHA-256 | Report | Runner receipt |
|---|---|---|---|---|
| Original baseline (pre-correction labels, frozen parser) | `e81bbd9` (clean) | `0a4c407317...` | [baseline.json](evidence/video-match-r2/baseline.json) | [baseline-original-receipt.json](evidence/video-match-r2/baseline-original-receipt.json) |
| Corrected baseline (frozen parser) | `e77d3cf` (clean) | `0a4c407317...` | [baseline-corrected.json](evidence/video-match-r2/baseline-corrected.json) | [baseline-corrected-receipt.json](evidence/video-match-r2/baseline-corrected-receipt.json) |
| After general fixes (first pass) | `ae25fe6` (clean) | `2ada8eb6f3...` | [after.json](evidence/video-match-r2/after.json) | [after-job.json](evidence/video-match-r2/after-job.json) |
| After refined fixes (final) | `885f704` (clean) | `a57ff4435e...` | [after-refined.json](evidence/video-match-r2/after-refined.json) | [after-refined-job.json](evidence/video-match-r2/after-refined-job.json) |

The first after report was produced at clean HEAD `ae25fe6` with `git_dirty: false` and
scored `32/32` exact, but the mandatory corpus166 cross-check then found regressions
(`163/166` after `242f5be`, and `156/166` for the first `ae25fe6` parser): the overlay-repair
demotion removed real textured gray garbage, the low-`top_fill` garbage threshold rejected a
real corpus garbage cell, the muted-cell guard rejected a bright textured mino, and the row
comb override displaced one square-pitched corpus board. The final parser (`885f704`) fixes
those clashes: `after-refined.json` is the closing reading at clean HEAD `885f704` with
`git_dirty: false`. The first-pass report is retained above as history. Clean-HEAD regression
readings at `885f704` (`git_dirty: false`) are [r1-regression.json](evidence/video-match-r2/r1-regression.json)
(`20/20` exact), [fixture166-check.json](evidence/video-match-r2/fixture166-check.json)
(`166/166` exact on board, queue, hold, active and ghost) and the bounded clean unit run
[unit.log](evidence/video-match-r2/unit.log) / [unit-job.json](evidence/video-match-r2/unit-job.json)
(`47` tests, `OK`). All runner receipts report `git_dirty: false`.

### Aggregate metrics

| Field | Corrected baseline (`e77d3cf`) | After refined fixes (`885f704`) |
|---|---:|---:|
| Exact frames | 16 / 32 (0.5000) | 32 / 32 (1.0000) |
| Board TP / FP / FN / TN | 2447 / 39 / 38 / 3876 | 2485 / 0 / 0 / 3915 |
| Board precision / recall / F1 | 0.9843 / 0.9847 / 0.9845 | 1.0000 / 1.0000 / 1.0000 |
| Board cell accuracy / visible accuracy | 0.9880 / 0.9899 | 1.0000 / 1.0000 |
| Exact boards / visible exact boards | 23 / 32 / 27 / 32 | 32 / 32 / 32 / 32 |
| Queue slot accuracy / exact frames | 0.9688 / 30 / 32 | 1.0000 / 32 / 32 |
| Hold exact frames | 29 / 32 | 32 / 32 |
| Active identity / cells / exact | 0.9063 / 0.8438 / 0.8438 | 1.0000 / 1.0000 / 1.0000 |
| Ghost identity / cells / exact | 0.8750 / 0.8125 / 0.8125 | 1.0000 / 1.0000 / 1.0000 |
| Mean frame corner error (cells) | 0.1109 | 0.0586 |
| Confidence verdicts | 32 refused, 0 in envelope, 0 false confident | 32 refused, 0 in envelope, 0 false confident |
| Failure taxonomy classes | 11 | 0 |

### Baseline failure taxonomy (corrected labels, counted per class)

| Failure class | Frames | Sample frames |
|---|---:|---|
| `frame_inexact` | 16 | all failing frames below |
| `board_false_positive` | 7 | `t050_L`, `t120_L`, `t215_R`, `t245_L`, `t375_L`, `t410_L`, `t430_L` |
| `board_false_negative` | 5 | `t050_L`, `t140_R`, `t185_R`, `t375_L`, `t430_L` |
| `board_occluded_cell_error` | 7 | `t050_L`, `t120_L`, `t140_R`, `t215_R`, `t375_L`, `t410_L`, `t430_L` |
| `ghost_identity` | 4 | `t015_L`, `t025_L`, `t050_L`, `t185_R` |
| `ghost_cells` | 6 | `t015_L`, `t025_L`, `t050_L`, `t120_L`, `t185_R`, `t245_L` |
| `active_identity` | 3 | `t025_L`, `t050_L`, `t185_R` |
| `active_cells` | 5 | `t025_L`, `t050_L`, `t185_R`, `t375_L`, `t430_L` |
| `queue_length` / `queue_piece` | 2 / 2 | `t120_R`, `t215_L` |
| `hold_piece` | 2 | `t245_R`, `t430_R` |
| `hold_status` | 1 | `t410_R` |

### Per-frame verdicts

| Frame | Baseline exact | Baseline failure classes | After exact |
|---|---|---|---|
| `t015_L` | false | `ghost_identity`, `ghost_cells`, `frame_inexact` | true |
| `t015_R` | true | - | true |
| `t025_L` | false | `active_identity`, `active_cells`, `ghost_identity`, `ghost_cells`, `frame_inexact` | true |
| `t025_R` | true | - | true |
| `t050_L` | false | `board_false_positive`, `board_false_negative`, `board_occluded_cell_error`, `active_identity`, `active_cells`, `ghost_identity`, `ghost_cells`, `frame_inexact` | true |
| `t050_R` | true | - | true |
| `t075_L` | true | - | true |
| `t075_R` | true | - | true |
| `t100_L` | true | - | true |
| `t100_R` | true | - | true |
| `t120_L` | false | `board_false_positive`, `board_occluded_cell_error`, `ghost_cells`, `frame_inexact` | true |
| `t120_R` | false | `queue_length`, `queue_piece`, `frame_inexact` | true |
| `t140_L` | true | - | true |
| `t140_R` | false | `board_false_negative`, `board_occluded_cell_error`, `frame_inexact` | true |
| `t185_L` | true | - | true |
| `t185_R` | false | `board_false_negative`, `active_identity`, `active_cells`, `ghost_identity`, `ghost_cells`, `frame_inexact` | true |
| `t215_L` | false | `queue_length`, `queue_piece`, `frame_inexact` | true |
| `t215_R` | false | `board_false_positive`, `board_occluded_cell_error`, `frame_inexact` | true |
| `t245_L` | false | `board_false_positive`, `ghost_cells`, `frame_inexact` | true |
| `t245_R` | false | `hold_piece`, `frame_inexact` | true |
| `t280_L` | true | - | true |
| `t280_R` | true | - | true |
| `t300_L` | true | - | true |
| `t300_R` | true | - | true |
| `t330_L` | true | - | true |
| `t330_R` | true | - | true |
| `t375_L` | false | `board_false_positive`, `board_false_negative`, `board_occluded_cell_error`, `active_cells`, `frame_inexact` | true |
| `t375_R` | true | - | true |
| `t410_L` | false | `board_false_positive`, `board_occluded_cell_error`, `frame_inexact` | true |
| `t410_R` | false | `hold_status`, `frame_inexact` | true |
| `t430_L` | false | `board_false_positive`, `board_false_negative`, `board_occluded_cell_error`, `active_cells`, `frame_inexact` | true |
| `t430_R` | false | `hold_piece`, `frame_inexact` | true |

Exploratory iteration reports are retained under `runs/video-match-r2-iter1..5.*`:
`iter1` read 29/32 exact (`t050_L`, `t120_R`, `t140_R` left), `iter2` 31/32
(`t100_R` queue), `iter3` 30/32 (a panel-merge change caused `t215_R`/`t245_L`
regressions), `iter4` and `iter5` 32/32.

## Generalizable root causes and fixes

All adopted changes are image-generic rules in the existing structural clean reader,
`src/tetris_vision/clean.py`; no per-frame code, learned weights or label overrides were
added. Committed as `ae25fe6`, `be4ed86` and refined at `242f5be` and `885f704`.

1. **Row-pitch comb can override a frame-run estimate.** `_row_pitch` now always measures
   the horizontal grid-line comb and uses it when the frame-run estimate disagrees strongly
   (`abs(comb - estimate) > max(0.03*step, 0.60)`), except when two side-frame runs agree
   with each other and with the square column pitch within `2%` - then the frame runs stay
   authoritative. A side frame that runs past the board top/bottom (scenery, panel border,
   compression tail) overstated its 20-row span. Small disagreements keep the frame-run
   estimate because downscale blur can bias the comb.
2. **Board background estimate from fewer clean samples.** `_board_background_level` now works
   with 16 low-contrast neutral samples instead of 20 (a noisy 9-sample corpus frame stays
   without a background estimate), so dense boards still get a background level and do not
   leak background blends into locks or ghosts.
3. **Muted and flat cells rejected as minos.** `_is_colored` rejects a dim, flat, low-chroma
   cell (translucent ghost / shadow) and a dark muted cell (`center<160`) with low coloured
   fraction, no bright edge and mostly neutral/grey pixels, leaving bright textured minos
   accepted. `_is_dim_colored` was relaxed to accept saturated active cells darkened by a
   translucent header (`fill>0.80`, `18<center<60`, `std<10`, `neutral<0.30`,
   `grayish<0.35`, chroma spread `>0.30`, peak `>=30`, ptp `>=18`).
   `_is_translucent_ghost` accepts a neutral branch (`neutral>0.60 and colored<0.30`) or a
   low-chroma tinted blend (`colored<0.50 and spread<0.35`).
4. **Overlay-covered cells.** `_repair_overlay_cells` promotes overlay-covered saturated
   cells that have two or more orthogonal same-colour coloured neighbours to `colored`, and
   demotes isolated high-variance `colored` cells with no clean same-colour neighbour to
   `empty`. Textured gray garbage is never demoted: real garbage carries ornaments and pixel
   texture. This repairs particle streaks and score-glyph crossings on the board without
   deleting solid minos or garbage.
5. **Garbage cells.** `_is_garbage` accepts a near-full neutral-grey fill with a bright
   ornament (`strong>0.30`) near the border when the grey dominates and texture is moderate,
   and the garbage fallback allows `top_fill > 0.25` or a bright centre (`center>95`).
6. **Active and ghost selection.** `_find_active` scores candidates by
   `(in_zone, rounded score, highest occupied row, score)`. `_find_translucent_ghost`
   requires opaque cells to have `center_std < 30`, counts cells hidden behind the active
   piece, and allows at most one overlay-covered cell (`fill>0.85 and center_std>20`) while
   requiring at least three hits.
7. **Hold and queue panel reading.** `_panel_piece` subtracts a panel border only when
   `border_sat > 0.30`, uses an edge-clipped length limit of `4.8*pitch` (else `4.4*pitch`),
   trims a sparse tail only on elongated components whose cell sizes are in
   `[0.75,1.25]*pitch`, and uses base fill floor `0.45` for elongated pieces else `0.50`.
   `_highlight_icon` rejects neutral banners (median saturation `<0.15`). `_panel_read`
   merges same-colour neutral full-size fragments that overlap in both axes and whose union
   reads as a piece (gray hold strips at `t245_R`, `t410_R`, `t430_R`).

## Regression guards and limits

- `tests/test_clean_read.py` now has 47 tests, including the r2 fixture test
     `test_video_match_r2_side_crops_read_full_state`, r1 still
  `test_video_match_side_crops_read_full_state`, classifier cases for the muted/dim/ghost
  and garbage rules, an overlay-repair test, and row-pitch comb-override and square-frame
  tests. The bounded clean unit run at `885f704`
  ([unit.log](evidence/video-match-r2/unit.log), [unit-job.json](evidence/video-match-r2/unit-job.json))
  passed `47/47`.
- Clean-HEAD regression checks at `885f704` (`git_dirty: false`): r1 `20/20` exact
  ([r1-regression.json](evidence/video-match-r2/r1-regression.json)) and the 166-frame corpus
  `166/166` exact on every field, including board, queue, hold, active and ghost
  ([fixture166-check.json](evidence/video-match-r2/fixture166-check.json)).
- Limits: 32 frames from one 1280x720 compressed replay video with a REPLAY banner and
  side-cropped playfields; labels are agent-read with occluded cells documented and five
  corrections recorded. The confidence envelope refuses all 32 frames
  (`envelope-gate:occlusion-boundary`), so every read remains a review request; see
  [CLEAN_CONFIDENCE_REAL_SCREENSHOTS.md](CLEAN_CONFIDENCE_REAL_SCREENSHOTS.md) for the
  measured cause and the proposed cell-evidence changes. The
  structural read makes no claim for rotated, perspective or heavily distorted inputs. No
  release statement is made beyond the measured fixture results.
