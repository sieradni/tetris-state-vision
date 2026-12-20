# Video-match side-crop clean-read evaluation (20 frames, 2026-12-20)

This report records a frozen 20-frame side-crop evaluation from a TETR.IO 1v1 replay video:
agent-read labels, the blind baseline reading at the frozen clean parser, the failure
taxonomy it exposed, the generic parser fixes, and the clean after-fix reading. A second,
32-frame set from the same video is in [REAL_CLEAN_VIDEO_MATCH_R2.md](REAL_CLEAN_VIDEO_MATCH_R2.md).

## Fixture, provenance and blinding

- **Source video:** `C:/Users/micha/Downloads/match.mp4`, a 1280x720, 30 fps, 439.68 s
  TETR.IO 1v1 replay (`BULLETSHIMEJI vs PULSAR_`, 12 rounds), SHA-256
  `19300c56769b1cb38549b6fcccb89c8fb53907985b0b50ea307c4107964e612c`.
- **Frames:** ten overlay-free times (5, 40, 60, 85, 160, 200, 225, 260, 360, 390 s), split
  into left `x 0..657` and right `x 657..1280` side crops, giving 20 PNGs
  `t005_L.png` ... `t390_R.png` in `data/real-clean-benchmark/video-match-r1/`.
- **Fixture:** `data/real-clean-benchmark/video-match-r1-expected.json` (SHA-256
  `0e0e5393c0ba7fce0512de8518cdd4441df3d1a8619262f3dd7c917542a0d497`) records per-frame
  bottom-first board rows with `#` locked cells and `G` opaque gray garbage, floating and
  garbage cell lists, queue, hold, active piece/cells and ghost piece/cells, plus source
  image hashes, crop side, source time, board rectangle, occluded cells and reading notes.
- **Reading method and provenance:** four Freebuff coding agents with image viewing read
  the labels directly from enlarged board-grid overlays (red cell boundaries, yellow
  column/row labels), ungridded 3x board crops, 4x hold and 3x NEXT panel crops, and enlarged
  side crops. Cell-centre colour checks confirmed occluded and ghost cells only; labels
  came from the agent's own reading of the images, not from the parser or a game log.
  Board rectangle rulers were left crop `x=305 y=96 w=235 h=467` and right crop
  `x=144 y=96 w=235 h=467`. Cells behind the REPLAY banner or HUD digits are recorded in
  `occluded_cells` with the agent's best reading.
- **Why independent:** the 20 video side crops are not in the 166-frame corpus manifest or
  any earlier held-out fixture. Labels were frozen before any parser run on these images.
- **Frozen parser for the baseline:** `clean.py` SHA-256
  `8173c7eb5d66578941059e7fb9fa08aab2fe15dc2da17d15adcf8e2e8c123613` (fixture frozen at
  `4f7dc35`; frozen parser checkpoint `src/tetris_vision/example-checkpoint`).
- **Label correction (`t085_R`):** the first agent reading copied `t160_R`'s hold/queue
  panel values by transcription error. On 2026-12-20 enlarged HOLD and NEXT crops of
  `t085_R.png` were re-read: hold is gray `Z`, and NEXT top-to-bottom is `I,L,T,J,I`; board
  rows are unchanged. The fixture records this in `t085_R.label_correction` and corrected
  `reading_notes`. The original baseline report before this correction is preserved as
  `docs/evidence/video-match-r1/baseline-prefix.json` with its receipt; it scored
  `0/20` exact and `15/20` hold exact (the pre-correction `T` matched the old parser's
  held `T`). The corrected-fixture baseline below was re-read cleanly with the frozen
  parser at `b8a4ce2`; it scores `0/20` exact and `14/20` hold exact.

## Readings and receipts

Both readings use the shipped `scripts/eval_independent_clean.py` path and bounded
`scripts/run_bounded.py` receipts.

| Reading | Commit | clean.py SHA-256 | Report | Runner receipt |
|---|---|---|---|---|
| Corrected baseline (frozen parser) | `b8a4ce2` (clean) | `8173c7eb5d...` | [baseline.json](evidence/video-match-r1/baseline.json) | [baseline-job.json](evidence/video-match-r1/baseline-job.json) |
| After general fixes | `fe2c285` (clean) | `0a4c407317...` | [after.json](evidence/video-match-r1/after.json) | [after-job.json](evidence/video-match-r1/after-job.json) |
| Pre-correction baseline prefix | `4f7dc35` (clean) | `8173c7eb5d...` | [baseline-prefix.json](evidence/video-match-r1/baseline-prefix.json) | [baseline-prefix-job.json](evidence/video-match-r1/baseline-prefix-job.json) |

Both closing receipts passed with `git_dirty: false`; the fixture and labels were not
changed after the after-fix reading.

### Aggregate metrics

| Field | Corrected baseline (`b8a4ce2`) | After general fixes (`fe2c285`) |
|---|---:|---:|
| Exact frames | 0 / 20 (0.0000) | 20 / 20 (1.0000) |
| Board TP / FP / FN / TN | 1010 / 1611 / 29 / 1350 | 1039 / 0 / 0 / 2961 |
| Board precision / recall / F1 | 0.3853 / 0.9721 / 0.5519 | 1.0000 / 1.0000 / 1.0000 |
| Board cell accuracy / visible accuracy | 0.5900 / 0.5838 | 1.0000 / 1.0000 |
| Exact boards / visible exact boards | 0 / 20 / 0 / 20 | 20 / 20 / 20 / 20 |
| Queue slot accuracy / exact frames | 0.1200 / 0 / 20 | 1.0000 / 20 / 20 |
| Hold exact frames | 14 / 20 | 20 / 20 |
| Active identity / cells / exact | 0.4500 / 0.3500 / 0.3500 | 1.0000 / 1.0000 / 1.0000 |
| Ghost identity / cells / exact | 0.4000 / 0.1000 / 0.1000 | 1.0000 / 1.0000 / 1.0000 |
| Mean frame corner error (cells) | 0.2296 | 0.0396 |
| Confidence verdicts | 20 refused, 0 in envelope, 0 false confident | 20 refused, 0 in envelope, 0 false confident |
| Failure taxonomy classes | 12 | 0 |

### Baseline failure taxonomy (counted per class)

| Failure class | Frames | Sample frames |
|---|---:|---|
| `board_false_positive` | 20 | all 20 |
| `board_false_negative` | 7 | `t005_R`, `t040_R`, `t160_L`, `t160_R`, `t260_L`, `t360_L`, `t360_R` |
| `board_occluded_cell_error` | 10 | `t005_L`, `t005_R`, `t040_L`, `t085_R`, `t160_L`, `t200_L`, `t200_R`, `t225_L`, `t225_R`, `t360_L` |
| `queue_length` / `queue_piece` | 20 / 20 | all 20 |
| `hold_status` | 2 | `t060_R`, `t260_R` |
| `hold_piece` | 4 | `t005_L`, `t085_R`, `t160_R`, `t360_R` |
| `active_identity` | 11 | `t005_L`, `t005_R`, `t040_L`, `t040_R`, `t060_L`, `t060_R`, `t160_R`, `t200_L`, `t260_R`, `t360_R`, `t390_R` |
| `active_cells` | 13 | `t005_L`, `t005_R`, `t040_L`, `t040_R`, `t060_L`, `t060_R`, `t160_R`, `t200_L`, `t225_R`, `t260_L`, `t260_R`, `t360_R`, `t390_R` |
| `ghost_identity` | 12 | `t005_L`, `t005_R`, `t040_L`, `t040_R`, `t060_L`, `t060_R`, `t085_R`, `t160_R`, `t200_L`, `t260_R`, `t360_R`, `t390_R` |
| `ghost_cells` | 18 | all except `t200_R` and `t225_R` |
| `frame_inexact` | 20 | all 20 |

### Per-frame verdicts

| Frame | Baseline exact | Baseline failure classes | After exact | After failure classes |
|---|---|---|---|---|
| `t005_L` | false | `board_false_positive`, `board_occluded_cell_error`, `queue_length`, `queue_piece`, `hold_piece`, `active_identity`, `active_cells`, `ghost_identity`, `ghost_cells`, `frame_inexact` | true | - |
| `t005_R` | false | `board_false_positive`, `board_false_negative`, `board_occluded_cell_error`, `queue_length`, `queue_piece`, `active_identity`, `active_cells`, `ghost_identity`, `ghost_cells`, `frame_inexact` | true | - |
| `t040_L` | false | `board_false_positive`, `board_occluded_cell_error`, `queue_length`, `queue_piece`, `active_identity`, `active_cells`, `ghost_identity`, `ghost_cells`, `frame_inexact` | true | - |
| `t040_R` | false | `board_false_positive`, `board_false_negative`, `queue_length`, `queue_piece`, `active_identity`, `active_cells`, `ghost_identity`, `ghost_cells`, `frame_inexact` | true | - |
| `t060_L` | false | `board_false_positive`, `queue_length`, `queue_piece`, `active_identity`, `active_cells`, `ghost_identity`, `ghost_cells`, `frame_inexact` | true | - |
| `t060_R` | false | `board_false_positive`, `queue_length`, `queue_piece`, `hold_status`, `active_identity`, `active_cells`, `ghost_identity`, `ghost_cells`, `frame_inexact` | true | - |
| `t085_L` | false | `board_false_positive`, `queue_length`, `queue_piece`, `ghost_cells`, `frame_inexact` | true | - |
| `t085_R` | false | `board_false_positive`, `board_occluded_cell_error`, `queue_length`, `queue_piece`, `hold_piece`, `ghost_identity`, `ghost_cells`, `frame_inexact` | true | - |
| `t160_L` | false | `board_false_positive`, `board_false_negative`, `board_occluded_cell_error`, `queue_length`, `queue_piece`, `frame_inexact` | true | - |
| `t160_R` | false | `board_false_positive`, `board_false_negative`, `queue_length`, `queue_piece`, `hold_piece`, `active_identity`, `active_cells`, `ghost_identity`, `ghost_cells`, `frame_inexact` | true | - |
| `t200_L` | false | `board_false_positive`, `board_occluded_cell_error`, `queue_length`, `queue_piece`, `active_identity`, `active_cells`, `ghost_identity`, `ghost_cells`, `frame_inexact` | true | - |
| `t200_R` | false | `board_false_positive`, `board_occluded_cell_error`, `queue_length`, `queue_piece`, `frame_inexact` | true | - |
| `t225_L` | false | `board_false_positive`, `board_occluded_cell_error`, `queue_length`, `queue_piece`, `ghost_cells`, `frame_inexact` | true | - |
| `t225_R` | false | `board_false_positive`, `board_occluded_cell_error`, `queue_length`, `queue_piece`, `active_cells`, `ghost_cells`, `frame_inexact` | true | - |
| `t260_L` | false | `board_false_positive`, `board_false_negative`, `queue_length`, `queue_piece`, `active_cells`, `ghost_cells`, `frame_inexact` | true | - |
| `t260_R` | false | `board_false_positive`, `queue_length`, `queue_piece`, `hold_status`, `active_identity`, `active_cells`, `ghost_identity`, `ghost_cells`, `frame_inexact` | true | - |
| `t360_L` | false | `board_false_positive`, `board_false_negative`, `board_occluded_cell_error`, `queue_length`, `queue_piece`, `ghost_cells`, `frame_inexact` | true | - |
| `t360_R` | false | `board_false_positive`, `board_false_negative`, `queue_length`, `queue_piece`, `hold_piece`, `active_identity`, `active_cells`, `ghost_identity`, `ghost_cells`, `frame_inexact` | true | - |
| `t390_L` | false | `board_false_positive`, `queue_length`, `queue_piece`, `ghost_cells`, `frame_inexact` | true | - |
| `t390_R` | false | `board_false_positive`, `queue_length`, `queue_piece`, `active_identity`, `active_cells`, `ghost_identity`, `ghost_cells`, `frame_inexact` | true | - |

## Generalizable root causes and fixes

All adopted fixes are image-generic rules in the existing structural clean reader in
`src/tetris_vision/clean.py`; no per-frame code or learned changes were added.

1. **Board frame detection and snapping.** The board lattice now rejects a floor line with
   strong vertical support continuing below it (`drop < 0.85`), snaps the floor only from
   one contiguous profile run, and snaps vertical borders to the nearest profile-line
   cluster instead of averaging a border with an adjacent frame line. A square-pitch guard
   keeps a border snap only when it does not stretch the column pitch away from the
   measured row pitch beyond a small tolerance, which prevents a thick double frame line
   from shifting cell sampling onto a pale cell border (preserving corpus `frame-00016`).
   Regression: lattice and row-pitch tests in `tests/test_clean_read.py`.
2. **Playfield background and pale panel backgrounds.** `_board_background_level`
   estimates the dark translucent playfield background from low-contrast neutral cells and
   clears low-contrast `garbage`/`ghost` cells below `background + 65`, while keeping crisp
   neutral-gray locked garbage. `_is_pale_background` rejects bright, low-saturation
   cream/white panel background cells from the coloured-mino classification. This removes
   scenery and translucent-panel false locks and ghosts without removing real yellow GOAL
   translucent ghosts. Regression: cell-classifier cases for gray garbage over board
   background, pale cream background, and bright/pale ghosts.
3. **Tinted active cells, translucent ghost and background sky.** `_is_dim_colored` accepts
   saturated active cells darkened by a translucent header bar; the active-piece finder
   allows up to two dim partial cells and rejects above-board candidates whose colour is
   explained by a saturated background sky. `_is_translucent_ghost` and
   `_find_translucent_ghost` project the active piece onto opaque cells
   (`center >= background + 65`) and require every landing cell to have the translucent
   neutral fill; `_ghost_evidence` takes the background level into account. This reads
   translucent gray ghosts and keeps sky/scenery out of active and ghost output.
4. **Coloured cells crossed by overlays.** `_is_colored` rejects diagonal particle
   streaks that do not fill a cell, accepts solid minos under a bright score glyph or
   bevel, and keeps colored glyphs over neutral gray garbage classified as garbage.
5. **Hold and queue panel reading.** `_panel_piece` adds a min-dimension guard that rejects
   tiny extra icons while keeping blurry I previews; `_panel_read` masks neutral panel
   elements up to brightness 215, filters small neutral fragments with low coloured
   fraction, and recovers contained base components at the conservative brightness 170
   when a merged component fails whole-piece recognition. This fixes the five-entry queue
   length/piece failures and the hold-panel errors without restoring blur extras.
6. **Active/ghost disambiguation.** `_find_active` prefers a candidate that agrees with
   the observed ghost pixels, then retries without that preference when no candidate
   matches; this prevents a four-cell scenery patch from outranking the real active piece.

## Regression guards and limits

- `tests/test_clean_read.py` now has 43 tests. The new
  `test_video_match_side_crops_read_full_state` reads all 20 video-match side crops through
  `read_clean` and checks locked board rows, queue, hold, active piece/cells and ghost
  piece/cells; the pale-background classifier cases cover the brightness guard. The full
  clean-read test file passed `43/43` before commit.
- Clean cross-check at release commit `5c5e56e`: the 166-frame corpus reads `166/166`
  exact ([fixture166-check-r2.json](evidence/video-match-r1/fixture166-check-r2.json), receipt
  [fixture166-check-r2-job.json](evidence/video-match-r1/fixture166-check-r2-job.json)), with
  `git_dirty: false` in the report and receipt. The earlier run
  ([fixture166-check.json](evidence/video-match-r1/fixture166-check.json)) is retained; its
  report recorded a dirty tree because the changelog edit overlapped it.
  Earlier local pre-commit checks on the same parser read robust-r1 `30/30`, independent-r1
  `9/9`, independent-r3 `10/10` and independent-r2 `28/30` (the two recorded frozen-label
  residuals).
- Limits: 20 frames from one 1280x720 replay video are a small sample; they are compressed
  video frames with a REPLAY banner, side-cropped playfields and relative crop
  coordinates, not clean desktop PNG captures. Labels are agent-read from enlarged
  overlays and crops, with occluded cells documented per frame; one transcription error
  (`t085_R`) was corrected and the prefix report is preserved. The structural read stays
  for clean/unrotated frames; it makes no claim for rotated, perspective or heavily
  occluded inputs, and the confidence envelope still refuses all 20 video frames, so every
  read remains a review request. No release statement is made here beyond the measured
  fixture results.
