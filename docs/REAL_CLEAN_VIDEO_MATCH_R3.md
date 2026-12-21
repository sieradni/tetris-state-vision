# Video-match side-crop clean-read evaluation, set r3 (9 frames, 2026-12-21)

This report records a third frozen side-crop evaluation from two new TETR.IO clip videos:
nine agent-read side-crop frames with labels frozen before any parser run on them. It
records provenance, the one label correction, the frozen-parser baseline, the failure
taxonomy, the generic parser fixes they motivated, and the clean after-fix reading.
The gap pass and the other fixtures are in [REAL_CLEAN_GAPS_R1.md](REAL_CLEAN_GAPS_R1.md).

## Fixture, provenance and blinding

- **Source videos:** two TETR.IO 1v1 clip videos, `C:/Users/micha/Downloads/NocdrkZN1Xv3m5knunTr3g.mp4`
  (1280x720, 60 fps, 15.11 s, SHA-256 `21cc97f7...c02737`) and
  `C:/Users/micha/Downloads/d3HvskwHNPlJ80p3kbZn5Q.mp4` (1280x720, 60 fps, 29.97 s,
  SHA-256 `55f4568c...bf9b0`). Times sampled: 1.5 and 7.5 s from the first video and
  1.0, 5.0, 17.0 and 25.0 s from the second. Left side is `x 0..632` and right side
  `x 632..1280` of the full frame; images are the unmodified PNG side crops.
  Frames with HUD digits or icons overlapping playfield cells were skipped.
- **Frames:** 9 side-crop PNGs in `data/real-clean-benchmark/video-match-r3/`:
  `ta015_L.png`, `ta015_R.png`, `ta075_L.png`, `ta075_R.png`, `tb010_L.png`,
  `tb050_L.png`, `tb050_R.png`, `tb170_L.png`, `tb250_L.png`.
- **Fixture:** `data/real-clean-benchmark/video-match-r3-expected.json` (SHA-256
  `d2d72182e1540249bbe9799fd94992e33a856d703dfadc957ee61c68929b837f`, frozen in commit
  `6ad6080`) records per-frame bottom-first board rows (`#` locked, `G` opaque gray
  garbage, `.` empty), queue, hold, active piece/cells, ghost piece/cells, board
  rectangle, image hashes and provenance.
- **Reading method:** Freebuff coding agents with image viewing read the labels from the
  images themselves, not from the parser or a game log: enlarged board-grid overlays with
  column and row labels extending four rows above the playfield (red cell boundaries),
  enlarged HOLD and NEXT crop sheets, full side crops, and cell-centre colour checks to
  confirm occupancy, colour and overlay artefacts. Board rectangles: left crop
  `x=318 y=153 w=206 h=412`, right crop `x=123 (full x=755) y=153 w=206 h=412`.
- **Independence:** these 9 frames come from two clip videos disjoint from `match.mp4`
  and from every earlier fixture and the 166-frame corpus manifest. Labels were frozen
  before any parser run on these images.
- **Frozen parser for the baseline:** `clean.py` SHA-256
  `626e3878e7026bd9be050b024f474cd1dc7f3cc772ca8674fa28d597ea1fb0ec` at round-1 HEAD
  `a27029e`, read at clean HEAD `239587b`.
- **Label corrections (`label_corrections` in the fixture, commit `239587b`):** one
  correction, applied before the baseline run:
  - `a015_R` board row 5 `#...#.....` -> `#.........`: the thin yellow-green mark at
    (4,5) is a particle spark, not a locked lime S mino (cell-centre RGB 72,74,44;
    bright stroke RGB 186,206,35 only along a narrow vertical spark), and the stacked
    row 4 below holds the real cyan I and lime S cells.

| Sample | Video | Time (s) | Side | Queue (top to bottom) | Hold |
|---|---|---:|---|---|---|
| `a015_L` | NocdrkZN1Xv3m5knunTr3g | 1.5 | L | I, J, T, Z, O | J |
| `a015_R` | NocdrkZN1Xv3m5knunTr3g | 1.5 | R | J, L, O, S, J | Z |
| `a075_L` | NocdrkZN1Xv3m5knunTr3g | 7.5 | L | J, Z, L, I, S | T |
| `a075_R` | NocdrkZN1Xv3m5knunTr3g | 7.5 | R | O, O, L, T, Z | Z |
| `b010_L` | d3HvskwHNPlJ80p3kbZn5Q | 1.0 | L | J, Z, J, I, Z | T |
| `b050_L` | d3HvskwHNPlJ80p3kbZn5Q | 5.0 | L | I, Z, T, S, O | J |
| `b050_R` | d3HvskwHNPlJ80p3kbZn5Q | 5.0 | R | O, J, L, S, T | Z |
| `b170_L` | d3HvskwHNPlJ80p3kbZn5Q | 17.0 | L | J, S, L, O, T | S |
| `b250_L` | d3HvskwHNPlJ80p3kbZn5Q | 25.0 | L | J, L, S, Z, T | I |

## Readings and receipts

| Reading | Commit | clean.py SHA-256 | Report | Runner receipt |
|---|---|---|---|---|
| Corrected baseline (frozen parser) | `239587b` (clean) | `626e3878e7...` | [baseline-video-match-r3.json](evidence/video-match-r3/baseline-video-match-r3.json) | [baseline-video-match-r3-job.json](evidence/video-match-r3/baseline-video-match-r3-job.json) |
| After general fixes (closing reading) | `5853e34` (clean) | `f5037e6196...` | [final-video-match-r3.json](evidence/clean-gaps-r1-fix/final-video-match-r3.json) | [final-job.json](evidence/clean-gaps-r1-fix/final-job.json) |

The baseline receipt reports `passed`, exit `0`, `14.041` s, peak job commit
`342,904,832` B under the declared `1,024` MiB, `git_dirty: false` at `239587b` (the
report itself records `11.061` s). The closing reading is the `video-match-r3` line of
the full gap-audit report at clean HEAD `5853e34`: `33.68` s for this fixture inside the
`1,048.683` s / `4000`-item / `3072` MiB run (`final-job.json`, `git_dirty: false`).
The earlier `df583df` reading is identical (`9/9`, report
[final-video-match-r3.json](evidence/video-match-r3/final-video-match-r3.json), `37.84` s
inside `1,107.892` s). Logs:
[baseline-video-match-r3.log](evidence/video-match-r3/baseline-video-match-r3.log) and
[final.log](evidence/clean-gaps-r1-fix/final.log).

### Aggregate metrics

| Field | Corrected baseline (`239587b`) | After general fixes (`5853e34`) |
|---|---:|---:|
| Exact frames | 0 / 9 (0.0000) | 9 / 9 (1.0000) |
| Board TP / FP / FN / TN | 567 / 19 / 69 / 1145 | 636 / 0 / 0 / 1164 |
| Board precision / recall / F1 | 0.9676 / 0.8915 / 0.9280 | 1.0000 / 1.0000 / 1.0000 |
| Board cell accuracy / visible accuracy | 0.9511 / 0.9511 | 1.0000 / 1.0000 |
| Exact boards | 0 / 9 | 9 / 9 |
| Queue exact frames / slot accuracy | 9 / 9 / 1.0000 | 9 / 9 / 1.0000 |
| Hold exact frames | 5 / 9 | 9 / 9 |
| Active identity / cells / exact | 0.3333 / 0.3333 / 0.3333 | 1.0000 / 1.0000 / 1.0000 |
| Ghost identity / cells / exact | 0.2222 / 0.2222 / 0.2222 | 1.0000 / 1.0000 / 1.0000 |
| Mean frame corner error (cells) | 0.6219 | 0.0462 |
| Confidence verdicts | 9 refused, 0 in envelope, 0 false confident | 4 in envelope (4 exact), 5 refused (5 exact), 0 false confident |
| Failure taxonomy classes | 9 | 0 |

### Baseline failure taxonomy (counted per class)

| Failure class | Frames | Sample frames |
|---|---:|---|
| `frame_inexact` | 9 | all nine |
| `board_false_negative` | 9 | all nine |
| `board_false_positive` | 7 | `a015_L`, `a015_R`, `a075_R`, `b010_L`, `b050_L`, `b170_L`, `b250_L` |
| `ghost_identity` / `ghost_cells` | 7 / 7 | `a015_L`, `a075_L`, `a075_R`, `b010_L`, `b050_L`, `b050_R`, `b170_L` |
| `active_identity` / `active_cells` | 6 / 6 | `a015_L`, `a075_L`, `a075_R`, `b010_L`, `b050_L`, `b170_L` |
| `hold_status` | 3 | `a075_L`, `b010_L`, `b050_L` |
| `hold_piece` | 1 | `a015_L` (read O, expected J) |

### Per-frame verdicts

| Frame | Baseline exact | Baseline failure classes | After exact |
|---|---|---|---|
| `a015_L` | false | `board_false_positive`, `board_false_negative`, `hold_piece`, `active_identity`, `active_cells`, `ghost_identity`, `ghost_cells`, `frame_inexact` | true |
| `a015_R` | false | `board_false_positive`, `board_false_negative`, `frame_inexact` | true |
| `a075_L` | false | `board_false_negative`, `hold_status`, `active_identity`, `active_cells`, `ghost_identity`, `ghost_cells`, `frame_inexact` | true |
| `a075_R` | false | `board_false_positive`, `board_false_negative`, `active_identity`, `active_cells`, `ghost_identity`, `ghost_cells`, `frame_inexact` | true |
| `b010_L` | false | `board_false_positive`, `board_false_negative`, `hold_status`, `active_identity`, `active_cells`, `ghost_identity`, `ghost_cells`, `frame_inexact` | true |
| `b050_L` | false | `board_false_positive`, `board_false_negative`, `hold_status`, `active_identity`, `active_cells`, `ghost_identity`, `ghost_cells`, `frame_inexact` | true |
| `b050_R` | false | `board_false_negative`, `ghost_identity`, `ghost_cells`, `frame_inexact` | true |
| `b170_L` | false | `board_false_positive`, `board_false_negative`, `active_identity`, `active_cells`, `ghost_identity`, `ghost_cells`, `frame_inexact` | true |
| `b250_L` | false | `board_false_positive`, `board_false_negative`, `frame_inexact` | true |

On the baseline the queue was already read exactly on all nine frames. The playfield
was found (9 registered) but with a wrong lattice on the side crops: the boards fell
below the 0.60 short-board height gate that the frozen parser used, and the panel
slices read in its place produced board false positives on seven frames and lost the
active and ghost pieces on six and seven frames. The three dim gray holds were read as
empty and `a015_L`'s hold was read as the wrong piece.

## Generalizable root causes and fixes

All adopted changes are image-generic rules in the existing structural clean reader,
`src/tetris_vision/clean.py`; no per-frame code, learned weights or label overrides were
added. The round-1 commit is `a27029e`, the round-2 refined commit is `df583df`, and
the panel follow-up is `5853e34` (V-483; no r3 reading changed).

1. **Short-height side-crop playfields.** `_detect_lattice_array` now accepts a
   short-height playfield winner down to `0.55` of frame height (was `0.60`), keeping a
   near-complete border guard (`border >= 0.95` for the short-board path) so a panel
   slice is not admitted in place of the board. The r3 side crops have winners at
   height ratio `0.564`-`0.583` with border `0.995`-`1.0` and `y/H` `0.204`-`0.224`.
2. **Dim gray holds.** `_panel_read` retries the top-left hold band with a neutral floor
   of `30` (down from `34`) and full-size guards, so gray hold pieces below the old
   floor are read while panel chrome stays out.
3. **Long 4x1 I previews versus header words.** `_panel_piece` allows long previews up
   to `5.25*pitch` with a colour-fraction floor for neutral bars, checks near-square
   cells for 2x2 previews and trimmed 4x1/1x4 strips, and for non-square strips keeps
   them only when all four cell centres (inner 50%x50% region) have mean mask fill
   `>= 0.50`. A "NEXT" header bar split into cells has dark glyph holes (minimum centre
   fill `0.29`-`0.34`) and is rejected; blurred I previews have solid centres.
4. **Hollow gray UI glyphs.** `_is_garbage` keeps the near-full neutral-gray garbage
   rule but requires `strong < 0.45` for a flat hollow gray combo glyph, so a hollow
   panel glyph is not occupied garbage while textured lost garbage cells (strong
   `0.52`-`0.73`, edge bright `0.06`-`0.11`) stay occupied.

An intermediate parser at clean `93f76ee` first read r3 `9/9` and the whole audit
passed, but it regressed five frames against round 1 (two calibration blur frames lost
a queue I, two corpus frames gained a garbage false negative, one corpus frame read a
panel lattice pitch of `28.2` instead of `24.9`). The short-height gate was tightened
from `0.50` to `0.55` with the border guard, the non-square preview check was refined to
the solid-centre rule, and the hollow-glyph rule was given its `strong < 0.45`
condition; those changes are in `df583df`. The superseded run is retained under
`runs/clean-gaps-r1/superseded-final-93f76ee/`.

## Regression guards and limits

- `tests/test_clean_read.py` now has 63 tests, including the r3 fixture test
  `test_video_match_r3_side_crops_read_full_state`, tests for hollow gray glyphs versus
  textured garbage, dim gray holds below the old floor, short-cell I strips versus a
  header word, and two synthetic panel tests for tall queue strips and neutral outlined
  previews. The closing bounded clean unit run at `5853e34`
  ([unit.log](evidence/clean-gaps-r1-fix/unit.log),
  [unit-job.json](evidence/clean-gaps-r1-fix/unit-job.json)) passed `63/63` in
  `208.345` s (the earlier 61-test run at `df583df` passed `61/61` in `364.093` s,
  [final-unit.log](evidence/clean-gaps-r1/final-unit.log)).
- Clean-HEAD regression checks at `5853e34` (`git_dirty: false`, full audit
  [final-job.json](evidence/clean-gaps-r1-fix/final-job.json), `1,048.683` s): all twelve
  fixture report sets, including calibration-r2 `104/151`, corpus `166/166`, holdout-r1
  `27/32`, holdout-r2 `22/36` and video-match-r1/r2 `20/20` and `32/32`, with zero
  frame regressions against the round-1 reports and the `df583df` final reports. See
  [REAL_CLEAN_GAPS_R1.md](REAL_CLEAN_GAPS_R1.md).
- Limits: 9 frames from two 1280x720 compressed clip videos, side crops with no rotation
  or scaling; labels are agent-read with one correction recorded. The confidence envelope
  places 4 of 9 exact frames in the envelope and refuses 5, with no false confident frame;
  reads remain review requests. No release statement is made beyond the measured fixture
  results.
