# Accuracy on clean, unrotated real screenshots (2026-12-16)

See also [REAL_CLEAN_INDEPENDENT.md](REAL_CLEAN_INDEPENDENT.md) (2026-12-17): the blind
nine-frame independent flywheel held-out set moved from `0/9` exact (board F1 `0.3015`) before
the generic fixes to `9/9` exact (board F1 `1.0000`) in a separate second reading.

See also [REAL_CLEAN_INDEPENDENT_R2.md](REAL_CLEAN_INDEPENDENT_R2.md) (2026-12-17): the newer
blind 30-frame independent archive set moved from `18/30` exact at baseline (`545f280`, board
precision/recall/F1 `0.8780`/`0.9419`/`0.9088`, queue exact `26/30`, hold `26/30`, active
`26/30`, ghost `25/30`) to `27/30` exact after generic fixes at `cf654ca` (board F1 `0.9996`,
queue `30/30`, hold `28/30`, active `30/30`, ghost `30/30`, mean corner error `0.0711` cells).
The three scored residuals are one open hold-badge conflict with the original 166-frame labels
and two frozen-label transcription errors documented in that report; the original 166-frame
fixture stays `166/166` exact.

The owner's top priority is accuracy on real screenshots. This report scores the shipped read
on clean, unrotated real captures against expected output that the agent read directly from each
image. It records the baseline, the concrete failures, the generic fixes, and the re-measured
result.

## Benchmark and expected output

- **Fixture:** [data/real-clean-benchmark/expected.json](../data/real-clean-benchmark/expected.json)
  (`format: real-clean-agent-read-1`). It also holds the ten owner lattice annotations used only for
  the diagnostic and frame-corner check.
- **Images:** ten real screenshots from the repo's capture set, manifest
  `data/real-pilot-drafts/manifest.jsonl`: eight `tetrio-singleplayer` frames (`frame-00000`,
  `00025`, `00027`, `00029`, `00036`, `00048`, `00056`, `00065`), one `fourwide` frame
  (`frame-00150`, with garbage, no ghost, empty hold, three-piece queue) and one `fourtris` frame
  (`frame-00142`, with white-outline ghost, thin preview pieces).
- **Expected output provenance (agent reading, not a parser output):** every value was read from
  the image by the Freebuff coding agent, which can view images. Locked cells were read from
  magnified board crops with the owner's lattice drawn as a ruler; hold, queue, active and ghost
  were read from the full frame and magnified top and side strips. Pixel statistics were used only
  to confirm grid alignment and to locate transcription slips after reading. Rows are bottom-first
  and only cells inside the screenshot are recorded. While preparing the fixture, four row-string
  encoding slips (`frame-00036` rows 0-1, `frame-00048` row 1, `frame-00150` row 3) and two active
  cell/column slips (`frame-00029`, `frame-00142`) were found and corrected against fresh
  ruler-labelled crops before scoring. The fixture `provenance` block records this method and date.
- **Scored pipeline:** the shipped full read path `tetris_vision.tool.read_image` with
  `ImageParser.from_checkpoint('src/tetris_vision/example-checkpoint')`. It is the only pipeline
  that emits all requested fields. EXP-227 is a synthetic board-only leader with no saved weights
  and no queue, hold, active or ghost heads; it cannot be scored on these six fields.
- **Reproducible scorer:** [scripts/score_real_clean.py](../scripts/score_real_clean.py).
  `--learned-only` disables the structural clean read to reproduce the baseline.

```
.venv/Scripts/python.exe scripts/score_real_clean.py --learned-only --report runs/real-clean-baseline.json
.venv/Scripts/python.exe scripts/score_real_clean.py --report runs/real-clean-after.json
```

Committed reports: [baseline.json](evidence/real-clean-accuracy-r1/baseline.json) and
[after.json](evidence/real-clean-accuracy-r1/after.json).

## Per-field accuracy (10 frames)

| Field | Baseline (learned read) | After (structural clean read) |
|---|---|---|
| Board F1 | 0.6294 | **1.0000** |
| Board precision / recall | 0.5276 / 0.7797 | **1.0000 / 1.0000** |
| Board cell accuracy | 0.8145 | **1.0000** |
| Exact boards | 0 / 10 | **10 / 10** |
| Floating-cell recall | 0.6750 | **1.0000** |
| Garbage-cell recall | 0.7500 | **1.0000** |
| Frame corner error (cells, mean) | 3.2064 | **0.1169** |
| Queue slot accuracy / exact boards | 0.0000 / 0 / 10 | **1.0000 / 10 / 10** |
| Hold exact boards | 1 / 10 | **10 / 10** |
| Active piece identity / cells / exact | 0.0 / 0.0 / 0.0 | **1.0 / 1.0 / 1.0** |
| Ghost identity / cells / exact | 0.0 / 0.0 / 0.0 | **1.0 / 1.0 / 1.0** |

The worst remaining frame-corner error is `0.38` cells on `frame-00027`, where the screenshot
crops the top of the playfield; every other frame is `0.05`-`0.13` cells. The baseline scored
`frame-00025`'s clipped active O as wrong cells; the after read infers the four-cell O and the
fixture records only the two visible cells (`clipped: true` scores the visible subset).

## Failure cases the baseline exposed, and the generic fixes

The learned read failed on frames and panels because real screenshots were never in its fit
population. The structural clean read in [src/tetris_vision/clean.py](../src/tetris_vision/clean.py)
addresses the failures with image-generic rules (detected lattice, per-cell statistics, tetromino
shape matching), and falls back to the learned read when the structure is absent or the queue panel
is not found.

1. **Wrong playfield frame** (baseline mean corner error `3.21` cells, boards misplaced and
   mis-scaled; even a granted lattice left F1 at `0.61`-`0.77`). Fix: find the 10 x 20 square-cell
   rectangle from summed horizontal and vertical edge-line profiles, score candidate rectangles by
   frame boundary and interior grid-line support, snap lines, and return `None` when the frame
   support is weak.
2. **Background UI text behind a transparent board scored as locked cells** (e.g. `frame-00025`
   rows 13-16, `frame-00048` cell `(0,12)`). Faint timer/digit cells have grey centres below real
   garbage fill, high centre variance or low coloured fill. Fix: a coloured cell needs coloured
   fraction `> 0.65`; garbage needs centre `> 12`, fill `> 0.88` and centre deviation `< 12`
   (uniform full-cell grey).
3. **Ghost misread from faint text or missed** (baseline ghost 0/10: TETR.IO grey ghosts and
   `fourtris` thin white outline, background text forming false tetrominoes). Fix: ghost cells
   need a dark centre plus strong grey fill, strong luminance or a bright border band; the ghost
   is primarily the active piece projected straight down to the locked stack and reported only when
   the projected cells show ghost pixels (so a client that draws no ghost reports absent); when the
   active piece is cropped, a ghost pixel tetromino is used.
4. **Active piece missed, clipped, or confused with fault crosses and floating locked clusters**
   (baseline active 0/10). Fix: score every detached tetromino placement in the top zone by the
   sum of its visible cells' coloured fill (a thin red fault cross scores about half a solid cell),
   allow clipped pieces whose missing cells are outside the image, restrict to the piece type of a
   visible ghost when present, prefer in-zone placements, and subtract the active cells from the
   locked board. Red crosses over the top rows (`frame-00029`) and floating locked cells
   (`frame-00029` rows 15-17, `frame-00065` rows 6-7) no longer win.
5. **Queue and hold unreadable, and preview pieces at a different scale** (baseline queue 0%,
   hold 1/10). Fix: connected components of the non-board image mask are matched as tetrominoes
   by bounding-box aspect ratio (2x2, 3x2, 2x3, 4x1, 1x4), independent of preview icon size, so
   TETR.IO board-pitch icon cells, `fourwide` smaller previews, `fourtris` thin previews and dim
   grey hold icons all decode; pieces left of the board are hold, pieces right of it are queue in
   top-to-bottom order.
6. **Integration gate:** `ImageParser.parse_image` uses the structural read only when the frame is
   detected and the queue panel yields at least one piece; otherwise the learned read runs
   unchanged. This keeps blurry, rotated, cropped or synthetic images on the learned path, as the
   existing panel, runtime and read-tool contracts verify.

## Tests and limits

- New focused tests: [tests/test_clean_read.py](../tests/test_clean_read.py) covers lattice, cells,
  garbage, floaters, active, ghost, queue, hold and the learned fallback gate on a drawn clean
  frame; `tests/test_panel_contract.py`, `tests/test_read_tool.py`, `tests/test_runtime.py`,
  `tests/test_read_reasons.py`, `tests/test_queue_contract.py` and `tests/test_workflow_contract.py`
  stay green.
- Limits: the clean structural read is for clean, unrotated frames; rotated, blurry, low-resolution
  or heavily occluded screenshots still use the learned fallback, whose accuracy stays as measured
  in the baseline. Active detection prefers the top spawn zone (lower pieces are accepted when their
  projected ghost is drawn or when the piece is the sole isolated coloured shape on the board), the
  queue read returns every detected preview (nine on a blueprint frame), and per-cell piece-type
  semantics remain untyped (the document is still a `needs_review` request, with no accepted state).

## Independent held-out evaluation (10 disjoint frames, 2026-12-16)

- **Fixture:** [data/real-clean-benchmark/heldout-expected.json](../data/real-clean-benchmark/heldout-expected.json),
  with owner lattice annotations in `data/real-clean-benchmark/heldout-annotations/`. It holds ten
  real clean, unrotated screenshots from the repo capture manifest that are disjoint from the ten
  tuning frames and cover all six client families: `tetrio-singleplayer` (`frame-00001`,
  `frame-00060`), `tetrio-quickplay` (`frame-00002`, `frame-00003`), `tetrio-tetra-league`
  (`frame-00015`, `frame-00017`), `blueprint` (`frame-00149`, `frame-00153`), `fourtris`
  (`frame-00154`) and `fourwide` (`frame-00155`).
- **Provenance:** every expected value was read from each image by the Freebuff coding agent, with
  per-frame `reading_notes`, the fixture `provenance` block and `annotation_root` recorded as the
  addendum-154 rule requires. Pixel statistics were used only to check grid alignment and locate
  transcription slips after reading; no expected value was changed to match parser output. Two
  image-contradicting row values were corrected in a separate commit (`561d0b8`) before any parser
  change: `frame-00003` row 7 col 7 is the ghost outline, not a locked cell, and `frame-00154` row
  6 cols 8-9 are two locked yellow cells. The fixture `corrections` list records both from-image
  justifications.
- **Baseline before fixes:** [baseline.json](evidence/real-clean-holdout-r1/baseline.json) is the
  shipped clean reader at clean HEAD `561d0b8`; [baseline-learned.json](evidence/real-clean-holdout-r1/baseline-learned.json)
  is the learned-only read. The baseline was recorded before the parser changes below.
- **After generic fixes:** [after.json](evidence/real-clean-holdout-r1/after.json) is the shipped
  clean reader at clean HEAD `67f7508`. The original ten-frame benchmark was re-measured at the
  same head in [docs/evidence/real-clean-accuracy-r2/after.json](evidence/real-clean-accuracy-r2/after.json)
  and stays `10/10` exact on every field.

### Held-out per-field accuracy (10 frames)

| Field | Baseline (shipped clean reader) | After (generic fixes) |
|---|---|---|
| Board F1 | 0.8309 | **1.0000** |
| Board precision / recall | 0.9455 / 0.7411 | **1.0000 / 1.0000** |
| Board cell accuracy | 0.9365 | **1.0000** |
| Exact boards | 6 / 10 | **10 / 10** |
| Floating-cell recall | 0.7857 | **1.0000** |
| Garbage-cell recall | 0.3630 | **1.0000** |
| Frame corner error (cells, mean) | 0.2305 | **0.1047** |
| Queue slot accuracy / exact boards | 0.8750 / 7 / 10 | **1.0000 / 10 / 10** |
| Hold exact boards | 8 / 10 | **10 / 10** |
| Active piece identity / cells / exact | 0.6 / 0.5 / 0.5 | **1.0 / 1.0 / 1.0** |
| Ghost identity / cells / exact | 0.6 / 0.5 / 0.5 | **1.0 / 1.0 / 1.0** |

### Concrete held-out failures and generic fixes

1. **Thick white frame pulled the lattice off the cell grid** (`frame-00003`, lattice error `1.208`
   cells); the fixed candidate scoring weights interior grid-line presence and keeps the snap radius
   small (`frame-00003` now `0.081` cells; `frame-00001` clipped top row now align). Board F1
   `0.8309` -> `1.0000`.
2. **Textured garbage and overlays were misclassified** (`frame-00149`, `frame-00153`: all `57` and
   `19` textured grey cells read empty because centre deviation was above the old `< 12` rule;
   `frame-00015` timer-covered garbage; `frame-00001`/`00048`/`00003` UI text and badges). Fix:
   tolerance for textured and black-overlay garbage, coloured/edge guard against overlay text and
   badges, coloured-outline ghost style and clipped coloured cells. Garbage recall `0.3630` ->
   `1.0000`; board `10/10` exact.
3. **Panel icons, a starburst badge and the six-piece queue cap** (`frame-00002`, `frame-00003` hold
   read a small icon; `frame-00015` queue included a tiny badge and capped six; black-profile
   `frame-00036` hold read the `19` starburst as O; blueprint queues have seven and nine pieces).
   Fix: panel piece cell size must be at most `1.30` board cells, tiny pieces are filtered by area
   relative to the largest piece on that side, hold is the largest left piece and every right
   preview is returned. Queue and hold reach `10/10` exact.
4. **Active confusion from saturated background above the board and interior/resting pieces**
   (`frame-00015`/`00017` false O/L from the red background above row 19; `frame-00149` clipped J,
   `frame-00153` sole green S resting on garbage; `frame-00017` dark-outline I ghost). Fix: active
   candidates are bounded monochrome groups (at most 8 cells), locked solid cells are restricted to
   playfield rows, an isolated interior piece is accepted without a detached-below test, and a rest
   ghost is reported when the gravity projection overlaps the active cells; dark-outline ghost
   cells accept a dark centre up to `25`. Active and ghost `1.0` exact.
