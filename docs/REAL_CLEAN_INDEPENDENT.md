# Independent held-out clean-read evaluation (2026-12-17)

See also [REAL_CLEAN_INDEPENDENT_R2.md](REAL_CLEAN_INDEPENDENT_R2.md) for the newer blind
30-frame independent-r2 held-out evaluation, its baseline and post-fix readings, and its open
fixture errata.

This report records a blind held-out evaluation of the shipped clean structural read on
screenshots that did not shape its rules, the failure taxonomy it exposed, the generic fixes,
and a separate second reading of the same frozen fixture.

## Fixture and blinding

- **Evidence:** nine PNG captures copied into `data/real-clean-benchmark/independent/` from
  `C:/Users/micha/Code/tetrguide/data/flywheel/images/`: one flat minimal dark-skin frame
  (`20260828_233144_935b03.png`) and eight yellow GOAL-panel frames (`20260910_*.png`). None
  of these frames is covered by this repository's capture manifest or the original fixture.
- **Fixture:** `data/real-clean-benchmark/independent-expected.json` records per-frame
  `board_rows_bottom_first`, floating and garbage cells, queue, hold, active piece/cells and
  ghost piece/cells, with source-image and metadata SHA-256s and reading notes. The labels
  were read and frozen before the first parser run in commit `1a824df`; no label was changed
  after predictions were seen.
- **Scorer:** `scripts/eval_independent_clean.py` runs the shipped `read_image` path and
  scores every frame field by field, reporting board cell precision/recall/F1, queue slot
  accuracy, hold, active and ghost identity/cells, frame lattice corner error and a
  deterministic failure taxonomy. It also reports visible-only board scores for the one frame
  whose row-0 cells are occluded by a UI banner.
- **Frozen baseline parser:** `clean.py` SHA-256
  `3b3770d8afda02d71c809e41b081e872a74b25f0d6724d7763d34531c87935fe` at clean `1a824df`.
- **Second reading:** the same fixture, scorer and labels at clean `9048d60`, with `clean.py`
  SHA-256 `802064d948e16df20b5255a8c73a42656d0bb46413064ba55be9099b59878241`.

## Baseline reading (frozen parser)

Report: [docs/evidence/real-clean-independent-r1/baseline.json](evidence/real-clean-independent-r1/baseline.json);
bounded job receipt: [baseline-job.json](evidence/real-clean-independent-r1/baseline-job.json).

| Field | Result |
|---|---|
| Exact frames | 0 / 9 |
| Board cells | TP 147, FP 531, FN 150, TN 972 |
| Board precision / recall / F1 | 0.2168 / 0.4949 / 0.3015 |
| Board cell accuracy / visible accuracy | 0.6217 / 0.6234 |
| Exact boards | 0 / 9 |
| Queue slot accuracy / exact boards | 0.1395 / 1 / 9 |
| Hold exact boards | 4 / 9 |
| Active identity / cells / exact | 0.2222 / 0.2222 / 0.2222 |
| Ghost identity / cells / exact | 0.1111 / 0.0 / 0.0 |
| Mean frame corner error | 2.4985 cells |

Failure taxonomy (frames per class, from the report):

| Failure class | Frames | Sample frames |
|---|---:|---|
| `board_false_positive` | 9 | all nine |
| `board_false_negative` | 6 | `174836`, `175047`, `175436`, `180144`, `180257`, `180710` |
| `queue_length` / `queue_piece` | 8 | all yellow-panel frames except minimal |
| `hold_status` | 5 | `174836`, `175047`, `175436`, `180144`, `180710` |
| `active_identity` / `active_cells` | 7 | all yellow-panel frames except `180000` |
| `ghost_identity` | 8 | all except `180000` |
| `ghost_cells` | 9 | all nine |
| `board_occluded_cell_error` | 1 | `180257` (banner-occluded row 0) |
| `frame_inexact` | 9 | all nine |

## Generalizable root causes and fixes

1. **Bright unsaturated panel background counted as garbage.** The cream/yellow GOAL board
   background has high brightness and almost no neutral pixels, so the old `_is_garbage`
   `fill > 0.94` branch marked large empty regions as locked cells. Fix: reject garbage when
   `neutral < 0.20` and `center > 150` (a bright unsaturated background is not a neutral
   garbage fill). Regression: bright cream background classifier case in
   `tests/test_clean_read.py`.
2. **Bright translucent coloured ghost missed.** Yellow GOAL ghosts are bright translucent
   yellow cells whose centre is above the dark-ghost centre gate. Fix: `_is_bright_ghost`
   recognises a bright unsaturated background with a translucent coloured fill, high
   edge-brightness and low centre variance; `_is_ghost` accepts it and `_ghost_evidence`
   counts it before the dark-centre gate. Regression: bright ghost classification and
   evidence test.
3. **Outlined small cells on yellow/cream queue/hold panels were not assembled.** The old
   panel read only recognised whole-piece components; outlined GOAL previews are four small
   separately outlined cells. Fix: assemble small square cell components into tetrominoes by
   colour and adjacency, snap them on their cell step, keep whole-piece reading for the
   existing styles, drop highlight rectangles that contain an assembled piece, and filter
   tiny icons by area separately on each side. Regression: small-cell bright-panel queue/hold
   test.
4. **Dark flat-skin ghost indistinguishable per cell from garbage.** The minimal dark skin
   draws the ghost as dark neutral tetrominoes at the active piece's landing, the same
   per-cell class as dark garbage. Fix: `_find_embedded_ghost` reclassifies a four-cell
   garbage candidate when it is a translated copy of the active piece, its gravity projection
   equals the candidate, it has at most one stack contact (a ghost floats above the stack),
   it is dark (`centre < 60`), and its fill is not equal-channel pure gray (the opaque garbage
   layer is pure neutral; the translucent dark ghost blends with the skin tint). Flat pure-gray
   garbage at the same landing shape is left as garbage. Regression: dark ghost versus
   same-shaped garbage and extra-contact tests.

## Second reading (after fixes)

Report: [docs/evidence/real-clean-independent-r1/after.json](evidence/real-clean-independent-r1/after.json);
bounded job receipt: [after-job.json](evidence/real-clean-independent-r1/after-job.json).

| Field | Baseline | After |
|---|---:|---:|
| Exact frames | 0 / 9 | **9 / 9** |
| Board precision / recall / F1 | 0.2168 / 0.4949 / 0.3015 | **1.0000 / 1.0000 / 1.0000** |
| Board cell accuracy / visible accuracy | 0.6217 / 0.6234 | **1.0000 / 1.0000** |
| Exact boards | 0 / 9 | **9 / 9** |
| Queue slot accuracy / exact boards | 0.1395 / 1 / 9 | **1.0000 / 9 / 9** |
| Hold exact boards | 4 / 9 | **9 / 9** |
| Active identity / cells / exact | 0.2222 / 0.2222 / 0.2222 | **1.0000 / 1.0000 / 1.0000** |
| Ghost identity / cells / exact | 0.1111 / 0.0 / 0.0 | **1.0000 / 1.0000 / 1.0000** |
| Mean frame corner error | 2.4985 cells | **0.1126 cells** |
| Failure taxonomy classes | 11 | **0** |

Per-frame after verdicts (all five fields exact; baseline failure classes in parentheses):

| Frame | Client family | After exact | Baseline failure classes |
|---|---|---|---|
| `20260828_233144_935b03` | flywheel-minimal-dark | true | board FP, ghost identity/cells |
| `20260910_174836_b5460e` | flywheel-yellow-goal | true | board FP/FN, queue, hold, active, ghost |
| `20260910_175047_b11850` | flywheel-yellow-goal | true | board FP/FN, queue, hold, active, ghost |
| `20260910_175308_c7b83d` | flywheel-yellow-goal | true | board FP, queue, active, ghost |
| `20260910_175436_61eda9` | flywheel-yellow-goal | true | board FP/FN, queue, hold, active, ghost |
| `20260910_180000_0b7e18` | flywheel-yellow-goal | true | board FP, queue, ghost cells |
| `20260910_180144_93ee52` | flywheel-yellow-goal | true | board FP/FN, queue, hold, active, ghost |
| `20260910_180257_daef9b` | flywheel-yellow-goal | true | board FP/FN, occluded cell, queue, active, ghost |
| `20260910_180710_8fe9e3` | flywheel-yellow-goal | true | board FP/FN, queue, hold, active, ghost |

## Regression guards and limits

- `tests/test_clean_read.py` now has 14 tests, adding coverage for bright background
  rejection, bright translucent ghost classification/evidence, dark ghost versus flat
  garbage/extra contacts, and small-cell bright-panel queue/hold assembly.
- The original 166-frame fixture was re-measured with
  `scripts/score_real_clean.py --no-granted` and remained 166/166 exact on board, queue,
  hold, active and ghost.
- Limits: nine frames is a small held-out set; the dark-ghost fix relies on the translucent
  fill being non-equal-channel and lighter than pure-gray garbage, and clean-rotation-only
  fallback behaviour is unchanged. The next-largest known risk remains unseen client skins
  with different ghost/panel styles; add new independent captures rather than fitting more
  constants to these nine frames.
