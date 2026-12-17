# Real-screenshot capture-variation benchmark r1 (30 frames, 2026-12-17)

This report records the frozen 30-frame capture-variation benchmark, its blind baseline, the general
parser fixes it forced, the clean re-reads of the prior fixtures, and the operational limits of the
accuracy claim.

## Fixture, provenance and blinding

- **Fixture:** `data/real-clean-benchmark/robustness-r1-expected.json` (SHA-256
  `aefbee109591a828984c4949dde11af5e6a38980dc58d9c41e6ad3aef1674d0b`) with 30 images in
  `data/real-clean-benchmark/robustness-r1/`, committed with `git add -f` at fixture commit
  `13d0b79` before the parser was run on them.
- **Composition (30 frames):** six `0.75x` downscales (`s075`), six `0.5x` downscales (`s050`),
  four `1.4x` upscales (`s140`), four JPEG quality-70 re-encodes (`jpeg70`), two `+1.5` degree
  rotations (`rot1p5`), two `-2.0` degree rotations (`rot2p0`), two frames with the NEXT panel
  cropped (`nonext`), one with the HOLD side cropped (`nohold`), one tightly cropped board-only
  frame (`boardonly`), and two untouched real overlay frames (`asis`) from the frozen r2 fixture.
- **Derivation:** every degraded frame was generated deterministically by
  `runs/_probe/build_robustness_r1.py` from a frozen real r3 or r2 PNG; the fixture provenance
  records each base image and hash, transform recipe and label source. Labels were copied from the
  already frozen source fixture labels; rotated frames record `board_rect: null`; no parser
  prediction was consulted before the fixture was frozen.
- **Themes/aspects:** the set spans yellow-GOAL mobile board-only and desktop, TETR.IO beveled dark,
  flat dark-client, replay/overlay dark, and the two untouched r2 landscape/overlay frames.
- **Blind baseline:** at fixture commit `13d0b79`, clean parser SHA-256
  `364f235e81b4284de3d530c6e4a8d6482b6162845dba341e3f45ce9155ce899d`, on a clean tree
  (`git_dirty: false`). Report [baseline.json](evidence/real-clean-robustness-r1/baseline.json),
  runner receipt [baseline-job.json](evidence/real-clean-robustness-r1/baseline-job.json).

## Readings and receipts

All readings used `scripts/eval_independent_clean.py` through `scripts/run_bounded.py` on clean
trees (`git_dirty: false`). The after reading is at clean commit `e5c4150`, parser SHA-256
`ea4ea0796ea8f167e80fed587f77bf8e90b4f4c0a7d4612713fa035227f7e4a4`.

| Reading | Commit | Report | Runner receipt |
|---|---|---|---|
| Blind baseline | `13d0b79` (fixture) | [baseline.json](evidence/real-clean-robustness-r1/baseline.json) | [baseline-job.json](evidence/real-clean-robustness-r1/baseline-job.json) |
| After general fixes | `e5c4150` | [after.json](evidence/real-clean-robustness-r1/after.json) | [after-job.json](evidence/real-clean-robustness-r1/after-job.json) |

### Aggregate metrics

| Field | Blind baseline (`13d0b79`) | After fixes (`e5c4150`) |
|---|---:|---:|
| Exact frames | 21 / 30 (0.7000) | 30 / 30 (1.0000) |
| Board TP / FP / FN / TN | 1017 / 113 / 52 / 4818 | 1069 / 0 / 0 / 4931 |
| Board precision / recall / F1 | 0.9000 / 0.9514 / 0.9250 | 1.0000 / 1.0000 / 1.0000 |
| Board cell accuracy | 0.9725 | 1.0000 |
| Exact boards | 24 / 30 | 30 / 30 |
| Queue exact frames | 24 / 30 | 30 / 30 |
| Hold exact frames | 27 / 30 | 30 / 30 |
| Active identity / cells / exact | 0.8667 / 0.8333 / 0.8333 | 1.0000 / 1.0000 / 1.0000 |
| Ghost identity / cells / exact | 0.8333 / 0.8333 / 0.8333 | 1.0000 / 1.0000 / 1.0000 |
| Mean frame corner error (cells, 26 registered) | 0.0628 | 0.0609 |

### Per-condition exact frames

| Condition group | Baseline exact | After exact |
|---|---:|---:|
| `s075` (0.75x downscale) | 5 / 6 | 6 / 6 |
| `s050` (0.5x downscale) | 4 / 6 | 6 / 6 |
| `s140` (1.4x upscale) | 4 / 4 | 4 / 4 |
| `jpeg70` (JPEG q70) | 2 / 4 | 4 / 4 |
| `rot1p5` (+1.5 deg rotation) | 0 / 2 | 2 / 2 |
| `rot2p0` (-2.0 deg rotation) | 0 / 2 | 2 / 2 |
| `nonext` / `nohold` / `boardonly` crops | 4 / 4 | 4 / 4 |
| `asis` untouched real overlays | 2 / 2 | 2 / 2 |

### Failure taxonomy

Baseline: `queue_length` 6, `queue_piece` 6, `frame_inexact` 9, `board_false_positive` 6,
`ghost_identity` 5, `ghost_cells` 5, `active_cells` 5, `board_false_negative` 4,
`active_identity` 4, `hold_status` 1, `hold_piece` 2. After fixes: empty taxonomy.

## Diagnosed weaknesses, general fixes and regression tests

No per-image rule was added. All changes are in `src/tetris_vision/clean.py`; details are in
`docs/BUG_LOG.md` V-437 to V-441, and regression assertions are in `tests/test_clean_read.py`
(24 tests, up from 20).

1. **Rotation broke the axis-aligned detector (`rot1p5`, `rot2p0`; V-440).** The lattice detector
   and cell feature boxes assumed horizontal `u` and vertical `v`. A downscaled gray copy now
   searches candidate angles by horizontal/vertical projection sharpness; an angle at or beyond
   `0.35` degrees rotates the full frame, runs the existing axis-aligned read on the deskewed
   image, and maps the lattice back to original image coordinates. Unrotated frames take the
   unchanged path.
2. **Highlighted NEXT-slot cells merged with the slot background (s075/s050/jpeg70; V-437).** Dark
   anti-aliased panel outlines still carried saturation and brightness above the old panel mask
   floor, joining small cells to each other and to a saturated highlighted background under
   downscale/JPEG. The panel component masks now require color value above `110`, keeping genuine
   colored cells and bright neutral garbage while dropping dark outline bridges.
3. **Pale ghosts on bright panels crossed the solid-color class after downscale (s050; V-438).**
   The bright-ghost center-spread gate is widened from `10` to `18`; its tight gates on center,
   fill, strong pixels, neutral fraction, tinted fraction and bright edge stay unchanged.
4. **Bright-panel garbage discrimination (s050, JPEG; V-439).** The bright-background guard now
   rejects cells with neutral fraction under `0.50` unless they are neutral gray (`grayish >= 0.80`)
   with no saturated tint. A dim cell fully covered by a saturated overlay over a neutral fill is
   classified occupied instead of empty. These changes also restored the existing nine-frame
   independent fixture to `9/9` exact and kept the 166-frame fixture exact.
5. **JPEG ringing extended the vertical frame run (JPEG q70; V-441).** A weak compression tail past
   the bottom frame overstated row pitch and shifted the top rows. When the measured pitch puts the
   board top above the image while a supported horizontal top frame is visible, the row pitch is
   derived from that visible top line instead.

## Prior fixtures and catalogue

- **166-frame corpus:** `166/166` exact on every field at `e5c4150`, clean tree, bounded
  `scripts/score_real_clean.py --no-granted` reading
  [fixture166-final-check.json](evidence/real-clean-independent-r3/fixture166-final-check.json)
  (receipt [fixture166-final-check-job.json](evidence/real-clean-independent-r3/fixture166-final-check-job.json)).
- **Independent r2:** `28/30` exact at `e5c4150` with the same two documented frozen-label
  residuals (`20260909_215858` cell `(6,0)` and `20261013_211305` hold); board `29/30`, queue
  `30/30`, hold `29/30`, active and ghost `1.0`. Report
  [r2-final-check.json](evidence/real-clean-independent-r3/r2-final-check.json), receipt
  [r2-final-check-job.json](evidence/real-clean-independent-r3/r2-final-check-job.json).
- **Independent r3:** the frozen-label erratum for `20260910_204416` cell `(4,1)` was corrected in
  `data/real-clean-benchmark/independent-r3-expected.json` with a `provenance.corrections` entry
  under the fixture erratum protocol before the final re-read; the final bounded reading is
  `10/10` exact at `e5c4150` ([r3-after-erratum.json](evidence/real-clean-independent-r3/r3-after-erratum.json),
  receipt [r3-after-erratum-job.json](evidence/real-clean-independent-r3/r3-after-erratum-job.json)).
- **Catalogue:** the live digest moved to
  `7d7b76c6e966c76257b1b438205691d17aa32f3d0f1c2687972196b19737572c`; the reason is recorded in
  `docs/catalogue-allowances.json`.

## Operational conclusion

**Conditions now proven exact on these fixtures:** clean unrotated real screenshots (166-frame
corpus, r1, r2/r3 except their documented frozen-label residuals); `0.5x` and `0.75x` downscales,
`1.4x` upscale, mild JPEG q70 compression, and rotation of about `+/-2` degrees of real frames
derived from the r2/r3 screenshots; and crops that remove the NEXT panel, the HOLD side, or both
(board-only). The post-fix fixture read is `30/30` exact on board, queue, hold, active and ghost.

**Conditions still unproven or weak:** rotation beyond about `+/-2` degrees (the estimator search
covers `+/-5` degrees, but only `1.5` and `2.0` degree frames are tested); perspective/keystone
skew rather than in-plane rotation; heavy blur, motion blur, strong compression, or extreme
downscale below `0.5x`; partial occlusion of the playfield by popups/faults beyond the single
overlay cases; unusual skins/themes, non-square cell aspect ratios under degradation, and
nonstandard panel layouts; and live gameplay/video frames, multiple clients, and mobile camera
photos. The fixture is derived from a small set of base screenshots, so it proves these
transformations on those layouts, not every layout in the wild.

**Accuracy-guarantee judgement:** the evidence supports review-grade exactness on the proven
conditions above, not a blanket guarantee in actual use. There is no calibrated per-field
confidence/refusal path for degraded frames and the structural read still runs without abstaining
when a sketchy lattice or panel is found; the honest operational claim is therefore “exact on the
frozen clean and modest-capture-variation conditions measured here, with the unproven conditions
above explicitly outside the guarantee.” Moving to a guarantee in real use needs a larger continuous
capture stream across clients/resolutions/occlusions, a confidence/refusal policy for out-of-envelope
frames, and blind validation of both.
