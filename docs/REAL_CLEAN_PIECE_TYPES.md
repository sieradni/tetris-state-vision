# Locked board piece-type read on real screenshots (30 frames, 2026-12-20)

This report records a frozen 30-frame agent-labelled piece-type fixture read from real
screenshots, the clean-read piece-type parser added for it, and the bounded evaluation of
that parser. Before release `0.5.7`, the clean structural read returned every locked cell
with `semantic=None`: it read occupancy, garbage, queue, hold, active and ghost, but no
piece type. The release adds the locked cell type (`I`, `O`, `T`, `S`, `Z`, `J`, `L`) and
`G` for opaque garbage cells; active and ghost cells stay separate and untyped.

Every read remains a review request. This is a measurement on a 30-frame clean, unrotated
fixture, not an accuracy guarantee and not a complete screenshot parser.

## Fixture, provenance and blinding

- **Fixture:** `data/real-clean-benchmark/piece-types-r1-expected.json`, SHA-256
  `8a76bf4352669a74a56352bb735f27d82b358f235351e5a8074f1610fdfc22c0`, frozen in
  commit `fb27ab8` and corrected once before this reading (see label correction below).
- **Frames:** 30 frames (16 `dev`, 14 `test`) copied from four already frozen real-screenshot
  fixtures with unmodified source images: `video-match-r2` (14 frames), `independent-r2`
  (12), `holdout-r2` (3) and `independent-r3` (1). The set spans nine recorded client
  families: `tetr-io-replay-1v1` (14), `tetrio-beveled-dark` (7), `replay-orange` (2),
  `flat-dark-client` (2), and one each of `tetrio-orange-panel`, `nichipe-replay`,
  `replay-viewer`, `replay-rock` and `tetrio-landscape-40l`.
- **Labels:** 1,431 locked mino cells (`IOTSZJL`) and 783 opaque garbage cells (`G`),
  2,214 labelled locked cells in total. Every frame records its source fixture, image
  SHA-256, board rectangle, queue, hold, active, ghost, occluded cells, reading notes and
  bottom-first occupancy and typed rows.
- **Reading method:** six Freebuff coding agents with image viewing read piece types
  directly from enlarged board-grid crops with red cell boundaries and column/row labels,
  plus full-frame and queue/hold panel crops. Each locked cell was labelled from its mino
  colour against the panel colours and standard TETR.IO palette (I cyan, O yellow, T
  purple, S green, Z red, J blue, L orange); garbage cells were read as `G`. Active and
  ghost cells outside the occupancy guide were ignored. No parser output was used.
- **Verification and blinding:** labels were produced before the parser was run on these
  images for piece-type scoring. Eight of the 30 frames were re-read blind by two separate
  vision agents: agreement was 554 of 555 typed/garbage cells. The single disagreement
  (`holdout-r2/h2_clean_0_18164258` row 5 column 4, T vs Z) was adjudicated by viewing the
  cell crop and its RGB hue against the frame palette: purple `T`. Both dev and test splits
  were scored after the parser change; the split field is retained for per-split reporting
  rather than as a held-out claim.
- **Label correction (`t015_L`):** row 7 columns 4-7 are green `S` locked minos in the board
  crop. The source `video-match-r2` occupancy mask marked those four cells `G`, and the
  first piece-type pass copied `G` from the occupancy guide. Re-reading the board crop and
  its palette-S colour corrected them to `S` (and their occupancy guide cells to `#`); the
  correction is recorded in the fixture provenance and in the frame's reading notes.

## Parser method

The piece-type read is in `src/tetris_vision/clean.py` (`clean.py` SHA-256
`6688603c3b6570e9fb4396d1b5aa93fd3c0f7efa21593689aae242c352d7b647` at the evidence
commit; checkpoint model digest `4fbe9115...`). It uses only information in the frame:

1. **Per-frame palette.** Queue and hold preview icons give observed `(piece, colour)`
   samples; the active piece is added only when its type is not already observed. Colours
   are matched in brightness-normalised chromaticity (RGB divided by the maximum channel).
2. **Cluster and cell matching.** Locked coloured cells are grouped into colour clusters.
   Each cluster median, and then each unclustered cell, is matched to the panel palette
   prototypes with a normalised distance limit `36.0` and margin `8.0` between the nearest
   two types.
3. **Prior for missing types.** If at least four distinct observed panel colours are
   available, no two of them collide (`< 28.0` apart), and a ridge linear map from the
   default TETR.IO-like palette (`PIECE_PRIOR_RGB`) to the frame's observed board colours
   fits with maximum residual at most `55.0`, the map predicts colours for piece types the
   panel does not show. Missing names are assigned injectively to unmatched board clusters
   (distance limit `150.0`), preferring to name every missing type, then to explain the
   most locked cells, then the closest colour match. A one-cell tinted overlay fragment
   therefore cannot take the name of a missing type from its real cluster.
4. **Unknown stays unknown.** With fewer than four observed types, colliding observed
   colours, a poor prior fit, or no match inside the limits, the cell stays occupied with
   `semantic=None`. There is no shape or geometry guess. Garbage cells are `G`, and
   occupied active cells stay untyped.

## Bounded evidence

The evidence run used the shipped read path (`ImageParser.from_checkpoint` and
`tetris_vision.tool.read_image`) through `scripts/run_bounded.py` at clean commit
`01ccee6` with a declared `2,048` MiB commit ceiling, `600` s wall cap, `30` work items
and one CPU thread. Receipt `docs/evidence/piece-types-r1/job.json` (`passed`, exit `0`,
`47.426` s, peak job commit `607,961,088` B, `git_dirty: false`,
`launch-budget-bypassed` for the first bounded launch of the new script argv) and report
[evidence/piece-types-r1/report.json](evidence/piece-types-r1/report.json) record:

| Metric | All 30 | Dev 16 | Test 14 |
|---|---:|---:|---:|
| Typed cells correct | 1,421 / 1,431 | 808 / 815 | 613 / 616 |
| Typed cell accuracy | 0.9930 | 0.9914 | 0.9951 |
| Typed coverage (correct + wrong / truth) | 0.9930 | 0.9914 | 0.9951 |
| Typed wrong assertions | 0 | 0 | 0 |
| Typed unknown (occupied, no type) | 10 | 7 | 3 |
| Garbage cells correct (`G`) | 783 / 783 | 506 / 506 | 277 / 277 |
| Garbage accuracy | 1.0000 | 1.0000 | 1.0000 |
| Typed-exact frames | 24 / 30 | 12 / 16 | 12 / 14 |
| Garbage-exact frames | 30 / 30 | 16 / 16 | 14 / 14 |
| Occupancy-exact frames | 28 / 30 | 14 / 16 | 14 / 14 |
| False assertions on unlabelled cells | 0 | 0 | 0 |

Occupancy is unchanged: the two occupancy residuals
(`20260909_215858` and `h2_clean_3_09215858`) are the pre-existing frozen-label residuals
already recorded for the source fixture, not piece-type errors. A separate bounded
cross-check of the frozen 166-frame corpus fixture at the same clean commit
(`docs/evidence/piece-types-r1/corpus166-check.json`, receipt
`corpus166-check-job.json`, `3,072` MiB / `900` s / `166` items, passed in `249.012` s,
peak `580,153,344` B) reads `166/166` frames exact on every field.

### Confusion matrix

| Truth | Correct | Unknown | Wrong |
|---|---:|---:|---:|
| I | 150 | 0 | 0 |
| O | 250 | 2 | 0 |
| T | 111 | 0 | 0 |
| S | 223 | 0 | 0 |
| Z | 211 | 0 | 0 |
| J | 241 | 6 | 0 |
| L | 235 | 2 | 0 |
| G (garbage) | 783 | 0 | 0 |

### Remaining unknown cells

Ten locked cells stay unknown rather than guessed:

- `test/t075_L`: two dimmed `O` cells under the translucent REPLAY banner.
- `test/t120_L`: one overlay-tinted `J` cell (`(7, 4)`).
- `dev/20260629_031520`: four lock-flash-lightened `J` cells (`(7, 5)`, `(5, 6)`,
  `(6, 6)`, `(7, 6)`), colour `[125..128, 118..120, 188..192]`, lifted from the palette J.
- `dev/t140_R`: one `J` cell (`(3, 10)`) whose sampled colour `[21, 119, 161]` is mixed
  with the dark background/overlay.
- `dev/20260909_215858` and `dev/h2_clean_3_09215858`: one `L` cell each on the two known
  occupancy-mask residuals (the occupied flag itself is false there).

All ten are outside the palette matching limits; leaving them `semantic=None` keeps the
false-type-assertion count at zero.

## What this does and does not establish

- It establishes that on these 30 frozen clean real screenshots the generic clean read names
  99.3% of known locked piece cells with no wrong type assertions, names all 783 garbage
  cells, and preserves the occupancy, queue, hold, active and ghost reads; and that the
  existing 166-frame corpus fixture (`166/166` exact) and video-match fixtures remain exact.
- It does not establish accuracy on rotated, blurred, heavily compressed, occluded or
  unseen client palettes, nor a guarantee beyond these 30 frames. The two splits were both
  inspected while developing the parser; no held-out claim is made.
- It does not add a new threshold to the review gate or change any schema. A read remains
  `needs_review`; the confidence envelope is unchanged and still refuses these clean frames
  as recorded in the clean-confidence investigation.
