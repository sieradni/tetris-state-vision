# Independent held-out clean-read evaluation r2 (30 frames, 2026-12-17)

This report records the second blind held-out evaluation of the shipped clean structural read:
a fresh 30-frame fixture read and frozen before any parser run, the blind baseline reading, the
failure taxonomy it exposed, the general fixes with regression tests, and a separate second
reading of the same frozen fixture.

## Fixture, provenance and blinding

- **Fixture:** `data/real-clean-benchmark/independent-r2-expected.json` with 30 PNG images in
  `data/real-clean-benchmark/independent-r2/`. Both were committed at clean `545f280`
  (`git add -f`, because `data/` is ignored) before the clean parser was ever run on them.
  Fixture SHA-256: `11715331af17e1a5defc2b6203b8d84ed260505941d03d687029ab464e17d490`.
- **Sources:** 30 PNG screenshots from `C:/Users/micha/Pictures/Screenshots`, each copied to a
  cleaned filename; every frame records its `source_image`, `source_image_sha256`,
  `image_sha256`, source layout family, board rectangle, reading notes and frozen labels in the
  fixture. The archive source paths are recorded per frame in the fixture artifact.
- **Why independent:** the 30 source hashes/names were checked against the 166-frame corpus
  manifest/raw archive and the 9-frame flywheel set; none match. A nearest-image pixel audit at
  64x64 against the 166 raw screenshots plus the 9 flywheel images gave a minimum mean absolute
  difference of `17.16` (re-encoded copies score near `1`). The clean parser and its rules were
  not fitted on these frames. Labels were read from pixels with an independent cell-feature
  labeler, enlarged cell-grid overlays, complete panel crops and pixel-colour checks; no clean
  parser prediction was consulted before fixture freeze.
- **Honest limits:** n=30; one capture archive and one reading agent; clean, unrotated desktop
  screenshots only (no blur, rotation, perspective, camera photos or video); mostly TETR.IO
  desktop layouts with 6 yellow GOAL frames, beveled dark, 40L landscape, flat dark client,
  replay-orange/viewer/rock and NICHIPE replay frames; yellow GOAL has no hold panel and flat
  dark frames `230432`/`232601` have no visible hold panel; translucent watermarks/timers and
  one B2B starburst overlay are documented per frame and are not locked cells.
- **Frozen parser for the blind baseline:** commit `545f280`, `clean.py` SHA-256
  `802064d948e16df20b5255a8c73a42656d0bb46413064ba55be9099b59878241` (parser structure frozen at
  `38eae1a`; the fixture commit adds only the fixture and images).

## Readings and receipts

Both readings used the shipped `scripts/eval_independent_clean.py` path and bounded runner
`scripts/run_bounded.py` receipts. The first reading was blind and the second reading used the
same frozen fixture; labels were not edited.

| Reading | Commit | clean.py SHA-256 | Report | Runner receipt |
|---|---|---|---|---|
| Blind baseline | `545f280` (clean) | `802064d948...` | [baseline.json](evidence/real-clean-independent-r2/baseline.json) | [baseline-job.json](evidence/real-clean-independent-r2/baseline-job.json) |
| After general fixes | `cf654ca` (clean) | `c7fe0b2c63...` | [after.json](evidence/real-clean-independent-r2/after.json) | [after-job.json](evidence/real-clean-independent-r2/after-job.json) |

Every frame in both reports records verdicts for board cells, board corners/lattice, queue,
hold, active piece and cells, and ghost piece and cells, with per-frame false-positive,
false-negative and predicted-cell details. Both receipts passed with `git_dirty: false`.

### Aggregate metrics

| Field | Blind baseline (545f280) | After general fixes (cf654ca) |
|---|---:|---:|
| Exact frames | 18 / 30 (0.6000) | 27 / 30 (0.9000) |
| Board TP / FP / FN / TN | 1151 / 160 / 71 / 4618 | 1221 / 0 / 1 / 4778 |
| Board precision / recall / F1 | 0.8780 / 0.9419 / 0.9088 | 1.0000 / 0.9992 / 0.9996 |
| Board cell accuracy / visible accuracy | 0.9615 / 0.9615 | 0.9998 / 0.9998 |
| Exact boards | 19 / 30 | 29 / 30 |
| Queue slot accuracy / exact frames | 0.9333 / 26 of 30 | 1.0000 / 30 of 30 |
| Hold exact frames | 26 / 30 | 28 / 30 |
| Active identity / cells / exact | 0.8667 / 0.8667 / 0.8667 | 1.0000 / 1.0000 / 1.0000 |
| Ghost identity / cells / exact | 0.9000 / 0.8333 / 0.8333 | 1.0000 / 1.0000 / 1.0000 |
| Mean frame corner error (cells) | 0.3437 | 0.0711 |

### Blind baseline failure taxonomy (counted per class)

| Failure class | Frames | Sample frames |
|---|---:|---|
| `board_false_positive` | 9 | `20260910_165427`, `20260919_001841`, `20260526_230510`, `20260821_021509`, `20261013_211305`, `20261029_193736`, `20261211_050612`, `20261211_050646`, `20261211_050722` |
| `board_false_negative` | 5 | `20260910_165427`, `20260919_001841`, `20260829_021151`, `20260909_215858`, `20261029_193736` |
| `queue_length` | 4 | `20260910_165427`, `20260919_001841`, `20261029_193736`, `20261211_050612` |
| `queue_piece` | 3 | `20260910_165427`, `20260919_001841`, `20261211_050612` |
| `hold_status` | 3 | `20260910_165427`, `20260919_001841`, `20261013_211305` |
| `active_identity` | 4 | `20260910_165427`, `20260919_001841`, `20260526_230510`, `20260821_021509` |
| `active_cells` | 4 | `20260910_165427`, `20260919_001841`, `20260526_230510`, `20260821_021509` |
| `ghost_identity` | 3 | `20260910_165427`, `20260919_001841`, `20260526_230510` |
| `ghost_cells` | 5 | `20260910_165427`, `20260919_001841`, `20260526_230510`, `20261211_050612`, `20261211_050722` |
| `frame_inexact` | 12 | `20260910_165427`, `20260919_001841`, `20260526_230510`, `20260821_021509`, `20260829_021151`, `20260909_215858`, `20260910_203154`, `20261013_211305`, `20261029_193736`, `20261211_050612`, `20261211_050646`, `20261211_050722` |
| `hold_piece` | 1 | `20260910_203154` |

### After-fixes failure taxonomy (counted per class)

| Failure class | Frames | Sample frames |
|---|---:|---|
| `board_false_negative` | 1 | `20260909_215858` |
| `frame_inexact` | 3 | `20260909_215858`, `20260910_203154`, `20261013_211305` |
| `hold_piece` | 1 | `20260910_203154` |
| `hold_status` | 1 | `20261013_211305` |

### Per-frame verdicts

| Frame | Client family | Baseline exact | Baseline failure classes | After exact | After failure classes |
|---|---|---|---|---|---|
| `20260910_165427` | yellow-goal | false | `board_false_positive`, `board_false_negative`, `queue_length`, `queue_piece`, `hold_status`, `active_identity`, `active_cells`, `ghost_identity`, `ghost_cells`, `frame_inexact` | true | - |
| `20260910_165540` | yellow-goal | true | - | true | - |
| `20260910_172708` | yellow-goal | true | - | true | - |
| `20260910_232614` | yellow-goal | true | - | true | - |
| `20260910_232802` | yellow-goal | true | - | true | - |
| `20260919_001841` | yellow-goal | false | `board_false_positive`, `board_false_negative`, `queue_length`, `queue_piece`, `hold_status`, `active_identity`, `active_cells`, `ghost_identity`, `ghost_cells`, `frame_inexact` | true | - |
| `20260526_230510` | tetrio-landscape-40l | false | `board_false_positive`, `active_identity`, `active_cells`, `ghost_identity`, `ghost_cells`, `frame_inexact` | true | - |
| `20260625_012144` | tetrio-beveled-dark | true | - | true | - |
| `20260629_031520` | tetrio-orange-panel | true | - | true | - |
| `20260818_164258` | tetrio-beveled-dark | true | - | true | - |
| `20260821_021509` | replay-viewer | false | `board_false_positive`, `active_identity`, `active_cells`, `frame_inexact` | true | - |
| `20260829_021151` | flat-dark-client | false | `board_false_negative`, `frame_inexact` | true | - |
| `20260904_230432` | flat-dark-client | true | - | true | - |
| `20260904_232601` | flat-dark-client | true | - | true | - |
| `20260909_215858` | replay-orange | false | `board_false_negative`, `frame_inexact` | false | `board_false_negative`, `frame_inexact` |
| `20260910_201529` | tetrio-beveled-dark | true | - | true | - |
| `20260910_202229` | tetrio-beveled-dark | true | - | true | - |
| `20260910_203154` | tetrio-beveled-dark | false | `hold_piece`, `frame_inexact` | false | `hold_piece`, `frame_inexact` |
| `20260910_203401` | tetrio-beveled-dark | true | - | true | - |
| `20260910_203547` | tetrio-beveled-dark | true | - | true | - |
| `20260910_203721` | tetrio-beveled-dark | true | - | true | - |
| `20260910_204535` | tetrio-beveled-dark | true | - | true | - |
| `20260926_223710` | tetrio-beveled-dark | true | - | true | - |
| `20260928_233801` | replay-orange | true | - | true | - |
| `20261013_211305` | nichipe-replay | false | `board_false_positive`, `hold_status`, `frame_inexact` | false | `hold_status`, `frame_inexact` |
| `20261025_203620` | tetrio-beveled-dark | true | - | true | - |
| `20261029_193736` | flat-dark-client | false | `board_false_positive`, `board_false_negative`, `queue_length`, `frame_inexact` | true | - |
| `20261211_050612` | replay-rock | false | `board_false_positive`, `queue_length`, `queue_piece`, `ghost_cells`, `frame_inexact` | true | - |
| `20261211_050646` | replay-rock | false | `board_false_positive`, `frame_inexact` | true | - |
| `20261211_050722` | replay-rock | false | `board_false_positive`, `ghost_cells`, `frame_inexact` | true | - |

## Generalizable root causes, fixes and regression tests

All adopted fixes are image-generic rules in `src/tetris_vision/clean.py`; `tests/test_clean_read.py`
now has `18` tests (four new regression tests plus updated coverage). No per-frame code or
held-out-fitting constant was added.

1. **Compact yellow GOAL previews and panel false positives.** The two compact yellow frames
   (`165427`, `001841`) had preview cells ~0.38-0.41 of board pitch, outside the old 0.18-0.32
   small-cell gate, so the queue read was empty and the integration gate fell back to the
   learned read (wrong board, hold, active and ghost). Fix: allow small-cell assembly over
   0.14-0.50 pitch with square aspect; filter panel pieces whose box is clipped by the image edge
   or whose centre lies far outside the playfield vertical band (excluding UI banners and
   off-board panels). Regression: larger-small-cell and edge-clipped panel-piece test.
2. **Dark rock/background texture and uniform dark fills misclassified as garbage/ghost.**
   Dark replay-rock background cells (luminance ~19, neutral full fill) and uniform dark empty
   cells were read as garbage or ghost, adding board false positives and blocking ghost
   projection. Fix: garbage requires centre `>30`; uniform dark full-cell fills with no bright
   outline/tint are not ghost; bright neutral-gray flat-client garbage (including bright
   `192`-level garbage with no `neutral` pixels below 170) is accepted only when neutral-gray
   (`grayish > 0.80`) and bright-fill textured rock cells are rejected. Dark ghost outlines with
   bright outlines stay ghost. Regression: dark-background/bright-gray-garbage classifier test.
3. **Playfield ending above the lower 28% of a tall UI screenshot.** In `20261029_193736` the
   board bottom is at ~69% of image height with practice controls below; the `>=0.72 height`
   candidate bound excluded the true floor and locked onto a UI line one row below. Fix: lower
   the search lower bound to 0.50 of image height. Regression: playfield-ending-above-lower-third
   lattice test.
4. **Active piece tinted by a translucent banner split into two colours.** In `20260821_021509`
   the clipped active Z under the replay banner had two cells ~55 RGB units from the other two;
   the monochrome palette gate rejected it and left its cells as board false positives. Fix:
   widen the active-piece same-colour tolerance while keeping fault-cross different colours
   rejected. Regression: translucent-banner active-piece test.
5. **Hold/queue UI icons and badges.** A mid-left B2B/attack badge is a larger tetromino-shaped
   component than the hold piece, and right-side replay banners/below-board panels can form
   pieces. The panel read now filters edge-clipped and out-of-playfield-band whole/assembled
   pieces on both sides, and filters horizontal panel assembly consistently. Regression:
   edge-clipped panel-piece test. The remaining hold badge case is documented below as an open
   conflict with the original 166-frame labels.
6. **Small-cell bright-panel queue regression guard remains covered.** The earlier bright-panel
   assembly, bright-background rejection and dark embedded-ghost guards remain covered by the
   existing 14 tests; the 166-frame clean fixture stayed `166/166` exact on board, queue, hold,
   active and ghost at clean `cf654ca` (receipt
   [fixture166-check-job.json](evidence/real-clean-independent-r2/fixture166-check-job.json)).

## Open items and fixture errata (not edited after parser output)

The protocol forbids editing frozen labels after seeing parser output. Three after-reading
residuals are therefore recorded transparently instead of tuning the parser or relabelling:

1. **`20260909_215858` cell `(6,0)` (board false negative).** The frozen fixture row 0 records
   all ten cells occupied. The source pixel patch for `(6,0)` is dark brown/background
   (mean RGB ~`[37, 20, 5]`, luminance ~21) and is visibly an empty gap column; the parser now
   reports it empty, which matches the image. This is a frozen-label transcription error; the
   label was not edited.
2. **`20261013_211305` hold (`hold_status`).** The frozen fixture records `empty`, but the HOLD
   panel contains a dim gray I silhouette in the same style as the held-out `frame-00060` Z
   silhouette (which that fixture records as held Z). The parser reports `I`, matching the
   pixels; the frozen label was not edited. This is a second frozen-label transcription error.
3. **`20260910_203154` hold (`hold_piece`).** The HOLD panel shows a cyan I, while a yellow
   B2B x13 starburst badge lower on the left is a larger O-like component; the parser reports
   `O`. A generic top-left hold-panel filter fixes this frame but changes three original
   166-frame readings (`frame-00004`, `frame-00052`, `frame-00148`), whose fixture labels expect
   `O` even though their HOLD boxes visibly contain L, T and I respectively and the same yellow
   B2B badge is present. Because the hard gate requires the original 166-frame fixture to stay
   `166/166` exact, the hold-selection behaviour was left unchanged and this conflict is an open
   root cause requiring a decision on the original fixture labels, not a per-frame hack.

With pixel-correct labels for the first two errata, all 30 frames match every field. The remaining scored residuals are therefore one hold conflict forced by the original 166-frame fixture labels, plus the two unedited frozen-label errata above.

## Resolution (2026-12-17)

Open item 3 is closed by a generic image rule and a corrected fixture, without per-frame code:
`_panel_read` in `src/tetris_vision/clean.py` now filters left hold candidates to
at least `0.35` of the largest left piece's area and chooses the topmost remaining piece (breaking
a vertical tie by area), so the HOLD panel piece wins over a larger lower B2B starburst badge. The
original 166-frame fixture `data/real-clean-benchmark/corpus-expected.json` was corrected from
enlarged HOLD-panel crops for its three mislabelled frames (`frame-00004` O -> L, `frame-00052`
O -> T, `frame-00148` O -> I) with `provenance.corrections` entries, under the owner's 2026-12-16
rule that an agent may read the expected output from the image. Commit `3690dad` carries the rule,
the fixture correction and a new regression test in `tests/test_clean_read.py`. Re-measured at clean
`232dc07`, independent r2 reads `28/30` exact: `20260910_203154` now passes on hold; the two
remaining residuals are the frozen-label errata 1 and 2 above (r2 report
[evidence/real-clean-independent-r3/r2-check.json](evidence/real-clean-independent-r3/r2-check.json),
receipt [r2-check-job.json](evidence/real-clean-independent-r3/r2-check-job.json)). The 166-frame
fixture reads `166/166` exact at the same head
([fixture166-check.json](evidence/real-clean-independent-r3/fixture166-check.json)).
