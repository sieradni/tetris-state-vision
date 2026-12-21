# Event and solver-diagram clean read, set r2 (4 screenshots, 2026-12-21)

This report records the clean-read pass over the four screenshots supplied in the
2026-12-21 request: three real TETR.IO winter/scenery screenshots in the frozen
`event-r2` fixture and one 210x358 solver-card board diagram in the frozen `diagram-r1`
fixture. It records provenance, the generic parser changes, the closing clean-head
readings over every frozen fixture, and the remaining known trade-off.

## Fixtures, provenance and reading method

- **Source images:** the four chat attachments were saved in the project as WebP/PNG
  files with the attachment SHA-256 values. The three event images are
  `data/real-clean-benchmark/event-r2/event_winter_kite.webp` (1600x1162, SHA-256
  `5268533f...cf469`), `event_winter_bridge.webp` (1600x1145, SHA-256
  `0afabe7a...08ae`) and `replay_scenery_teesa.webp` (SHA-256 recorded in the
  fixture). The solver card is
  `data/real-clean-benchmark/diagram-r1/solver_card_board_diagram.png` (210x358,
  SHA-256 `b2ffa378...c42c`).
- **Fixtures:** `data/real-clean-benchmark/event-r2-expected.json` and
  `data/real-clean-benchmark/diagram-r1-expected.json`, frozen before the closing
  parser fixes and committed in `1f567ab`. They record bottom-first board rows
  (`#` locked, `G` neutral garbage, `.` empty), queue, hold, active piece/cells,
  ghost piece/cells, board rectangle, image hashes and provenance.
- **Reading method:** four independent Freebuff coding agents with image viewing read
  the labels from the images themselves, not from parser output. They used enlarged
  board-grid and panel crops, cell-centre RGB medians, and the frame's own
  hold/queue palette to confirm piece types. The `frozen` note records that the
  parser had already run on the images earlier in the same session before the label
  readers were asked to read them, so these labels are a diagnostic/dev set and not a
  blind baseline. The bridge reader noted that the "6" combo popup overlaps ghost
  cells; the fixture's one label correction fixed three 11-character board rows.
- **Solver card policy:** the card has no hold, queue, active or ghost panel and no
  palette, so piece types remain unknown by policy; the fixture scores occupancy,
  queue, hold, active and ghost only.

## Generic parser changes

All changes are generic structural rules in `src/tetris_vision/clean.py` and are
committed at clean head `33ee629912a2402b8c40b62dc76f4263ac9b4a56` (clean.py SHA-256
`0fbf06c3b5c7beac4e83a2e9efb83221216fc9622b5225f70e44cdf76efb4254`):

- **Frameless 10x20 solver diagram:** `_frameless_grid` recovers a bare grid when
  all internal column and row lines and the floor line carry edge support over the
  full board span, then fits the grid lines by least squares. Types stay unknown.
- **Frosted/snow and scenery panels:** garbage accepts full neutral gray fills with
  bright snow caps; `_is_garbage` keeps snow-capped gray cells occupied while empty
  dark scenery stays empty. Panel reading keeps queue/hold icons, including frosted
  and blurred previews, and preserves observed order.
- **Thick and weak inner floors:** `_inner_floor` now keeps the original strong
  ringing-chain climb, then accepts a separated weak inner floor line (support above
  `0.30`, below `0.50`) only when its centre sits `0.25..0.60` cells above the floor
  and at least `0.15` cells clear of it. This fixes the winter kite thick frame
  without climbing across a full-cell grid line.
- **Bottom-frame row comb:** `evaluate` applies an inner-row base only to an
  unskewed bottom candidate whose floor line is strong, whose shifted line is weak
  and separated by `0.30..0.75` cells, and whose midpoint is empty. This restores the
  old lattice on blurred/downscaled frames while keeping the thick frame anchored.
- **Active/ghost handling:** top-clipped active candidates with one strong and up to
  three matching partial cells are admitted; active, ghost and locked occupancy stay
  separate.
- **Occupancy guard:** a diagonal saturated-streak rejection was removed after it
  rejected a real perspective-rendered orange L cell; the frozen event, diagram and
  corpus fixtures remain exact without it.

## Closing readings at clean head `33ee629`

Bounded evidence groups (2048 MiB, 1800 s, 1000 work items each) all passed with
`git_dirty: false` at `33ee629`: group A `452.39` s, peak `624,816,128` B; group B
`630.444` s, peak `829,038,592` B; group C `383.019` s, peak `679,464,960` B. Reports
and receipts are in [docs/evidence/event-r2-r1/](evidence/event-r2-r1/), including
`summary-A.json`, `summary-B.json`, `summary-C.json` and `group-{A,B,C}-job.json`.
The clean unit module run at `33ee629` passed `67` tests in `248.821` s (`251.701` s
wall, peak `820,482,048` B) in
[unit.log](evidence/event-r2-r1/unit.log) /
[unit-job.json](evidence/event-r2-r1/unit-job.json).

| Fixture | Exact frames | Board F1 | Queue exact | Hold exact | Active exact | Ghost exact |
|---|---:|---:|---:|---:|---:|---:|
| `event-r2` | 3 / 3 | 1.0000 | 3 / 3 | 3 / 3 | 3 / 3 | 3 / 3 |
| `diagram-r1` | 1 / 1 | 1.0000 | 1 / 1 | 1 / 1 | 1 / 1 | 1 / 1 |
| corpus | 166 / 166 | 1.0000 | 166 / 166 | 166 / 166 | 1.0000 | 1.0000 |
| video-match-r1 | 20 / 20 | 1.0000 | 20 / 20 | 20 / 20 | 1.0000 | 1.0000 |
| video-match-r2 | 32 / 32 | 1.0000 | 32 / 32 | 32 / 32 | 1.0000 | 1.0000 |
| video-match-r3 | 9 / 9 | 1.0000 | 9 / 9 | 9 / 9 | 1.0000 | 1.0000 |
| robustness-r1 | 30 / 30 | 1.0000 | 30 / 30 | 30 / 30 | 1.0000 | 1.0000 |
| independent | 9 / 9 | 1.0000 | 9 / 9 | 9 / 9 | 1.0000 | 1.0000 |
| independent-r2 | 28 / 30 | 0.9996 | 30 / 30 | 29 / 30 | 1.0000 | 1.0000 |
| independent-r3 | 10 / 10 | 1.0000 | 10 / 10 | 10 / 10 | 1.0000 | 1.0000 |
| holdout-r1 | 27 / 32 | 0.9698 | 32 / 32 | 32 / 32 | 0.9375 | 0.9375 |
| holdout-r2 | 22 / 36 | 0.8912 | 32 / 36 | 30 / 36 | 0.8611 | 0.7778 |
| calibration-r2 | 107 / 151 | 0.9517 | 141 / 151 | 147 / 151 | 0.8477 | 0.8609 |
| piece-types-r1 | 26 / 30 typed-exact | - | - | - | - | - |

For `event-r2`, the board totals are `234` true cells, `0` false positives and `0`
false negatives; queue, hold, active identity/cells and ghost identity/cells are all
`1.0000`. For `diagram-r1`, the board totals are `96` true cells, `0` false
positives and `0` false negatives, with empty queue/hold and absent active/ghost.

Frozen-fixture comparison against the previous closing audit
(`docs/evidence/clean-gaps-r1-fix/final-*.json`): no frame that was exact before lost
exactness. Calibration-r2 gained three exact frames (`cal2_7_daef9b_blur`,
`cal2_c_4_4e41f6_per`, `cal2_c_11_11f4a7_down`) and improved from `104 / 151` to
`107 / 151`; piece-types-r1 improved from `1,421 / 1,431` correct, `0` wrong, `10`
unknown and `24 / 30` typed-exact to `1,427 / 1,431` correct, `1` wrong (`J->I`),
`3` unknown and `26 / 30`; holdout-r2 active exact improved from `30 / 36` to `31 /
36` at the same `22 / 36` frame-exact score. One known trade-off is recorded:
holdout-r2 queue exact moved from `33 / 36` to `32 / 36` on the blurred
`h2_blur_2_13211305` frame (the stricter bottom-frame lattice changes its blurry
panel split and adds a leading `O` preview). That frame was already inexact for
active/ghost; the lattice change makes its active `T` exact instead. The corpus,
robustness-r1, independent and video-match fixtures stay exact with zero frame
regressions.

Every read remains a review request; this is a clean structural parser pass, not a
product accuracy claim.
