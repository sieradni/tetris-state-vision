# Label adjudication for groups 3 and 5 (2026-12-21)

Verdicts come from viewing the grid and plain crops (and magnified crops in `C:/tmp/tetris-video/adj35/`). No fixture or label file was edited.

## Group 3

- **`WCD-a8Kr0vk_t311.00_P1` — floating: ACCEPT VERIFIER.** Row 4 col 0 is gray garbage, and its neighbours (0,3) and (1,4) are empty holes; it has no locked 4-neighbour path to row 0. `floating_cells` should be `[[0,4]]`; all other scored fields match.
- **`JqxkocEfoVc_t036.00` — rows 7,8,9: ACCEPT VERIFIER.** A bright pink/red vertical Z piece occupies (4,7), (4,8), (5,8), (5,9). It sits on occupied (4,6) in the same stack, so it is locked, not active or ghost. Primary rows 7-9 omitted it; verifier rows are right. No floating cells (connected through row 6).
- Other group-3 differences are occluded-cell convention only (primary vs verifier list different overlay cells); no scored-field error found.

## Group 5

- **`cat9TbAwRWU_t249.00` — rows 0-10: KEEP PRIMARY.** Magnified view shows primary rows exactly: row 0 `####..####` (green/green/red/red, empty cols 4-5, purple/blue/yellow/yellow), row 1 same, row 2 all ten, row 3 `######.###`, row 4 `###..#####`, row 5 `..##...###`, row 6 `...#.....#`, rows 7-10 cyan cell only at col 9. Verifier rows are shifted/wrong. Active T cells match (same set); occluded-only difference.
- **`YALbig68rpc_t255.00` — ghost: ACCEPT VERIFIER.** Four dark cells with green outlines sit above the stack in an S shape at (3,2),(4,2),(4,3),(5,3), matching the active green S orientation. Primary “no ghost” is wrong; board rows are fine (ghost cells are empty in rows).
- **`YALbig68rpc_t259.00` — rows 4,5 and floating: ACCEPT VERIFIER.** Yellow locked cells are visible at cols 0-1 in rows 4-5 behind/beside the flare; rows 4-5 are `##....####`. Because rows 0-3 are empty, these four cells join the floating list: 16 cells total. Primary treated them as empty under the flare.
- **`itiBl4O-Og8_t193.00` — rows 13,14 / active: UNCERTAIN.** The four green S cells at (4,13),(5,13),(5,14),(6,14) are clear. They look like locked green minos (same shading/highlight, sit on stack) and there is no ghost; however no other active piece is visible and this is not a line-clear flash. Primary says locked/no active; verifier says active S and removes them from rows 13-14. Image alone cannot distinguish active resting S from locked S.
- **`itiBl4O-Og8_t197.00` — row 7: ACCEPT VERIFIER; rows 3-6: KEEP PRIMARY.** Row 7 shows visible white face garbage across all ten cells (col 1 behind the beam), so row 7 is `GGGGGGGGGG` and those cells belong in `garbage_cells`. Rows 3-6 are a solid white line-clear flash, not locked garbage blocks; primary’s empty best reading with every cell in `occluded_cells` and the unreadable note follows the label rule better than verifier’s `G`. If row 7 is corrected, the floating set should also include the row-7 cells (they are separated from rows 0-2 by the unreadable/flash rows); primary’s 37-cell floating list is consistent with its empty rows 3-7.
- **`bkGng6XOUqU_t253.00` — active identity: KEEP PRIMARY S.** The tan cells (0,12),(0,13),(1,13),(1,14) form top-right, middle pair, bottom-left — vertical S, not Z. Verifier’s Z is wrong.
- Other group-5 differences are occluded-cell conventions or equivalent field order.

## Summary

Clear primary label errors: group-3 `WCD t311` floating; `Jqx t036` locked Z rows 7-9; group-5 `YAL t255` ghost; `YAL t259` rows 4-5 + floating; `iti t197` row 7 garbage. Ambiguous active/locked: `iti t193` rows 13-14 / active. All other disputed scored fields favour primary.
