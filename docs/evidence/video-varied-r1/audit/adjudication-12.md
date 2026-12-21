# Video-varied-r1 second-read adjudication, groups 1 and 2 (2026-12-21)

Verdicts from the independent group 1 and 2 adjudication pass (agent report returned in chat; the
agent hit its tool time limit before writing this file, so this record was transcribed from its
returned verdicts and checked against the images and crops).

Group 1 and group 2 blind second reads are `runs/video-intake/labels-verify-1.json` and
`runs/video-intake/labels-verify-2.json` (8 frames each). The group 1 and 2 adjudication compared
every scored field against `data/real-clean-benchmark/video-varied-r1-expected.json`. Occluded-cell
list differences are reader convention unless tied to a corrected lattice.

## Accepted corrections

| Frame | Correction | Evidence |
|---|---|---|
| `BPhzi-fWd5Q_t266.00_R` | Rows 4 and 6 corrected to `G.##GG##G#` and `##########`; garbage is the verified 40-cell set (rows 0-3 with hole c1 plus row4 cells c0,c4,c5,c8); floating none. | Plain/full crops show flash-covered cells at row4 c2,3,6,7,9 and row6 c0-9 as coloured, not garbage/empty. Occlusion list kept from the first read (flash/overlay convention). |
| `yuBlGORFLmo_t242.00_R` | Row 5 corrected to `#######.##` (red locked cell at `(6,5)`). | Plain crop shows a red locked cell at `(6,5)`. |
| `jdEIQ17AS6Y_t1703.00_R` | True lattice `board_rect [166,244,298,592]`, verified rows 0-8, garbage rows 0-2 (28 cells), active I row 20, ghost I row 7, true-lattice occlusion list. Row 2 read all garbage under the white `4` overlay; rows 0-1 keep hole c7. | Inner white border is `x166..464, y244..836`; the first read's `y=271..870` was one row low. Plain/full crops show the board shifted one row up. |

## Kept primary

| Frame/field | Verdict |
|---|---|
| `jdEIQ17AS6Y_t1703.00_L` | Keep primary row 8 (`....##....`) and ghost rows 9-10. |
| `Nzm3tagr68s_t067.00`, `Wi_vR69GveQ_t073.00`, `cgOp7-Mty34_t259.00` hold | Keep primary `empty`; the gray 4-block bar is the empty hold placeholder. |
| `aT0fAYapGyU` floating cells | Keep primary floating-cell lists; rows show a disconnected right-side component. |
| Group 1/2 occlusion-only differences | Keep primary lists as reader convention (except the corrected true-lattice `jdEIQ17AS6Y_t1703.00_R`). |
| Group 4 clipped active cells | Fixture keeps full inferred tetrominoes; verifier listed visible cells only. |
