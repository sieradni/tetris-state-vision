# Varied real-video evaluation set r1

**Status (2026-12-21): frozen evaluation set with a complete second-read label audit, corrected labels and a clean baseline at `5ffc946`.** This is a second evaluation tier built from public gameplay videos, not training data. It does not replace the clean PNG priority. No parser change was made from these scores.

## What is frozen

- **20 videos, 40 frames**, exactly 2 frames per video; every video is one group and all 40 frames are in the `test` split. The largest video share is 2/40 = 5%, below the 10% cap.
- **Clients:** 10 TETR.IO videos, 5 Jstris videos and 5 other-client videos (Tetris 99 ×2, Puyo Puyo Tetris 2, Tetris Effect Connected, EA Tetris Mobile).
- **Client families (15):** `ea-tetris-mobile` 2, `jstris-1v1-bots` 2, `jstris-desktop` 2, `jstris-mobile` 4, `jstris-replay` 2, `puyo-puyo-tetris-2` 2, `tetr-io-1v1` 6, `tetr-io-broadcast` 2, `tetr-io-browser-mobile` 2, `tetr-io-desktop` 4, `tetr-io-duo` 2, `tetr-io-event` 2, `tetr-io-mobile` 2, `tetris-99` 4, `tetris-effect-connected` 2 frames.
- **Strata (8 frames each):** `jstris`, `other-guideline`, `tetr-io-desktop`, `tetr-io-replay-1v1`, `unusual-capture`.
- **Tier split:** 24 clear-video frames from 12 videos; 16 wild-video frames from 8 videos. The clear-video tier is the primary video diagnostic; wild-video is a separate stress diagnostic.
- **Frozen files:**
  - `data/real-clean-benchmark/video-varied-r1/` — 40 selected PNG frames.
  - `data/real-clean-benchmark/video-varied-r1-manifest.json` — source URL, channel, date, licence, video format, resolution/fps, clip and frame SHA-256, crop rectangle, stratum and tier.
  - `data/real-clean-benchmark/video-varied-r1-expected.json` — agent-read labels after the 2026-12-21 audit; SHA-256 `ed605a21c3136825cb52bb9182d6dd2c48f8e7f245e2b407dc0e86d2b425fa5d`. The pre-audit SHA-256 was `c241d080a82d40e918e36f5f3018c6108669aeaff375ac406aa39de732d33906`.
  - Raw clips stay outside the repository under `C:/tmp/tetris-video/clips/`; only the selected PNGs and metadata are committed.

## Provenance and labels

Candidate search scanned 285 unique YouTube candidate records; 29 passed metadata and thumbnail inspection. Twenty-eight short sections were downloaded, and contact-sheet review selected two active-play frames per video. Unsuitable candidates were dropped after viewing: Snowball Board event footage (not 10x20), a cropped TV capture, a tiny handcam board, a cropped-top Jstris replay, a Puyo-only view and a waiting-room stream. The fixture stores the exact source/crop metadata per frame in the manifest and fixture.

Five vision readers read eight frames each from enlarged gridded board overlays, ungridded enlarged board crops, hold/next context crops and full-frame previews. Labels came only from images, never from parser output, fixtures or replay logs. Rows are bottom-first; unknown is not empty; where a mode renders no hold, active piece or ghost, the label says so.

### Independent second-read audit (2026-12-21)

All five blind second reads are complete and committed at `docs/evidence/video-varied-r1/audit/labels-verify-1.json` through `labels-verify-5.json` (8 frames each; copied from `runs/video-intake/`, hashes recorded in `label-audit-r2.json`). The comparison covered all scored fields on all 40 frames; 28 frames had at least one difference, mostly occluded-cell reader conventions or clipped/above-top active cells. Image adjudication accepted eight frame corrections and kept the primary read on the other disagreements:

- `BPhzi-fWd5Q_t266.00_R`: rows 4 and 6 corrected under the S-spin flash to `G.##GG##G#` and `##########`; garbage is the verified 40-cell set.
- `yuBlGORFLmo_t242.00_R`: row 5 corrected to `#######.##` (red cell at `(6,5)`).
- `jdEIQ17AS6Y_t1703.00_R`: true lattice from the inner white border, `board_rect [166,244,298,592]`; rows 0-8, garbage rows 0-2 (28 cells), active I row 20, ghost I row 7 and true-lattice occlusion list corrected.
- `WCD-a8Kr0vk_t311.00_P1`: `floating_cells` is `[[0,4]]` for the isolated gray garbage cell.
- `JqxkocEfoVc_t036.00`: locked red Z cells added at `(4,7),(4,8),(5,8),(5,9)` (rows 7-9).
- `YALbig68rpc_t255.00`: ghost S restored at `(3,2),(4,2),(4,3),(5,3)`.
- `YALbig68rpc_t259.00`: rows 4-5 corrected to `##....####` for the yellow 2x2 locked block; floating cells are 16.
- `itiBl4O-Og8_t197.00`: row 7 restored to `GGGGGGGGGG`; rows 3-6 stay the unreadable empty best reading under the line-clear flash; garbage is 37 cells, floating cells are 47, and the occlusion list follows the second read.

Kept primary: `jdEIQ17AS6Y_t1703.00_L` row 8 and ghost rows 9-10; group 2 hold `empty` on `Nzm3tagr68s_t067.00`, `Wi_vR69GveQ_t073.00` and `cgOp7-Mty34_t259.00` (the gray bar is the empty hold placeholder); `cat9TbAwRWU_t249.00` rows; `bkGng6XOUqU_t253.00` active S; and `itiBl4O-Og8_t193.00` rows 13-14, where active-vs-locked is ambiguous so the primary locked/no-active read is kept. Group 4 active cells keep full inferred tetrominoes for cells clipped above the top border (the verifier listed visible cells only). Reader-convention occlusion differences are recorded in `docs/evidence/video-varied-r1/audit/label-diff-summary.json`; the audit record is `docs/evidence/video-varied-r1/label-audit-r2.json` (before/after corrected field deltas against the fixture at `769c802`, plus committed source hashes) and `docs/evidence/video-varied-r1/audit/adjudication-12.md` / `adjudication-35.md`. The earlier `docs/evidence/video-varied-r1/label-audit.json` is retained unchanged as history.

All ruler discrepancies reported by the first readers were adjudicated earlier against the images and the crops were rebuilt: `cgOp7-Mty34_t259`, `7hspS8lfuq8`, `fdQEzQVLaio`, `itiBl4O-Og8`, and the left tile of `XZktMFpcHtE`. Clipped active cells on the two `XZktMFpcHtE` frames were completed to four cells from piece shape and ghost orientation.

## Clean baseline at `5ffc946` (corrected labels)

- Parser frozen before any scoring: `clean.py` SHA-256 `24fce5a42ec2903867c3bc4a53581c9503f28a5bc684006b1adba0908935e857`, checkpoint `src/tetris_vision/example-checkpoint`; fixture `frozen_parser.head` = `e3f255ba5a2a310afc4f24ae6c9cb16bde2ddb24`.
- Bounded run receipt `docs/evidence/video-varied-r1/baseline-r2-job.json` (copied from `runs/video-varied-baseline-r6-job.json`): `passed`, exit `0`, `91.512` s, peak `551,804,928` B (0.51 GiB), ceiling `1,024` MiB, wall `300` s, work `100`; `git_dirty: false`, recorded HEAD `5ffc946ecde7b44771e807e456b41c8da48d8ab6`. Host memory pressure refused `runs/video-varied-baseline-r3-job.json` and `r4-job.json` at the `2,048` MiB admission (exit `125`) and killed `r5` mid-run at `1,024` MiB; all three receipts are retained as history and are not used.
- Command (job receipt records the inner argv):

```text
.venv/Scripts/python.exe -X utf8 scripts/run_bounded.py --memory-mib 1024 --wall-seconds 300 --work-items 100 --threads 1 --receipt runs/video-varied-baseline-r6-job.json -- "C:/Users/micha/Code/tetris-state-vision/.venv/Scripts/python.exe" -X utf8 scripts/eval_independent_clean.py --fixture data/real-clean-benchmark/video-varied-r1-expected.json --report runs/video-varied-baseline-r6.json
```

- Full report: `docs/evidence/video-varied-r1/baseline-r2.json` (SHA-256 `71832a04cc387d1ef251c9fb42ddd8e1a23d3abc9f40d2579b12b246a2cb71ca`); derived summary: `docs/evidence/video-varied-r1/summary-r2.json` (SHA-256 `cd9e176e8e0f1e7eef5c39247372ddd5cb87f397200bf9d931da46b61f508827`), regenerated by `.venv/Scripts/python.exe -X utf8 docs/evidence/video-varied-r1/derive_summary.py --report docs/evidence/video-varied-r1/baseline-r2.json --out docs/evidence/video-varied-r1/summary-r2.json`.
- The initial baseline at `b263a13` used the pre-audit labels (`docs/evidence/video-varied-r1/baseline.json`, `baseline-job.json`, `summary.json`); it is retained as history and is not the current baseline. An earlier dirty baseline attempt is retained under `runs/video-intake/dirty-baseline/`.

### Overall results

| Metric | Value |
|---|---:|
| Exact frames | 9/40 (22.50%) |
| Board TP / FP / FN / TN | 1823 / 1036 / 316 / 4825 |
| Board precision / recall / F1 | 0.6376 / 0.8523 / 0.7295 |
| Board accuracy (all cells) | 0.8310 |
| Board accuracy (visible cells) | 0.8338 |
| Exact boards | 11/40 (visible-exact 13/40) |
| Queue exact boards / slot accuracy | 23/40 / 0.6611 |
| Hold exact boards | 24/40 |
| Active exact boards (identity, cells) | 17/40 (20/40, 17/40) |
| Ghost exact boards (identity, cells) | 18/40 (21/40, 18/40) |
| Mean corner error (cells) | 2.1082 |
| Confidence envelope | in-envelope 6/40, in-envelope exact 4, false confident 2, refused 34, uncertain 0 |

The confidence envelope refuses 34 of 40 varied-video frames; of the 6 admitted frames, 4 are exact and 2 are false confident (`cgOp7-Mty34_t255.00`, `XZktMFpcHtE_t174.00_L`). Treat in-envelope video figures as a tiny, uncalibrated sample; the primary baseline numbers above include refusals as failures, consistent with the clean evaluation convention. The 2026-12-21 label audit left the exact frame count at `9/40` and changed board TP/FP/FN/TN and active/ghost counts slightly versus the initial baseline (`1821/1038/305/4836`, F1 `0.7306`, active exact `18/40`, ghost exact `17/40`); the corrected numbers above are the current record.

### Tier results

| Tier | Frames | Exact | Exact boards | Board F1 | Accuracy | Visible accuracy | Queue exact | Hold exact | Active exact | Ghost exact | Mean corner error |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| clear-video | 24 | 5 (20.83%) | 6 | 0.7235 | 0.8298 | 0.8335 | 15 | 17 | 10 | 9 | 2.4323 |
| wild-video | 16 | 4 (25.00%) | 5 | 0.7381 | 0.8328 | 0.8344 | 8 | 7 | 7 | 9 | 1.6221 |

Failure taxonomy counts are per frame and sum to more than 40 when a frame has several failure kinds:

| Failure | Frames |
|---|---:|
| `active_cells` | 23 |
| `active_identity` | 20 |
| `board_false_negative` | 18 |
| `board_false_positive` | 27 |
| `board_occluded_cell_error` | 10 |
| `frame_inexact` | 31 |
| `ghost_cells` | 22 |
| `ghost_identity` | 19 |
| `hold_piece` | 7 |
| `hold_status` | 9 |
| `queue_length` | 13 |
| `queue_piece` | 17 |

### Per-video results

| Video | Client family | Tier | Channel | Licence | Resolution / fps | Exact | Board | Queue | Hold | Active | Ghost |
|---|---|---|---|---|---|---:|---:|---:|---:|---:|---:|
| `5Rt5dSm1mN0` | tetr-io-desktop | clear-video | Wumbotize | None | 1920x1080 / 30 | 2/2 | 2/2 | 2/2 | 2/2 | 2/2 | 2/2 |
| `7hspS8lfuq8` | jstris-mobile | clear-video | ore 100 | None | 720x1280 / 14 | 0/2 | 0/2 | 2/2 | 2/2 | 0/2 | 0/2 |
| `BPhzi-fWd5Q` | tetr-io-1v1 | wild-video | TETR.IO: High Level Gameplay | None | 1920x1080 / 60 | 1/2 | 1/2 | 2/2 | 1/2 | 2/2 | 2/2 |
| `JqxkocEfoVc` | jstris-desktop | clear-video | Maosense | None | 1920x1080 / 30 | 0/2 | 0/2 | 2/2 | 2/2 | 2/2 | 0/2 |
| `Nzm3tagr68s` | tetr-io-mobile | clear-video | szymonn | None | 1280x640 / 24 | 1/2 | 2/2 | 2/2 | 1/2 | 2/2 | 2/2 |
| `UtNpwYFV14g` | jstris-replay | clear-video | TSTdoll | Creative Commons Attribution license (reuse allowed) | 786x480 / 30 | 0/2 | 0/2 | 2/2 | 2/2 | 0/2 | 0/2 |
| `WCD-a8Kr0vk` | tetr-io-duo | clear-video | Promooooooo | None | 1920x1080 / 60 | 2/2 | 2/2 | 2/2 | 2/2 | 2/2 | 2/2 |
| `Wi_vR69GveQ` | tetr-io-browser-mobile | clear-video | The5thmilkiway | None | 1920x1440 / 60 | 0/2 | 0/2 | 0/2 | 2/2 | 0/2 | 0/2 |
| `XZktMFpcHtE` | jstris-1v1-bots | wild-video | Marshmel | None | 1920x1080 / 30 | 0/2 | 0/2 | 2/2 | 2/2 | 0/2 | 0/2 |
| `YALbig68rpc` | tetris-99 | wild-video | Wumbotize | None | 1920x1080 / 30 | 0/2 | 1/2 | 0/2 | 0/2 | 1/2 | 1/2 |
| `_zyYasrOVUA` | ea-tetris-mobile | clear-video | TapGameplay | None | 1920x1080 / 60 | 0/2 | 0/2 | 0/2 | 0/2 | 0/2 | 0/2 |
| `aT0fAYapGyU` | tetr-io-desktop | clear-video | TETR.IO: High Level Gameplay | None | 1920x1080 / 60 | 0/2 | 0/2 | 0/2 | 0/2 | 0/2 | 0/2 |
| `bkGng6XOUqU` | tetris-effect-connected | wild-video | RalphJeremy65 | None | 1920x1080 / 60 | 0/2 | 0/2 | 0/2 | 0/2 | 0/2 | 1/2 |
| `cat9TbAwRWU` | tetris-99 | wild-video | Doremy | None | 1916x1080 / 30 | 0/2 | 0/2 | 0/2 | 0/2 | 0/2 | 1/2 |
| `cgOp7-Mty34` | tetr-io-event | clear-video | Riviclia | None | 1280x720 / 60 | 0/2 | 0/2 | 2/2 | 1/2 | 1/2 | 1/2 |
| `fdQEzQVLaio` | jstris-mobile | clear-video | ore 100 | None | 960x1728 / 30 | 0/2 | 0/2 | 0/2 | 2/2 | 0/2 | 0/2 |
| `itiBl4O-Og8` | puyo-puyo-tetris-2 | clear-video | Wumbotize | None | 1920x1080 / 30 | 0/2 | 0/2 | 1/2 | 1/2 | 1/2 | 2/2 |
| `jdEIQ17AS6Y` | tetr-io-broadcast | wild-video | TETR.​IO World Series | None | 1920x1080 / 60 | 0/2 | 0/2 | 0/2 | 0/2 | 0/2 | 0/2 |
| `sUwl8IiMob0` | tetr-io-1v1 | wild-video | TETR.IO: High Level Gameplay | None | 1920x1080 / 60 | 2/2 | 2/2 | 2/2 | 2/2 | 2/2 | 2/2 |
| `yuBlGORFLmo` | tetr-io-1v1 | wild-video | TETRIO REPLAYS | None | 1920x1080 / 60 | 1/2 | 1/2 | 2/2 | 2/2 | 2/2 | 2/2 |

### Per-frame results

| Sample | Tier | Exact | Board | Queue | Hold | Active | Ghost | Occluded errors | Corner error | Failures |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|---|
| `sUwl8IiMob0_t065.00_L` | wild-video | yes | yes | yes | yes | yes | yes | 0 | 0.0000 | — |
| `sUwl8IiMob0_t065.00_R` | wild-video | yes | yes | yes | yes | yes | yes | 0 | 0.0000 | — |
| `BPhzi-fWd5Q_t266.00_L` | wild-video | yes | yes | yes | yes | yes | yes | 0 | 0.0000 | — |
| `BPhzi-fWd5Q_t266.00_R` | wild-video | no | no (FP 1, FN 12) | yes | no | yes | yes | 7 | 0.0000 | `board_false_positive`, `board_false_negative`, `board_occluded_cell_error`, `hold_piece`, `frame_inexact` |
| `aT0fAYapGyU_t275.00` | clear-video | no | no (FP 4, FN 0) | no | no | no | no | 0 | 0.0000 | `board_false_positive`, `queue_piece`, `hold_status`, `active_identity`, `active_cells`, `ghost_identity`, `ghost_cells`, `frame_inexact` |
| `aT0fAYapGyU_t279.00` | clear-video | no | no (FP 4, FN 0) | no | no | no | no | 0 | 0.0000 | `board_false_positive`, `queue_piece`, `hold_status`, `active_identity`, `active_cells`, `ghost_identity`, `ghost_cells`, `frame_inexact` |
| `yuBlGORFLmo_t242.00_L` | wild-video | yes | yes | yes | yes | yes | yes | 0 | 0.0000 | — |
| `yuBlGORFLmo_t242.00_R` | wild-video | no | no (FP 0, FN 2) | yes | yes | yes | yes | 2 | 0.0000 | `board_false_negative`, `board_occluded_cell_error`, `frame_inexact` |
| `WCD-a8Kr0vk_t311.00_P1` | clear-video | yes | yes | yes | yes | yes | yes | 0 | 0.0714 | — |
| `WCD-a8Kr0vk_t315.00_P1` | clear-video | yes | yes | yes | yes | yes | yes | 0 | 0.1000 | — |
| `Nzm3tagr68s_t067.00` | clear-video | no | yes | yes | no | yes | yes | 0 | 0.0000 | `hold_status`, `frame_inexact` |
| `Nzm3tagr68s_t071.00` | clear-video | yes | yes | yes | yes | yes | yes | 0 | 0.0000 | — |
| `Wi_vR69GveQ_t073.00` | clear-video | no | no (FP 9, FN 12) | no | yes | no | no | 0 | 9.1029 | `board_false_positive`, `board_false_negative`, `queue_length`, `queue_piece`, `active_identity`, `active_cells`, `ghost_identity`, `ghost_cells`, `frame_inexact` |
| `Wi_vR69GveQ_t077.00` | clear-video | no | no (FP 14, FN 50) | no | yes | no | no | 0 | 9.0801 | `board_false_positive`, `board_false_negative`, `queue_length`, `queue_piece`, `active_identity`, `active_cells`, `ghost_identity`, `ghost_cells`, `frame_inexact` |
| `cgOp7-Mty34_t255.00` | clear-video | no | no (FP 0, FN 4) | yes | yes | yes | yes | 1 | 0.0000 | `board_false_negative`, `board_occluded_cell_error`, `frame_inexact` |
| `cgOp7-Mty34_t259.00` | clear-video | no | no (FP 16, FN 23) | yes | no | no | no | 7 | 2.0932 | `board_false_positive`, `board_false_negative`, `board_occluded_cell_error`, `hold_status`, `active_cells`, `ghost_cells`, `frame_inexact` |
| `5Rt5dSm1mN0_t065.00` | clear-video | yes | yes | yes | yes | yes | yes | 0 | 0.0000 | — |
| `5Rt5dSm1mN0_t069.00` | clear-video | yes | yes | yes | yes | yes | yes | 0 | 0.1419 | — |
| `jdEIQ17AS6Y_t1703.00_L` | wild-video | no | no (FP 112, FN 0) | no | no | no | no | 3 | 0.0000 | `board_false_positive`, `board_occluded_cell_error`, `queue_length`, `queue_piece`, `hold_piece`, `active_identity`, `active_cells`, `ghost_identity`, `ghost_cells`, `frame_inexact` |
| `jdEIQ17AS6Y_t1703.00_R` | wild-video | no | no (FP 129, FN 2) | no | no | no | no | 7 | 1.0241 | `board_false_positive`, `board_false_negative`, `board_occluded_cell_error`, `queue_length`, `queue_piece`, `hold_status`, `active_cells`, `ghost_identity`, `ghost_cells`, `frame_inexact` |
| `JqxkocEfoVc_t032.00` | clear-video | no | no (FP 4, FN 0) | yes | yes | yes | no | 0 | 0.0000 | `board_false_positive`, `ghost_identity`, `ghost_cells`, `frame_inexact` |
| `JqxkocEfoVc_t036.00` | clear-video | no | no (FP 4, FN 0) | yes | yes | yes | no | 0 | 0.0000 | `board_false_positive`, `ghost_identity`, `ghost_cells`, `frame_inexact` |
| `UtNpwYFV14g_t060.00` | clear-video | no | no (FP 6, FN 0) | yes | yes | no | no | 0 | 0.0000 | `board_false_positive`, `active_identity`, `active_cells`, `ghost_identity`, `ghost_cells`, `frame_inexact` |
| `UtNpwYFV14g_t064.00` | clear-video | no | no (FP 6, FN 0) | yes | yes | no | no | 0 | 0.0000 | `board_false_positive`, `active_identity`, `active_cells`, `ghost_identity`, `ghost_cells`, `frame_inexact` |
| `7hspS8lfuq8_t034.00` | clear-video | no | no (FP 14, FN 12) | yes | yes | no | no | 0 | 0.9746 | `board_false_positive`, `board_false_negative`, `active_identity`, `active_cells`, `ghost_cells`, `frame_inexact` |
| `7hspS8lfuq8_t038.00` | clear-video | no | no (FP 13, FN 11) | yes | yes | no | no | 0 | 0.9746 | `board_false_positive`, `board_false_negative`, `active_identity`, `active_cells`, `ghost_cells`, `frame_inexact` |
| `fdQEzQVLaio_t093.00` | clear-video | no | no (FP 45, FN 24) | no | yes | no | no | 0 | 5.2241 | `board_false_positive`, `board_false_negative`, `queue_length`, `queue_piece`, `active_cells`, `ghost_identity`, `ghost_cells`, `frame_inexact` |
| `fdQEzQVLaio_t097.00` | clear-video | no | no (FP 17, FN 39) | no | yes | no | no | 0 | 4.6722 | `board_false_positive`, `board_false_negative`, `queue_length`, `queue_piece`, `active_identity`, `active_cells`, `ghost_identity`, `ghost_cells`, `frame_inexact` |
| `XZktMFpcHtE_t174.00_L` | wild-video | no | no (FP 4, FN 23) | yes | yes | no | no | 0 | 1.9560 | `board_false_positive`, `board_false_negative`, `active_identity`, `active_cells`, `ghost_identity`, `ghost_cells`, `frame_inexact` |
| `XZktMFpcHtE_t174.00_R` | wild-video | no | no (FP 6, FN 0) | yes | yes | no | no | 0 | 0.0000 | `board_false_positive`, `active_identity`, `active_cells`, `ghost_identity`, `ghost_cells`, `frame_inexact` |
| `cat9TbAwRWU_t245.00` | wild-video | no | no (FP 7, FN 0) | no | no | no | no | 7 | 0.0000 | `board_false_positive`, `board_occluded_cell_error`, `queue_length`, `queue_piece`, `hold_piece`, `active_identity`, `active_cells`, `ghost_identity`, `ghost_cells`, `frame_inexact` |
| `cat9TbAwRWU_t249.00` | wild-video | no | no (FP 4, FN 0) | no | no | no | yes | 1 | 0.0000 | `board_false_positive`, `board_occluded_cell_error`, `queue_length`, `queue_piece`, `hold_piece`, `active_identity`, `active_cells`, `frame_inexact` |
| `YALbig68rpc_t255.00` | wild-video | no | yes | no | no | yes | yes | 0 | 0.0000 | `queue_length`, `queue_piece`, `hold_piece`, `frame_inexact` |
| `YALbig68rpc_t259.00` | wild-video | no | no (FP 32, FN 0) | no | no | no | no | 22 | 0.0000 | `board_false_positive`, `board_occluded_cell_error`, `queue_length`, `queue_piece`, `hold_piece`, `active_identity`, `active_cells`, `ghost_identity`, `ghost_cells`, `frame_inexact` |
| `itiBl4O-Og8_t193.00` | clear-video | no | no (FP 46, FN 20) | yes | yes | yes | yes | 0 | 3.0153 | `board_false_positive`, `board_false_negative`, `frame_inexact` |
| `itiBl4O-Og8_t197.00` | clear-video | no | no (FP 46, FN 41) | no | no | no | yes | 25 | 22.1355 | `board_false_positive`, `board_false_negative`, `board_occluded_cell_error`, `queue_length`, `queue_piece`, `hold_piece`, `active_identity`, `active_cells`, `frame_inexact` |
| `bkGng6XOUqU_t249.00` | wild-video | no | no (FP 80, FN 22) | no | no | no | yes | 0 | 11.2507 | `board_false_positive`, `board_false_negative`, `queue_length`, `queue_piece`, `hold_status`, `active_identity`, `active_cells`, `frame_inexact` |
| `bkGng6XOUqU_t253.00` | wild-video | no | no (FP 83, FN 16) | no | no | no | no | 0 | 11.7229 | `board_false_positive`, `board_false_negative`, `queue_length`, `queue_piece`, `hold_status`, `active_identity`, `active_cells`, `ghost_identity`, `ghost_cells`, `frame_inexact` |
| `_zyYasrOVUA_t215.00` | clear-video | no | no (FP 159, FN 2) | no | no | no | no | 0 | 0.1656 | `board_false_positive`, `board_false_negative`, `queue_piece`, `hold_status`, `active_identity`, `active_cells`, `ghost_identity`, `ghost_cells`, `frame_inexact` |
| `_zyYasrOVUA_t219.00` | clear-video | no | no (FP 171, FN 1) | no | no | no | no | 0 | 0.6229 | `board_false_positive`, `board_false_negative`, `queue_piece`, `hold_status`, `active_identity`, `active_cells`, `ghost_identity`, `ghost_cells`, `frame_inexact` |

## Limits and next use

- **Blind test set:** these 40 frames are frozen evaluation inputs. Do not tune the parser per frame against them; use failures here only to choose generic hypotheses that are validated on separate development data, then re-read this set unchanged.
- **Label audit limits:** all five groups now have a complete independent blind second read. One frame (`itiBl4O-Og8_t193.00`, rows 13-14) keeps an explicitly flagged active-vs-locked ambiguity; reader-convention occlusion differences remain documented in the audit record. A later label audit may revisit without changing this baseline record.
- **Video tier is diagnostic, not a replacement for clean PNG gates:** the baseline includes overlays, banners, particle effects, mobile/broadcast captures, absent ghost/hold panels and cropped or above-top active pieces. Clear-video results isolate the more standard capture conditions; wild-video results measure the wider tail.
- **Next candidates** should be triaged from the failure taxonomy on separate development material, with the strongest generic leads being board false positives (27 frames), active/ghost cell errors (23/22 frames) and queue identity/length errors (17/13 frames). No parser change is included in this milestone. These leads are recorded in ignored `runs/video-intake/varied-r1-triage.md` and are not parser tuning on this set.

## Evidence index

- Plan: [REAL_VIDEO_DATA_PLAN.md](REAL_VIDEO_DATA_PLAN.md). Scorecard over repo-local fixtures: [REAL_SCREENSHOT_SCORECARD_R1.md](REAL_SCREENSHOT_SCORECARD_R1.md).
- Frozen fixture: `data/real-clean-benchmark/video-varied-r1-expected.json`; manifest: `data/real-clean-benchmark/video-varied-r1-manifest.json`.
- Corrected baseline report/receipt: `docs/evidence/video-varied-r1/baseline-r2.json`, `baseline-r2-job.json`.
- Corrected derived summary and script: `docs/evidence/video-varied-r1/summary-r2.json`, `docs/evidence/video-varied-r1/derive_summary.py`.
- Label audit: `docs/evidence/video-varied-r1/label-audit.json` (retained history) and `docs/evidence/video-varied-r1/label-audit-r2.json` (committed source copies and before/after deltas); blind second reads and adjudication: `docs/evidence/video-varied-r1/audit/labels-verify-{1..5}.json`, `label-diff-summary.json`, `adjudication-12.md`, `adjudication-35.md`.
- Initial baseline (pre-audit labels, history): `docs/evidence/video-varied-r1/baseline.json`, `baseline-job.json`, `summary.json`.
- Retained refused baseline receipts: `runs/video-varied-baseline-r3-job.json`, `r4-job.json`, `r5-job.json`.
- Retained dirty first baseline attempt: `runs/video-intake/dirty-baseline/` (not used).
- Frame/label builder and label files live under ignored `runs/video-intake/`; raw clips live under `C:/tmp/tetris-video/clips/`.
