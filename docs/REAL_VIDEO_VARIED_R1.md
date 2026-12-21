# Varied real-video evaluation set r1

**Status (2026-12-21): frozen evaluation set with a clean baseline at `b263a13`.** This is a second evaluation tier built from public gameplay videos, not training data. It does not replace the clean PNG priority. No parser change was made from these scores.

## What is frozen

- **20 videos, 40 frames**, exactly 2 frames per video; every video is one group and all 40 frames are in the `test` split. The largest video share is 2/40 = 5%, below the 10% cap.
- **Clients:** 10 TETR.IO videos, 5 Jstris videos and 5 other-client videos (Tetris 99 ×2, Puyo Puyo Tetris 2, Tetris Effect Connected, EA Tetris Mobile).
- **Client families (15):** `ea-tetris-mobile` 2, `jstris-1v1-bots` 2, `jstris-desktop` 2, `jstris-mobile` 4, `jstris-replay` 2, `puyo-puyo-tetris-2` 2, `tetr-io-1v1` 6, `tetr-io-broadcast` 2, `tetr-io-browser-mobile` 2, `tetr-io-desktop` 4, `tetr-io-duo` 2, `tetr-io-event` 2, `tetr-io-mobile` 2, `tetris-99` 4, `tetris-effect-connected` 2 frames.
- **Strata (8 frames each):** `jstris`, `other-guideline`, `tetr-io-desktop`, `tetr-io-replay-1v1`, `unusual-capture`.
- **Tier split:** 24 clear-video frames from 12 videos; 16 wild-video frames from 8 videos. The clear-video tier is the primary video diagnostic; wild-video is a separate stress diagnostic.
- **Frozen files:**
  - `data/real-clean-benchmark/video-varied-r1/` — 40 selected PNG frames.
  - `data/real-clean-benchmark/video-varied-r1-manifest.json` — source URL, channel, date, licence, video format, resolution/fps, clip and frame SHA-256, crop rectangle, stratum and tier.
  - `data/real-clean-benchmark/video-varied-r1-expected.json` — agent-read labels; SHA-256 `c241d080a82d40e918e36f5f3018c6108669aeaff375ac406aa39de732d33906`.
  - Raw clips stay outside the repository under `C:/tmp/tetris-video/clips/`; only the selected PNGs and metadata are committed.

## Provenance and labels

Candidate search scanned 285 unique YouTube candidate records; 29 passed metadata and thumbnail inspection. Twenty-eight short sections were downloaded, and contact-sheet review selected two active-play frames per video. Unsuitable candidates were dropped after viewing: Snowball Board event footage (not 10x20), a cropped TV capture, a tiny handcam board, a cropped-top Jstris replay, a Puyo-only view and a waiting-room stream. The fixture stores the exact source/crop metadata per frame in the manifest and fixture.

Five vision readers read eight frames each from enlarged gridded board overlays, ungridded enlarged board crops, hold/next context crops and full-frame previews. Labels came only from images, never from parser output, fixtures or replay logs. Rows are bottom-first; unknown is not empty; where a mode renders no hold, active piece or ghost, the label says so.

**Verification limits, stated plainly:**
- Group 4 has a complete independent second read (8/8 frames); it agreed on occupancy, garbage, queue, hold, ghost and occlusions. Active cells differed only because the verifier listed visible cells while the fixture keeps full inferred tetrominoes for cells clipped above the top border.
- Group 2 has a partial second read (7/8 frames) that agreed on rows, queue, hold, active, ghost and occlusions. For the two `aT0fAYapGyU` frames the verifier listed no floating cells, but the first-read rows show a right-side component disconnected from the floor; the first read is kept.
- Full second reads for groups 1, 3 and 5 did not complete before agent tool limits, so those 24 frames rest on a single vision read plus reader-reported ruler checks.
- All ruler discrepancies reported by readers were adjudicated against the images and the crops were rebuilt: `cgOp7-Mty34_t259`, `7hspS8lfuq8`, `fdQEzQVLaio`, `itiBl4O-Og8`, and the left tile of `XZktMFpcHtE`. Clipped active cells on the two `XZktMFpcHtE` frames were completed to four cells from piece shape and ghost orientation.

## Clean baseline at `b263a13`

- Parser frozen before any scoring: `clean.py` SHA-256 `24fce5a42ec2903867c3bc4a53581c9503f28a5bc684006b1adba0908935e857`, checkpoint `src/tetris_vision/example-checkpoint`; fixture `frozen_parser.head` = `e3f255ba5a2a310afc4f24ae6c9cb16bde2ddb24`.
- Bounded run receipt `docs/evidence/video-varied-r1/baseline-job.json` (copied from `runs/video-varied-baseline-r2-job.json`): `passed`, exit `0`, `76.55 s`, peak `552,431,616` B (0.51 GiB), ceiling `2,048` MiB, wall `300` s, work `100`; `git_dirty: false`, recorded HEAD `b263a13577a0a8e04c94c716474a63a604815a60`.
- Command (job receipt records the inner argv):

```text
.venv/Scripts/python.exe -X utf8 scripts/run_bounded.py --memory-mib 2048 --wall-seconds 300 --work-items 100 --threads 1 --receipt runs/video-varied-baseline-r2-job.json -- "C:/Users/micha/Code/tetris-state-vision/.venv/Scripts/python.exe" -X utf8 scripts/eval_independent_clean.py --fixture data/real-clean-benchmark/video-varied-r1-expected.json --report runs/video-varied-baseline-r2.json
```

- Full report: `docs/evidence/video-varied-r1/baseline.json` (SHA-256 `ab387054be22ded0b378d6ae2dc19eed50c6ef4fcd984efdc35f90f84c0e0d5b`); derived summary: `docs/evidence/video-varied-r1/summary.json` (SHA-256 `0afa09e8d4ca0a5f716fc8ec366aea2e887b685230e7e9e2f53d0a5d99ae024d`), regenerated by `.venv/Scripts/python.exe -X utf8 docs/evidence/video-varied-r1/derive_summary.py`.
- An earlier baseline attempt is retained under `runs/video-intake/dirty-baseline/`; its receipt/report recorded `git_dirty: true` because the receipt was written under `docs/` before launch. It is not used for the baseline.

### Overall results

| Metric | Value |
|---|---:|
| Exact frames | 9/40 (22.50%) |
| Board TP / FP / FN / TN | 1821 / 1038 / 305 / 4836 |
| Board precision / recall / F1 | 0.6369 / 0.8565 / 0.7306 |
| Board accuracy (all cells) | 0.8321 |
| Board accuracy (visible cells) | 0.8349 |
| Exact boards | 11/40 (visible-exact 12/40) |
| Queue exact boards / slot accuracy | 23/40 / 0.6611 |
| Hold exact boards | 24/40 |
| Active exact boards (identity, cells) | 18/40 (20/40, 18/40) |
| Ghost exact boards (identity, cells) | 17/40 (20/40, 17/40) |
| Mean corner error (cells) | 2.0826 |
| Confidence envelope | in-envelope 6/40, in-envelope exact 4, false confident 2, refused 34, uncertain 0 |

The confidence envelope refuses 34 of 40 varied-video frames; of the 6 admitted frames, 4 are exact and 2 are false confident (`cgOp7-Mty34_t255.00`, `XZktMFpcHtE_t174.00_L`). Treat in-envelope video figures as a tiny, uncalibrated sample; the primary baseline numbers above include refusals as failures, consistent with the clean evaluation convention.

### Tier results

| Tier | Frames | Exact | Exact boards | Board F1 | Accuracy | Visible accuracy | Queue exact | Hold exact | Active exact | Ghost exact | Mean corner error |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| clear-video | 24 | 5 (20.83%) | 6 | 0.7229 | 0.8302 | 0.8335 | 15 | 17 | 10 | 9 | 2.4323 |
| wild-video | 16 | 4 (25.00%) | 5 | 0.7417 | 0.8350 | 0.8370 | 8 | 7 | 8 | 8 | 1.5581 |

Failure taxonomy counts are per frame and sum to more than 40 when a frame has several failure kinds:

| Failure | Frames |
|---|---:|
| `active_cells` | 22 |
| `active_identity` | 20 |
| `board_false_negative` | 18 |
| `board_false_positive` | 28 |
| `board_occluded_cell_error` | 10 |
| `frame_inexact` | 31 |
| `ghost_cells` | 23 |
| `ghost_identity` | 20 |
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
| `YALbig68rpc` | tetris-99 | wild-video | Wumbotize | None | 1920x1080 / 30 | 0/2 | 1/2 | 0/2 | 0/2 | 1/2 | 0/2 |
| `_zyYasrOVUA` | ea-tetris-mobile | clear-video | TapGameplay | None | 1920x1080 / 60 | 0/2 | 0/2 | 0/2 | 0/2 | 0/2 | 0/2 |
| `aT0fAYapGyU` | tetr-io-desktop | clear-video | TETR.IO: High Level Gameplay | None | 1920x1080 / 60 | 0/2 | 0/2 | 0/2 | 0/2 | 0/2 | 0/2 |
| `bkGng6XOUqU` | tetris-effect-connected | wild-video | RalphJeremy65 | None | 1920x1080 / 60 | 0/2 | 0/2 | 0/2 | 0/2 | 0/2 | 1/2 |
| `cat9TbAwRWU` | tetris-99 | wild-video | Doremy | None | 1916x1080 / 30 | 0/2 | 0/2 | 0/2 | 0/2 | 0/2 | 1/2 |
| `cgOp7-Mty34` | tetr-io-event | clear-video | Riviclia | None | 1280x720 / 60 | 0/2 | 0/2 | 2/2 | 1/2 | 1/2 | 1/2 |
| `fdQEzQVLaio` | jstris-mobile | clear-video | ore 100 | None | 960x1728 / 30 | 0/2 | 0/2 | 0/2 | 2/2 | 0/2 | 0/2 |
| `itiBl4O-Og8` | puyo-puyo-tetris-2 | clear-video | Wumbotize | None | 1920x1080 / 30 | 0/2 | 0/2 | 1/2 | 1/2 | 1/2 | 2/2 |
| `jdEIQ17AS6Y` | tetr-io-broadcast | wild-video | TETR.​IO World Series | None | 1920x1080 / 60 | 0/2 | 0/2 | 0/2 | 0/2 | 1/2 | 0/2 |
| `sUwl8IiMob0` | tetr-io-1v1 | wild-video | TETR.IO: High Level Gameplay | None | 1920x1080 / 60 | 2/2 | 2/2 | 2/2 | 2/2 | 2/2 | 2/2 |
| `yuBlGORFLmo` | tetr-io-1v1 | wild-video | TETRIO REPLAYS | None | 1920x1080 / 60 | 1/2 | 1/2 | 2/2 | 2/2 | 2/2 | 2/2 |

Videos with 2/2 exact frames: `5Rt5dSm1mN0`, `WCD-a8Kr0vk`, `sUwl8IiMob0`. Videos with 1/2: `BPhzi-fWd5Q`, `Nzm3tagr68s`, `yuBlGORFLmo`. The other 14 videos have 0/2 exact frames. See the manifest for source URLs, upload dates, titles and crop rectangles.

### Per-frame results

| Sample | Tier | Exact | Board | Queue | Hold | Active | Ghost | Occluded errors | Corner error | Failures |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|---|
| `sUwl8IiMob0_t065.00_L` | wild-video | yes | yes | yes | yes | yes | yes | 0 | 0.0 | — |
| `sUwl8IiMob0_t065.00_R` | wild-video | yes | yes | yes | yes | yes | yes | 0 | 0.0 | — |
| `BPhzi-fWd5Q_t266.00_L` | wild-video | yes | yes | yes | yes | yes | yes | 0 | 0.0 | — |
| `BPhzi-fWd5Q_t266.00_R` | wild-video | no | no (FP 1, FN 9) | yes | no | yes | yes | 7 | 0.0 | `board_false_positive`, `board_false_negative`, `board_occluded_cell_error`, `hold_piece`, `frame_inexact` |
| `aT0fAYapGyU_t275.00` | clear-video | no | no (FP 4, FN 0) | no | no | no | no | 0 | 0.0 | `board_false_positive`, `queue_piece`, `hold_status`, `active_identity`, `active_cells`, `ghost_identity`, `ghost_cells`, `frame_inexact` |
| `aT0fAYapGyU_t279.00` | clear-video | no | no (FP 4, FN 0) | no | no | no | no | 0 | 0.0 | `board_false_positive`, `queue_piece`, `hold_status`, `active_identity`, `active_cells`, `ghost_identity`, `ghost_cells`, `frame_inexact` |
| `yuBlGORFLmo_t242.00_L` | wild-video | yes | yes | yes | yes | yes | yes | 0 | 0.0 | — |
| `yuBlGORFLmo_t242.00_R` | wild-video | no | no (FP 1, FN 2) | yes | yes | yes | yes | 2 | 0.0 | `board_false_positive`, `board_false_negative`, `board_occluded_cell_error`, `frame_inexact` |
| `WCD-a8Kr0vk_t311.00_P1` | clear-video | yes | yes | yes | yes | yes | yes | 0 | 0.07142857142857142 | — |
| `WCD-a8Kr0vk_t315.00_P1` | clear-video | yes | yes | yes | yes | yes | yes | 0 | 0.1 | — |
| `Nzm3tagr68s_t067.00` | clear-video | no | yes | yes | no | yes | yes | 0 | 0.0 | `hold_status`, `frame_inexact` |
| `Nzm3tagr68s_t071.00` | clear-video | yes | yes | yes | yes | yes | yes | 0 | 0.0 | — |
| `Wi_vR69GveQ_t073.00` | clear-video | no | no (FP 9, FN 12) | no | yes | no | no | 0 | 9.10294978659541 | `board_false_positive`, `board_false_negative`, `queue_length`, `queue_piece`, `active_identity`, `active_cells`, `ghost_identity`, `ghost_cells`, `frame_inexact` |
| `Wi_vR69GveQ_t077.00` | clear-video | no | no (FP 14, FN 50) | no | yes | no | no | 0 | 9.080116681140158 | `board_false_positive`, `board_false_negative`, `queue_length`, `queue_piece`, `active_identity`, `active_cells`, `ghost_identity`, `ghost_cells`, `frame_inexact` |
| `cgOp7-Mty34_t255.00` | clear-video | no | no (FP 0, FN 4) | yes | yes | yes | yes | 1 | 0.0 | `board_false_negative`, `board_occluded_cell_error`, `frame_inexact` |
| `cgOp7-Mty34_t259.00` | clear-video | no | no (FP 16, FN 23) | yes | no | no | no | 7 | 2.093244587647419 | `board_false_positive`, `board_false_negative`, `board_occluded_cell_error`, `hold_status`, `active_cells`, `ghost_cells`, `frame_inexact` |
| `5Rt5dSm1mN0_t065.00` | clear-video | yes | yes | yes | yes | yes | yes | 0 | 0.0 | — |
| `5Rt5dSm1mN0_t069.00` | clear-video | yes | yes | yes | yes | yes | yes | 0 | 0.1419480817664432 | — |
| `jdEIQ17AS6Y_t1703.00_L` | wild-video | no | no (FP 112, FN 0) | no | no | no | no | 3 | 0.0 | `board_false_positive`, `board_occluded_cell_error`, `queue_length`, `queue_piece`, `hold_piece`, `active_identity`, `active_cells`, `ghost_identity`, `ghost_cells`, `frame_inexact` |
| `jdEIQ17AS6Y_t1703.00_R` | wild-video | no | no (FP 120, FN 2) | no | no | yes | no | 4 | 0.0 | `board_false_positive`, `board_false_negative`, `board_occluded_cell_error`, `queue_length`, `queue_piece`, `hold_status`, `ghost_identity`, `ghost_cells`, `frame_inexact` |
| `JqxkocEfoVc_t032.00` | clear-video | no | no (FP 4, FN 0) | yes | yes | yes | no | 0 | 0.0 | `board_false_positive`, `ghost_identity`, `ghost_cells`, `frame_inexact` |
| `JqxkocEfoVc_t036.00` | clear-video | no | no (FP 8, FN 0) | yes | yes | yes | no | 0 | 0.0 | `board_false_positive`, `ghost_identity`, `ghost_cells`, `frame_inexact` |
| `UtNpwYFV14g_t060.00` | clear-video | no | no (FP 6, FN 0) | yes | yes | no | no | 0 | 0.0 | `board_false_positive`, `active_identity`, `active_cells`, `ghost_identity`, `ghost_cells`, `frame_inexact` |
| `UtNpwYFV14g_t064.00` | clear-video | no | no (FP 6, FN 0) | yes | yes | no | no | 0 | 0.0 | `board_false_positive`, `active_identity`, `active_cells`, `ghost_identity`, `ghost_cells`, `frame_inexact` |
| `7hspS8lfuq8_t034.00` | clear-video | no | no (FP 14, FN 12) | yes | yes | no | no | 0 | 0.9745762711864406 | `board_false_positive`, `board_false_negative`, `active_identity`, `active_cells`, `ghost_cells`, `frame_inexact` |
| `7hspS8lfuq8_t038.00` | clear-video | no | no (FP 13, FN 11) | yes | yes | no | no | 0 | 0.9745762711864406 | `board_false_positive`, `board_false_negative`, `active_identity`, `active_cells`, `ghost_cells`, `frame_inexact` |
| `fdQEzQVLaio_t093.00` | clear-video | no | no (FP 45, FN 24) | no | yes | no | no | 0 | 5.2240552798971525 | `board_false_positive`, `board_false_negative`, `queue_length`, `queue_piece`, `active_cells`, `ghost_identity`, `ghost_cells`, `frame_inexact` |
| `fdQEzQVLaio_t097.00` | clear-video | no | no (FP 17, FN 39) | no | yes | no | no | 0 | 4.67215024204764 | `board_false_positive`, `board_false_negative`, `queue_length`, `queue_piece`, `active_identity`, `active_cells`, `ghost_identity`, `ghost_cells`, `frame_inexact` |
| `XZktMFpcHtE_t174.00_L` | wild-video | no | no (FP 4, FN 23) | yes | yes | no | no | 0 | 1.955963154443375 | `board_false_positive`, `board_false_negative`, `active_identity`, `active_cells`, `ghost_identity`, `ghost_cells`, `frame_inexact` |
| `XZktMFpcHtE_t174.00_R` | wild-video | no | no (FP 6, FN 0) | yes | yes | no | no | 0 | 0.0 | `board_false_positive`, `active_identity`, `active_cells`, `ghost_identity`, `ghost_cells`, `frame_inexact` |
| `cat9TbAwRWU_t245.00` | wild-video | no | no (FP 7, FN 0) | no | no | no | no | 7 | 0.0 | `board_false_positive`, `board_occluded_cell_error`, `queue_length`, `queue_piece`, `hold_piece`, `active_identity`, `active_cells`, `ghost_identity`, `ghost_cells`, `frame_inexact` |
| `cat9TbAwRWU_t249.00` | wild-video | no | no (FP 4, FN 0) | no | no | no | yes | 1 | 0.0 | `board_false_positive`, `board_occluded_cell_error`, `queue_length`, `queue_piece`, `hold_piece`, `active_identity`, `active_cells`, `frame_inexact` |
| `YALbig68rpc_t255.00` | wild-video | no | yes | no | no | yes | no | 0 | 0.0 | `queue_length`, `queue_piece`, `hold_piece`, `ghost_identity`, `ghost_cells`, `frame_inexact` |
| `YALbig68rpc_t259.00` | wild-video | no | no (FP 36, FN 0) | no | no | no | no | 26 | 0.0 | `board_false_positive`, `board_occluded_cell_error`, `queue_length`, `queue_piece`, `hold_piece`, `active_identity`, `active_cells`, `ghost_identity`, `ghost_cells`, `frame_inexact` |
| `itiBl4O-Og8_t193.00` | clear-video | no | no (FP 46, FN 20) | yes | yes | yes | yes | 0 | 3.015320006179717 | `board_false_positive`, `board_false_negative`, `frame_inexact` |
| `itiBl4O-Og8_t197.00` | clear-video | no | no (FP 48, FN 33) | no | no | no | yes | 24 | 22.135533566561424 | `board_false_positive`, `board_false_negative`, `board_occluded_cell_error`, `queue_length`, `queue_piece`, `hold_piece`, `active_identity`, `active_cells`, `frame_inexact` |
| `bkGng6XOUqU_t249.00` | wild-video | no | no (FP 80, FN 22) | no | no | no | yes | 0 | 11.250721889364575 | `board_false_positive`, `board_false_negative`, `queue_length`, `queue_piece`, `hold_status`, `active_identity`, `active_cells`, `frame_inexact` |
| `bkGng6XOUqU_t253.00` | wild-video | no | no (FP 83, FN 16) | no | no | no | no | 0 | 11.722940200234616 | `board_false_positive`, `board_false_negative`, `queue_length`, `queue_piece`, `hold_status`, `active_identity`, `active_cells`, `ghost_identity`, `ghost_cells`, `frame_inexact` |
| `_zyYasrOVUA_t215.00` | clear-video | no | no (FP 159, FN 2) | no | no | no | no | 0 | 0.16557987511514297 | `board_false_positive`, `board_false_negative`, `queue_piece`, `hold_status`, `active_identity`, `active_cells`, `ghost_identity`, `ghost_cells`, `frame_inexact` |
| `_zyYasrOVUA_t219.00` | clear-video | no | no (FP 171, FN 1) | no | no | no | no | 0 | 0.622862514333377 | `board_false_positive`, `board_false_negative`, `queue_piece`, `hold_status`, `active_identity`, `active_cells`, `ghost_identity`, `ghost_cells`, `frame_inexact` |

## Limits and next use

- **Blind test set:** these 40 frames are frozen evaluation inputs. Do not tune the parser per frame against them; use failures here only to choose generic hypotheses that are validated on separate development data, then re-read this set unchanged.
- **Second-read coverage:** only group 4 is fully double-read and group 2 is 7/8 double-read. The unobtained independent second reads for groups 1, 3 and 5 are an explicit label-quality caveat; a later label audit may add a second read without changing this baseline record.
- **Video tier is diagnostic, not a replacement for clean PNG gates:** the baseline includes overlays, banners, particle effects, mobile/broadcast captures, absent ghost/hold panels and cropped or above-top active pieces. Clear-video results isolate the more standard capture conditions; wild-video results measure the wider tail.
- **Next candidates** should be triaged from the failure taxonomy on separate development material, with the strongest generic leads being board false positives (28 frames), active/ghost cell errors (22/23 frames) and queue identity/length errors (17/13 frames). No parser change is included in this milestone.

## Evidence index

- Plan: [REAL_VIDEO_DATA_PLAN.md](REAL_VIDEO_DATA_PLAN.md).
- Frozen fixture: `data/real-clean-benchmark/video-varied-r1-expected.json`; manifest: `data/real-clean-benchmark/video-varied-r1-manifest.json`.
- Clean baseline report: `docs/evidence/video-varied-r1/baseline.json`; receipt: `docs/evidence/video-varied-r1/baseline-job.json`.
- Derived summary and script: `docs/evidence/video-varied-r1/summary.json`, `docs/evidence/video-varied-r1/derive_summary.py`.
- Retained dirty first attempt: `runs/video-intake/dirty-baseline/` (not used).
- Frame/label builder and label files live under ignored `runs/video-intake/`; raw clips live under `C:/tmp/tetris-video/clips/`.
