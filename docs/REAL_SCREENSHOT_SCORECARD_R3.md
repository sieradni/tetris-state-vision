# Real-screenshot scorecard r3 (EXP-233 hold-band guard)

**Status (2026-12-22): complete; closing record is EXP-233 at clean `7cce8d7`. No kill fired.** This revision scores the shipped clean read after the out-of-band hold guards on the same `154` repo-local frozen frames as the r2 baseline. The r2 report and receipt stay unchanged under `docs/evidence/real-screenshot-scorecard-r2/`; the failed EXP-232 attempt stays in `runs/` and is named in [BUG_LOG.md](BUG_LOG.md) V-489.

## Card, population and admission

- **Card:** EXP-233, registered in [EXPERIMENT_CARDS.md](EXPERIMENT_CARDS.md) at `7cce8d7` before the runs; it replaces the killed EXP-232. The neutral gray-bar rejection is dropped, and only the generic guards stay in `src/tetris_vision/clean.py`: ignore dim-retry candidates above the hold band and clear a hold candidate whose centre lies below board top plus `5.5` pitch after the retry.
- **Resolution:** fixed enumeration of `154` scorecard frames plus `249` guard frames, not a sample of paired cases; no delta, paired-effect or sampling claim is made. `tools/power_check.py` is not applicable because there is no paired difference sample. Smallest nonzero exact-frame steps are `1/154`, `1/49`, `1/61`, `1/40` and guard fixture steps; the bars are exact-score guards.
- **Pipeline scored:** `tetris_vision.tool.read_image` with `ImageParser.from_checkpoint('src/tetris_vision/example-checkpoint')`; no threshold, weight or per-frame override. Checkpoint identity is unchanged: declarative manifest SHA-256 `e12881799afd7e36452f7614f4c791195ea23e0ccae2f5cc85038b01478a44a7`, `weights.pt` SHA-256 `4fbe9115b3b7db6d33fa07879ce9689dc985a4188c9419de93d2fa57b395740c`, architecture `TetrisStateNet-M2`, kind `uncalibrated-synthetic-prototype`, `647098` parameters, canonical config SHA-256 `58ed8846fb3b5883dbf6a871a350fef417f9998a10f91fa9b8b9884027626e8c`.
- **Scorecard bounded run (clean `7cce8d7`):** `passed`, exit `0`, `239.119` s wall, peak job commit `635,482,112` B under the `2,048` MiB ceiling, wall cap `1,200` s, `200` work items, `1` thread, `git_dirty: false`, parser errors `0`, provenance errors `0`; report format `real-screenshot-scorecard-2`; `clean.py` SHA-256 `ff3b1cdb196384a60696e81e222175c152453491c1623f55b658a71f267ef22a`. Receipt `docs/evidence/real-screenshot-scorecard-r3/job.json`; report `docs/evidence/real-screenshot-scorecard-r3/report.json`.
- **Guard bounded run (clean `7cce8d7`):** `passed`, exit `0`, `564.858` s wall, peak job commit `814,891,008` B under the `2,048` MiB ceiling, wall cap `1,200` s, `600` work items, `1` thread, `git_dirty: false`; `calibration-r2` `107/151` exact and `148/151` hold exact, `holdout-r1` `27/32` exact and `32/32` hold exact, `holdout-r2` `22/36` exact and `30/36` hold exact, `robustness-r1` `30/30` exact and `30/30` hold exact; parser errors `0`. Receipt `docs/evidence/real-screenshot-scorecard-r3/hold-guard-job.json`; summary `docs/evidence/real-screenshot-scorecard-r3/hold-guard.json`.

## Kill check and measured change

All registered kill bars were clear: clean-PNG exact `47/49` (hold `48/49`), clean-PNG board F1 `0.9997`, video-match exact `61/61` (all six fields), event/diagram exact `4/4`, varied exact `9/40`, varied hold exact `26/40` (`>= 26/40` bar), overall exact `121/154` unchanged, board TP/FP/FN/TN `8184/1036/317/21263` unchanged, active/ghost exact unchanged, guard floors met, and no previously exact frame became inexact.

The four changed hold records against r2 are: `cgOp7-Mty34_t259.00` and `aT0fAYapGyU_t275.00` now read `empty` exactly (both were false hold pieces from out-of-band left UI bars); `jdEIQ17AS6Y_t1703.00_L` and `YALbig68rpc_t259.00` now read `empty` instead of a wrong piece and remain inexact because the expected held pieces are absent from those panels; all other frame records are byte-identical. Overall hold exact rose `137/154 -> 139/154`; varied hold exact rose `24/40 -> 26/40`.

## Residual errors and recorded defects

- **Gray hold-bar ambiguity (V-489):** the neutral gray four-square bar is the empty hold placeholder in `20261013_211305` and `Nzm3tagr68s_t067.00` but a grayed-out cooldown-held `I` in `b250_L` and `yuBlGORFLmo_t242.00_L`; both share identical pixels and TETR.IO has a `gray out locked HOLD piece` setting. The clean read keeps the gray silhouette as `I`; no parser rule can separate the two states. These four frames remain the measured clean/varied hold residuals (clean hold `48/49`, varied hold `26/40`).
- **Clean fixture cell disagreement (V-490):** `20260909_215858` fixture row 0 says `(6,0)` is occupied, but the image cell at parser lattice `(535.7, 851.8)` has mean RGB `(46.0, 25.1, 8.6)` and matches the empty dark gap above (`(27.0, 19.0, 2.0)`). The label is frozen and unchanged; this is the remaining clean-PNG cell residual and is not a parser error.
- **Remaining targets:** varied board occupancy, active/ghost cells and identity, queue/hold on non-TETR.IO clients, and the uncalibrated confidence envelope (`in_envelope` `36/154` with `34` exact and `2` false confident: `cgOp7-Mty34_t255.00`, `XZktMFpcHtE_t174.00_L`); no per-frame tuning on frozen frames.

## Reproduce

```
.venv/Scripts/python.exe -X utf8 scripts/run_bounded.py --memory-mib 2048 --wall-seconds 1200 --work-items 200 --threads 1 --receipt runs/exp233-real-screenshot-scorecard-job.json -- "C:/Users/micha/Code/tetris-state-vision/.venv/Scripts/python.exe" -X utf8 scripts/real_screenshot_scorecard.py --report runs/exp233-real-screenshot-scorecard.json
.venv/Scripts/python.exe -X utf8 scripts/run_bounded.py --memory-mib 2048 --wall-seconds 1200 --work-items 600 --threads 1 --receipt runs/exp233-hold-guard-job.json -- "C:/Users/micha/Code/tetris-state-vision/.venv/Scripts/python.exe" -X utf8 runs/video-intake/run_exp232_guard.py
```

Full report: `docs/evidence/real-screenshot-scorecard-r3/report.json`; scorecard receipt: `docs/evidence/real-screenshot-scorecard-r3/job.json`; guard summary/receipt: `docs/evidence/real-screenshot-scorecard-r3/hold-guard.json` and `hold-guard-job.json`. Previous baseline: [REAL_SCREENSHOT_SCORECARD_R1.md](REAL_SCREENSHOT_SCORECARD_R1.md) and `docs/evidence/real-screenshot-scorecard-r2/`.
