# Real-screenshot scorecard r2 (EXP-231 re-issue of EXP-229)

**Status (2026-12-21): complete; closing record is EXP-231 at clean `ba9d218`, with every score identical to EXP-229 at `5ffc946`; no kill fired and no parser change was made.** This scorecard scores the shipped six-field clean read on 154 repo-local, frozen, agent-read real-screenshot frames. It is the baseline for the owner's top-priority clean real-screenshot accuracy direction and names the measured residual errors for later cards. The EXP-229 report and receipt are retained unchanged under `docs/evidence/real-screenshot-scorecard-r1/`; the failed EXP-230 attempt is retained under `runs/`.

## Card, population and admission

- **Card:** EXP-231, registered in [EXPERIMENT_CARDS.md](EXPERIMENT_CARDS.md) at `ba9d218` before the run; it replaces EXP-230 and re-issues EXP-229 without changing the population, pipeline or expected figures. EXP-229 and EXP-230 stay unchanged as history. The reserved `EXP-228` diagonal-bracket card is unchanged and secondary.
- **Resolution:** this is a fixed enumeration of `154` frozen frames, not a sample of paired cases, and no delta, paired-effect or sampling claim is made. `tools/power_check.py` is not applicable because there is no paired difference sample. The smallest nonzero exact-frame rate step is `1/154 = 0.006494` overall, `1/49 = 0.020408` clean-PNG, `1/61 = 0.016393` video-match, `1/40 = 0.025000` varied and `1/9 = 0.111111` independent; the kill bars are exact-score guards. The report records this statement in its `resolution` field.
- **Pipeline scored:** `tetris_vision.tool.read_image` with `ImageParser.from_checkpoint('src/tetris_vision/example-checkpoint')`, the shipped full read path that emits all six fields. No threshold, weight or per-frame override; EXP-227 is not reopened (it has no saved weights and no queue, hold, active or ghost heads).
- **Population (154 frames, 9 fixtures):**
  - clean PNG tier (49): `independent` 9, `independent-r2` 30, `independent-r3` 10.
  - video-match tier (61): `video-match-r1` 20, `video-match-r2` 32, `video-match-r3` 9.
  - video-varied tier (40, corrected labels after the 2026-12-21 audit): `video-varied-r1` split into `clear-video` 24 and `wild-video` 16.
  - event/diagram tier (4): `event-r2` 3, `diagram-r1` 1.
  - Images are the committed files under `data/real-clean-benchmark/`; each fixture SHA-256 equals its git blob at the registration head (`9/9`), and each of the `154` opened images is stored with its repo-relative path, SHA-256 and fixture-declared hash field (`145` via `image_sha256`, `9` independent frames via `source_image_sha256`), all `154/154` matching the image bytes. Excluded are fixtures whose images are outside the repository (`expected`, `heldout`, `corpus`, `cluster`), derived/degraded fixtures (`calibration`, `holdout`, `robustness`) and the typed `piece-types-r1` evaluation.
- **Bounded run (clean `ba9d218`, receipt `docs/evidence/real-screenshot-scorecard-r2/job.json`, copied from `runs/exp231-real-screenshot-scorecard-job.json`):** `passed`, exit `0`, `315.1` s wall (`311.855` s report time), peak job commit `635,715,584` B under the `2,048` MiB ceiling, wall cap `1,200` s, `200` work items, `1` thread, `git_dirty: false`, parser errors `0`, provenance errors `0`. The receipt records `launch_budget` verdict `launch-budget-unpriced` because no prior receipt carries this command's argv; the verdict and reason are in the receipt. Checkpoint/parser identity is verified and recorded: `clean.py` SHA-256 `24fce5a42ec2903867c3bc4a53581c9503f28a5bc684006b1adba0908935e857`, checkpoint `src/tetris_vision/example-checkpoint`, manifest SHA-256 `e12881799afd7e36452f7614f4c791195ea23e0ccae2f5cc85038b01478a44a7`, `weights.pt` SHA-256 `4fbe9115b3b7db6d33fa07879ce9689dc985a4188c9419de93d2fa57b395740c` equal to manifest `weights_sha256` and parser `model_id`, architecture `TetrisStateNet-M2`, kind `uncalibrated-synthetic-prototype`, `647098` parameters, canonical config SHA-256 `58ed8846fb3b5883dbf6a871a350fef417f9998a10f91fa9b8b9884027626e8c`. The report is format `real-screenshot-scorecard-2` (`594,453` B; raw confidence feature vectors and taxonomy sample-id lists are omitted). Retained non-evidence attempts: the EXP-230 run `runs/exp230-real-screenshot-scorecard-job.json` (failed, exit `1`, 9 provenance errors because the independent fixture declares `source_image_sha256`; repaired before EXP-231) and the EXP-229 attempts `runs/exp229-real-screenshot-scorecard-invalid-dirty-job.json` (dirty, interrupted) and `runs/exp229-real-screenshot-scorecard-underpriced-r1-job.json` (pricing refusal, exit `126`).
- **Running the scorecard:** `.venv/Scripts/python.exe -X utf8 scripts/real_screenshot_scorecard.py --report runs/exp231-real-screenshot-scorecard.json` under `scripts/run_bounded.py` with the ceiling above. Parser errors: `0`; provenance errors: `0`; all `154` frames scored.

### Kill check (EXP-231)

| Gate | Registered clean-head bar | Scorecard | Result |
|---|---:|---:|---|
| `independent` exact | `9/9` | `9/9` | clear |
| `independent-r2` exact | `28/30` | `28/30` | clear |
| `independent-r3` exact | `10/10` | `10/10` | clear |
| `video-match-r1` exact | `20/20` | `20/20` | clear |
| `video-match-r2` exact | `32/32` | `32/32` | clear |
| `video-match-r3` exact | `9/9` | `9/9` | clear |
| Pooled clean-PNG exact | `47/49` | `47/49` | clear |
| Pooled video-match exact | `61/61` | `61/61` | clear |

No parser error, wall-cap overrun, fixture-hash mismatch or clean-PNG/video-match regression occurred; **no kill condition fired**.

## Results by fixture

| Fixture | Frames | Exact | Board F1 | Exact boards / visible-exact | Queue exact | Hold exact | Active exact | Ghost exact | Mean corner error (cells) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `independent` | 9 | 9 | 1.0000 | 9 / 9 | 9 | 9 | 100.0% | 100.0% | 0.1152 |
| `independent-r2` | 30 | 28 | 0.9996 | 29 / 29 | 30 | 29 | 100.0% | 100.0% | 0.0743 |
| `independent-r3` | 10 | 10 | 1.0000 | 10 / 10 | 10 | 10 | 100.0% | 100.0% | 0.0261 |
| `video-match-r1` | 20 | 20 | 1.0000 | 20 / 20 | 20 | 20 | 100.0% | 100.0% | 0.0396 |
| `video-match-r2` | 32 | 32 | 1.0000 | 32 / 32 | 32 | 32 | 100.0% | 100.0% | 0.0586 |
| `video-match-r3` | 9 | 9 | 1.0000 | 9 / 9 | 9 | 9 | 100.0% | 100.0% | 0.0462 |
| `video-varied-r1` clear-video | 24 | 5 | 0.7235 | 6 / 6 | 15 | 17 | 41.7% | 37.5% | 2.4323 |
| `video-varied-r1` wild-video | 16 | 4 | 0.7381 | 5 / 7 | 8 | 7 | 43.8% | 56.3% | 1.6221 |
| `event-r2` | 3 | 3 | 1.0000 | 3 / 3 | 3 | 3 | 100.0% | 100.0% | 0.0796 |
| `diagram-r1` | 1 | 1 | 1.0000 | 1 / 1 | 1 | 1 | 100.0% | 100.0% | 0.0778 |

## Six-field results by tier

| Tier | Frames | Exact | Board TP / FP / FN / TN | Precision | Recall | F1 | Accuracy | Visible accuracy | Floating recall | Garbage recall |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| clean-png | 49 | 47 | 1871 / 0 / 1 / 7928 | 1.0000 | 0.9995 | 0.9997 | 0.9999 | 0.9999 | — (0 cells) | 277/277 |
| video-match | 61 | 61 | 4160 / 0 / 0 / 8040 | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 18/18 | 2304/2304 |
| video-clear | 24 | 5 | 1069 / 578 / 239 / 2914 | 0.6491 | 0.8173 | 0.7235 | 0.8298 | 0.8335 | 51/84 (0.6071) | 367/441 (0.8322) |
| video-wild | 16 | 4 | 754 / 458 / 77 / 1911 | 0.6221 | 0.9073 | 0.7381 | 0.8328 | 0.8344 | 35/35 (1.0000) | 282/302 (0.9338) |
| event-diagram | 4 | 4 | 330 / 0 / 0 / 470 | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 12/12 | 226/226 |
| all | 154 | 121 | 8184 / 1036 / 317 / 21263 | 0.8876 | 0.9627 | 0.9236 | 0.9561 | 0.9576 | 116/149 (0.7785) | 3456/3550 (0.9735) |

| Tier | Exact boards | Queue slot accuracy / exact | Hold exact | Active identity / cells / exact | Ghost identity / cells / exact | Mean corner error (cells) | Confidence in-envelope / exact | False confident |
|---|---:|---:|---:|---:|---:|---:|---:|---|
| clean-png | 48/49 | 1.0000 / 49/49 | 48/49 | 1.0000 / 1.0000 / 1.0000 | 1.0000 / 1.0000 / 1.0000 | 0.0719 | 26 / 26 | none |
| video-match | 61/61 | 1.0000 / 61/61 | 61/61 | 1.0000 / 1.0000 / 1.0000 | 1.0000 / 1.0000 / 1.0000 | 0.0506 | 4 / 4 | none |
| video-clear | 6/24 | 0.7212 / 15/24 | 17/24 | 0.5000 / 0.4167 / 0.4167 | 0.5000 / 0.3750 / 0.3750 | 2.4323 | 5 / 4 | `cgOp7-Mty34_t255.00` |
| video-wild | 5/16 | 0.5789 / 8/16 | 7/16 | 0.5000 / 0.4375 / 0.4375 | 0.5625 / 0.5625 / 0.5625 | 1.6221 | 1 / 0 | `XZktMFpcHtE_t174.00_L` |
| event-diagram | 4/4 | 1.0000 / 4/4 | 4/4 | 1.0000 / 1.0000 / 1.0000 | 1.0000 / 1.0000 / 1.0000 | 0.0791 | 0 / 0 | none |
| all | 124/154 | 0.9142 / 137/154 | 137/154 | 0.8701 / 0.8506 / 0.8506 | 0.8766 / 0.8571 / 0.8571 | 0.5926 | 36 / 34 | 2 frames |

Failure taxonomy counts (per frame; one frame can have several failures):

| Failure | clean-png | video-match | video-clear | video-wild | event-diagram | all |
|---|---:|---:|---:|---:|---:|---:|
| `frame_inexact` | 2 | 0 | 19 | 12 | 0 | 33 |
| `board_false_positive` | 0 | 0 | 17 | 10 | 0 | 27 |
| `active_cells` | 0 | 0 | 14 | 9 | 0 | 23 |
| `ghost_cells` | 0 | 0 | 15 | 7 | 0 | 22 |
| `active_identity` | 0 | 0 | 12 | 8 | 0 | 20 |
| `board_false_negative` | 1 | 0 | 12 | 6 | 0 | 19 |
| `ghost_identity` | 0 | 0 | 12 | 7 | 0 | 19 |
| `queue_piece` | 0 | 0 | 9 | 8 | 0 | 17 |
| `queue_length` | 0 | 0 | 5 | 8 | 0 | 13 |
| `board_occluded_cell_error` | 0 | 0 | 3 | 7 | 0 | 10 |
| `hold_status` | 1 | 0 | 6 | 3 | 0 | 10 |
| `hold_piece` | 0 | 0 | 1 | 6 | 0 | 7 |

## Measured errors named as targets

1. **Clean-PNG board cell (one false negative).** `independent-r2` frame `20260909_215858` has truth occupied at `(6,0)` and the read leaves it empty; every other cell and every other field on that frame is exact. `clean-png` board TP/FP/FN/TN = `1871/0/1/7928`, F1 `0.9997`. Both clean-PNG residuals are refused by the confidence envelope with gate `envelope-gate:occlusion-boundary`.
2. **Clean-PNG empty-hold status.** `independent-r2` frame `20261013_211305` has empty hold and the read reports observed `I`; board, queue, active and ghost are exact (`hold_status` failure).
3. **Varied-video locked board occupancy and garbage.** `video-clear` board TP/FP/FN/TN = `1069/578/239/2914` (F1 `0.7235`), `video-wild` = `754/458/77/1911` (F1 `0.7381`). Largest clear-video errors: `_zyYasrOVUA_t219.00` FP `171`, `_zyYasrOVUA_t215.00` FP `159`, `Wi_vR69GveQ_t077.00` FN `50`, `itiBl4O-Og8_t197.00` FP `46` and FN `41`, `fdQEzQVLaio_t093.00` FP `45`. Largest wild-video errors: `jdEIQ17AS6Y_t1703.00_R` FP `129`, `jdEIQ17AS6Y_t1703.00_L` FP `112`, `bkGng6XOUqU_t253.00` FP `83`, `bkGng6XOUqU_t249.00` FP `80` and FN `22`, `XZktMFpcHtE_t174.00_L` FN `23`. Floating-cell recall is `51/84` (`0.6071`) clear and `35/35` wild; garbage recall is `367/441` (`0.8322`) clear and `282/302` (`0.9338`) wild; `board_occluded_cell_error` occurs on `10` varied frames; mean corner error is `2.4323` cells clear and `1.6221` wild.
4. **Active and ghost piece fields.** Clear-video active exact `10/24` (identity `12/24`, cells `10/24`), ghost exact `9/24` (identity `12/24`, cells `9/24`); wild-video active exact `7/16` (identity `8/16`, cells `7/16`), ghost exact `9/16` (identity `9/16`, cells `9/16`). Across the varied set the taxonomy counts `active_identity` `20`, `active_cells` `23`, `ghost_identity` `19` and `ghost_cells` `22` frames.
5. **Queue and hold identity in varied captures.** Clear-video queue slot accuracy `0.7212` with `15/24` exact and hold `17/24`; wild-video queue slot accuracy `0.5789` with `8/16` exact and hold `7/16`. Taxonomy counts `queue_piece` `17`, `queue_length` `13`, `hold_status` `9` and `hold_piece` `7` frames overall.
6. **Confidence-envelope calibration.** Overall `36/154` frames are admitted, `34` of them exact, with two false-confident varied frames (`cgOp7-Mty34_t255.00` clear, `XZktMFpcHtE_t174.00_L` wild); `118` frames are refused, including `87` exact frames. On clean PNG, `26/49` are admitted and all `26` are exact, while `23` are refused though `21` are exact. The shipped envelope is therefore conservative on clean PNG and not calibrated across varied captures; a later card needs new confidence features or a fresh calibration split before using the envelope for admission.
7. **Zero residual on the other tiers.** `video-match` is `61/61` exact on all six fields (floating `18/18`, garbage `2304/2304`); event/diagram is `4/4` exact; clean PNG is `47/49` exact frames with all fields exact on the other 47.

## Limits

- This is a **diagnostic scorecard on repo-local frozen fixtures**, not a new blind holdout: `independent-r2`, the `video-match` fixtures and the event/diagram fixtures have been used in development, and `video-varied-r1` is the frozen varied test tier. Do not tune the parser per frame against these fixtures; use the named errors only to choose generic hypotheses validated on separate development data.
- The varied tier's eight label corrections from the 2026-12-21 independent second-read audit changed the scorecard's varied numbers slightly (see [REAL_VIDEO_VARIED_R1.md](REAL_VIDEO_VARIED_R1.md)); the frozen fixture SHA-256, its committed blob match and the audit (`docs/evidence/video-varied-r1/label-audit-r2.json`, sources under `docs/evidence/video-varied-r1/audit/`) are recorded in the report.
- The population excludes fixtures whose images live outside the repository and the derived/degraded fixtures; event/diagram has only 4 frames; the confidence envelope has only 36 admitted frames across mixed tiers.
- No parser, threshold or weight change is included. The measured error list above is the target list for later pre-registered cards.

## Evidence index

- Card: [EXPERIMENT_CARDS.md](EXPERIMENT_CARDS.md), EXP-231 (replaces EXP-230, re-issues EXP-229). Earlier unregistered diagonal-bracket plan: reserved EXP-228, unchanged.
- Full report: `docs/evidence/real-screenshot-scorecard-r2/report.json` (copied from `runs/exp231-real-screenshot-scorecard.json`); bounded receipt: `docs/evidence/real-screenshot-scorecard-r2/job.json` (copied from `runs/exp231-real-screenshot-scorecard-job.json`).
- Retained history: `docs/evidence/real-screenshot-scorecard-r1/report.json` and `job.json` for the EXP-229 pass (all scores equal to r2, zero differences); `runs/exp230-real-screenshot-scorecard.json` and `runs/exp230-real-screenshot-scorecard-job.json` for the failed EXP-230 attempt.
- Instrument: `scripts/real_screenshot_scorecard.py` (format 2); run log: `runs/exp231-real-screenshot-scorecard-run.log`.
- Clean-PNG/video-match baselines used for the kill bars: [REAL_CLEAN_GAPS_R1.md](REAL_CLEAN_GAPS_R1.md), `docs/evidence/clean-gaps-r1/final-summary.json`.
- Varied-video label audit and corrected baseline: [REAL_VIDEO_VARIED_R1.md](REAL_VIDEO_VARIED_R1.md), `docs/evidence/video-varied-r1/label-audit-r2.json`, `docs/evidence/video-varied-r1/audit/` and the earlier `label-audit.json`.
- Retained non-evidence attempts: `runs/exp229-real-screenshot-scorecard-invalid-dirty-job.json`, `runs/exp229-real-screenshot-scorecard-underpriced-r1-job.json` and `runs/exp230-real-screenshot-scorecard-job.json`.
