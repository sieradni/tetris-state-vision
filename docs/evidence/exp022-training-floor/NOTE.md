# Training-stream admission floor (EXP-021's failure, EXP-022's precondition)

EXP-021's third segment (`runs/exp021-seg3-job.json`, head `c489517`) ended with exit `1` at step
`927` because the *data stream itself* produced a case the trainer refuses:

```
ValueError: curriculum input admission requires at least one known locked cell
```

The refused drawing is `handheld_light_v4` at step `928`: its effective cell band is `9.988461538`
prepared pixels, just under the reader's own `READ_CELL_FLOOR_PX = 10`, so `targets_for` marks no
cell readable and the case teaches nothing. The 10 px floor had been applied only to the read's
deciding population (V-234), never to the training stream.

| file | what it is |
|---|---|
| `scan.json` | `scan_stream_admission.py`'s output over steps `1..1,024` of the declared stream at seed `20261026`: exactly one sub-floor drawing (`step 928`, band `9.988`, `known_cells 0`), and all eight sampled control steps with known cells. |
| `scan_stream_admission.py` | the instrument that produced `scan.json`, copied verbatim. It builds each case with the trainer's own `training_case`/`prepare_image`/`targets_for`; no model, no optimizer. |
| `scan-job.json` | the runner receipt for that scan: `passed`, `134.011` s, `347,099,136` B peak, `git_head c489517`, `git_dirty false`. |
| `seg3-job.json` | the failing segment's runner receipt: `failed`, exit `1`, `488.309` s, `git_dirty false`. |
| `seg3-failure.stderr.log` | the traceback, unedited. |

Reproduce the scan from the committed instrument (about `134` s at one thread):

```bash
.venv/Scripts/python.exe scripts/run_bounded.py --memory-mib 2048 --wall-seconds 600 \
  --work-items 1024 --threads 1 --receipt runs/<new>-scan-job.json -- \
  "C:/Users/micha/Code/tetris-state-vision/.venv/Scripts/python.exe" \
  docs/evidence/exp022-training-floor/scan_stream_admission.py
```

The correction, the claim change and the new card are in
[EXPERIMENT_CARDS.md](../../EXPERIMENT_CARDS.md) under EXP-022 and in BUG_LOG V-236/V-237.
