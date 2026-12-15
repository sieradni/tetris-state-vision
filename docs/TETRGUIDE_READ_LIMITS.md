# One bounded read at tetrguide worker limits (2026-12-15)

A single-image read of a `1920x1080` synthetic screenshot at `--threads 1` and
`--threads 4`, through `scripts/run_bounded.py` with a `2,048` MiB memory ceiling,
a `300` s wall cap and `1` work item. Both jobs ran on clean head `55db809`
(`git_dirty: false`), on CPU, with the packaged `--checkpoint example` artifact.

## Input

One documented dense synthetic render
(`runs/integration-demo/state-20261204-dense-diverse-clean/image.png`,
`480x480`) scaled to fit `1920x1080` (height `1080`, width `1080`, centred on a
black canvas). It is a synthetic test image, not a real capture.

## Results

| threads | receipt | status | wall (s) | document latency (ms) | document peak RSS (B) | job peak commit (B) | board found |
|---|---|---|---|---|---|---|---|
| `1` | `runs/tetrguide-read-t1-job.json` | `passed`, exit `0` | `11.557` | `9,245.341` | `516,370,432` | `588,902,400` | yes |
| `4` | `runs/tetrguide-read-t4-job.json` | `passed`, exit `0` | `6.445` | `4,137.399` | `518,627,328` | `692,273,152` | yes |

- **Board found:** yes in both reads. Both documents are `needs_review`
  (`reason: needs-review`), with a non-null board and lattice and all `200`
  cells settled. The `1920x1080` image size is recorded in `runtime.image_size`.
- **Latency:** `runtime.latency_ms` from each read document (`9,245.341` ms at
  `1` thread, `4,137.399` ms at `4` threads).
- **Peak memory:** both the document's process peak RSS and the bounded job's
  peak commit are listed; the declared ceiling was `2,048` MiB.
- **Thread declaration:** the runner set all five CPU-library pools to `1` or
  `4`, and each document records `runtime.threads` matching its run.

This is one read of one synthetic image on one host, not a benchmark or a
latency promise. The read document itself makes no accuracy claim.
