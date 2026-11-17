# EXP-001: direct corner regression fails the pre-registered bar

Status: **FAIL (mechanism 1)**, 2026-11-17. Two seeds, 4,096 updates per seed, batch 1,
AdamW(`lr=1e-3`, `weight_decay=.01`). Scored on the **326** P1 cases whose four corners are inside
the capture; the **2** cropped `heldout_custom_same` cases remain reported coverage failures, not
silent exclusions. The per-case corners and errors are in the committed receipt
[exp001-corner-probe.json](exp001-corner-probe.json).

## Result

The pre-registered kill was mean corner error **> 0.25 cell** or 95th-percentile error
**> 0.40 cell** on either seed. **Both seeds miss both bars by an order of magnitude.**

| seed | mean (cell) | p95 (cell) | max (cell) | scored cases | corner values |
|---|---:|---:|---:|---:|---:|
| 20261026 | **2.672281** | **6.573999** | 10.260011 | 326 | 1,304 |
| 20261027 | **3.391933** | **7.573947** | 16.211193 | 326 | 1,304 |
| pooled | **3.032107** | **7.218401** | 16.211193 | 652 | 2,608 |
| bar | <= 0.25 | <= 0.40 | - | - | - |

Each value is one corner's Euclidean pixel error divided by that case's
`appearance.effective_cell`; the p95 is the linear-interpolated 95th percentile over the listed
corner values. The seed aggregates are reported, but the pre-registered rule is per seed: a single
failing seed is a fail. Both fail.

Per-client means and p95 (cases per client in parentheses):

| held-out client | seed 1 mean / p95 | seed 2 mean / p95 |
|---|---:|---:|
| `heldout_custom_same` (107) | 0.7606 / 1.5988 | 0.8171 / 1.7711 |
| `heldout_handheld_1bit` (110) | **5.2740 / 6.7750** | **6.7049 / 7.9624** |
| `heldout_mobile_dark` (109) | 1.9234 / 5.3351 | 2.5762 / 7.7957 |

All three clients miss the 0.25-cell mean bar on both seeds. The 1-bit handheld client is the
worst; the custom-skin client is closest but still three times the mean bar. The audit-held-out
40 cases do not rescue the result: seed 1 audit mean / p95 is 2.6003 / 6.4548; seed 2 is
3.7951 / 13.8424. No subset meets the bar.

The failure is not a coverage artifact: exactly the audited 326/328 cases are scored, the two
cropped cases are listed in the receipt with the same boundary (`1.398860 px = 0.083089 cell`
outside), and no audit-only or review-config case enters the score.

## What this establishes

- With the existing **pilot `ImageEncoder` stem** (434,272 encoder parameters) and one linear
  8-number corner head, trained from scratch on the 288 synthetic training cases from 12 training
  clients, direct quad regression does **not** localize the well on the three held-out
  development clients. It is not close: mean error is 10.7x the bar on seed 1 and 13.6x on seed 2.
- The result is not a training-budget artifact inside the declared budget: the training case loss
  fell during both runs, while held-out error remained at 2.7-3.4 cells. The receipt records the
  run curves; no training-population metric is used as a claim.
- The failure is **not** an occupancy, type, reader or real-image result. No cell head was trained
  and no P2 capture was scored.

## What this does not establish

- It does **not** retire learned canonicalization. The card pre-registers two mechanisms, in
  order: direct regression (this experiment), then a render-and-compare residual refinement. This
  card ran mechanism 1 only. The pre-registered consequence of this fail is that the second
  mechanism is required; it is not a final kill of B.
- It does **not** establish that a published-width stem, a larger model, a longer schedule or a
  different loss would fail. Those are different experiments; none is substituted for this one.
- It says nothing about real captures. No 95% real-client claim is made or implied.

## Consequent next step

1. **Write a new pre-registered EXP-001b card** for the render-and-compare second mechanism
   before running it. It must state its own numeric bar and cost, reuse this same 326-case
   population and effective-cell scale, and keep the 2 cropped cases as coverage failures.
2. **Do not start EXP-002.** The cell-reader trial is blocked until canonicalization has a
   mechanism that passes its own pre-registered bar. EXP-002's admission explicitly requires
   EXP-001.
3. Keep this negative result as the measured baseline for the second mechanism. Any improvement
   claim must beat these two seeds' 2.672/3.392 mean and 6.574/7.574 p95 on the same cases, not a
   newly selected subset.

## Reference points, not like-for-like

These are the numbers the program uses to describe the registration problem. They are not
corner-error measurements and must not be read as a direct comparison.

| reference | value | what it measures | why it is not a corner comparison |
|---|---:|---|---|
| fixed read, true lattice | **0.974763 F1** | occupancy F1 at fixed `0.0` on 2,986 cells / 28 boards | occupancy classification, not corner distance |
| fixed read, predicted lattice | **0.037152 F1** | same cells and read, predicted lattice | same metric, different localization |
| learned head, own lattice | **0.439024 F1** | same cells, learned head | same metric, mixed localization and reading |
| M55 hand geometry | **0.329300 cells mean**; **2/28** boards over 0.25 | consensus-vs-target displacement on 28 training boards | different population, statistic and method |

The F1 triple is the reason a geometry probe exists: the read is strong at the true lattice and
collapses at the predicted one. EXP-001 asked whether a learned corner head can supply that
lattice on held-out clients; the answer inside this mechanism is no at the declared bar.

## Reproduction

- Probe: `scripts/exp001_corner_probe.py` at source SHA-256
  `60fda18bbc09512c307c159510f2f330ec5345d1ac4b3476894dd0e38b6aedd9`, both seeds. Supervisor
  SHA-256 `f5478185d8c5340cfd9efc670a2c78e39c10d66c1173a873935c2d0c02ee3642`, job ceiling
  2,147,483,648 B.
- Seed 1: `runs/exp001-corner-probe-s1/result.json`, job receipt
  `runs/exp001-corner-probe-s1-job.json`, 918.570 s, peak job commit 1,315,893,248 B.
- Seed 2: `runs/exp001-corner-probe-s2/result.json`, job receipt
  `runs/exp001-corner-probe-s2-job.json`, 1,087.498 s, peak job commit 1,298,182,144 B.
- Aggregate: `scripts/exp001_aggregate.py` reads those two results and writes
  [exp001-corner-probe.json](exp001-corner-probe.json). Its per-case `target_corners_px` and each
  seed's `predicted_corners_px` and `corner_errors_cells` are committed, so the arithmetic is
  re-derivable from committed bytes. The weights (1.8 MiB per seed) and pixels are retained under
  `runs/` and are not committed.
- Test: `tests/test_exp001_receipt.py` re-derives both per-seed summaries, the pooled summary and
  the verdict from the committed case rows.

**Verdict:** mechanism 1 **fails**; `exp002_unblocked=false`; `second_mechanism_required=true`.
EXP-002 has not been started.
