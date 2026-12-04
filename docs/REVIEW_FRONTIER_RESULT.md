# EXP-127 - the review channel's label-efficiency frontier, measured

**Status.** One measured run under [EXP-127](EXPERIMENT_CARDS.md), receipt
`runs/exp127-frontier-r8-job.json` (`passed`, exit `0`, `78.161` s, peak job commit `735,719,424` B,
clean at `2606870`, report `docs/exp127-frontier-r8.json`), byte-identical to the earlier clean
`runs/exp127-frontier-r7-job.json` and to `-r6` (`passed`, `82.585` s). Every failed or stopped
attempt is history and keeps its refusal (`runs/exp127-frontier-r1-job.json` ... `-r5-job.json`). **The reviewer is a
simulation**: every reviewed cell is the synthetic generator's own truth at a training-split board
outside the corpus draw, so this is an ablation of what a limited record can buy - never a person's
review and never a real capture.

**Read.** The frozen EXP-044 checkpoint
(`runs/exp044-d240-fit`, weights `f2c7bbd1...`, `1,024` steps), at the read's stage lattice
(`detect_box -> anchor_lattice -> floor_snap`), the same lattice EXP-081 scored.

## Populations

| population | boards | cells | role |
| --- | --- | --- | --- |
| training split, groups `0..11` | `36` | `7,200` | the head's corpus term |
| training split, groups `100..103` (the reviewer's draw) | `36` per seed | `2,400` per seed | the simulated reviewer's boards |
| development split (held-out) | `20` | `3,000` | the deciding population, never trained or reviewed |

The deciding boards carry `3,000` known cells (`20 x 150`), so the standing read is
`0.757241` per-cell F1 at the `0.0` crossing - it reproduces EXP-044's committed `0.756720` to the
third decimal, so the read is that checkpoint at that lattice.

## The frontier

Reviewed cells per reviewer board: `1`, `2`, `4`, `8`, `16`, `32` (12 to 384 cells per seed, three
seeds, paired). Delta is the held-out per-cell F1 gain over the standing read.

| reviewed cells | uncertainty (mean / min / max) | uniform (mean / min / max) |
| --- | --- | --- |
| `12` | `-0.004696` / `-0.013627` / `+0.005608` | `-0.014623` / `-0.024739` / `+0.005608` |
| `24` | `-0.002121` / `-0.013627` / `+0.004324` | `-0.017220` / `-0.028739` / `+0.001817` |
| `48` | `+0.002184` / `-0.033712` / `+0.034255` | `-0.003724` / `-0.029615` / `+0.013610` |
| **`96`** | **`+0.016135`** / `-0.005637` / `+0.027569` | `+0.004954` / `-0.019897` / `+0.031537` |
| `192` | `+0.015474` / `+0.004491` / `+0.021109` | `-0.006577` / `-0.028559` / `+0.005180` |
| `384` | `+0.014576` / `-0.005625` / `+0.028532` | `-0.002363` / `-0.024739` / `+0.022361` |

Measured slopes: `0.00004816` F1 per reviewed cell (uncertainty) and `0.00002489` (uniform).

## The verdict, and what it means for the card

- **The gate is not met.** The measured ceiling is `0.016135` at `96` reviewed cells, `0.003865`
  below the `0.020` floor; the peak's paired three-seed block fails with one seed at `-0.005637`; the
  fitted line would need about `525` cells, past the measured peak. At `192` cells every seed is
  positive (`+0.004491` minimum) but the mean is still below the floor. The floor is **unreachable on
  this instrument at this declaration**, and the card says so with the measured numbers rather than
  inventing a pass.
- **Selection matters more than the budget.** Uncertainty selection is the measured winner: it is ahead of
  uniform at every budget from `48` cells on, by `+0.011181` at `96` cells (`0.016135` against
  `0.004954`) and `+0.016939` at `384` cells (`0.014576` against `-0.002363`). The pipeline's
  selection rule is therefore the read's own least-confident cells (`scripts/review_frontier.py
  --select uncertainty`, the declared default and the measured winner), and the report says the two agree.
- **What a record buys is small.** At best a `0.016` F1 move for `96` simulated reviewed cells - an
  honest price of what the review channel delivers at this budget, before a single person reviews a
  board.

## Reproduce it

From the repository root, one command inside a bounded job (AGENTS.md, COMPUTE.md 4):

```powershell
.venv/Scripts/python.exe -X utf8 scripts/run_bounded.py --memory-mib 4096 --wall-seconds 1800 --work-items 92 --threads 1 --receipt runs/exp127-frontier-r10-job.json -- "C:/Users/micha/Code/tetris-state-vision/.venv/Scripts/python.exe" -X utf8 scripts/review_frontier.py --report docs/exp127-frontier-r10.json
```

That exact line, copied as written, writes `runs/exp127-frontier-r10-job.json` and
`docs/exp127-frontier-r10.json`; both must equal the recorded frontier - the report carries
`simulation: true` and `reviewer: "simulated audit-split truth"`, its `selection.default` and
`selection.winner` are both `uncertainty` (the command passes no `--select`), and its
`baseline.heldout_f1`, `frontier` and `verdict` are the numbers above. It was executed exactly that
way on 2026-12-04 from a fresh shell at clean `6c2b327` (the standalone tool's head) and
again from outside the repository with consumer paths: exit `0`,
`runs/exp127-frontier-r10-job.json` (`passed`, `80.851` s, peak job commit `730,152,960` B,
`git_dirty: false`), and `docs/exp127-frontier-r10.json` is byte-identical to
`docs/exp127-frontier-r8.json` (`rows`, `frontier`, `baseline` and `verdict` all equal). The earlier
pair `r9` was the first verbatim reproduction at `b9df013` (`80.915` s) and is kept. The command
passes no `--select`, so the report's `selection.default` and `selection.winner` (both `uncertainty`,
`winner_consistent_with_default: true`) are the pipeline's default proven by the run itself.

`--plan` prints the declared contract without torch; `tests/test_review_frontier.py` pins the selection,
the head's fit and the gate rule.
