# EXP-046 - the occupancy head at the stage lattice

**Verdict: `refused`.** A 64-unit hidden layer between the cell feature and the published
`Linear(240, 1)` occupancy head reads **`0.667463`** at the deterministic stage lattice against the
published head's **`0.756720`**, a paired delta of **`-0.089257`** on the fifteen held-out boards -
below the replacement bar `0.862637` by `0.195174` and below a claim `0.867703` by `0.200240`. All
seven gates are green, including the paired initialization (`269` shared tensors, `0` differ) and the
new `5.0`-cell sanity guard (`1.695097`). The pre-registered prediction is **missed on four of five
clauses**; the fifth (verdict `refused`) held, and the record is not rewritten.

## What was measured

The control is EXP-044's committed stage-lattice read of the `240`/`1,024` v4-native fit: the
published linear head, `0.756720` F1 at `0.117667` per-cell error, `0` exact boards of `15`. The
lever is a fresh, matched fit of the same declaration with only the head changed to
`Linear(240, 64) - GELU - Linear(64, 1)` (seed `20261026`, `1,024` steps, `v4m`, native capture,
trunk `240`). It reads:

| arm | F1 | per-cell error | exact boards |
|---|---|---|---|
| control (published linear head, stage lattice) | `0.756720` | `0.117667` | `0/15` |
| lever (hidden-64 head, own lattice) | `0.622248` | `0.217333` | `0/15` |
| lever (hidden-64 head, stage lattice) | `0.667463` | `0.185667` | `0/15` |
| lever (hidden-64 head, granted lattice) | `0.683636` | `0.174000` | `0/15` |

The lever is worse than the control at **every** lattice the card scored, and its granted-lattice
ceiling (`0.683636`) is itself `0.073084` below the control's stage read. That is the load-bearing
number: even with perfect geometry this head does not reach what the linear head reads without it.
The geometry term cannot repair a per-cell calibration that is worse to begin with.

Paired result: `15` boards, delta `-0.089257`, positive on `2` of `15`, `0` unpaired, floor `0.020`,
preference `control-over-head`. The board-level distribution is not a few outliers: 13 of 15 boards
lost F1 to the hidden layer.

## Why this is not the paired-endpoint claim it might look like

The paired initialization proves the lever and control start from the same tensors; it does not
prove they end at the same trunk. The hidden head changes the loss's gradient path from step 1, so
the lever's trunk is a different function after `1,024` steps. What this card measures is therefore
**the whole training path with the head changed**, not the decode of one fixed trunk with two heads.
That is the card as pre-registered, and it is the honest scope of the number. The granted-lattice
arm is the part that isolates the head's representational ceiling from the trunk's placement, and it
is the part that refuses the mechanism.

## Prediction, recorded as missed

Predicted: head F1 in `[0.76, 0.82]`, delta in `[0.000, +0.060]`, at least `8` positive boards,
preference `head-over-control`, verdict `refused`. Measured `0.667463`, `-0.089257`, `2` positive,
`control-over-head`, `refused`. Four clauses missed; the verdict clause held. The direction was not
just smaller than predicted, it inverted: the hidden layer costs `0.089` F1 at the stage lattice.

## Gates

`corpus_valid`, `run_complete`, `population_identity`, `label_integrity`, `stage_sane`,
`source_identity`, `paired_initialization` - all `true`. `stage_sane` is the collapse guard this card
declared (V-244): `1.695097 <= 5.0`, against the wrong-convention control's `9.574522`.

## Cost, and the disk defect it exposed

- Profile r4: `182.802` s. Fit r4: `2,601.03` s for `1,024` steps (`2.540` s/step), peak job commit
  `1,161.5` MiB. Read: `35.743` s.
- Artifacts: `1,069.9` MiB for the fit - eight snapshots at `121.6` MiB each (model plus optimizer
  state), not the `42` MB the card priced. Total EXP-046 footprint `2.14` GiB against the card's
  `0.6` GiB line and the programme's `1.5` GiB ceiling; `space_audit --apply` reclaimed only
  `0.03` GiB because the profiles genuinely differ.
- The violation is recorded as V-279: `--checkpoint-every 128` at `1,024` steps writes eight
  snapshots, each carrying optimizer state, against the rule of at most three and none. Nothing was
  deleted; the rule now carries the launch arithmetic (DIRECTION section 6).

## What this settles, and what it does not

- Settled: **more occupancy-head capacity, in this shape at this budget, is an anti-lever.** The
  head is not the wall in the direction the programme hoped; at `240`/`1,024` the linear head is the
  better read, and a nonlinear head's granted ceiling is below it.
- Not settled: whether a *different* mechanism (a per-cell objective, a structured decoder trained
  on this checkpoint's features, or a capacity bound declared from measurements) can move the
  residual. The card's declared branch is the wall protocol, not a second head shape: two
  independent mechanisms with a measured cause before any further head arm.
- The deterministic stage remains the standing read at `0.756720`. No lattice or head arm is
  admitted on the strength of this result alone.

## Receipts

- Pre-registration: commit `f7b0456`; head fixes `f7c6504`, `23900cb`; wall addendum `5658273`.
- `runs/exp046-profile-r4-job.json` (`passed`, `182.802` s, clean)
- `runs/exp046-fit-r4-job.json` (`passed`, `2,601.03` s, `1,024` steps, clean)
- `runs/exp046-read-job.json` (`passed`, `35.743` s, all seven gates, clean)
- Control: `runs/exp044-read-d240-job.json`; read `runs/exp044-read-d240.json`
- Aggregate: `docs/evidence/exp046-occupancy-head/result.json`
- Failed history retained: `runs/exp046-profile-job.json`, `runs/exp046-fit-r3-job.json`,
  `runs/exp046-admission-probe-job.json`.
