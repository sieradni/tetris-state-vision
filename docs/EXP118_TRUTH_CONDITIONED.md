# EXP-118: the residual under truth - the concentration is the read's, at equal occupancy

**Status: `exp118-residual-read`.** EXP-117 left one thing unsaid: the floor rows hold `61.3%` of the `727` wrong
cells, but the floor is also where occupancy is densest, so the concentration could have been the population's. This
pass conditioned every wrong cell on its truth class and asked the same question - does a local stratum hold more
errors than the population's two class rates predict? **It does.** The `64`-cell gap has an address at equal truth:
column `4`, on its empty cells, carries an excess of **`141.17` cells** (`2.205x` the `64` the read is short), and the
five floor rows together carry **`184.42`** (`2.882x`). No single row reaches `64` (the largest, row `0`, is `52.02`)
and no single board does (`13.80`), so the local answer is the column, not the row.

Card: [EXPERIMENT_CARDS.md](EXPERIMENT_CARDS.md) `## EXP-118`, committed `d69ff87` before any measurement.
Instrument: `scripts/exp118_truth_conditioned.py`, committed `5cdce61` before any number was reported, after a first
draft was refused at inspection (see the deviation below). Receipt: `runs/exp118-job.json` (`passed`, exit `0`,
`179.52` s, peak `266,797,056` B under the declared `1,536` MiB, `git_dirty: false` at `5cdce61`, launch
`launch-budget-bypassed` with a written reason). Report:
[exp118-truth-conditioned-r1.json](exp118-truth-conditioned-r1.json) (`69,373` B, `sha256 2c6c4fae…`).

## Control first, to the digit

| | recorded | reproduced |
|---|---|---|
| point | `0.0009535676810073452` | identical |
| interval | `[0.0008493788449372147, 0.0010613297305997126]` | identical |
| boards / clusters / decoded exact | `3,812` / `1,728` / `3,407` | identical |
| known / wrong cells | `762,400` / `727` | identical |
| false negatives / false positives | `314` / `413` | identical |

The class totals are EXP-117's own: `158,154` occupied cells and `604,246` empty ones. The excess is a decomposition
of the same errors, not a new score: the population's two rates predict `727.000` of the `727` wrong cells (`0.000000`
identity residual), and the excess sums to zero over each partition - rows, columns, boards and positions - with a
largest deviation of `7.46e-14` cells.

## The decomposition: observed, class-predicted, excess

The population's prediction is `N_occupied * 0.001985407 + N_empty * 0.000683496`, the two measured class rates
`314/158,154` and `413/604,246` - `2.905x` more often on an occupied cell at the whole-read level.

| stratum | cells | occupied | observed | class-predicted | excess |
|---|---|---|---|---|---|
| rows `0`-`4` (the floor) | `190,600` | `100,859` | `446` | `261.58` | **`184.42`** |
| columns `3`-`7` (the middle) | `381,200` | `75,232` | `593` | `358.49` | **`234.51`** |
| column `4` | `76,240` | `13,574` | `196` | `69.78` | **`126.22`** |
| column `5` | `76,240` | `16,830` | `143` | `74.02` | `68.98` |
| column `3` | `76,240` | `6,847` | `114` | `61.02` | `52.98` |
| row `0` | `38,120` | `26,824` | `113` | `60.98` | `52.02` |
| row `4` | `38,120` | `13,852` | `96` | `44.09` | `51.91` |
| `row4-col4` | `3,812` | `1,101` | `31` | `4.04` | `26.96` |
| board `511` | `200` | `46` | `14` | `0.20` | `13.80` |

## The local families, against the `64`-cell gap

| family | members | best strand | observed | class-predicted | excess | repairs the gap? |
|---|---|---|---|---|---|---|
| column | `10` | `4` | `196` | `69.78` | `126.22` | **yes** |
| `column x truth` | `20` | `column4-empty` | `184` | `42.83` | `141.17` | **yes** |
| row | `20` | `0` | `113` | `60.98` | `52.02` | no |
| `row x truth` | `40` | `row4-empty` | `72` | `16.59` | `55.41` | no |
| `position x truth` | `400` | `row3-col4-empty` | `30` | `1.52` | `28.48` | no |
| position | `200` | `row4-col4` | `31` | `4.04` | `26.96` | no |
| board | `3,812` | `511` | `14` | `0.20` | `13.80` | no |

So the address is one interior column, not the floor as a slab: no row and no position reaches `64` even on its own
truth class. Of the `20` column-by-truth strata `9` have a positive excess and `3` columns reach `64`; of the `20` rows
`10` do, and the largest is `52.02`.

## The floor is uniformly misread, not density-driven

Within the floor rows the two class rates are **equal**: `0.002339900` on occupied cells and `0.002340068` on empty ones,
`236/100,859` and `210/89,741`. At the floor, occupancy does not predict the error at all - the read errs at the same
conditional rate whether the cell is occupied or empty - so the `446` floor errors are not "more occupied cells to be
wrong about". The whole-read `2.905x` on occupied cells comes from rows `0`-`1`, where occupancy dominates (`26,824` and
`24,293` of `38,120` cells) and the errors are mostly false negatives (row `0`: `102` of `113`).

Column `4`'s excess points the other way: `184` of its `196` wrong cells are on **empty** cells (`0.002936` against
`0.000884` on occupied, `3.32x`), so the column effect is a phantom-piece effect, not a missed-piece effect.

The partition also charges the top of the stack back to the population: rows `9`-`19` all carry negative excess, and
rows `14`-`19` are read with **exactly zero** wrong cells against `26.1`-`26.85` class-predicted each, so the pooled
rates overstate the spawn rows by `26` cells a row. The excess is therefore two-sided - `+184.42` at the floor,
`-26`-a-row above row `13` - and both directions are stated.

## The clients (separability bounds, not local answers)

| client | boards | observed | class-predicted | excess |
|---|---|---|---|---|
| `console_tv_v4` | `1,237` | `379` | `236.00` | `+143.00` |
| `mobile_dark_v4` | `1,290` | `348` | `245.74` | `+102.26` |
| `mobile_light_v4` | `1,285` | `0` | `245.27` | `-245.27` |

The pooled class rates are **not a per-client null**: `mobile_light_v4` reads zero wrong cells, `245.27` fewer than the
pooled rate predicts for it. And the address is not shared: `console_tv_v4 x column 4` carries `146.36` excess (`169`
observed against `22.64`), while `mobile_dark_v4`'s best column is `7` (`38.68`) and `mobile_light_v4` is negative on
every row and column (best `-8.80`). So column `4`'s excess is largely the console client's, and this pass bounds that
without separating it - a client-crossed stratum is a separability bound and is never counted as a local answer.

## What this closes, and what it does not change

**Closes:** the population hypothesis for the `64`-cell gap. At equal truth the floor keeps `184.42` excess cells
(`2.882x` the gap) and column `4` alone keeps `126.22` (`1.972x`), so the concentration EXP-117 found is not the floor's
occupancy density. It also locates the read's asymmetry: the `2.905x` occupied-cell rate is rows `0`-`1`'s occupancy,
while the floor rows' class rates are equal, and the column effect runs the other way, on empty cells.

**Bounds, not levers.** Column `4`'s complete repair would remove `196` cells (point `0.000696485`) and its excess alone
`184` (`0.000768405`); the floor's excess would put the point at `0.000711679`. All three are below the requirement
`0.000870657`, but repairing an identified stratum for free is not a read change that exists - these price what a
targeted change on those cells' features would have to buy, and they are labelled oracle bounds.

**Does not change:** the requirement `0.000870657`, the decision rule, `exp111-indeterminate`, `exp112-unresolved`,
`exp115-corpus-cannot-decide`, `exp116-corpus-cannot-admit`, `exp117-residual-local` and `read103b-unadmitted`; every
threshold and frozen scope. No `GROUP_SPACE` or `BOARD_BLOCKS` change, no generator block, no refit, no rule chosen from
this data.

**Complete state:** queue, hold and `all_three` are **not measured**; the board figure is not substituted for them.

**Deviation, recorded.** The instrument's first draft was refused at inspection and **before it was committed or
launched**, so no receipt exists for it and nothing ran: its truth-split tables carried dead and patched expressions
(`[...][:0] or [...]`) and one client stratum was assigned twice, the class of mistake V-336 was. The rewrite standing in
`5cdce61` was compiled before the launch, and the launch carried `launch-budget-bypassed` with a written reason on argv.
No bypass is relabelled as priced and no run evidence was deleted.

## Read this next

The address is now a lattice *and* a client: column `4`'s excess is largely `console_tv_v4`'s, while the pooled rates
are not a per-client null. The discriminating question is whether the column-`4` phantom-piece excess is a common lattice
effect - one feature change that lifts column `4` on all three clients, scored against the population it decides - or a
per-client calibration, which under EXP-038's rule must be fitted on the client it decides. Either way none of the three
clients has been separated from the lattice by this pass, and a change that targets column `4` while being fitted on
`console_tv_v4` would transfer the console client's error scale to the other two.
