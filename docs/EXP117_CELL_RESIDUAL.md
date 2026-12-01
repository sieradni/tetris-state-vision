# EXP-117: the residual is local - `64` cells, in the floor rows and the middle columns

**Status: `exp117-residual-local`.** In the units the read is scored in, the gap EXP-116 closed by arithmetic is
small and finite: `3,812` boards x `200` cells = `762,400`, `727` of them wrong, and the requirement admits `663`
- so **`64` cells**, `8.8%` of this read's errors, separate it from the requirement. This pass attributes all
`727` and finds them not diffuse: the **floor rows** (`0`-`4`, the five lowest) hold `446` of them (`61.3%`) and
the **middle columns** (`3`-`7`) hold `593` (`81.6%`), while a single column, `4`, holds `196` (`27.0%`). The
residual is likewise **not** confidently wrong: `710` of `727` (`97.7%`) sit in the lowest `|margin|` quartile, so
this is the read's own uncertainty, not a systematic misread at confident cells. Nothing was rendered, fitted, or
re-decoded under a different rule; the count is exact and the control reproduced EXP-112 to the digit.

Card: [EXPERIMENT_CARDS.md](EXPERIMENT_CARDS.md) `## EXP-117`, committed `4c01ccc` before any measurement.
Instrument: `scripts/exp117_cell_residual.py`, committed `1b201b2` and fixed at `fd29c46` before any number was
reported (V-336). Receipt: `runs/exp117-job.json` (`passed`, exit `0`, `163.041` s, peak `266,878,976` B under the
declared `1,536` MiB, `git_dirty: false` at `fd29c46`, launch `launch-budget-bypassed` with a written reason).
Report: [exp117-cell-residual-r1.json](exp117-cell-residual-r1.json) (`17,202` B, `sha256 0112037f…`).

## Control first, to the digit

| | recorded (EXP-112) | reproduced |
|---|---|---|
| point | `0.0009535676810073452` | identical |
| interval | `[0.0008493788449372147, 0.0010613297305997126]` | identical |
| boards / clusters | `3,812` / `1,728` | identical |
| decoded exact | `3,407` | identical |
| known / wrong cells | - | `762,400` / `727` |

The nested count controls also reconcile: `1,348` partial-mask rows (`no-labelled-cells`) + `24` unsupported truths
+ `3,812` scored = `5,184` census rows, which is EXP-113's classification, not a new one.

## The gap, in cells

| quantity | cells | point |
|---|---|---|
| known | `762,400` | - |
| wrong | `727` | `0.000953568` |
| admitted at most | `663` | `0.000869622` |
| one more would miss the point | `664` | `0.000870934` |
| **gap** | **`64`** | `8.80%` of the errors |
| decisive miss at `1,728` needs | `745` (`18` more) | `0.000976632` |

`64` cells, not a percentage - and the measured point is `1.0952x` the requirement, so the same `64` cells are
what EXP-116's `8.7%` means.

## The boards are the wrong unit

`405` of `3,812` boards carry at least one wrong cell (`1.795` each): `3,407` boards are exact, `226` carry one,
`90` two, `47` three, `39` four, `2` five and `1` six or more. The thirteen worst boards' complete repair removes
exactly the `64`-cell gap, and the worst decile of boards holds `96.7%` of all wrong cells - so the residual is a
property of a fifth of the boards, not of every board. The worst single board (`511`, `mobile_dark_v4`) holds `14`.

## The local strata: where the `727` sit

| family | members | best single member | wrong | share |
|---|---|---|---|---|
| row | `20` (`14` carry errors) | `0`, the floor row | `113` | `15.54%` |
| row | | `4` | `96` | `13.20%` |
| row | | `3` | `88` | `12.10%` |
| row | | `1` | `78` | `10.73%` |
| row | | `2` | `71` | `9.77%` |
| column | `10` (`10` carry errors) | `4` | `196` | `26.96%` |
| column | | `5` | `143` | `19.67%` |
| column | | `3` | `114` | `15.68%` |
| column | | `6` | `74` | `10.18%` |
| column | | `7` | `66` | `9.08%` |
| position | `200` (`96` carry errors) | `row4-col4` | `31` | `4.26%` |
| board | `3,812` (`405` carry errors) | board `511` | `14` | `1.93%` |

The five floor rows hold `446` of the `727` (`61.3%`); the five middle columns hold `593` (`81.6%`). Row `0` is the
floor - EXP-082 records "occupied components all reach row `0`" - so the concentration is at the bottom of the stack,
where the floor border and the densest occupancy are, not at the spawn rows (`19`) that the same order puts at the top.

**These are oracle bounds, not levers.** A single column's complete repair would remove `196` cells and a single row's
`113`: column `4` alone would put the point at `0.000696485` and row `0` alone at `0.000805352`, both below the
requirement under the point rule. But repairing an identified row or column for free is not a read change that exists;
it prices what a targeted change on those cells' *features* would have to buy, `196` and `113` cells respectively,
and it is the first time the record has a name and an address for the gap.

## The residual is near-ties, not confident errors

| `|margin|` quartile | cells | wrong | share of wrong |
|---|---|---|---|
| `q1-lowest` | `190,600` | `710` | `97.66%` |
| `q2` | `190,600` | `7` | `0.96%` |
| `q3` | `190,600` | `8` | `1.10%` |
| `q4-highest` | `190,600` | `2` | `0.28%` |

So the read is not sure of itself where it is wrong: `97.7%` of the errors are the cells the reader gives the least
margin, which is why the support decode corrects so much beside them. The decode's own contribution: a plain threshold
read (`margin > 0`) would get `953` cells wrong (`0.00125`), so the committed support decode removes `226` of those
`953` errors (`23.7%`) before it returns its board.

## Population strata (bounds)

| stratum | cells | wrong | share |
|---|---|---|---|
| `console_tv_v4` | `247,399` | `379` | `52.13%` |
| `mobile_dark_v4` | `258,000` | `348` | `47.87%` |
| `mobile_light_v4` | `257,000` | `0` | `0.00%` |
| view `2` | `255,400` | `281` | `38.65%` |
| view `0` | `253,400` | `231` | `31.77%` |
| view `1` | `253,600` | `215` | `29.57%` |
| occupied truth | `158,154` (`20.7%` of cells) | `314` | `43.19%` |
| empty truth | `604,246` | `413` | `56.81%` |
| false positive (empty read occupied) | `413` cells | `413` | `56.81%` |
| false negative (occupied read empty) | `314` cells | `314` | `43.19%` |
| near (`<= 0.25` cells) | `417,600` | `344` | `47.32%` |
| far | `344,800` | `383` | `52.68%` |

Two of three clients carry the residual and `mobile_light_v4` carries none, but the row and column concentration is
inside both error-carrying clients' totals, so it is not one client's own. Errors are more often phantom (`56.8%` of
empty cells read occupied) than missed pieces (`43.2%`), and they sit slightly more often on far boards (`52.7%`) than
near ones - neither asymmetry is large enough to name a mechanism.

## One thing this pass cannot separate, and it is the next question

The floor rows and the middle columns are also where occupancy is densest, and this report does **not** cross-tabulate row
or column against truth occupancy. So the concentration is real, but whether it is a property of the **read** (errors
where the stack is) or of the **population** (more occupied cells to be wrong about near the floor) is not settled here.
That is the discriminating measurement, and it is cheap: the same recompute, crossed by `(row x truth)` and
`(column x truth)`, plus `(client x row)` and `(client x column)` to separate a shared lattice effect from each client's
own. No lever was chosen from this data and no rule moved.

## What this closes, and what it does not change

**Closes:** the claim that the residual is diffuse. EXP-116 left "a read `>= 8.7%` better at any corpus" as the only
route, with no address. This pass gives the gap its units (`64` cells), its shape (`405` of `3,812` boards, `1.795` each),
and its address (the five floor rows, the five middle columns, a single column holding `27.0%`), and it shows the errors
are near-ties rather than confident misreads (`97.66%` in the lowest margin quartile).

**Does not change:** the requirement `0.000870657`, the decision rule, `exp111-indeterminate`, `exp112-unresolved`,
`exp115-corpus-cannot-decide`, `exp116-corpus-cannot-admit` and `read103b-unadmitted`; every threshold and frozen scope.
No `GROUP_SPACE` or `BOARD_BLOCKS` change, no generator block, no refit, no rule chosen from this data.

**Complete state:** queue, hold and `all_three` are **not measured**; the board figure is not substituted for them.

**Deviation, recorded (V-336).** The first launch of the instrument scored the control and reproduced every number above,
then died before writing a report: the report's board block shadowed the name of the board count, so the row/column
reshape received a dict. The failed receipt is retained as `runs/exp117-job-r0-instrument-failed.json`; the fix was
committed at `fd29c46` before any number was reported; both launches carried `launch-budget-bypassed` with a written
reason on argv. Nothing here relabels a bypass as priced, and no run evidence was deleted.

## Read this next

Whether the floor/middle concentration is the read's or the population's: cross-tabulate the `727` wrong cells by
`(row x truth)`, `(column x truth)`, `(client x row)` and `(client x column)`, with the local rule re-applied to the
conditional rate. If the concentration survives conditioning on occupancy and is shared by both error-carrying clients, it
is a lattice/geometry effect with a name (`stage_displacement` is already known inexact: only `346` of `3,812` boards
placed the stage exactly in EXP-112's census); if it dissolves, it was the population's density, and the `64` cells have
no local address after all. Either outcome is a measured answer, and neither moves a threshold.
