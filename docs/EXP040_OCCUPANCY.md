# EXP-040 - the occupancy head: what it can reach, and what a head costs

Status: **closed on measurement.** Card pre-registered at `59c6f75` before any EXP-040 receipt existed; read at `cc11a62`; aggregate `result.json` beside this file.

## Verdict

`readout-saturated`. The 0.0 crossing reads `0.847703`; the exact best threshold any decision rule on this head's own logits admits reads `0.862637`, a margin of `0.005066` under the `0.867703` bar and a gap of `0.014934` over the identity. No threshold on this head reaches the bar, so the next object is a head with parameters, not a crossing. The bound chose its threshold with the scored labels and is never cited as a read: the honest statement is that the head's whole ordering is short, not that the read gained `0.014934`.

## What was asked, and what the checkpoint exposes

The lattice line closed on measurement (EXP-037, EXP-038, EXP-039) with the residual measured as per-cell label error (EXP-035), so the recorded next object was the occupancy head. EXP-040 asked whether the head the checkpoint already has can carry it.

`runs/exp026-fit` is `TetrisStateNet-M2`, `1,024` steps, weights `a9fcba2c...`, `corpus-valid`. It exposes one `Linear(dim, 1)` occupancy head over the axial decoder, `occupancy` alone in its stage with `semantic, observability` beside it; `component_capacity` is `0`, so there is no component structure, no separate occupancy module and no per-component occupancy output. A different head is new parameters. Nothing was fitted - on these boards or any other - because the population a card may score on is the population it may not fit on.

## Pre-run arithmetic, and what the measurement did to it

| quantity | stated before the run | measured |
| --- | --- | --- |
| verdict | `readout-saturated` | `readout-saturated` |
| bound | predicted `[0.850, 0.880]` | `0.862637` |
| margin under the bar | `< 0.02`, i.e. below `0.867703` | `0.005066` |
| ceiling this card could win | `0.051191`, the whole lattice line's worth to the oracle | unchanged: `0.014934` moves nothing |
| too large to be real | any bound above `0.918894` refused as label-driven | bound gate held at `0.862637` |
| population | `15` held-out boards, fit population empty | `15` boards, `0` fitted |
| card costs | `900` s declared, `20` s expected, `<= 0.03` GiB | `27.893` s, `450` MiB peak |

The prediction held on every row: the verdict is the predicted one, the bound landed inside the predicted range, and the card's own contradiction field is empty (`prediction_held: true`).

## The measurement

| arm | threshold | F1 | per-cell error | exact boards | cells |
| --- | --- | --- | --- | --- | --- |
| identity | `0.000000` | `0.847703` | `0.063000` | `0` | `3000` |
| ceiling | `1.210642` | `0.862637` | `0.050000` | `1` | `3000` |

At the bound the head reads `tp 471`, `fp 41`, `fn 109`, `tn 2379`: precision `0.919922`, recall `0.812069`. Even when the threshold is chosen with the labels, 109 occupied cells stay ranked below 41 empty ones - those cells are not ordered by this head at any threshold, which is what saturation means here.

## The boards it can and cannot reach

| board | identity F1 | best-threshold F1 | reached the bar? |
| --- | --- | --- | --- |
| dev-6912-v0 | 0.880000 | 0.925373 | yes |
| dev-6912-v1 | 0.830769 | 0.105263 | no |
| dev-6912-v2 | 0.813559 | 0.865385 | no |
| dev-6913-v0 | 0.933333 | 0.956522 | yes |
| dev-6913-v1 | 0.701754 | 0.716981 | no |
| dev-6914-v0 | 0.819672 | 0.857143 | no |
| dev-6914-v2 | 0.867925 | 1.000000 | yes |
| dev-6915-v1 | 0.780488 | 0.914286 | yes |
| dev-6915-v2 | 0.925620 | 0.914286 | yes |
| dev-6916-v0 | 0.823529 | 0.860759 | no |
| dev-6916-v1 | 0.809524 | 0.800000 | no |
| dev-6916-v2 | 0.788462 | 0.818182 | no |
| dev-6917-v0 | 0.878788 | 0.786885 | no |
| dev-6917-v1 | 0.806452 | 0.961538 | yes |
| dev-6918-v2 | 0.925620 | 0.991150 | yes |

No single board is claimed: the bound is one global threshold, and the table shows why a global crossing is not a per-board fix - `dev-6912-v1` falls from `0.830769` to `0.105263` at the bound.

## Mechanism: where the errors are

| `|logit|` bucket | cells | errors | error rate |
| --- | --- | --- | --- |
| `[0.0, 0.5)` | 160 | 55 | 0.343750 |
| `[0.5, 1.0)` | 151 | 49 | 0.324503 |
| `[1.0, 2.0)` | 236 | 33 | 0.139831 |
| `[2.0, inf)` | 2453 | 52 | 0.021199 |

The errors are bunched at the decision point - 104 of the 189 sit at `|logit| < 1` - which is the movable-decision-point signature rather than a head that is confidently wrong. But the oracle threshold already moves the decision point to the best place these logits admit (`1.210642`) and still misses by `0.005066`: the uncertainty is real, and re-placing the crossing cannot settle it.

## What it refused

- A gain claim. The bound is an oracle: it selects its threshold with the scored labels, so `0.862637` and its `0.014934` gap are the head's own headroom, never a read.
- A calibrated-crossing card. A crossing that reaches `0.867703` does not exist on this head's logits, so the branch that would have written it is closed by measurement rather than left open.
- A per-board fix. One global threshold moves the mean and collapses `dev-6912-v1` from `0.830769` to `0.105263`, so nothing here licenses a per-board crossing either.
- An exactness claim. At the bound the per-cell error is `0.05`; the uniform-error per-board exact probability at 200 cells is `0.00003505`, and the one exactly-right board is recorded as a board-level coincidence in the limitations, not as a delivered property.

## The next object, priced

The verdict makes the next object a rebuilt occupancy head with `component_capacity > 0`: parameters, not a threshold. Its price is measured, not estimated - `1,024` steps, `2,254.717` s (`runs/exp026-fit-job.json`) at the same trunk and mix, plus its own corpus gate at the head it lands on.

It must be its own card because it trains on the mix, and the mix is not this card's population: fitting a rebuilt head on these `15` held-out boards would break the rule this card was written to obey. That card's pre-run arithmetic has to state the per-cell error it needs (`0.026%` for the release gate, `0.05` measured at this head's own oracle) and the F1 it must beat (`0.862637`, this head's ceiling, not `0.847703`, because a new head is not allowed to be scored against a weaker bar than the old head's best possible read).

## Limitations

- The bound is an oracle on the scored boards: it chooses its threshold with the labels, so no score above the identity arm is a read and the gap is not a gain.
- The bound is global, not per board: one board collapses at it, so no per-board statement follows from the mean.
- The one exactly-right board at the bound is a board-level coincidence at a uniform 0.05 cell error, not something the bound delivers.
- No head was built or fitted, so nothing here measures what a component-capacity head would reach; this card prices that card, it does not preview it.
- 15 boards at 200 cells leave 109 occupied cells below the bound that no threshold reaches; whether a richer head orders them is untested here.

## Receipts

| artifact | path | head | status |
| --- | --- | --- | --- |
| card (pre-registered) | `docs/EXPERIMENT_CARDS.md` | `59c6f75` | before any EXP-040 receipt |
| refused first read | `runs/exp040-read-job.json` | `59c6f75` | passed, verdict refused by its own identity gate (V-258) |
| read | `runs/exp040-read-r2-job.json` | `cc11a62` | passed, exit 0, 29.086 s |
| aggregate | `docs/evidence/exp040-occupancy/result.json` | `cc11a62` | copies the read verbatim |

