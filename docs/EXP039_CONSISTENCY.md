# EXP-039 - the per-board self-consistency refinement fails, and the lattice line closes

**Verdict: `consistent-fails`, margin `0.203971`.** Choosing each board's shift by the confidence of the
reader's own decision makes the read worse, not better: `0.847703 -> 0.663732`, with the per-cell error
`0.063 -> 0.127333`. The identity arm reproduced `0.847703` exactly, so the failure belongs to the
selection rule, not the instrument.

Aggregate: [docs/evidence/exp039-consistency/result.json](evidence/exp039-consistency/result.json).
Receipt: `runs/exp039-read-job.json`, `passed`, exit `0`, `914.715` s, clean head `1f71825`.

## What was selected, and from what

`81` candidate shifts (`+-2.0` cells at `0.5`-cell steps along the stage basis axes) per board, scored by
the mean log-likelihood the reader assigns to its own `0.0`-crossing decision, `-log(1+exp(-|z|))` over
the `200` window cells, with a uniform prior and deterministic ties. Nothing about a board's measured
offset enters the choice.

## Why it fell short

The score has a direction, and it is not the offset's. Nine of fifteen boards chose a shift on the grid
boundary and ten chose `>= 2` cells, while the twelve boards the grid can reach have a mean measured
offset of only `0.492981` cells. The chosen mean magnitude is `1.96999` cells - about four times the
offset it is meant to remove - only `2` of `12` reachable boards move closer, and the chosen and measured
shift agree in sign on `4` of `12`. Enlarging the shift finds lattices where the reader is more confident
about more cells, mostly by being confidently empty, so its confidence rises while the per-cell error
doubles.

Three boards sat outside the grid's `2.828427`-cell reach and could not be helped by construction:
`dev-6912-v1` (`13.005` cells), `dev-6917-v0` (`3.191`) and `dev-6916-v1` (`3.165`). The aggregate
reports them separately instead of averaging them into the mechanism.

## What this settles

- With EXP-037 (per-client constant) and EXP-038 (cross-board regression), three independent selection
  rules have now been refused on the same held-out protocol, and all three fail the same way: the
  correction's magnitude is set by the procedure, not by the board (`2.369728x` for the ridge,
  about `4x` for the confidence argmax).
- The stage basis is at its information limit for the shapes this programme can afford: a local grid
  cannot see a thirteen-cell error, and the reader's confidence is not a registration signal.
- **The lattice line closes.** The whole line was worth at most the `0.051191` F1 between the stage read
  and the oracle read, and exactness needs `0.026%` per-cell error against the reader's `6.3%`, which no
  lattice correction moves (EXP-035). Further lattice cards are refused.

## The one next hypothesis

**The reader's occupancy head.** The residual is per-cell label error (EXP-035), so the next card
addresses *which cells* the reader calls occupied, not *where the grid is*. Target: cut the `6.3%`
per-cell error without moving the lattice.

## Caveats

Synthetic generators only, one checkpoint (`runs/exp026-fit`, `a9fcba2c...`), one raster per board, one
seed. The grid and the score were fixed on the card before the receipt existed. That card's reach
arithmetic named one board as out of reach and the measurement shows three (V-257); the card is kept
unedited as the pre-registration.
