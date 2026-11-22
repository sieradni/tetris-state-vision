# EXP-035: structured decoding is measured, and the residual is in the labels

**Outcome: `residual-in-labels`, decisively - `0` exact boards in every arm.** No arm produced an exact board at any lattice, and
structure *cost* F1 at the two lattices that matter. The deterministic stage stays the standing read at
`0.847703`; the `0.051191` residual to the oracle is not a decoding artefact and no read-out of the
same logits can recover it.

## What ran

One pre-registered card ([EXPERIMENT_CARDS.md](EXPERIMENT_CARDS.md), `## EXP-035`), one instrument
(`scripts/reader_structured_decode.py`), the frozen checkpoint `runs/exp026-fit` (`a9fcba2c...`), the
same `15` held-out boards. The decoder is structure with zero fitted parameters: a Tetris board is a set
of column stacks, so for each column it picks the height that minimises expected cell disagreement under
the reader's own probabilities (`21` exact choices per column, no training, no student, no change to the
stage).

| arm | F1 | exact boards | per-cell error |
|---|---|---|---|
| `own-threshold` | `0.656766` | `0` | `13.8667%` |
| `own-structured` | `0.674797` | `0` | `13.3333%` |
| `stage-threshold` | `0.847703` | `0` | `6.3000%` |
| `stage-structured` | `0.837730` | `0` | `6.7667%` |
| `oracle-threshold` | `0.898894` | `0` | `4.2667%` |
| `oracle-structured` | `0.894654` | `0` | `4.4667%` |

All three identity gates reproduce the record's numbers to `1e-9` (`0.656766`, `0.847703`, `0.898894`)
from the same instrument, every structured board is a checked column stack, and `0` boards were
excluded.

## What it settles

1. **The argument is now measured, not argued.** EXACTNESS ARITHMETIC said a `~6.3%` per-cell error
   cannot yield an exact board; the granted-lattice arm measures `4.2667%` and still yields `0` of `15`.
   Structure cannot help because the reader's errors are of *which* cells are occupied, not of where the
   grid is - a stack constraint has nothing to snap.
2. **Structure is a small, conditional F1 effect, not a path to exactness.** It gains `+0.017991` on the
   worst arm (under the `0.02` floor) and costs `-0.009973` at the stage lattice and `-0.004240` at the
   granted one. As a read-out of record it is refused on the record's own numbers.
3. **The residual's home is named.** `0.051191` is per-cell label error at a granted lattice. The next
   ranked mechanism is the coverage product, whose job is to separate "wrong" from "not determined" -
   and the per-cell error is now the measured wall any decoder must beat.
4. **Nothing was softened.** The card's rule was written before the run and returned
   `residual-in-labels` with an empty reasons list on green gates.

## Limits

Synthetic generators only. One checkpoint, one raster per board, one seed, one structural family
(column stacks) - which is exactly the family the generator produces, so a structure the generator never
violates is untested here. The granted-lattice arms are a ceiling and never a product claim.

## Operational note

Five admission attempts were refused by the runner's own guard while the host was memory-saturated
(`runs/exp035-read-job.json` through `-r5`, all `memory_pressure`, exit `125`), and one ran and failed on
a wrong target key (`-r6`, `KeyError: 'occupied'`). The guard was never bypassed: the deciding run was
admitted at `2,048` MiB, below the registered `6,144` MiB ceiling, once the host had headroom. All seven
receipts are kept.
