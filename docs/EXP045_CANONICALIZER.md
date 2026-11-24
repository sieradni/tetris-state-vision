# EXP-045 — the learned canonicalizer against the deterministic stage at `240`/`1,024`

**Question.** EXP-042 to EXP-044 read the frozen reader at the *deterministic stage's* lattice
(`box_search.detect_box` then `column_consensus.anchor_lattice`), not at the checkpoint's own
prediction. At the measured `240`/`1,024` baseline, is the checkpoint's own learned lattice a better
canonicalizer than that stage, and does either reach `0.862637` on the same fifteen held-out boards?

**Answer: refused, `stage-over-learned`.** The learned lattice reads `0.675567` at the `0.0` crossing;
the stage reads `0.756720` (EXP-044's committed control, reproduced to `1e-9`). Pair delta
**`-0.081153`**, positive on **1 of 15** boards, `-0.187070` to the replacement bar and `-0.192136` to
the claim bar. The pre-registered rule calls the stage the preferred canonicalizer.

## What ran

One read of the frozen checkpoint, no training:

| Condition | Lattice | Read at 0.0 | Meaning |
| --- | --- | --- | --- |
| `stage` (control) | deterministic anchors | `0.756720` | EXP-044's committed read, reproduced exactly |
| `own` (lever) | checkpoint `decode_lattice` | `0.675567` | the learned canonicalizer |
| `oracle` (ceiling) | target lattice granted | `0.797222` | prices perfect geometry, never decides |

Weights `f2c7bbd1…c3f9f8c`, `TetrisStateNet-M3-W48x96x192x256-D240`, `1,024` steps, seed `20261026`,
same `v4b` held-out population. Read `34.942` s; no snapshot written.

## What it settles

1. **The learned lattice is not competitive.** `-0.081153` is four times the programme's `0.020`
   floor, and the learned placement wins on one board out of fifteen. The deterministic stage keeps
   rank; a learned canonicalizer needs its own objective, not the occupancy loss's by-product.
2. **The granted-lattice ceiling fell, and that moves the wall.** The same checkpoint read with the
   target lattice granted reaches only `0.797222` — `0.065415` below the bar — where EXP-029's
   checkpoint reached `0.898894`. Geometry is no longer the largest term at this baseline: the head
   is. This is why the next object is a head card, not another lattice card.
3. **The control was the instrument check.** `source_identity` passed: the stage condition
   reproduced EXP-044 board for board, so the pair joins two reads of the same weights, population
   and pixels.
4. **One prediction clause missed, and it is the informative one.** The oracle was predicted at or
   above `0.86`; it measured `0.797222`. The aggregate records `prediction_held: false` with the
   clause named, rather than re-writing the prediction.

## Admission and gates

`corpus_valid`, `label_integrity`, `population_identity`, `run_complete` and `source_identity` are
green. `stage_sane` is red: the stage's own displacement is `1.695097` cells against the `1.5`
constant EXP-030 declared and EXP-031 refuted as a belief (V-244, still open). That constant was
inherited verbatim by this card; the read is refused on the bar independently of it.

## Superseded attempts, retained as history

- `runs/exp045-read-job.json` (`r1`): died on an eager `DECLARED["own_f1"]` default before the first
  board (V-272).
- `runs/exp045-read-r2-job.json` (`r2`): ran with `--run`/`--source` bound to EXP-030's block, scored
  `runs/exp026-fit`, and was refused by `source_identity` (`0.847703` against `0.756720`); its report
  is preserved as `runs/exp045-read-030-misload.json` (V-273).
- `runs/exp045-read-r3-job.json` (`r3`) is the passing read at `a669309`; `runs/exp045-read.json` is
  its report.
- The first aggregate cited the failed `r1` receipt for the lever arm; the arm now derives its
  citation from the passing `r3` job, and the evidence contract refuses any failed arm receipt
  (V-275).

## Next object

**The occupancy head at the stage lattice, at the `240`/`1,024` baseline.** The oracle bound
(`0.797222`) is the head's ceiling at perfect geometry, so no lattice work can reach `0.862637` from
here. The canonicalizer line is closed at this baseline with the stage in place; a learned lattice
may return only with a dedicated lattice objective and its own card.

Receipts: `runs/exp045-read-r3-job.json`, `runs/exp045-read.json`; control
`runs/exp044-read-d240.json`; aggregate `docs/evidence/exp045-canonicalizer/result.json`;
pre-registration commit `b9cdf3a`.
