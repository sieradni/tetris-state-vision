# EXP-052 - the checkpoint audit: every committed reader, priced against the measured requirement

**Question.** EXP-049 turned the release gate into one number: `95%` exact boards needs `0.000870657`
per-cell error with the corpus's own support invariant, `0.000244949` without it. No read in the
programme had ever been scored in that currency - every standing read reports F1 at a `0.0` crossing
or exact boards against a head bar, and both are blind to the regime the gate lives in, where one
wrong cell kills a board. This audit scores every committed reader once, blind, in the gate's own
units, and states what its errors are shaped like.

**Instrument.** `scripts/exp052_checkpoint_audit.py`, receipt `runs/exp052-audit-job.json`
(`passed`, exit `0`, `362.210` s, peak `533.1` MiB, clean head `31056af`), report
`runs/exp052-audit.json`, card `EXP-052` (replaces EXP-050, V-285). Six committed checkpoint
identities, `15` held-out development boards, blind, at `max_side = 512`, on the checkpoint's own
learned lattice and on the deterministic stage's. No fit, no checkpoint, no label reaching a
threshold. The support decoder is EXP-047's `decode_support`, so the audit's decoder is the one the
crossing was measured with. All seven gates green.

## The table

| reader | per-cell, own lattice | per-cell, stage lattice | F1 @0.0, own / stage | exact boards | price at stage (requirement `0.000871`) |
|---|---|---|---|---|---|
| `incumbent-m2-192-1024` | `0.138667` | `0.063` | `0.656766` / `0.847703` | `0/15` | **`72.4x`** (`159.3x` at its own lattice) |
| `pilot-m3-192-256` | `0.214667` | `0.192667` | `0.628604` / `0.663170` | `0/15` | `221.3x` (`246.6x`) |
| `d240-256` | `0.193333` | `0.171` | `0.646341` / `0.683138` | `0/15` | `196.4x` (`222.1x`) |
| `base-192-1024` | `0.253333` | `0.221` | `0.589189` / `0.631462` | `0/15` | `253.8x` (`291.0x`) |
| `d240-1024` | `0.162` | `0.117667` | `0.675567` / `0.756720` | `0/15` | `135.1x` (`186.1x`) |
| `d240-h64-1024` | `0.217333` | `0.185667` | `0.622248` / `0.667463` | `0/15` | `213.2x` (`249.6x`) |

The reproduction gate is exact, not approximate: `d240-1024` reads `0.675567` at its own lattice and
`0.756720` at the stage's, matching EXP-045's committed numbers to the last digit, and the audit's
`0.063` and `0.117667` are EXP-049's own grid points to the digit. Two independent instruments and
the price list agree on the same boards, which is what licenses pricing anything else against
`0.000871`.

**No checkpoint gets a single exact board out of `15`, at either lattice.** That is the curve's
prediction rather than a surprise: at `6.3%` per-cell error the independence law gives
`(1-0.063)^200 = 2.2e-6` per board.

## Why the incumbent's price is `72x`, not `49x`

`49x` is a **granted-lattice** number (`4.27%`, `runs/exp029-read.json`): the reader is handed the
target lattice, i.e. its geometry error is removed by fiat. The standing reader's blind price is
`0.063` at the deterministic stage's lattice - `72.4x` - and `0.138667` at its own learned lattice,
`159.3x`. Both are worse than `49x`, and neither is a geometry ceiling dressed as a reader price.
From here a per-cell claim names its lattice, or it is not admitted.

## The error structure, which is the audit's real output

The incumbent's `416` errors over `15` boards (`27.7` a board) are **not speckle**:

- `77` 4-connected clusters; `36` isolated single-cell errors; the largest cluster is `43` cells;
- `380` of `416` errors (`91.3%`) touch another error - the errors are *regions*;
- `234` of them sit on cells the reader called occupied;
- **the priced support decoder repairs `0` of `416`.** Every other checkpoint is the same story:
  repairs run `0` to `12` out of `486`-`760` errors (`0.0%`-`1.9%`), and none produces an exact board.

That is the measurement the next card needs. The floor invariant - the strongest constraint the
corpus guarantees - is **blind to the entire error of a real reader at these rates**, because a real
reader's errors are hollows inside the stack, overfills and misplaced boundaries: wrong cells that do
not float. EXP-049's `3.55x` relaxation is what *that* constraint buys on synthetic margins, measured
as an upper bound; a learned validity prior has to beat it by seeing shape, not support. Whether it
can is exactly the `6.2x` question, and it is now a question about the `91.3%` of errors that cluster.

## Limits

- One read per checkpoint, `15` boards, so an exact rate is quantised in `1/15` steps and zero is the
  honest reading at these error levels.
- The support decoder is EXP-047's deterministic descent, not an exhaustive MAP solve, so its repair
  count is a lower bound on what the invariant can reach. At `0/416` the bound is not the issue.
- The six checkpoints are the committed fits; there is no seed spread and no re-fit here.
- Calibration and the fits' own convergence are EXP-053's, not this audit's; the two are read
  together in `docs/EXP053_FIT_HEALTH.md`.

Receipts: `runs/exp052-audit.json`; aggregate `docs/evidence/exp052-checkpoint-audit/result.json`;
replaced instrument EXP-050 (`runs/exp050-audit.json`, `gate_green: false`, V-285).
