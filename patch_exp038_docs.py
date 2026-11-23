from pathlib import Path

DOC = """
# EXP-038 - the per-board basis refinement does not transfer

**Verdict: `refined-fails`, margin `0.362814`.** A per-board correction fitted on the training mix
lowers its own training error and then destroys the held-out read: `0.847703 -> 0.504889`, with the
per-cell error rising `0.063 -> 0.185667`. The identity arm reproduced `0.847703` exactly, so the
run is admissible and the failure is the candidate's, not the instrument's.

Aggregate: [docs/evidence/exp038-refine/result.json](evidence/exp038-refine/result.json).
Receipts: `runs/exp038-fit-r3-job.json` (fit at `d8abc29`), `runs/exp038-read-r2-job.json`
(read at `ff2cde5`); `runs/exp038-read-r1-job.json` is the superseded broadcast bug.

## What was fitted, and where

Thirty-six training-mix boards - no held-out board, split or client among them, asserted from the
enumerated rows - and eleven label-free features (the stage basis, the anchor block counts, the image
scale) into a two-output ridge (`lambda = 1.0`, declared on the card) for the correction in cells.
On its own data the rule works: RMSE `3.761328 -> 2.183322` cells. That is the only place it works.

## Why it fell short

The fit learned the *scale* of the training mix's basis error, not a per-board signal. On the fifteen
held-out boards it predicts a mean correction of `3.993308` cells while the measured offsets average
`1.685133` - a `2.369728x` overshoot - and `11` of `15` held-out boards have a true offset under `2`
cells. The shift therefore injects error into boards that the stage had all but right: the four
boards over `2` cells keep most of their offset, six predictions point the right way, and the read
collapses. The correction is not a function of the features a client exposes; that is what EXP-037
measured when it found `61.3%` of the squared error inside a client, and it is now measured again as
a transfer failure rather than a decomposition.

## What this settles

- The per-client term (EXP-037) and the per-board *cross-board regression* (EXP-038) are both refused
  on held-out measurement. Nothing about the stage's basis error is predictable from basis or scale
  features shared across boards.
- The demoted canonicalizer is not resurrected by adding features: its information problem is the
  cross-board fit itself.
- The standing cited read remains `0.847703`; no card may propose another cross-board regression of
  this error without a new decomposition that shows the signal exists at the new feature set.

## The one next hypothesis

**Per-board self-consistency refinement.** Estimate each board's shift from that board's own raster -
a MAP over a fixed `+-1`-cell grid, scored by the reader's occupancy likelihood - with the grid and
steps fixed on the card and validated on the training mix, never on held-out. It is the only shape
the two refusals leave open: per-board information, no cross-client transfer, no new features.
Target: hold the `0.063`-cell read and halve the offset of the four boards over `2` cells.

## Caveats

Synthetic generators only, one checkpoint (`runs/exp026-fit`, `a9fcba2c...`), one raster per board,
one seed. The correction is a declared ridge; its `2,100` s budget was not exceeded (`fit` `~46` s,
`read` `~18` s).
"""

ROOT = Path(__file__).resolve().parent
(ROOT/"docs"/"EXP038_REFINE.md").write_text(DOC.lstrip("\n"), encoding="utf-8")

direction = ROOT/"docs"/"DIRECTION.md"
text = direction.read_text(encoding="utf-8")
assert "Addendum seven" not in text
text = text.rstrip("\n") + """

## Addendum seven - the basis error is not predictable across boards (2026-11-22)

EXP-037 refused the per-client constant; EXP-038 refused its per-board successor, and the two
refusals are the same measurement from two sides. A ridge fitted on the training mix (RMSE
`3.761328 -> 2.183322` in-sample) predicts `3.993308`-cell corrections on held-out boards whose
measured offsets average `1.685133`, a `2.369728x` overshoot that turns `0.847703` into `0.504889`
(margin `0.362814`). Eleven of fifteen held-out boards were under `2` cells to begin with, so a
prediction of the mix's error scale can only damage them.

Where this leaves the search: **no cross-board function of basis, scale or client features may be
proposed again for this error.** EXP-019, EXP-032, EXP-033, EXP-034, the per-client term and now the
per-board regression have all been refused on held-out data, for the same reason - the information
that predicts a board's offset is in that board's pixels, not in its neighbours. The one shape left
is a per-board estimate computed from the board itself: a MAP over a small fixed cell grid scored by
the reader's occupancy likelihood, grid and steps fixed on the card and validated on the mix. If that
fails, the stage basis is at its information limit and the next work is the reader's occupancy head,
not the lattice.
"""
direction.write_text(text, encoding="utf-8")

plan = ROOT/"docs"/"PLAN.md"
text = plan.read_text(encoding="utf-8")
old = ("| 2b | Deterministic profile: classify the next class of reader error | EXP-038 pending: "
       "the next hypothesis is a per-board basis refinement with `4.803253` cells of within-client "
       "spread as its target |")
assert old in text, "PLAN 2b row is not the one EXP-037 left"
new = ("| 2b | Deterministic profile: classify the next class of reader error | EXP-038 refused the "
       "per-board regression (margin `0.362814`); the next hypothesis is a per-board self-consistency "
       "refinement with the `0.063`-cell read as its floor |")
plan.write_text(text.replace(old, new, 1), encoding="utf-8")

bug = ROOT/"docs"/"BUG_LOG.md"
text = bug.read_text(encoding="utf-8")
anchor = "## V-249 - CLOSED on evidence:"
assert anchor in text
entry = """## V-249 - REFUSED on evidence: the per-board basis regression does not transfer (EXP-038)

EXP-037 refused the per-client term and named a per-board basis refinement. EXP-038 fitted it where a
fit belongs - thirty-six training-mix boards, eleven label-free basis/scale features, ridge
`lambda = 1.0` declared on the card - and scored it on the same fifteen held-out boards, checkpoint,
detector, `0.0` crossing and scorer. The identity arm reproduced `0.847703`; the refined arm read
`0.504889` (margin `0.362814`, per-cell error `0.063 -> 0.185667`).

The mechanism is measured, not inferred: the rule predicts a mean `3.993308`-cell correction where
the measured offsets average `1.685133` (`2.369728x` overshoot), and `11` of `15` held-out boards are
under `2` cells, so the shift injects error into boards the stage had nearly right. In-sample the same
rule improves its fit (`3.761328 -> 2.183322` cells), which is exactly the trap: the mix's error scale
is not the held-out boards' error.

V-249 stays CLOSED. No cross-board function of basis, scale or client features may be proposed for
this error again without a decomposition that shows the signal at the new features. The next
hypothesis is named in the aggregate and in DIRECTION addendum seven: a per-board self-consistency
refinement - a MAP over a fixed `+-1`-cell grid scored by the reader's occupancy likelihood, grid and
steps fixed on the card and validated on the mix. Aggregate:
`docs/evidence/exp038-refine/result.json`; receipts `runs/exp038-fit-r3-job.json`,
`runs/exp038-read-r2-job.json`.

"""
bug.write_text(text.replace(anchor, entry + anchor, 1), encoding="utf-8")

state = ROOT/"docs"/"CONTINUATION_STATE.md"
text = state.read_text(encoding="utf-8")
assert text.startswith("# Contributor handoff - 2026-11-21\n")
section = """## EXP-038: the per-board basis refinement does not transfer (2026-11-22)

**State at this checkpoint:** the hypothesis EXP-037 named has been applied and scored, and it is
refused. A per-board correction fitted on the training mix lowers its own training error and then
destroys the held-out read (`0.847703 -> 0.504889`, margin `0.362814`). Narrative:
[docs/EXP038_REFINE.md](EXP038_REFINE.md); aggregate
[docs/evidence/exp038-refine/result.json](evidence/exp038-refine/result.json).

- **What was run.** `--fit` over the `36` training-mix boards (`runs/exp038-fit-r3-job.json`, clean
  head `d8abc29`), then two arms over the `15` held-out boards at the standing checkpoint, detector
  and `0.0` crossing (`runs/exp038-read-r2-job.json`, clean head `ff2cde5`, `17.954` s).
- **What it read.** Identity `0.847703` (`identity` gate green), refined `0.504889`; per-cell error
  `0.063 -> 0.185667`. In-sample the ridge cut correction RMSE `3.761328 -> 2.183322` cells.
- **Why it failed, measured.** Predicted mean correction `3.993308` cells against a `1.685133`-cell
  measured mean (`2.369728x` overshoot); `11` of `15` held-out boards already sat under `2` cells. The
  rule learned the mix's error scale, and applying it to boards with almost no error is what doomed
  the read.
- **Where the search stands.** Both the per-client constant (EXP-037) and the per-board regression
  (EXP-038) are refused on held-out measurement. The cited best is unchanged at `0.847703`. The one
  next hypothesis is a per-board self-consistency refinement - a MAP over a fixed `+-1`-cell grid
  scored by the reader's occupancy likelihood, grid fixed on the card, validated on the mix.
- **Operational note.** V-256 records the fit's missing `client` field, the `(11,2)`-against-`(11,)`
  broadcast that dropped all fifteen boards, and both repairs.

"""
state.write_text(text[:len("# Contributor handoff - 2026-11-21\n")] + "\n" + section.lstrip("\n")
                 + "\n" + text[len("# Contributor handoff - 2026-11-21\n"):], encoding="utf-8")
print("documents written")
