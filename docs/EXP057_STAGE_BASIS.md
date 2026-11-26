# EXP-057/058 - the stage lattice's concentrated failure: v0's discarded sub-row floor gap

**Verdict: the mechanism is a one-pixel sub-row floor gap that M55's whole-row `row_correction`
discards, and the strict continuous snap fixes it.** On the declared r8 population the fixed stage
read moves from **`32` locked errors and `24/28` exact to `7` and `25/28`**, and the declared primary
`stage_4_uniform` head moves from **`28` errors, `25/28` exact and `17/28` joint to `8`, `23/28` and
`21/28`**. `training-20261031-v0`, which carried `25` of the `32` fixed errors and `25` of the `28`
head errors at a `0.172`-cell mean displacement, reads **`0` at both** at a y-origin error of
**`0`** and a total displacement of `0.076923` cells (the untouched x is `1` px). No board regresses
from exact in the fixed read. The first candidate - the same inset applied to every kept floor - is
also reported: it corrects v0 but overshoots the three flush-floor `training-20261034` boards and
fails the card's no-regression rule. The fix is `scripts/floor_snap.py`; the frozen
`scripts/column_consensus.py` is not edited.

## What was run

`scripts/stage_basis_audit.py` replays the exact r8 population: the `28` v3 training-mix boards and
the fixed read's `2,986` anchored cells (`35` active, `28` ghost, `309` locked) over the `12` ancestry
groups. Before any number is written, it gates the committed reproduction: replayed labels equal the
sweep's (`28/28`), all `28` true-lattice feature matrices hash to the committed digests, the fixed
read reproduces `309/16/0` and its `4.98282851424392e-07` maximum logit difference, the M55 stage
mean is `0.329292` cells, and the r8 before-numbers are `32` fixed / `24/28` exact and `28` head /
`25/28` exact / `17/28` joint. The fixed read's folds are fitted once on the true-lattice features;
the head is the declared `4`-class uniform softmax refitted leave-one-ancestry-group-out on each
candidate's matrix at each fold. The true basis is an upper bound, not a shipped reader.

Four bases are read on the same cells and folds: the committed M55 stage basis, `floor_snap`
(EXP-057: `floor.bottom >= box.bottom`), `floor_snap_strict` (EXP-058: only `floor.bottom >
box.bottom`), `floor_snap + refined x` (a diagnostic), and the board's true basis.

Receipt `runs/stage-basis-audit-r3-job.json` at clean head
`cc753582470020672474f403dbd2ccd9c5fca5f1`, `git_dirty: false`, `passed`, exit `0`, `20.127` s, peak
`421,228,544` B; report `runs/stage-basis-audit-r3.json`. The r1 (inline rule) and r2 (strict, inline
rule) receipts and reports are retained; r3 is the same registered candidate after the rule was
extracted into `scripts/floor_snap.py`, and reproduces r2's counts.

## The mechanism on `training-20261031-v0`

The board is `clean` / `flat` / `dense` with `layer_cues`, board alpha `235`, locked/active `255`,
ghost `110`, and a `13` px cell - not a thin-ink or appearance regime. Its detected box bottom is
`396`; the consensus floor's ink bottom is `397`; the committed `row_correction` computes
`round((397-396)/13) = 0` rows, so the M55 origin stays at `396`. The board's true lattice origin is
`[132, 398]`. The stage offset is `(+0.076923, +0.153846)` cells - a pure translation of `(+1, +2)`
px - with `u`/`v` components `(1, 0)`/`(0, 1)`, pitch ratio `(1, 1)`, and **zero spread** across all
`200` cells: not an axis flip, orientation change, anisotropic scale or column-sequence drift.

The read is not marginally wrong. The `25` missed locked cells have fixed-read logits from
**`-45.685878` to `-23.470463`** at the stage basis and **`+1.823356` to `+10.418967`** at the true
basis; the snap reproduces the true basis exactly (`floor_snap` and `true` logit ranges are identical
on these cells). The misses are spread over rows `0` (`4`), `2` (`5`), `3` (`3`), `4` (`3`), `5`
(`3`), `6` (`3`) and `8` (`4`), and columns `0` (`6`), `2` (`2`), `4` (`6`), `6` (`4`), `8` (`3`)
and `9` (`4`) - a whole-board shift, not one row or one column. The staging defect is therefore
located: the whole-row floor correction discards a one-pixel sub-row gap, and a two-pixel-high patch
lands on the row above at a `13` px cell.

## The boundary the first candidate found

EXP-057's rule applied the inset whenever the kept floor was at or below the box
(`floor.bottom >= box.bottom`). That is right for v0 (`397 > 396`, target `398`, true `398`) but
wrong for the three `training-20261034` boards: their consensus floor is exactly flush with the box
bottom (`445 == 445`) - the frame's own bottom line, not a mino's inset - and their true origin is
`[106, 444]`, one pixel *above* the box. Adding the inset moved them to `446`, two pixels below true,
and cost one fixed cell each (`0 -> 1`). The r1 read is `10` errors / `22/28` exact (fixed) and `11`
/ `20/28` / `18/28` (head); the three regressions exceed the card's at-most-one exact-board regression (and its prediction of none). (The r1
report's `accepted` predicate also used the total displacement, `0.076923 > 0.05`; the card's
criterion is the y-origin error, which was `0`. The regression failure is decisive either way.)

EXP-058's strict rule excludes the flush case: only a floor strictly below the box gets the
`+1.0` px inset. It applies to v0 and leaves the flush `20261034` boards on their stage origin; the
other strict applications (`20261028`, `20261031-v1/-v2`, `20261037`) keep the fixed read exact. The
rule is one-sided like M55: a floor above the box (a pinned row whose bottom row is empty) is still
rejected - `training-20261030-v0/-v1/-v2` and `20261032-v2` report gaps of `-194` to `-279` px and
are untouched.

## The declared population read

| basis | fixed locked errors (FP/FN) | fixed exact | head locked errors | head exact | head joint |
|---|---|---|---|---|---|
| stage (M55, before) | `32` (`5`/`27`) | `24/28` | `28` | `25/28` | `17/28` |
| `floor_snap` (`>=`, r1) | `10` (`8`/`2`) | `22/28` | `11` | `20/28` | `18/28` |
| `floor_snap_strict` (r2/r3) | **`7` (`5`/`2`)** | **`25/28`** | **`8`** | **`23/28`** | **`21/28`** |
| `floor_snap + refined x` | `10` (`8`/`2`) | `22/28` | `11` | `20/28` | `16/28` |
| true basis | `16` (`16`/`0`) | `19/28` | `11` | `19/28` | `15/28` |

The strict fixed read's `7` errors sit on three boards; the other `25` boards are exact:

| board | cell px | stage origin offset (cells) | floor gap (px) | fixed stage -> strict | head stage -> strict |
|---|---|---|---|---|---|
| `training-20261031-v0` | `13` | `(+0.076923, +0.153846)` | `+1` | `25 -> 0` | `25 -> 0` |
| `training-20261030-v1` | `23` | `(+0.937068, +4.885190)` | `-194` | `2 -> 2` | `2 -> 2` |
| `training-20261030-v2` | `23` | `(+0.018603, +0.063179)` | `-278` | `2 -> 2` | `0 -> 2` |
| `training-20261035-v2` | `23` | `(+1.907372, -0.029976)` | none | `3 -> 3` | `0 -> 1` |
| `training-20261030-v0` | `23` | `(+0.018603, +0.063179)` | `-278` | `0 -> 0` | `0 -> 2` |
| `training-20261032-v2` | - | `(-0.059497, +0.019326)` | `-279` | `0 -> 0` | `1 -> 1` |
| `training-20261034-v0` | `16` | `(-0.0625, +0.0625)` | `0` flush | `0 -> 0` | `0 -> 0` |
| `training-20261034-v1` | `16` | `(0.0, +0.0625)` | `0` flush | `0 -> 0` | `0 -> 0` |
| `training-20261034-v2` | `16` | `(-0.0625, +0.0625)` | `0` flush | `0 -> 0` | `0 -> 0` |

Under the r1 `>=` rule the three `20261034` rows read `0 -> 1` fixed and `0 -> 1` head; under the
strict rule they are unchanged. The `20261030-v0/-v2`, `20261032-v2` and `20261035-v2` head changes
are the fold-refit effect described below.

## The residual and the next object

The strict read's `7` remaining fixed errors are **not** stage-basis errors: `20261030-v1` (`2`),
`20261030-v2` (`2`) and `20261035-v2` (`3`) read the same `2`/`2`/`3` counts at the **true** basis.
These are `23` px, non-integer-cell boards with anisotropic fitted pitch (`20261030-v1` u `0.982247`
/ v `1.012907`; `20261030-v2` u `0.975869` / v `0.994282`; `20261035-v2` u `1.013233` / v `0.998014`,
stage offsets up to `1.907` cells in x and `4.885` in y on `v1`), and the fixed statistic itself
errors on them even with granted geometry. The next admissible object is that `23` px / anisotropic
cell-size and pitch regime, read at the true and stage bases with the same fixed statistic - not
another head, and not a global x correction: the committed refined-x diagnostic leaves the fixed
read at `10` / `22/28` and lowers the head joint from `18` to `16`, so it is not adopted.

The head's `8` also contains a **fold-refit redistribution**, which is why the card's `3`-error
prediction missed. The head refits every leave-one-group-out fold on the candidate matrix; changing
v0's features changes the fold models, so boards whose own features are unchanged can move. At the
strict basis `20261030-v0` and `20261030-v2` each move `0 -> 2` head errors and `20261035-v2` moves
`0 -> 1`, while the fixed read (whose folds are fixed from the true lattice) keeps them exact. The
strict head gains v0 (which becomes exact) but loses these three exact boards, so its exact count is
`23/28`, not the predicted `26/28`; its joint count is `21/28`, above the predicted `18`-`19/28`.
The fixed read has no such redistribution: no board regresses from exact.

The v0 x origin remains `+1` px (`0.076923` cells) high; the y origin is exact. The total
displacement is `0.172005 -> 0.076923`, not the card's `<= 0.05` total (the card's y-origin criterion,
`0.153846 -> 0`, is met). The x residual is one pixel on a `13` px cell and does not change v0's
`0` read, but it is reported rather than repaired.

## Prediction accounting

- EXP-057 predicted v0 `25 -> 0`-`2` fixed: observed `0`. Population fixed `15`-`20` / `21`-`24`
  exact: observed `10` / `22/28` - errors below the band, exact inside it. Head `10`-`16` /
  `22`-`25` / `20`-`24`: observed `11` / `20/28` / `18/28` - errors in band, exact and joint below.
  No board regressions: **missed** (three flush-floor boards). The r1 candidate is not admissible as
  a global fix.
- EXP-058 predicted fixed `7` / `25/28`: observed exactly. Head `3` / `26/28` / `18`-`19/28`: observed
  `8` / `23/28` / `21/28` - errors `5` high, exact `3` low, joint `2` high. The head's miss is the
  fold-refit redistribution on three boards whose fixed read is exact; the fixed prediction and the
  no-regression prediction are exact. v0 y-origin `0.154 -> 0`: observed; total `0.172 -> 0.077`:
  observed `0.076923`. The three `20261034` boards stay exact in the fixed read: observed.

## Scope and limits

This is the fixed `28`-board, `2,986`-cell, `12`-group anchored population, the committed fixed read
and the declared `4`-class uniform head. It is not a complete-state result (anchored cells only, not
the full `5,600`), not a real-image result and not a deployable read. The strict fixed read is
`7/2,986 = 0.234%` per cell, `2.69x` the `0.0871%` requirement; the head is `8/2,986 = 0.268%`,
`3.08x` - the same rate as the granted-lattice `true_3_uniform` head (`8/2,986`, `3.08x`), though the
strict head is exact on `23/28` and joint-exact on `21/28` against the granted head's `22/28` and
`22/28`. The granted-lattice head remains a diagnostic, never a shipped reader. No head, weighting,
capacity or appearance arm is admitted; the fixed statistic remains the teacher and instrument; the
coarse column-height product is not adopted. The `23` px anisotropic boards are the named next
object.

## Receipts and cost

| run | head | status | elapsed s | peak B | report |
|---|---|---|---|---|---|
| r1 (`floor_snap`, inline) | `9ef72dae0016bcb8884fed9cd25f85deed165d69` | passed, exit `0` | `19.697` | `417,902,592` | `runs/stage-basis-audit-r1.json` |
| r2 (strict, inline) | `e9fbd343a7071f54091e3995d2245fef21770af4` | passed, exit `0` | `20.314` | `421,453,824` | `runs/stage-basis-audit-r2.json` |
| r3 (strict, module) | `cc753582470020672474f403dbd2ccd9c5fca5f1` | passed, exit `0` | `20.127` | `421,228,544` | `runs/stage-basis-audit-r3.json` |

All three receipts are `git_dirty: false`, `28` work items, `1,200` MiB ceiling, one thread. The
fix is `scripts/floor_snap.py` (strict rule; `column_consensus.py` frozen, its digest checked against
the M55 scope in the audit). The cards are EXP-057 (r1) and EXP-058 (strict); the r1 miss and the r2/r3 head miss are above.

## Addendum (2026-11-26): EXP-059 measures the 23 px residual and cuts it from 7 to 5

EXP-059 (`runs/regime-audit-r3.json`, receipt `runs/regime-audit-r3-job.json`, clean head
`e94e7ef`, `passed`, exit `0`, `42.039` s, peak `417,775,616` B) reads the four `23` px boards cell
by cell and imports the committed `scripts/regime_threshold.py`. The strict seven are `-v1`
`42/52` locked FNs on the false grid, `-v2` `161/162` active FPs and `20261035-v2` `33/170/190`
empty FPs; the leave-one-board-out threshold (`0.45`/`0.30`/`0.45`) removes `170/190` and leaves
fixed `5` (`3`/`2`) / `25/28`, head `8` / `23/28` / `21/28`, no board regression. The true basis
reads `-v0 2`, `-v1 2`, `-v2 2`, `20261035-v2 3` (nine), all active; this corrects the scope's
"same `2`/`2`/`3` at the true basis" - the true basis fixes the `-v1` FNs and adds the `-v1`
`161/162` active FPs, so only the `-v2` pair coincides with the strict seven. The fixed read is
`5/2,986 = 0.1674%` (`1.92x` the requirement) and the head `8/2,986 = 0.2679%` (`3.08x`); the
residual is the false-grid pair, the two `-v2` active cells and the v35 `33` stage empty. The next
object is a false-grid validity guard and the 23 px x registration, not another head; the
granted-lattice head remains diagnostic.
