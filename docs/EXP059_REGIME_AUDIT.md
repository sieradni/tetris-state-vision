# EXP-059 - the 23 px residual: per-cell audit and the threshold calibration

**Measured 2026-11-26. The proving run is `runs/regime-audit-r3-job.json`: `passed`, exit `0`,
`42.039` s, peak `417,775,616` B, clean head `e94e7ef68a00f713e149ea236d83511025724311`,
`git_dirty: false`, `28` work items, `1,200` MiB ceiling, one thread. The report is
`runs/regime-audit-r3.json`; its provenance carries `scripts/regime_threshold.py` sha256
`582d1382d0510139a6654e7069db2bf2ecdbab165f0d88df0536ace93fc388f8` and
`scripts/regime_audit.py` sha256 `bf99a9ed56b1060835d749246f402f8726c91b0ebc1665cf1e5384884c5700ea`.**

## The question

The strict `floor_snap` fixed read left `7` locked errors (`5` FP / `2` FN) and `25/28` exact on
the four `cell_size 23` boards. The task was to explain the seven from the committed cells, decide
whether they are one registration defect or several, and repair what is correctable within the
pre-registered card. EXP-059 registered the one candidate that can touch true-basis errors - a
leave-one-board-out decision threshold on the 23 px group - with fixed `< 7`, exact `>= 25/28`,
head `<= 8`, joint `>= 21/28` and no board regression as the pass, and fixed `>= 7` or any board
regression as the kill.

## Population and reproduction

The same `28` v3 boards, `2,986` anchored cells, `35` active and `28` ghost cells, `309` locked
cells and `12` ancestry groups. The 23 px group is four boards: `training-20261030-v0` (`180`
cells, `2` locked, `2` active), `-v1` (`180`, `2` locked, `2` active), `-v2` (`180`, `1` locked,
`2` active) and `training-20261035-v2` (`171`, `0` locked, `3` active) - `711` cells and `5` locked
in total. Every r3 gate is green before the report: labels, `28/28` feature hashes, fixed
`309/16/0`, the fixed logit difference `4.98282851424392e-07`, stage mean `0.329292`, fixed stage
`32` (`5`/`27`) / `24/28`, fixed strict `7` (`5`/`2`) / `25/28`, fixed true `16` (`16`/`0`) /
`19/28`, head stage `28` / `25/28` / `17/28`, head strict `8` / `23/28` / `21/28`, head true `11` /
`19/28` / `15/28`.

## The strict seven, cell by cell

`stage` and `strict` logits are identical on all four boards: the strict floor snap is not applied
to any 23 px board (v0/v2/v1 floors are above their box bottoms; `20261035-v2` has no kept
consensus floor). The seven cells are:

| board | cell (col,row) | class | stage logit | strict logit | true logit | strict err | true err | head s/s/t | stage offset (u,v) cells | edge px |
|---|---|---|---|---|---|---|---|---|---|---|
| `training-20261030-v1` | `42` (2,4) | locked | `-10.619449` | `-10.619449` | `+2.918732` | FN | - | `0/0/1` | `(+0.892686, +4.943271)` | `118.29` |
| `training-20261030-v1` | `52` (2,5) | locked | `-10.619449` | `-10.619449` | `+7.369772` | FN | - | `0/0/1` | `(+0.892686, +4.956178)` | `135.71` |
| `training-20261030-v2` | `161` (1,16) | active | `+0.393559` | `+0.393559` | `+0.311084` | FP | FP | `2/1/2` | `(-0.017593, -0.031165)` | `120.81` |
| `training-20261030-v2` | `162` (2,16) | active | `+0.407509` | `+0.407509` | `+0.883272` | FP | FP | `0/1/2` | `(-0.041724, -0.031165)` | `138.23` |
| `training-20261035-v2` | `33` (3,3) | empty | `+9.232493` | `+9.232493` | `-14.764869` | FP | - | `2/1/0` | `(+1.953686, -0.036926)` | `96.30` |
| `training-20261035-v2` | `170` (0,17) | empty | `+0.288640` | `+0.288640` | `-14.764869` | FP | - | `2/2/0` | `(+1.913989, -0.064726)` | `106.73` |
| `training-20261035-v2` | `190` (0,19) | empty | `+0.042836` | `+0.042836` | `-14.764869` | FP | - | `2/2/0` | `(+1.913989, -0.068697)` | `106.73` |

The classes split `2` active and `3` empty FPs plus `2` locked FNs. All seven patches are
unclamped (the `patch_true` and `patch_stage` bounds lie inside the raster); their edge distance is
`96.30`-`138.23` px, so there is no edge/row clamp in the seven. The empty `20261035-v2` patches are
the flat background `(10, 15, 24)` with per-channel standard deviation `0`; the active `-v2`
patches are `(77.78, 110.78, 232.8)` with `0.29`-`1.02`; the locked `-v1` patches are
`(38, 211, 224)` and `(231, 77, 99)` with standard deviation `0`. The cell statistic separates the
ink colours cleanly; these are not thin-ink or stroke-width failures.

The true basis does **not** contain the same seven cells. It reads `v0 2`, `v1 2`, `v2 2`,
`20261035-v2 3` - nine errors, not `2/2/3`. Only the two `-v2` cells (`161`, `162`) are the same
cells in both reads; the two `-v1` FNs are locked cells the true basis classifies correctly, and the
three `20261035-v2` strict FPs are stage-basis empty patches whose true-basis cells are elsewhere.
The nine true-basis FPs are **all active cells**:

| board | cell (col,row) | class | stage logit | strict logit | true logit | strict err | true err | head s/s/t | stage offset (u,v) cells | edge px |
|---|---|---|---|---|---|---|---|---|---|---|
| `training-20261030-v0` | `161` (1,16) | active | `-0.162407` | `-0.162407` | `+0.311084` | - | FP | `2/1/2` | `(-0.017593, -0.019022)` | `120.81` |
| `training-20261030-v0` | `162` (2,16) | active | `-0.147284` | `-0.147284` | `+0.883272` | - | FP | `0/1/2` | `(-0.041724, -0.019022)` | `138.23` |
| `training-20261030-v1` | `161` (1,16) | active | `-8.792206` | `-8.792206` | `+0.311084` | - | FP | `0/0/2` | `(+0.910439, +5.098154)` | `120.81` |
| `training-20261030-v1` | `162` (2,16) | active | `-8.792206` | `-8.792206` | `+0.883272` | - | FP | `0/0/2` | `(+0.892686, +5.098154)` | `138.23` |
| `training-20261035-v2` | `172` (2,17) | active | `-14.764869` | `-14.764869` | `+0.440500` | - | FP | `0/0/2` | `(+1.940454, -0.064726)` | `139.80` |
| `training-20261035-v2` | `182` (2,18) | active | `-14.764869` | `-14.764869` | `+3.981924` | - | FP | `0/0/1` | `(+1.940454, -0.066711)` | `139.80` |
| `training-20261035-v2` | `192` (2,19) | active | `-14.764869` | `-14.764869` | `+1.013546` | - | FP | `0/0/2` | `(+1.940454, -0.068697)` | `139.80` |

The `-v1` true FPs are the same `161/162` active cells as v0 and v2; the `-v1` FNs at `42/52`
are fixed at the true basis, while the true basis adds the `161/162` active FPs. The nine are the
active piece's cells, not the locked cells. The declared 4-class head at the true basis calls
`8` of the `9` active FPs `active` (`head_true = 2`); the one residual is
`training-20261035-v2` target `182` (`head_true = 1`), which is its single true-basis head error
(`head true 0/0/0/1` on the group). The fixed statistic has no active class, so it calls all nine
locked: the fixed true read is `16` / `19/28` and its group share is the nine active cells.

## The candidate and the measured outcome

The committed module `scripts/regime_threshold.py` chooses one threshold per error-bearing board
from a `0.05` grid spanning the 23 px logits, fitting on the *other* three 23 px boards
(leave-one-board-out) and applying it to the held-out board; every other board stays at `0`.

| board | threshold | fit errors (other boards) | target at new | target at `0` | after |
|---|---|---|---|---|---|
| `training-20261030-v1` | `0.45` | `1` | `2` | `2` | `2` |
| `training-20261030-v2` | `0.30` | `3` | `2` | `2` | `2` |
| `training-20261035-v2` | `0.45` | `2` | `1` | `3` | `1` |

The candidate reads **fixed `5` (`3` FP / `2` FN) / `25/28` exact**, against the strict `7`
(`5`/`2`) / `25/28`; the per-board delta is `training-20261035-v2 3 -> 1` (`-2`) and no other board
changes, so `no_regress = true`. The head is unchanged at `8` / `23/28` / `21/28`; the joint is
`21/28`. The pass criteria are met - fixed `< 7`, exact `>= 25/28`, head `<= 8`, joint `>= 21/28`,
no board regression - so the candidate is **accepted**, not killed.

The repaired two cells are `20261035-v2` targets `170` and `190`, both stage-basis empty FPs at
logits `0.288640` and `0.042836`. The remaining five are:

- `20261030-v1` `42/52`, the two locked FNs on the false grid (`stage offset +4.88519` cells in y;
  stage logits `-10.619449`, true `+2.918732`/`+7.369772`). No threshold on the committed logits
  repairs them; the v1 target-local oracle is `2` errors at either `-1.45` or `0.0`, and the true
  basis catches both while adding the `161/162` active FPs.
- `20261030-v2` `161/162`, the two active cells at logits `0.393559`/`0.407509`, above the
  selected `0.30`. The target-local oracle `0.45` would repair both, but the leave-one-board-out
  rule (fit on `-v0`, `-v1`, `20261035-v2`) selects `0.30`; the two remain.
- `20261035-v2` `33`, an empty cell at stage logit `9.232493` and true logit `-14.764869`, sampled
  at the stage x offset `+1.953686` cells. The `0.45` threshold cannot remove it; it is the one
  stage-basis appearance/registration FP left on that board.

## The pre-registered prediction was missed

The card predicted the candidate would be killed, that the thresholds would be `0` or trade one
board for another, and that the fixed read would stay at `7` or lose the v0 exact board. All three
were wrong: the thresholds were `0.45`/`0.30`/`0.45`, the fixed read moved to `5`, exact stayed
`25/28`, and no board regressed. The card's other predictions held: the five strict FPs were not
locked (`2` active + `3` empty); the two FNs were the only two locked cells on `-v1`'s false grid;
the `-v0`/`-v2` pair shares the detected `u/v` and the appearance dictionary (`0` vs `2` strict
errors); the stage pitch anisotropy is not the true board (true `17.420370`/`17.420118` for the
`20261030` three, `16.531250`/`16.516129` for `20261035-v2`); the head stayed `8` / `23/28` /
`21/28`; the head's strict changes remain fold-refit redistribution (the 23 px strict features
equal the stage features; the fixed read is `0/2/2/3` at both bases, while the head moves
`0/2/0/0` -> `2/2/2/1`).

## The competing hypotheses, discriminated by number

- **Pitch/scale.** The true basis is isotropic on the `20261030` three (`17.420370`,
  `17.420118`) and near-isotropic on `20261035-v2` (`16.531250`, `16.516129`); the stage pitch
  ratios are `0.975869`/`0.995018` (v0), `0.982247`/`1.012907` (v1), `0.975869`/`0.994282` (v2)
  and `1.013233`/`0.998014` (v35). The `-v0` and `-v2` pair shares detected `u/v`
  (`17.2`/`17.35`) and appearance, yet reads `0` versus `2` strict errors; the estimator's
  ±1-2% pitch ratio is not the board's scale and does not separate the pair. Pitch alone is
  excluded.
- **Phase/origin.** The v0/v2 stage offset is `(+0.018603, +0.063179)` cells; v1 is
  `(+0.937068, +4.885190)`; v35 is `(+1.907372, -0.029976)`. The v1 y offset is the false grid
  behind the two FNs; the v35 x offset is the registration behind the `33`-cell stage FP; v0/v2
  are near-registered and still split `0` vs `2`. Phase explains the v1 pair and the v35 `33` FP,
  not the v2 active pair.
- **Aperture/stroke.** The true patch extent is `0.3*(|u|+|v|)`, `21`-`22` px on a `17.42`/`16.52`
  px cell; the patch includes the cell edge and neighbour bleed by construction. The empty v35
  patches are flat `(10, 15, 24)` with zero standard deviation, the active `-v2` patches are
  `(77.78, 110.78, 232.8)`, and the locked `-v1` patches are `(38, 211, 224)`/`(231, 77, 99)`.
  There is no thin-ink, stroke-width or edge-clamp signature in the seven; all fourteen error
  patches are unclamped and `96`+ px from the raster edge.
- **Threshold/normalisation.** The candidate removes two of the three v35 stage-basis empty FPs
  and no other cell; the remaining five survive both the selected thresholds and, for the v1 pair,
  every threshold in the target-local grid. The `0.45` all-board oracle is `3` errors / `26/28`
  exact with `no_regress = true`, but it is label-selected on all 28 boards, not the
  leave-one-board-out candidate; the pre-registered candidate is `5` / `25/28`. The threshold is a
  real 2-cell calibration, not a complete repair.
- **Fold refit.** The 23 px strict features are identical to the stage features; the fixed read's
  stage and strict per-board errors are identical (`0/2/2/3`); only the 4-class head changes
  (`0/2/0/0` -> `2/2/2/1`). The seven fixed errors are present at the stage and strict bases and
  are not the head's fold-refit redistribution. The head's grant-lattice behavior is a separate
  phenomenon.
- **Edge/clamp.** All `14` error cells are unclamped; the nearest edge is `96.30` px. The rows and
  columns are interior (`row 3`-`19`, `col 0`-`3`). No edge or row clamp is involved.

## Oracle diagnostics, labelled

The target-local oracles are `-1.45`/`2` (v1), `0.45`/`0` (v2) and `9.25`/`0` (v35). The
23 px group oracle is `0.45` with `3` errors (`v1 2`, `v35 1`) and `2/4` exact; the all-28 oracle
is `0.45` with `3` errors, `26/28` exact and `no_regress = true`. These are label-selected
diagnostics on the same cells, not a deployable read and not the pre-registered candidate; the
candidate's `5` / `25/28` is the leave-one-board-out result.

## The committed module and the receipts

The module is `scripts/regime_threshold.py` (`threshold_grid`, `errors_at`, `select_thresholds`,
`apply_thresholds`, `oracle_threshold`), imported by `scripts/regime_audit.py`; the r3 report's
provenance names the module's sha256. This is an instrument calibration on the fixed read (the
deterministic teacher), not a new head, weighting, capacity or inference path; the fixed statistic
remains the teacher and the granted-lattice head remains diagnostic.

| run | head | status | elapsed s | peak B | role |
|---|---|---|---|---|---|
| `runs/regime-audit-r1-job.json` | `d1d48f5` | failed, exit `1` | `30.272` | `417,447,936` | first attempt; `cell_centre` received a dict stage lattice and raised `AttributeError` |
| `runs/regime-audit-r2-job.json` | `08b4560` | passed, exit `0` | `45.722` | `418,037,760` | passing re-issue; inline candidate |
| `runs/regime-audit-r3-job.json` | `e94e7ef` | passed, exit `0` | `42.039` | `417,775,616` | proving run with the committed module and digest |

All three are `git_dirty: false`, `28` work items, `1,200` MiB, one thread. The r1 failure and the
r2 intermediate are retained; the r3 report is the deciding artifact. The `scripts/regime_threshold.py`
digest in the r3 report is `582d1382...`, identical to the digest re-derived from the committed file.

## Limits and next

The population is four 23 px boards, `711` anchored cells and five locked cells; the exact control
is one board (`-v0`), and the two `20261030` boards share a detected lattice but not a state. The
true basis is the board's own lattice, not a shipped reader. The threshold calibration is a
deterministic instrument; it is the only repair admitted here. The residual five are the false-grid
FN pair, the two active `-v2` cells the leave-one-out threshold leaves, and the one `20261035-v2`
stage-basis empty FP at `9.232493`. The next object is a false-grid validity guard (a deterministic
instrument for the v1 box) and the 23 px x registration; no new head, weighting or capacity arm is
admitted, and the granted-lattice head is not promoted. The fixed read is `5/2,986 = 0.1674%` per
cell (`1.92x` the `0.0871%` release requirement) and the head `8/2,986 = 0.2679%` (`3.08x`); the
exact count is `25/28`. No exactness or complete-state claim moves.
