# M48 - the committed read-out at the predicted lattice: statistics or geometry?

Status: **predeclared before any scoring run.** The read-out and its provenance, the substitution its missing
coefficients force, the two samplings, the protocol, the branch thresholds and the falsifier are below. The measured
section is added after the run and is not part of the declaration.

## The question this arm answers

M47 removed every latent path from the occupancy decision and lost `0.239131` F1 at `0.0` and `0.094155` AUC, while
the campaign's committed per-cell read-out scores `0.974763` F1 at `0.0` and `0.999195` AUC on the **same** `2,986`
cells from the **same** thirty statistics. Both cannot be about the numbers alone. The difference between them is
where those numbers are sampled: the committed read-out was granted the **target lattice** (the committed board
geometry), while the model's read samples at the lattice it **predicts**.

This arm measures that difference directly, with no training and no parameter fitted on its own inputs.

## The read-out, imported and its provenance

- **Artifact**: `runs/m3-occpix-ceiling-r1-r2/result.json`, produced by `scripts/probe_pixel_ceiling.py` joining the
  committed sweep `m3-occstack-lever-r2-sweep-r1` at weights `c0b5b783fc11…`, declared in
  `docs/M3_OCCUPANCY_PIXEL_CEILING.md`.
- **Definition**: per cell, thirty statistics - a 3x3 interior block mean per channel (27) plus the per-channel
  interior standard deviation (3), sampled over `+/-0.3` cell units - read by a **logistic regression with ridge
  `1.0`**, leave-one-ancestry-group-out, standardised by the training folds, clipped to `+/-8` and iterated `40`
  times (`scripts/pixel_ceiling.py::logistic_fit`).
- **Committed numbers on the `2,986` fixed cells**: F1 at `0.0` `0.974763`, AUC `0.999195`, best swept `0.987179`.

**The substitution this arm must declare.** The committed artifact ships per-board **out-of-fold logits**, not
coefficients, so the read-out cannot be applied to another sampling by loading a matrix. The faithful derivation is
therefore: run the read-out's **own committed estimator** (`scripts/pixel_ceiling.py`, unchanged constants) on the
**committed features, labels and folds**, keep the fitted per-fold transform, and **accept the reconstruction only if
it reproduces the committed logits to `1e-6` on all twenty-eight nonempty boards**; only then transform the
predicted-lattice features with those same folds. No parameter is fitted on this arm's inputs, no threshold is fitted
(this arm scores at the fixed `0.0` and also reports the sweep the committed read-out was reported with), and the
features the read-out is fitted on are the committed target-lattice ones.

The provenance is pinned twice, and both pins are checked *before* any predicted-lattice number exists:

1. **features**: the target-lattice statistics recomputed here have the committed artifact's own `features_sha256`
   per board (verified for the two profiled boards at admission, and for all twenty-eight in the run);
2. **read-out**: the reconstructed folds reproduce the committed `pixel_logits` to `1e-6`.

## The two samplings, and what changes

Exactly one thing changes between the two reads: the lattice the same `cell_features` function reads.

- **Target lattice** (the committed read): `case.frame.state.board.lattice.transformed(scale_x, scale_y)` - the
  committed board geometry in the prepared raster's pixel units.
- **Predicted lattice** (this arm): the committed winner checkpoint's own final-stage `lattice` output, converted to
  image pixels by the model's own convention (origin top-left, columns rightward, rows upward, multiplied by the
  capture's width and height) - no training, no label, no annotation.

Everything else is held fixed: the same twenty-eight nonempty deciding boards, the same `200` cells per board, the
same labels, the same ancestry-group folds, the same `2,986`-cell fixed population, the same evaluator, and the fixed
`0.0` crossing.

## Protocol, isolation and falsifier

- **No training**, no weight change (the script asserts the model's tensors are unchanged after the forwards), no new
  learned parameter, no threshold fitting. The model is used read-only for its geometry.
- **Single seed inherited**: none is drawn; the committed folds, labels and weights are the control's own.
- **Non-inertness**: perturbing the statistics changes the read-out's logits (test); the read-out applied to its own
  target features reproduces the committed logits exactly (test), and applied to shifted features it does not
  (anti-shortcut test).
- **Falsifier, from already-committed numbers**: the committed ceiling read-out on these cells (`0.974763` F1 at
  `0.0`, `0.999195` AUC, best `0.987179`), the winner control (`0.372881` F1 at `0.0`, `0.954529` AUC, precision
  `0.230430`), and the absence of any committed seed-spread replicate for the winner - so deltas above `0.02` AUC are
  treated as resolvable and nothing smaller is claimed.

**Branch selection, fixed now, by F1 at `0.0` on the predicted lattice:**

| predicted-lattice F1 at `0.0` | branch | reading |
|---|---|---|
| `>= 0.70` (the campaign's per-cell gate) | **`readout-binds`** | the thirty statistics order the cells even where the model thinks they are; the head's **training** is the binding constraint, and the successor is head-only training from the committed initialisation |
| `>= 0.382881` and `< 0.70` | **`geometry-costs`** | placement takes a measurable share of the ceiling but does not remove the evidence; the successor must address both |
| `< 0.382881` (not better than the control) | **`geometry-binds`** | at the predicted lattice the evidence no longer separates; **sampling geometry** is the binding constraint, and the successor is a registration-first arm |

Also reported, whatever the branch: AUC, best swept F1 with its threshold, the complete TP/FN/FP/TN table, precision
and recall at `0.0`, the row-wise false-positive profile for rows 10-19 and 0-9 reconciled to the control's own
counts, and the per-family margin distributions of both samplings so that a degradation is attributed either to
ordering (AUC) or to threshold placement, and never asserted.

**Prediction, declared before the run**: the read-out is a fixed linear function of thirty statistics and the
predicted lattice is a few tensor-widths' displacement from the target lattice, so the evidence should survive with a
cost: predicted-lattice F1 at `0.0` `0.80-0.96`, AUC `0.97-0.999`. The predicted branch is **`readout-binds`**.

## Pre-committed reading of every branch

- **`readout-binds`** - the statistics are not the constraint, so the campaign's next arm trains the head alone from
  the committed initialisation with the trunk frozen, and its falsifier is a return to `>= 0.382881` F1 at `0.0`
  without losing `0.02` AUC.
- **`geometry-costs`** - the next arm is a client-side decision: head-only training **and** registration must both be
  budgeted, and the cheaper of the two is measured first.
- **`geometry-binds`** - the next arm samples the decision's statistics at a support-derived lattice (registration
  first); its falsifier is an AUC that stays under `0.93`.
- **A failed provenance pin** (features digest mismatch or logit reconstruction above `1e-6`) is not an arm reading:
  it is recorded as the measurement's finding, the closest faithful derivation is reported, and no predicted-lattice
  number is published.

No branch is re-run for a better number.

## Measured

`docs/evidence/m48-geometry-read-r2/scope.json` and its `diagnosis.json`: the committed read-out applied to the same
thirty statistics at two samplings on the same `2,986` cells, one execution, no training. (The `-r1` name was
refused by the runner after an earlier attempt consumed its receipt; every attempt is preserved.)

| read | F1 at `0.0` | AUC | best swept |
|---|---|---|---|
| committed read-out at the **target** lattice (reconstruction) | `0.974763` | `0.999195` | `0.987179` |
| committed read-out at the **predicted** lattice (this arm) | **`0.037152`** | **`0.442341`** | `0.037152` (at `-6.00`, the grid's edge) |
| winner control (its own learned head) | `0.372881` | `0.954529` | `0.689775` |

**Verdict: `geometry-binds`, decisively.** The reconstruction reproduces the committed artifact exactly - same F1 at
`0.0` (`0.974763`), same AUC (`0.999195`) - so the read-out is the committed one; moved to the lattice the model
predicts, the *same* read-out loses `0.937611` F1 at `0.0` and `0.556854` AUC, and its ordering falls **below
chance**.

### Provenance pins (checked before any predicted-lattice number existed)

- **Features**: every one of the twenty-eight nonempty boards' target-lattice statistics reproduce the committed
  artifact's own `features_sha256` (asserted in the run; the profile pinned two of them at admission).
- **Read-out**: the reconstructed per-fold transform reproduces the committed `pixel_logits` with a maximum absolute
  difference of `4.98282851424392e-07`, i.e. inside the declared `1e-6`.
- **Substitution declared**: the committed artifact ships out-of-fold logits, not coefficients; the read-out was
  therefore re-executed from its own committed estimator on the committed features, labels and folds, and accepted
  only because it reproduces those logits. No parameter was fitted on this arm's inputs; the model's tensors are
  asserted unchanged after the forwards.

### Complete contingency table at the fixed `0.0` crossing

| at `0.0` | target lattice | predicted lattice |
|---|---|---|
| true positives | `309` | `6` |
| false negatives | `0` | `303` |
| false positives | `16` | `8` |
| true negatives | `2,661` | `2,669` |
| precision | `0.950769` | `0.428571` |
| recall | `1.000000` | `0.019417` |

The predicted lattice does not over-fire - it under-fires catastrophically: `303` of `309` occupied cells are called
empty, and its best swept F1 (`0.037152`) sits at the sweep grid's own lower boundary (`-6.00`), so no threshold
recovers it.

### The late-count profile, reconciled to the control

| row band | control (its own head) | predicted-lattice read-out |
|---|---|---|
| rows 0-9 false positives | `400` | `8` |
| rows 10-19 false positives | `140` | `0` |
| total false positives | `698` | `8` |

Per row: `1` at row 0, `4` at row 2, `3` at row 6, and zero everywhere else. **This is not an improvement in the
late mass** - the arm barely predicts positive at all, so its false-positive count is small for the same reason its
recall is `0.019`: comparing it to the control's `140` as if it were a like-for-like late-row reading would be wrong,
and the reconciliation is stated here so it cannot be read that way.

### Decomposing the degradation: ordering, and a distribution shift

- **Margin scale**: at the predicted lattice the read's logits collapse away from the fitted scale - false negatives
  sit at median `-50.568729` and true negatives at `-18.937260`, while the `6` true positives sit at `+2.820802` and
  the `8` false positives at `+2.168406`. The target-lattice read produces margins of order `+/-1`.
- **Ordering**: AUC `0.442341` is *below* chance, so the loss is not a threshold sitting in the wrong place - a shift
  of the boundary cannot change AUC at all. The same 30 statistics, sampled where the model thinks the cells are,
  anti-correlate with the anchored labels under this read-out.
- **Geometry, measured on the same boards** (`docs/evidence/m48-lattice-displacement/scope.json`, read-only): the
  committed model's final-stage lattice sits a **mean `2.479843` cells** from the target lattice (median
  `2.048453`, p90 `5.050841`), overwhelmingly vertical - mean `-1.116965` cells along the board's row axis and
  `-0.129167` along its column axis. The thirty statistics drift from their target-lattice distribution by a mean
  `0.764765` standard deviations, with `3` of the `30` features beyond `3` standard deviations.
- **Concentration**: the disagreement is not localised in rows or columns - the arm's handful of positives are spread
  over rows 0, 2 and 6 of the low band, and the discussion above shows the loss is a whole-population shift, not a
  band.

So the degradation is both distributional (a two-cell displacement moves the patch statistics off the fitted scale)
and ordinal (the ordering inverts), and the displacement is the measured cause: a per-cell colour read with a
`+/-0.3`-cell footprint cannot survive a two-cell registration error.

## Statistics or geometry? The measured answer

**Geometry.** The same estimator on the same thirty statistics scores `0.974763` F1 at `0.0` / `0.999195` AUC where
the cells actually are, and `0.037152` / `0.442341` where the committed model believes they are, with a measured mean
displacement of `2.479843` cells. The ceiling is a property of **where the numbers are sampled**, not of the numbers
alone, and the campaign's learned read has been fighting that displacement at every arm: M47's pixel-sole head,
trained *at* the displaced lattice, reached `0.860374` AUC - far above this fixed read-out's `0.442341` but far below
the winner's `0.954529`.

## Re-ranked successors

| rank | next arm | headroom | cost | falsifier |
|---|---|---|---|---|
| 1 | **registration-first**: the decision's statistics sampled at a support- or anchor-derived lattice instead of the predicted one, with the committed read-out and the head unchanged | the measured displacement (`2.479843` cells mean) is the largest single defect this campaign has quantified, and the same read-out worth `0.974763` F1 at `0.0` lives on the other side of it | one read-only registration pass plus one `64`-step run, no new parameters | AUC stays under `0.93` at the registered lattice - sampling geometry is then not the binding term either and the campaign's read is at its structural limit |
| 2 | **head-only training from the committed initialisation**, measured *at the registered geometry* (rank 1's outcome, not a substitute for it) | high once the geometry is fixed: the head's training is then the only remaining term | one `64`-step run, no new parameters | F1 at `0.0` `< 0.382881` or AUC `< 0.954529` at registered geometry: training is not the residual term |
| 3 | **seed-spread replicate of the winner** (measurement) | bounds every future delta | three `64`-step runs | spread in AUC `> 0.02` |
| R | **retired**: every additive raster term (M44-M46), the pixel-sole routing (M47), M42/M43/M16 decision-side levels, M14/M31 levels, M9-M13 objective terms, M15/M17, M34-M41 geometry variants | closed by measurement | - | not offered |

**Named next arm: registration-first.** This measurement makes it the only step whose falsifier is still open, and
its own number (`2.479843` cells of measured displacement) is the reason.

## Receipts

`runs/m48-geometry-read-profile{,-job.json}`, `runs/m48-geometry-read-r1-job.json` (the refused attempt preserved by
V-181), `runs/m48-geometry-read-r2{,-job.json}`, `docs/evidence/m48-geometry-read-r2/{scope,diagnosis}.json`,
`runs/m48-lattice-displacement-profile{,-job.json}`, `runs/m48-lattice-displacement{,-job.json}`,
`docs/evidence/m48-lattice-displacement/scope.json`.

## Addendum (2026-11-26): the sixteen false positives are the active piece

The measured section's `16` false positives at the target lattice were never decomposed. A
read-only join (`scripts/m48_fp_layers.py`, `runs/m48-fp-layers-r8.json`, receipt
`runs/m48-fp-layers-r8-job.json` at clean head `7bfcd1c`) replays this arm's own recipes through the committed sweep's
frozen code, verifies the replayed locked labels against the committed ones, reproduces the
committed `309/16/0` operating point exactly, and classifies every false positive against the
state's `(column,row)` active and ghost cells. The result:

- all `16` are **active-only** (`ghost_only 0`, `neither 0`); `35` active and `28` ghost cells are
  in the scored population, so `16` of `35` active cells and `0` of `28` ghost cells are misread;
- with the active footprint accounted for, the locked read has `0` errors on the `2,986` cells and
  `28/28` scored boards exact; raw, `19/28`.

The `0.54%` figure is therefore a layer-separation artefact of a read with no component model, not
a pixel information ceiling. This addendum does not edit the measured section or its scope; the
correction and its consequences are in EXACTNESS_ARITHMETIC section 6 and DIRECTION addendum twelve.
The scored subset is the committed anchored population (`2,986` of `5,600` cells), and the component
oracle is an upper bound, not a model.

## Addendum (2026-11-26): the joint head at the stage lattice does not replace the fixed read

The previous addendum measured that the sixteen false positives are the active piece. The next object
was a single learned joint active/locked head at the stage lattice; it is now measured
(`runs/joint-layer-read-r6.json`, receipt `runs/joint-layer-read-r6-job.json` at clean head
`f74be42`, `git_dirty: false`, `passed`, exit `0`, `15.617` s, peak `410,755,072` B). The head is one
linear `30 -> 3` softmax over empty/locked/active, fitted leave-one-ancestry-group-out on the same
`28` boards and `2,986` anchored cells, with the fixed read's `309/16/0` replay gate and the
committed `28/28` feature hashes intact.

- Head at the stage lattice: `25` locked errors (`2` FP, `23` FN), active precision `0.247`
  (`22/89`), active recall `0.629` (`22/35`), `23/28` locked-exact, `15/28` joint-exact.
- Fixed read at the true lattice (this arm's number): `16` errors, `19/28` exact, `28/28` with the
  component oracle.
- Fixed read at the stage lattice (same folds, no refit): `32` errors, `24/28` exact.

The head beats the raw exact-board count (`23/28` vs `19/28`) and beats the same-lattice fixed
control on cell errors (`25` vs `32`), but it **loses** the specified `16`-error baseline and does not
reach the `28/28` oracle. Seven of its `23` locked false negatives are active calls on truly locked
cells (the forbidden outcome in effect), and its `60` false active cells on empty are broad rather
than local (`57/60` at Chebyshev distance `3` or more). This addendum does not edit the measured
section or its scope; the consequences are in EXACTNESS_ARITHMETIC section 7, DIRECTION addendum
thirteen and V-291. The lattice line is not closed, and the fixed statistic remains the teacher and
instrument, never the shipped reader.

## Addendum (2026-11-26): the joint head beats the fixed read at the true lattice and loses at the stage lattice

The previous addendum measured the stage-lattice joint head at `25` locked errors and concluded it
does not replace the fixed read. The eight-arm attribution grid (`runs/joint-layer-read-r8.json`,
receipt `runs/joint-layer-read-r8-job.json` at clean head `174104f`, `git_dirty: false`, `passed`,
exit `0`, `49.103` s, peak `411,205,632` B; EXP-056) refines that conclusion in both directions.

- At the fixed population's own true-lattice pairing, the same `30 -> 3` uniform head reads `8`
  locked errors, `22/28` locked-exact and `22/28` joint-exact, active precision `0.966` / recall
  `0.800`; the fixed read at the same lattice reads `16` and `19/28`. It is a diagnostic with
  granted geometry, not a shipped reader.
- At the stage lattice the four stage arms read `25`, `28`, `31` and `32` locked errors; the fixed
  stage control reads `32`. The stage cost belongs to the sampled basis: the same head moves `8 -> 31`
  between the true and stage lattices, and the fixed read moves `16 -> 32`.
- The r6 false positives decompose `45` plain empty / `15` ghost / `7` locked, so the ghost layer is a
  `22.4%` minority of the loss; a ghost-aware 4-class head is worse on locked errors (`28` vs `25`) and
  calls `188` empty cells ghost at the stage lattice.
- The stage errors concentrate on `training-20261031-v0` (`25` of `32` fixed, `25` of `28` primary,
  mean displacement `0.172` cells, committed cell spacing `12.8` px, `wall_support 0.0`), so the next instrument is
  a per-board basis audit, not another head.

This addendum does not edit the measured section or its scope; the consequences are in
EXACTNESS_ARITHMETIC section 8, DIRECTION addendum fourteen and V-292. The fixed statistic remains the
teacher and instrument; the lattice line is not closed.

## Addendum (2026-11-26): the M55 whole-row floor correction's sub-row loss, and the strict snap

The per-board audit EXP-057/058 (`runs/stage-basis-audit-r3.json`, receipt
`runs/stage-basis-audit-r3-job.json`, clean head `cc75358`, `passed`, exit `0`, `20.127` s, peak
`421,228,544` B) measures the stage basis on the r8 error boards and corrects it. The M55
`column_consensus.row_correction` rounds the consensus-floor offset to whole rows. On
`training-20261031-v0` the detected box bottom is `396`, the floor ink bottom is `397` and the true
origin is `[132, 398]`; the gap rounds to `0`, the origin stays `396`, and the sampled patch is `2`
px high. The offset is a pure translation `(+0.076923, +0.153846)` cells at `u`/`v` components
`(1,0)`/`(0,1)`, zero spread over `200` cells; the `25` missed locked logits are `-45.685878` to
`-23.470463` at the stage basis and `+1.823356` to `+10.418967` at the true/snapped basis. The board
is `clean/flat/dense` with `layer_cues`, `13` px, so the thin-ink explanation is excluded.

The boundary is measured too: the first candidate (`floor.bottom >= box.bottom`) corrects v0 but
overshoots the three `training-20261034` boards, whose floors are flush with their boxes (`445 ==
445`, the frame's line) and whose true origin is one pixel above the box, costing one fixed cell
each. The strict rule (`floor.bottom > box.bottom`) leaves them alone. It reads **`7` fixed errors /
`25/28` exact and head `8` / `23/28` / `21/28`**, against the stage `32` / `24/28` and `28` / `25/28`
/ `17/28`; v0 is `0` fixed and `0` head at y-origin `0` (total displacement `0.076923`, the `1` px x
remains); no fixed board regresses. The strict read's `7` sit on `20261030-v1` `2`, `-v2` `2` and
`20261035-v2` `3`, all `23` px anisotropic boards with the same `2`/`2`/`3` at the true basis; the
head's `8` also carries a fold-refit redistribution (`20261030-v0`/`-v2` `0 -> 2`, `20261035-v2` `0
-> 1`), so its exact count is `23/28`. The fix is `scripts/floor_snap.py`; the frozen estimator is
untouched. This does not edit the measured section or its scope; the consequences are in
EXACTNESS_ARITHMETIC section 9, DIRECTION addendum fifteen and V-293. The granted-lattice head
remains diagnostic; the fixed statistic remains the teacher and instrument; no exactness or
complete-state claim moves.

## Addendum (2026-11-26): the 23 px group's per-cell audit and the threshold calibration

EXP-059 (`runs/regime-audit-r3.json`, receipt `runs/regime-audit-r3-job.json`, clean head
`e94e7ef`, `passed`, exit `0`, `42.039` s, peak `417,775,616` B; module
`scripts/regime_threshold.py`) measures the four `23` px boards and names the residual. The true
pitch is isotropic on the `20261030` three (`17.420370`/`17.420118`) and near-isotropic on
`20261035-v2` (`16.531250`/`16.516129`); the detected `u/v` are `17.2`/`17.35` for `-v0`/`-v2`,
`17.8` for `-v1` and `16.6` for `20261035-v2`. The stage offset is `(+0.018603, +0.063179)` cells
on `-v0`/`-v2`, `(+0.937068, +4.885190)` on `-v1` and `(+1.907372, -0.029976)` on
`20261035-v2`; the 23 px strict features equal the stage features because the strict snap is not
applied to any of the four.

The strict seven are `-v1` `42/52` locked FNs (false grid; stage `-10.619449`, true
`+2.918732`/`+7.369772`), `-v2` `161/162` active FPs (`+0.393559`/`+0.407509`) and
`20261035-v2` `33/170/190` empty FPs (`+9.232493`/`+0.288640`/`+0.042836`). The leave-one-board-out
threshold (`0.45`/`0.30`/`0.45`) removes `170/190`, leaving fixed `5` (`3`/`2`) / `25/28`; the head
is `8` / `23/28` / `21/28`; no board regresses. The true basis reads `-v0 2`, `-v1 2`, `-v2 2`,
`20261035-v2 3` (nine), all active cells; only the `-v2` pair coincides with the strict seven.
This corrects the earlier "same `2`/`2`/`3`" phrasing: the true basis fixes the `-v1` FNs and adds
the `-v1` `161/162` active FPs. The `-v0`/`-v2` pair shares detected `u/v` and appearance but reads
`0` vs `2`; the fourteen error patches are unclamped and `96`+ px from the edge; the head's strict
changes (`0/2/0/0 -> 2/2/2/1`) are fold-refit redistribution. The remaining five are the false-grid
pair, the two `-v2` active cells and the v35 `33` stage empty. The next object is a false-grid
validity guard and the 23 px x registration, not another head; the fixed read is `1.92x` and the
head `3.08x` the release gate; no exactness or complete-state claim moves.

**Addendum (EXP-060 / r4).** The 23 px fixed read is `3` (`1` FP / `2` FN) /
`26/28` after the far tie-break (`1.5` on all three targets), with head `8` /
`23/28` / `21/28` and joint `21/28` unchanged and no board regressing. The two
remaining geometry objects are a measured kill: `-v1`'s true frame scores
`1.375646` against its `1.297856` winner and `20261035-v2`'s `1.393477` against
`1.388407`, relative margins `-0.059937` and `-0.003652`, but neither frame is a
detector candidate; `21/28` boards are near-ties and `5` flip while
`correctable_boards` is empty. The `x` phase is `+1.907372` with the edge-phase
reason and `columns: 0`. Detected spacing stays within `0.2` px of true and the
`-v0`/`-v2` pair shares the ink yet reads `walls`, so pitch, aperture/stroke, ink,
fold refit and clamp stay excluded; the implicated assumption is the generator's
frame-origin coverage.

**Addendum (EXP-061 / EXP-062).** The withheld frame is confirmed as the cause of the
`20261030-v1` pair and refused as a repair. At the granted basis the pair clears
(`2 -> 0`, best possible on that board), but `20261030-v0` shares the lattice and the
`161/162` active cells and pays `0 -> 2`, with `+1` on `20261026-v2` and
`20261034-v1`: fixed `3 -> 5` / `24/28`, no regression false. The full 49-frame origin
grid reads `73` / `16/28` (`72` at the r4 thresholds), with `8/21` argmaxes on the grid
edge. The objective is additive and higher-wins but not label-aligned, so the next
object is a per-cell or per-region criterion for the granted frame, admissible only as
a teacher or declared head. `near_tie` is corrected to `|relative| <= 0.10`.

**Addendum (EXP-063 / EXP-064).** Per-cell admission is measured and refused. At the
granted frame a cell whose strict patch is paper and whose granted patch carries ink
reads `-v1` `42/52` correctly (`-v1 2 -> 0`), and the fixed total reaches `2`; the same
evidence admits `20261035-v2`'s `172/182/192`, which are active cells at that board's
true frame, so the board moves `1 -> 2` and the rule is refused. Both classes present
`strict_ink 0.0` and overlapping granted ink, so the locked-versus-active distinction
is not in the patch. Pitch/scale, aperture/stroke and ink appearance stay excluded by
the same numbers; fold and clamp are untouched (`-v2` group `0`, the regression is an
interior cell).
