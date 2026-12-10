# Contributor handoff - current state

Status: **2026-12-09**, at the commit that carries this page. This page is the entry point: the state, the gate,
the latest three checkpoints and what comes next. Every earlier checkpoint, unchanged, is in
[CHECKPOINT_LOG.md](CHECKPOINT_LOG.md).

**The two label-free terms carry the same information, so the labels-free line closes (EXP-153).** EXP-138's
contiguous-column constraint applied to EXP-147's selector map - the label-free arm EXP-149 adopted - reads
`0.545244`/`0.544633`/`0.550816` pooled at the shipping frame on the same `120` held-out boards, `+0.018586`/
`+0.021538`/`+0.019751` over the selector's own `0.526658`/`0.523095`/`0.531066`: the `0.020` floor is cleared in
one seed of three, so the attribution is `same-information` and EXP-138's `+0.048752` on the head's logits is not a
second signal once orientation is recovered. The client hold is met in every seed (`fourtris`
`0.648730`/`0.630604`/`0.670186`, `blueprint` `0.662526`/`0.662526`/`0.664583`, `fourwide`
`0.434165`/`0.441029`/`0.444444`), every gate reproduces, and the arm ships nothing: the standing deployable read
stays the truth refit's `0.540030`. With the partition (EXP-146/150), the read (EXP-151) and the direction
(EXP-152: stationary, `0.034873` -> `0.034873`, `steps_used: 0`) already excluded, every label-free route in the
record is now measured and closed.

## What the programme is now

**The synthetic line is closed and the released read is scored (2026-12-09).** The fork addendum seventy-nine
left is taken on the readable read: the per-client column-`4` refit is not funded, because EXP-037/038's rule fits
it on the client it decides and that is not a held-out-client claim (DIRECTION addendum eighty-one). EXP-154 scored
the tool's own document on the `120` held-out boards at each artifact's own frame, refusals counted as failures:
the packaged read reproduces the instrument's `0.455638` **to the last digit** (`0.4556379977009091`), both
artifacts read `0` exact boards of `120`, and neither settles a queue slot or a hold (`0` of `480`, `0` settled),
so `all_three` exact is `0`. No bar, threshold or gate moved.

**`fourwide`'s exact-frame zero is a fit limit, and the fit's direction is inverted (EXP-145).** The frozen
trunk's `64` dimensions do carry that client's occupancy at the granted placement: the published head's logit
AUROC there is `0.5797` (bar `0.520`, per-board median `0.598`, reproducing EXP-136) and the
class-conditional separation is `1.124` SD against `1.629`/`1.710` for the two clients the map reads at
`0.90`/`0.87`. A linear map fitted on `fourwide`'s **own** exact-placement rows and decided board-by-board
reads `0.955133` pooled and `0.964071` at the board median - the same instrument reads `0.9402` and `0.9711`
for those two clients - so the information is there and richly so. What fails is the cross-client fit: its
logit is **anti-ranked** for `fourwide` at that placement (AUROC `0.186050`/`0.175564`/`0.173580`, against `0.9956`-`0.9963`), so it
sees the classes and points the boundary the wrong way, and every cell lands under `logit > 0`. No deployable
fit-side repair exists: a margin-restricted fit recovers `0.183234`/`0.276779`/`0.212177` of that client's
exact-frame F1 and pays `0.120830`/`0.067434`/`0.099194` of shipped-frame pooled F1 for it. EXP-144's
"unrecoverable `fourwide` data part" is corrected: the zero is a transfer failure, not a data limit.

**The frame split is a measured two-part mechanism, and no shippable read-out holds both frames (EXP-144).**
Four arms on EXP-143's instrument, three paired draws, both frames. The standardised-fit and V-365 install
candidates are **excluded by measurement**: a fit with no standardisation anywhere and the penalty on the raw
coefficients reads exactly the same numbers (`0.540030`/`0.534399`/`0.532207` shipped, `0.470291`/`0.455724`/
`0.455776` exact), because at `lambda = 1e-3` over `10^5` rows the penalty is negligible against the Hessian.
Fitting the same boards across *both* pixel placements recovers the pooled exact frame decisively - pooled
`0.536250`/`0.546696`/`0.538257` against the incumbent's `0.470`-class, board median `0.5378`/`0.5333`/`0.5346`
-> `0.8353`/`0.8473`/`0.8235` - and **destroys `fourwide` at that frame, reading `0.0` in all three seeds**,
while paying `0.023912`/`0.022942`/`0.015902` of shipped-frame pooled gain. So the loss decomposes into a
recoverable calibration part and a `fourwide` part this card read as unrecoverable data (EXP-136's
`0.64`-against-`1.03` grey levels) and EXP-145 measured as a cross-client transfer failure instead, no head holds both frames, and the exact frame stays a diagnostic no deployment can compute.

**The truth refit banks at the shipped frame, loses the exact frame and misses the projection's margin in
every draw (EXP-143).** Three paired fit draws on the same `120` held-out boards, judged with the worst seed
deciding, settle what one block could not. At the shipped frame the refit clears the shipped head on all
three statistics in all three draws - pooled `0.540030`/`0.534399`/`0.532207` against a `0.475638` bar,
board medians `0.616516`/`0.604826`/`0.614144`, every client's median up by more than `0.020` - with a
seed spread of `0.007824` against an effect of `+0.076569`..`+0.084392`, so the gain is banked and about ten
times its own noise. At the exact frame the same arm reads `0.470291`/`0.455766`/`0.455776`, below the
shipped `0.522488`, and its projection margin is refused in all three draws because `fourwide` reads
`0.401248`/`0.404830`/`0.390751` against a `0.424819` bar. The frame split is now a measured fact: the truth
refit owns the shipped frame, the structural refit owns the exact one, and no tested form holds both.

**The truth-target refit survives its own bars, and the projection's margin still refuses it on one
client (EXP-142).** Promoting the corrected record's best deployable read from control to claim-bearing
arm, with six gates and two bars written before the run, gives a split verdict: held-out pooled F1
`0.540030` clears the shipped head's bar by `0.064392` (`+0.084392` over `0.455638`), the board median
`0.616516` clears by `0.198496`, and every client's median clears its shipped median by more than `0.020`;
but `fourwide`'s median `0.401248` is `0.003571` *below* the projection's `0.404819` where the projection
bar asks for `0.020` above it, so claim 2 is refused. At the exact frame the truth refit reads `0.470291`
against the shipped `0.522488` while the structural refit reads `0.534769` there and `0.486124` at the
shipped frame, so the two arms trade places and the truth refit's gain is frame-specific. The card's claim
is met; the programme's adoption still needs the three-seed paired block the standing rule requires.

**The refit was reading cells it had not been fitted on, and the repair changes the headline
(V-365/V-366, EXP-141).** EXP-141's admission gate refused its first execution because the cell-only arm
could not reproduce EXP-140's own figure, and the cause was in the shared harness: the feature capture
reshaped a `20 x 10` board on a `13`-wide stride (`0.50` correlation with the head's own logits) and a
refit's standardised weights were copied into the published head unchanged. Both are fixed and pinned, and
EXP-139 and EXP-140 were re-run with their bars untouched. On the corrected curve imitation of the teacher
is `0.941045`/`0.939651`/`0.938870` - so the "`0.685` cap" this page recorded was the defect, not the
head's form - and the cell-only truth-target refit reads `0.534414`/`0.540030`/`0.534687`, which at `540`
boards is `+0.084392` over the shipped `0.455638` and `+0.035640` over EXP-138's projection `0.504390`.
The structural-target refit is still refused (`0.481143`, `-0.023246` against the projection), for a much
smaller margin than recorded. The paragraphs below on EXP-140 and EXP-139 are superseded on their refit
numbers and kept as the record; the corrected figures are the ones above.

**The read wall is declared (EXP-125).** At the declared `2,304`-state non-training corpus,
admission needs a per-cell point of at most `0.000780200`; the best measured granted-lattice fit is
`0.000833333` (`1.0681x` it) and its interval covers the requirement. The deterministic frame's
median displacement is `0.159682` against the `0.064041`-cell requirement, and every frame estimator
in the record is refused. No corpus size to `6,737` admits and the fit curve peaks at `1,024`. The
residual is `64` cells, `97.6616%` of them in the lowest-`|margin|` quartile and `196` in column `4`;
only per-client oracle repairs admit, which is a refit and the owner's
([EXP125_READ_WALL.md](EXP125_READ_WALL.md)).

**The review channel is measured and below its floor (EXP-126, EXP-127).** A reviewer's recorded
correction is the only human supervision (AGENTS rule 1), but the simulated frontier buys
`+0.016135` F1 at `96` reviewed cells against the `0.020` floor, with one seed at `-0.005637`; the
census of the console demo state directory (`scripts/review_labels.py --state-dir runs/viewer-demo`)
reads `1` record, `1` opted out, `0` admissible and `0` rows, and the default `runs/viewer` holds no
sessions at all. The channel is admissible and unused, and it
is not a route past the wall at this declaration
([REVIEW_FRONTIER_RESULT.md](REVIEW_FRONTIER_RESULT.md)).

**The wheel ships a read.** `tetris-vision read --checkpoint example` reads the packaged synthetic
fit (EXP-128), every refused slot is a review request, and the console records corrections beside
the read without rewriting it. queue, hold and `all_three` remain unmeasured; the `166` captures
remain the owner's **no**.

**The real population is measured, and its frame is repaired (EXP-129, EXP-130, EXP-131B).** The
owner's amendment makes a board box lattice supervision; `tools/classify/` recorded the group of
every capture and `scripts/bind_real_captures.py` bound `166/166` records to a box-derived lattice
with `200` null cells apiece, so the frame is measurable on real boards for the first time. The
shipped read sits `2.843` cells off (`p90` `4.962`) with a `-18.9%` `y` pitch error that is
one-signed in all six groups. The label-free square basis is refused (EXP-130 helps three groups
and costs `fourtris` `0.289` cells), and a four-number correction fitted on
`tetrio-singleplayer` and decided on the `51` held-out boards halves the held-out error from
`2.986` to `1.172` cells with no group harmed and a pre-flight ratio of `0.4379` (EXP-131B; its
predecessor EXP-131 was refused by a unit defect in its own pre-flight, V-360).

**The frame repair has a home in the read (EXP-134).** `ImageParser.parse_image(..., lattice=...)`
hands a measured box to the sampling itself, so the read's largest measured error term is an input
rather than a pixel resample and EXP-132's refused instrument no longer exists in the path. At
EXP-132's six declared real-match clients the same frozen read reads `0.371085` per-cell F1 at its
own frame, `0.506048` at EXP-131B's four-number correction and `0.520356` at the renderer's exact
frame over `240` boards (`0.388668` / `0.488673` / `0.438463` on the `120` held-out-client boards),
the opposite correction reads `0.356968`, and every registered arm reads `0` exact boards. The
exact frame is *worse* than the corrected one on the held-out clients and collapses
`realmatch_fourwide` (`0.066866` against its own `0.318104`), so the read prefers the box its
training distribution had. The card's abstention half is refused: the shipped margin anti-ranks the
read's own errors (median per-board AUROC `0.142212`), so "unknown is not empty" still has no
instrument and needs a refusal head with its own signal.

**The frame contradiction is resolved, and cross-frame monotonicity is refused (EXP-136).** The exact
frame is the best arm by median board F1 (`0.577352`) and, of the two frames that move from the read's
own frame toward the true one, the worse by mean: `0.438463` against the corrected arm's `0.488673`,
while the own arm's mean is lower still (`0.388668`), so the card's original "worst by mean" premise
holds against the correction and not against all three arms. Both figures are the arithmetic of a
bimodal population - the `80` boards it improves have median `0.675242`, the `40` `realmatch_fourwide`
boards `0.061072`, and a linear mean carries the second block while a median does not. The collapse is content, not geometry: the exact arm samples the lattice the renderer drew, but
at that true pitch a fourwide cell's interior holds `0.64` grey levels of spread when occupied
against `1.03` when empty (flat pieces, no grid, a well a `0.94` shade of a solid background) while
fourtris and blueprint hold `12.50x` and `9.22x` the structure. The head's ranking follows the pixels
it is handed - logit AUROC `0.598` on fourwide at the exact frame against `0.936`/`0.941`, and
`0.732`/`0.740` at its mis-scaled frames where every patch straddles a drawn-cell boundary. So a
geometrically exact frame is the best frame for this read on two clients and the worst on the third:
no frame ordering is claimed, and no pooled frame mean is read as a frame's value.

*(Superseded 2026-12-06 by EXP-141's corrected re-run: the refit arms below were measured through the
V-365/V-366 harness defects. Corrected imitation is `0.941045`/`0.939651`/`0.938870`, held out
`0.481143`/`0.486124`/`0.484572`, control `0.534414`/`0.540030`/`0.534687`. Kept as the record.)* **Imitation is capped by the read-out's form, transfer moves with data, and both claims are refused
(EXP-140).** The ladder `180` -> `540` -> `1,260` fit boards left imitation where it was
(`0.685569` -> `0.684346` -> `0.685966` on a constant population: `+0.000397` in total, not even
monotone) while held-out pooled F1 moved `0.403824` -> `0.470887` -> `0.468747`. So claim 1 is refused -
a per-cell linear head cannot carry a whole-column constraint however much data it sees - and claim 2 is
refused too, in the direction the card did not predict: the larger refits clear the shipped baseline
`0.455638` and beat the projection's median on two of three clients, while staying `0.035643` pooled
below the projection, `0.053679` below its board median and `0.065472` below it on `fourwide`. Neither
is a claimable gain: over the shipped head the refit is `+0.015249` and `+0.013109`, both under the
`0.020` floor, and the projection's `+0.048752` stays unbanked. The control is flat across the whole
ladder (`0.295807` -> `0.295636` -> `0.295636`), which corrects EXP-139's one-budget reading: the
transfer gain needs the structural targets and the boards together. The quantised statement is that
held-out pooled over imitation goes `0.589` -> `0.688` -> `0.683`: extra boards buy transfer efficiency
of a fixed, capped imitation, and saturate by `540`.

*(Superseded 2026-12-06 by EXP-141's corrected re-run: `0.481143` pooled against the projection with a
`-0.023246` gap, control `0.534414`, imitation `0.940773` - see the corrected paragraph above. Kept as the
record.)* **The surface projection's gain is refused to a learned read-out (EXP-139).** The card refitted the
checkpoint's own `Linear(64, 1)` occupancy head on the three training clients, against the projection's
decisions, so the surface family entered at fit time only and inference stayed a plain `logit > 0`. All
four gates held at `1e-12` (`0.455638` and `0.522488` on the untouched path; EXP-138's `0.504390` and
`0.556205`), so the arms differ only in the read-out - which reads `0.403824` pooled, `-0.100565`
against the teacher (bar `+0.020`) and `0.051814` below the shipped head, with a median board gain of
`-0.097569`, `24` of `120` boards improved, all three clients negative and the exact frame `-0.059130`:
`refused` on five of five. The mechanism is representational - on its own `180`-board fit population the
student imitates the projection at `0.687196`, and the control reaches `0.716810` against truth and
then `0.295807` on the held-out clients, `0.159831` below the checkpoint's head - so at this budget the
refit loses its clients, not its targets, and the structural-target student is `+0.108018` ahead of that
control while still far below the shipped read. The `+0.048752` is not downstream-recoverable by the
read-out form the checkpoint ships; the projection stays a teacher and the route to `0.862637` stays a
better read.

**Carrying a refused cell as an unknown is refused, and the constraint turns out to carry the gain (EXP-138).** The
card asked what a refused cell does to a board's answer, against five bars committed with the
instrument. On the shipped frame the third-state rule - the refused decile decided by each column's
surface and scored on the whole board - gains `+0.020101` pooled (bar `0.020`, cleared by `0.000101`)
but only `+0.010173` at the board median, `fourtris` not at all (`0.000000` median, `17` of `40`
boards improved), `+0.006872` at the exact frame (bar `0.020`), and it trails the same constraint
applied to every cell by `0.028650` (slack `0.020`): `refused`, three of five. The refused cells
themselves do carry information (`1,308` -> `1,536` of `2,400`, `54.5%` -> `64.0%`), but that
information is the board's surface and not the refusal - the constraint on every cell reads `0.504390`
pooled (`+0.048752`, median `+0.041298`, `86` of `120`) with no refusal at all, and the literal
"unknown is occupied" reading gains `+0.029643`. The prior is strong but false on `71` of `120` boards
(`5.475%` of cells), so the projection is a teacher and the next object is a learned read-out
constrained to the same surface family.

**The candidate refusal signal is refused, and the margin already ranks the errors (EXP-137).** The
structure statistic EXP-136 measured clears the card's pooled bar (`0.5412` against `0.520`) and fails
the other two: its median board AUROC for the read's error is `0.4760`, below chance, and it trails the
shipped margin by `0.2755`. It also changes heading between frames - error cells carry more spread at
the shipped frame (`16.11` against `11.03` grey levels) and less at the exact one (`2.74` against
`4.80`) - so it tracks how much drawn-cell boundary the grid straddles, not the read's uncertainty.
The card's recorded-contradiction clause fired: the margin's recorded `0.142212` is its
correctly-oriented `0.8578` read backwards, so the read does have an error ranking (`0.8167` pooled at
the shipped frame, median `0.8371`); what failed in EXP-134 was the abstention policy, not the signal
(`0.4556` -> `0.4470` when the least-certain decile is dropped).

**The head at that frame is measured, and it is `0.307347` short of its ceiling (EXP-135).** One
frozen checkpoint, the `120` held-out boards of the three held-out real-match clients, read through
`runtime.occupancy_at_frame`. Its own arm reproduces EXP-132's per-board F1 at `0.0`; at the shipped
`0.0` crossing the head reads `0.455638` pooled at its own frame, `0.542272` at EXP-131B's correction
(`+0.086634`, the card's **`help`** verdict) and `0.522488` at the exact frame. Against the head's
recorded ceiling `0.862637` the corrected frame's label-chosen bound of `0.555290` is `-0.307347`,
and the shipped crossing is `-0.320365`; no crossing of any arm reaches the `5%` per-cell error that
ceiling's definition assumes (`bound_at_error_floor` is `null` on all three arms, best `17.0917%` at
the exact frame). The frame moves failure more than frequency: per-cell error moves `21.7042%` ->
`21.2500%` while zero-F1 boards fall `13` -> `8`. The exact frame holds the best median board F1
(`0.577352`) and collapses on one client - `realmatch_fourwide` at `0.066923` against its own
`0.318111` - which is the mechanism question EXP-134 opened, now visible in the distribution and
answered by EXP-136 below.

**The occupancy number exists, and it is the corpus that supplies it (EXP-132, EXP-133).** Six
clients declared from the owner's measured groups put the same frozen read at `0.371` per-cell F1
(`0.389` on the held-out clients) with `0` exact boards, against `0.756720` on the earlier synthetic
stage population - the population shift costs about `0.39` F1 and every exact board. The captures
themselves still measure only the frame and the refusals: on all `166` the read refuses **no cell at
all**, noted boards included, so the notes cannot yet supervise refusal and "unknown is not empty"
is unimplemented at this checkpoint.

## The latest checkpoints

1. **2026-12-09 (fifty-three) - the fork is taken, and the released read is scored.** The synthetic line closes
   on the readable read (DIRECTION addendum eighty-one): the per-client column-`4` refit is not funded, because
   EXP-037/038's rule fits it on the client it decides. EXP-154 read the `120` held-out boards through the tool's
   own document: the packaged read reproduces `0.455638` to the last digit (`0.4556379977009091`), neither artifact
   settles a queue slot or a hold, and no board of `120` is exact. Report `docs/exp154-release-read.json`; V-381.

2. **2026-12-09 (fifty-two) - the two label-free terms are the same information, and the line closes.** EXP-138's
   constraint on EXP-147's selector map reads `0.545244`/`0.544633`/`0.550816` against `0.526658`/`0.523095`/
   `0.531066` (`+0.018586`/`+0.021538`/`+0.019751`, the `0.020` floor cleared in one seed of three), the client
   hold is met in all three seeds and the attribution is `same-information`; the arm is a diagnostic, so the
   standing deployable read stays `0.540030`; report `docs/exp153-composition.json`. V-379 (host guard), V-380
   (an orientation-bound gate voided the first complete run).
3. **2026-12-07 (fifty-one) - the labels-free direction stalls under a discriminative criterion.** Entropy
   minimisation of EXP-146's cluster discriminant at fixed norm under a balanced prior accepts no step for `fourwide`
   at the granted placement (`0.034873` -> `0.034873`, rotation `0.000°`, `steps_used: 0`) and `0.10°` at the shipping
   frame; its intercept costs `0.022` pooled (`0.495264` -> `0.473225`) and every client, so all three claims are
   refused and the attribution is `refinement-stalls`; report `docs/exp152-entropy-refinement.json`. V-375
   (driver race), V-376 (a step that raised the objective), V-377 (a wall cap below the measured cost), V-378
   (two card numerals from the wrong field).
4. **2026-12-07 (fifty) - `fourwide`'s gap is the fit population, not the feature or the read.** A three-width
   nonlinear read fitted on the client's own labels reads `0.954907`/`0.953799`/`0.954115` out-of-fold against the
   `0.955133` bound and never above the linear read's `0.957051`; the rule's band verdict is `read-family-short`,
   both controls hold, and the term that separates `0.494`-class from `0.955`-class is where the map is fitted.
   V-374 (two gate expressions).
5. **2026-12-06 (forty-nine) - the remaining `fourwide` gap is not the partition.** Soft-EM in place of hard
   two-means reads `fourwide` at `0.499601`/`0.527906` (`+0.005618`/`+0.008340`, bar `0.020`) with a `39%`
   direction rotation; the clients, the trade and the commitments hold. V-372, V-373 (report-side defects).
6. **2026-12-06 (forty-eight) - the label-free per-client choice holds both ends.** Shipped `0.526658`-class
   with `fourtris`/`blueprint` at `0.638`/`0.657`; `fourwide` reoriented to `0.493983`-class / `0.519566` /
   AUROC `0.850461`-class, lifting the granted placement to `0.718530`-class. All claims met, V-370.
7. **2026-12-06 (forty-seven) - the label-free choice never fires.** All `18` cosines are positive, so every
   client took the soft map: `0.526658`-class shipped with `fourtris`/`blueprint` at `0.638`/`0.657`, and
   `fourwide` still `0.002099`-class (AUROC `0.194816`-class). Claims (1) and (3) met, (2) refused; V-369.
8. **2026-12-06 (forty-six) - the soft rule keeps the clients and cannot reorient.** A KL-anchored
   self-training rule reads `fourwide` at `0.002099`-class at the granted placement (AUROC `0.194816`-class,
   unadapted) while holding the shipped frame to `0.526658`/`0.523095`/`0.531066`, `0.001`-`0.013` below the
   truth refit and inside the `0.020` trade, and keeping `fourtris`/`blueprint` at `0.638`/`0.657`. Cost claim
   met, both mechanism claims refused, best pooled exact figure in the record on the clients it keeps.
9. **2026-12-06 (forty-five) - the inverted orientation is recoverable without labels, at a cost above the
   trade.** Two-cluster self-labelling oriented by the source means takes `fourwide`'s exact AUROC
   `0.186050`-class -> `0.850461`/`0.850061`/`0.851143` and its read `0.0` -> `0.493983`/`0.494081`/`0.493983`
   pooled (`0.519566` board median) with no target label; the shipped frame reads `0.495264`-class, above the
   head but `0.037`-`0.045` below the truth refit, so the cost claim is refused.
10. **2026-12-06 (forty-four) - `fourwide`'s exact-frame zero is a fit limit with an inverted direction.**
   Head logit AUROC `0.5797` at the granted placement against a `0.520` bar (per-board `0.598`,
   reproducing EXP-136), class separation `1.124` SD, and an own-row linear bound of `0.955133` pooled /
   `0.964071` board median against `0.9402`/`0.9711` for the two clients already read at `0.90`/`0.87` -
   while the cross-client map's logit is anti-ranked there (`0.186050`/`0.175564`/`0.173580`). The margin-restricted repair buys
   `0.183234`/`0.276779`/`0.212177` of exact-frame F1 at `0.070`-`0.121` of shipped-frame cost and is
   refused.
11. **2026-12-06 (forty-three) - the frame split is a measured two-part mechanism.** EXP-144 ran four arms on
   EXP-143's instrument for three draws: the install convention is excluded (`raw` identical to `truth` at
   both frames), and a both-placements fit lifts the pooled exact frame `0.470`-class -> `0.536250`/
   `0.546696`/`0.538257` and the board median to `0.8353`/`0.8473`/`0.8235` while reading `fourwide` at
   `0.0` there in all three seeds and paying `0.023912`/`0.022942`/`0.015902` of shipped-frame gain. No head
   holds both frames.
12. **2026-12-06 (forty-two) - the truth refit banks at the shipped frame and loses the exact frame.** Three
   paired fit draws, worst seed deciding: pooled `0.540030`/`0.534399`/`0.532207` against `0.475638`, board
   medians `0.616516`/`0.604826`/`0.614144`, every client's median up by more than `0.020` - met, with a
   spread of `0.007824` against an effect of `+0.077`..`+0.084`. Exact frame and the projection margin are
   refused in all three draws (`0.470`-class against `0.542488`; `fourwide` `0.401`/`0.405`/`0.391` against
   `0.424819`).
13. **2026-12-06 (forty-one) - the truth-target refit survives its own bars.** EXP-142 made the corrected
   control claim-bearing: pooled `0.540030` against a `0.475638` bar, board median `0.616516`, every
   client's median up by more than `0.020` - claim 1 met, the record's first deployable gain over the
   shipped read - while the projection bar is refused on `fourwide` (`0.401248` against `0.424819`).
   The gain reverses at the exact frame, so it is frame-specific.
14. **2026-12-06 (forty) - the refit was reading the wrong cells, and the repair changes the headline.**
   EXP-141's admission gate refused its own first execution and exposed two shared harness defects
   (V-365, V-366). Corrected and re-run: imitation `0.941045`/`0.939651`/`0.938870`, held out
   `0.481143`/`0.486124`/`0.484572`, control `0.534414`/`0.540030`/`0.534687`; the column-context
   offset lifts imitation `+0.014107` and costs `0.046856` of held-out F1, so both of its claims are
   refused.
15. **2026-12-06 (thirty-nine) - imitation is capped by the read-out's form, and transfer moves with
   data.** EXP-140's ladder of `180`/`540`/`1,260` fit boards left imitation at `0.685569`/`0.684346`/
   `0.685966` (`+0.000397`, not monotone) while held-out pooled F1 rose `0.403824` -> `0.470887` ->
   `0.468747`, clearing the shipped baseline and losing two of three client medians to the projection
   by less than the teacher's gap. Both pre-registered claims are refused; the refit's `+0.015249` over
   the shipped head is under the claim floor, and the control is flat at `0.295636` on every rung.
## Next

**Next now:** the fork is closed and the release read is measured, so no read-side accuracy card is admitted. The
tool's own document reads `0.455638` (packaged) and `0.483523` (`m20`) with refusals counted as failures, `0` of
`120` boards exact, and `0` of `480` queue slots, `0` holds settled and `0` `all_three` (EXP-154). Nothing moves
them: the wall stands at `1.0681x` its admission point (EXP-125), the repairs that would admit are oracle repairs
fitted on the client they decide (addendum eighty-one), and every transfer mechanism is spent (addendum eighty).
EXP-155 closed the refusal lever (`docs/exp155-abstention.json`); EXP-156 closed the fit population's **size** (`0.532202`/`0.532285`/`0.529895`, a wall, `docs/exp156-fit-scale.json`); EXP-157 closed its **kind** (refused, `statistical-artifact` at `MDE 0.059250`, `docs/exp157-corpus-kind.json`);
EXP-158 closed their **union** (refused, pooled `+0.037955` inside `MDE 0.039942`, `docs/exp158-union-fit.json`); EXP-159 closed the union's **weight** (no rung met the bars, `docs/exp159-weighted-union.json`);
and EXP-160 closed the **re-priced bar**: on `720` boards (`0.023062`) the pooled `+0.030` clears at every rung (`0.581149`/`0.579549`/`0.576536` vs `0.536372`) but no rung meets all four - `blueprint` by `0.008985` at `w=8`, `fourwide` at `w=32` - and the board means (`-0.002977` at `w=8`, mde `0.020734`) say the gain is in the largest boards (`docs/exp160-repriced-union.json`).
The next card **decides the client unit**: `1,440` boards at `w = 8`, each client resolving `~0.038`, bars priced above it.

Retired with the labels-free line: its answered next-questions (EXP-147, EXP-148, EXP-149), in `docs/DIRECTION.md` section 4.

- **Measured, and what it prices.** The ceiling is `0.358247` away from the best downstream number
  this record has: the projection reads `0.504390` at the shipped frame against `0.862637`, and it
  also sits below EXP-135's corrected-frame label-chosen bound `0.555290` (a different arm and frame,
  stated as such), so spending on the read's output does not approach the ceiling and the route there
  stays a better read. The release-gate arithmetic of
  [EXACTNESS_ARITHMETIC.md](EXACTNESS_ARITHMETIC.md) still prices a head that cannot reach `0.026%`
  per-cell error, and the `166` captures still cannot supervise refusal.
- **Decision rights:** a research decision below product and release scope is the agent's to take and state, with
  its reason, in the same pass ([AGENTS.md](../AGENTS.md)); thresholds, bars, populations, corpus declarations and
  refusal policy are card parameters, pre-registration still binds, and a page that reserves one is stale.
- **Do not** read RMS frame error as the objective, and do not read any pooled frame mean as a
  frame's value: EXP-136 refuses cross-frame monotonicity, the exact frame is the best arm on `65`
  of `120` boards and the worst on the `40` fourwide ones, and the rule is per client.
- **Defects:** a new defect goes to [BUG_LOG.md](BUG_LOG.md) with symptom, root cause, detection
  class, instrument and a named green run.
- **History:** [CHECKPOINT_LOG.md](CHECKPOINT_LOG.md).

**The milestone suite (2026-12-09).** When the host's commit guard refuses a single launch the suite runs as eight module shards in sequence: all eight `passed` at `38d00a6` over `3,723` tests (`runs/suite-decision-rights-s1c-job.json` to `s8c`), with the `r1`-`r3` refusals kept.

**Gate receipt:** `runs/suite-checkpoint-r49-job.json` - `passed`, exit `0`, `3,781` tests in `373.207` s at `d6d50ae` with `git_dirty: false` and a `995,872,768` B peak (pre-registered on the commit that carries the citation and launched immediately after it);
`runs/suite-checkpoint-r48-job.json` passed `3,770` tests in `369.216` s at `94542be` before the re-pricing pass and is superseded; `runs/suite-checkpoint-r44-job.json` passed `3,732` tests in `497.401` s at `2882bfe` before the fit-scale pass and is superseded;
`runs/suite-checkpoint-r43-job.json` failed on one guard alone, a literal cell-map slice in the new instrument (`scripts/exp155_abstention.py`), and is retained as the record of that repair; `runs/suite-checkpoint-r42-job.json` passed `3,693` tests in `366.024` s at `baca30b` before the abstention pass and is superseded. `runs/suite-checkpoint-r41-job.json` was refused before admission by the launcher's own V-030 path rule
(a relative child executable with forward slashes), so no receipt of that number ran a test.
`runs/suite-checkpoint-r40-job.json` passed `3,684` tests in `719.831` s at `2fc4aa6` before the release-read pass and is superseded;
`runs/suite-checkpoint-r39-job.json` failed only on the two receipt guards (`test_plan_contract`'s
`test_every_documented_gate_receipt_is_backed` and this page's `test_the_current_gate_receipt_covers_the_shipped_head`),
each because `scripts/exp153_composition.py` moved after `r38`'s head, and is retained as the record of that repair;
`runs/suite-checkpoint-r38-job.json` passed at `a2a9974` with `3,675` tests in `770.403` s before the composition
pass and is superseded; `runs/suite-checkpoint-r37-job.json` passed at `bb73c6b` before the entropy-refinement pass and is superseded; `runs/suite-checkpoint-r36-job.json` failed only on eight guard tests, each
because this pass's first edit of this line replaced the previous citation instead of extending it and so
dropped the `r34` entry those guards pin, and is retained as the record of that repair;
`runs/suite-checkpoint-r35-job.json` passed at `62b0921` before the
oracle-read pass and is superseded; `runs/suite-checkpoint-r34-job.json` passed at `a0487a6` before the
soft-partition pass and is superseded; `runs/suite-checkpoint-r33-job.json` passed at `5def500` before the contrast-choice pass and is superseded;
`runs/suite-checkpoint-r32-job.json` passed at `7f7e807` before the rule-choice pass and is superseded;
`runs/suite-checkpoint-r31-job.json` passed at `7797ba6` before the soft-adaptation pass and is superseded;
`runs/suite-checkpoint-r30-job.json` passed at `2f5ee6e` before the adaptation pass and is superseded;
`runs/suite-checkpoint-r29-job.json` passed at `0be4c28` before the fourwide-limit pass and is superseded;
`runs/suite-checkpoint-r28-job.json` passed at `8634b9e` before the frame-calibration pass and is
superseded; `runs/suite-checkpoint-r27-job.json` passed at `b319c9e` before the result line's client bars
were written out in full and is superseded; `runs/suite-checkpoint-r26-job.json` failed only on the two
guard tests above still citing `r25` after this page moved its citation forward, and is retained as
the record of that repair; `runs/suite-checkpoint-r24-job.json` passed at `9128390`
before the three-draw block and is superseded by it; `runs/suite-checkpoint-r23-job.json` passed at
`183a579` before the truth-refit pass and is superseded; `runs/suite-checkpoint-r22-job.json` passed at
`24583c7` before the harness repair and is kept as the record of the state that preceded it.
Earlier receipts are history: `runs/suite-checkpoint-r21-job.json` passed at `6e8113f` before the
fit-ladder pass and is superseded; `runs/suite-checkpoint-r20-job.json` passed at `23c5cc4` before the
distillation pass and is superseded; `runs/suite-checkpoint-r19-job.json` passed at `1025e41` before the
refusal-rule pass and is superseded; `runs/suite-checkpoint-r18-job.json` was stopped at `304.968` s by the
runner's own memory-pressure guard (exit `125`, `os_commit_pressure`, host commit `26.8` of `38.7`
GiB) with no test failing, and is retained as the record of that condition; `runs/suite-checkpoint-r17-job.json` failed on a race in the pressure
guard's own probe - it waited for the grandchild's pid file to exist rather than to hold a pid, V-363,
now fixed - and is retained as the record of that repair; `runs/suite-checkpoint-r16-job.json` failed
on the EXP-137 card's kill line, which did not carry its digits on that line (the instrument's
`0.520`/`0.520`/`0.020` were unchanged), and is retained too; `runs/suite-checkpoint-r15-job.json` passed
at `ffb085e` before the refusal-signal pass and is superseded; `runs/suite-checkpoint-r14-job.json` failed on the EXP-136
card's own kill line, which said "numeric" without a digit (the bars themselves were unchanged), and
is retained as the record of that repair; `runs/suite-checkpoint-r13-job.json` passed at `73257be` before the
fourwide-mechanism pass and is superseded; `runs/suite-checkpoint-r12-job.json` passed at `6580757`
before the head-at-frame pass and is superseded; `-r10` failed on the forward-signature contract and the
source-catalogue digest and `-r11` failed on the leakage guard's vocabulary (a new docstring used a
guarded word inside the slice that test scans), both retained as the record of their repairs.
Earlier receipts are history: `runs/suite-checkpoint-r11-job.json` failed on the leakage guard's
vocabulary alone (a new docstring used a guarded word inside the slice that test scans) and is
retained as the record of the repair; `runs/suite-checkpoint-r10-job.json` failed on two gates this pass
then repaired (the forward-signature contract, kept at pixels-and-validity by giving the granted
frame its own entry point, and the source catalogue a new script moves) and is retained as the
record of the repair; `runs/suite-checkpoint-r9-job.json` passed at `6df1b2a` before this pass
and is superseded; `-r5` was refused at admission by the host guard (`memory_pressure`, exit
`125`); `-r6` and `-r7` were stopped by a runner restart and are retained as interrupted; `-r8`
failed on two documentation gates (the stale `r4` citation and the stale shipped head) and is
retained as the record of the repair.
