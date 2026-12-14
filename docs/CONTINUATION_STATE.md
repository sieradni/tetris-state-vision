# Contributor handoff - current state

Status: **2026-12-11**, at the commit that carries this page. This page is the entry point: the state, the gate,
the latest three checkpoints and what comes next. Every earlier checkpoint, unchanged, is in
[CHECKPOINT_LOG.md](CHECKPOINT_LOG.md).

**Threshold and grid are spent, and the crop's side prior is the term.** EXP-182 re-read EXP-181's fitted head with no
refit (the cache is checked against EXP-181's counts and loss as a gate) at seven accept thresholds and two grids, and
refuses all five claims (`threshold-fails`, six gates green): the fitted-layout hold box is `0.536` at **every threshold
from `0.20` to `0.50`**, `fourtris` `0.200` and `fourwide`, `minimal_light_v4` and `custom_tile_v4` `0.000` at every one,
while the accept rate already runs at `2.52`-`5.42` boxes a board; the dense grid is worse (`0.482`); queue `0.062`
fitted and first queue `0.018`; pooled naming `0.0833`. The miss is a **side prior**: the strongest `hold` box is on the
declared slot on `27` of `56` fitted boards and `0` of `24` never-fitted ones, where it sits `22.7` cells horizontally
away at probability `0.95`. `0.455638` stays deployed and `0.540030` banked; the next card declares the side as an input
(DIRECTION 108).

**The client unit is decided, and it is a trade: no weight read holds all three held-out clients (EXP-161).** On
`1,440` boards (`480` per client) at `w = 8`, with all seven gates green, the union reads pooled `0.578746` against
the same run's reproduced same-kind refit `0.537537` (`+0.041209` over the `+0.030` bar), `blueprint` holds
(`0.689655` against a `0.687140` floor), and the compound is refused by `0.005965` on `fourtris` and `0.000663` on
`fourwide`'s direction check. The paired means are separable on both sides - `blueprint -0.017205` against
`0.013328`, `fourtris -0.026993` against `0.013630`, `fourwide +0.021999` against `0.039449` - and at `w = 1` on the
same boards they are `-0.032723`/`-0.051112`/`+0.116053`, each separable too. So the two goals are opposed at both
ends of the spent curve, the determination is `client-unit-effect`, and the pooled board mean (`-0.007400` against
`0.014678`) says the cell-pooled gain is carried by the largest boards. Report `docs/exp161-client-unit.json`; V-382.
**The single global weight's window is closed: the ladder selects nothing (EXP-162).** On the same `1,440` boards,
with all eight gates green (`0.455638`, `0.540030` with medians `0.616516` and `0.687293`/`0.708277`/`0.401248`,
`0.5676362609432364`, the `w = 8` rung `0.578746`/`0.614623`/`0.689655`/`0.691134`/`0.400000`, the first-`240`
prefix `0.581149`/`0.536372`/`0.578194`), `w = 16` clears the pooled bar (`0.576232` against `0.567537`) and both
same-kind holds (`blueprint` `0.695652`, `fourtris` `0.705214`) but moves `fourwide` `-0.034253` against its `+0.020`
direction check, and `w = 32` clears them too (`0.573490`, `0.697461`, `0.709677`) against `0.325581`
(`-0.055081`). From `w = 8` upward the pooled read and `fourwide` fall monotonically while `fourtris` rises, and
`fourwide`'s paired mean changes sign between `w = 8` (`+0.021999` against `0.039503`) and `w = 16` (`-0.029536`
against `0.041720`), so the constraints' windows do not overlap, both claims are refused and the determination is
`weight-window-closed`. Both new rungs also lose per board (`-0.020729`, `-0.029243`) while clearing the pooled bar.
One axis is closed, not the programme: the next card predicts a per-client weight from the training clients' optima
and applies it blind to a held-out client. Report `docs/exp162-weight-ladder.json`; V-385, V-386.

**A per-client weight cannot be predicted either, so the axis closes with two mechanisms (EXP-163).** On `240` fresh
boards per training client the ladder rises monotonically to its top at `w = 32` - `0.678908`/`0.716117`/`0.731071`/
`0.738278` on `singleplayer`, `0.653454`/`0.684571`/`0.693605`/`0.702703` on `tetra-league` and
`0.614144`/`0.644615`/`0.650203`/`0.669782` on `quickplay` - with the top two rungs `0.007207` and `0.009097` apart
for two of the three, under the card's `0.018860`. All three optima are therefore `w = 32`, and the declared
nearest-client rule hands `w = 32` to every held-out client: `blueprint` `+0.007806`, `fourtris` `+0.018544`,
`fourwide` `-0.074419` against their own `w = 8` medians. Both blind claims are refused, the determination is
`rule-uniform`, and the rule is exact where the training population speaks (`fourtris`'s and `blueprint`'s
label-chosen rung is also `w = 32`) and silent where it does not (`fourwide`'s is `w = 1` at `0.507065`, `0.181483`
above the pick). With EXP-162's closed window this is the axis's second independent mechanism. Report
`docs/exp163-per-client-weight.json`; V-387.

**The hold term is readable on one held-out client and hidden on two (EXP-164).** At the granted panel box, on `240`
fresh boards each, `fourtris` reads `240` of `240` exact, `blueprint` `158` of `240` (`0.658333`), `fourwide` `0`
of `240` with structureless confusions (EXP-136's limit again), and the ink rule hides the piece on `77.083%` of
`blueprint` and `63.333%` of `fourwide` boards. Both claims refused (`icon-fails`). `docs/exp164-panel-icon.json`.

**The queue closes like the hold, and every state term now has a granted-box measurement (EXP-165).** On `240`
boards per client `fourtris` reads `1,200` of `1,200` slots and `240` of `240` boards joint-exact, `blueprint`
`585` of `960` (`0.609375`, `17` of `240` joint), `fourwide` `0` of `720`, so both claims are refused
(`queue-fails`); the ink rule calls every `blueprint` slot `unknown`, and every figure above is covered at the final
head by the suite receipt below. EXP-166 got `blueprint`'s fill boxes (`0.983333` queue), EXP-167's outline read
`0.108333`/`0.0`/`0.0` and EXP-168's periodicity closed the box object (`periodic-fails`); EXP-169 then read the slot icon
by its **silhouette** (`2,880` of `2,880` slots, `+0.380208`); EXP-170 read the hold the same way (`240` of `240` a client, empty `61`/`53`/`55`, `+0.447222` pooled, `hold-reads`), so both state terms now hold.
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

Two archived verdicts the checkpoint list no longer carries are unchanged: the truth-target refit survives its own bars
(`0.540030` pooled, EXP-142) and the truth refit banks at the shipped frame while losing the exact frame (EXP-143).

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

**The read wall and the review channel are measured (EXP-125, EXP-126, EXP-127).** At the declared `2,304`-state
corpus admission needs a per-cell point of at most `0.000780200`; the best granted-lattice fit is `0.000833333`
(`1.0681x` it) and its interval covers the requirement, the frame needs `0.064041` cells against the stage's
`0.159682`, no corpus size to `6,737` admits, and the residual is `64` cells, `97.6616%` in the lowest-`|margin|`
quartile and `196` in column `4`. A simulated reviewer frontier buys `+0.016135` F1 at `96` reviewed cells
against the `0.020` floor with one seed at `-0.005637`, and the console census reads `1` record, `1` opted out,
`0` admissible and `0` rows, so the channel is admissible and unused
([EXP125_READ_WALL.md](EXP125_READ_WALL.md), [REVIEW_FRONTIER_RESULT.md](REVIEW_FRONTIER_RESULT.md)).

**The wheel ships a read.** `tetris-vision read --checkpoint example` reads the packaged synthetic fit (EXP-128), a
refused slot is a review request, and the console records corrections beside it; the panels are measured but not
read by the tool (EXP-164, EXP-165), the box stays unpredicted after three independent reads - fill (EXP-166), outline
(EXP-167), periodicity (EXP-168) - all refused with every admission gate green, so the object closes as a wall, and the
`166` captures stay the owner's **no**.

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
1. **2026-12-13 (sixty-one) - the shipped ranking saturates even when its domain contains the truth.** EXP-178 gave
   `align_hold`'s own ranking a domain in cells of the read's lattice: the truth is inside the candidate set on
   `120` of `120` boards, is the search's first choice on `0` of `120`, and sits at a median rank of `9,560` of
   `10,350`; naming `+0.066667` pooled, oracle `40`/`40` a client (`units-necessary-not-sufficient`).
2. **2026-12-13 (sixty) - the learned box read fits its canvases and transfers to none.** EXP-176's `60,498`-parameter
   net fits `348` boards to `0.0156` and locates the hold `40` of `40` on `blueprint`, `0` of `40` on `fourtris` and
   `fourwide` and `0` of `30` on two held-out layouts (`learned-box-fails`, `+0.050000` pooled). Report
   `docs/exp176-panel-box.json`.
3. **2026-12-13 (fifty-nine) - the panel box is a domain defect and a mechanism defect.** EXP-175 put every true slot
   outside the domain `align_hold` scans (`0` of `120` reachable, `0` of `120` sizes expressible) and a whole-frame
   scan over the same classifier recovered `2` of `120` boxes (`box-widening-fails`). Report
   `docs/exp175-panel-box.json`; V-393.
1. **2026-12-13 (sixty-four) - threshold and grid are spent; the side prior is the limit.** Hold box `0.536` at every
   threshold from `0.20` to `0.50` on the fitted layouts, `0.200` `fourtris`, `0.000` on `fourwide` and both never-fitted
   layouts at every value; the dense grid is worse (`0.482`); queue `0.062`, first queue `0.018`, pooled naming `0.0833`
   (`threshold-fails`, six gates). The strongest `hold` box misses by a median `22.7` cells on the never-fitted layouts
   at probability `0.95`: a side prior. Report `docs/exp182-accept-calibration.json`; DIRECTION addendum 108.

5. **2026-12-09 (fifty-three) - the fork is taken, and the released read is scored.** The synthetic line closes
   on the readable read (DIRECTION addendum eighty-one): the per-client column-`4` refit is not funded, because
   EXP-037/038's rule fits it on the client it decides. EXP-154 read the `120` held-out boards through the tool's
   own document: the packaged read reproduces `0.455638` to the last digit (`0.4556379977009091`), neither artifact
   settles a queue slot or a hold, and no board of `120` is exact. Report `docs/exp154-release-read.json`; V-381.

6. **2026-12-09 (fifty-two) - the two label-free terms are the same information, and the line closes.** EXP-138's
   constraint on EXP-147's selector map reads `0.545244`/`0.544633`/`0.550816` against `0.526658`/`0.523095`/
   `0.531066` (`+0.018586`/`+0.021538`/`+0.019751`, the `0.020` floor cleared in one seed of three), the client
   hold is met in all three seeds and the attribution is `same-information`; the arm is a diagnostic, so the
   standing deployable read stays `0.540030`; report `docs/exp153-composition.json`. V-379 (host guard), V-380
   (an orientation-bound gate voided the first complete run).
7. **2026-12-07 (fifty-one) - the labels-free direction stalls under a discriminative criterion.** Entropy
   minimisation of EXP-146's cluster discriminant at fixed norm under a balanced prior accepts no step for `fourwide`
   at the granted placement (`0.034873` -> `0.034873`, rotation `0.000°`, `steps_used: 0`) and `0.10°` at the shipping
   frame; its intercept costs `0.022` pooled (`0.495264` -> `0.473225`) and every client, so all three claims are
   refused and the attribution is `refinement-stalls`; report `docs/exp152-entropy-refinement.json`. V-375
   (driver race), V-376 (a step that raised the objective), V-377 (a wall cap below the measured cost), V-378
   (two card numerals from the wrong field).
8. **2026-12-07 (fifty) - `fourwide`'s gap is the fit population, not the feature or the read.** A three-width
   nonlinear read fitted on the client's own labels reads `0.954907`/`0.953799`/`0.954115` out-of-fold against the
   `0.955133` bound and never above the linear read's `0.957051`; the rule's band verdict is `read-family-short`,
   both controls hold, and the term that separates `0.494`-class from `0.955`-class is where the map is fitted.
   V-374 (two gate expressions).
9. **2026-12-06 (forty-nine) - the remaining `fourwide` gap is not the partition.** Soft-EM in place of hard
   two-means reads `fourwide` at `0.499601`/`0.527906` (`+0.005618`/`+0.008340`, bar `0.020`) with a `39%`
   direction rotation; the clients, the trade and the commitments hold. V-372, V-373 (report-side defects).
10. **2026-12-06 (forty-eight) - the label-free per-client choice holds both ends.** Shipped `0.526658`-class
   with `fourtris`/`blueprint` at `0.638`/`0.657`; `fourwide` reoriented to `0.493983`-class / `0.519566` /
   AUROC `0.850461`-class, lifting the granted placement to `0.718530`-class. All claims met, V-370.
11. **2026-12-06 (forty-seven) - the label-free choice never fires.** All `18` cosines are positive, so every
   client took the soft map: `0.526658`-class shipped with `fourtris`/`blueprint` at `0.638`/`0.657`, and
   `fourwide` still `0.002099`-class (AUROC `0.194816`-class). Claims (1) and (3) met, (2) refused; V-369.
12. **2026-12-06 (forty-six) - the soft rule keeps the clients and cannot reorient.** A KL-anchored
   self-training rule reads `fourwide` at `0.002099`-class at the granted placement (AUROC `0.194816`-class,
   unadapted) while holding the shipped frame to `0.526658`/`0.523095`/`0.531066`, `0.001`-`0.013` below the
   truth refit and inside the `0.020` trade, and keeping `fourtris`/`blueprint` at `0.638`/`0.657`. Cost claim
   met, both mechanism claims refused, best pooled exact figure in the record on the clients it keeps.
13. **2026-12-06 (forty-five) - the inverted orientation is recoverable without labels, at a cost above the
   trade.** Two-cluster self-labelling oriented by the source means takes `fourwide`'s exact AUROC
   `0.186050`-class -> `0.850461`/`0.850061`/`0.851143` and its read `0.0` -> `0.493983`/`0.494081`/`0.493983`
   pooled (`0.519566` board median) with no target label; the shipped frame reads `0.495264`-class, above the
   head but `0.037`-`0.045` below the truth refit, so the cost claim is refused.
14. **2026-12-06 (forty-three) - the frame split is a measured two-part mechanism.** EXP-144 ran four arms on
   EXP-143's instrument for three draws: the install convention is excluded (`raw` identical to `truth` at
   both frames), and a both-placements fit lifts the pooled exact frame `0.470`-class -> `0.536250`/
   `0.546696`/`0.538257` and the board median to `0.8353`/`0.8473`/`0.8235` while reading `fourwide` at
   `0.0` there in all three seeds and paying `0.023912`/`0.022942`/`0.015902` of shipped-frame gain. No head
   holds both frames.
## Next

**Next now:** the fork is closed and the release read is measured, so no read-side accuracy card is admitted. The
tool's own document reads `0.455638` (packaged) and `0.483523` (`m20`) with refusals counted as failures, `0` of
`120` boards exact, and `0` of `480` queue slots, `0` holds settled and `0` `all_three` (EXP-154); EXP-164 scored the hold. Nothing moves
them: the wall stands at `1.0681x` its admission point (EXP-125), the repairs that would admit are oracle repairs
fitted on the client they decide (addendum eighty-one), and every transfer mechanism is spent (addendum eighty).
EXP-155 closed the refusal lever (`docs/exp155-abstention.json`); EXP-156 closed the fit population's **size** (`0.532202`/`0.532285`/`0.529895`, a wall, `docs/exp156-fit-scale.json`); EXP-157 closed its **kind** (refused, `statistical-artifact` at `MDE 0.059250`, `docs/exp157-corpus-kind.json`);
EXP-158 closed their **union** (refused, pooled `+0.037955` inside `MDE 0.039942`, `docs/exp158-union-fit.json`); EXP-159 closed the union's **weight** (no rung met the bars, `docs/exp159-weighted-union.json`);
and EXP-160 closed the **re-priced bar**: on `720` boards (`0.023062`) the pooled `+0.030` clears at every rung (`0.581149`/`0.579549`/`0.576536` vs `0.536372`) but no rung meets all four - `blueprint` by `0.008985` at `w=8`, `fourwide` at `w=32` - and the board means (`-0.002977` at `w=8`, mde `0.020734`) say the gain is in the largest boards (`docs/exp160-repriced-union.json`).
EXP-161 then **decided the client unit**: on `1,440` boards the pooled `+0.041209` holds and the compound is refused by
`0.005965` (`fourtris`) and `0.000663` (`fourwide`), with separable client means of opposed sign at both spent
weights (`docs/exp161-client-unit.json`). The next card (EXP-162) reads the two unread rungs at this population,
`w = 16` and `w = 32`, with `w = 16` the smaller declared rung: it either gives the first union read that holds all
three clients or closes the single-global-weight axis as a measured wall.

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

**The delivery channel (2026-12-13).** `tetris-vision update` reads the wheel feed (folder, `file://`, `http(s)://`), reports or applies the newest release, remembers the feed per user, and finishes a Windows install through a helper because a running launcher cannot be replaced. `scripts/verify_update.py` proves publish -> install -> discover -> apply -> version `0.5.3` -> read again with the user's configuration, image and earlier document byte-identical ([update-proof-r1.json](update-proof-r1.json), receipt `runs/update-proof-r1-job.json`, clean at `c2116a1`), and `scripts/verify_update_url.py` proves the same cycle over a real TLS server with verification on, where the successor's new `about` command answers exit `0` after the update and `9` before it ([update-url-proof-r1.json](update-url-proof-r1.json), `runs/update-url-proof-r1-job.json`). [RELEASES.md](RELEASES.md) section 9 makes a GitHub release the channel - `.../releases/latest/download` is the feed and the wheel is installed by its URL - with `scripts/github_release.py` attaching the assets after a size and digest check and the trust rules for a private CA. `0.5.3` is the first published release, and `scripts/verify_release_feed.py` reads it from the real address over the public certificate: feed and served wheel digest equal, the documented install, and `update --check` reporting `up-to-date` ([release-feed-check-r1.json](release-feed-check-r1.json), `runs/release-feed-check-r1-job.json`, clean at `6d469db`).

**Gate receipt:** `runs/suite-checkpoint-r124-job.json` - the pass this page is committed with, at the head that carries the EXP-179 to EXP-182 verdicts; it replaces `runs/suite-checkpoint-r123-job.json` (`3,945` tests in `580.644` s at a peak of `1,226,620,928` B, clean at `8d7ceff`) only because `scripts/exp182_accept_calibration.py` did not exist when that pass ran. It replaces `runs/suite-checkpoint-r122-job.json` (`3,945` tests in `518.334` s at a peak of `1,224,708,096` B, clean at `cd8d9c1`) only because `scripts/exp181_role_slots.py` did not exist when that pass ran. `-r121` failed on these two guards alone (`3,945` tests in `571.797` s at `ee0cfde`). `-r119` failed only on the EXP-178 kill's missing numeral, and `-r118` on the three guards this pass then repaired; `-r117` passed `3,945` tests before EXP-176 and EXP-178 added their instruments. The instrument's own gate is `runs/exp175-panel-box-r3-job.json` (`passed`, `184.49` s, clean at `a9c861b`), which reproduces EXP-171's `7`/`13`/`3` exactly. `-r110` passed `3,945` tests before the cardinality rule. `-r99` passed `3,898` tests at `fcc5615`. `-r89` passed `3,890` tests at `e2f1d05`, the head that carried the panel read before it admitted. `-r87` passed `3,877` tests in `546.028` s at `1be8936` before the panel reader existed, and `-r88` was lost when the host restarted mid-run, leaving its receipt unfinalised.

History, every receipt retained: `-r114` was lost when the runner restarted mid-run and left its receipt unfinalised, `-r115` failed only on the phrase `(forty-three)` this page had moved, `-r116` failed only on `(forty-five)`, and both items returned; `-r100a` failed only on this page's own length guard (the new paragraph took it to `414` lines against `400`, and the paragraph was cut), `-r76` was cut short by the host going offline and `-r77` failed only on this page's old `r76` citation, `-r50` was refused at admission (V-030, a relative child executable with forward slashes), `-r51` and `-r52` were cut short by runner restarts, `-r64` failed on the three guards EXP-164's recording then repaired, `-r66` failed on the two archived-verdict phrases the shortened checkpoint list then restored, `-r67` and `-r68` are the EXP-165 checkpoints, `-r69` closes the final head, `-r53` failed on the
three guards this pass then repaired, `-r54` failed only because the page still cited `r53`, `-r57` failed on twelve guard tests (an edit replaced the checkpoint list they pin, and the page was
repaired rather than the tests), `-r58` was killed by its own launcher's pipeline (V-387), `-r59` failed only on the two receipt guards because the page still cited `r56`, and `-r60` failed on the
four receipt names this line had shortened; `runs/suite-checkpoint-r49-job.json` passed `3,781` tests in `373.207` s at `d6d50ae` with `git_dirty: false`. Earlier passes, all retained as the record of
their repair: `runs/suite-checkpoint-r48-job.json` passed `3,770` at `94542be`, `-r47` to `-r44` passed before it, `-r43` failed on one guard alone (a literal cell-map slice in
`scripts/exp155_abstention.py`), `-r42` and `-r40` passed, `-r41` was refused at admission by the V-030 path rule so no receipt of that number ran a test, `runs/suite-checkpoint-r39-job.json` failed
only on the two receipt guards (because `scripts/exp153_composition.py` moved after `r38`'s head), `runs/suite-checkpoint-r38-job.json` passed `3,675` at `a2a9974`,
`runs/suite-checkpoint-r37-job.json` passed at `bb73c6b`, `-r36` failed on eight guard tests (an edit dropped the `r34` entry they pin), `runs/suite-checkpoint-r35-job.json` passed at `62b0921`,
`runs/suite-checkpoint-r34-job.json` passed at `a0487a6`, `runs/suite-checkpoint-r23-job.json` passed at `183a579`, and `-r33` down to `-r8` are all retained under the same name and each records its
own repair in [BUG_LOG.md](BUG_LOG.md); `-r5` was refused by the host guard (`memory_pressure`, exit `125`) and `-r6`/`-r7` were stopped by a runner restart.
