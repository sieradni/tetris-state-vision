# Core goals for Tetris State Vision

Owner: **sieradni**. Project: **tetris-state-vision**. Handoff: **2026-10-30**.

## The outcome we want

Build an independent model that reads a Tetris screenshot and returns the
image-supported game state accurately enough for thin solver/bot adapters.
The model should learn the task jointly. It must not depend on the neighboring
`tetrguide` repository, its screenshot parser, or a separate detector/palette
parser at inference time. Scratch training is a first-class candidate.

**This is an unfinished research project. There is no validated complete
screenshot parser or release-quality model yet.** Existing working code and
green integrity/resource tests are foundations, not proof of model accuracy.

**Owner direction (2026-12-16): the top priority is accuracy on real screenshots.**
Real Tetris screenshots are almost always clean, perfect-quality images with no
rotation. Clean, unrotated accuracy comes before work on rotation, blur, low
resolution or heavy distortion. Core accuracy covers the locked board, including
floating cells and garbage, the queue, the hold, the active piece and the ghost.
Real screenshots may be used for testing. An agent that can view an image may read
the expected output (occupied cells, floating cells, queue, hold, active piece,
ghost) directly from the real screenshot and record that the expected output was
read from the image.

## Requirements and acceptance

| Goal | What must be true before it is considered met |
|---|---|
| 1. Faithful state and uncertainty | Bottom-first board coordinates are consistent throughout. Locked occupancy, active piece and ghost are independent. Unknown cells/components stay unknown; they are never silently empty. Predictions cannot erase stack cells using a guessed active/ghost footprint. Equivalent pixels with different hidden states produce the same image-supported uncertainty. |
| 2. Complete visible state | Read locked cells and supported types, board geometry, active and ghost type/pose, visible queue order and hold. Preserve unknown middle queue positions and unobserved ends; do not infer hidden queue length. Associate components with the correct board when multiple boards/panels appear. |
| 3. A learned image-to-state model | Model inputs are pixels and validity masks. Labels or oracle geometry never enter ordinary inference. Train/evaluate the complete joint task. Compare scratch, compatible pretrained initialization and a direct decoder using controlled data/splits/budgets; do not select an architecture from a short or underfit pilot. |
| 4. Credible data | Expand layouts, scales, skins, backgrounds, densities, positions, crops, occlusion and transitions. Re-observe synthetic labels at the final rendered/captured scale. Real labels require permission, independent review and honest session/ancestry/family grouping; related frames must not leak across splits. |
| 5. Demonstrated learning | Meet declared joint training-fit diagnostics and show performance on independent development populations. Report exact boards and complete component states, misses, false positives and type/pose errors. Low loss or high average empty-cell accuracy is insufficient. Diagnose failures before extending runs. |
| 6. Real-image release gate | At least **95% exact complete state on the readable real population**, with abstentions counted as failures. That population has no per-cell labels and none will be commissioned, so [DIRECTION_REVIEW.md](DIRECTION_REVIEW.md) splits the claim: certify 95% on the 328 held-out synthetic cases and record real plausibility/coverage on the 166 captures; never assert the real 95% number. Report population definitions, sample/group counts, uncertainty intervals appropriate to dependencies, calibration and risk/coverage. Separate ambiguous, unsupported and no-board populations. A synthetic fit does not meet this gate. **Readable** is defined per client by an identifiability audit ([DIRECTION.md](DIRECTION.md) section 1): entries the pixels do not determine are `unknown` and are scored as failures, and the audit may not be redefined after a measurement. **Owner direction (2026-12-16):** real screenshots can be used for testing, and an agent that can view an image may read the expected output directly from it. |
| 7. Usable, bounded runtime | Verify exported-artifact prediction parity and measure CPU latency and peak memory on named hardware. Declare deployment latency/memory budgets before judging them; product budgets remain to be agreed. Retain review/unsupported decisions until quality is validated. Add thin solver/bot adapters without a parser dependency. |
| 8. Reproducible delivery | Pin source/configuration/weights/data identity, retain honest complete/partial statuses and raw receipts, verify recovery and resource limits, and keep tests/docs current. A contributor must be able to reproduce each claimed result from its named artifacts. |

**2026-12-02:** the owner answered the `166` captures **no**, so the real-capture half of goal 6 is
closed rather than deferred: Step 3a, M3's real-image items 4-5 and P4's real-capture measurement are
closed, and no real-domain or `95%` real-population number will be claimed. The release surface is the
readable read with abstentions counted ([READ_TOOL.md](READ_TOOL.md)).

**2026-12-16 (supersedes the 2026-12-02 refusal for testing):** the owner set the top
priority to accuracy on clean, unrotated real screenshots and reopened the real
screenshots for testing. An agent that can view an image may read the expected output
from a real screenshot (occupied cells, floating cells, queue, hold, active piece,
ghost) and compare the parser's output to it. The goal-6 gate text and the rule that a
synthetic fit alone does not meet the gate are unchanged.

**2026-12-04:** EXP-125 declares the read wall in the gate's currency (best granted point
`0.000833333` against the `0.000780200` admission; frame requirement `0.064041` cells against the
stage's `0.159682` median), and EXP-127 measures the reviewer-record channel at `+0.016135` F1 for
`96` cells against the `0.020` floor. There is therefore no admitted accuracy route on this read
family except a per-client column-`4` refit, and the record refuses it as a claim (addendum eighty-one); the release deliverable is the
readable read with abstentions counted ([PLAN.md](PLAN.md), [DIRECTION.md](DIRECTION.md) addendum
seventy-nine).

**2026-12-05:** the frame is measured on the owner's captures and its repair is now a read input
(EXP-129 `2.843` cells, EXP-131B `2.986` -> `1.172` on held-out captures, EXP-134). At the six
declared real-match clients the frozen read reads `0.371085` per-cell F1 at its own frame and
`0.506048` at the transferred correction over `240` boards (`+0.100004` on the held-out clients),
with `0` exact boards, and the *exact* frame reads worse than the corrected one, so condition 1 is
not met by a more accurate frame alone. The abstention half is refused (the margin's AUROC for the
read's own error is `0.142212`), and EXP-155 then refused the margin as a refusal rule at its own
bar (`0.881x` the random control's settled error at `10%` refused, bar `0.80x`, while capturing
`2.096x` its share of the wrong cells), so "unknown is not empty" still has no instrument and the
released document still settles every cell. The `166`
captures remain **no** for occupancy and no real `95%` number is claimed.

**2026-12-05 (EXP-135):** the occupancy head is now measured at the frame EXP-134 admitted, and it
does not reach its ceiling. On the `120` held-out boards it reads `0.455638` pooled at its own frame,
`0.542272` at the transferred correction and `0.522488` at the exact frame, reproducing EXP-132's
per-board figure at `0.0`; its label-chosen bound at the corrected frame is `0.555290`, `0.307347`
below `0.862637`, and no crossing of any arm reaches the `5%` per-cell error that ceiling's
definition assumes. The correction helps (`+0.086634`, the card's `help` verdict), the exact frame
improves the median board while collapsing one client, and the head's own per-cell error barely
moves (`21.7042%` -> `21.2500%`), so accuracy at this point is a property of the read and not of the
frame. No real `95%` number is claimed and the `166` captures remain **no** for occupancy.

**2026-12-05 (EXP-136):** the exact-frame contradiction is resolved as arithmetic plus skin, and no
frame ordering is claimed. The exact frame wins `65` of `120` boards and the best median
(`0.577352`), but `40` fourwide boards collapse (`0.061072` median) and the linear mean falls to
`0.438463`. At the true pitch a fourwide cell's interior is flat (`0.64` grey levels occupied against
`1.03` empty) where the other two clients show `12.50x` and `9.22x` the structure, and the head's
ranking follows the pixels (`0.598` logit AUROC against `0.936`/`0.941`), so the read is
appearance-bound rather than frame-bound on that client and pooled frame means are not a frame's
value.

**2026-12-05 (EXP-137):** the candidate refusal signal is refused and the refusal gap is now a policy
question. Against a bar committed with the instrument, the interior-structure signal scores a pooled
AUROC of `0.5412` for the read's error but a median per-board `0.4760` (below chance) and trails the
shipped margin by `0.2755`, and its heading flips between frames, so it tracks boundary straddle
rather than uncertainty. The margin's recorded `0.142212` turns out to be its correctly-oriented
`0.8578` inverted: the read already ranks its errors (`0.8167` pooled, `0.8371` median per board),
and what fails is the abstention policy (`0.4556` -> `0.4470` at the shipped frame). No real `95%`
number is claimed and the `166` captures remain **no** for occupancy.

**2026-12-06 (EXP-138):** the refusal rule is refused, and the board's surface - not the refusal - is
what carries recoverable information. Against five bars committed with the instrument, deciding the
refused decile from each column's surface gains `+0.020101` pooled but `+0.010173` at the board
median, `+0.006872` at the exact frame, and trails the same constraint applied to every cell by
`0.028650`, so it is refused on three of five. The refused cells do carry `+9.5` points of hit rate,
but the monotone column fit gains `+0.048752` (`0.504390`) with no refusal at all, and it is false on
`71` of `120` boards, so it is a teacher for a learned read-out rather than a rule.

**2026-12-06 (EXP-139):** the surface projection's gain is refused to a learned read-out, and the
refit's loss is cross-client transfer. Against five bars and four gate constants committed with the
instrument, a refit of the checkpoint's own `Linear(64, 1)` head - fitted on the three training clients
against the projection's decisions, with the surface family at fit time only - reads `0.403824` pooled
against the teacher's `0.504390` and the shipped head's `0.455638`, with a median board gain of
`-0.097569`, `24` of `120` boards improved, every client negative and the exact frame `-0.059130`: five
bars missed. The control separates the causes: `0.716810` on its own `180` fit boards, `0.295807` held
out, so the refit loses its clients and not its targets.

**2026-12-07 (EXP-152):** the labels-free direction is stationary under a discriminative criterion. Entropy
minimisation of EXP-146's cluster discriminant at fixed norm with a balanced prior accepts no step for `fourwide` at
the granted placement (`0.034873` -> `0.034873`, `0.000°`) and `0.10°` at the shipping frame, while its intercept
costs `0.022` pooled and every client; all three claims are refused and the attribution is `refinement-stalls`. Three
label-free criteria - hard partition, soft partition, entropy - now fail on the same cells, so the next card tests
whether the surface constraint and the cluster orientation compose.

**2026-12-09 (the open read terms, re-derived from EXP-143/144/145):** both are transfer on one client, not
information. `fourwide`'s projection margin (`0.401248` against the `0.424819` bar, `0.003571` below the teacher's
`0.404819`) sits `0.218038` under that client's own-row bound at the shipping frame (`0.642857` median, `0.651107`
pooled, the same in every seed), so the shortfall is the cross-client fit and not the features; the exact frame's gap
is `0.006238`/`0.004231` under a `0.542488` bar in two of three draws, with that client at `0.0` in all three and
the arm's own range `0.010447`, so it cannot be decided by another block. Neither term moves a gate - the projection
ships nothing and the exact frame is not computable at inference - and the mechanisms that could move transfer are
spent (EXP-145's fit-side restriction, EXP-151's capacity, EXP-146 to EXP-153's labels-free repair) while transfer
saturates at `540` boards of these clients (EXP-140). No read card on either is admitted; the standing deployable
read stays `0.540030` (DIRECTION addendum eighty).

**2026-12-13 (EXP-170 - the hold reads by the same silhouette, and both state terms hold every held-out client):** the
granted hold panel now has a read that names all three held-out clients. The renderer was checked first - `_draw_hold`
draws `_mini_icon` at rotation `0` in the same `4*icon` by `2*icon` crop, one slot, with `EMPTY` text when nothing is
held - so EXP-169's instrument applied unchanged, plus one declared rule (a hold is a piece when its own
background-removed ink covers at least `0.10` of the crop). All nine gates held, the incumbent among them: the refitted
grey-level read reproduces EXP-164's `240`/`0`/`158`, and the silhouette reads `240` of `240` on each held-out client with
empty recall `61`/`61`, `53`/`53`, `55`/`55`. The paired gain is `0.000000`/`+1.000000`/`+0.341667` and **`+0.447222`**
pooled - `398` of `720` to `720` of `720` - against the card's `+0.20` bar. Nothing ships: the frame stays granted and
`0.455638`/`0.540030` do not move (`hold-reads`). Report `docs/exp170-hold-silhouette.json`; job
`runs/exp170-hold-silhouette-r1-job.json`.

**2026-12-13 (EXP-169 - the queue term gets a mechanism that reads every held-out client):** the granted queue panel
now has a read that holds all three held-out clients. The pilot measured it first (`72` of `72` slots on six clients,
`docs/exp169-shape-pilot.json`), and EXP-169's block then read `2,880` of `2,880` held-out slots at `1.000000` and `240`
of `240` joint-exact boards a client, with all eight admission gates green. On the same crops EXP-165's grey-level read
reproduces its published `1,200` of `1,200`, `0` of `720` and `585` of `960` (`0.609375`), so the paired gain is
`0.000000`/`+1.000000`/`+0.390625` and `+0.380208` pooled against the `+0.020` floor. The mechanism is the icon's own
silhouette on the renderer's declared `4`-by-`2` grid at rotation `0`; it fits nothing, it is an instrument, and the
frame stays granted, so nothing ships and `0.455638`/`0.540030` do not move (`silhouette-reads`). Report
`docs/exp169-silhouette-slots.json`; job `runs/exp169-silhouette-slots-r1-job.json`.

**2026-12-11 (EXP-165 - the queue panel closes like the hold, and the granted box is now the ceiling):** the last
unread state term was scored against the world's own queue with all seven admission gates green. `fourtris` reads
`1,200` of `1,200` slots (`1.000000`) and `240` of `240` boards joint-exact against a `0.155833` majority baseline;
`blueprint` reads `585` of `960` slots (`0.609375`) and `17` of `240` joint (`0.070833`); `fourwide` reads `0` of `720`
and `0` of `240`, the same palette limit EXP-136 and EXP-164 measured. Both claims are refused (`queue-fails`), and the
census is tighter than the hold's: the corpus's ink rule calls every `blueprint` slot `unknown` (known fraction `0.0`)
and `628` of `fourwide`'s `720` (`0.127778`). Occupancy, hold and queue now each have a measured granted-box figure, so
the next object is panel detection, and behind it a silhouette-declared icon truth. Nothing ships. Report
`docs/exp165-queue-panel.json`; job `runs/exp165-queue-panel-r1-job.json`.

**2026-12-11 (EXP-164 - the hold term is readable on one held-out client and hidden on two):** the release gate's
hold component was scored against the world's own held piece for the first time, at the client's granted panel box,
with all six admission gates green. `fourtris` reads `240` of `240` boards exact (`1.000000`, empty `61` of `61`)
against a `0.254167` majority baseline; `blueprint` reads `158` of `240` (`0.658333`, every empty board right, pieces
`103` of `185`); `fourwide` reads `0` of `240` with a structureless confusion table - its palette's grey levels do not
separate the pieces, the same content limit EXP-136 measured. Both claims are refused, the determination is
`icon-fails`, and the census names the binding limit: the corpus's ink rule marks the held piece `unknown` on `185` of
`240` `blueprint` boards (`77.083%`) and `152` of `240` `fourwide` ones (`63.333%`), so `all_three` exact is
unreachable by label on `2` of `3` held-out clients whatever a read does. Nothing ships; the released read still
settles `0` holds.

**2026-12-11 (EXP-163 - the per-client weight is not predictable either, and the axis closes):** a weight chosen per
client cannot be predicted from the training clients at this design. On `240` fresh boards per training client the
declared ladder reads `0.678908`/`0.716117`/`0.731071`/`0.738278` (`singleplayer`),
`0.653454`/`0.684571`/`0.693605`/`0.702703` (`tetra-league`) and `0.614144`/`0.644615`/`0.650203`/`0.669782`
(`quickplay`) at `w = 1/8/16/32`: every curve rises monotonically to its top, so all three optima are `w = 32`, and
the top two rungs are `0.007207` and `0.009097` apart - under the card's `0.018860` - for two of the three. The
declared nearest-client rule therefore gives `w = 32` to all three held-out clients (`blueprint` `+0.007806`,
`fourtris` `+0.018544`, `fourwide` `-0.074419` against their own `w = 8` medians), both blind claims are refused and
the determination is `rule-uniform`. The rule is exact where the training population speaks (`fourtris`'s and
`blueprint`'s label-chosen rung is also `w = 32`) and silent where it does not (`fourwide`'s is `w = 1` at `0.507065`,
`0.181483` above the pick). With EXP-162's closed window this is the axis's second independent mechanism, so the
per-client object closes as a measured wall. Nothing ships (DIRECTION addendum ninety).

**2026-12-10 (EXP-162 - the single global weight's window is closed):** no global weight holds the three held-out
clients at once. On the same `1,440` boards as EXP-161, with all eight gates green, `w = 16` clears the pooled bar
(`0.576232` against `0.567537`) and both same-kind holds (`blueprint` `0.695652`, `fourtris` `0.705214`) but moves
`fourwide` `-0.034253` against its `+0.020` direction check, and `w = 32` repeats it (`0.573490`, `0.697461`,
`0.709677` against `fourwide` `0.325581`, `-0.055081`). Raising the weight from `w = 8` lowers the pooled read and
`fourwide` monotonically while raising `fourtris` monotonically, and `fourwide`'s paired mean changes sign between
`w = 8` (`+0.021999`) and `w = 16` (`-0.029536`), so the two constraints' windows do not overlap, nothing is
selected and the determination is `weight-window-closed`. Both new rungs also lose per board (`-0.020729`,
`-0.029243` against `0.015028`, `0.014683`) while clearing the pooled bar, so the pooled gain remains a large-board
effect. One axis is closed, not the programme: the next card predicts a per-client weight from the training
clients' optima and applies it blind to a held-out client. Nothing ships (DIRECTION addendum eighty-nine).

**2026-12-09 (EXP-161 - the client unit is decided, and it is a trade, not a rule):** the union's pooled gain survives a
population priced for it, and no weight read holds the three held-out clients together. EXP-161 read `w = 8` on
`1,440` boards (`480` per client, resolving `0.012946`/`0.013044`/`0.040271`) with all seven gates green: pooled
`0.578746` against the same run's reproduced same-kind refit `0.537537` (`+0.041209` over a `+0.030` bar),
`blueprint` holding at `0.689655`, `fourtris` short of its floor by `0.005965` and `fourwide`'s direction short by
`0.000663`. The paired means are separable on both sides - `-0.017205`/`-0.026993`/`+0.021999` at `w = 8` and
`-0.032723`/`-0.051112`/`+0.116053` at `w = 1` on the same boards - so the two goals are opposed at both ends of the
spent curve and the determination is `client-unit-effect`. The pooled board mean (`-0.007400` against `0.014678`)
says again that the cell-pooled gain is carried by the largest boards. The next card reads the two unread rungs
(`w = 16`, `w = 32`) at this population to decide whether any single global weight holds all three clients, or
whether that axis is a measured wall. Nothing ships (DIRECTION addendum eighty-eight).

**2026-12-09 (EXP-153):** the labels-free line closes on one signal. EXP-138's contiguous-column constraint applied
to EXP-147's selector map reads `0.545244`/`0.544633`/`0.550816` pooled at the shipping frame against the selector's
`0.526658`/`0.523095`/`0.531066` - increments `+0.018586`/`+0.021538`/`+0.019751` - so the `0.020` floor is cleared
in one seed of three and the attribution is `same-information`; the client hold is met in every seed and every gate
reproduces. A map that already carries the orientation gains less than the programme's own floor from the
constraint, so the two label-free terms are one information, the arm ships nothing, and the standing deployable read
remains the truth refit's `0.540030`.

**2026-12-09 (the re-priced bar is cleared at the pool and missed at a client):** the re-priced union is measured and
half-decided. EXP-160 doubled the deciding population to `720` boards - which resolves `0.023062` - and re-priced
the pooled bar from `+0.050` to `+0.030`, naming the bar it replaces. All six gates held, including EXP-159's
control at `w = 1`. The pooled component now clears at every declared rung: `0.581149` (`+0.044777`, `w=8`),
`0.579549` (`+0.043177`), `0.576536` (`+0.040164`) against the re-fit's `0.536372`, so the pooled union gain is real
at a decidable bar. The compound is still refused, by exactly one client at each rung: `blueprint` by `0.008985` at
`w=8`, `blueprint` and `fourwide` at `w=16`, `fourwide` by `0.022589` at `w=32`; the curve is also monotone
downward. The board unit explains it: paired means are `+0.011702`/`-0.002977`/`-0.014783`/`-0.023833` against a
`0.020734` resolution, so the pooled gain is carried by the largest boards rather than the average one, and the only
separable board-level move is negative. At `w=8` the separable client moves are both losses. The undecided part is
the client unit (`fourwide` resolves `0.054`-`0.060` at `240` boards), so the next card widens to `1,440` boards at
`w = 8`. Nothing ships (DIRECTION addendum eighty-seven).

**2026-12-09 (the weight walks the trade curve, and the bar is now the binding term):** the mixture's balance is
measured and refused. EXP-159 moved nothing but the declared weight on the same-kind cells (`w in {4, 16, 64}`,
`w = 1` a bit-identical control that reproduced EXP-158's rung to the last digit), on a `360`-board population that
resolves `0.032613`, and its six gates all held. The two goals cross exactly as the prior cards priced them:
`fourtris` recovers `0.653125` -> `0.673333` -> `0.690590` -> `0.700769` and `blueprint` `0.647854` -> `0.649906` ->
`0.679768` -> `0.697051` while `fourwide` decays `0.543293` -> `0.484549` -> `0.404659` -> `0.358082`. No rung meets
all four components - the best reads pooled `0.578066` against a `0.583645` bar, `blueprint` misses its hold by
`0.000760` - so the pre-registered rule picks no weight and the claim is refused; the curve is not monotone either.
The pooled move across the ladder is `+0.044421`, the largest in this line, but no rung's paired board mean clears
the arm's `0.026196` except `w = 64`'s `-0.027046`, which is separable and the wrong sign, so there is no pooled
weighting effect. At `w = 16` only `fourtris` moves beyond its own noise. The binding term is the bar, so the next
card re-prices it on a `720`-board population at `w = 16`. Nothing ships (DIRECTION addendum eighty-six).

**2026-12-09 (the mixture keeps the corpus's client and loses the same-kind two):** PLAN step 1b's last form is
measured and refused, and the trade is now exact. EXP-158 fitted one head on both populations at once (`540`
same-kind boards plus `0`/`2,160`/`6,912` corpus cases = `540`/`2,700`/`7,452` fitted boards), reproducing the
deployed `0.455638` and the record's `0.540030` first. Because the `120`-board arm resolves `0.059250` and no union
can reach that, the card **widened the deciding population to `240` boards**, which resolves `0.041909`, and put
every bar above that number. On those boards the reproduced same-kind refit reads `0.535136` and the largest union
`0.573090` (`+0.037955`, short of the `0.050` bar): `fourwide` `+0.213002` clears its bar by `0.163002`, while
`fourtris` `-0.053662` and `blueprint` `-0.049198` miss their `0.020` holds. Both claims are refused, the pooled
delta is inside the arm's own `0.039942` (`statistical-artifact`), and the per-client test separates `fourwide` and
`fourtris` but not `blueprint`. The reading is structural: the corpus is `92.8%` of the fitted design, so the
same-kind boards cannot hold their own clients. The next card is a **declared weight on the same-kind cells** at a
bar above `0.039942`. Nothing ships (DIRECTION addendum eighty-five).

**2026-12-09 (the corpus's kind reallocates the read, and the mixture is the next question):** PLAN step 1b's
corpus-kind half is measured and refused at its bar, with an informative mechanism. EXP-157 fitted the truth-refit
head on `6,912` cases of the declared `v4b` corpus (`2,304` training groups at all `3` views, nested
`540`/`2,160`/`6,912`), reproducing the record's `0.540030` and the deployed `0.455638` first. The ladder reads
`0.547452`/`0.558326`/`0.564779` - monotone in cases and above the record, the opposite of EXP-156's size ladder -
but `0.025251` short of the card's `0.050` bar, with the board median `+0.014226` and two client medians short.
The client split is the finding: `fourwide` `+0.166060` (the client EXP-145 found anti-ranked under a same-kind
fit) bought by `fourtris` `-0.049321` and `blueprint` `-0.028379`, a trade whose paired spread `0.229771` makes the
`120` boards resolve `MDE 0.059250`, so the card's own rule returns `statistical-artifact` and the pooled gain is
not a claim. All three rungs converged in `10` Newton steps, so it is not a fit-budget artifact either
(DIRECTION addendum eighty-four). The fit population is now closed in both forms; the next card is their **union**,
which must hold the two same-kind client medians and the corpus's `fourwide` gain. Nothing ships.

**2026-12-09 (the fit population's size is closed, and the next question is its kind):** PLAN step 1b's scale-up
is measured and refused. EXP-156 fitted the truth-refit head on `540`, `1,620` and `3,240` boards, nested and on
a fresh draw, reproducing EXP-143's `0.540030` before any rung was read: the ladder reads
`0.532202`/`0.532285`/`0.529895`, every component of the claim is below the `0.590030` bar, and the largest rung
costs `0.0023` against its own `540`-board rung while a plain re-draw of the same recipe moves the read `0.0078`.
All three fits converged in `10` Newton steps and the training F1 falls with the population, so this is a
representation bound and not a fit-budget artifact: more boards of the same distribution add no signal the read
can use. With EXP-116's decoder-path ladder measuring the same shape, the fit population's **size** is a wall at
two independent read-outs (DIRECTION addendum eighty-three). What is untested is the *kind*: step 1b's declared
`20,736`-case `v4b` corpus, with its `20` configurations and its held resolution band, is the next card. Nothing
ships and the deployed read stays `0.455638`.

**2026-12-09 (the fork is taken, and the release read is now scored):** the fork addendum seventy-nine left is
closed on the readable read, not on the refit: EXP-037/038's rule makes the per-client column-`4` refit a fit on
the client it decides, so it cannot be a held-out-client claim and moves no gate (DIRECTION addendum eighty-one).
The release surface then gets its first score. EXP-154 read the `120` held-out boards with the tool's own document
at each artifact's own frame, refusals counted as failures: the packaged read reproduces the instrument's
`0.455638` to the last digit (`0.4556379977009091`), `m20` reads `0.483523`, both read `0` exact boards with all
`24,000` cells settled, and neither settles a queue slot or a hold (`0` of `480`, `0` settled), so `all_three`
exact is `0` - the complete-state terms are measured zero rather than unmeasured. Typed cells are `40` of `1,004`
and `51` of `1,269`. The document still says `needs_review`, no field it writes is an accuracy claim, nothing
ships differently, and the `166` remain **no**.

**2026-12-06 (EXP-151):** read capacity is excluded as `fourwide`'s limit. A three-width nonlinear read of the
same frozen `64` features, fitted on the client's own labels and scored out-of-fold, reads `0.954907`/`0.953799`/
`0.954115` against the `0.955133` bound and never above the linear read's `0.957051`; with the partition already
excluded, the remaining term is where the map is fitted. The next card is an in-domain, label-free discriminative
refinement.

**2026-12-06 (EXP-150):** the partition is excluded as the explanation of `fourwide`'s `0.494` read. A
soft-EM mixture with the same rule and a `39%`-rotated discriminant moves the read `+0.005618` where the bar was
`0.020`; the specialised clients, the trade and the commitments are unchanged and the granted-placement read
rises `0.003697` to `0.722227`-class. The remaining gap is the feature against the linear read-out.

**2026-12-06 (EXP-149):** the selector question is settled positively. A per-client commitment on the
threshold-free score correlation holds the specialised clients (`0.638`/`0.657` shipped) and reorients
`fourwide` (`0.493983`-class pooled, `0.519566` median, AUROC `0.850461`-class) in all three seeds, lifting the
granted-placement pooled read to `0.718530`-class - the best in this line - inside the `0.020` trade. All three
claims met. The remaining gap is the partition: `0.494` from an unsupervised split against `0.955` from
labels.

**2026-12-06 (EXP-148):** the per-client label-free choice is measured and refuted at its statistic. All `18`
cosines between the source direction and the client's cluster direction are positive, so the selector committed
every client to the soft map and the arm reproduces EXP-147 exactly - claims (1) and (3) met, (2) refused, with
`fourwide` still at `0.002099`-class. The negative result is banked with its reason (shared bulk direction, sign
uninformative, magnitude ordering frame-dependent) and with the contrast normalisation that does separate the
cases already measured: `0.194816`-class against `0.997`-class.

**2026-12-06 (EXP-147):** the soft rule is measured and split. A KL-anchored source-preserving adaptation
holds the shipped frame inside the `0.020` trade (`0.526658`/`0.523095`/`0.531066`, losses `0.013372`-class)
and keeps `fourtris`/`blueprint` at `0.638`/`0.657`, but reads `fourwide` at `0.002099`-class with AUROC
`0.194816`-class - no reorientation. Cost claim met, mechanism claims refused. The direction-repairing and the
calibration-preserving rules are now measured on separate arms, so the open object is a label-free choice
between them per client, not another single map.

**2026-12-06 (EXP-146):** the inverted orientation is a labels-free property of the unlabelled geometry. A
two-cluster self-labelling rule oriented by the source class means takes `fourwide`'s granted-placement AUROC
to `0.850461`-class and its read to `0.493983`-class pooled / `0.519566` board median with no target label,
against the `0.955133` bound - claims (1) and (2) met in all three draws. Its cost is refused: at the shipped
frame it reads `0.495264`-class, above the shipped head but `0.037`-`0.045` below the truth refit, and it
flattens the two specialised clients. The truth refit stays the standing read; nothing undeployable is
credited and no bar moved.

**2026-12-06 (EXP-145):** `fourwide`'s exact-frame zero is now a measured fit limit, not a data limit. The
head's AUROC for that client at the granted placement is `0.5797` (bar `0.520`) with `1.124` SD separation,
and a map on the client's own rows reaches `0.955133` pooled / `0.964071` board median against `0.9402`/
`0.9711` for the two clients already read at `0.90`/`0.87`; the cross-client map's own AUROC there is
`0.186050`/`0.175564`/`0.173580`, i.e. inverted. The margin-restricted repair buys `0.18`-`0.28` of that client's exact-frame F1 at
`0.07`-`0.12` of shipped-frame F1 and is refused. Nothing undeployable is credited and no bar moved.

**2026-12-06 (EXP-144):** the frame split is measured, not mysterious. The standardisation/V-365 install
candidate is excluded (raw-coefficient fit identical to `truth` at both frames); mixing the fit across both
pixel placements recovers the pooled exact frame by `+0.065959`/`+0.090930`/`+0.082481` and the board median
by `+0.297456`/`+0.313986`/`+0.288892`, while taking `fourwide` to `0.0` there and costing
`0.023912`/`0.022942`/`0.015902` of shipped-frame gain. No shippable read-out holds both frames; the exact
frame is a diagnostic. No surface rule, threshold, per-board adjustment or column offset enters inference.

**2026-12-06 (EXP-143):** three paired fit draws settle the truth refit. At the shipped frame it clears the
shipped head on pooled F1, the board median and every client's median in all three draws
(`0.540030`/`0.534399`/`0.532207` against a `0.475638` bar), with a seed spread of `0.007824` against an
effect of `+0.077`..`+0.084` - banked. At the exact frame it reads `0.470291`/`0.455766`/`0.455776`
against a `0.542488` bar and loses to the shipped head, and the projection's margin is refused in every
draw on `fourwide` (`0.401248`/`0.404830`/`0.390751` against `0.424819`) - not banked. No tested form holds
both frames. No surface rule, threshold or per-board adjustment enters inference.

**2026-12-06 (EXP-142):** the truth-target refit is the record's first deployable read to clear the
shipped head by the `0.020` floor - pooled `0.540030` against `0.455638`, board median `0.616516`, every
client's median up (`+0.267801`/`+0.051635`/`+0.184281`) - and it still refuses the projection's bar
because `fourwide` reads `0.401248`, `0.003571` below the projection's `0.404819` where `+0.020` was
required. Its gain reverses at the exact frame (`0.470291` against `0.522488`) while the structural refit's
does the opposite (`0.534769`/`0.486124`), so the gain is frame-specific and no frame ordering is claimed.
The card's claim is met; the programme's adoption needs the three-seed paired block. No surface rule, no
threshold and no per-board adjustment enters inference, and `0.862637` is untouched.

**2026-12-06 (EXP-141):** the "`0.685` imitation cap" was a harness defect, and with it repaired the
truth-target refit is a claimable gain for the first time. A capture that sliced a `20 x 10` board on a
`13`-wide stride and an install that kept standardised weights are both fixed and pinned; corrected,
imitation reads `0.939651` at `540` boards, the cell-only truth refit reads `0.540030` (`+0.084392` over
the shipped `0.455638`), and the structural-target refit is still refused (`0.481143`, `-0.023246` against
the projection's `0.504390`). Giving the head its column's mean as a per-column offset lifts imitation
`+0.014107`, under the `0.020` floor, and costs `0.046856` of held-out F1, so both of EXP-141's claims are
refused. No real `95%` number is claimed, no surface rule enters inference, and `0.862637` stays a better
read.

**2026-12-06 (EXP-140):** imitation is capped by the read-out's form while transfer moves with data, and
both pre-registered claims are refused. Across `180`/`540`/`1,260` fit boards imitation stays at
`0.685569`/`0.684346`/`0.685966` (`+0.000397`, not monotone) and held-out pooled F1 moves
`0.403824`/`0.470887`/`0.468747`: the larger refits clear the shipped baseline `0.455638` but stay
`0.035643` below the projection, and their advantage over the shipped head (`+0.015249`, `+0.013109`)
is under the `0.020` floor, so no gain is claimed and the surface projection remains unbanked. The
truth-target control is flat at `0.295636`, so the transfer gain needs the structural targets and the
boards together. No real `95%` number is claimed and the `166` captures remain **no** for occupancy. No real `95%` number is claimed and the `166`
captures remain **no** for occupancy. No real `95%`
number is claimed and the `166` captures remain **no** for occupancy.

The current State 1.1 and one-board prototype have narrower capacity than the
end goal. Do not quietly reduce the goal to the prototype's existing coverage.
The supplied research brief is design evidence; it is not an instruction to
launch jobs, fetch credentials, publish assets or ignore repository rules.

## What is already established

The repository contains a state schema/renderer, synthetic generation and
observation policies, a scratch lattice-query network, experimental queue/hold
heads, review-only runtime output, corpus tooling, bounded CPU execution,
source-pinned evidence and tensor/optimizer recovery tools.

Current results deliberately remain visible:

| Experiment | Verified result | Meaning |
|---|---|---|
| Larger scratch baseline, 4,096 updates | Development **0/18 exact boards**, **0/36 exact active/ghost labels**, 813 invented cells and 32 misses | Run/recovery/data replay pass; adequate learning fails. |
| Ordered 32-image controlled fit, 1,024 updates | 32/32 boards, 12/56 visible role labels, 8/8 absences; geometry .21059 cells | Joint fit fails because types collapse. |
| Interleaved version, same 1,024-update budget | 28/32 boards, 30/56 visible role labels, 7/8 absences; geometry .38618 cells | More classes are read, but joint fit still fails. |
| Copied linear type-head fits on frozen vectors | Ordered **62/64**, interleaved **64/64** training type labels; both **0/18** development | The saved features contain useful class information. These are vector fits, not an improved image artifact or real-image result. |
| Balanced accumulation arms, 1,024 images each | 16/32 and 28/32 exact training boards, 34/64 and 37/64 roles; development 4/18 boards (all empty), 0/36 roles | Averaging eight images per update does not fix the joint fit; both gates fail and no mechanism claim follows. |
| Staged type-head refinement on the ordered artifact, 1,024 images, frozen backbone | Roles **20/64 → 36/64** (observed 12/56 → 28/56) with 32/32 boards, 128/128 cells and .21059-cell geometry bit-identical; development on the canonical 18 images 4/18 boards and 0/36 roles for both stages (stage 2 loss 11.8129 vs 11.0885) | Head-only training recovers part of the gap to the 62/64 copied-head fit and then stalls; the 64/64 gate fails, so this lever is a measured negative. |
| First joint M3 fit, capacity 64, 128 updates | Training probes **0/9 exact boards**, **12/18 exact roles** (ghost 9/9, active 3/9), **0/9 exact readable components**; geometry 19.82 → 4.04 cells and loss 29.97 → 7.74; development **0/18 boards**, **0/36 roles** | Geometry and role structure train, but queue tokens (0/54) and hold identity (0/9) never leave their collapse while EOS/slot-status/presence are exact; the predeclared fit criterion fails. |
| Declared 4x identity-loss scale, same 128 updates, capacity 64 | Exact queue piece tokens **0/54 → 3/54** training and **0/90 → 9/90** development, hold **0/12 → 3/12** development, slot status still exact; fit gate still **0/9 boards**, **12/18 roles**, **0/9 components**, 3.83 cells; development EOS 15/15 → 3/15 | Identity learning is gradient-starved at the published scale, but the scale buys it at a measurable structural cost and still yields no readable component; the coefficient question is closed. |
| Shared identity read-out (cell-type classifier plus learned EOS), same 128 updates, capacity 64 | Exact queue piece tokens **0/54 → 9/54** training and **0/90 → 6/90** development, hold **0/12 → 3/12** development; but training presence falls 63/63 → 54/63, development EOS 15/15 → 13/15 and training roles 12/18 → **0/18**; fit gate still 0/9 and 0/18 boards, 0/9 and 0/18 components, 3.32 and 2.55 cells | Tying identity supervision into the cell classifier moves the sparse identity targets but buys no readable component and costs the role head, so this lever is a measured negative; the next lever is the input representation or the component targets. |
| EXP-014 template-appearance ensemble over EXP-010's answer-to-truth line, the same 32 held-out cases, no search, no training | The mean over `K = 1, 2, 4, 8` nested appearance draws of the truth state, identical geometry, with `K = 1` required to be the published single-draw instrument: aliased mean barrier **`2.2735` -> `2.2483`** (`2.0%` of the `1.2735` excess), **`0/12`** aliased cases at `1.05` in any `K`, `6` of `11` defined cases falling and `5` rising; pooled `1.5837 -> 1.5721` over `24` defined cases, both solved clients monotone (`1.000`) at every `K`; per-draw truth-residual CV `0.31%`-`2.31%` on the aliased client against `1.72%` / `3.46%` on the solved ones; line and `K = 1` identity deviations **`0.0`**; `6.655` s per case, `492` evaluations, `402,472,960` B peak | **`ensemble-inert` (`draw-noise-is-a-second-order-term`): the aliased ridge is not draw noise.** The estimator a single draw's sampling error would need removes `2.0%` of the ridge, and the draws barely differ inside that client's board (a flat, opaque, deterministic skin), so the ridge is state-independent appearance structure with a measured cause. Every appearance explanation for the client is now excluded (EXP-007, EXP-008, EXP-009, this card); what remains is the search and its `5.0` s budget, so the next step is the owner's: a larger declared registration budget or the coverage product. |
| EXP-013 raster-agreement acceptance over the candidate quads EXP-012 publishes, the same 32 held-out cases, no search, no training | Profile-only re-ranking of seven declared candidates per case (committed answer, consensus answer, five sweep landings, consensus landing, value landing, deduplicated), each scored under the terminal raster at `0.125` cell and a declared soft raster at `0.75` cell, the fine winner published only when the soft one agrees within `0.25` cell and the committed answer otherwise; accepted mean **`0.502`** cell (baseline `0.507`), p95 `1.567`, **`20/32`** inside `0.25` (`mobile_dark` `0.027`, `custom_same` `0.049`, `handheld_1bit` `1.276`), accept-all `0.530`, soft-only `0.479`, permuted control `0.517` (`20/32`), **blind control priced on the rule's own winner `1.410` with `4/32` inside `0.25`** (`3/10` / `1/10` / `0/12` by client), fidelity `4.9e-11` cell; the rasters disagreed in `8/32` cases (all eight on the aliased client) and the soft winner was nearer the truth in `4/8`; `0.718` s per case against `5.0` s | **`control-invalid`: the card's override fires, so no gate claim is published** - a blind constant raster reaches this campaign's bar on `4/32` cases by re-ranking a candidate set that contains the committed answer (three of the four are the blind raster ranking the answer first), against the declared cleanliness allowance of `3`, so the instrument's `20/32` cannot be separated from template-plus-answer. The corrected control also shows the gate is empty: the terminal raster prefers the committed answer over every published landing in `27/32` cases, the gate's answer equals the baseline in `30/32`, a permuted raster reproduces its bar count, and where the rasters disagree they point neither way (`4/8`). Registration stays unsolved and EXP-002 stays unstarted. |
| EXP-012 multi-start sweep with basin-consensus selection over the same committed answers, the same 32 held-out cases, no training | EXP-006's family, loss and box, five starts (the answer's centre plus `+/-2.0` cell per axis, straddling the `1.20`-cell ridge), chosen by the largest geometric cluster rather than the lowest residual, paired against the same sweep's lowest-residual landing; consensus mean **`0.625`** cell (committed `0.507`), p95 `2.248`, **`19/32`** inside `0.25` (`mobile_dark` `0.027` -> `0.110`, `custom_same` `0.060` -> `0.139`, `handheld_1bit` `1.281` -> `1.460`), control `0/32`, fidelity `4.9e-11` cell; the rules disagreed in `5/12` aliased cases and the consensus landing was nearer truth in `1/5`; at equal precision consensus `0.929` against value `1.135` pooled | **The search side is closed at the 5.0 s budget:** the coarse stage that finds basins is what leaves the narrow fine one, and the fine stage that would restore it costs more than the budget - the card's own P0 predicted this before the run and the receipt confirms it on all three clients. Popularity is a real but small selection signal (`-18%` pooled at equal precision, with a *higher* objective) and it inverts on the aliased client, so the next instrument must add information rather than starts. Registration stays unsolved and EXP-002 stays unstarted. |
| EXP-011 stronger-escape reading over the same committed answers, the same 32 held-out cases, no search, no training | Profile-only, the same `41`-point line and blind control, but the escape ring widened to eight directions at `2.0`/`2.5` cell in a `3.5`-cell box; escaped mean **`0.580`** cell (committed answers `0.507`), p95 `1.590`, **`20/32`** inside `0.25` (`mobile_dark` `0.027` -> `0.125`, `custom_same` `0.060` -> `0.142`, `handheld_1bit` `1.281` -> `1.325`, `0/12` inside), `1/32` inside `0.10`, control `0/32`; fidelity `4.9e-11` cell; barrier figures unchanged from EXP-010 (`2.274` ratio in `11/12`, `1.20`-cell separation) | **A wider ring is a measured regression, not a cheap crossing:** it makes all three clients worse than the answers they started from, misses both pre-registered basin predictors (`0/12` aliased cases at the bar against `8/12`, `1/12` past the crest against `8/12`) and lands the `stalls` branch, so the next instrument must change the **search** (multi-start or a coarse global sweep over the family) rather than the escape budget. `9/12` aliased cases lowered the objective while only `2/12` moved nearer the truth (post-hoc), so a sweep must not simply follow the loss downhill on this client. EXP-010's `0.75`/`1.5` ring stays the escape of record. Registration stays unsolved and EXP-002 stays unstarted. |
| EXP-010 basin-escape reading over EXP-008's committed answers, the same 32 held-out cases, no search, no training | Profile-only, `41`-point answer-to-truth line plus one declared escape (8 directions at `0.75`/`1.5` cell, bounded descent `0.5 -> 0.0625`) and a blind control; escaped mean **`0.183`** cell, p95 `0.697`, **`25/32`** inside `0.25` (`mobile_dark` `0.025` / `10/10`, `custom_same` `0.055` / `10/10`, `handheld_1bit` `0.421` / `5/12`), control `0/32`; the committed answers reproduce EXP-008's per-case corners to `4.9e-11` cell (the shortcut is faithful), the aliased client shows barrier ratio `2.274` in `11/12` cases with `1.20`-cell boundary separation, and every aliased escape lowers the objective and moves nearer the truth | **Basin selection is the measured cause** of the registration gap on the aliased client: a ridge of about `1.2` cell separates the answer from the truth, and a `1.95` s escape - `6.7x` cheaper per case than EXP-009 - moves the client's mean `1.281` -> `0.421` in `12/12` cases. The pre-registered bar is still missed (`25/32` against `29`, p95 `0.697` against `0.40`, `5/12` aliased escapes at the bar against `8/12`), so the next instrument is a stronger escape over the same committed answers rather than a new objective. Registration stays unsolved and EXP-002 stays unstarted. |
| EXP-009 terminal-objective sub-cell profile, the same 32 held-out cases, no training | EXP-008's continuation search re-run unchanged plus two declared translation profiles of the terminal objective (truth `13x13` over `+/-1.5` cell at `0.25`, answer `9x9` over `+/-0.5` cell at `0.125`, four ternary steps per axis); mean **`0.507`** cell, p95 `1.576`, **`19/32`** inside `0.25` (`mobile_dark` `0.027` / `10/10`, `custom_same` `0.060` / `9/10`, `handheld_1bit` `1.281` / `0/12`), control `0/32`; the objective's minimiser is exactly the truth in **`32/32`** cases (dip `0.0`), while the answers are local minima of it in `32/32` (dip below `0.05` of the gap) | A displaced terminal-objective minimum is **not** the explanation: the objective prefers the truth to every translation within `1.5` cells, on every client, so the loss is sound and the family search stops inside basins of it - `descent-lost`. Five candidate causes are now excluded by measurement (family width, template mismatch, global separation, path roughness, displaced minimum); the failure is search-side. Cost binds on this run (`12.988` s mean against `5.0`, of which `3.3` s is the profile and the search is `2.8x` EXP-008's on identical code), so the next card re-uses EXP-008's committed answers and profiles only (`3.3` s per case) rather than re-running a search. |
| EXP-008 roughness/barrier reading and blur-continuation, the same 32 held-out cases, no training | A declared per-level softening schedule (`1.0, 0.5, 0.25, 0.125` cell, terminal sigma exactly EXP-007's) plus a `41`-sample search-free path reading; mean **`0.507`** cell, p95 `1.576`, **`19/32`** inside `0.25` (`mobile_dark` `0.027` / `10/10`, `custom_same` `0.060` / `9/10`, `handheld_1bit` `1.281` / `0/12`), control `0/32`; the `1-bit` path is monotone to `0.3%` of the start-to-truth gap (barrier `1.0032` vs bar `1.05`, minima `2.42` vs bar `3`, truth the path minimum `12/12`) | Path roughness is **not** what blocks the aliased client: the continuation improves the mean (`1.750` -> `1.281`, pooled `0.769` -> `0.507`, p95 `3.688` -> `1.576`) and leaves it `0/12` inside the bar, while the path to the truth does not rise above its start. Both pre-registered predictors are unmet, four candidate causes are now excluded by measurement, and all `32/32` cases end at a worse objective value than the truth's (`1-bit` `5.13x`; post-hoc), so the next declared question is the terminal objective's own minimum rather than another search schedule. Cost does not bind on this run (`3.460` s mean against the `5.0` s bar, `445` MiB against `1.5` GiB). |
| EXP-007 matched-appearance family search, the same 32 held-out cases, no training | A declared `1/8`-cell softening pass plus a per-channel gain/bias fit halves the truth residual (`0.016662` -> `0.006802`; 1-bit `0.020441` -> `0.009156`) but the search still misses: mean **`0.769`** cell, p95 `3.688`, **`19/32`** cases inside `0.25` (`mobile_dark` `0.020` / `10/10`, `custom_same` `0.073` / `9/10`, `handheld_1bit` `1.974` / `0/12`); geometry-blind control `0/32` | The independently drawn template is part of the 1-bit floor but **not** the cause of that client's search failure: with half the floor removed and the truth/start contrast doubled (`0.096` against `0.191`) the client still lands `0.7`-`3.5` cells out. The mismatch explanation is excluded, the compensation is kept as a per-client appearance component (`custom_same` `3.3x` better), and the surviving measured difference is the objective's roughness between basins. |
| EXP-006 low-dimensional family registration search, 32 held-out cases, no training | The five-parameter affine family contains the truth `32/32`, the geometry-blind control leaves `0/32` inside `0.25`, and the search reaches mean **`0.735`** cell / p95 `2.797` with **`18/32`** cases inside `0.25` (`16/32` inside `0.10`, `30/32` improving, no case on a declared box wall), at `5.201` s mean latency against the `5.0` s bar | Five numbers beat EXP-005's eight free corners on every statistic (`2.364` -> `0.735` mean, `0/32` -> `18/32` inside the bar), so the family's width is not the wall; the failure is per-client - `mobile_dark` `10/10` at `0.011`, `custom_same` `8/10`, `handheld_1bit` `0/12` - and the aliased client's residual at the correct geometry is `14.5x` the mobile client's, so its own independent-template mismatch, not missing information, is the measured cause. Registration stays unsolved and EXP-002 stays unstarted. |
| EXP-005 render-and-compare geometry refinement, 32 held-out cases, no training | The residual ranks the true quad below the declared `2.5`-cell perturbation in **32/32** cases (AUC `1.000`; `0.016661` vs `0.087291`), but the declared descent ends `2.364` cells mean / `5.141` p95 with `0/32` inside `0.25`, at `0.960` s per capture | Geometry is the *easy* variable for the renderer's residual - a five-fold separation - but that residual's landscape is too rugged for the declared local search, so registration is still unsolved and the next step is a stiffer optimizer over a low-dimensional geometry family, not a learned renderer. |
| EXP-003 render-and-compare with the exact renderer, 32 held-out cases, no training | `42/42` perturbation sites recovered (`32/32` cases), ranking AUC `1.000`, whole-board agreement `0.9934375` -> `1.0000000`, `0.857` s mean per capture (`59` renders) | The cheap instrument passes: the existing renderer's residual ranks the true state above a perturbed one on every held-out case and a blind search restores one-cell edits in about a second, so render-and-compare is admitted as the refiner and abstention instrument. It is oracle-start on the generator's own lattice, so it moves no registration number, and the one-cell signal is a few per cent of the renderer's own noise floor on the aliased clients. |
| EXP-001b canonical-frame residual refinement, 4,096 updates, two seeds | P1 corner error **`2.055838`** / **`2.609540`** cells mean and **`6.348762`** / **`7.430264`** p95 over the 326 fully visible cases; pooled mean `2.494094` → `2.332689`, best iteration `2.300585` | Both of Candidate B's mechanisms miss the `0.25`-cell registration bar, so learned canonicalization is retired and EXP-002 stays unstarted. Training-sample error roughly halves and the pooled held-out mean falls `0.161` cells, so the failure is transfer to unseen clients, not a mechanism that does nothing. |

The controlled fit criterion is 32/32 exact boards, 64/64 known role labels,
128/128 supported semantic cells and mean geometry error below .25 cells.
Views share ancestry: 32 training images represent 16 ancestry groups; the
development set is six ancestries and 18 images, and an older 9-image row is a saved
subset completed by an ordinary replay (V-036). Do not treat views as independent
accuracy samples or equate type-only vector counts with this joint criterion.

## The current program

Direction is governed by [DIRECTION.md](DIRECTION.md); the milestone history below is evidence,
not the plan. The program is:

1. **P0 Consolidate** - the occupancy lever family is closed, the 35-field `ModelConfig` is frozen
   as `legacy-m3`, run artifacts are deduplicated by hard link, and the corpus audit is committed.
2. **P1 Corpus v3** - replace the authored sampler with a play simulator (7-bag, hold, gravity,
   clears, garbage, reachable stacks, ghost = hard drop) and build the client zoo with monochrome,
   custom-skin, mobile, console and overlay archetypes, plus per-cell identifiability labels.
   `scripts/corpus_audit.py` must report `corpus-valid` before any model number selects anything.
   **Done 2026-11-17:** `corpus-valid`, zero defects over 864 cases, and the trainer streams it
   with `--corpus v3`. See [SYNTHETIC_CORPUS.md](SYNTHETIC_CORPUS.md) section 8.
3. **P2 Reader v2** - learned canonicalization by render-and-compare, a 10x20 query decoder, a
   visibility head, set heads for active/ghost, a sequence head for queue/hold, and a learned
   validity prior. Architecture and kill criteria: [MODEL_DESIGN.md](MODEL_DESIGN.md). **Measured
   2026-11-17:** both canonicalization mechanisms miss the `0.25`-cell corner bar (`3.032` and
   `2.333` pooled mean cells, [EXP001B_RENDER_COMPARE.md](EXP001B_RENDER_COMPARE.md)), so the
   learned canonicalizer is retired; EXP-003's exact-renderer instrument then **passed**
   (`42/42` sites, AUC `1.000`, `0.857` s per capture,
   [EXP003_ORACLE_RECOVERY.md](EXP003_ORACLE_RECOVERY.md)), so render-and-compare is admitted as the
   refiner and abstention instrument from an oracle start, while EXP-005 then measured the other
   half of the stage (`geometry-identifies-search-stalls`,
   [EXP005_QUAD_REFINE.md](EXP005_QUAD_REFINE.md)): the residual separates a `2.5`-cell
   misregistration in `32/32` cases (`0.016661` vs `0.087291`) but the declared local descent
   leaves `2.364` cells of error,    so registration is unsolved by search, not by information. **Measured 2026-11-21:** the reader's
   own lattice is `2.99` cells on the deciding boards, and granting the target lattice to the same
   frozen weights - same pixels, same forward pass - moves the held-out read `0.656766` -> `0.898894`,
   with all three held-out clients above the `0.70` bar and no supervision from them
   ([EXP029_LATTICE_READ.md](EXP029_LATTICE_READ.md)). Exactness stays `0/15` at the granted lattice
   because `4.27%` per-cell error makes board exactness arithmetic zero
   ([EXACTNESS_ARITHMETIC.md](EXACTNESS_ARITHMETIC.md)), so the canonicalizer is necessary and not
   sufficient.
   **Measured 2026-11-25:** that `4.27%` is the *granted-lattice* read; blind, the same standing
   reader is `6.30%` at the deterministic stage's lattice and `13.87%` at its own, i.e. `72.4x`
   and `159.3x` the `0.000871` requirement EXP-049 measured, and no committed reader produces a
   single exact board out of `15` at either lattice (`EXP052_CHECKPOINT_AUDIT.md`).
   **Measured 2026-11-18:** the stiffer search over the five-parameter affine family reaches `0.735`
   cells mean / `2.797` p95 with `18/32` cases inside `0.25` and `10/10` on `mobile_dark`, so the
   family's width is not the wall either (`family-stalls`,
   [EXP006_FAMILY_SEARCH.md](EXP006_FAMILY_SEARCH.md)). **Measured 2026-11-18:** compensating for the
   independently drawn template with a declared softening pass and a per-channel photometric fit
   halves the truth residual (`0.016662` -> `0.006802`, 1-bit `-55%`) but leaves the 1-bit search
   `0/12` inside the bar with mean `1.974` cells, so the mismatch is excluded as the cause of that
   client's failure (`compensation-stalls`, [EXP007_TEMPLATE_MISMATCH.md](EXP007_TEMPLATE_MISMATCH.md)).
   The live stage targets are now the objective's roughness between basins, a renderer that
   generalizes beyond its own draw, and then the reader. The coverage product stays the declared
   fallback.
4. **P3 Real transfer** - a neural re-renderer and photometric/cycle consistency on the 166
   unlabeled captures; abstention from the reconstruction residual.
5. **P4 Release measurement** - exact image-supported state, coverage and calibration, reported
   honestly whatever it says.

There is **no board annotation pass**. The synthetic corpus is the corpus supervision; human
time is plausibility review ("could this board occur in a real game") and, where the person
chooses, the recorded correction of a refused slot in the review console - admissible only
through its record (`training_admissible: true`), bound to that read's `document_sha256`, and
fitted only on the slot it names (EXP-126, [AGENTS.md](../AGENTS.md) rule 1). Do not re-open
the finished studies, and do not add another occupancy flag.

## Real screenshots

The owner's 166 screenshots have uncertain board answers, and no per-cell label exists or will
be commissioned. Under the owner's amendment of 2026-12-05 they carry a declared client group
and a box-derived **lattice** annotation ([REAL_BOX_CONVENTION.md](REAL_BOX_CONVENTION.md)):
`166/166` records are `permission.training` and `permission.evaluation` with
`review.status: draft`, every annotation is a `VisionState` document with `200` null cells,
unknown layers and `decision: needs_review`, and the images themselves stay out of the handoff
ZIP and the repository while the box documents (no pixels, `4.0 MB`) are committed beside the
manifest. What that buys is the **frame** and the **refusals**, never occupancy: a real board
cannot be scored per cell, so accuracy on the real population is only ever measured through a
corpus client that matches it. They are still not a labelled benchmark, and never a score by
agreement with the old parser. See [CORPUS.md](CORPUS.md) and
[REAL_STRESS_SET.md](REAL_STRESS_SET.md).

## Reading order and definition of a good milestone

Read [DIRECTION.md](DIRECTION.md), [PLAN.md](PLAN.md) (which step is being worked and what decides
it), [MODEL_DESIGN.md](MODEL_DESIGN.md),
[SYNTHETIC_CORPUS.md](SYNTHETIC_CORPUS.md), [CONTRIBUTING.md](../CONTRIBUTING.md),
[ROADMAP.md](ROADMAP.md), [CONTINUATION_STATE.md](CONTINUATION_STATE.md) and
[BUG_LOG.md](BUG_LOG.md). The latest reports take precedence over old proposed
experiments; old source/evidence scopes stay intact.

A good milestone is a narrow reviewed commit/PR containing the implementation,
meaningful verification, named source/artifact/run identities, an honest result
and its limits, and an updated next-action checkpoint. Record new defects at fix
time, keep the machine guards armed, and never turn a missing or failed gate into
a completion claim.

**EXP-166 measured the box EXP-164 and EXP-165 were granted (2026-12-11).** A frame-only read-out - the queue as a
column of equal-width fills at one even stride, the hold slot at its top, no client, layout, palette or canvas
granted - recovers `blueprint`'s slots (`236` of `240` queue slots at IoU `0.90`, `0.983333`; `59` of `60` hold
slots; `29` of `30` empty-hold slots; mean IoU `0.944931`), is detected short on `fourwide` (`0` of `180` queue
slots, mean IoU `0.722733`, the fill inset a measured median of `[2, 0, 3, 0.5]` pixels) and finds no column at all
on `44` of `60` `fourtris` boards (`0` of `300` slots). Content counts never agree, even where the box is within a
pixel, and the control scores `0` everywhere. The determination is `slots-fails`: the granted box stays a ceiling
on two of three held-out clients, and the next read is the slot's own outline. Report
`docs/exp166-panel-detection.json`; job `runs/exp166-panel-detection-r3-job.json`.

**EXP-167 read the same boxes from the slot's outline and refused every claim (2026-12-11).** The line-pair read gets `26`
of `240` `blueprint` queue slots (`0.108333`), `9` of `60` hold slots and `5` of `30` empty-hold slots; `0` of `180`
`fourwide` queue slots; and no stack at all on `fourtris` (`0` of `300`, `60` of `60` boards without a prediction). Content
counts agree on `0` to `39` slots a client, the control scores `0.0`, and the determination is `outline-fails`. The
diagnostic measures the granted slot's top edge at a median `5.0`-`28.667` grey levels with `1.0` of it above two levels:
the outline is present, so the next read targets selection (the panel column's periodicity), not contrast. Report
`docs/exp167-outline-slots.json`; job `runs/exp167-outline-slots-r3-job.json`.

**2026-12-13 (EXP-175 - the panel box is a domain defect and a mechanism defect, both measured):** the hold term reads
`7`/`13`/`3` boards a held-out client at the box the shipped `align_hold` search returns (EXP-171) against `240` of `240`
at the granted box (EXP-170), so the box is the term. EXP-175 converted each board's true slot into the search's own
`(origin, size)` parameterisation: **`0` of `120`** held-out boards have their truth inside the scanned domain, `120` of
`120` sit outside `HOLD_LIMITS` on x, `0` of `120` have a size `ICON_SIZES` can express, and the found box's IoU with the
truth is `0.0` on all `120`. A whole-frame scan over the **same** trained classifier recovers `2` of `120` boxes (median
centre error `17.81` cells) and names `-0.016667` pooled against the shipped hold term, because the classifier resamples
every crop to `32` by `16`: it is scale-blind and identity-blind. Both claims are refused (`box-widening-fails`), so the
box is not a window to widen but an unmodelled quantity and an unmodelled identity, and the next object is a **learned
box read** with global context - a card decision under [AGENTS.md](../AGENTS.md) *Decision rights*, priced in
[DIRECTION.md](DIRECTION.md) addendum one hundred and four section 5, with its truth already in the renderer's
`meta["layout"]`. `src/` is untouched, `0.455638` stays deployed, `0.540030` stays the banked refit, and no gate,
threshold or claim changes (V-393, `docs/exp175-panel-box.json`, `runs/exp175-panel-box-r3-job.json`).

**2026-12-13 (EXP-176 and EXP-178 - the panel box is closed on three mechanisms):** the box is the gate on both state
terms (goal 2), and three independent mechanisms are now measured and refused. A `60,498`-parameter convolutional read
of the whole prepared frame fits its `348` boards to a loss of `0.0156` and transfers to no held-out client: the hold
panel is located `40` of `40` on `blueprint` and `0` of `40` on `fourtris` and on `fourwide`, `0` of `30` on two
held-out layout clients, naming `+0.050000` pooled (`learned-box-fails`). Expressing the shipped search's domain in
cells of the read's own lattice puts the truth inside the candidate set on **`120` of `120`** boards where the absolute
constants reached `0` of `120`, but the truth is the search's first choice on `0` of `120` and sits at a median rank of
**`9,560` of `10,350`** candidates, because the classifier answers the true slot at `0.99` and a background crop at
`1.0` (`units-necessary-not-sufficient`). The oracle silhouette read names `40` of `40` boards a client at the declared
slot, so the failure is the box and not the naming term. The next mechanism is a slot detector with its own target, not
another re-weighting of this classifier; `src/` is untouched, `0.455638` stays deployed and `0.540030` banked.

**2026-12-13 (EXP-179 and EXP-180 - the slot detector is refused, and the role is the term):** the score DIRECTION
addendum one hundred and five priced is built and measured. A `14,081`-parameter convolutional discriminator over one
`16` by `32` grey crop of the prepared frame, on EXP-178's declared domain, fitted on `90` boards to separate a declared
slot from its panel's background and its neighbours, and searched at threshold `0.5`: all four claims are refused and
the determination is `detector-fails`, with six admission gates green. It ranks the hold first on `0.750` of `fourtris`
boards and `0.850` of `blueprint`, and it recovers `7` of `240` held-out queue slots (`0.029`) and `0` of `24` hold boxes
on the two never-fitted layouts while accepting `0.370` of their slots. Hold naming is pooled `0.450` against the shipped
`0.150000` and `0.600` at the strongest box, with `fourwide` at `0.050`/`0.150`. The box is therefore no longer the
binding term: the target's single positive class makes the score **role-blind**, so a hold slot and a queue slot are the
same label and identity falls to a structure rule that needs a clean hold column. The next object is the slot's role,
on the same domain, crop, search and read. `src/` is untouched, `0.455638` stays deployed and `0.540030` banked
(`docs/exp180-slot-detector.json`, `runs/exp180-slot-detector-r4-job.json`).

**2026-12-13 (EXP-181 - the role split is refused, and it separates role from threshold):** the target split DIRECTION
addendum one hundred and six named is measured. The same `14,180`-parameter score, on the same domain, crop, refinement,
suppression, naming read and block, with four outcomes (`background`/`hold`/`first_queue`/`later_queue`), refuses all
five claims at seven green gates (`role-fails`): hold box `0.536` on the seven fitted layouts against EXP-180's `0.839`,
`0.200` `fourtris`, `0.000` `fourwide`, `0` of `24` on the never-fitted layouts; queue `0.031`/`0.020`/`0.000`/`0.028`/
`0.208`; first queue `0.000` on six of seven fitted layouts and on both never-fitted ones; pooled hold naming `0.0833`
against the shipped `0.150000`. The card's cheap diagnostic localises the loss in two measured parts: the score prefers
`hold` at the declared slot on `50` of `56` fitted boards and `23` of `24` never-fitted ones yet accepts the box on `30`
of `56` and `0` of `24`, because a four-way softmax is read against EXP-179's two-way `0.5` bar; and it prefers
`first_queue` on `0` of `240` boards anywhere, because that class has `218` crops against the later queue's `800`. So the
next terms are the accept threshold and the candidate grid, not another role scheme. `src/` is untouched, `0.455638`
stays deployed and `0.540030` banked (`docs/exp181-role-slots.json`, `runs/exp181-role-slots-job.json`).

**2026-12-13 (EXP-182 - threshold and grid are spent, and the side prior is the term):** the two mechanisms the role
card left unnamed are measured on the same fitted head, with no refit (the cache's counts and loss are checked against
EXP-181's report as a gate). Seven accept thresholds (`0.20`-`0.50`) and two grids are swept, calibrated on the seven
fitted layouts only, and all five claims are refused (`threshold-fails`, six gates green). The fitted-layout hold share
is `0.536` at **every** threshold, `fourtris` `0.200`, and `fourwide`, `minimal_light_v4` and `custom_tile_v4` `0.000` at
every one, while the accept rate already runs at `2.52`-`5.42` boxes a board; the dense grid is worse (`0.482`); queue is
`0.062` fitted, first queue `0.018`, and pooled hold naming `0.0833`. The cheapest instrument names the binding term: the
strongest `hold` box is on the declared slot on `27` of `56` fitted boards and `0` of `24` never-fitted ones, where it
sits a median `22.7` cells horizontally away at a mean probability of `0.95` - the head carries the fit population's side
of the board. The next card declares that side as an input the score can read; no accept-rule or grid card is admitted
again on this head. `src/` is untouched, `0.455638` stays deployed and `0.540030` banked
(`docs/exp182-accept-calibration.json`, `runs/exp182-accept-calibration-job.json`).

**EXP-183 declares that side, measures it, and spends it.** The candidate's own side went in as one extra input to the
four-outcome head (`Linear(33, 4)`, `14,184` parameters) with the crop, domain, refinement, suppression, label scheme,
populations, seeds and measurement otherwise unchanged, and the determination is **`side-fails`**: none of the five claims
met (`docs/exp183-side-channel.json`, `runs/exp183-side-channel-job-r1.json`). It lifted every figure where the renderer
is the fit's - fitted hold `0.536 -> 0.679`, queue `0.062 -> 0.179`, first queue `0.018 -> 0.232`, naming
`0.375 -> 0.607`, `fourtris` hold `0.200 -> 0.450` with its median horizontal offset `22.7 -> 0.10` cells, `fourwide`
`0.11` - and moved the two never-fitted layouts not at all: the pooled median offset is `24.09` cells, not smaller than
`22.7`, with `minimal_light_v4` `27.72` and `custom_tile_v4` `22.89` cells left of the slot at probability
`0.999`-`1.000`. Pooled naming `0.3833` stays below `0.455638`, so nothing wires in. Two obstacles are named: `fourwide`'s
hold slot, `74.3` by `37.1` px, where the box is on the slot (median `dx` `0.11`, `dy` `0.66` cells) and its **extent** is
wrong at IoU `0.16`-`0.31` because the refinement jitters position only, and the two layouts' panel **left of the
playfield**, a renderer-appearance term. The next card is a scale search on the accepted box (DIRECTION addendum one
hundred and nine).

**EXP-184 prices that scale search and refuses it.** The probe measured the obstacle exactly: the accepted `fourwide`
box keeps the slot's aspect and is short by a median linear factor of `2.00`, so `IoU = 1/4`. A scale set added to a
refinement that had only position, on the same head with no refit, reads **`scale-fails`**: fitted hold
`0.679 -> 0.464`, `fourtris` hold `0.450 -> 0.200`, pooled naming `0.3833 -> 0.1833`, accept rate up (`1.80 -> 2.71`),
and `fourwide` at IoU `0.5` on `0` of `20` boards at every threshold, while the extent error itself shrank
(`2.00 -> 1.50`) (`docs/exp184-scale-search.json`, `runs/exp184-scale-search-job.json`). The rule it establishes is the
third of its kind: a dimension the head was not fitted to score cannot be recovered by searching it after the fact, as
EXP-182's flat threshold and EXP-183's side input already showed. The next card puts the extent into the **fit** - boxes
at several scale factors with the slot's own size as the label (DIRECTION addendum one hundred and ten). `src/` is
untouched, `0.455638` stays deployed and `0.540030` banked.

**EXP-214 showed a tail-calibrated mixture-jitter read head clears the banked bar and the p50/p95/p99 client tails while holding the mild frame-stress sweep, and that the truth-frame gap is scoring-dominated rather than a threshold fault.** Training the read head on half EXP-213 jitter and half `+/-0.75` cell/`+/-5%` pitch jitter, frame head unchanged and fixed `logit > 0`, meets every gate and all five pre-registered claims in all three seeds at clean `cad0ed2` (receipt `runs/exp214-generalization-job.json`, `1,959.588` s, peak `2,759,106,560` B); attribution `calibrated-mixture-reader-holds-ood`. Candidate pooled F1 is `0.956647`/`0.946244`/`0.969402` against the `0.560030` bar over banked `0.540030`, with control pooled `0.002597`/`0.001800`/`0.060244` and candidate minus control `0.954051`/`0.944445`/`0.909159`. Baseline reader pooled is `0.971853`/`0.959602`/`0.978930`; truth-frame pooled is baseline `0.966345`/`0.963068`/`0.959666` and candidate `0.958018`/`0.960227`/`0.970327`. Candidate client p50 is `fourtris` `0.975552`/`0.982137`/`1.000000`, `fourwide` `0.947368`/`0.946657`/`0.931783`, `blueprint` `0.954771`/`0.934293`/`0.986790`; `fourwide` p95 `0.973998`/`0.982498`/`0.961707` and p99 `0.990488`/`0.990311`/`0.967053`, with `fourtris` and `blueprint` p95/p99 `1.000000`. The truth residual decomposes as baseline `gap_total` `0.033655`/`0.036932`/`0.040334` = `gap_threshold` `0.000220`/`0.002433`/`0.000678` + `gap_scoring` `0.033435`/`0.034499`/`0.039656`, FP loss share `0.795180`/`0.687485`/`0.931321`. Mild stress candidate pooled: `offset_x_+0.75` `0.713796`/`0.718382`/`0.712416`, `offset_x_-0.75` `0.718118`/`0.718975`/`0.725767`, `scale_0.95` `0.943074`/`0.937048`/`0.950750`, `rotate_2` `0.956175`/`0.947934`/`0.965740`. Ungated severe stress candidate pooled: `offset_x_+1.0` `0.704875`/`0.713144`/`0.703753`, `offset_x_-1.0` `0.681091`/`0.681594`/`0.694554`, `scale_0.90` `0.808095`/`0.801439`/`0.818778`, `scale_1.10` `0.755120`/`0.755390`/`0.779709`, `rotate_5` `0.811996`/`0.802623`/`0.827277`. Client variants candidate learned pooled: `aspect_0.92` `0.970456`/`0.944240`/`0.961098`, `aspect_1.08` `0.964658`/`0.938890`/`0.960000`, `client_rotate_+2` `0.951971`/`0.925862`/`0.942431`, `client_rotate_-2` `0.953986`/`0.901299`/`0.933673`, and diagnostic `client_rotate_+5` `0.731937`/`0.727723`/`0.722689` with truth-frame `0.962679`/`0.964581`/`0.971375`. Large client rotation (`client_rotate_+5`, frame median `0.601968`/`0.665269`/`0.609275` cells) is still a localisation gap: candidate learned-frame pooled is `0.731937`/`0.727723`/`0.722689` while candidate truth-frame pooled is `0.962679`/`0.964581`/`0.971375`. `src/` is untouched, `0.455638` stays deployed and `0.540030` banked. Report `docs/exp214-generalization.json`; DIRECTION addendum one hundred and forty.

**EXP-227 (2026-12-16): a sparse diagonal-offset jitter mixture clears the clean `0.975000` and truth `0.980000` bars in every seed and beats its control, while claim `2` is refused in seed `1` on the diagonal `(1.0, 1.0)` stress condition by `0.025633` and no kill fires.** With one sixteenth of batches drawing a diagonal offset of uniform magnitude in `[0.75, 1.0]` cells on both axes (half batches `0.5` cell/`0.03` pitch scale, `0.4375` `0.75` cell/`0.05` pitch scale), the EXP-224 `171,426`-parameter wider-context reader reads learned-frame pooled F1 `0.982489`/`0.982260`/`0.983599` against the reproduced baseline `0.956647`/`0.946244`/`0.969402` (deltas `+0.025842`/`+0.036015`/`+0.014196`, bar `0.975000`) and truth-frame pooled F1 `0.984379`/`0.989986`/`0.990104` against `0.958018`/`0.960227`/`0.970327` (deltas `+0.026360`/`+0.029758`/`+0.019777`, truth bar `0.980000`), with control pooled `0.053310`/`0.056707`/`0.042886` and candidate-minus-control `+0.929179`/`+0.925553`/`+0.940712`. Claim `1` is met in all three seeds, every client median clears in every seed, the seven mild gates and four geometry variants clear in every seed, and claim `3` is met; claim `4` is met (truth false positives `128`/`73`/`72` against `317`/`229`/`244`, `gap_scoring` `0.006476`/`0.007331`/`0.006719` against `0.040253`/`0.038100`/`0.026746`). Claim `2` is refused in seed `1` only: the diagonal `(1.0, 1.0)` stress condition reads `0.655887`/`0.643923`/`0.654930` against baseline `0.663170`/`0.669556`/`0.654781` (differences `-0.007284`/`-0.025633`/`+0.000149`; seed `1` is `0.005633` below the `-0.020000` margin). All nine gates pass at clean `d278782` (receipt `runs/exp227-sparse-diagonal-mixture-job.json`, `2,350.863` s, peak `2,853,376,000` B under `5,632` MiB); `void` is `false`, attribution is `sparse-diagonal-mixture-lifts-but-ood-short`, and no kill fires because every seed clears both bars. Next: EXP-227 is the leading pipeline for the clean and truth bars, not for the full claim `2`; bracket the diagonal exposure between EXP-226 (one eighth, full claim `2` in every seed, clean short by `0.001861` and `0.000234` in seeds `1` and `2`) and EXP-227 (one sixteenth, clean and truth bars in every seed, seed-`1` diagonal stress short by `0.005633` beyond the margin) with EXP-228 at three thirty-seconds (`0.09375`) diagonal `[0.75, 1.0]`-cell exposure on the same wider reader, before any adoption.

**EXP-226 (2026-12-16): a light diagonal-offset jitter mixture clears the full client-and-sweep claim in every seed and lifts truth-frame F1, while the clean bar is still refused by at most `0.001861` in two seeds and no kill fires.** With one eighth of batches drawing a diagonal offset of uniform magnitude in `[0.75, 1.0]` cells on both axes (half batches `0.5` cell/`0.03` pitch scale, `0.375` `0.75` cell/`0.05` pitch scale), the EXP-224 `171,426`-parameter wider-context reader reads learned-frame pooled F1 `0.975663`/`0.973139`/`0.974766` against the reproduced baseline `0.956647`/`0.946244`/`0.969402` (deltas `+0.019016`/`+0.026895`/`+0.005364`, bar `0.975000`) and truth-frame pooled F1 `0.989408`/`0.986594`/`0.978251` against `0.958018`/`0.960227`/`0.970327` (deltas `+0.031389`/`+0.026367`/`+0.007923`, truth bar `0.980000`), with control pooled `0.046855`/`0.058922`/`0.045360` and candidate-minus-control `+0.928807`/`+0.914218`/`+0.929406`. The diagonal `(1.0, 1.0)` stress condition reads `0.656997`/`0.658488`/`0.662905` against baseline `0.663170`/`0.669556`/`0.654781` (differences `-0.006173`/`-0.011068`/`+0.008124`, all within the `-0.020000` margin), every client median clears in every seed, and claim `2` is met in all three seeds; claim `1` is refused in seeds `1` and `2` (shortfalls `0.001861` and `0.000234` below `0.975000`), claim `3` is met, and claim `4` is met (truth false positives `35`/`108`/`159` against `317`/`229`/`244`, `gap_scoring` `0.009727`/`0.008750`/`0.015237` against `0.040253`/`0.038100`/`0.026746`). All nine gates pass at clean `506ed4b` (receipt `runs/exp226-light-diagonal-mixture-job.json`, `2,137.752` s, peak `2,806,288,384` B under `5,632` MiB); `void` is `false`, attribution is `light-diagonal-mixture-subfloor-or-mixed`, and no kill fires because seeds `0` and `1` clear the truth `0.980000` bar (`0.989408` and `0.986594`). Next: halve the diagonal exposure again (one sixteenth of batches, magnitude `[0.75, 1.0]` cells) on the same wider reader as EXP-227 to recover the `0.975000` clean bar in every seed while keeping the diagonal stress gain.

**EXP-225 (2026-12-16): a heavy diagonal-offset jitter mixture closes the diagonal stress shortfall in every seed and clears the sweep, while the clean bar is refused in every seed and no kill fires.** A three-component mixture (half `0.5` cell/`0.03` pitch scale, a quarter `0.75` cell/`0.05` pitch scale, a quarter diagonal offset uniform in `[0.75, 1.25]` cells with independent signs and `0.05` pitch scale) on the EXP-224 `171,426`-parameter wider-context reader reads learned-frame pooled F1 `0.966795`/`0.972627`/`0.956418` against the reproduced baseline `0.956647`/`0.946244`/`0.969402` (deltas `+0.010148`/`+0.026383`/`-0.012984`, bar `0.975000`) and truth-frame pooled F1 `0.977976`/`0.983454`/`0.966061` against `0.958018`/`0.960227`/`0.970327` (deltas `+0.019957`/`+0.023227`/`-0.004266`, truth bar `0.980000`), with control pooled `0.054257`/`0.060165`/`0.046494` and candidate-minus-control `+0.912538`/`+0.912463`/`+0.909925`. The diagonal `(1.0, 1.0)` stress condition reads `0.664091`/`0.667300`/`0.666940` against baseline `0.663170`/`0.669556`/`0.654781` (differences `+0.000920`/`-0.002255`/`+0.012160`, all within the `-0.020000` margin; EXP-224's seed-1 shortfall is closed), the 13-condition sweep, the seven mild gates and the four geometry variants clear in every seed, and claim `1` is refused in all three seeds (seed `2` is also below baseline by `-0.012984`); claim `2` is refused in seed `2` only on the `fourtris` client median (`0.973913` against `1.000000`, difference `-0.026087` beyond the `0.020000` margin), claims `3` and `4` are met (truth false positives `83`/`107`/`163` against `317`/`229`/`244`, `gap_scoring` `0.021522`/`0.014375`/`0.032422` against `0.040253`/`0.038100`/`0.026746`), and no kill fires because seed `1` clears the truth `0.980000` bar (`0.983454`). All nine gates pass at clean `675b05e` (receipt `runs/exp225-diagonal-mixture-job.json`, `2,795.983` s, peak `2,818,822,144` B under `5,632` MiB); `void` is `false`, attribution is `diagonal-mixture-subfloor-or-mixed`. Next: the heavy diagonal mixture over-corrects the clean read; test a lighter diagonal mixture (one eighth of batches, magnitude `[0.75, 1.0]` cells) on the same wider reader as EXP-226 to keep the diagonal stress gain while recovering the `0.975000` clean bar and the seed-2 client median.

**EXP-224 (2026-12-16): a residual wider-context whole-board reader clears the higher clean bar, lifts truth-frame F1, and beats its matched control, with claim `2` refused on one severe diagonal-offset stress condition and no kill firing.** Adding a parallel `64 -> 64` `3 x 3` context branch with dilations `2`, `4`, `8` and a zero-initialised `1 x 1` output to the EXP-214 reader raises learned-frame pooled F1 to `0.980776`/`0.982154`/`0.986272` against the reproduced baseline `0.956647`/`0.946244`/`0.969402` (deltas `+0.024129`/`+0.035909`/`+0.016870`, bar `0.975000`) and truth-frame pooled F1 to `0.976079`/`0.991856`/`0.991514` against `0.958018`/`0.960227`/`0.970327` (truth bar `0.980000` cleared in seeds 1 and 2), with control pooled `0.056693`/`0.057779`/`0.042956` and candidate-minus-control `+0.924083`/`+0.924375`/`+0.943316`. Every client median matches or exceeds baseline (`fourtris` `0.989957`/`1.000000`/`1.000000`, `fourwide` `0.970285`/`0.987268`/`0.977734`, `blueprint` `1.000000`/`0.988877`/`1.000000`), all seven mild stress gates and all four geometry variants clear, and the truth false-positive count falls from `317`/`229`/`244` to `203`/`46`/`56` with `gap_scoring` down from `0.040253`/`0.038100`/`0.026746` to `0.006718`/`0.007322`/`0.007082`. Claim `2` is refused only in seed `1` on `offset_xy_1.0` (`0.645638` against `0.669556`, difference `-0.023918`, below `-0.020000`). All nine gates pass at clean `47ddff8` (receipt `runs/exp224-wider-context-job.json`, `2,010.257` s, peak `2,781,700,096` B under `5,632` MiB); `void` is `false`, claims `1`, `3` and `4` are met, claim `2` is refused, no kill fires and attribution is `wider-context-lifts-but-ood-short`. Next: test a diagonal-offset mixture-jitter trainer on the same wider reader to close the seed-1 stress shortfall while preserving the higher clean and truth bars; do not adopt until claim `2` clears in every seed.

**EXP-223 (2026-12-16): a learned vertical detector trained on the ten fitted clients fits those layouts and reaches no held-out board, firing the kill in every seed and closing the learned-detector cue on the fitted-layout split.** A `14,081`-parameter `RowDetector` trained from scratch on one fixed `480`-board fitted-client corpus over the prepared frame's channel-mean grayscale band `+-96` px around the EXP-187 predicted column (`48 x 160`, `160`-bin softmax expectation, Adam, `L1`, `40` epochs) reproduces the fitted layouts (IoU share `0.714286`/`0.589286`/`0.625000`, median absolute row error `0.048047`/`0.131088`/`0.207745` cells) and fitted real-match clients (`0.416667`/`0.916667`/`0.958333`; `0.212999`/`0.098147`/`0.067990` cells) but reaches held-out real-match share `0.000000` with median error `2.651376`/`2.331783`/`2.287521` cells (naming `0.200000`) and held-out layout share `0.000000` with median error `3.676548`/`4.045755`/`4.949842` cells (naming `0.166667`/`0.125000`/`0.208333`); pooled decision share is `0.000000` against the matched permuted-target control's `0.000000` (margin `0.000000`), pooled median error is `2.659734`/`2.347647`/`2.607835` cells against the `0.60` kill bar (control held-out medians `2.826730`/`2.768916`/`2.628971` and `3.605000`/`5.056008`/`2.974359`), the V-419 split is `42`/`42` of `84` boards, all nine gates pass at clean `b2e196c` (receipt `runs/exp223-learned-panel-row-job.json`, `1,937.272` s, peak `2,192,986,112` B under `5,632` MiB), `void` is `false`, the kill fires in every seed, attribution is `learned-detector-fails`, and both claims are refused. Diagnosis: the detector memorises the appearance and vertical position of the ten fitted layouts and carries no layout-invariant panel-row cue to the three never-fitted real-match clients or the two never-fitted layouts; the panel-row ground now has four closed routes on the ten fitted layouts (EXP-207, EXP-208, EXP-209, EXP-223). Next direction: a successor card must name a layout-invariant vertical cue measured on new layouts (a user decision) or move to another open state target with a held-out split. Report `docs/exp223-learned-panel-row.json`.

**EXP-222 (2026-12-16): label-free test-time rotation canonicalisation by reader confidence degrades rotated boards and fires the kill in every seed, closing the rotation-handling line on the clean frame head.** The candidate keeps the unchanged EXP-212 clean frame head and EXP-214 calibrated-mixture reader, searches the fixed 17-angle grid `(0, -1, +1, -2, +2, -3, +3, -4, +4, -5, +5, -6, +6, -7, +7, -8, +8)` degrees, maps each predicted frame back to the input with the inverse rotation affine, rectifies the prepared image and picks the angle by the unsupervised mean absolute reader logit over all `200` cells (ties keep the earlier, smaller-correction angle); baseline is the same head and reader at angle `0` reproduced exactly, and control is the same pipeline selecting the smallest score instead; the card was fixed before the run, no retraining and no router enter. Attempt 1 failed on a `Compact` attribute read as a mapping (V-432); attempt 2 was refused by launch-budget pricing because attempt 1 left no priced record, and attempt 3 passed all eight gates in all three seeds at clean `b021b81` (receipt `runs/exp222-canonical-clean-head-attempt3-job.json`, `2,339.102` s, peak `4,306,632,704` B under `5,632` MiB); `void` is `false`, the kill fires in every seed, attribution is `canonicalised-clean-head-no-rotation-gain`, claim `1` is refused, claims `2`, `4` and `5` are met and claim `3` is refused. Candidate clean pooled F1 is `0.962183`/`0.941997`/`0.970224` against baseline `0.956647`/`0.946244`/`0.969402` (differences `+0.005535`/`-0.004247`/`+0.000822`), control `0.618437`/`0.670121`/`0.665374`, candidate minus control `+0.343746`/`+0.271876`/`+0.304850`, baseline oracle `0.958018`/`0.960227`/`0.970327` and candidate oracle the same. At `client_rotate_+5` candidate pooled F1 is `0.567876`/`0.552090`/`0.608498` against baseline `0.722689`/`0.727723`/`0.731937` (gains `-0.154813`/`-0.175634`/`-0.123439`; median frame `0.905207`/`0.852307`/`0.830027` against `0.601968`/`0.665269`/`0.609275`); at `client_rotate_-5` it is `0.575820`/`0.516575`/`0.610520` against `0.676053`/`0.641478`/`0.704080` (gains `-0.100233`/`-0.124903`/`-0.093560`; frame `0.874279`/`0.874651`/`0.809428` against `0.658984`/`0.672929`/`0.641386`); the diagnostic `+8` arm is `0.439107`/`0.402306`/`0.459528` against `0.553186`/`0.565559`/`0.573238`. Geometry differences (aspect 0.92/1.08) are `-0.019822`/`-0.000994`, `-0.062717`/`-0.006331` and `-0.033204`/`-0.005813`; small-rotation differences (+2/-2) are `-0.066298`/`-0.078202`, `-0.078408`/`-0.064501` and `-0.040058`/`-0.052982`; seed 1 misses the absolute bar at `0.847453` and `0.836798`. Clean frame error median is `0.207261`/`0.236665`/`0.198772` cells against baseline `0.225122`/`0.261093`/`0.234896`, with p95 `0.310600`/`0.447440`/`0.459832` and p99 `0.321965`/`0.589715`/`0.477588`. On clean boards the search picks near identity (seed 0 angle `0` on `70` boards, `-1` on `12`, `1` on `37`, `2` on `1`; seed 1 `0` on `81`; seed 2 `0` on `84`); on rotated boards the winner is spread across wrong angles (client_rotate_+5 seed 0 `-5` on `30`, `-4` on `18`, `+3` on `18` of `120`; client_rotate_+8 `-8` on `42`/`65`/`81`). Mean selected reader score is `8.664583`/`8.681554`/`8.427981` against control `7.466339`/`7.655701`/`7.240949`: the reader stays confident on mislocated rotated crops, so reader confidence is not an orientation selector. The kill fires in every seed: seeds 0 and 2 on all four rotation clauses, and seed 1 also on `clean_f1_not_above_baseline` (`0.941997` below `0.946244`). Report `docs/exp222-canonical-clean-head.json`. Next direction: rotation handling on the single clean frame head is exhausted; the next open parser ground is the panel-row read.

**EXP-221 (2026-12-16): a clean-warm-started rotation fine-tune still loses clean and aspect precision, misses the rotation bar in two seeds and fires no kill.** The candidate copies the trained EXP-212 clean frame head and fine-tunes it for `12` epochs at `lr = 3e-4` (Adam, `weight_decay = 1e-4`, cosine) on clean truth plus rotated truth (`[-8, 8]` degrees, seed `215000 + epoch`), feeding the EXP-214 calibrated-mixture reader on its `840` fit crops; baseline is the unchanged EXP-212 clean head with the EXP-214 reader and control is the EXP-212 permuted-target head (seed `211999`) with flipped read labels; the card was fixed before the run and no router enters. All eight gates pass in all three seeds at clean `cc9e650` (receipt `runs/exp221-warm-start-rotation-job.json`, `2,318.460` s, peak `4,162,031,616` B under `5,632` MiB); `void` is `false`, the kill does not fire, attribution is `warm-started-rotation-frame-fails`, and claims `1`, `2`, `3` and `5` are refused while claim `4` is met. Candidate clean pooled F1 is `0.896860`/`0.901535`/`0.863155` against baseline `0.956647`/`0.946244`/`0.969402` (differences `-0.059788`/`-0.044709`/`-0.106247`), control `0.002597`/`0.001800`/`0.060244`, candidate minus control `+0.894263`/`+0.899735`/`+0.802912`, baseline-oracle `0.958018`/`0.960227`/`0.970327` and candidate-oracle `0.954599`/`0.953799`/`0.968183`. At `client_rotate_+5` candidate pooled F1 is `0.903008`/`0.936009`/`0.857475` against baseline `0.722689`/`0.727723`/`0.731937` (improvements `0.180318`/`0.208285`/`0.125537`; median frame `0.404999`/`0.210088`/`0.283618` against `0.601968`/`0.665269`/`0.609275`); at `client_rotate_-5` it is `0.847650`/`0.930175`/`0.799303` against `0.676053`/`0.641478`/`0.704080` (`0.171597`/`0.288697`/`0.095223`; frame `0.429706`/`0.324715`/`0.429583` against `0.658984`/`0.672929`/`0.641386`); the diagnostic `+8` arm is `0.873156`/`0.922696`/`0.877789` against `0.553186`/`0.565559`/`0.573238`. Claim `1` (`the_warm_started_rotation_frame_closes_the_rotation_gap`) is **refused**: seed 0 misses the `+5` frame bar (`0.404999` above `0.350000`) and both `-5` bars (`0.847650` below `0.850000`, frame `0.429706`), seed 2 misses the `-5` pooled and frame bars (`0.799303`, `0.429583`), and seed 1 clears both. Claim `2` (`the_clean_population_is_kept`) is **refused** in every seed on the harm margin (`-0.059788`/`-0.044709`/`-0.106247`), with `fourwide` accuracy p50 `0.930000`/`0.942500`/`0.907500` and F1 p95 `0.847280`/`0.898081`/`0.779545` below their bars. Claim `3` (`the_geometry_variants_hold`) is **refused** in every seed: aspect differences `-0.071404`/`-0.091203`, `-0.037041`/`-0.057419` and `-0.117377`/`-0.118100`; small-rotation differences `-0.035814`/`-0.034206`, `+0.009058`/`+0.050079` and `-0.068402`/`-0.094910`; seed 2 `aspect_1.08` is `0.846558` below `0.850000`. Claim `4` (`the_control_does_not_lift`) is **met** in all three seeds (`+0.894263`/`+0.899735`/`+0.802912`). Claim `5` (`the_frame_error_is_kept_on_clean_boards`) is **refused** in seeds 0 and 2: seed 0 median is `0.368271` cells above `0.350000` with p95 `0.806796` and p99 `1.019590`; seed 2 median `0.251063` clears but p95 `1.150926` and p99 `1.217991` exceed `0.600000`/`0.750000`, with `fourwide` median `1.047802` cells against baseline `0.442744`; seed 0 `fourwide` median is `0.654897` against `0.219478` and seed 1 `0.407593` against `0.180815`; seed 1 clears the claim with median `0.277652`, p95 `0.474983`, p99 `0.622846`. Clean median frame error is `0.368271`/`0.277652`/`0.251063` cells against baseline `0.225122`/`0.261093`/`0.234896`; per-client `fourwide` candidate median frame error is `0.686291`/`0.767370`/`0.575188` cells against baseline `0.219478`/`0.180815`/`0.442744`. No kill clause fires in any seed; report `docs/exp221-warm-start-rotation.json`. Diagnosis: the clean and aspect loss is not a from-scratch optimisation effect, because it persists after a 12-epoch warm start from the clean solution; the rotation objective itself moves the shared head away from the clean/aspect optimum. Next direction: test-time rotation-canonicalised inference with the unchanged EXP-212 clean frame head, to be pre-registered as EXP-222.

**EXP-220 (2026-12-16): confidence-based per-board selection between the clean and rotated specialist arms fires the kill in every seed and closes the confidence-dual line.** The candidate reproduces the EXP-212 clean frame head with the EXP-214 calibrated-mixture reader (`baseline` arm) and the EXP-215 rotation-augmented frame head with its own EXP-214 reader (`rotated` arm), each reader trained only on its own `840` fit crops, and selects one arm per board by the reader's own mean absolute logit over visible cells (rotated iff strictly greater, else baseline), with the opposite-arm selection as control; the card was fixed before the run. Attempt 1 failed on a numpy median call in the selection summary (V-431); the repaired harness at clean `2d82f82` passed all nine gates in all three seeds (receipt `runs/exp220-confidence-dual-attempt2-job.json`, `2,180.112` s, peak `4,108,206,080` B under `5,632` MiB); `void` is `false`, the kill fires in every seed, attribution is `confidence-dual-selection-fails`, and all five claims are refused. Candidate clean pooled F1 is `0.958865`/`0.897933`/`0.950152` against baseline `0.956647`/`0.946244`/`0.969402`, rotated arm `0.915730`/`0.914941`/`0.921413`, control `0.913426`/`0.961797`/`0.941831`, and per-board truth oracle selection `0.968241`/`0.969428`/`0.969992`. The median reader confidence is `8.818120`/`8.988641`/`8.766994` for baseline against `8.044048`/`8.536444`/`8.520316` for rotated (median gap `-0.890312`/`-0.424124`/`-0.462775`), and the clean rotated-selected share is `0.008333`/`0.358333`/`0.333333`. Rotated-selected shares are `0.300000`/`0.891667`/`0.866667` at `client_rotate_+5`, `0.083333`/`0.658333`/`0.700000` at `-5`, `0.041667`/`0.441667`/`0.358333` at `aspect_0.92` and `0.016667`/`0.375000`/`0.341667` at `aspect_1.08`. The rotation-gap claim is **refused** (seed 0 `+5` candidate `0.763559` and `-5` `0.706420`; seed 1 `-5` `0.840241` with frame `0.479478` cells; seed 2 meets both); the clean-population claim is **refused** in seed 1 (`0.897933` against baseline `0.946244`, shortfall `0.048311`); the geometry-variant claim is **refused** in seed 1 (`aspect_0.92` difference `-0.052488`, `aspect_1.08` `-0.040962`); the control claim is **refused** in seeds 1 and 2 (`-0.063864` and `0.008321` candidate minus control); the clean-frame-error claim is **refused** in seed 1 (median `0.399636` against baseline `0.261093`). The kill fires in every seed: seed 0 on `rotate_plus5_below` (`0.763559` below `0.800000`), seeds 1 and 2 on `control_gap_below` (`-0.063864` and `0.008321` below `0.020`). The truth oracle selector beats both arms in every seed, so the arms are complementary and the selector signal is the failure. Report `docs/exp220-confidence-dual.json`; next card EXP-221 clean-warm-started rotation fine-tune.

**EXP-219 (2026-12-16): a teacher-anchored rotation-augmented frame head keeps the rotation gain and the clean-frame-error claim but still fails the clean-population and geometry-variant claims.** The candidate trains one rotation-augmented student on rotated truth frames (rotation uniform in `[-8, 8]` degrees, seed `215000 + epoch`) plus a clean-input consistency term to the frozen EXP-212 clean teacher (`DISTILL_WEIGHT = 1.0`), feeding the EXP-214 calibrated-mixture reader, with baseline the EXP-212 clean frame head plus the same reader reproduced exactly and control the same anchored trainer with permuted frame targets and teacher outputs (seed `211999`) and flipped read labels; the card was fixed before the run. All eight gates pass in all three seeds at clean `e754e5b` (receipt `runs/exp219-teacher-anchored-rotation-job.json`, `3,108.274` s, peak `4,163,096,576` B under `5,632` MiB); `void` is `false`, the kill does not fire, and attribution is `teacher-anchored-rotation-frame-gap-closed-clean-short`. Candidate clean pooled F1 is `0.896088`/`0.916854`/`0.896939` against baseline `0.956647`/`0.946244`/`0.969402`, control pooled `0.002741`/`0.003941`/`0.002361`, candidate minus control `0.893347`/`0.912913`/`0.894579`, and truth-frame pooled baseline `0.958018`/`0.960227`/`0.970327` against candidate `0.965042`/`0.962771`/`0.954008`. The rotation-gap claim is **met** in all three seeds: at `client_rotate_+5` candidate learned pooled is `0.921977`/`0.951395`/`0.914020` against baseline `0.722689`/`0.727723`/`0.731937` (improvement `0.199288`/`0.223671`/`0.182083`), with frame error `0.214460`/`0.259561`/`0.281121` cells against baseline `0.601968`/`0.665269`/`0.609275`; at `client_rotate_-5` candidate is `0.949847`/`0.950336`/`0.880452` against `0.676053`/`0.641478`/`0.704080` (improvement `0.273795`/`0.308858`/`0.176371`), with frame error `0.258036`/`0.267101`/`0.345632` cells against `0.658984`/`0.672929`/`0.641386`; at diagnostic `client_rotate_+8` candidate is `0.936570`/`0.946185`/`0.906215` against baseline `0.553186`/`0.565559`/`0.573238`, with frame error `0.342782`/`0.357461`/`0.464114` against `1.067650`/`1.032519`/`1.055537`. The clean-population claim is **refused** in every seed (clean pooled shortfalls `0.060560`/`0.029390`/`0.072463` against the `0.020` harm margin; `fourwide` accuracy p50 `0.935000` in seeds 0/2 and p95 `0.870405` in seed 2); the geometry-variant claim is **refused** (aspect differences `-0.087628`/`-0.071305`, `-0.065654`/`-0.011322`, `-0.106106`/`-0.103714`); the control and clean-frame-error claims are **met** (clean median `0.275240`/`0.313743`/`0.237853` against baseline `0.225122`/`0.261093`/`0.234896`, p95 `0.495084`/`0.392508`/`0.587695`, p99 `0.513873`/`0.427484`/`0.622501`). The clean loss is at the student frame head: candidate truth-frame pooled is near baseline, and the clean frame error tail rises while the aspect variants lose `0.07`-`0.11`. Report `docs/exp219-teacher-anchored-rotation.json`; next card EXP-220 confidence-selected dual frame heads with separate readers.

**EXP-218 (2026-12-16): a learned small-versus-large rotation gate under-routes large rotations and fires the kill, closing the gated-dual line.** The candidate trains the unchanged EXP-212 clean frame head and the EXP-215 rotation-augmented frame head (rotation uniform in `[-8, 8]` degrees, seed `215000 + epoch`), a binary `GateNet` on balanced synthetic total orientation in `[-2, 2]` versus `[4, 8]` degrees (seed `218000 + epoch`), selects the rotated head when the gate logit is positive and the clean head otherwise with no inference resampling, and trains the calibrated reader on both heads' `1,680` paired fit crops; the card was fixed before the run. Attempt 1 failed at clean `6527459` on a gate mask shape (V-430); the repaired harness at clean `4b4c298` passed all eight gates in all three seeds (receipt `runs/exp218-gated-dual-attempt3-job.json`, `5,009.862` s, peak `4,195,078,144` B under `5,632` MiB); `void` is `false`, the kill fires, and attribution is `gated-dual-head-no-rotation-gain`. Candidate clean pooled F1 is `0.950936`/`0.971525`/`0.969920` against baseline `0.956647`/`0.946244`/`0.969402`, control pooled `0.018027`/`0.017391`/`0.007111`, candidate minus control `0.932909`/`0.954134`/`0.962809`, and truth-frame pooled baseline `0.958018`/`0.960227`/`0.970327` against candidate `0.923899`/`0.941575`/`0.967119`. The rotation-gap claim is **refused** (seed 1 meets it): at `client_rotate_+5` candidate learned pooled is `0.722898`/`0.882885`/`0.706661` against baseline `0.722689`/`0.727723`/`0.731937` (improvement `0.000209`/`0.155162`/`-0.025276`), with frame error `0.597431`/`0.282768`/`0.609275` cells against baseline `0.601968`/`0.665269`/`0.609275`; at `client_rotate_-5` candidate is `0.765227`/`0.859919`/`0.688818` against `0.676053`/`0.641478`/`0.704080` (improvement `0.089174`/`0.218441`/`-0.015263`), with frame error `0.652865`/`0.265550`/`0.639462` against `0.658984`/`0.672929`/`0.641386`; at diagnostic `client_rotate_+8` candidate is `0.760059`/`0.842468`/`0.684315` against baseline `0.553186`/`0.565559`/`0.573238`, frame error `0.438100`/`0.417495`/`1.030505` against `1.067650`/`1.032519`/`1.055537`, and truth-frame pooled stays high. The clean-population claim is **met** in all three seeds: `fourwide` p50 `0.954885`/`0.960769`/`0.931783` against banked `0.401248`/`0.404830`/`0.390751`, p95 `0.973913`/`0.980495`/`0.958998`, p99 `0.977865`/`0.993158`/`0.971727`, cell-accuracy p50 `0.985000`/`0.987500`/`0.980000`. The geometry-variant claim is **refused** in seed 0 only (`aspect_0.92` `0.943359` vs `0.961098`, difference `-0.017739`; `aspect_1.08` `0.949719` vs `0.960000`, difference `-0.010281`; `client_rotate_+2` `0.860187` vs `0.942431`, difference `-0.082244`; `client_rotate_-2` `0.877527` vs `0.933673`, difference `-0.056145`), while seeds 1 and 2 hold all four. The control claim is **met** and the frame-error claim is **met** in all three seeds: clean learned-frame median is `0.225122`/`0.261093`/`0.234896` cells, exactly baseline, with candidate p95 `0.332230`/`0.447308`/`0.466107` and p99 `0.366185`/`0.467142`/`0.473232`. The kill fires in seeds 0 and 2 on `rotate_plus5_below` (`0.722898` and `0.706661` below `0.800000`), closing the gated-dual ground. Diagnosis: the router sends 0% of clean and +/-2 boards to the rotated head and only 25%/53.333%/0% at `+5` (40.833%/53.333%/1.667% at `-5`; 54.167%/67.500%/23.333% at `+8`), with clean gate median logit `-9.2561`/`-12.3116`/`-14.7249`; in seed 1 where it routes about half of `+5` and `-5`, every rotation clause clears (frame `0.282768`/`0.265550` cells), so route coverage, not the rotated head's residual error, is the failure. The EXP-217 fit-scale issue is removed: no inference resampling, clean boards route entirely to the clean head, and clean frame medians equal baseline exactly; the remaining clean and geometry cost is the reader trained on paired head crops (seed 0 truth-frame oracle drops from `0.958018` to `0.923899`). Report `docs/exp218-gated-dual.json`; DIRECTION addendum one hundred and forty-four. Next: a teacher-anchored rotation-augmented frame head (EXP-219).

**EXP-217 (2026-12-16): a separate orientation head fails to close the rotated localisation gap and fires the kill in every seed.** The candidate trains a separate `AngleNet` on synthetic rotations in `[-8, 8]` degrees (seed `217000 + epoch`), rotates the input by the predicted correction, runs the unchanged EXP-212 frame head, and maps the prediction back; the card was fixed before the run. All eight gates pass in all three seeds at clean `a8b9bf4` (receipt `runs/exp217-orientation-frame-job.json`, `5,073.895` s, peak `4,086,263,808` B under `5,632` MiB); `void` is `false`, the kill fires, and attribution is `orientation-head-fails`. Candidate clean pooled F1 is `0.948810`/`0.911790`/`0.870023` against baseline `0.956647`/`0.946244`/`0.969402` and the `0.560030` bar over banked `0.540030`, with control pooled `0.006610`/`0.001079`/`0.003209` and candidate minus control `0.942199`/`0.910712`/`0.866815`; truth-frame pooled is baseline `0.958018`/`0.960227`/`0.970327` and candidate `0.958630`/`0.935203`/`0.942509`. The rotation-gap claim is **refused**: at `client_rotate_+5` candidate learned pooled is `0.683160`/`0.703572`/`0.678954` against baseline `0.722689`/`0.727723`/`0.731937` (improvement `-0.039529`/`-0.024151`/`-0.052983`), with frame error `0.735228`/`0.688320`/`0.720751` cells against baseline `0.601968`/`0.665269`/`0.609275`; at `client_rotate_-5` candidate is `0.682695`/`0.684517`/`0.683702` against `0.676053`/`0.641478`/`0.704080` (improvement `0.006642`/`0.043039`/`-0.020378`), with frame error `0.732097`/`0.656309`/`0.645260` against `0.658984`/`0.672929`/`0.641386`; diagnostic `client_rotate_+8` candidate is `0.484519`/`0.526724`/`0.471487` against baseline `0.553186`/`0.565559`/`0.573238`, frame error `1.295619`/`1.181437`/`1.186157` against `1.067650`/`1.032519`/`1.055537`, and truth-frame pooled `0.960876`/`0.938225`/`0.941176` against baseline `0.963075`/`0.963733`/`0.972057`. The clean-population claim is **refused** in seeds `1` and `2` (pooled `0.911790` and `0.870023` below baseline minus `0.020`, and seed 2 `fourwide` p95 `0.881859` below `0.900000`), though seed 0 meets it (`0.948810` within harm); the geometry-variant claim is **refused** in seeds `1` and `2` (`aspect_0.92` differences `-0.076263` and `-0.138012`, `aspect_1.08` `-0.032458` and `-0.089406`, `client_rotate_+2` `-0.036219` and `-0.097618`, `client_rotate_-2` `-0.037721` and `-0.089430` against the `0.030` margin) while seed 0 holds all four. The control claim is **met** and the frame-error-kept claim is **met** in all three seeds: clean learned-frame median is `0.224510`/`0.245703`/`0.244224` cells against baseline `0.225122`/`0.261093`/`0.234896`, with candidate `p95` `0.375284`/`0.368789`/`0.493364` and `p99` `0.417487`/`0.432178`/`0.551665`. The kill fires in every seed on `rotate_plus5_below`, closing the orientation-head line. Diagnosis from the angle breakdown: the head predicts the correction sign but under-corrects large rotations (clean median absolute error `0.604041`/`0.319671`/`0.813809` degrees, p95 `1.611964`/`1.969994`/`1.932746`; at `+5` predicted correction `-4.421175`/`-3.743403`/`-4.122912` degrees against `-5`, median absolute error `0.586553`/`1.256239`/`0.877443`; at `-5` `+3.135180`/`+2.381101`/`+2.542640` against `+5`, error `1.865354`/`2.618541`/`2.457715`; at `+8` `-6.138816`/`-4.813835`/`-5.593034` against `-8`, error `1.862314`/`3.190664`/`2.408096`). The correction warp also scales content by `fit` (about `0.91` at `5` degrees and `0.82` at `8`), unlike the renderer's expanded-canvas rotation, so the clean frame head sees an out-of-distribution scale/border even at small residual; at `+5` seed 0 with `0.59` degrees residual the frame error still rises to `0.735` cells against `0.602`. The rotated fit crops also degrade the reader (truth-frame pooled drops in seeds `1`/`2`). Report `docs/exp217-orientation-frame.json`; DIRECTION addendum one hundred and forty-three. Next: a learned small-versus-large rotation gate selects between the unchanged EXP-212 clean head and the EXP-215 rotation-augmented head without resampling the input.

**EXP-216 (2026-12-16): a mixture-augmented frame head keeps the rotated localisation gain but still fails the clean-population, geometry-variant and clean-frame-error claims.** The candidate trains the EXP-212 frame head with a `0.5` probability mixture of unrotated samples and samples rotated uniform in `[-8, 8]` degrees (seed `216000 + epoch`) feeding the EXP-214 calibrated-mixture reader, with the card fixed before the run. All eight gates pass in all three seeds; the 3-seed report is at clean `6aeedce` (receipt `runs/exp216-mixture-frame-job.json`, `2,934.01` s, peak `4,168,454,144` B under `5,632` MiB); `void` is `false`, the kill does not fire, and attribution is `mixture-augmented-frame-gap-closed-clean-short`. Candidate clean pooled F1 is `0.885189`/`0.904880`/`0.896139` against baseline `0.956647`/`0.946244`/`0.969402` and the `0.560030` bar over banked `0.540030`, with control pooled `0.025952`/`0.024122`/`0.010193` and candidate minus control `0.859237`/`0.880758`/`0.885947`; truth-frame pooled is baseline `0.958018`/`0.960227`/`0.970327` and candidate `0.955810`/`0.957838`/`0.959453`. The rotation-gap claim is **met**: at `client_rotate_+5` candidate learned pooled is `0.925717`/`0.940752`/`0.919052` against baseline `0.722689`/`0.727723`/`0.731937` (improvement `0.203028`/`0.213029`/`0.187115`), with frame error `0.263072`/`0.238315`/`0.245785` cells against baseline `0.601968`/`0.665269`/`0.609275`; at `client_rotate_-5` candidate is `0.929394`/`0.947153`/`0.900912` against `0.676053`/`0.641478`/`0.704080` (improvement `0.253342`/`0.305675`/`0.196832`), with frame error `0.319325`/`0.306186`/`0.349001` against `0.658984`/`0.672929`/`0.641386`; diagnostic `client_rotate_+8` candidate is `0.949201`/`0.933747`/`0.901796` against baseline `0.553186`/`0.565559`/`0.573238`, frame error `0.294675`/`0.421973`/`0.435711` against `1.067650`/`1.032519`/`1.055537`, and truth-frame pooled `0.958952`/`0.961633`/`0.965396` against baseline `0.963075`/`0.963733`/`0.972057`. The clean-population claim is **refused** in every seed: candidate pooled is more than `0.020` below baseline in all three seeds (shortfalls `0.071459`/`0.041365`/`0.073263`), all three seeds have `fourwide` cell accuracy p50 `0.935000`/`0.940000`/`0.935000` below `0.950000`, and all three have `fourwide` p95 `0.859240`/`0.887079`/`0.869318` below `0.900000`, though every client median beats its banked median and every p99 clause clears. The geometry-variant claim is **refused**: `aspect_0.92` candidate is `0.888306`/`0.886401`/`0.881652` against baseline `0.961098`/`0.944240`/`0.970456` and `aspect_1.08` candidate is `0.884919`/`0.913059`/`0.856817` against baseline `0.960000`/`0.938890`/`0.964658`, so the `0.030` no-harm margin fails on `aspect_0.92` in every seed (shortfalls `0.072792`/`0.057839`/`0.088804`) and on `aspect_1.08` in seeds `0` and `2` (shortfalls `0.075081` and `0.107841`; seed 1 shortfall `0.025831` stays within margin), while `client_rotate_+2` candidate `0.948641`/`0.957257`/`0.939762` against baseline `0.942431`/`0.925862`/`0.951971` and `client_rotate_-2` candidate `0.927384`/`0.950638`/`0.929431` against baseline `0.933673`/`0.901299`/`0.953986` hold. The control claim is **met**; the frame-error-kept claim is **refused** in seeds `0` and `2`: clean learned-frame median is `0.334088`/`0.330325`/`0.310038` cells against baseline `0.225122`/`0.261093`/`0.234896`, with candidate `p95` `0.652388`/`0.496013`/`0.680512` and `p99` `0.749042`/`0.530009`/`0.711346`. Report `docs/exp216-mixture-frame.json`; DIRECTION addendum one hundred and forty-two.

**EXP-215 (2026-12-15): a rotation-augmented frame head closes the rotated localisation gap but fails the clean-population and geometry-variant claims.** The candidate trains the EXP-212 frame head with label-preserving rotation augmentation uniform in `[-8, 8]` degrees (seed `215000 + epoch`) feeding the EXP-214 calibrated-mixture reader, with the card fixed before the run. All eight gates pass in all three seeds; the 3-seed report is at clean `d0363a4` (receipt `runs/exp215-rotation-frame-job.json`, `2,742.33` s, peak `4,140,982,272` B under `5,632` MiB); `void` is `false`, the kill does not fire, and attribution is `rotation-augmented-frame-gap-closed-clean-short`. Candidate clean pooled F1 is `0.915730`/`0.914941`/`0.921413` against baseline `0.956647`/`0.946244`/`0.969402` and the `0.560030` bar over banked `0.540030`, with control pooled `0.010820`/`0.002033`/`0.017047` and candidate minus control `0.904910`/`0.912907`/`0.904366`; truth-frame pooled is baseline `0.958018`/`0.960227`/`0.970327` and candidate `0.964733`/`0.960395`/`0.969247`. The rotation-gap claim is **met**: at `client_rotate_+5` candidate learned pooled is `0.910922`/`0.930153`/`0.957892` against baseline `0.722689`/`0.727723`/`0.731937` (improvement `0.188233`/`0.202429`/`0.225955`), with frame error `0.327427`/`0.223510`/`0.218354` cells against baseline `0.601968`/`0.665269`/`0.609275`; at `client_rotate_-5` candidate is `0.927080`/`0.953554`/`0.933218` against `0.676053`/`0.641478`/`0.704080` (improvement `0.251027`/`0.312076`/`0.229138`), with frame error `0.264952`/`0.228786`/`0.251949` against `0.658984`/`0.672929`/`0.641386`; diagnostic `client_rotate_+8` candidate is `0.919292`/`0.940152`/`0.939615` against baseline `0.553186`/`0.565559`/`0.573238`, frame error `0.403413`/`0.406048`/`0.308284` against `1.067650`/`1.032519`/`1.055537`, and truth-frame pooled `0.965974`/`0.963363`/`0.969818` against baseline `0.963075`/`0.963733`/`0.972057`. The clean-population claim is **refused** in every seed: candidate pooled is more than `0.020` below baseline in all three seeds (within-harm clause fails), seed 0's `fourwide` cell accuracy p50 `0.945000` and seed 1's `0.937500` are below `0.950000`, and seed 1's `fourwide` p95 `0.895509` is below `0.900000`, though every client median beats its banked median and every `p95`/`p99` clause clears elsewhere. The geometry-variant claim is **refused**: `aspect_0.92` candidate is `0.893490`/`0.896897`/`0.917612` against baseline `0.961098`/`0.944240`/`0.970456` and `aspect_1.08` candidate is `0.886330`/`0.915743`/`0.926239` against baseline `0.960000`/`0.938890`/`0.964658`, so the `0.030` no-harm margin fails on `aspect_0.92` in every seed (shortfalls `0.067608`/`0.047343`/`0.052844`) and on `aspect_1.08` in seeds `0` and `2` (shortfalls `0.073670` and `0.038420`; seed 1 shortfall `0.023147` stays within margin), while `client_rotate_+2` candidate `0.950251`/`0.955253`/`0.950974` against baseline `0.942431`/`0.925862`/`0.951971` and `client_rotate_-2` candidate `0.948014`/`0.946966`/`0.942924` against baseline `0.933673`/`0.901299`/`0.953986` hold. The control claim is **met** and the frame-error-kept claim is **met**: clean learned-frame median is `0.256490`/`0.324573`/`0.279792` cells against baseline `0.225122`/`0.261093`/`0.234896`, with candidate `p95` `0.365199`/`0.556155`/`0.380031` and `p99` `0.406595`/`0.584043`/`0.460736`. Report `docs/exp215-rotation-frame.json`; DIRECTION addendum one hundred and forty-one. Attempt 1 (`runs/exp215-rotation-frame-attempt1*`) measured every variant arm in the baseline frame (V-428); its report is retained and not used.
**EXP-213 showed a frame-jittered read head removes the `fourtris` read-side loss and lifts every held-out client past its banked median.** Training the reader under `+/-0.5` cell translation and `+/-0.03` pitch-scale jitter of each rectified crop, with the EXP-212 frame head unchanged, lifts reader pooled F1 to `0.971853`/`0.959602`/`0.978930` against the `0.560030` bar (`+0.431823`/`+0.419572`/`+0.438900` over `0.540030`), with client medians `fourtris` `1.000000`/`1.000000`/`1.000000`, `fourwide` `0.958261`/`0.958325`/`0.947368`, `blueprint` `0.983103`/`0.956439`/`1.000000`; every client median beats its banked median (`fourtris` `+0.291723`/`+0.297978`/`+0.298205`, `fourwide` `+0.557013`/`+0.553495`/`+0.556617`, `blueprint` `+0.295810`/`+0.264318`/`+0.308392`). Truth-frame read is kept (`0.966345`/`0.963068`/`0.959666` pooled, every client median `>= 0.900000`), control pooled is `0.000915`/`0.004183`/`0.079372`, and the learned-frame occupied logit shift shrinks from the diagnostic `-22.825` to a median `-0.911525`/`-1.001535`/`-0.366404`; best swept F1 (`0.972497`/`0.964742`/`0.979971`) is at most `0.005140` above the shipped `0.0` threshold, so no calibrated threshold is adopted. Frame error is unchanged at `0.225122`/`0.261093`/`0.234896` cells (`fourwide` `0.219478`/`0.180815`/`0.442744`, frozen `4.008605`). `src/` is untouched, `0.455638` stays deployed and `0.540030` banked. Report `docs/exp213-frame-jitter.json`; attribution `frame-jitter-reader-adopts` (DIRECTION addendum one hundred and thirty-nine).

**EXP-212 showed the palette-normalised frame head localises `fourwide` and fixes the client, while the remaining shortfall is the `fourtris` read at the learned frame.** Per-image per-channel standardisation of the `192 x 216` frame input and `60` frame epochs cut median frame error to `0.225122`/`0.261093`/`0.234896` cells from frozen `4.008605` and `fourwide` learned-frame error to `0.219478`/`0.180815`/`0.442744` cells from frozen `6.599661`, lifted `fourwide` median F1 to `0.891813`/`0.935065`/`0.931818` (banked `0.401248`/`0.404830`/`0.390751`) and pooled F1 to `0.833269`/`0.667787`/`0.797546` (bar `0.560030`); truth-frame diagnostic `0.986493`/`0.989189`/`0.985792`, control `0.003152`/`0.006506`/`0.050458`, `fourwide` AUROC `0.981916`/`0.989311`/`0.988366`. Claim `2` and claim `3` are met; claim `1` is refused overall on `fourtris` harm in seeds `1` and `2` (`0.229391`/`0.641711` against banked `0.708277`/`0.701795`, gaps `-0.472631`/`-0.060084`), with `blueprint` at `0.857143`/`0.748703`/`0.871381`. The decomposition gives `frame_component_pooled` `0.153224`/`0.321402`/`0.188246` and per-client frame components `fourtris` `0.240721`/`0.757348`/`0.405619`, `fourwide` `0.064782`/`0.041362`/`0.027496`; `fourtris` learns its frame to `0.205794`/`0.258809`/`0.191340` cells and reads `1.000000` pooled at truth, so the remaining term is the read head's F1 at the `0.0` threshold under a sub-cell learned-frame offset, not localisation. `docs/exp212-frame-norm.json`, DIRECTION addendum one hundred and thirty-eight. `src/` is untouched, `0.455638` stays deployed and `0.540030` banked.

**EXP-211 learned the frame from the prepared image and lifted the trained reader over the banked read, but `fourwide`'s localisation keeps the client policy refused.** A frame head (`192 x 216` prepared image, `(origin, u, v)` output) fitted on the synthetic v4 roster's truth lattices feeds the EXP-210 read head on crops rectified at its own learned frame. Pooled F1 is `0.773867`/`0.777451`/`0.712728` against the `0.560030` bar (banked `0.540030`), with client medians `fourtris` `0.957672`/`0.974611`/`0.820856`, `fourwide` `0.207304`/`0.131466`/`0.386558`, `blueprint` `1.000000`/`1.000000`/`0.963225`; `fourwide` AUROC `0.708706`/`0.671762`/`0.761373`; permuted-frame control `0.121868`/`0.068197`/`0.066864`. Median frame error falls from `4.008605` cells (frozen lattice) to `0.249493`/`0.103525`/`0.569321` (claim `2` met, reductions `3.759111`/`3.905080`/`3.439283` cells); claim `3` met; claim `1` refused because `fourwide` is harmed in seeds `0` and `1`. The truth-frame diagnostic reads `0.985325`/`0.990483`/`0.983928` pooled (`fourwide` median `0.952381`/`0.972973`/`0.946657`), `0.290036`-`0.387914` above EXP-210's granted diagnostic, and decomposes the shortfall into a frame component of `0.211459`/`0.213032`/`0.271200` and a truth-frame read gain of `0.445295`/`0.450453`/`0.443898` over the banked read. The kill does not close the ground; the measured cause is `fourwide`'s learned-frame error `3.679502`/`4.359236`/`2.899232` cells against `<=0.557376` on the other two clients. `docs/exp211-learned-frame.json`, DIRECTION addendum one hundred and thirty-seven. `src/` is untouched, `0.455638` stays deployed and `0.540030` banked.

**EXP-210 trained a whole-board reader from scratch and it stays open with its measured cause: at the shipped frame it reads below the bar, while at the granted frame it clears the banked read.** A `3 -> 16 -> 32 -> 64 -> 64` stride-2 convolutional reader over `160 x 320` crops resampled at the frozen checkpoint's predicted lattice, fitted on `14` v4 training clients x `60` boards a seed (`840` fit boards, three seeds), reads pooled F1 `0.429892`/`0.420970`/`0.434490` against the `0.560030` bar and the banked `0.540030`, with client medians `fourtris` `0.532722`/`0.537712`/`0.516402`, `fourwide` `0.160028`/`0.290000`/`0.268468` and `blueprint` `0.523864`/`0.524027`/`0.549323`, while its board median (`0.413025`/`0.423660`/`0.453079`) sits above the base's `0.398020` and `fourwide`'s shipped AUROC (`0.704789`/`0.713418`/`0.687199`) clears `0.520`. The row-reversed-label control reads `0.002810`/`0.004376`/`0.003309`, so claim `2` is met; claim `1` is refused in all three seeds and `fourwide`'s banked-median gap (`0.241220`/`0.114830`/`0.122283`) exceeds `0.020`; the numeric kill clauses hold, but the stay-open clause applies because `fourwide` stays above chance, so the ground stays open with its measured cause. At the renderer's own lattice the same reader reads `0.695289`/`0.629808`/`0.596014` pooled (`fourtris` and `blueprint` about `0.76`-`0.79`, `fourwide` `0.323980`/`0.060124`/`0.039779`), so the predicted frame costs `0.16`-`0.27` pooled and `fourwide` fails even at the granted frame. `docs/exp210-trained-reader.json`, DIRECTION addendum one hundred and thirty-six; V-427. `src/` is untouched, `0.455638` stays deployed and `0.540030` banked.

**EXP-209 priced the box-geometry row and the kill fired: the flat-line detector finds other rectangles, not the panel's rectangle.** A label-free flat-line box detector in EXP-187's determined column band, with the slot placed at `top + alpha * (bottom - top)` (`alpha` the median over ten fitted layouts' `80` boards), returns a box on `152` of `164` boards and two boxes (both arms anchored) on `72` of the `84` decision boards, with `alpha` scattering across seeds (`-0.181384`/`1.027745`/`0.065803`). Held-out IoU share is `0.066667`/`0.000000`/`0.000000` on the held-out real-match group and `0.000000` on the held-out layout group, the median absolute row error is `1.174888`/`2.926774`/`1.293155` cells on the held-out real-match group and `1.220553`/`3.682147`/`1.723787` cells on the twelve anchored never-fitted-layout boards, naming is `0.116667`/`0.216667`/`0.100000` and `0.000000`/`0.125000`/`0.125000` against `0.50`, and the pooled share margin to the runner-up-box control is `0.000000` against `+0.20`. Both claims are refused in all three seeds and the pooled held-out median absolute row error over the anchored boards (`1.193247`/`2.995333`/`1.436897` cells) exceeds `0.60` every seed, so the V-419 kill fires (`36`/`36` split) and the box-geometry vertical read closes on the ten fitted layouts. `docs/exp209-box-anchor.json`, DIRECTION addendum one hundred and thirty-five. `src/` is untouched, `0.455638` stays deployed and `0.540030` banked.

**EXP-208 priced the caption-anchored row and the kill fired: the detector finds the slot content, not the caption.** A label-free text-run detector in EXP-187's determined column band, with the slot placed at `caption_top + k * caption_height` (`k` the median over ten fitted layouts' `80` boards), reads `k` **negative** (`-0.755473`/`-0.679926`/`-0.679926`), a text run on only `60` of `164` boards and an anchor on `20` of the `84` decision boards. Held-out IoU share is `0.000000` on both decision groups, the median absolute row error is `0.104029`/`0.075798`/`0.075798` cells on the six anchored held-out real-match boards and `6.409275`/`6.424763`/`6.424763` on the fourteen anchored never-fitted-layout boards, naming is `0.100000`/`0.125000` against `0.50`, and the pooled share margin to the next-run control is `0.000000` against `+0.20`. Both claims are refused in all three seeds and the pooled held-out median absolute row error over the anchored boards (`3.012393`/`2.978586`/`2.978586` cells) exceeds `0.60` every seed, so the V-419 kill fires (`10`/`10` split) and the caption-anchored vertical read closes on the ten fitted layouts. The panel-row obstacle stays open for a box-derived anchor. `docs/exp208-caption-anchor.json`, DIRECTION addendum one hundred and thirty-four. `src/` is untouched, `0.455638` stays deployed and `0.540030` banked.

**EXP-207 fitted a pixel read of the determined column band to the hold panel's row and the kill fired.** A ridge read of the prepared frame's `+-48` px band around EXP-187's predicted column (`24 x 160` features), fitted on ten fitted layouts' `80` boards, memorises its own layouts to `0.006`-`0.010` cells median absolute row error (IoU share `0.696`-`0.958`) and lands **`0.000`** IoU share on all `84` held-out boards in every seed: held-out real-match median abs dy `2.383601`/`2.488879`/`2.497192` cells, never-fitted layouts `2.772`/`2.874`/`2.786`, against EXP-187's constant row `4.668`/`3.288` and a `0.60`-cell tolerance. Naming is `0.167`-`0.250` against `0.50`, the pooled margin to the permuted-target control is `-0.047619`/`-0.023810`/`-0.059524` against `+0.20`, and both claims are refused in all three seeds; the pooled held-out median abs dy exceeds `0.60` cells every seed so the V-419 kill fires (`42`/`42` split), closing this fitted linear pixel-read family on ten fitted layouts. The panel-row obstacle stays open for a caption or box read without a fitted-layout row label. `docs/exp207-panel-row.json`, DIRECTION addendum one hundred and thirty-three. `src/` is untouched, `0.455638` stays deployed and `0.540030` banked.

**EXP-206 measured the read's stability under a fixed input gain and the kill fired: the abstention ground closes.**
The mean absolute probability change over visible cells under a `1.02` gain spans only `0.000119917`-`0.005733020` (flip rate `0.000792`) and settles `0.190000` at coverage `0.75` against the margin control's `0.182833` (pooled ratio `1.039198`, balanced `1.041026`, bar `0.80`) and `0.171917` at `0.50` (`0.792091` pooled, `0.987305` balanced). The per-client bound is met (`fourwide` improves by `0.028375`), the AUROC is `0.480000` - below chance - so both claims are refused and the kill fires on every clause. **No abstention instrument is claimed and `src/` is untouched.** V-423 (density arm definition) was recorded and repaired.

**EXP-205 fitted the same risk to the pooled per-cell rate and refused it: the fit collapses to the margin rule.**
The pooled target puts most weight on the margin (`1.285510`/`0.906824`/`1.626741` against density `-1.385625`/`-1.022600`/`-0.141332`), reads a pooled ratio to
the control of `0.987846`/`0.990884`/`1.000000` and a balanced ratio of `0.999279`/`1.001746`/`1.000000`, clears the pooled bar at `0.50`
(`0.696487`/`0.696487`/`0.681129`) and fails the balanced one (`1.003637`/`1.003637`/`0.950765`). The per-client bound is met, `fourwide` improving by
`0.022625`-`0.042625`. The AUROC (`0.521389`/`0.521944`/`0.556111`) is above `0.520`, so the kill does not fire; the ground stays open and `src/` is
untouched. No abstention object remains over the read's three statistics.

**EXP-204 fitted a three-feature risk score on the fit boards' correctness and refused it.** Softmax density, the
`|logit|` margin and three-view disagreement were fitted to the balanced-error median on the fit boards only, with no
client or family label. The score ranks the median split far above chance (AUROC `0.863611`/`0.853889`/`0.863889` against the margin's
`0.558056`) and lifts the balanced currency (`0.959430`-`0.969269` of the control), but the pooled currency the `0.80x` bar reads rises to
`1.041629`-`1.178669` of the control and `fourwide` is harmed by `0.025701`-`0.037161`. Both claims are refused; the kill's AUROC clause fails so
the kill does not fire and the ground stays open. `src/` is untouched, so the deployed read does not abstain. The guard
gap V-421 is recorded.

**EXP-203 measured the read's own occupancy share as a confidence and refused it.** Density ranks the pooled error well
at coverage `0.50` (`0.732194` of the population) and the balanced error backwards (`1.073939`), because a sparse board is mostly
empty cells; at `0.75` it loses to the margin rule the record already refused (`0.195111` against `0.182833`, ratios `1.067153` pooled
and `1.093239` balanced). Its AUROC for the median split is `0.325833` against the margin's `0.558056`, so both claims are refused and the
kill fires on every clause. No label-free confidence remains; the abstention ground keeps one object, a per-board risk
fitted on the fit boards, and the margin is the only label-free statistic that ranks better than chance (`0.842x`).
`src/` is untouched.

**EXP-202 measured three-view agreement as a confidence and refused it.** Three label-free views of each board - the
shipped read, EXP-193's featurisation and a `0.9` resample - agree on dense boards, where the read's errors concentrate,
so the confidence ranks its own errors antagonistically: settled risk `0.221056` at coverage `0.75` against the control's
`0.231222`/`0.224222`/`0.219611` (bar `0.80x`) and `0.226167` at `0.50` against the population's `0.217042`. Both claims are refused and the
view-consensus confidence ground is closed (V-419). The abstention ground keeps one object: a per-board risk fitted on
the fit boards, which must clear `0.80x` where the margin scored `0.881x`. `src/` is untouched.

**EXP-201 routed three clustered experts from pixels and closed the capacity ground.** With no client label the read
clusters boards by depth and shape, fits one expert per cluster, and routes each board by its own descriptor: `0.509645`/`0.539523`/
`0.514599` against `0.489135`/`0.441354`/`0.488980` with the route randomised, so the route carries information (`+0.020510`-`+0.098169`). It still
loses the banked read (`0.030385`/`0.017608`) and `fourwide`'s granted AUROC `0.373372`/`0.476789`/`0.371585` is below `0.520`, so the kill fires and the
read's capacity ground closes with five independent mechanisms. `src/` is untouched.

**EXP-200 fitted capacity first and one pooled calibration second, and the pooled map could not move a relative per-band shift.** Four-parameter pooled calibration over the frozen capacity read lifts `0.491723`/`0.490300`/`0.493835` to `0.492021`/`0.492853`/`0.494026`, where the gap to the banked read is `-0.048010`/`-0.041546`/`-0.038181`; the identically calibrated permuted control reads `0.531950`/`0.536621`/`0.519921`. Band `2`'s call rate still moves `0.025473` in seed 0 (gate `0.020`) and the fitted map leaves the monotone family (third slope `-0.272437`). `fourwide` pays `-0.071061`-`-0.055056`; its AUROC `0.499110`/`0.522466`/`0.470256` stays above `0.520` in seed 1, so the kill does not fire. `src/` is untouched.

**EXP-199 kept one intercept and moved calibration anyway.** Structure-conditioned slopes (`[1[band=k] * x]`, `256` columns) over a single intercept read `0.491723`/`0.490300`/`0.493835` against the banked `0.540030`/`0.534399`/`0.532207`, while the same-size permuted partition reads `0.532957`/`0.535732`/`0.520343`. The card declared in advance that no band's call rate would move more than `0.10`; band `0` moves from `0.017949` to `0.228991`-`0.210022`, so the account is falsified - one intercept is not one calibration. `fourwide` pays `-0.067362`-`-0.064393` and its AUROC reads `0.502332`/`0.532742`/`0.473886`, above `0.520` in seed 1, so the kill does not fire. `src/` is untouched.

**EXP-198 spent capacity conditionally, and its own permutation beat it.** Four declared bands of the read's own predicted neighbourhood structure (`s = 0`, `s in {1,2}`, `s in {3,5}`, `s in {6,8}`), each with its own `Linear(64,1)`, read `0.501685`/`0.493460`/`0.500684` against the banked `0.540030`/`0.534399`/`0.532207`, while a permuted partition of the same four maps on the same rows reads `0.537128`/`0.531346`/`0.536816` - level with the banked read and `0.035443`-`0.037886` above the structured arm. The band maps do lift the two sparse bands (`0.084396` -> `0.254306` and `0.301262` -> `0.639529` in seed 0) while band `3` falls `0.008495` in seed `1`, so the cause is calibration: four maps each fitted on one band's prevalence lose the pooled decision. `fourwide` pays `0.044909`-`0.054426`; its granted-frame AUROC holds `0.527892`/`0.551991`/`0.492737`, so the kill does not fire and the capacity ground stays open. `src/` is untouched.

**EXP-197 opened the read's own capacity: a declared quadratic term buys one client and charges two.** Appending the `120` pairwise products of the `16` highest-variance features to the `64`-wide linear read (`184` dimensions) reads `0.529275`/`0.540923`/`0.542948` against the banked `0.540030`/`0.534399`/`0.532207` - at most `+0.010741`, `0.017082` short of the `0.560030` bar in the best seed - while `fourtris` loses `0.024693`-`0.031194` and `blueprint` `0.020626`-`0.028487` of their own medians, both beyond the `0.020` bound. Its size-matched scrambled-pair control (`0.514076`/`0.504226`/`0.546127`) is not reliably behind it, so the effect is not the structure. `fourwide`'s granted-frame AUROC holds `0.5304`-`0.5441`, so the kill does not fire and the capacity ground stays open. `src/` is untouched.

**EXP-196 closed the fit's board population: which boards the read is fitted on is not the lever either.** Selecting `180` boards a training client from `360` candidates so each hole-count tercile contributes `60` reads `0.526283`/`0.525620`/`0.526734` against the banked `0.540030`/`0.534399`/`0.532207` - below the banked read in every seed and `0.034410` short of the `0.560030` bar in the worst - with its scrambled-tercile control level (`-0.009166`/`-0.010408`/`+0.001718`) and `fourwide`'s granted-frame AUROC down to `0.4063`-`0.4613`, below chance. Both claims are refused and the kill fires: the fit population's composition is priced on all three of its axes (appearance, cell depth, board identity) and none moves the read. `src/` is untouched.

**EXP-195 priced the fit population's spatial support: depth reweighting is not the lever.** The same `540` boards' cells, reweighted so the surface band (`0`-`2`), the mid band (`3`-`6`), the deep band (`>= 7`) and empty columns each hold `1/4` of the fit, read `0.536099`/`0.535341`/`0.543115` against the banked `0.540030`/`0.534399`/`0.532207` - `0.024689` short of the `0.560030` bar in the worst seed - while its transposed-bucket control sits within `0.007294` of it and above it in seed `0`, and seed `0` costs `fourtris` `0.025551` of its median against the `0.020` bound. Both claims are refused, so the depth split is a property of the shipped head's error and not of the read's weighting. The kill does not fire: `fourwide`'s granted-frame AUROC stays `0.5657`-`0.5921`, above `0.520`. `src/` is untouched.

**EXP-194 closed the corpus-appearance ground: the fit population's appearance is the wrong lever.** A photometric-jittered copy of every fit board (`0.85` gain, channel permutation, `0.10` offset), applied to fit images only, reads `0.547846`/`0.537023`/`0.537753` pooled against the banked `0.540030`/`0.534399`/`0.532207` - `+0.0026` to `+0.0078`, a quarter of the `0.020` floor - with the board median `0.613856`-`0.618037` and no client harmed beyond the trade. The mis-scoped control collapses to `0.186`-`0.208`, so the extra rows carry real board signal, and that is the cause: the rows teach the map to ignore appearance, and `fourwide`'s granted-frame AUROC falls `0.5797` -> `0.4229`-`0.4740`, below chance. Refused, and the kill fires. The per-client trade is a property of what the fit is asked to be invariant to, not of the read's capacity. `src/` is untouched.

**EXP-193 closed the receptive-field axis with the mirror image of EXP-192.** Keeping a flat region's own level - a
low-frequency pass plus a gain-limited high-pass clipped to `+/-2` local standard deviations, then the same quarter-scale
context - restores `blueprint` (`+0.013` to `+0.031` of its median) and loses the direction: `fourwide` falls
`0.0373`/`0.0945`/`0.0539` and its AUROC goes `0.5797` -> `0.458`-`0.489`, below chance, while the row-reversed control
reads higher than the candidate in all three seeds. The term that carries the cross-client direction is exactly the term
that deletes a flat region's level, so no input featurisation of this family holds both clients inside the `0.020` trade.
The axis is closed; the pooled board median `0.398020` -> `0.633031` is the best in the record and says the read is
capacity-limited on pixels it can already see.

**EXP-192 attacked the pixels a cell receives and found the first mechanism that carries the direction.** A
quarter-scale copy of the image blended into every pixel plus a local contrast normalisation, applied before the unchanged
`prepare_image`: no parameter, no training, the encoder and checkpoint untouched. The read goes `0.540030` banked ->
`0.606689`/`0.602261`/`0.595558`, the board median `0.398020` -> `0.622845`/`0.618803`/`0.611111`, and the unsolved
client's granted-frame AUROC `0.5797` -> `0.9039`/`0.9026`/`0.9042`. The row-reversed control gains `0.0207`-`0.0225`
less, so the gain is the correct spatial arrangement. `src/` takes nothing: `blueprint` loses `0.0206`-`0.0355` of its
median, beyond the `0.020` trade, so the adoption rule refuses a mechanism that works. The input featurisation is the live
axis and the per-client trade is the owner's to set.

**EXP-191 attacked a cell's field of view and refused it.** The last untouched term was the one every earlier card
held fixed: each cell received its own `64` features plus the means of its four one-cell and eight two-cell
neighbours, and a learned `192 -> 64` map fitted on the fit boards returned the new feature vector, with a
column-major-control at the same pixels and cost. The candidate reads `0.491655`/`0.494227`/`0.513775` pooled against
`0.455638` shipped and `0.540030` banked, loses to its wrong-layout control in two of three seeds, and composed with
the banked read reads `0.490412`/`0.480130`/`0.479976`. Its board median rises `0.398020` -> `0.571429`-`0.617216`
while `fourwide` stays at `0.310`-`0.331`. The measured cause: the correct neighbourhood and the column-major one fit
the training rows within `0.004` BCE, so a cell's own features already carry what its neighbours add - widening the
field buys a better fit inside a client and no transfer across clients. `fourwide`'s granted-frame AUROC reaches
`0.315494`/`0.254965`/`0.372610`, the highest in this record, and still below chance. Determination
**`context-stage-fails`**, kill fires, the architecture axis is closed as declared
(`docs/exp191-cell-context.json`, DIRECTION addendum one hundred and seventeen). `src/` is untouched, `0.455638`
deployed and `0.540030` banked.

**EXP-190 attacked the trunk's objective and refused it.** The read side was closed, so the trunk itself was
fine-tuned with one auxiliary term added to its own training step: the same simulated board rendered in two training
clients' styles must expose the same `64` numbers per cell, with a wrong-pairing control at the same cost. The
candidate reads `0.473278`/`0.491511`/`0.462503` pooled against `0.455638` shipped and `0.540030` banked, loses to its
own control by `0.024`-`0.027`, and composed with the banked read reads `0.495524`/`0.528111`/`0.488186`. It lifts the
board median `0.398020` -> `0.836932` and collapses `realmatch_fourwide` `0.401248` -> `0.014337`, its granted-frame
AUROC at `0.068760`-`0.085217`. The measured cause: the features already agree across clients at cosine `0.9959`
before training, so the term had almost nothing to move, and supervised steps at this budget fit appearance instead
of transfer. Determination **`trunk-objective-fails`**, kill fires, the objective axis is closed and the next object is
the trunk's architecture (`docs/exp190-trunk-objective.json`, DIRECTION addendum one hundred and sixteen). `src/` is
untouched, `0.455638` deployed and `0.540030` banked.

**EXP-189 attacked the located cause at the map and refused it.** EXP-188 left one object: `realmatch_fourwide`'s direction
is wrong while its features separate it at `0.955133` fitted on its own rows. The read's map was therefore fitted in a
geometry the client itself supplies - a self-tuned `k = 10` nearest-neighbour graph over that client's own unlabelled cells
and a symmetric normalised Laplacian, added to the ridge estimator with the manifold term trace-normalised to the labelled
data term - against a wrong-structure control on the same pixels and the same cost. The candidate reads
`0.285642`/`0.273936`/`0.283881` pooled at the shipped frame against `0.455638` shipped and `0.540030` banked, and composed
with the banked map `0.371222`/`0.369644`/`0.360716`, so it destroys the read it was meant to repair. Its control reads
`0.238035`/`0.224465`/`0.233523`, so the client's own graph is worth `+0.048`-`+0.050` and the structure is real - what
fails is the step from that structure to the direction. `fourwide`'s granted-frame AUROC moves `0.186`-class ->
`0.329`-class and stays below chance, against the `0.520` bar and the `0.955133` bound. Determination
**`graph-map-fails`**, the card's kill clause fires and the label-free read-side line is closed: the direction is a
property of the frozen trunk, and the next object is the trunk itself (`docs/exp189-graph-map.json`, DIRECTION addendum one
hundred and fifteen). `src/` is untouched, `0.455638` stays deployed and `0.540030` banked.

**EXP-188 measured whether the cross-client inversion is a shift of a client's own feature distribution, and it is
not.** EXP-145's bound - `0.955133` when the map is fitted on a client's own rows - said the information is in the frozen
features; every repair in the record acted on the output. A label-free moment alignment of each client's own unlabelled
cell features (computed from that client's `40` boards, no fit, no label, no parameter) was measured against a
wrong-statistics control arm on the same pixels and the same forward pass. The **second-order** transform raises the
deployed read from `0.455638` to `0.512253`/`0.516568`/`0.515912` pooled at the shipped frame - board median
`0.398020` to `0.517224`/`0.525926`/`0.502874`, seed spread `0.004315` - and beats its control by `0.073426`/`0.082028`/
`0.075310`, so the gain is the covariance term and not a convention artefact. The **first-order** transform reproduces
the inverted client's granted-frame AUROC to the last digit (`0.186100`/`0.175564`/`0.173580`), exactly as one constant
per client must, and the second-order one moves it only to `0.313100`/`0.304700`/`0.305000` - still below chance - so the
anti-ranking is **not** in the feature moments. At the granted placement the level is the larger term: a per-client
constant alone reads `0.698814`/`0.697751`/`0.698297` against the `mixed` arm's `0.536250`/`0.546696`/`0.538257`, board
median `0.899256`/`0.903035`/`0.895084`, with no ranking gain at all. The verdict on the mechanism claim is
**`alignment-fails`** by the card's rule, and the kill clause did not fire because the read claim was met
(`docs/exp188-feature-alignment.json`, DIRECTION addendum one hundred and fourteen). `src/` is untouched, `0.455638`
stays deployed and `0.540030` banked.

**EXP-187 separated the panel's column from its row.** Predicting the hold panel's rectangle from the playfield,
the pitch and the panel offsets fitted on the seven fitted layouts put its **column** within `0.12`, `0.14` and `0.71`
cells on the fitted layouts, the held-out real-match clients and the two never-fitted layouts - against `22.7` cells for
the deployed read - and its **row** within `0.05` cells on the fitted layouts and `1.99`-`4.67` elsewhere, against a panel
`1.17` cells tall. The rectangle therefore fails on panel IoU share `0.000` for all four bar clients and on **naming
agreement** `0.167`-`0.300` there (`0.339` on the fitted layouts against the deployed path's `0.446`), pooled `0.200`
against the deployed **pooled score** `0.455638`; only the offset claim is met (`0.71` cells). The determination is **`rectangle-fails`**
(`docs/exp187-panel-rectangle.json`) and the card's kill clause closed the panel-localization family. The next binding
obstacle is the panel's **row**: an `11`-cell spread with a `0.6`-cell tolerance that the frame and the lattice do not
carry (DIRECTION addendum one hundred and thirteen). `src/` is untouched, `0.455638` deployed, `0.540030` banked.

**EXP-186 measured that pivot and closes the family.** Declaring the window from the playfield and the frame put the
panel inside the pool - best IoU `0.658` on `minimal_light_v4` and `0.819` on `custom_tile_v4`, met on `24` of `24`
boards against `0.000` - and the hold share stayed **`0.000`** because the unchanged score ranks the true slot at a
median **`504.5`** and **`2392`** of about `20,000` candidates and keeps choosing a channel panel on `18` of `24` boards.
The fitted layouts regressed `0.679 -> 0.518`, pooled naming fell to `0.3667` against `0.455638`, the pooled offset rose
to `25.38` cells against `22.7`, and the determination is **`window-fails`** (`docs/exp186-panel-window.json`). The
candidate-crop search family is closed: no sixth variant of that search is admitted, and the next card reads the panel
band as a whole or regresses the slot rectangle from the frame and the lattice (DIRECTION addendum one hundred and
twelve). `src/` is untouched, `0.455638` stays deployed and `0.540030` banked.

**EXP-185 diagnoses instead of searching, and names the pool as the obstacle.** On the whole `164`-board population the
unmodified head's candidate pool reaches IoU `0.5` with the true hold slot on `56` of `56` fitted boards (best `0.734`) and
`60` of `60` held-out real-match boards (`0.678`, best rank median `11`), but on **`0` of `24` boards of `minimal_light_v4`
and `custom_tile_v4`** (best IoU **`0.000`**), where the confident box lands on a declared **queue slot** on `18` of `24`
boards `22.9`-`27.7` cells away. The determination is **`pool-ceiling`** and the arm is none: a measured no-go, since no
score can admit a box its pool never contains. Pooled offset `24.09` cells against EXP-182's `22.7`, pooled naming
`0.3833` against `0.455638`, the fitted layouts `0.679` under `0.839`, `fourwide` `0.000`, all seven claims refused
(`docs/exp185-pool-diagnostic.json`). The pivot is one **domain** card that declares the hold panel's window from the
playfield's own rectangle (DIRECTION addendum one hundred and eleven). `src/` is untouched, `0.455638` stays deployed and
`0.540030` banked.
