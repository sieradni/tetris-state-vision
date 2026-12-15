# Contributor handoff - current state

Status: **2026-12-15**, at the commit that carries this page. This page is the entry point: the state, the gate,
the latest three checkpoints and what comes next. Every earlier checkpoint, unchanged, is in
[CHECKPOINT_LOG.md](CHECKPOINT_LOG.md).

**A tail-calibrated mixture-jitter reader clears the banked bar, the p50/p95/p99 client gates and the mild frame-stress sweep, while the truth residual stays scoring-dominated and large client rotation stays a localisation gap (EXP-214).** At clean `cad0ed2` the `24`-epoch read head trained half on EXP-213 jitter and half on `+/-0.75` cell/`+/-5%` pitch jitter meets all eight gates and all five pre-registered claims in all three seeds (`void` `false`, attribution `calibrated-mixture-reader-holds-ood`). Candidate pooled F1 is `0.956647`/`0.946244`/`0.969402` against the `0.560030` bar over banked `0.540030`, with control pooled `0.002597`/`0.001800`/`0.060244` and candidate minus control `0.954051`/`0.944445`/`0.909159`. Baseline reader pooled is `0.971853`/`0.959602`/`0.978930`; truth-frame pooled is baseline `0.966345`/`0.963068`/`0.959666` and candidate `0.958018`/`0.960227`/`0.970327`. Candidate client p50 is `fourtris` `0.975552`/`0.982137`/`1.000000`, `fourwide` `0.947368`/`0.946657`/`0.931783`, `blueprint` `0.954771`/`0.934293`/`0.986790`; `fourwide` p95 `0.973998`/`0.982498`/`0.961707` and p99 `0.990488`/`0.990311`/`0.967053`, with `fourtris` and `blueprint` p95/p99 `1.000000`. The truth residual decomposes as baseline `gap_total` `0.033655`/`0.036932`/`0.040334` = `gap_threshold` `0.000220`/`0.002433`/`0.000678` + `gap_scoring` `0.033435`/`0.034499`/`0.039656`, FP loss share `0.795180`/`0.687485`/`0.931321`. Mild stress candidate pooled: `offset_x_+0.75` `0.713796`/`0.718382`/`0.712416`, `offset_x_-0.75` `0.718118`/`0.718975`/`0.725767`, `scale_0.95` `0.943074`/`0.937048`/`0.950750`, `rotate_2` `0.956175`/`0.947934`/`0.965740`. Ungated severe stress candidate pooled: `offset_x_+1.0` `0.704875`/`0.713144`/`0.703753`, `offset_x_-1.0` `0.681091`/`0.681594`/`0.694554`, `scale_0.90` `0.808095`/`0.801439`/`0.818778`, `scale_1.10` `0.755120`/`0.755390`/`0.779709`, `rotate_5` `0.811996`/`0.802623`/`0.827277`. Client variants candidate learned pooled: `aspect_0.92` `0.970456`/`0.944240`/`0.961098`, `aspect_1.08` `0.964658`/`0.938890`/`0.960000`, `client_rotate_+2` `0.951971`/`0.925862`/`0.942431`, `client_rotate_-2` `0.953986`/`0.901299`/`0.933673`, and diagnostic `client_rotate_+5` `0.731937`/`0.727723`/`0.722689` with truth-frame `0.962679`/`0.964581`/`0.971375`. Report `docs/exp214-generalization.json`; DIRECTION addendum one hundred and forty. **A frame-jittered reader tolerates the learned frame's sub-cell offset and lifts every held-out client past its banked target (EXP-213).** Training the read head under `+/-0.5` cell translation and `+/-0.03` pitch-scale jitter of each rectified crop, with the EXP-212 frame head unchanged, lifts learned-frame pooled F1 to `0.971853`/`0.959602`/`0.978930` against the `0.560030` bar (`+0.431823`/`+0.419572`/`+0.438900` over banked `0.540030`), with client medians `fourtris` `1.000000`/`1.000000`/`1.000000` (banked `0.708277`/`0.702022`/`0.701795`), `fourwide` `0.958261`/`0.958325`/`0.947368` (banked `0.401248`/`0.404830`/`0.390751`), and `blueprint` `0.983103`/`0.956439`/`1.000000`; every client median beats its banked median (`fourtris` `+0.291723`/`+0.297978`/`+0.298205`, `fourwide` `+0.557013`/`+0.553495`/`+0.556617`, `blueprint` `+0.295810`/`+0.264318`/`+0.308392`). Truth-frame read is kept (`0.966345`/`0.963068`/`0.959666` pooled, every client median `>= 0.900000`), control pooled is `0.000915`/`0.004183`/`0.079372` (reader minus control `0.970938`/`0.955419`/`0.899558`), and `void` is `false` with attribution `frame-jitter-reader-adopts`. The measured cause was removed: seed-1 occupied mean logit at the learned frame is `+3.132934` against diagnostic `-7.508449`, occupied positive fraction `0.950036` against `0.1389`, and the board occupied-logit shift median is `-1.001535` against `-22.825`; best swept learned F1 (`0.972497`/`0.964742`/`0.979971` at `-0.326399`/`-0.640873`/`+0.492876`) is within `0.005140` of the shipped-threshold F1, so no calibrated threshold is adopted. `frame_component_pooled` is `-0.005508`/`+0.003466`/`-0.019264` (EXP-212 `0.153224`/`0.321402`/`0.188246`); `fourwide` AUROC is `0.998038`/`0.997219`/`0.997864`; learned-frame median error stays `0.225122`/`0.261093`/`0.234896` cells (`fourwide` `0.219478`/`0.180815`/`0.442744`, frozen `4.008605`). `src/` is untouched, `0.455638` stays deployed and `0.540030` banked. **A palette-normalised frame head localises `fourwide` and fixes the client in every seed, and the remaining shortfall is the `fourtris` read at the learned frame (EXP-212).** Per-image per-channel standardisation of the `192 x 216` frame input and `60` frame epochs lift the learned-frame reader to pooled F1 `0.833269`/`0.667787`/`0.797546` against the `0.560030` bar (banked `0.540030`), with client medians `fourtris` `0.857143`/`0.229391`/`0.641711`, `fourwide` `0.891813`/`0.935065`/`0.931818` (banked `0.401248`/`0.404830`/`0.390751`, gaps `+0.490565`/`+0.530235`/`+0.541067`), `blueprint` `0.857143`/`0.748703`/`0.871381`; `fourwide` AUROC `0.981916`/`0.989311`/`0.988366`; control `0.003152`/`0.006506`/`0.050458`. Learned frame error is `0.225122`/`0.261093`/`0.234896` cells from frozen `4.008605`, with `fourwide` `0.219478`/`0.180815`/`0.442744` cells from frozen `6.599661`. Claims `2` and `3` are met; claim `1` is refused overall because `no_client_harmed` fails on `fourtris` in seeds `1` and `2` (gaps `-0.472631`/`-0.060084`), and the kill does not close the ground. The truth-frame diagnostic reads `0.986493`/`0.989189`/`0.985792` pooled, `0.291204`/`0.359380`/`0.389778` above EXP-210's granted diagnostic, with frame component `0.153224`/`0.321402`/`0.188246` and read component `0.446462`/`0.449158`/`0.445762`; the measured cause is the `fourtris` read at the `0.0` threshold under its `0.205794`/`0.258809`/`0.191340` cells learned-frame error (truth-frame read `1.000000` pooled, learned-frame pooled `0.758921`/`0.242652`/`0.594381`, AUROC `0.978588`/`0.789802`/`0.973166`), not `fourwide` localisation. `docs/exp212-frame-norm.json`, addendum one hundred and thirty-eight; `src/` untouched. **A learned frame from the prepared image lifts the trained reader over the banked read, and the harm is `fourwide`'s localisation (EXP-211).** A frame head over the prepared image at `192 x 216` predicts `(origin, u, v)` from the synthetic v4 roster's truth lattice (`840` boards a seed, `30` epochs), and the EXP-210 read head is fitted on crops rectified at that learned frame (`16` epochs). Pooled F1 is `0.773867`/`0.777451`/`0.712728` against the `0.560030` bar (banked `0.540030`) with client medians `fourtris` `0.957672`/`0.974611`/`0.820856`, `fourwide` `0.207304`/`0.131466`/`0.386558`, `blueprint` `1.000000`/`1.000000`/`0.963225`; `fourwide` AUROC `0.708706`/`0.671762`/`0.761373`; permuted-frame control `0.121868`/`0.068197`/`0.066864`. Median frame error falls from `4.008605` cells (frozen lattice) to `0.249493`/`0.103525`/`0.569321` (reductions `3.759111`/`3.905080`/`3.439283`); claim `2` and claim `3` are met, claim `1` is refused because `fourwide` is harmed in seeds `0` and `1` (gaps `0.193944`/`0.273364`), and the kill does not close the ground. The truth-frame diagnostic reads `0.985325`/`0.990483`/`0.983928` pooled (`fourwide` median `0.952381`/`0.972973`/`0.946657`), `0.290036`-`0.387914` above EXP-210's granted diagnostic; the frame component is `0.211459`/`0.213032`/`0.271200` and the truth-frame read gain is `0.445295`/`0.450453`/`0.443898` over the banked read. The measured cause is `fourwide`'s learned-frame error `3.679502`/`4.359236`/`2.899232` cells against `<=0.557376` on the other two clients. `docs/exp211-learned-frame.json`, addendum one hundred and thirty-seven; `src/` untouched. **A trained whole-board reader fails at the shipped frame, and the granted-frame diagnostic is the finding (EXP-210).** A `3 -> 16 -> 32 -> 64 -> 64` convolutional reader over `160 x 320` crops at the frozen checkpoint's predicted lattice, trained from scratch on `840` boards of the `14`-client v4 roster a seed, reads `0.429892`/`0.420970`/`0.434490` pooled at `0.0` against the banked `0.540030` (`0.560030` bar), with client medians `fourtris` `0.532722`/`0.537712`/`0.516402`, `fourwide` `0.160028`/`0.290000`/`0.268468`, `blueprint` `0.523864`/`0.524027`/`0.549323`; the row-reversed-label control reads `0.002810`/`0.004376`/`0.003309`, so claim `1` is refused and claim `2` is met; `fourwide` shipped AUROC `0.704789`/`0.713418`/`0.687199` stays above `0.520` but its banked-median gap `0.241220`/`0.114830`/`0.122283` exceeds `0.020` in every seed, the numeric kill clauses hold, but the card's stay-open clause applies because `fourwide` stays above chance, so the ground stays open with its measured cause. At the renderer's own lattice the same reader reads `0.695289`/`0.629808`/`0.596014` pooled (`fourtris` `0.763174`/`0.760263`/`0.758098`, `blueprint` `0.793617`/`0.787198`/`0.755311`, `fourwide` `0.323980`/`0.060124`/`0.039779`): the predicted frame costs `0.16`-`0.27` pooled and `fourwide` fails even at the true frame. `docs/exp210-trained-reader.json`, addendum one hundred and thirty-six; V-427; `src/` untouched. **The box-geometry row finds other rectangles, and the kill fires (EXP-209).** A label-free flat-line box detector in the determined column band, slot at `top + alpha * (bottom - top)`, returns a box on `152` of `164` boards and anchors both arms on `72` of `84` decision boards; `alpha` `-0.181384`/`1.027745`/`0.065803`; held-out real-match share `0.066667`/`0.000000`/`0.000000` with median abs dy `1.174888`/`2.926774`/`1.293155`, held-out layout share `0.000000` with median abs dy `1.220553`/`3.682147`/`1.723787` (`12` anchored), naming `0.116667`/`0.216667`/`0.100000` and `0.000000`/`0.125000`/`0.125000`, pooled margin `0.000000`, pooled median abs dy `1.193247`/`2.995333`/`1.436897`. Both claims refused; kill fires (`36`/`36` split, V-419). `docs/exp209-box-anchor.json`, addendum one hundred and thirty-five; `src/` untouched. **Input stability is noise, the kill fires and the abstention ground closes (EXP-206).** The read's mean absolute probability change over visible cells under a fixed `1.02` gain settles `0.190000` at coverage `0.75` against the margin control's `0.182833` (`1.039198` pooled, `1.041026` balanced, bar `0.80`) and `0.171917` at `0.50` (`0.792091` pooled, `0.987305` balanced); `fourwide` improves by `0.028375` so the per-client bound is met, AUROC `0.480000` against the margin's `0.558056`. Both claims are refused, the kill fires on every clause, **no abstention instrument is claimed** and `src/` is untouched. V-423 (density arm definition) was recorded and repaired. **The pooled target collapses to the margin rule and the kill does not fire (EXP-205).** The same three label-free features fitted to the board's pooled per-cell error rate settle `0.180611`/`0.181167`/`0.182833` at coverage `0.75` against the margin control's `0.182833` (pooled ratio `0.987846`/`0.990884`/`1.000000`, balanced `0.999279`/`1.001746`/`1.000000`, bar `0.80`) and `0.151167`/`0.151167`/`0.147833` at `0.50` (pooled ratio `0.696487`/`0.696487`/`0.681129`, which clears `0.80`, balanced `1.003637`/`1.003637`/`0.950765`, which does not); `fourwide` improves by `0.022625`-`0.042625` so the per-client bound is met. The weights put most on the margin (`1.285510`/`0.906824`/`1.626741` against density `-1.385625`/`-1.022600`/`-0.141332`) and seed `2` settles the identical set. Both claims are refused, the AUROC `0.521389`/`0.521944`/`0.556111` stays above `0.520` so the kill does not fire, `src/` is untouched and the deployed read still settles every cell. **The fitted risk ranks the balanced currency and loses the pooled one, and the kill does not fire (EXP-204).** A three-feature logistic score on the read's own softmax density, `|logit|` margin and three-view disagreement, fitted on the fit boards' correctness only, settles `0.213111`/`0.190444`/`0.215500` at coverage `0.75` against the margin control's `0.182833` (`1.165603`/`1.041629`/`1.178669` pooled, `0.965185`/`0.969269`/`0.959430` balanced), and `0.216417`/`0.179583`/`0.218333` at `0.50` (`0.997120`/`0.827414`/`1.005951` pooled, `0.848887`/`0.858014`/`0.847734` balanced); `fourwide` is harmed by `0.025701`-`0.037161`, beyond the `0.020` bound. Both claims are refused, but the AUROC for the median split is `0.863611`/`0.853889`/`0.863889` against the margin's `0.558056`, so the kill does not fire and the fitted-risk ground is not closed. `src/` takes nothing and the deployed read still settles every cell. The receptive-field axis is closed, the corpus-appearance ground is closed, and the capacity ground is **closed** (EXP-201); no label-free confidence remains. **Board density buys the pooled currency and loses the balanced one, and the density-confidence ground closes (EXP-203).** The read's own predicted occupancy share, inverted, settles `0.195111` at coverage `0.75` against the margin control's `0.182833` (ratio `1.067153`, bar `0.80`) and `0.158917` at `0.50` against the population's `0.217042` (`0.732194` pooled, but `1.073939` balanced), because a sparse board is mostly empty cells. Its AUROC for the median split is `0.325833` against the margin's `0.558056`, so both claims are refused and the kill fires on every clause, priced on the per-board error rate at its median (V-419 rule, `60`/`60`). No label-free confidence remains; the abstention ground keeps one object, a per-board risk fitted on the fit boards, and the margin is the only label-free statistic that ranks better than chance (`0.842x`). The receptive-field axis is closed, the corpus-appearance ground is closed with it, and the read's capacity ground is **closed**. **The hold panel's row is not carried by a pixel read fitted on ten layouts (EXP-207).** A ridge read of the determined column band (`24 x 160` features) fits its ten layouts to `0.006`-`0.010` cells (`0.696`-`0.958` IoU share) and lands `0.000` share on all `84` held-out boards in every seed (median abs dy `2.384`/`2.489`/`2.497` cells against a `0.60`-cell tolerance, naming `0.167`-`0.250`, pooled margin to the permuted control `-0.048`/`-0.024`/`-0.060`), so both claims are refused and the kill fires (`42`/`42` split), closing this fitted linear pixel-read family on ten fitted layouts; the panel-row obstacle stays open for a caption or box read without a fitted-layout row label (`docs/exp207-panel-row.json`, addendum one hundred and thirty-three). **The caption-anchored row finds the slot content, not the caption (EXP-208).** A label-free text-run detector in the determined column band, with the slot at `caption_top + k * caption_height`, reads `k` negative (`-0.755473`/`-0.679926`/`-0.679926`), a text run on `60` of `164` boards and an anchor on `20` of `84` decision boards; held-out IoU share `0.000000` on both groups, median abs dy `0.104029`/`0.075798`/`0.075798` cells on the six anchored held-out real-match boards and `6.409275`/`6.424763`/`6.424763` on the fourteen anchored never-fitted-layout boards, naming `0.100000`/`0.125000`, pooled margin to the next-run control `0.000000`; both claims refused and the kill fires (`10`/`10` split), closing the caption-anchored vertical read on the ten fitted layouts, and the panel-row obstacle stays open for a box-derived anchor (`docs/exp208-caption-anchor.json`, addendum one hundred and thirty-four).

**The panel's column is determined, its row is not (EXP-187), and the refusal wall's levers are closed (EXP-155 to
EXP-160).** The predicted panel column lands within `0.12`-`0.71` cells while its row is `1.99`-`4.67` out on a
`1.17`-cell-tall panel (`rectangle-fails`, addendum 113), and the wall stands at `1.0681x` its admission point. EXP-155
closed the refusal lever, EXP-156 the fit population's size, EXP-157 its kind, EXP-158 their union, EXP-159 the union's
weight and EXP-160 the re-priced bar: `docs/exp155-abstention.json`, `docs/exp156-fit-scale.json`, `docs/exp157-corpus-kind.json`,
`docs/exp158-union-fit.json`, `docs/exp159-weighted-union.json`, `docs/exp160-repriced-union.json`.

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
1. **2026-12-15 (ninety-six) - a tail-calibrated mixture-jitter reader clears the client tails and mild frame sweep, truth residual attributed to scoring, large client rotation left open (EXP-214).** All eight gates and all five claims met in all three seeds at clean `cad0ed2` (receipt `runs/exp214-generalization-job.json`, `1,959.588` s, peak `2,759,106,560` B; attribution `calibrated-mixture-reader-holds-ood`). Candidate pooled F1 is `0.956647`/`0.946244`/`0.969402` against the `0.560030` bar over banked `0.540030`, with control pooled `0.002597`/`0.001800`/`0.060244` and candidate minus control `0.954051`/`0.944445`/`0.909159`. Baseline reader pooled is `0.971853`/`0.959602`/`0.978930`; truth-frame pooled is baseline `0.966345`/`0.963068`/`0.959666` and candidate `0.958018`/`0.960227`/`0.970327`. Candidate client p50 is `fourtris` `0.975552`/`0.982137`/`1.000000`, `fourwide` `0.947368`/`0.946657`/`0.931783`, `blueprint` `0.954771`/`0.934293`/`0.986790`; `fourwide` p95 `0.973998`/`0.982498`/`0.961707` and p99 `0.990488`/`0.990311`/`0.967053`, with `fourtris` and `blueprint` p95/p99 `1.000000`. The truth residual decomposes as baseline `gap_total` `0.033655`/`0.036932`/`0.040334` = `gap_threshold` `0.000220`/`0.002433`/`0.000678` + `gap_scoring` `0.033435`/`0.034499`/`0.039656`, FP loss share `0.795180`/`0.687485`/`0.931321`. Mild stress candidate pooled: `offset_x_+0.75` `0.713796`/`0.718382`/`0.712416`, `offset_x_-0.75` `0.718118`/`0.718975`/`0.725767`, `scale_0.95` `0.943074`/`0.937048`/`0.950750`, `rotate_2` `0.956175`/`0.947934`/`0.965740`. Ungated severe stress candidate pooled: `offset_x_+1.0` `0.704875`/`0.713144`/`0.703753`, `offset_x_-1.0` `0.681091`/`0.681594`/`0.694554`, `scale_0.90` `0.808095`/`0.801439`/`0.818778`, `scale_1.10` `0.755120`/`0.755390`/`0.779709`, `rotate_5` `0.811996`/`0.802623`/`0.827277`. Client variants candidate learned pooled: `aspect_0.92` `0.970456`/`0.944240`/`0.961098`, `aspect_1.08` `0.964658`/`0.938890`/`0.960000`, `client_rotate_+2` `0.951971`/`0.925862`/`0.942431`, `client_rotate_-2` `0.953986`/`0.901299`/`0.933673`, and diagnostic `client_rotate_+5` `0.731937`/`0.727723`/`0.722689` with truth-frame `0.962679`/`0.964581`/`0.971375`. Report `docs/exp214-generalization.json`; DIRECTION addendum one hundred and forty.
2. **2026-12-15 (ninety-five) - a frame-jittered reader tolerates the learned frame's sub-cell offset and lifts every held-out client past its banked target (EXP-213).** Read heads trained under `+/-0.5` cell translation and `+/-0.03` pitch-scale jitter of each rectified crop, frame head unchanged, lift pooled F1 to `0.971853`/`0.959602`/`0.978930` against `0.560030`, with `fourtris` medians `1.000000`/`1.000000`/`1.000000`, `fourwide` `0.958261`/`0.958325`/`0.947368`, `blueprint` `0.983103`/`0.956439`/`1.000000` (`+0.291723`/`+0.297978`/`+0.298205`, `+0.557013`/`+0.553495`/`+0.556617`, `+0.295810`/`+0.264318`/`+0.308392` over banked), truth-frame read `0.966345`/`0.963068`/`0.959666`, control `0.000915`/`0.004183`/`0.079372`, all seven gates met, attribution `frame-jitter-reader-adopts`; `frame_component_pooled` `-0.005508`/`+0.003466`/`-0.019264`, best swept `0.972497`/`0.964742`/`0.979971`, learned median error `0.225122`/`0.261093`/`0.234896` cells (`fourwide` `0.219478`/`0.180815`/`0.442744`); `src/` untouched, `0.455638` deployed, `0.540030` banked.
2. **2026-12-15 (ninety-four) - a palette-normalised frame head localises `fourwide` and fixes the client in every seed, and the remaining shortfall is the `fourtris` read at the learned frame.** Per-image per-channel standardisation of the `192 x 216` frame input plus `60` frame epochs (`840` fit boards, `120` decision boards, three seeds). Pooled `0.833269`/`0.667787`/`0.797546` against `0.560030`; medians `fourtris` `0.857143`/`0.229391`/`0.641711`, `fourwide` `0.891813`/`0.935065`/`0.931818`, `blueprint` `0.857143`/`0.748703`/`0.871381`; `fourwide` AUROC `0.981916`/`0.989311`/`0.988366`; control `0.003152`/`0.006506`/`0.050458`; frame error `0.225122`/`0.261093`/`0.234896` against frozen `4.008605`, `fourwide` `0.219478`/`0.180815`/`0.442744` against `6.599661`; truth-frame diagnostic `0.986493`/`0.989189`/`0.985792`. Claim `1` refused overall (`fourtris` gaps `-0.472631`/`-0.060084` in seeds `1`/`2`; pooled and `fourwide` targets clear every seed), claims `2` and `3` met, kill unfired; the remaining term is the `fourtris` read at the `0.0` threshold under a `0.19`-`0.26` cell learned-frame error. All seven gates green; `runs/exp212-frame-norm-job.json` passed at `8ce9e4d` in `1,657.940` s. `docs/exp212-frame-norm.json`, addendum one hundred and thirty-eight; `src/` untouched.
2. **2026-12-15 (ninety-three) - a learned frame from the prepared image lifts the trained reader over the banked read, and the harm is `fourwide`'s localisation.** Frame head over the prepared image at `192 x 216` predicting `(origin, u, v)` on the synthetic v4 truth lattice (`840` boards, `30` epochs), feeding the EXP-210 read head fitted at that learned frame (`16` epochs). Pooled `0.773867`/`0.777451`/`0.712728` against `0.560030`; client medians `fourtris` `0.957672`/`0.974611`/`0.820856`, `fourwide` `0.207304`/`0.131466`/`0.386558`, `blueprint` `1.000000`/`1.000000`/`0.963225`; `fourwide` AUROC `0.708706`/`0.671762`/`0.761373`; control `0.121868`/`0.068197`/`0.066864`; frame error `0.249493`/`0.103525`/`0.569321` against frozen `4.008605`; truth-frame diagnostic `0.985325`/`0.990483`/`0.983928` (`fourwide` `0.952381`/`0.972973`/`0.946657`). Claim `1` refused (`no_client_harmed` fails seeds `0` and `1`), claims `2` and `3` met, kill unfired; `fourwide` learned-frame error `3.679502`/`4.359236`/`2.899232` is the measured cause. All seven gates green; `runs/exp211-learned-frame-job.json` passed at `8f6cd55` in `1,812.657` s. `docs/exp211-learned-frame.json`, addendum one hundred and thirty-seven; `src/` untouched.
2. **2026-12-15 (ninety-two) - a trained whole-board reader fails at the shipped frame, and the granted-frame diagnostic shows the cause.** A `3 -> 16 -> 32 -> 64 -> 64` stride-2 convolutional reader over `160 x 320` crops resampled at the frozen checkpoint's predicted lattice, trained from scratch on `14` v4 training clients x `60` boards a seed (three seeds), reads pooled F1 `0.429892`/`0.420970`/`0.434490` against the `0.560030` bar and the banked `0.540030`; client medians `fourtris` `0.532722`/`0.537712`/`0.516402`, `fourwide` `0.160028`/`0.290000`/`0.268468`, `blueprint` `0.523864`/`0.524027`/`0.549323`; board median `0.413025`/`0.423660`/`0.453079` above the base's `0.398020`; `fourwide` AUROC `0.704789`/`0.713418`/`0.687199`; row-reversed control `0.002810`/`0.004376`/`0.003309`. Claim `1` refused, claim `2` met, the numeric kill clauses hold (`fourwide` banked-median gap `0.241220`/`0.114830`/`0.122283` > `0.020`) and the stay-open clause applies (`fourwide` AUROC above chance), so the ground stays open with its measured cause; at the renderer's own lattice the same reader reads `0.695289`/`0.629808`/`0.596014` pooled (`fourwide` `0.323980`/`0.060124`/`0.039779`). All six gates green every seed; `runs/exp210-trained-reader-job.json` passed at `c9364b8` in `1,182.762` s; V-427 (memory repair, first block retained). `docs/exp210-trained-reader.json`, addendum one hundred and thirty-six; `src/` untouched.
2. **2026-12-15 (ninety-one) - the box-geometry row finds other rectangles, not the panel's rectangle, and the kill fires.** Label-free flat-line box detector in the determined column band, slot at `top + alpha * (bottom - top)`: `alpha` `-0.181384`/`1.027745`/`0.065803`, a box on `152` of `164` boards and two boxes on `152`, anchors on `72` of `84` decision boards; held-out real-match share `0.066667`/`0.000000`/`0.000000`, median abs dy `1.174888`/`2.926774`/`1.293155`, held-out layout share `0.000000` and median abs dy `1.220553`/`3.682147`/`1.723787` (`12` anchored), naming `0.116667`/`0.216667`/`0.100000` and `0.000000`/`0.125000`/`0.125000`, pooled margin `0.000000`, pooled median abs dy over the anchored boards `1.193247`/`2.995333`/`1.436897`. Both claims refused; kill fires (`36`/`36` split, V-419). `docs/exp209-box-anchor.json`, addendum one hundred and thirty-five; `src/` untouched.
2. **2026-12-15 (ninety) - the caption-anchored row finds the slot content, not the caption, and the kill fires.** Label-free text-run detector in the determined column band, slot at `caption_top + k * caption_height`: `k` `-0.755473`/`-0.679926`/`-0.679926`, text run on `60` of `164` boards, anchor on `20` of `84` decision boards; held-out share `0.000000` both groups, median abs dy `0.104029`/`0.075798`/`0.075798` (six anchored held-out real-match) and `6.409275`/`6.424763`/`6.424763` (fourteen anchored never-fitted layouts), naming `0.100000`/`0.125000`, pooled margin `0.000000`, pooled median abs dy over the anchored boards `3.012393`/`2.978586`/`2.978586`. Both claims refused; kill fires (`10`/`10` split, V-419). `docs/exp208-caption-anchor.json`, addendum one hundred and thirty-four; `src/` untouched.
2. **2026-12-15 (eighty-nine) - the fitted pixel read fits its ten layouts and transfers none, and the kill fires.** Ridge read of the column band (`24 x 160` features, `80` fitted boards, `84` deciding): fitted layouts `0.006`-`0.010` cells (`0.696`-`0.958` IoU share), held-out share `0.000` in all three seeds, pooled held-out median abs dy `2.383601`/`2.488879`/`2.497192` (held-out real-match `2.383601`/`2.488879`/`2.497192`, never-fitted layouts `2.772`/`2.874`/`2.786`), naming `0.167`-`0.250`, pooled margin to the permuted control `-0.047619`/`-0.023810`/`-0.059524`. Both claims refused; kill fires (`42`/`42` split, V-419). `docs/exp207-panel-row.json`, addendum one hundred and thirty-three; `src/` untouched.
2. **2026-12-14 (eighty-eight) - input stability is noise, the kill fires and the abstention ground closes.** Mean absolute probability change under a `1.02` gain: `0.190000` at coverage `0.75` against the margin control's `0.182833` (`1.039198` pooled, `1.041026` balanced, bar `0.80`), `0.171917` at `0.50` (`0.792091` pooled, `0.987305` balanced); `fourwide` improves by `0.028375`. AUROC `0.480000` against the margin's `0.558056`, so both claims are refused and the kill fires on every clause; **no abstention instrument is claimed**. Nine gates green in every seed. `src/` takes nothing. `docs/exp206-input-stability.json`; V-423 (density arm).
2. **2026-12-14 (eighty-seven) - the pooled target collapses to the margin rule.** `0.180611`/`0.181167`/`0.182833` at coverage `0.75` against the margin control's `0.182833` (pooled ratio `0.987846`/`0.990884`/`1.000000`, balanced `0.999279`/`1.001746`/`1.000000`, bar `0.80`); `0.151167`/`0.151167`/`0.147833` at `0.50` (pooled `0.696487`/`0.696487`/`0.681129`, balanced `1.003637`/`1.003637`/`0.950765`); `fourwide` improves by `0.022625`-`0.042625`. Weights put most on the margin (`1.285510`/`0.906824`/`1.626741` against density `-1.385625`/`-1.022600`/`-0.141332`), seed `2` settles the identical set. Both claims refused; AUROC `0.521389`/`0.521944`/`0.556111` keeps the kill unfired; `src/` takes nothing. `docs/exp205-pooled-board-risk.json`.
2. **2026-12-14 (eighty-six) - the fitted risk ranks the balanced currency and loses the pooled one.** `0.213111`/`0.190444`/`0.215500` at coverage `0.75` against the margin control's `0.182833` (`1.165603`/`1.041629`/`1.178669` pooled, `0.965185`/`0.969269`/`0.959430` balanced, bar `0.80`), `0.216417`/`0.179583`/`0.218333` at `0.50` (`0.997120`/`0.827414`/`1.005951` pooled, `0.848887`/`0.858014`/`0.847734` balanced); `fourwide` harmed by `0.025701`-`0.037161` against `0.020`. AUROC `0.863611`/`0.853889`/`0.863889` against the margin's `0.558056`, so both claims are refused and the kill does not fire; the ground stays open. Seven gates green in every seed, both banked nesting gates included. `src/` takes nothing. `docs/exp204-fitted-board-risk.json`; V-421 (guard gap).
2. **2026-12-14 (eighty-five) - density buys the pooled currency and loses the balanced one.** `0.195111` at coverage `0.75` against the margin control's `0.182833` (`1.067153` pooled, `1.093239` balanced, bar `0.80`); `0.158917` at `0.50` (`0.732194` pooled, `1.073939` balanced). AUROC `0.325833` against the margin's `0.558056`, so both claims are refused and the kill fires on every clause, priced on the median split (`60`/`60`). No label-free confidence remains. `docs/exp203-density-confidence.json`.
2. **2026-12-14 (eighty-four) - three-view agreement ranks the read's errors backwards.** Settled risk `0.221056` at coverage `0.75` against the control's `0.231222`/`0.224222`/`0.219611` (`0.956031`/`0.985877`/`1.006577`, bar `0.80`), `0.226167` at `0.50` against the population's `0.217042`. Both claims refused; agreement is high on dense boards. The kill's AUROC half has no class split (V-419) and the ground closes on the measurement. `docs/exp202-view-consensus.json`.
2. **2026-12-14 (eighty-three) - three routed experts carry information and the capacity ground closes.** `0.509645`/`0.539523`/`0.514599` against `0.489135`/`0.441354`/`0.488980` under a random route (`+0.020510`-`+0.098169`), `fourwide` AUROC `0.373372`/`0.476789`/`0.371585`, so claim `1` is refused in every seed and the kill fires. Five mechanisms now bound the read's capacity and DIRECTION section 5's wall protocol is met: **no further accuracy card on this read family**. Clusters split by depth and shape, not by direction. `docs/exp201-style-routed-experts.json`; V-417 (arm shape), V-418 (promised field).
2. **2026-12-14 (eighty-two) - a pooled calibration is one boundary, and the shift is relative.** Capacity frozen, then one four-parameter pooled map: `0.492021`/`0.492853`/`0.494026` (`+0.000298`-`+0.002554` over capacity) against the banked `0.540030`/`0.534399`/`0.532207`; the calibrated permuted control reads `0.531950`/`0.536621`/`0.519921`. Band `2` drifts `0.025473`, the map is not monotone, `fourwide` pays `0.055056`-`0.071061`; AUROC `0.499110`/`0.522466`/`0.470256`. Refused; kill unfired (V-416). `docs/exp200-postfit-calibration.json`.
2. **2026-12-14 (eighty-one) - one intercept is not one calibration.** Band-conditioned slopes (`256` columns, one
   intercept) read `0.491723`/`0.490300`/`0.493835` against the banked `0.540030`/`0.534399`/`0.532207`; the permuted
   control reads `0.532957`/`0.535732`/`0.520343`. Band `0`'s call rate moves `0.017949` -> `0.228991`, beyond the
   declared `0.10`. `fourwide` `-0.067362`-`-0.064393`; AUROC `0.502332`/`0.532742`/`0.473886`. Refused; kill unfired. `docs/exp199-shared-intercepts.json`.
2. **2026-12-14 (eighty) - conditional capacity loses to its own permutation.** Four band maps (`s = 0`, `{1,2}`, `{3,5}`,
   `{6,8}`) read `0.501685`/`0.493460`/`0.500684` against the banked `0.540030`/`0.534399`/`0.532207`; the permuted
   partition reads `0.537128`/`0.531346`/`0.536816`. Every band improves over the shipped head, so the cause is
   calibration. `fourwide` `-0.044909`-`-0.054426`; AUROC `0.527892`/`0.551991`/`0.492737`. Refused; kill unfired. `docs/exp198-banded-read.json`.
2. **2026-12-14 (seventy-nine) - a declared quadratic read buys one client and charges two.** `184` dimensions
   (`64` plus `120` products of the top-`16` features): `0.529275`/`0.540923`/`0.542948` against the banked
   `0.540030`/`0.534399`/`0.532207`, `fourtris` `-0.031194`-`-0.024693`, `blueprint` `-0.028487`-`-0.020626`, control
   `0.514076`/`0.504226`/`0.546127`. Refused; kill does not fire. `docs/exp197-quadratic-read.json`.
2. **2026-12-14 (seventy-eight) - the fit's board population is not the lever, and the kill fires.** `180` boards a
   training client selected from `360` candidates so each hole-count tercile contributes `60`: `0.526283`/`0.525620`/
   `0.526734` against the banked `0.540030`/`0.534399`/`0.532207`, control level, `fourwide` AUROC `0.4063`-`0.4613`. Both claims refused; kill fires. `docs/exp196-board-population.json`.
3. **2026-12-14 (seventy-seven) - depth reweighting of the same fit cells is not a lever.** The identical `540` boards'
   cells, weighted so four depth bands each hold `1/4` of the fit, read `0.536099`/`0.535341`/`0.543115` against the
   banked `0.540030`/`0.534399`/`0.532207` with the control within `0.007294` and `fourtris` `-0.025551`. Both claims refused; `fourwide`'s AUROC `0.5657`-`0.5921` keeps the ground open. `docs/exp195-depth-support.json`. 4. **2026-12-14 (seventy-six) - appearance diversity in the fit population lifts the pooled read and destroys the
   direction.** A jittered copy of every fit board reads `0.547846`/`0.537023`/`0.537753` against the banked
   `0.540030`/`0.534399`/`0.532207`, but `fourwide`'s granted AUROC falls to `0.4229`-`0.4740` while the control collapses to
   `0.186`-`0.208`. Refused; kill fires. 5. **2026-12-14 (seventy-five) - the contrast that protects a client loses the direction, and the axis closes.** A
   low-frequency pass plus a gain-limited high-pass clipped to `+/-2` local standard deviations reads `0.565487`/`0.561734`/
   `0.570539`, `blueprint` `+0.013`-`+0.031`, but `fourwide` `-0.037`-`-0.095` at AUROC `0.458`-`0.489`. Refused.
6. **2026-12-14 (seventy-four) - the pixels carry the cross-client direction, and the trade refuses them.** A quarter-scale copy blended at `0.5` plus a local contrast normalisation reads `0.606689`/`0.602261`/`0.595558` against the
   banked `0.540030`, `fourwide` granted AUROC `0.5797` -> `0.90`, the control `0.0207`-`0.0225` behind, `blueprint` down.
7. **2026-12-14 (seventy-three) - the field of view buys a fit inside a client and no transfer.** Neighbour means through a
   `192 -> 64` map read `0.491655`/`0.494227`/`0.513775` and lose to their column-major control in two of three seeds; `fourwide` AUROC `0.2550`-`0.3726` is still below chance. Kill fires. `docs/exp191-cell-context.json`.
8. **2026-12-14 (seventy-one) - the graph manifold carries the client's structure and not its direction.** A self-tuned
   kNN graph on each client's own unlabelled cells beats its wrong-structure control by `+0.048`-`+0.050` and still reads
   `0.285642`/`0.273936`/`0.283881` against `0.455638`. Kill fires: the trunk's objective does not carry the direction either. `docs/exp189-graph-map.json`.
7. **2026-12-14 (seventy) - the cross-client inversion is not a feature-moment shift.** A label-free second-order alignment
   lifts the shipped read `0.455638` -> `0.512253`/`0.516568`/`0.515912` and beats its control by `0.073`-`0.082`, with the inverted client below chance. `docs/exp188-feature-alignment.json`; V-397/398.
8. **2026-12-13 (sixty-one) - the shipped ranking saturates even when its domain contains the truth.** EXP-178 gave
   `align_hold`'s own ranking a domain in cells of the read's lattice: the truth is inside the candidate set on
   `120` of `120` boards, is the search's first choice on `0` of `120`, and sits at a median rank of `9,560` of
   `10,350`; naming `+0.066667` pooled, oracle `40`/`40` a client (`units-necessary-not-sufficient`).
9. **2026-12-13 (sixty) - the learned box read fits its canvases and transfers to none.** EXP-176's `60,498`-parameter
   net fits `348` boards to `0.0156` and locates the hold `40` of `40` on `blueprint`, `0` of `40` on `fourtris` and
   `fourwide` and `0` of `30` on two held-out layouts (`learned-box-fails`, `+0.050000` pooled). Report
   `docs/exp176-panel-box.json`.
10. **2026-12-13 (fifty-nine) - the panel box is a domain defect and a mechanism defect.** EXP-175 put every true slot
   outside the domain `align_hold` scans (`0` of `120` reachable, `0` of `120` sizes expressible) and a whole-frame
   scan over the same classifier recovered `2` of `120` boxes (`box-widening-fails`). Report
   `docs/exp175-panel-box.json`; V-393.
11. **2026-12-14 (sixty-nine) - the panel's column is determined, its row is not.** EXP-187's mapping puts the
   predicted panel's column within `0.71` cells on the two never-fitted layouts against the deployed `22.7`, and its row
   `3.29` cells out on the same boards against a `1.17`-cell-tall panel; IoU share `0.000` on all four bar clients.
   Verdict `rectangle-fails`, the rectangle family closed. Report `docs/exp187-panel-rectangle.json`; addendum 113. Next:
   a vertical anchor for the panel's row.

12. **2026-12-09 (fifty-three) - the fork is taken, and the released read is scored.** The synthetic line closes
   on the readable read (DIRECTION addendum eighty-one): the per-client column-`4` refit is not funded, because
   EXP-037/038's rule fits it on the client it decides. EXP-154 read the `120` held-out boards through the tool's
   own document: the packaged read reproduces `0.455638` to the last digit (`0.4556379977009091`), neither artifact
   settles a queue slot or a hold, and no board of `120` is exact. Report `docs/exp154-release-read.json`; V-381.

13. **2026-12-09 (fifty-two) - the two label-free terms are the same information, and the line closes.** EXP-138's
   constraint on EXP-147's selector map reads `0.545244`/`0.544633`/`0.550816` against `0.526658`/`0.523095`/
   `0.531066` (`+0.018586`/`+0.021538`/`+0.019751`, the `0.020` floor cleared in one seed of three), the client
   hold is met in all three seeds and the attribution is `same-information`; the arm is a diagnostic, so the
   standing deployable read stays `0.540030`; report `docs/exp153-composition.json`. V-379 (host guard), V-380
   (an orientation-bound gate voided the first complete run).
14. **2026-12-07 (fifty-one) - the labels-free direction stalls under a discriminative criterion.** Entropy
   minimisation of EXP-146's cluster discriminant at fixed norm under a balanced prior accepts no step for `fourwide`
   at the granted placement (`0.034873` -> `0.034873`, rotation `0.000°`, `steps_used: 0`) and `0.10°` at the shipping
   frame; its intercept costs `0.022` pooled (`0.495264` -> `0.473225`) and every client, so all three claims are
   refused and the attribution is `refinement-stalls`; report `docs/exp152-entropy-refinement.json`. V-375
   (driver race), V-376 (a step that raised the objective), V-377 (a wall cap below the measured cost), V-378
   (two card numerals from the wrong field).
15. **2026-12-07 (fifty) - `fourwide`'s gap is the fit population, not the feature or the read.** A three-width
   nonlinear read fitted on the client's own labels reads `0.954907`/`0.953799`/`0.954115` out-of-fold against the
   `0.955133` bound and never above the linear read's `0.957051`; the rule's band verdict is `read-family-short`,
   both controls hold, and the term that separates `0.494`-class from `0.955`-class is where the map is fitted.
   V-374 (two gate expressions).
16. **2026-12-06 (forty-nine) - the remaining `fourwide` gap is not the partition.** Soft-EM in place of hard
   two-means reads `fourwide` at `0.499601`/`0.527906` (`+0.005618`/`+0.008340`, bar `0.020`) with a `39%`
   direction rotation; the clients, the trade and the commitments hold. V-372, V-373 (report-side defects).
17. **2026-12-06 (forty-eight) - the label-free per-client choice holds both ends.** Shipped `0.526658`-class with
   `fourtris`/`blueprint` at `0.638`/`0.657`; `fourwide` reoriented to `0.493983`-class / `0.519566` / AUROC `0.850461`-class,
   lifting the granted placement to `0.718530`-class. All claims met, V-370.
18. **2026-12-06 (forty-seven) - the label-free choice never fires.** All `18` cosines are positive, so every
   client took the soft map: `0.526658`-class shipped with `fourtris`/`blueprint` at `0.638`/`0.657`, and
   `fourwide` still `0.002099`-class (AUROC `0.194816`-class). Claims (1) and (3) met, (2) refused; V-369.
19. **2026-12-06 (forty-five) - the inverted orientation is recoverable without labels, at a cost above the trade.**
   Two-cluster self-labelling oriented by the source means takes `fourwide`'s exact AUROC `0.186050`-class ->
   `0.850461`/`0.850061`/`0.851143` and its read `0.0` -> `0.493983`/`0.494081`/`0.493983` pooled (`0.519566` median, no
   target label); the shipped frame reads `0.495264`-class, `0.037`-`0.045` below the refit, so the cost claim is refused.
20. **2026-12-06 (forty-three) - the frame split is a measured two-part mechanism.** EXP-144's four arms on EXP-143's
   instrument exclude the install convention and lift the pooled exact frame `0.470`-class -> `0.536250`/`0.546696`/`0.538257`
   at board median `0.8353`/`0.8473`/`0.8235`, reading `fourwide` at `0.0` and paying `0.015902`-`0.023912`.
21. **2026-12-06 (forty-six) - the soft rule keeps the clients and cannot reorient.** A KL-anchored self-training rule
   reads `fourwide` at `0.002099`-class at the granted placement (AUROC `0.194816`-class, unadapted) while holding the shipped
   frame to `0.526658`/`0.523095`/`0.531066`, `0.001`-`0.013` below the refit, keeping `fourtris`/`blueprint` at
   `0.638`/`0.657`; cost met, both mechanism claims refused.

## Next

**Next now:** **the panel-row ground stays open for a caption or box read.** EXP-207 closed the fitted linear pixel-read family on the ten fitted layouts (`0.000` held-out IoU share, kill fired, `docs/exp207-panel-row.json`), and the abstention ground is closed as a whole (EXP-206). The hold panel's column is determined (`0.12`-`0.71` cells, EXP-187) and its row still has no label-free anchor: a successor must read the hold caption or the panel's box from the pixels without a fitted-layout row label, validated on the held-out layout split. No accuracy card is admitted; the capacity, view, appearance, receptive-field and corpus-appearance grounds are closed and the shipped read stays at `0.455638` (`0.540030` banked). **the abstention ground is closed.** Five statistics and two fitted targets are refused (EXP-155 margin, EXP-202 agreement, EXP-203 density, EXP-204 balanced fit, EXP-205 pooled fit) and the last new source - the read's stability under a fixed input gain - fired its V-419 kill (EXP-206). `src/` takes nothing: `tetris-vision read` settles every cell and no abstention instrument is claimed. The capacity ground is closed (EXP-201), the view-consensus confidence is closed (EXP-202) and the receptive-field axis is closed. A successor that wants an abstention claim - a per-board risk **fitted** on the fit boards or any other new confidence - must first add an information source the read does not have - a new input, a new head output or a second read - and must re-price EXP-155's `0.80x` bar as a new card naming it. No accuracy card is admitted. **The panel-row ground now has three closed vertical anchors and no named label-free route left.** EXP-207 closed the fitted linear pixel read, EXP-208 closed the caption anchor (`k` negative, kill fired) and EXP-209 closed the box-geometry anchor (label-free flat-line detector, `alpha` `-0.181384`/`1.027745`/`0.065803`, held-out share `0.066667`/`0.000000`/`0.000000`, pooled median abs dy `1.193247`/`2.995333`/`1.436897`, kill fired, `docs/exp209-box-anchor.json`); a successor must bring a new vertical cue - a learned detector, a template bank or an external source - rather than another fitted scalar on the same band, and validate it on the held-out layout split. **EXP-210's trained whole-board reader stays open with its measured cause** (pooled `0.429892`/`0.420970`/`0.434490` against `0.560030`, control met, the numeric kill clauses hold and the stay-open clause applies because `fourwide` stays above chance); the granted-frame diagnostic (`0.695289`/`0.629808`/`0.596014` pooled) names the frame and the `fourwide` style as the terms a trained-reader successor must price. **Next candidate: a trained reader that estimates its own frame from a wide context window on the synthetic roster (a joint localisation and read head), priced against the banked `0.540030`**; a fitted lattice correction stays on the closed geometry ground. **EXP-211 now clears the pooled bar in every seed** (`0.773867`/`0.777451`/`0.712728` against `0.560030`, truth-frame diagnostic `0.985325`/`0.990483`/`0.983928`) and cuts median frame error from `4.008605` to `0.249493`/`0.103525`/`0.569321` cells, but `fourwide` is harmed (`0.207304`/`0.131466`/`0.386558` against the banked `0.401248`/`0.404830`/`0.390751`) with learned-frame error `3.679502`/`4.359236`/`2.899232` cells against `<=0.557376` on the other two clients; the next card prices the frame head's transfer to `fourwide`'s layout family, since the same read head at the truth frame reads `fourwide` at a median of `0.952381`/`0.972973`/`0.946657`. **EXP-212 fixes that localisation**: per-image per-channel standardisation and `60` frame epochs put `fourwide` learned-frame error at `0.219478`/`0.180815`/`0.442744` cells and its median F1 at `0.891813`/`0.935065`/`0.931818` (banked `0.401248`/`0.404830`/`0.390751`), with pooled `0.833269`/`0.667787`/`0.797546` in every seed; the remaining measured term is the `fourtris` read at the `0.0` threshold under its `0.205794`/`0.258809`/`0.191340` cells learned-frame error (truth-frame read `1.000000` pooled, learned-frame pooled `0.758921`/`0.242652`/`0.594381`), so the next card prices a read head trained with sub-cell geometric jitter or a calibrated read threshold on `fourtris`; EXP-213 answered with the jittered reader, which removes the `fourtris` loss and lifts every client past its banked median with the `0.0` threshold kept (`0.972497`/`0.964742`/`0.979971` best swept, at most `0.005140` above shipped-threshold F1), so the next card prices the residual truth-frame gap and a broader p95/p99 tail rather than the threshold. **The next open gap is localisation under large client geometry shift:** EXP-214 held all scorable s4 variants and mild frame stress, but `client_rotate_+5` has frame median `0.601968`/`0.665269`/`0.609275` cells and candidate learned pooled `0.731937`/`0.727723`/`0.722689` while candidate truth pooled is `0.962679`/`0.964581`/`0.971375`; ungated severe truth stress sits at `offset_x_+1.0` `0.704875`/`0.713144`/`0.703753`, `offset_x_-1.0` `0.681091`/`0.681594`/`0.694554`, `scale_0.90` `0.808095`/`0.801439`/`0.818778`, `scale_1.10` `0.755120`/`0.755390`/`0.779709` and `rotate_5` `0.811996`/`0.802623`/`0.827277`, so the next card prices frame localisation under geometric distribution shift rather than reader scoring (truth residual is scoring-dominated, baseline `gap_total` `0.033655`/`0.036932`/`0.040334` = threshold `0.000220`/`0.002433`/`0.000678` + scoring `0.033435`/`0.034499`/`0.039656`).

- **Measured, and what it prices.** The projection reads `0.504390` against the head's `0.862637` ceiling, and EXP-188's `0.512253`, EXP-192's `0.606689` and EXP-193's `0.633031` board median sit above it: the read is capacity-limited on pixels it already sees, and [EXACTNESS_ARITHMETIC.md](EXACTNESS_ARITHMETIC.md) prices a head that cannot reach `0.026%` per-cell error.
- **Decision rights:** a research decision below product and release scope is the agent's to take and state, with its reason, in the same pass ([AGENTS.md](../AGENTS.md)); thresholds, bars, populations and refusal policy are card parameters.
- **Do not** read RMS frame error as the objective, and do not read any pooled frame mean as a frame's value: EXP-136 refuses cross-frame monotonicity, the exact frame is best on `65` of `120` boards and worst on the `40` fourwide ones. - **History:** [CHECKPOINT_LOG.md](CHECKPOINT_LOG.md). Defects go to [BUG_LOG.md](BUG_LOG.md); the full receipt record is below.
**Gate receipt:** `runs/suite-checkpoint-r181-job.json` passed `4,231` tests in `466.131` s at `87fe652` with `git_dirty: false` - the full suite at clean commit `87fe652`; the final commit that carries this page differs from `87fe652` only by receipt and citation files (`docs/CONTINUATION_STATE.md`, `tests/test_generalization_verdict.py`, `runs/suite-checkpoint-r181-job.json`, `runs/suite-checkpoint-r181.log`) and by nothing else, and it carries the EXP-183 to EXP-214 verdicts; `runs/suite-checkpoint-r180-job.json` passed `4,231` tests in `461.552` s at `75481d5` with `git_dirty: false`, the prior closure gate; `runs/suite-checkpoint-r179-job.json` passed `4,231` tests in `466.897` s at `6f024ce` with `git_dirty: false`, the gate before that; `runs/suite-checkpoint-r178-job.json` passed `4,225` tests in `467.016` s at `8b5b01b` with `git_dirty: false`, the gate before that; `runs/suite-checkpoint-r176-job.json` passed `4,211` tests in `681.885` s at `b6e1f96`, `runs/suite-checkpoint-r175-job.json` passed `4,203` tests in `1,215.722` s at `6651ed4`, `runs/suite-checkpoint-r174-job.json` failed on the stale gate citation and an in-flight test edit, and `runs/suite-checkpoint-r170-job.json` failed only on the guard phrase `a per-board risk **fitted** on the fit boards` the Next rewrite dropped (V-424, restored), `runs/suite-checkpoint-r169-job.json` passed `4,156` tests in `600.122` s at `9064ad2`, `runs/suite-checkpoint-r168-job.json` passed `4,145` tests in `601.060` s at `8d5582b`, `runs/suite-checkpoint-r167-job.json` passed `4,134` tests in `715.572` s at `8f6df1a`, `-r166` failed on 10 prerequisite guard phrases (V-422, writer bug), `-r165` passed `4,124` in `684.829` s at `04b7b7c`, and `-r144` to `-r151` are V-411 to V-420. the EXP-183 to EXP-203 verdicts; `-r164` passed `4,113` tests in `722.041` s at `cd8cdc6`, `-r162` passed `4,101` in `720.505` s at `1c94098`, `-r158` passed `4,090` in `698.013` s at `1ec5147`, and `-r144` to `-r151` are V-411 to V-420. History, every receipt retained: `-r114` was lost when the runner restarted mid-run and left its receipt unfinalised, `-r115` failed only on the phrase `(forty-three)` this page had moved, `-r116` failed only on `(forty-five)`, and both items returned; `-r100a` failed only on this page's own length guard (the new paragraph took it to `414` lines against `400`, and the paragraph was cut), `-r76` was cut short by the host going offline and `-r77` failed only on this page's old `r76` citation, `-r50` was refused at admission (V-030, a relative child executable with forward slashes), `-r51` and `-r52` were cut short by runner restarts, `-r64` failed on the three guards EXP-164's recording then repaired, `-r66` failed on the two archived-verdict phrases the shortened checkpoint list then restored, `-r67` and `-r68` are the EXP-165 checkpoints, `-r69` closes the final head, `-r53` failed on the three guards this pass then repaired, `-r54` failed only because the page still cited `r53`, `-r57` failed on twelve guard tests (an edit replaced the checkpoint list they pin, and the page was repaired rather than the tests), `-r58` was killed by its own launcher's pipeline (V-387), `-r59` failed only on the two receipt guards because the page still cited `r56`, `-r60` failed on the four receipt names this line had shortened, `-r155a` was refused at admission by a wrong discovery flag so no test ran, `-r155b` failed only on the `EXP-188` phrase this page's lead rewrite dropped and the phrase returned; `runs/suite-checkpoint-r49-job.json` passed `3,781` tests in `373.207` s at `d6d50ae` with `git_dirty: false`. Earlier passes, all retained as the record of their repair: `runs/suite-checkpoint-r48-job.json` passed `3,770` at `94542be`, `-r47` to `-r44` passed before it, `-r43` failed on one guard alone (a literal cell-map slice in `scripts/exp155_abstention.py`), `-r42` and `-r40` passed, `-r41` was refused at admission by the V-030 path rule so no receipt of that number ran a test, `runs/suite-checkpoint-r39-job.json` failed only on the two receipt guards (because `scripts/exp153_composition.py` moved after `r38`'s head), `runs/suite-checkpoint-r38-job.json` passed `3,675` at `a2a9974`, `runs/suite-checkpoint-r37-job.json` passed at `bb73c6b`, `-r36` failed on eight guard tests (an edit dropped the `r34` entry they pin), `runs/suite-checkpoint-r35-job.json` passed at `62b0921`, `runs/suite-checkpoint-r34-job.json` passed at `a0487a6`, `runs/suite-checkpoint-r23-job.json` passed at `183a579`, and `-r33` down to `-r8` are all retained under the same name and each records its own repair in [BUG_LOG.md](BUG_LOG.md); `-r5` was refused by the host guard (`memory_pressure`, exit `125`) and `-r6`/`-r7` were stopped by a runner restart.
