# Pre-registered experiment cards

Status: **binding, 2026-11-17.** Every run admitted under [DIRECTION.md](DIRECTION.md) section 2
needs a card here before its receipt exists. A card states the deciding population, the admission
conditions, a numeric kill criterion, the cheapest instrument, the cost and the retained disk
budget. `tests/test_workflow_contract.py` fails if a card loses a field or its kill stops being
numeric. Cards are not edited after a run; a re-run gets a new card and names the one it replaces.

## EXP-001 - learned corner probe on held-out clients

- Population: P1, the 328 affine cases the committed sampler actually labels held out: 288 development + 40 audit-held-out, all from the 3 development clients (`heldout_handheld_1bit`, `heldout_custom_same`, `heldout_mobile_dark`), seed 20261026, three views per group. The 5 review configs are audit-only and unadmitted; they are not model-claim cases. The corner metric is scored on the 326 cases with all four corners in frame; the 2 cropped `heldout_custom_same` cases are coverage failures and are never dropped silently ([CORNER_AUDIT.md](CORNER_AUDIT.md)). Population amended 2026-11-17 before any EXP-001 run; P0 is a diagnostic only.
- Admission: the existing `ImageEncoder` stem in its declared pilot configuration (`widths=(16,32,64,96)`, `dimension=64`, 4 heads, 2 residual stages; 434,272 encoder parameters), plus a new 8-number linear corner head on the board token, trained from scratch on synthetic corner targets only. The head bias is initialized to the mean visible training corner (data-derived; no P1). No occupancy/type heads, no detector, no hand threshold/edge/inset rule, no new flag; the read path keeps the DIRECTION section 3 prohibition. No audit-only case enters the score. Pre-run amendment 2026-11-17: the pilot stem is the existing declared stem chosen to fit the card's CPU cost; no EXP-001 result existed when this was fixed.
- Metric: per-case four corner errors in cells, each Euclidean pixel error divided by the case's `appearance.effective_cell` (the audit's scale); the primary summary is mean and 95th percentile over the 1,304 corner errors of the 326 scored cases; per-case means and per-client/split summaries are reported.
- Kill: mechanism 1 (direct quad regression) fails if, on **either** seed (`20261026`, `20261027`), mean corner error **> 0.25 cell** or 95th-percentile error **> 0.40 cell**. Pass requires **both** seeds to meet both bars. This card runs mechanism 1 only: a fail requires the render-and-compare second mechanism (a new EXP-001b card) before learned canonicalization is retired; a pass unblocks EXP-002. EXP-002 is not started in the fail case.
- Cheapest instrument: this card is the instrument - corner error needs no reader and no state labels beyond the generator's own geometry.
- Cost: 4,096 optimizer updates per seed, two seeds, batch 1, <= 2 GiB peak, <= 1 h wall each, CPU only.
- Disk: <= 0.6 GiB retained (two final weight snapshots, no optimizer state; logs); declared against the headroom in [SPACE_PLAN.md](SPACE_PLAN.md).
- Decision: pass unblocks EXP-002; fail means mechanism 1 failed and a second mechanism is required; no retirement from this card alone. That second mechanism is pre-registered as EXP-001b above.

**Result (2026-11-17, fail, mechanism 1).** Both seeds ran 4,096 updates on the 288 synthetic training cases and scored exactly the 326 fully corner-visible P1 cases (1,304 corner values per seed; the 2 cropped custom-skin cases remain separate coverage failures). Seed `20261026`: mean **2.672281 cells**, p95 **6.573999**; seed `20261027`: mean **3.391933**, p95 **7.573947**. Pooled: mean **3.032107**, p95 **7.218401**, max 16.211193. Both seeds miss both bars. All three held-out clients miss the mean bar on both seeds; the 1-bit handheld client is worst (5.2740/6.7049 mean), while the custom-skin client is closest (0.7606/0.8171). The audit-held-out split does not rescue it (2.6003/3.7951 mean).

The mechanism is therefore **failed**, not retired: the pre-registered consequence is the render-and-compare second mechanism (new EXP-001b card) before any final B verdict. **EXP-002 has not been started** and remains blocked. The result is not comparable to the occupancy F1 references (true lattice `0.974763`, predicted lattice `0.037152`, learned head `0.439024`) or to M55 hand geometry (`0.329300` mean, `2/28` over threshold); those measure different quantities and populations. Receipt: [exp001-corner-probe.json](exp001-corner-probe.json); narrative: [EXP001_CORNER_PROBE.md](EXP001_CORNER_PROBE.md).

## EXP-001b - canonical-frame residual refinement (mechanism 2)

- Population: P1, the same enumerated 328 affine cases EXP-001 scored (288 development + 40 audit-held-out, all from the 3 development clients, sampler seed `20261026`, three views per group), scored on the same **326** cases whose four corners are inside the capture, with the same **2** cropped `heldout_custom_same` cases carried as coverage failures. The harness imports EXP-001's own population builder, so a changed case count, case identity or padded size fails before any training step. The scale stays each case's `appearance.effective_cell`; the 5 review configs remain audit-only and unadmitted. Declared 2026-11-17, before any EXP-001b run; it replaces nothing and is the second mechanism EXP-001's card requires.
- Admission: mechanism 2 of Candidate B. Two copies of the declared pilot `ImageEncoder` (`widths=(16,32,64,96)`, `dimension=64`, 4 heads, 2 residual stages): a coarse stage identical in form to EXP-001's (data-derived corner-bias initialization from the 288 training cases only, no P1), then a refiner that reads a differentiable canonical warp of the prepared capture. The warp is the exact projective map from the coarse quad's own cell frame: margin `6.0` cells, `8` pixels per cell, canonical raster `176x256`, `grid_sample(mode="bilinear", align_corners=False)` with the codebase's boundary convention (normalized `p` samples pixel position `p*W - 0.5`). The residual head is zero-initialized in weight and bias, so its step zero is exactly the coarse estimate; it predicts four corner positions in the current frame's cell units, each clamped to `+/-3.0` cells from its nominal position, and the correction is composed as a homography and re-warped, `4` iterations in both training and evaluation. No edge detector, colour statistic, anchor rule, decision threshold or inset constant enters the path - the warp is a differentiable sampler with declared geometry, and no `ModelConfig` flag is added (the flag farm stays frozen as `legacy-m3`). Loss: mean over the coarse estimate and the four refinement steps (five equally charged terms) of the masked mean Euclidean corner error in effective cells, so the coarse stage stays trained under the composite objective instead of drifting to whatever makes the refiner's job easiest. Batch 1, AdamW(`lr=1e-3`, `weight_decay=.01`), gradient clip `1.0`, 4,096 updates per seed, seeds `20261026` and `20261027`, trained from scratch on the same 288 synthetic training cases.
- Metric: per-case four corner errors in effective cells at the final iteration, summarized as mean and 95th percentile over the 1,304 values of the 326 scored cases, per seed; the iteration curve `0..4` and per-client/per-split summaries are reported beside it. Iteration `0` is that run's own coarse stage on the identical weights and cases, so the refiner's attributable gain needs no second run.
- Kill: mechanism 2 passes only if on **both** seeds the final mean is `<= 0.25` cell **and** the final 95th percentile is `<= 0.40` cell. Declared readings: `refine-moves-without-clearing` if the absolute bar is missed on at least one seed but on **both** seeds the final mean is `<= 1.00` cell, the final mean is `<= 0.50` of that seed's iteration-0 mean, and the final p95 is `<=` that seed's iteration-0 p95; `refine-fails` otherwise. A pass unblocks EXP-002. Any reading that leaves the bar unmet retires Candidate B's learned-canonicalization direction under DIRECTION section 5 (two independent mechanisms), and EXP-002 stays unstarted. The `0.10`-`0.25` band is "iterate one more mechanism", not a pass.
- Cheapest instrument: this run's own iteration-0 column is the no-refinement null on the identical weights and cases, so mechanism attribution is read from the same forward passes and costs nothing extra.
- Cost: 4,096 updates per seed, two seeds, `<= 1.5 GiB` peak commit, `<= 60 min` wall each under the runner's 3,600 s supervisor cap, CPU only, one CPU-library thread. Pre-run preflight (2026-11-17, `runs/exp001b-smoke-r2`, two declared updates and four scored cases): `0.644` s per update, `860,450,816` B peak job commit, so 4,096 updates plus corpus setup and the 326-case evaluation is about `2,900` s - inside the cap with headroom. The preflight's numbers are diagnostics only; it has no verdict.
- Disk: `<= 0.3 GiB` retained (initial and final weight snapshots per seed, the loss curve and the result JSON; no optimizer state), declared against the headroom in [SPACE_PLAN.md](SPACE_PLAN.md).
- Decision: pass admits EXP-002; `refine-moves-without-clearing` keeps B alive for exactly one more declared mechanism; `refine-fails` retires B and sends the effort to EXP-003 and the coverage product.

**Result (2026-11-17, fail, mechanism 2).** Both seeds ran 4,096 updates and scored exactly the 326 fully corner-visible P1 cases over the declared five-term iteration curve. Seed `20261026`: coarse `2.099342` / `5.829087`, best iteration 2 `1.986690` / `6.063636`, reported final **`2.055838` / `6.348762`**. Seed `20261027`: coarse `2.888847` / `7.487978`, best iteration 3 `2.591082` / `6.986611`, reported final **`2.609540` / `7.430264`**. Pooled over both seeds: `2.494094` / `6.755718` -> **`2.332689` / `6.685279`**. Both seeds miss both bars and read `refine-fails`; the attribution conditions fail as well (the final mean is far above the `1.00`-cell ceiling and on seed 1 the final p95 is worse than its own coarse stage). The mechanism is not inert - the pooled mean improves `0.161` cells and training-sample error roughly halves - but it does not transfer to the unseen clients, where the 1-bit handheld dominates at `4.3303` / `5.3479` cells mean. Per this card, **Candidate B's learned canonicalization is retired** and EXP-002 stays unstarted. Receipt [exp001b-render-compare.json](exp001b-render-compare.json); narrative [EXP001B_RENDER_COMPARE.md](EXP001B_RENDER_COMPARE.md).

## EXP-002 - cell reader at ground-truth corners

- Population: P1, same 328 cases; the corners come from the generator, so the card measures the reader alone. The 326 fully visible cases are scored; the 2 cropped cases are coverage failures and, if non-empty, count as exact failures against the full P1 denominator. The exact success band therefore has to be met on the scored subset with enough margin to absorb them.
- Admission: 10x20 coordinate queries over the canonical raster, occupancy/type/visibility heads, `unknown` as a class, the standing paired-raster equivalence test in the suite.
- Kill: cell occupancy F1 **< 0.90** on P1, or exact non-empty board rate **< 0.70** at ground-truth corners. Success band: F1 >= 0.95 and exact rate >= 0.95.
- Cheapest instrument: ground-truth corners isolate the reader; no canonicalizer training is charged to this card.
- Cost: 8,192 updates, two seeds, <= 6 GiB peak, <= 4 h wall each.
- Disk: <= 1.0 GiB retained (three snapshots, no optimizer state).
- Decision: pass admits the full reader (EXP-001 + EXP-002 stack); kill sends the effort to EXP-003 and the coverage product.

## EXP-003 - procedural renderer oracle-start recovery

- Population: 32 held-out client cases with a non-empty stack, drawn from P1.
- Admission: the existing procedural corpus-v3 renderer only; the true state is perturbed by one cell and one wrong piece; no training and no learned renderer.
- Kill: recovery **< 90%** of cells, or residual ranking of the true state against a wrong state **AUC < 0.90**, or more than **2 s** per capture on the declared CPU. Success: recovery >= 95% and AUC >= 0.90.
- Cheapest instrument: no learned component is trained; this is the cheapest possible read of whether render-and-compare can identify a discrete state under client variation.
- Cost: one bounded diagnostic, <= 1 GiB peak, <= 30 min. Pre-run preflight (2026-11-17, `runs/exp003-smoke-r4`, three declared cases, no verdict): `61.2` s total, `375,488,512` B peak job commit, `59` renders per capture and `1.10`-`2.04` s per capture (mean `1.558` s) at the declared `2` scans x `4` proposed cells; the 32-case run is about `45` s of population construction plus `2` min of scoring, inside the cap.
- Disk: <= 0.2 GiB retained (report, logs, no weights).
- Decision: pass makes render-and-compare the refiner and abstention signal for B; kill ends the learned-renderer plan before it is commissioned.

**Pre-run amendment (2026-11-17, before any EXP-003 receipt exists).** The card fixed the
population, the renderer and the bars, but left five things a run cannot be scored without, and one
of them was a defect in the card's own metric. All five are pinned here with no receipt in
existence; the only EXP-003 artifact so far is a diagnostic smoke with no verdict.

1. **Draw.** P1 is enumerated in its canonical order (`development` then `audit`, group `0..95`,
   view `0..2`), the 2 cropped `heldout_custom_same` cases stay coverage failures, and the 32 cases
   are the stride draw over the 301 visible cases with a non-empty locked board:
   `index(i) = round(i * 300 / 31)` for `i = 0..31`. The draw is a function of the population
   alone, spans its whole order, and keeps the three held-out clients and the archetype rotation
   represented; the receipt carries the per-client, per-split and per-archetype row counts.
2. **Perturbation.** Both edits are applied to the *latent* board and scored against the
   *image-supported* labels, so a client that aliases a type cannot be charged for it. The removal
   site is an occupied cell whose type the client names (or whose piece is aliased) and is never a
   `G` cell; the retyped site is a cell whose own label names one piece, retyped to another named
   piece. `heldout_handheld_1bit` aliases every piece, so its cases carry the removal site only and
   the pooled site denominator is `32 +` (the number of cases with a named type), not `64`.
3. **Re-render.** A candidate state is drawn by the same client from the case's own render seed
   XORed with a declared constant, taking the smallest offset whose `randint(*client.cells)` draw
   equals the capture's cell size. Geometry (cell size, layout, canvas, lattice) is then identical
   to the capture and only the renderer's stochastic detail - background bleed through the panel,
   mino texture, effects, occluder placement - is redrawn. Re-using the capture's own seed would
   reproduce its bytes exactly and prove nothing; a different cell size would charge a geometric
   mismatch to the state.
4. **Residual and loop.** The residual is the mean absolute RGB difference over the board interior
   of the canonical cell-frame raster the refinement already declares (margin `6.0` cells, `8` px
   per cell, `176x256`, the same homography and `grid_sample` convention), so the metric is per cell
   and resolution-independent. The loop is a blind residual-guided hill-climb: at each scan the `4`
   highest-residual cells are proposed, each is tried with all `8` cell values (`empty` and the 7
   pieces), the best strictly improving single-cell move is accepted, and the loop runs at most `2`
   scans - the number of declared perturbation sites - for at most `1 + 2*4*7 = 57` renders per
   capture. No proposal reads the truth.
5. **Recovery is scored over perturbation sites, not over all 200 cells.** As written, "recovery of
   90% of cells" was satisfied by doing nothing: a two-site perturbation already leaves `198/200`
   = `99%` of cells correct, so the published bar measured the perturbation, not the recovery. The
   metric is the fraction of applied perturbation sites whose image-supported label is restored
   (`2` per case with a named type, `1` for the aliased client), pooled over the 32 cases; the
   200-cell agreement is reported beside it as a diagnostic and is not the bar.

**Reading rule (numeric, fixed before the run).** `recover-passes` if pooled site recovery
`>= 0.95`, ranking AUC `>= 0.90` and mean wall per capture `<= 2.0` s; `recover-one-more-mechanism`
if `0.90 <=` recovery `< 0.95` with AUC `>= 0.90` and latency met; `recover-fails` if recovery
`< 0.90`, or AUC `< 0.90`, or mean latency `> 2.0` s. AUC is the fraction of the 32 cases whose
true-state residual is below the perturbed state's (ties `0.5`), each rendered from the same
candidate seed. The mean is the deciding latency statistic; median, p95 and max are reported beside
it. All three readings leave the coverage product of [DIRECTION_REVIEW.md](DIRECTION_REVIEW.md)
section 5 as the fallback; a pass makes render-and-compare the refiner and abstention signal.

**Result (2026-11-17, pass).** The 32-case stride draw over P1's 301 visible non-empty cases ran
in `66.8` s with `375,201,792` B peak job commit: `42/42` perturbation sites restored (`1.000`
pooled; the perturbed start scores `0/42`), `32/32` cases fully recovered, whole-board agreement
`0.9934375` -> `1.0000000`, ranking AUC `1.000` (the true state's residual is below the perturbed
state's in every case), and `0.857` s mean per capture
at `59` renders each (`0.724` median, `1.421` p95, `1.456` max), against the `2.0` s mean bar. Reading **`recover-passes`**: render-and-compare
is admitted as the refiner and the abstention instrument, and the coverage-product fallback is not
triggered. The residual gap is the number to carry forward - a one-cell change moves the residual
`60.2%` on `heldout_mobile_dark` but only `2.8%` and `5.3%` on the two aliased clients, where the
signal is a few per cent of the renderer's own noise floor and still orders correctly only because
both hypotheses are drawn with the same seed. Limits, stated in the narrative: the geometry is the
generator's own lattice so this says nothing about finding the board, the recovery is local rather
than global, the retype half exists only for the 10 cases whose palette names a type, and no
learned component was trained. Receipt [exp003-oracle-recovery.json](exp003-oracle-recovery.json);
narrative [EXP003_ORACLE_RECOVERY.md](EXP003_ORACLE_RECOVERY.md).

## EXP-005 - render-and-compare geometry refinement from a perturbed quad

- Population: P1, the same 326 corner-visible cases and the same **32-case stride draw** over
the 301 visible non-empty cases that EXP-003 scored (`index(i) = round(i * 300 / 31)`), imported
from EXP-003's own builder and draw function so case identity cannot drift. Every corner error is
reported in each case's `appearance.effective_cell`, as in EXP-001 and EXP-001b.
- Admission: Candidate C's exact renderer, no training and no learned component. Per case the
state is the generator's own board (oracle state, so the card measures geometry alone) rendered
**once** with EXP-003's declared independent re-render seed and sampled onto the canonical cell
frame of the true lattice; that raster is the fixed appearance template. The capture is sampled
with the candidate frame, the objective is EXP-003's declared residual (mean absolute RGB
difference over the board interior), and the search is a coordinate descent over the four corners'
eight parameters in cell units: start from the true quad offset per corner by
`(+2.0,+1.5), (-1.5,+2.0), (+1.5,-2.0), (-2.0,-1.5)` cells - a `2.5`-cell displacement per corner
with the centroid preserved, the order of the retired canonicalizer's `2.33` (the run reports its
own measured start error, which follows each client's aspect). The search has two declared stages:
a uniform-translation grid over `{-2, -1, 0, 1, 2}` cells in both axes (all four corners move
together, 25 warps) to take out a translation-like error, then one improving sweep at each rung of
the declared ladder `1.0, 0.5, 0.25, 0.125, 0.0625, 0.03125` cells over the eight corner
parameters, accepting a `+/-` move only when it strictly lowers the residual by `1e-6`. No threshold, edge detector or anchor rule
enters the objective; the ladder is a declared search schedule, not a tuned constant.
- Metric: per-case four corner errors in effective cells after the search (128 values over the 32
cases), summarized as mean and 95th percentile, beside the same two statistics at the declared
start and the per-case residual trace.
- Kill: fail if the final mean corner error is **> 0.25** cell or the 95th percentile is
**> 0.40** cell; pass if the mean is **<= 0.10** cell and the 95th percentile **<= 0.25** cell
(DIRECTION section 1's registration condition); the band `0.10`-`0.25` mean is "one more mechanism",
not a pass. Latency kill: mean **> 2.0** s per capture. A pass makes C the registration mechanism
that B could not supply and unblocks EXP-002 at C-refined corners; a fail leaves registration
walled and sends the effort to the coverage product.
- Cheapest instrument: it is the instrument - one render per case for the template, then warps
only, so the geometry question costs no training and no renderer in the loop.
- Cost: 32 cases, `~100` warps per case, `<= 1 GiB` peak commit, `<= 15 min` wall, CPU only.
- Disk: `<= 0.1 GiB` retained (one report and its log, no weights).
- Decision: pass unblocks EXP-002; the `0.10`-`0.25` band requires one more mechanism before any
registration claim; fail confirms the wall and retires C's registration role.

**Pre-run amendment (2026-11-17, before any EXP-005 receipt exists).** A pre-run probe on four
drawn cases (`runs/exp005-dbg.py`) measured the truth as the objective's minimum (`0.0265` on
`heldout_custom_same` against `0.0719` at the declared start) while the declared descent ended
`0.4`-`7.2` cells out with only `0.02`-`0.03` of residual improvement - the search, not the
information, was the wall. Running the card as written would therefore have published a number
about the optimizer and called it a registration verdict, so the card's primary criterion is
fixed here, before any receipt exists:

1. **Primary, the information question.** The residual ranks the true quad below the declared
   `2.5`-cell perturbation on at least `90%` of the 32 cases (EXP-003's ranking form: `1`, `0.5`
   or `0` per case, AUC = the mean). This needs no search, so it cannot be confounded by one.
   Reading: `geometry-identifies` at AUC `>= 0.90`, `geometry-fails` below.
2. **Secondary, the optimizer question.** The declared two-stage descent's final corner error,
   with the bars above: `descent-recovers` at mean `<= 0.10` and p95 `<= 0.25` cell,
   `descent-partial` at mean `<= 0.25` and p95 `<= 0.40`, `descent-stalls` above either. The
   latency bar applies to it.

The card passes only if both readings pass, and its kill is unchanged in effect: a geometry that
neither ranks nor recovers is walled. A pass on ranking with a stall on recovery is the
interesting mixed result - it says the residual carries the answer and the declared search cannot
exploit it - and it sends the effort to a better optimizer, not to a learned renderer.

**Result (2026-11-17, `geometry-identifies-search-stalls`).** The 32 cases ran in `69.6` s at
`368,558,080` B peak job commit. **Primary: the residual identifies the geometry.** The true quad's
residual is `0.016661` mean against `0.087291` at the declared `2.5`-cell perturbation, and it ranks
below it in **32/32** cases (AUC `1.000`) - a factor of `5.2`, far larger than the one-cell *state*
signal EXP-003 had to resolve. **Secondary: the declared descent does not exploit it.** Final corner
error is `2.364` cells mean, `5.141` p95, `7.226` max against a `2.508` / `2.551` start: `0/32` cases
reach the `0.25` bar, `21/32` improve at all, and the p95 is worse than the start because the walk
accepts appearance improvements that are not steps toward the truth. Latency `0.960` s mean
(`1.278` s p95) at `324.5` warps. Reading `descent-stalls`: the card does not pass, EXP-002 stays
unstarted, and registration is not solved by this mechanism. The measured cause is the optimizer and
the objective's landscape, not missing information - so the next instrument is a stiffer search over
a low-dimensional geometry family (translation, scale, rotation) before any per-corner refinement,
not a learned renderer. Receipt [exp005-quad-refine.json](exp005-quad-refine.json); narrative
[EXP005_QUAD_REFINE.md](EXP005_QUAD_REFINE.md).

## EXP-006 - low-dimensional family registration search

- Population: P1's 326 corner-visible cases, scored on the same **32-case stride draw** EXP-003 and
EXP-005 used (`index(i) = round(i * 300 / 31)`), imported from their builder so case identity cannot
drift. Every corner error is in the case's `appearance.effective_cell`.
- Admission: Candidate C's exact renderer, oracle state (the generator's own board rendered once with
EXP-003's declared independent re-render seed = the fixed appearance template), and EXP-003's
residual (mean absolute RGB difference over the board interior of the candidate frame). The family
is the **affine rectangle**: every admitted P1 client renders an affine board (`Lattice` with
orthogonal `u`, `v`; the perspective configs are audit-only), so the true quad is exactly a rotated,
anisotropically scaled rectangle and the family is `centre (2) + rotation (1) + pixels per cell in
`u` and in `v` (2)` = **5 parameters**. The receipt checks per case that the truth's own five
parameters reproduce its quad to `1e-6` pixels, so `true quad is in the family` is measured, not
assumed. Search: Adam on the residual through the differentiable canonical warp, declared learning
rates (`0.20` px centre, `0.01` rad rotation, `0.02` log-scale), `300` steps, **three declared
starts** - the coarse estimate's own implied parameters and the same with rotation `+/-8` degrees -
keeping the lowest-residual result; the search box is tied to the coarse estimate (centre `+/-2.5`
cells, rotation `+/-15` degrees, each axis scale within `0.85`-`1.15` of its implied edge length), so
nothing is searched outside a plausible coarse estimate's reach. No threshold, edge detector, anchor
rule or hand statistic enters the objective.
- Metric: per-case four corner errors in effective cells at the best of the three starts (128
values), with mean, p95, max, the count of cases with a per-case mean `<= 0.25` cell, and the same
statistics at the declared start (EXP-005's `2.5`-cell projective perturbation). Three controls are
reported beside them, never as the verdict: the search-free separation of the true quad's residual
against the start's (EXP-005's reading), the search-free separation against a **geometry-blind
template** (a constant raster at the template's mean colour), and a **negative control** in which the
same search runs against that geometry-blind template: its recovered quad must be farther than
`0.25` cells from the truth in at least `29` of `32` cases, otherwise the card reads
`control-invalid` and makes no registration claim.
- Kill: **fail** if the final mean is `> 0.25` cell, or p95 `> 0.40` cell, or fewer than `29` of
`32` cases are inside `0.25`; **partial** if mean `<= 0.25` and p95 `<= 0.40` but the pass band is
missed; **pass** if mean `<= 0.10`, p95 `<= 0.25`, at least `29/32` cases inside `0.25`, the negative
control holds and the mean latency is `<= 5.0` s. The declared start is `2.5` cells, so no reading
can be satisfied by doing nothing, and the verdict is a corner-error statement about registration -
the residual separations are context, never the verdict.
- Cheapest instrument: one template render per case, then differentiable warps only; the family is
five numbers wide, so the search cannot trade appearance against geometry the way EXP-005's eight
per-corner parameters could.
- Cost: 32 cases, `3 x 300` Adam steps per case, `<= 1.5 GiB` peak commit, `<= 20 min` wall, CPU only.
- Disk: `<= 0.1 GiB` retained (one report, its log, no weights).
- Decision: pass makes the low-dimensional family the registration mechanism and unblocks EXP-002;
`partial` requires one more declared mechanism before any registration claim; fail states the wall as
an optimizer/liveness bound with the controls reported, keeps EXP-002 unstarted and leaves the
coverage product as the declared fallback.

**Pre-run amendment (2026-11-17, before any EXP-006 receipt exists).** Seven of the drawn cases
(indices `0, 1, 2, 8, 9, 16, 17`) were used as a preflight, so those seven are not out-of-sample for
the *schedule's* design; the receipt reports all 32 and the narrative says so. The preflight changed
the declared search four times, each for a measured reason rather than for an outcome:

1. **A single-scale Adam descent is not enough.** `0.5` px/step, `240` steps, seeded at the coarse
estimate's implied parameters recovered 5/7 cases to `<= 0.02` cells but stalled two cases `2.37`
and `0.72` cells out, because the declared shear start biases the implied edge lengths by up to
`1.53x` on one axis and the residual's cell-period barriers trap a one-scale walk.
2. **The centre box clamps the truth out at 2.5 cells.** The declared start is exactly `2.5` cells
out, so a `+/-2.5`-cell box holds the answer on its own wall; the box is `+/-4` cells, which is the
retired canonicalizer's `3.032`-cell coarse estimate plus a corner region.
3. **A `+/-25%` scale box makes the answer unreachable.** The same shear biases the implied scales
by up to `1.53x`, and the box held `su` at `8.96` px per cell against a true `11.0`; the box is a
declared **factor of two** on each axis, and every binding of a box is recorded per case so a result
sitting on a wall cannot pass for one that found the interior.
4. **A squared loss settles on a wrong geometry.** On `heldout_custom_same` it reached a residual of
`0.0056` at `0.31` cells where the truth's own L1 residual is `0.0196`, so L2 is not a stand-in for
the declared objective: the search optimises EXP-003's L1 residual and nothing else.

The declared search is therefore: **nine seeds** (rotation `-8, 0, +8` degrees crossed with edge
length factors `0.7, 1.0, 1.4` of the coarse estimate's implied edges), each sieved for `40` steps at
the coarsest level (`16` canonical pixels per sampled point), the best **two** continuing down a
`16 -> 8 -> 4 -> 1` pyramid at declared per-level rates (`2.0, 0.6, 0.2, 0.05` px per step, `40`,
`60`, `60`, `60` steps). The fine-level trace is recorded. The latency bar stays `5.0` s and is not
moved after a measurement: if the budget binds, the card reads `family-stalls` and the receipt
reports the cost, because a registration instrument that needs more time than it was given has not
shown what this card asks.

**Result (2026-11-18, `family-stalls`).** The 32 cases ran in `443.1` s wall (`438.5` s in the
receipt) at `448,278,528` B peak job commit (`428` MiB against the `1.5` GiB ceiling), `1,140` warps
in every case and `5.201` s mean latency (`5.809` median, `6.454` p95, `10.072` max). The family
contains the truth on `32/32` cases and the geometry-blind control leaves `0/32` cases inside `0.25`
(`5.923` cells mean), so the reading is admissible. **The search misses the bar: mean `0.735` cell,
p95 `2.797`, max `4.788`, `18/32` cases inside `0.25` and `16/32` inside `0.10`, against a `2.508` /
`2.551` start with `30/32` cases improving.** The pooled mean hides a per-client split:
`heldout_mobile_dark` is effectively exact (`0.011` mean, `10/10` inside `0.25`), `heldout_custom_same`
reaches `8/10`, and `heldout_handheld_1bit` fails `0/12` (finals `0.905`-`3.49` cells). Pooled
residuals are `0.016662` at the truth, `0.087291` at the start, `0.042017` at the answer and
`0.127135` under the blind template, so the search improves on the start by a factor of two and still
prefers a geometry the objective scores worse than the truth; no case finished on a declared box wall
(`0` centre, `0` rotation, `0` scale bindings). The mean latency also exceeds the `5.0` s bar, which
the receipt reports separately as `cost_bound: false` rather than folding into the accuracy reading.
Reading `family-stalls`: the card does not pass, EXP-002 stays unstarted and no learned renderer is
commissioned. The family is the right width - five parameters beat EXP-005's eight free corners on
every statistic (`2.364` -> `0.735` mean, `0/32` -> `18/32` inside the bar) - so the measured cause is
per-client, not general: a post-hoc diagnostic (no verdict, not an instrument in this card) puts the
`1-bit` client's residual at the *correct* geometry at `0.020441`, `14.5` times `mobile_dark`'s
`0.001412`, so a `0.1`-cell step is worth `0.78` of that client's own independent-template mismatch
where it is worth `8.9` on `mobile_dark`. The next declared question is that template mismatch on the
aliased clients, re-read on this draw with these bars. Receipt
[exp006-family-search.json](exp006-family-search.json); narrative
[EXP006_FAMILY_SEARCH.md](EXP006_FAMILY_SEARCH.md).

**Post-result pointer (2026-11-18, added after this card's receipt; no bar, metric or reading above
changes).** EXP-007 ran this card's named next instrument - the same family, seeds, pyramid, box,
template and start compared under one declared softening pass and a per-channel photometric fit, on
the same draw with the same bars. It reads `compensation-stalls` with both of its pre-registered
predictors unmet: the 1-bit floor halved (`0.020441` -> `0.009156`) but stayed `10.7x` the mobile
client's against a `<= 4.8` target, and the 1-bit search did not move (`0/12` inside `0.25`, mean
`1.974` against `1.750`). The template mismatch this result named is therefore **excluded** as the
cause of the 1-bit failure; the campaign now carries the objective's roughness between basins as the
next declared question. Receipt [exp007-template-mismatch.json](exp007-template-mismatch.json);
narrative [EXP007_TEMPLATE_MISMATCH.md](EXP007_TEMPLATE_MISMATCH.md).

## EXP-007 - matched-appearance family search on the aliased client

- Population: P1's 326 corner-visible cases, scored on the same **32-case stride draw** EXP-003,
EXP-005 and EXP-006 used (`index(i) = round(i * 300 / 31)`), imported from EXP-003's builder so
case identity cannot drift. Every corner error is in the case's `appearance.effective_cell`.
- Admission: EXP-006's instrument unchanged except for the declared appearance nuisance - the same
eight-parameter-free family (`centre`, `rotation`, `pixels per cell in u` and `in v`), the same
differentiable canonical warp, the same nine-seed sieve and `16 -> 8 -> 4 -> 1` pyramid, the same
`+/-4`-cell / `+/-20`-degree / factor-two box, the same EXP-003 re-render seed and the same oracle
state, so the confound this card measures is exactly the one EXP-006 measured. What changes is how
two rasters are compared, and it changes **without reading the truth**:
  1. **Softening.** One separable Gaussian pass on the sampled capture and on the template alike,
     `sigma = 1.0` canonical pixel (`1/8` cell), applied in canonical-pixel units at every pyramid
     level (`sigma / decimation` samples), so the fine level is softened by a fraction of a cell
     and coarse levels are already averaged. It softens the client's own pixel-scale rendering
     pattern on both sides; it cannot move a cell edge by more than the sigma itself.
  2. **Photometric fit.** At every step the sampled hypothesis is mapped onto the template by a
     per-channel affine fit (`a * x + b`, gain clamped to `[0.5, 2.0]`, bias free) by least squares
     over the board interior, and the loss is the mean absolute difference of the **fitted** sample.
     This absorbs a client's tone/contrast mismatch and nothing about its geometry.
  No threshold, colour rule, edge detector or anchor enters the objective, and no constant here is
  fitted per case: the sigma and the gain clamp are declared once, for every case and every client.
- Metric: per-case four corner errors in effective cells after the compensated search (128 values),
mean, p95, max, the count of cases with a per-case mean `<= 0.25`, the same statistics at EXP-005's
declared `2.5`-cell start, and the **per-client split** in EXP-005's and EXP-006's form so the three
read side by side. Cost is reported separately: latency mean/median/p95/max against the `5.0` s bar
and the job's peak commit against the `1.5` GiB ceiling, never folded into the accuracy reading. The
geometry-blind control is the same compensated search against a constant raster at the template's
mean colour; it must leave at least `29/32` cases farther than `0.25` cells, otherwise the card
reads `control-invalid` and makes no claim.
- Kill: **fail** (`compensation-stalls`) if the final mean is `> 0.25` cell, or p95 `> 0.40` cell,
or fewer than `29` of `32` cases are inside `0.25`; **partial** (`matched-appearance-partial`) if
mean `<= 0.25` and p95 `<= 0.40` but the pass band is missed; **pass**
(`matched-appearance-recovers`) if mean `<= 0.10`, p95 `<= 0.25`, at least `29/32` inside `0.25`, the
control holds and the mean latency is `<= 5.0` s. The declared start is `2.5` cells, so no reading
can be satisfied by doing nothing.
- Pre-registered predictors (reported beside the reading, never folded into it): EXP-006's post-hoc
diagnostic measured the `heldout_handheld_1bit` residual at the *correct* geometry at `0.020441`,
`14.5x` `heldout_mobile_dark`'s `0.001412`. If that floor is the independently drawn template, then
  - **P1 - the floor is the mismatch:** under compensation the 1-bit client's truth residual falls
to **`<= 4.8x`** the mobile client's in the same run (a third of the measured `14.5x`), and
  - **P2 - the mismatch is the search's cause:** the compensated search puts at least **`8` of the
`12`** 1-bit cases inside `0.25` cells (EXP-006: `0/12`).
  Both are stated here, before any EXP-007 measurement exists, and each is recorded as a boolean.
The card's *verdict* is the corner error against the bars; the predictors say which of two
unflattering outcomes the run produced, and a run where P1 fails is the complete negative result
"the 14.5x floor is not the independent template draw".
- Cheapest instrument: one template render per case, one compensated search per case, warps only -
no training, no learned renderer, no second render draw, no per-client calibration pass that could
smuggle the truth in.
- Cost: 32 cases, EXP-006's `1,140` warps per case plus one softening convolution and one
least-squares photometric fit per step, `<= 1.5 GiB` peak commit, `<= 20 min` wall, CPU only.
- Disk: `<= 0.1 GiB` retained (one report, its log, no weights).
- Decision: `matched-appearance-recovers` makes the matched-appearance residual the registration
mechanism and would unblock EXP-002 subject to DIRECTION's three-seed paired block;
`matched-appearance-partial` needs one more declared mechanism before any registration claim;
`compensation-stalls` with P1 met states the wall as the optimizer and retires the template-mismatch
explanation of the search failure while keeping the floor result; `compensation-stalls` with P1 unmet
retires the mismatch explanation altogether, which is a result this campaign keeps.

**Pre-run amendment (2026-11-18, before any EXP-007 receipt exists).** One preflight case was run on
population index `3`, which is **not** in the declared draw (`round(i * 300 / 31)`), so the 32 scored
cases are untouched by the schedule's design. It reported start `2.500` -> final corners
`0.004`-`0.018` cells, geometry-blind control `5.2`-`8.2` cells, matched floor at the truth `0.00055`
against `0.00111` under the EXP-003 objective, fitted gains `1.0000` on all three channels, and
`1,140` warps. Two consequences, neither of which moves a bar:

1. **The template's softening is computed once per pyramid level.** The template is fixed for a
   whole search, so the same declared pass is applied to it once per level instead of at every
   step; the loss is arithmetically identical and the preflight measured the difference.
2. **The preflight's search latency was `14.2` s, so the `5.0` s ceiling in this card will bind.**
   It is **not** moved. The pass band includes the cost ceiling as written, the receipt reports the
   measured latency and `cost_bound` beside the accuracy band, and a run that meets the accuracy
   band but not the ceiling reads `matched-appearance-partial` - accurate-but-slow is a finding, not
   a capability verdict, and the declared next step from it is a cheaper comparison, not a re-scored
   bar.

The declared mechanism, sigma, gain clamp, bars and both predictors are unchanged by this
amendment.

**Result (2026-11-18, `compensation-stalls`, both predictors unmet).** The 32 cases ran in `561.1` s
wall (`558.6` s in the receipt) at `465,670,144` B peak job commit (`444` MiB against the `1.5` GiB
ceiling), `1,140` warps in every case and `6.968` s mean search latency (`6.066` median, `11.175`
p95, `13.804` max). The truth is in the family `32/32`, the geometry-blind control leaves `0/32`
inside `0.25` (`5.326` cells mean), and no case finished on a declared box wall. **The card does not
pass:** mean `0.769` cell, p95 `3.688`, `19/32` cases inside `0.25` (`18/32` inside `0.10`), max
`5.921`, `28/32` improving on the `2.508` / `2.551` start. Per client: `heldout_mobile_dark` `0.020`
(`10/10`), `heldout_custom_same` `0.073` (`9/10`, against EXP-006's `0.242` and `8/10`) and
`heldout_handheld_1bit` `1.974` (`0/12`, against EXP-006's `1.750`). **Both pre-registered
predictors are unmet.** The compensation does remove a real part of the floor - the 1-bit client's
residual at the correct geometry falls `0.020441` -> `0.009156` (`-55%`; mobile `-40%`, custom-skin
`-64%`; pooled `0.016662` -> `0.006802`) - but the pre-registered ratio is **`10.72`** against the
`<= 4.8` target (plain `14.48`), because the resolving client's floor falls too, and the 1-bit
search does not move: **`0/12`** inside `0.25` against the predicted `>= 8`, mean slightly *worse*,
finals `0.708`-`3.521`. The compensated objective separates the truth from the start *better* than
the plain one (`0.096` against `0.191` contrast) and the client still fails, so the measured cause is
not the objective's global separation. Reading `compensation-stalls`: EXP-002 stays unstarted and no
learned renderer is commissioned. The template mismatch is **excluded** as the explanation of the
1-bit search failure - a complete negative result - while the compensation is kept as a per-client
appearance component for `custom_same` (`3.3x` better, floor `-64%`). The next declared question is
the objective's roughness between basins (1-bit pixel flips make membership discrete at the step
scale the descent uses), and its cheap instrument is a declared roughness/barrier reading plus a
blur-continuation, named here and not started. Receipt
[exp007-template-mismatch.json](exp007-template-mismatch.json); narrative
[EXP007_TEMPLATE_MISMATCH.md](EXP007_TEMPLATE_MISMATCH.md).

**Post-result pointer (2026-11-18, added after EXP-008's receipt; no bar, metric or reading above
changed).** That question has now been measured, and the answer is negative: EXP-008 reads
`continuation-stalls` with **both** of its roughness predictors unmet - the 1-bit start-to-truth path
is monotone to three thousandths (mean barrier `1.0032`, interior minima `2.42`, truth its path
minimum `12/12`) and the blur-continued objective still leaves that client `0/12` inside `0.25`, its
mean improving only `1.974` -> `1.281`. The roughness this card named as the surviving explanation is
**not** what blocks the client either. Receipt [exp008-blur-continuation.json](exp008-blur-continuation.json);
narrative [EXP008_BLUR_CONTINUATION.md](EXP008_BLUR_CONTINUATION.md).

## EXP-008 - objective roughness and blur-continuation on the aliased client

- Population: P1's 326 corner-visible cases, scored on the same **32-case stride draw** EXP-003,
EXP-005, EXP-006 and EXP-007 used (`index(i) = round(i * 300 / 31)`), imported from EXP-003's
builder so case identity cannot drift. Every corner error is in the case's
`appearance.effective_cell`.
- Admission: EXP-007's matched-appearance comparison (the declared `1/8`-cell softening plus a
per-channel gain/bias fit, gain clamped `[0.5, 2.0]`), the same five-parameter affine family, the
same nine declared seeds, sieve, box, oracle state, EXP-003 re-render seed and start. What changes
is that the softening is **continued**: a declared per-level schedule of Gaussian sigmas in **cell**
units, coarsening the objective where the landscape is flattest and sharpening it as the descent
approaches the answer - `1.0, 0.5, 0.25, 0.125` cell at pyramid levels `16, 8, 4, 1` (in canonical
pixels: `8.0, 4.0, 2.0, 1.0`, and in samples `sigma_cells * 8 / decimation`). The finest level's
sigma is exactly EXP-007's fixed `1.0` canonical pixel, so the **terminal objective is the same
one EXP-007 used** and any difference in the result is attributable to the continuation, not to a
different final loss. The schedule is declared once for every case and every client; nothing reads
the truth and nothing is fitted per client.
- Metric: per-case four corner errors in effective cells after the continuation search, with mean,
p95, max, the count of cases inside `0.25` and inside `0.10`, the same statistics at EXP-005's
declared `2.5`-cell start, and the **per-client split** in EXP-005/EXP-006/EXP-007's form. Cost is
reported separately - latency mean/median/p95/max against the `5.0` s bar and the job's peak commit
against the `1.5` GiB ceiling - and never folded into the accuracy reading. The geometry-blind
control is the same continuation search against a constant raster at the template's mean colour; it
must leave at least `29/32` cases farther than `0.25` cells, otherwise the card reads
`control-invalid`.
- **Pre-registered roughness/barrier reading (no search).** For every case, and before the search
runs, one straight-line path in the five parameters from the declared start's implied parameters to
the truth's implied parameters is sampled at `41` declared fractions `k/40`, `k = 0..40`, and the
EXP-003 residual is measured at each point. Three numbers are reported per case and per client:
  - `minima`: interior local minima, the indices `1..39` with `r[i] < r[i-1] - 1e-9` and
    `r[i] < r[i+1] - 1e-9`;
  - `barrier`: `(max r - r[40]) / (r[0] - r[40])`, which is `1.0` for a monotone path and above
    `1.0` when the path rises above its own start;
  - `truth_is_path_minimum`: whether the path's minimum is the truth end within **`1%`** of the
    start-to-truth gap - a sample that beats the truth by less than a hundredth of that gap is the
    same basin, not a different one - and `false` when `r[0] <= r[40]`. The tolerance is declared
    here, before any measurement, and is applied identically to every case and client.
  The path is defined through the truth, so this is an **instrument reading**, not an inference path:
  it measures the objective, it does not locate the board, and no search reads it. When
  `r[0] <= r[40]` the barrier ratio has no denominator: that case reports `barrier: null` with
  `gap_positive: false`, the client's barrier mean is taken over the cases that do have a gap, and
  the count of both is reported - a case is never silently dropped and no number is invented for it.
- Kill: **fail** (`continuation-stalls`) if the final mean is `> 0.25` cell, or p95 `> 0.40` cell, or
fewer than `29` of `32` cases are inside `0.25`; **partial** (`continuation-partial`) if mean
`<= 0.25` and p95 `<= 0.40` but the pass band is missed - including the case where the accuracy band
is met and only the `5.0` s ceiling is not; **pass** (`continuation-recovers`) if mean `<= 0.10`,
p95 `<= 0.25`, at least `29/32` inside `0.25`, the control holds and the mean latency is `<= 5.0` s.
The declared start is `2.5` cells, so no reading can be satisfied by doing nothing.
- Pre-registered predictors (reported beside the reading, never folded into it):
  - **P1 - the aliased client's landscape is rough.** On `heldout_handheld_1bit` the mean interior
    minima are `>= 3`, the mean barrier is `>= 1.05`, and at most half the cases have the truth as
    their path minimum; on `heldout_mobile_dark` the mean interior minima are `<= 1`. This is the
    roughness the continuation is supposed to cross; if it fails, the search's failure is not path
    roughness at all and the card says so.
  - **P2 - the continuation moves the search.** The continuation search puts at least **`8` of the
    `12`** 1-bit cases inside `0.25` cells (EXP-006 and EXP-007: `0/12`).
  Each is recorded as a boolean, `roughness_prediction_met` is their conjunction, and a met predictor
  never makes the card pass: the verdict is the corner error against the bars.
- Cheapest instrument: one template render per case, `41` declared warps for the path reading and
  `1,140` warps for the search - no training, no learned renderer, no second render draw, no
  per-client fitting, and no extra search seeds beyond EXP-006's nine.
- Cost: 32 cases, the same `1,140` warps per case as EXP-006/EXP-007, `<= 1.5 GiB` peak commit,
  `<= 20 min` wall, CPU only. **Declared expectation: this instrument's per-step cost is higher than
  EXP-006's** (EXP-007 measured `6.968` s mean latency against the `5.0` s bar), so a run that meets
  the accuracy band and misses the ceiling reads `continuation-partial` and the declared next step is
  a **cheaper comparison**, not a re-scored bar; the ceiling is not moved here in advance or after.
- Disk: `<= 0.1 GiB` retained (one report, its log, no weights).
- Decision: `continuation-recovers` makes the continued objective the registration mechanism and
  would unblock EXP-002 subject to DIRECTION's three-seed paired block; `continuation-partial` needs
  one more mechanism or a cheaper comparison before any registration claim; `continuation-stalls`
  with P1 met states the wall as something other than the path's roughness (the continuation crossed
  what it was built to cross and the client still failed); `continuation-stalls` with P1 unmet
  retires the roughness explanation before a search is blamed for it.

### Pre-run amendment (2026-11-18, before the declared run)

Recorded before the 32-case run; it moves no bar, no predictor, no case and no schedule.

1. **Preflight disclosed.** The harness was run once end to end on **population index 1**
   (`development-30261026-v2-heldout_mobile_dark`, cell `10` px), a case **outside the draw**. It
   returned a `0.0060`-cell mean, `0` interior minima, barrier `1.0`, `0/1` control cases under the
   bar, `6.84` control cells and `4.15` s, which confirmed the path reading and the continuation
   end to end. Nothing was changed in response to it, and it is in no receipt, summary or verdict.
2. **The barrier's undefined case** is `null` with `gap_positive: false` (above), so a case whose
   path does not descend is counted, not silently dropped.
3. **`truth_is_path_minimum`'s `1%` tolerance** (above) applies to every case and client; the
   preflight's smooth case reports `0` minima and a path minimum at the truth end, which is what the
   tolerance is for.
4. **What the path reading is and is not.** It is defined through the truth's parameters, so it
   measures the objective and says nothing about whether a search could localise the board; no
   search, seed, bar or predictor reads it.

### Result (2026-11-18, `continuation-stalls`)

Read on the same 32-case draw at the declared bars; latency and memory are reported separately.

| Client | Cases | Mean | p95 | Inside `0.25` | Path minima | Path barrier | Truth is path min | EXP-006 / EXP-007 mean |
|---|---|---|---|---|---|---|---|---|
| `heldout_mobile_dark` | 10 | 0.027 | 0.081 | 10/10 | 0.0 | 1.000 | 10/10 | 0.011 / 0.020 |
| `heldout_custom_same` | 10 | 0.060 | 0.200 | 9/10 | 0.1 | 1.002 | 10/10 | 0.242 / 0.073 |
| `heldout_handheld_1bit` | 12 | **1.281** | 1.633 | **0/12** | 2.42 | **1.003** | **12/12** | 1.750 / 1.974 |
| **pooled** | **32** | **0.507** | **1.576** | **19/32** | 0.94 | 1.001 | **32/32** | 0.735 / 0.769 |

- The card does not pass: mean `0.507` against the `0.25` bar, p95 `1.576` against `0.40`, `19/32`
  inside `0.25` against the required `29` (`17/32` inside `0.10`), max `1.709`. `32/32` improve on the
  `2.508` start, the truth is in the family `32/32`, no case ends on a box wall, and the
  geometry-blind control is clean (`0/32`, `5.244` cells mean).
- **P1 not met.** The aliased client's path is nearly monotone: minima `2.42` (bar `3`), barrier
  **`1.0032`** (bar `1.05`), truth the path's minimum `12/12` (bar: at most half). Mobile reads `0`
  minima and `1.000`. The straight line to the truth is not rough on the client that fails.
- **P2 not met.** `0/12` inside `0.25` against the predicted `>= 8`; mean `1.281` against `1.750`
  (EXP-006) and `1.974` (EXP-007) - a real `27%` gain, every case still `1.03`-`1.36` cells out.
- The continuation does help elsewhere: `custom_same` `0.073` -> `0.060` (`9/10`, p95 `0.200`),
  pooled mean `0.769` -> `0.507` and p95 `3.688` -> `1.576`, no client made worse.
- Cost, reported separately and **not binding on this run**: `1,140` warps per case, latency mean
  `3.460` s (`3.410` median, `3.654` p95, `4.310` max) against the `5.0` s bar, `264.8` s wall,
  `466,403,328` B peak commit (`445` MiB against `1.5` GiB). The declared expectation that this
  instrument would cost more per step than EXP-006's was wrong on the measured run (`3.460` s against
  `5.201` s), so no cheaper comparison is proposed and no bar is re-scored.
- **Next instrument (2026-11-18): the terminal objective's own minimum, not the search's path.** All
  `32/32` cases end with a worse objective value than the truth's (`1-bit` `5.13x`, mobile `2.51x`,
  custom-skin `1.25x`; post-hoc, outside the verdict), so the separating measurement is a declared
  sub-cell profile of the terminal objective around the found answer and around the truth on this
  draw. Registration stays unsolved, EXP-002 stays unstarted, no learned renderer is commissioned,
  and that instrument is named here and not started. Receipt
  [exp008-blur-continuation.json](exp008-blur-continuation.json); narrative
  [EXP008_BLUR_CONTINUATION.md](EXP008_BLUR_CONTINUATION.md).

## EXP-014 - is the aliased client's ridge a template-draw artefact?

- Population: P1's corner-visible corpus-v3 cases, on the same **32-case stride draw** EXP-003 and
  EXP-005 through EXP-013 used (`index(i) = round(i * 300 / 31)`), imported from EXP-003's builder.
  The committed answers are EXP-008's and the line reading is EXP-010's, both re-read from their
  receipts and re-derived per case; nothing is re-searched, re-descented or re-tuned here.
- Admission: every instrument in this campaign compares a capture against **one** appearance draw of
  the truth state (EXP-003's declared re-render seed). That draw is a sample from the client's render
  distribution: on `heldout_handheld_1bit` the residual at the correct geometry is `0.009156` against
  a `0.096` start-to-truth contrast (EXP-007), and EXP-010 measured a translation ridge of `2.274`
  between the committed answer and the truth on that client which the escape ring (EXP-010/011), the
  multi-start sweep (EXP-012) and the two-raster gate (EXP-013) all failed to cross. This card
  separates the two explanations that fit those numbers, with no search: **the ridge is draw noise**,
  or **the ridge is state-independent**. The estimator is the **mean over the first `K` independent
  appearance draws** of the truth state, `K in {1, 2, 4, 8}`, each draw reproducing the capture's own
  cell size so that cell size, icon size, layout, canvas and lattice are identical and only the
  renderer's stochastic detail differs. The draws are nested (the `K = 2` mean is the first two draws
  of the `K = 4` mean), so the reading is one scaling curve. `K = 1` **is** the published instrument,
  not a re-implementation: the harness refuses to start unless the first draw is bit-identical to
  EXP-010's template and the `K = 1` line reproduces EXP-010's per-case values.
- The seven answers, stated before the run (DIRECTION section 2):
  1. **Mechanism.** A Monte-Carlo estimate of `E[appearance | state]` over the client's own render
     distribution, replacing one sample with the mean of `K`. Nothing is fitted, no constant, threshold,
     colour rule or anchor enters the path, and no `ModelConfig` flag is added. Cell edges are identical
     in every draw, so averaging cannot move an edge; it can only attenuate what the draws disagree
     about, and the capture is itself one draw from the same distribution.
  2. **Information.** The estimator's own draw variance falls by `1 - 1/K` (`K = 8` removes `87.5%`).
     That is a named capacity - nuisance appearance variance in the residual, not a new cell feature.
  3. **Generalization.** The argument is distributional, not per-client: it needs only that the capture
     and the template come from the same client's renderer, which every client in the zoo satisfies by
     construction, and it is tested on the held-out clients the campaign has never selected on.
  4. **Population.** The same selection-free 32-case draw and per-client split as EXP-005 through
     EXP-013, with the committed answers and the line reading taken from frozen receipts.
  5. **Kill.** Numeric, below; a *promising but walled* result is a fall of at least `0.25` in the
     aliased client's mean barrier that still misses the bar - one more declared mechanism.
  6. **Cost.** `<= 1.5 GiB` peak commit, `<= 20 min` wall, 32 cases, `492` matched-objective
     evaluations per case, no weights; disk `<= 0.1 GiB`.
  7. **Learning-path check.** It moves condition 1 (registration): a lower-variance template estimator
     changes what a read-out has to explain, and it is the only channel of the instrument that has
     never been varied.
- Metric: the campaign's own **answer-to-truth line** (EXP-010's `41`-sample translation line, rotation
  and scale held at the answer's own values) scored under each declared `K`, per case and per client:
  `barrier_ratio` (`(max - truth) / (answer - truth)`, `null` when the answer is not above the truth),
  `interior_minima`, `truth_is_line_minimum` (within `1%` of the gap, EXP-008's rule), the answer's and
  truth's own values, crest distance and boundary separation. Beside it, the **draw-to-draw spread**:
  the barrier ratio and the truth residual of each of the `8` single draws, with range, standard
  deviation and coefficient of variation. Three controls, each priced exactly: **`K = 1` reproduces
  EXP-010's line values** (tolerance `1e-9`), the **committed answers reproduce EXP-008** (tolerance
  `1e-6` cell), and the **`K = 1` ensemble mean equals the single draw** bit for bit.
- Kill: **`1.05`** mean barrier ratio at `K = 8` on at least **`8` of `12`** aliased cases, with
  neither solved client's mean barrier rising by more than **`0.02`** and no solved client losing a
  `truth_is_line_minimum` case, reads `ensemble-flattens`; a fall of at least **`0.25`** from `K = 1`
  that misses the bar or the solved-client clause reads `ensemble-partial` (one more mechanism);
  **`0.10`** is the draw-movement floor - a mean per-case barrier range across the `8` draws below it
  means the draws do not move this landscape at all, so `ensemble-inert` is the measured statement
  that the ridge is **not** draw noise. Any of the three controls failing reads `control-diverges` and
  publishes no claim. **Activation floor:** the `0.25` fall is four times the campaign's `0.020`
  attribution tolerance and a fifth of EXP-010's `1.274` excess, so a smaller move is inside the
  ridge's own scale and is reported as second-order rather than as a result.
- Pre-registered predictors, reported beside the reading and never folded into it: **P0** the three
  controls are exact; **P1** the draws move the landscape (aliased mean barrier range `>= 0.10`);
  **P2** the mean over all declared draws reaches the `1.05` bar on `>= 8/12` aliased cases; **P3** the
  mean does not cost the solved clients. Declared expectation, written before the run: the aliased
  client's board interior is drawn by a **flat, opaque, deterministic skin** with `grain` as its only
  stochastic element, so P1 may well fail and the honest landing would then be "the ridge is
  state-independent". A met predictor never makes the card pass; the reading is the kill row.
- Cheapest instrument: it is the instrument - one world replay, `8` renders and `492` profile
  evaluations per case, no search, no descent, no escape ring, no training and no learned component.
  A **preflight** ran one drawn case (`development-30261026-v1-heldout_custom_same`, draw index `0`,
  kept with its log and job at `runs/exp014-preflight.py`, `runs/exp014-preflight.log` and
  `runs/exp014-preflight-job.json`): `6.53` s, `492` evaluations,
  `line_deviation` **`0.0`**, `ensemble_identity_deviation` **`0.0`**, fidelity `3.4e-11` cell, `8` draws
  available for a `14` px cell, and a per-draw truth-residual CV of `2.7%`. The preflight fixed the
  cost statement and confirmed the controls; it changed **no** bar, predictor, `K`, tolerance or
  branch, and it is not evidence for any predictor. That case is disclosed here because it is in the
  draw.
- Cost: 32 cases, `<= 1.5 GiB` peak commit, `<= 20 min` wall, CPU only, one CPU-library thread under
  `scripts/run_bounded.py`; receipt `docs/exp014-appearance-ensemble.json`, job
  `runs/exp014-r1-job.json`. The harness refuses a dirty tree or a HEAD other than `--expect-head` and
  records the commit, dirty flag and per-source hashes (V-212's class).
- Disk: `<= 0.1 GiB` retained (one report, its log, no weights), against the headroom in
  [SPACE_PLAN.md](SPACE_PLAN.md).
- Declared bounds, stated before the run: the line is **translation-only**, so it can move a basin's
  centre and cannot rotate or rescale it, and a miss bounds this estimator on this line rather than the
  whole objective; the mean is a Gaussian-noise optimum for the draw variance and not necessarily the
  L1 optimum, so a flat result bounds *this* estimator; one draw, one population and `K <= 8` bound the
  scaling curve; and no registration claim follows from a flattening - a flattening would admit the
  declared next mechanism (a search under the ensemble objective), not a solved registration.
- Decision: `ensemble-flattens` makes `E[appearance | state]` the template estimator and the next card a
  budgeted search under it; `ensemble-partial` keeps the estimator alive for exactly one more declared
  mechanism (a larger `K` or an L1-optimal ensemble); `ensemble-inert` with P1 met states the ridge as
  **state-independent** appearance structure, which is a measured cause rather than a search failure;
  `ensemble-inert` with P1 unmet states that the draws do not move this landscape at all, which retires
  the ensemble estimator before any search is built on it. Registration stays unsolved, EXP-002 stays
  unstarted and no learned renderer is commissioned by this card.

### Pre-run amendment (2026-11-19, before any EXP-014 receipt exists)

- The first launch measured one drawn case (`01`, `heldout_custom_same`, `6.65` s, its line printed)
  and then exited `1` on case `02` formatting a **null-allowed** field: `barrier_ratio` is `null` when
  a case's answer sits at or below its truth, so its draw-to-draw spread is `null` too, and the
  progress print indexed it unconditionally (**V-216**). **No receipt exists from that launch** - the
  card's measurement was already computed for case `01` and discarded with the process - and its log
  is kept at `runs/exp014-r1.log`.
- The fix is the reporting path only: one `progress_line()` helper renders every card-nullable field,
  and `tests/test_exp014_receipt.py::test_the_progress_line_survives_a_case_with_no_defined_barrier`
  runs it against a case whose barrier, spread and coefficient of variation are all null. No bar,
  predictor, `K`, tolerance, candidate, draw or branch changed. The relaunch runs the same declared
  card from the fix commit.

### Result (2026-11-19) - `ensemble-inert`, explanation `draw-noise-is-a-second-order-term`

- **The aliased ridge is not draw noise.** On `heldout_handheld_1bit` the mean barrier ratio is
  **`2.2735`** at `K = 1` (reproducing EXP-010's published `2.274`) and **`2.2483`** at `K = 8`: a fall
  of `0.0253`, **`2.0%`** of the ridge's `1.2735` excess, against the declared `0.25` material bar.
  **`0/12`** aliased cases reach `1.05` in any `K` (bar `8/12`); `6` of the `11` defined cases fall and
  `5` rise; the largest single change is `5.48 -> 5.51`, upward.
- **P1 is met, thinly, and that is the mechanism.** The aliased client's mean per-case barrier range
  across the `8` draws is `0.2065` against the `0.10` floor, but the **median** range is `0.049`, and
  the mean is carried by one case at `1.289`; averaging does not lower the barrier even where the draws
  disagree. The residual at the truth varies by a **CV of `0.31%`-`2.31%`** across draws (mean
  `0.88%`), *smaller* than the solved clients' (`1.72%` / `3.46%`): the aliased client's board interior
  is a flat, opaque, deterministic skin with `7%`-alpha grain as its only stochastic element, so
  independent draws of the same state are nearly the same picture and there is nothing for `1 - 1/K` to
  remove. The ridge is state-independent appearance structure.
- **P0 exact, P2 missed, P3 met.** The `K = 1` line reproduces EXP-010's per-case values to **`0.0`**,
  the `K = 1` mean equals the single draw bit for bit (**`0.0`**), and the committed answers reproduce
  EXP-008 to `4.9e-11` cell. The solved clients' lines are monotone (`barrier 1.000`) at every `K`, so
  the estimator costs them nothing - and gains them nothing. Pooled `1.5837 -> 1.5721` over `24`
  defined cases, `13/24` at or below `1.05` at every `K`, truth the line minimum in `17` cases at every
  `K`.
- **The card's branch applies verbatim:** P1 met, P2 missed and the fall under the material bar reads
  `ensemble-inert` with `draw-noise-is-a-second-order-term`, and the decision row states the ridge as
  **state-independent** appearance structure - a measured cause, not a search failure. The ensemble
  estimator is retired before any search is built on it.
- **Cost:** `6.655` s mean per case (`7.061` p95, `7.225` max), `492` evaluations, job `318.965` s
  wall, `402,472,960` B peak commit (`384` MiB against `1.5` GiB), exit `0`,
  `runs/exp014-r2-job.json`. No latency bar on this card; cost reported, not judged.
- **What follows, named and not started:** every appearance explanation for the aliased client is now
  excluded by measurement (EXP-007 mismatch, EXP-008 roughness, EXP-009 displaced minimum, this card's
  draw noise), so what remains is the search and the `5.0` s budget it is given (EXP-012) or the
  declared coverage product. **Raising the registration bar is a threshold change and needs the
  owner's decision.** Narrative [EXP014_APPEARANCE_ENSEMBLE.md](EXP014_APPEARANCE_ENSEMBLE.md); V-216
  in [BUG_LOG.md](BUG_LOG.md).

## EXP-013 - does two-raster agreement select better quads than one raster's value?

- Population: P1's corner-visible corpus-v3 cases, on the same **32-case stride draw** EXP-003 and
  EXP-005 through EXP-012 used (`index(i) = round(i * 300 / 31)`), imported from EXP-003's builder.
  The **candidate set is fixed and published**: the quads in EXP-012's receipt for each case - the
  committed answer, the consensus answer, the five sweep landings, the consensus landing and the value
  landing, deduplicated in that declared order - so nothing is re-searched, re-descented or re-tuned
  here. The committed answers are re-read from EXP-008's receipt and re-derived per case.
- Admission: EXP-012's `search-consensus-stalls` branch names the next instrument as **information**
  rather than starts, because the sweep that fits `5.0` s cannot beat the committed answers. This card
  scores each candidate quad under **two declared rasterisations of the same capture** - the terminal
  matched objective at `0.125` cell (EXP-007/008/009's own level) and a declared **soft** raster at
  `0.75` cell, wider than one canonical cell so a one-cell aliasing pattern cannot decide the ranking -
  and applies the declared gate: **publish the fine winner only when the soft raster picks the same
  geometry within `0.25` cell**; otherwise fall back to the committed answer, which is always in the
  set. Profile only: no descent, no search, no escape ring, and no published reading is re-scored.
- Metric: the accepted answer's four corner errors in the case's effective cell - mean, p95, max,
  counts inside `0.25` and `0.10`, pooled and per client - against the same `0.25` fail bar; plus the
  **paired disagreement reading** (`how often do the rasters disagree, and which one is nearer the
  truth when they do`), each accepted answer's centre distance to truth, the accept-all and soft-only
  comparisons, the **fidelity clause** (per-case and per-client against EXP-008) and the cost block.
  Three controls run on the same budget: **accept-all** (the fine winner, no gate - it must fail the
  bar), the **same gate with a permuted template** as its soft raster (`torch.roll` by a declared third
  of the template on each axis, so geometry correspondence is broken), and the family's **blind
  constant raster** at both levels.
- Kill: **fail** (`raster-agreement-stalls`) if the accepted mean is `> 0.25` cell, or p95 `> 0.40`,
  or fewer than `29` of `32` cases are inside `0.25`; **partial** (`raster-agreement-crosses-short`) if
  mean `<= 0.25` and p95 `<= 0.40` but the pass band is missed; **pass** (`raster-agreement-recovers`)
  if mean `<= 0.10`, p95 `<= 0.25`, at least `29/32` inside `0.25`, mean latency `<= 5.0` s **and** P2
  is met - a pass the agreement did not cause is not a pass for the gate. `raster-agreement-helps`
  (mean `> 0.25` but P1 and P2 met) says the information is real and the candidate set is the limit;
  `raster-agreement-inverts` overrides the accuracy reading when the rasters disagree in at least `8`
  cases and the soft winner is nearer the truth in fewer than half of them; `raster-agreement-stalls`
  covers the rest. `control-invalid` (blind control passes the bar) and `shortcut-diverges` (fidelity
  fails) override everything.
- Pre-registered predictors, reported beside the reading and never folded into it:
  - **P0 - the candidate set cannot reach the bar.** The accepted mean will be **above `0.25`**: the
    set is coarse landings plus the committed answers, so its best member per case is bounded well
    above the bar. A pass would contradict this card's own premise and must be explained.
  - **P1 - the information exists.** The two rasters disagree on at least **`8` of `32`** cases (so the
    gate has something to decide on this draw).
  - **P2 - the direction.** Among the disagreement cases the soft raster's winner is nearer the truth
    in at least **two thirds** - the hypothesis that a raster wider than one cell suppresses the
    aliasing that attracts the fine raster (EXP-011's `9/12` post-hoc reading is the reason to expect
    it).
  - **P3 - the gate costs nothing.** The accepted mean is at most the committed answers' + `0.02` cell
    pooled, and at most `1.28` cell on the aliased client: a gate that rejects on disagreement must
    not be worse than the baseline it falls back to.
  - **P4 - accept-all fails.** The un-gated fine winner's mean is above `0.25` (the control's own
    check: if accept-all passed the bar, the gate would have nothing to improve).
  - **P5 - the baseline is faithful.** All `32` re-derived answer corner errors equal EXP-008's within
    `1e-6` cell and the per-client means equal its published ones.
- Pre-declared branches, fixed before any measurement:
  - **P2 met and the bars met** (`recovers`): two-raster agreement is the missing selection
    information; the next step is a fresh draw plus folding the gate into the registration path, with
    EXP-002 still gated behind its own DIRECTION admission.
  - **P2 met, bars missed** (`helps`): the gate works where it fires but the candidate set is the
    limit; the next instrument applies the gate to a **denser** candidate set (one descent's
    intermediate points) rather than to more starts.
  - **P2 inverted** (`inverts`): a softer raster is not a truth proxy on this client, so agreement as
    defined adds no information; the next instrument must obtain an **independent draw** (a second
    appearance hypothesis) instead of a second smoothing of the same one.
  - **P1 missed** (`stalls`): the terminal raster already prefers the committed answers over every
    published landing, so the information is not in the raster pair at all; the next instrument must
    change how candidates are generated.
  - **fidelity fails** (`shortcut-diverges`): no gate claim is published; the baseline is the finding.
- Cheapest instrument: one template render per case, `7` candidate quads per case on average, five
  scorers (fine, soft, permuted, blind at both levels) - about `35` matched-objective evaluations per
  case. A **design smoke** on three draw cases (one per client) measured `0.60` s and `35` evaluations
  per case and saw `1` of `3` cases disagree, with that disagreement going against the soft raster;
  the smoke fixed the cost statement and **nothing else** - the two softenings and the `0.25`-cell
  threshold were fixed by argument before it, and the smoke is not measurement evidence for any
  predictor.
- Cost: 32 cases, `<= 1.5 GiB` peak commit, `<= 20 min` wall, CPU only; the `5.0` s latency bar
  applies as in EXP-006 through EXP-012 and the run is declared as `runs/exp013-r1-job.json` with the
  receipt at `docs/exp013-raster-agreement.json`. The harness refuses to run unless the tree is clean
  and its HEAD equals the pre-registration commit passed as `--expect-head`, and the receipt records
  that commit, the dirty flag and the per-source hashes, so a stale or orphaned process cannot publish
  a result (V-212).
- Disk: `<= 0.1 GiB` retained (one report, its log, no weights).
- Declared bounds, stated before the run rather than after: the candidate set is **fixed and coarse**,
  so this card cannot manufacture a bar-quality answer and does not try to (P0); the **translation-only
  scope does not apply here** - the published quads carry all five family parameters, so the reading is
  not a translation reading - while EXP-011's **`1.20`-cell 1-D line proxy** for the ridge is not used
  as a selection signal in this card and stands as a bound on EXP-010/EXP-011 only; the agreement
  threshold `0.25` cell is a declared proxy for "the same geometry", and one draw, one pair of
  softenings and one threshold bound the result.

### Post-hoc clarification (2026-11-19, written after the superseded receipt and before the corrective run)

The pre-registered predictors, thresholds, bars, candidate set, rule and branch rows above are
**unchanged**. Two defects of instrumentation meant the first receipt could not be read off them, and
they are fixed here as instrumentation, not as thresholds:

- **Control pricing (V-213).** The blind and permuted controls ran the declared gate *with* the
  committed-answer fallback, so on every disagreement they published the committed answer and priced
the baseline they were supposed to be independent of. Every control now prices **the rule's own
  winner with the fallback disabled** - the fine winner, whether or not the soft raster agrees - and
  the receipt states that per control and per case. Nothing about the declared gate, the accepted
  answer, the candidate set, the bars or the predictors changes: the accepted mean, the accept-all and
  soft-only comparisons are identical to the superseded receipt by construction.
- **The missing label (V-214).** A rule with P1 met, P2 missed and P2 not inverted is *exercised and
  points neither way*; the label set had no name for it and reported `not-exercised`. This clarification
  adds the **explanation** label `raster-agreement-ambiguous` and leaves the **reading** to whichever
  pre-registered row the bars select - the card's rest row (`stalls`) when the bars are missed - so no
  branch semantics moved and no bar was reinterpreted. The corrective receipt records the clause under
  `post_hoc` with `applies`, and `predictions()["explanation_post_hoc"]` is what decides it.
- **One corrective run.** This card permits exactly one corrective run, bound to a clean tree at the
  fix commit and launched with `--expect-head`; it supersedes
  `docs/exp013-raster-agreement-r1-control-invalid.json`, which is kept **unmodified** as evidence and
  labelled superseded wherever it is cited. If the fixed control turns the reading negative or
  unsupported, that negative is the landing; no threshold is tuned to chase P2.

### Result (2026-11-19, corrected control) - `control-invalid`: the verdict of record

- **The blind control, priced on the rule's own winner with the committed-answer fallback disabled,
  reaches `0.25` cell in `4/32` cases against this card's declared cleanliness allowance of `3`, so the
  override applies and no gate claim is published.** The superseded defect is gone - the fallback's own
  publication would have counted `5/32` (V-213) - and the four remaining cases are blind *selections*:
  three are the blind raster ranking the committed answer first on `heldout_mobile_dark` (`0.003`,
  `0.005`, `0.012` cell) and one is it choosing `consensus_answer` at `0.135` cell on
  `heldout_custom_same`. Per client the control is `1.091` (`3/10`), `1.696` (`1/10`), `1.437` (`0/12`).
- **No number moved.** Accepted mean `0.502` cell against the baseline's `0.507` (p95 `1.567` against
  `1.576`, `20/32` against `19/32`; per client `0.027` / `0.049` / `1.276`), accept-all `0.530`
  (`20/32`), soft-only `0.479` (`20/32`), fidelity `4.9e-11` cell: the contract checks that every
  accepted, accept-all, soft-only and gate field is identical to the superseded receipt, so only
  control pricing changed. Permuted control: the gate agrees with the fine winner in `5/32` cases and
  publishes `0.517` (`20/32`) - indistinguishable from the real gate - while the receipt's
  winner-priced form is `0.530` and equal to accept-all by construction (**V-215**); both forms land the
  same bar count.
- **Predictors unchanged: P0, P1, P3, P4, P5 met, P2 missed** (`4/8`, exactly half, one case short of
  the `inverts` clause). The mechanism label is the post-hoc `raster-agreement-ambiguous`, recorded in
  the receipt under `post_hoc` with `applies: true`; the reading stays the card's own row.
- **Cost:** `0.718` s mean latency (`0.799` p95, `0.858` max) against `5.0` s, `35` evaluations per
  case, job `142.7` s wall, `382,353,408` B peak against the `1.5` GiB ceiling. Receipt head
  `03908c1e...`, `dirty: false`, amending pre-registration `4b777d9` (an ancestor, checked in the
  contract), every source hashed.
- **Consequence:** a constant template reaches this campaign's bar on this population by re-ranking a
  candidate set that contains the committed answer, so the instrument's `20/32` cannot be separated
  from template-plus-answer. The next instrument is a **control that excludes the committed answer**, or
  a per-client blind selection rate, over the same candidate set at the same `0.72` s per case; raising
  the allowance of `3` is a threshold change and needs the user's authority.

### Result of the superseded run (2026-11-19) - `control-invalid`: the declared override fired, no gate claim is published

This is the receipt at `docs/exp013-raster-agreement-r1-control-invalid.json`, kept **unmodified** and
**superseded** by the corrected run above; its own verdict stands as written, and its diagnostics are
reproduced by the corrective receipt exactly.

- **The blind control reaches `0.25` in `5/32` cases against the declared bar of `3`, so the card's
  override applies.** The cause is a defect in the control's definition, not in the instrument: the
  blind gate's accepted answer is the fallback (the committed answer) whenever the blind rasters
  disagree, so it priced the baseline instead of the instrument. Recomputed from the receipt's own
  quads, the blind gate's *fine winner* is `1.410` cell with `4/32` inside `0.25` - still above the
  bar, and the fallback carries it to 5. Recorded as **V-213**; the next card's control scores the
  gate's winner with the fallback disabled.
- **Diagnostics (reported beside the verdict, not as a claim).** Accepted mean **`0.502`** cell against
  the baseline's `0.507`, p95 `1.567` against `1.576`, `20/32` inside `0.25` against `19`; per client
  `0.027` / `0.049` / `1.276` (the last still `0/12` inside the bar). Accept-all `0.530` (`20/32`),
  soft-only `0.479` (`20/32`), permuted-raster control `0.517` (`20/32`) - indistinguishable from the
  real gate. Fidelity `4.9e-11` cell, per-client means exact.
- **Predictors:** **P0 met** (candidate set cannot reach the bar), **P1 met** (`8/32` disagreements,
  all on the aliased client), **P2 missed** (soft winner nearer the truth in `4/8`, exactly half, with
  the `inverts` reading one case short of firing), **P3 met**, **P4 met**, **P5 met**. The taxonomy has
  no label for "exercised but pointing neither way" and reports `not-exercised`, recorded as **V-214**.
- **The information is not in the raster pair.** The terminal raster already prefers the committed
  answer over every published landing in `27/32` cases (the gate's answer equals it in `30/32`), the
  rasters disagree only where the aliased client fails, and a template rolled by a third on each axis
  reproduces the real gate's score. The gate changes almost nothing at `0.665` s per case.
- **Cost:** `0.665` s mean latency (`0.833` max) against `5.0` s, `35` evaluations per case, job
  `118.8` s wall, `381,927,424` B peak - the cheapest instrument of the campaign, and it never bound.
  The receipt records the pre-registration head `4b777d95...`, `dirty: false`, and every source hash.
- **Consequence:** EXP-012's "add information" branch is closed by measurement at this candidate set,
  and the control that would have settled it needs redefining. The next instrument is the **same gate
  on a candidate set fine enough to be at the bar**, with its control scoring the rule's own winner -
  which requires a per-case budget that the `5.0` s ceiling has now excluded three times.

## EXP-012 - can a search pick the truth-side basin by consensus instead of by value?

- Population: P1's corner-visible corpus-v3 cases, scored on the same **32-case stride draw** EXP-003
  and EXP-005 through EXP-011 used (`index(i) = round(i * 300 / 31)`), imported from EXP-003's
  builder. The **committed answers are EXP-008's**, re-read from that receipt and re-derived per case,
  so the baseline cannot drift while the rule is judged.
- Admission: EXP-011 left the escape budget closed (`0.580` pooled from the wide ring against `0.507`
  from doing nothing, `9/12` aliased cases lowering the objective while `2/12` moved nearer the truth),
  and its card's `stalls` branch names a **multi-start or coarse global sweep over the geometry
  family**. This card runs that: EXP-006's family, loss, optimizer and search box unchanged, with
  **five declared starts** - the committed answer's own centre plus `+/-2.0` cell on each axis, at the
  answer's rotation and scales (`2.0` cell because the measured ridge is `1.20` cell wide, so the
  starts sit on both sides of it) - a coarse sweep on `((16, 24, 2.0), (8, 30, 0.6))`, and a new
  **decision rule that is not the objective value**: the landings are clustered by geometry at `0.5`
  cell, and the answer is the member of the **largest cluster** with the lowest residual, ties to the
  lower residual. The lowest-residual landing anywhere in the same sweep is kept as a paired candidate,
  priced at the same landing precision, so the card prices a difference the same sweep produced. The
  consensus landing alone is polished by `((4, 60, 0.2), (1, 45, 0.05))`; the paired comparison is
  between unpolished landings so neither rule gets a descent the other did not. The blind control is
  the same sweep, rule and polish against a constant raster at the template's mean colour.
- Metric: the consensus answer's four corner errors in the case's effective cell - mean, p95, max,
  counts inside `0.25` and `0.10`, pooled and per client - against the same `0.25` fail bar; plus the
  **paired** reading (how often the two rules differ, and which landing is nearer the truth when they
  do), each candidate's centre distance to truth, the cluster count and support, the **fidelity
  clause** (re-derived answers against EXP-008's published per-case corners and per-client means) and
  the cost block. This instrument moves all five parameters, so it is **not** translation-only; the
  `1.20`-cell 1-D line proxy that measured the ridge is not used as a selection signal here and stands
  as a bound on EXP-010/EXP-011 only.
- Kill: **fail** (`search-consensus-stalls`) if the consensus answer's mean is `> 0.25` cell, or p95
  `> 0.40`, or fewer than `29` of `32` cases are inside `0.25`; **partial**
  (`search-consensus-crosses-short`) if mean `<= 0.25` and p95 `<= 0.40` but the pass band is missed;
  **pass** (`search-consensus-recovers`) if mean `<= 0.10`, p95 `<= 0.25`, at least `29/32` inside
  `0.25`, mean latency `<= 5.0` s **and** the rule's mechanism predictor (P1) is met - a pass the rule
  did not cause is not a pass for the rule. `search-consensus-inverts` overrides the accuracy reading
  when the rules differ in at least `6` aliased cases and the consensus landing is nearer the truth in
  fewer than half of them, because then the rule demonstrably points at the popular *wrong* basin.
  `control-invalid` (blind control passes the bar) and `shortcut-diverges` (fidelity fails) override
  everything.
- Pre-registered predictors, reported beside the reading and never folded into it:
  - **P0 - the budget is not enough.** The consensus answer's pooled mean will be **above `0.25`**:
    the sweep is deliberately sized to keep the card inside the `5.0` s ceiling, and EXP-006's *full*
    search cost `5.201` s for `0.735` pooled, so a shorter one is predicted to miss the bar. A pass
    would contradict this card's own cost argument and must be explained rather than celebrated.
  - **P1 - the rule finds the truth side.** On `heldout_handheld_1bit` the two rules land in
    **different clusters in at least `6` of `12`** cases, and among those the consensus landing is
    nearer the truth in **at least two thirds**. This is the direct test of EXP-011's post-hoc
    observation: if attractive-but-wrong basins exist, the popular basin should not be the lowest one.
  - **P2 - the rule is not worse on the client that fails.** The consensus answer's aliased mean is
    `<=` the committed answers' `1.281` cell.
  - **P3 - the baseline is faithful.** All `32` re-derived answer corner errors equal EXP-008's
    published per-case numbers within `1e-6` cell and the per-client means equal its published ones.
- Pre-declared branches, fixed before any measurement:
  - **P1 met and the bars met** (`recovers`): the selection rule is the missing piece; the next step
    is a fresh draw plus folding the rule into the registration path, with EXP-002 still gated behind
    its own DIRECTION admission.
  - **P1 met, bars missed** (`stalls`, explanation `selection-rule-supported`): the rule chooses a
    better basin but the budget cannot resolve the `0.25` bar from a coarse start; the next instrument
    spends the whole per-case budget on one descent **from the chosen basin**, and this card's cost
    block is what sizes it.
  - **P1 inverted** (`inverts`): popularity is a signal for the wrong basin on this client, so basin
    volume is not a truth signal and no amount of starts will fix it; the next instrument must add
    information (an aliasing-aware agreement between two rasterisations), not starts.
  - **P1 not exercised** (`stalls`, explanation `selection-rule-not-exercised`): the coarse sweep
    converges every start onto one basin, so consensus and value agree and the rule buys nothing at
    this budget; the next instrument must change the information, since the sweep already spends its
    budget on convergence.
  - **fidelity fails** (`shortcut-diverges`): no search claim is published; the baseline is the finding.
- Cheapest instrument: one template render per case, `5` starts at `54` coarse steps each, `105`
  polish steps for the consensus landing and the same sweep plus polish for the blind control - about
  `610` residual evaluations per case, i.e. a predicted `3.5`-`4.5` s.
- Cost: 32 cases, `<= 1.5 GiB` peak commit, `<= 20 min` wall, CPU only; the `5.0` s latency bar
  applies as in EXP-006 through EXP-011 and the run is declared as `runs/exp012-r1-job.json` with the
  receipt at `docs/exp012-basin-consensus.json`.
- Disk: `<= 0.1 GiB` retained (one report, its log, no weights).
- Declared limits, stated before the run rather than after: **five starts** are a coverage bound, not
  a dense grid (`+/-2.0` cell on each axis only, no rotation or scale offsets - the descent is free in
  those); `0.5` cell is a **proxy** for "the same basin", so two distinct fine minima closer than that
  count as one; a coarse-start sweep can **lose a narrow fine basin it cannot climb back into**, which
  is why the committed answer is reported as the baseline and not as a candidate; and one draw, one
  rule and one budget - a miss bounds this rule at this cost, not the space of selection rules.

### Result (2026-11-19) - `search-consensus-stalls`, explanation `selection-rule-not-exercised`

- **The budgeted sweep is worse than doing nothing, on every client.** Consensus answer pooled
  **`0.625`** cell against the `0.25` bar and against the committed answers' `0.507`, p95 **`2.248`**
  (bar `0.40`), **`19/32`** inside `0.25` (required `29`), `9/32` inside `0.10`, max `2.625`. Per
  client: mobile `0.027` -> **`0.110`**, custom `0.060` -> **`0.139`**, aliased `1.281` -> **`1.460`**
  (p95 `2.500`, `0/12` inside). Blind control clean (`0/32`, `3.872` cells); baseline faithful
  (`4.9e-11` cell, per-client means exact).
- **P0 met as written** - the card predicted before the run that a sweep sized to `5.0` s misses the
  bar, because EXP-006's full search costs `5.201` s for `0.735` pooled. **P1 missed** - the rules
  disagreed in `5/12` aliased cases against the predicted `6`, and the consensus landing was nearer
  the truth in only `1/5` of those, so neither `supported` nor the `inverts` reading fires. **P2
  missed** (`1.460` against `1.281`). **P3 met.**
- **The rule does refuse the lowest objective, and it is not enough.** At equal precision (both
  unpolished landings) consensus scores `0.929` against the value rule's `1.135` pooled and picks a
  *higher* residual on average (`0.0766` against `0.0737`) while landing nearer - the behaviour
  EXP-011's post-hoc observation asked for - but it wins in `10/32` cases and goes `1/5` on the
  aliased client, where the popular basin is not reliably the truth side.
- **The declared branch applies verbatim** (`selection-rule-not-exercised`): the sweep already spends
  `2.3` s converging, clusters are small (support mean `2.625` of `5`, `3.28` clusters per case), and
  more starts would buy a better estimate of basins that are the wrong basin on the failing client -
  so the next instrument must add **information**, not starts.
- **Cost:** mean latency `4.716` s (`4.672` median, `4.921` p95, `7.221` max) against `5.0` s, `762`
  evaluations per case, job `258.9` s wall, `448,593,920` B peak. The mean holds; the per-case maximum
  does not, and is reported rather than averaged away. Job `runs/exp012-r1-job.json`, receipt
  [exp012-basin-consensus.json](exp012-basin-consensus.json); narrative
  [EXP012_BASIN_CONSENSUS.md](EXP012_BASIN_CONSENSUS.md); V-212 closed in [BUG_LOG.md](BUG_LOG.md).
- **Consequence:** the search-side branch both escape cards named is closed at this budget - the
  coarse stage that finds basins is what leaves the narrow fine one, and the fine stage that would
  restore it costs more than the whole card. The next admissible instrument is profile-only over the
  candidate quads this receipt publishes: an **agreement test between two rasterisations of the same
  capture** used as an acceptance rule, about `2` s per case, no new search.

## EXP-011 - can a stronger escape cross the ridge EXP-010 measured?

- Population: P1's 326 corner-visible cases, scored on the same **32-case stride draw** EXP-003,
  EXP-005 through EXP-010 used (`index(i) = round(i * 300 / 31)`), imported from EXP-003's builder.
  The **answers are EXP-008's committed ones**, re-read from that receipt - no search, no render draw
  beyond the template, no new objective and no learned head.
- Admission: EXP-010's readings with one declared change - the escape ring is **eight directions at
  `2.0` and `2.5` cell** (its `0.75`/`1.5` ring is retired for this card only, and `basin_escape.py`
  keeps its own defaults unchanged) inside a `3.5`-cell box, the same halving descent ladder
  `0.5 -> 0.25 -> 0.125 -> 0.0625` with two sweeps per step, the same `41`-point answer-to-truth line
  for the crest and barrier, the same blind-template control, and the same terminal objective used as
  an instrument only. Why this budget: EXP-010 measured a barrier ratio of `2.274` and a boundary
  separation of `1.20` cell on the aliased client, and its escape travelled `0.199` cell of a
  `1.254`-cell gap, so the card's declared branch is a ring whose radius straddles that gap.
- Metric: every escaped point priced in the campaign's own unit - four corner errors in the case's
  effective cell - with mean, p95, max, counts inside `0.25` and inside `0.10`, pooled and per
  client, against the same `0.25` fail bar; plus the escape travel, `crossed_crest` (the escaped
  point is nearer the truth than the ridge crest measured on the same line - the declared reading
  for "reached the far side"), the barrier ratio and the boundary separation. The **fidelity
  clause** is kept from EXP-010: the committed answers are re-derived from the receipt and compared
  with EXP-008's published per-case corner errors and per-client means, so the shortcut is proven to
  still reproduce the search-run picture rather than diverging from it.
- Kill: **fail** (`basin-escape2-stalls`) if the escaped mean is `> 0.25` cell, or p95 `> 0.40`, or
  fewer than `29` of `32` escaped cases are inside `0.25`; **partial** (`basin-escape2-crosses-short`)
  if mean `<= 0.25` and p95 `<= 0.40` but the pass band is missed; **pass**
  (`basin-escape2-recovers`) if mean `<= 0.10`, p95 `<= 0.25`, at least `29/32` inside `0.25`, the
  blind control holds (at most `3/32` inside `0.25`) and the mean latency is `<= 5.0` s. Two clauses
  override every reading: `control-invalid` if the blind control passes the bar, and
  `shortcut-diverges` if the fidelity clause fails. `basin-escape2-overshoots` overrides the accuracy
  reading when the wide ring makes the client **worse than its committed answers** (aliased escaped
  mean `>=` the committed mean) **and** helps fewer than `6` of its `12` cases - a wide ring that
  moves away from truth must not be read as progress by inertia.
- Pre-registered predictors, reported beside the reading and never folded into it:
  - **P1 - the wider escape reaches the bar.** On `heldout_handheld_1bit` at least **`8` of `12`**
    cases escape to `<= 0.25` cell with a strictly lower objective than the committed answer's.
  - **P2 - the escape passes the crest.** On the same client at least **`8` of `12`** escaped points
    are nearer the truth than that case's measured crest. This is the mechanism claim, separate from
    the accuracy claim: a ring can improve the corner error without crossing the ridge.
  - **P3 - the shortcut stays faithful.** All `32` re-derived answer corner errors equal EXP-008's
    published per-case numbers within `1e-6` cell, and the per-client means equal its published ones.
  A met predictor never makes the card pass: the verdict is the escaped corner error against the bars.
- Pre-declared branches, fixed before any measurement:
  - **crosses and lands inside the bar** (`recovers`): ridge crossing is a cheap fix; the next step is
    a fresh draw plus folding the escape into the registration path, with EXP-002 still gated behind
    its own DIRECTION admission.
  - **crosses short** (`crosses-short`): the ridge is crossable but this budget is not enough; the
    next instrument is an adaptive or two-sided ring over the same answers, still profile-only.
  - **overshoots** (`overshoots`): the wide ring is captured by the wrong basin and the answer gets
    worse; the next instrument is a narrower ring with an acceptance test, never a wider one.
  - **stalls again** (`stalls`): ridge crossing is not a cheap escape-side fix, so the next instrument
    must change the search itself (a multi-start or a coarse global sweep over the geometry family)
    rather than the escape budget. Registration stays unsolved and EXP-002 stays unstarted.
  - **fidelity fails** (`shortcut-diverges`): no basin, crest or escape claim is published; the
    shortcut itself is the finding.
- Cheapest instrument: one template render per case, no search, `41` line points plus `16` wide-ring
  seeds plus at most `32` descent points, plus the same budget for the blind control - about `139`
  terminal-objective evaluations per case, i.e. about EXP-010's `1.95` s.
- Cost: 32 cases, `<= 1.5 GiB` peak commit, `<= 20 min` wall, CPU only; the `5.0` s latency bar
  applies as in EXP-006 through EXP-010 and the run is declared as
  `runs/exp011-r1-job.json` with the receipt at `docs/exp011-stronger-escape.json`.
- Disk: `<= 0.1 GiB` retained (one report, its log, no weights).
- Declared limits, stated before the run rather than after: the reading is **translation-only**
  (rotation and scale held at the answer's own values), the boundary separation is a **1-D line
  proxy** for a ridge, and this is **one draw and one escape family** - so a miss bounds this budget
  and this ring, not the space of escapes.

### Pre-run amendment (2026-11-18, before any EXP-011 receipt existed)

- The first launch (`runs/exp011-r1-job.json`) completed all `32` cases in `163.7` s and then died
  writing the receipt: `KeyError: 'crossed_cases'`, because the per-client block published the crest
  count as `crossed` while `predictions` read `crossed_cases`. **No receipt exists from it**, so this
  card's receipt is a fresh run - and the re-run is compared case by case against the first launch's
  log lines (answer, escaped, control, crest, fidelity deviation) to prove the fix changed no
  measurement.
- The fix is the key itself plus the contract that would have caught it:
  `tests/test_stronger_escape.py::test_the_summary_block_carries_every_key_the_predictors_read`
  runs the harness's own summary through `predictions` and `verdict` (V-210 in `docs/BUG_LOG.md`). No
  bar, predictor, ring, seed or committed answer changed.

### Result (2026-11-18) - `basin-escape2-stalls`, explanation `ridge-not-crossed`

- **The wider ring does not cross the ridge and makes every client worse.** Pooled escaped mean
  **`0.580`** cell against the `0.25` bar (committed answers `0.507`), p95 **`1.590`** (bar `0.40`),
  **`20/32`** cases inside `0.25` (required `29`), `1/32` inside `0.10` where EXP-010's narrow ring had
  `18/32`, max `1.789`. Per client: mobile `0.027` -> **`0.125`**, custom `0.060` -> **`0.142`**,
  aliased `1.281` -> **`1.325`** (`0/12` inside `0.25`). The blind control is clean (`0/32`,
  `2.309` cells) and the fidelity clause holds (`4.9e-11` max deviation, per-client means exact), so
  neither the control nor the shortcut explains it.
- **Both basin predictors miss.** P1 `0/12` aliased cases at the bar with a lower objective against a
  predicted `8/12`; P2 `1/12` escaped points nearer the truth than their crest against `8/12`. P3 is
  met. The mechanism fails with the accuracy claim, so the card is a clean miss rather than a
  partial.
- **The declared `stalls` branch applies as written:** ridge crossing is not a cheap escape-side fix,
  so the next instrument must change the **search** (multi-start or a coarse global sweep over the
  five-parameter family) rather than the escape budget. Registration stays unsolved, EXP-002 stays
  unstarted and no learned renderer is commissioned.
- **The overshoot rule did not fire, and nothing was re-scored.** The rule needed the aliased mean to
  rise *and* fewer than `6/12` cases to improve; the mean rose but `9/12` cases lowered the objective,
  so the reading fell through to the accuracy bars. The receipt still shows the shape the rule was
  written for: the objective fell in `9/12` aliased cases while only `2/12` moved nearer the truth
  and the mean distance to truth *rose* (`1.254` -> `1.290`) - a post-hoc description, outside the
  verdict.
- **Cost never bound and is cheaper than EXP-010:** latency mean `1.775` s (`2.178` max) against
  `5.0` s, `126.6` evaluations per case, job `164.7` s wall, `377,729,024` B peak commit. Job
  `runs/exp011-r2-job.json`, receipt [exp011-stronger-escape.json](exp011-stronger-escape.json);
  narrative [EXP011_STRONGER_ESCAPE.md](EXP011_STRONGER_ESCAPE.md); V-210 closed in
  [BUG_LOG.md](BUG_LOG.md).
- **Consequence for the campaign:** the escape budget is now measured at both ends - `0.183` pooled
  and `5/12` aliased cases at the bar for EXP-010's narrow ring, `0.580` and `0/12` for this one - so
  the campaign keeps EXP-010's ring as the escape of record and the next admission is search-side.

## EXP-010 - does a modest escape from the committed answer reach the truth's basin?

- Population: P1's 326 corner-visible cases, scored on the same **32-case stride draw** EXP-003,
EXP-005, EXP-006, EXP-007, EXP-008 and EXP-009 used (`index(i) = round(i * 300 / 31)`), imported
from EXP-003's builder so case identity cannot drift. The **answers are EXP-008's committed ones**,
rebuilt from that receipt's per-case parameters - no search of any kind is run here.
- Admission: the terminal objective of EXP-007/EXP-008/EXP-009 (`0.125` cell softening, per-channel
gain and bias fitted at every point) evaluated as an **instrument only**, on three declared
readings per case:
  - a **line reading** of `41` evenly spaced translations from the committed answer to the truth,
    publishing the crest's distance from the answer, the barrier height
    `(r(crest) - r(truth)) / (r(answer) - r(truth))` (`null` with `gap_positive: false` when the
    answer is not above the truth), and `boundary_separation_cells = 2 x crest distance` as the 1-D
    proxy for how far apart the two basins' edges are;
  - an **escape reading**: a declared ring of eight directions at `0.75` and `1.5` cell around the
    answer, the best seed, then a bounded coordinate descent in translation on the ladder
    `0.5 -> 0.25 -> 0.125 -> 0.0625` cell, two sweeps per step, inside a `2.5`-cell box - one escaped
    point per case;
  - a **blind control**: the same escape budget from the same answer against a constant raster at
    the template's mean colour, so an escape that only follows appearance signal is distinguishable
    from one that moves on nothing.
  Every reading holds **rotation and scale at the answer's own values**: this is a translation-only
  instrument, it can move a basin's centre and cannot rotate or rescale it, and the card says so
  before the run rather than letting the summary overreach afterwards.
- Metric: every escaped point is priced in the campaign's own unit - the four corner errors in the
  case's effective cell - and summarised exactly as EXP-005 through EXP-009 were: mean, p95, max,
  counts inside `0.25` and inside `0.10`, pooled and **per client**, against the same `0.25` fail bar.
  The committed answers' corner errors are re-derived from the receipt's parameters and compared with
  EXP-008's published per-case numbers, which is the **fidelity** reading: the profile-only shortcut
  is only a shortcut if it reproduces the search-run picture. Cost is reported separately - latency
  mean/median/p95/max against the `5.0` s bar, peak commit against the `1.5` GiB ceiling.
- Kill: **fail** (`basin-escape-stalls`) if the escaped mean is `> 0.25` cell, or p95 `> 0.40`, or
  fewer than `29` of `32` escaped cases are inside `0.25`; **partial** (`basin-escape-moves`) if mean
  `<= 0.25` and p95 `<= 0.40` but the pass band is missed; **pass** (`basin-escape-recovers`) if mean
  `<= 0.10`, p95 `<= 0.25`, at least `29/32` inside `0.25`, the blind control holds (at most `3/32`
  inside `0.25`) and the mean latency is `<= 5.0` s. `control-invalid` overrides all of it if the
  blind control passes the bar. The baseline is the committed answers themselves, priced on the same
  rows, so no reading is satisfied by doing nothing.
- Pre-registered predictors, reported beside the reading and never folded into it:
  - **P1 - the escape reaches the bar.** On `heldout_handheld_1bit`, at least **`8` of `12`** cases
    escape to a corner error `<= 0.25` cell **and** a strictly lower objective value than the answer's.
    This is the claim that the answer's basin is not the only reachable one.
  - **P2 - a real ridge separates the two basins.** On the same client, at least **`8` of `12`** cases
    have `barrier_ratio > 1.05` at the declared line resolution, i.e. the objective rises at least
    `5%` of the answer's own excess above the truth before it can descend to it. Together with
    EXP-009's local minima this says the descent is captured, not merely slow.
  - **P3 - the shortcut is faithful.** All **`32`** re-derived answer corner errors equal EXP-008's
    published per-case numbers within `1e-6` cell. If this fails the plan reads
    `shortcut-diverges`, no basin claim is published, and the reading is the divergence itself.
  A met predictor never makes the card pass: the verdict is the escaped corner error against the
  bars.
- Cheapest instrument: one template render per case, no search, `41` line points plus `17` escape
  seeds plus at most `32` descent points plus the same budget for the blind control - roughly `250`
  terminal-objective evaluations per case, about a third of EXP-009's cost per case because the
  `9.7` s search is not re-run.
- Cost: 32 cases, `<= 1.5 GiB` peak commit, `<= 20 min` wall, CPU only. **Declared expectation: this
  instrument costs materially less per case than EXP-009's** (`12.988` s mean, `9.662` s of it
  search); if it does not, that is reported as measured and the shortcut is not called cheaper.
- Disk: `<= 0.1 GiB` retained (one report, its log, no weights).
- Decision: `basin-escape-recovers` makes basin selection the measured cause **and** gives
  registration a cheap path - re-profile the committed answers and escape, then re-check on a fresh
  draw before EXP-002 is reconsidered; `basin-escape-moves` says the escape moves toward the truth
  but this escape family cannot close the bar, so the next instrument is a stronger escape (more
  seeds or a second descent ladder) rather than a new objective; `basin-escape-stalls` with P2 met
  says the ridge is real and this family cannot cross it, and with P2 unmet says the answer is not
  separated from the truth by a ridge at all, so "basin selection" is the wrong name for what
  remains. Every branch reports the fidelity clause first: if P3 fails, none of the basin language is
  published.

### Result (2026-11-18)

**`basin-escape-stalls`, explanation `ridge-blocked`.** The shortcut is faithful and the ridge is
real; the declared escape crosses part of the gap but not the bar.

- **Bars: mean met, p95 missed, count missed, control met, latency met.** Escaped mean **`0.183`**
  cell (bar `< 0.25`, against the committed answers' `0.507`), p95 **`0.697`** against `0.40`,
  **`25/32`** inside `0.25` against the required `29` (`18/32` inside `0.10`), max `1.534`. Blind
  control clean (`0/32`, `1.922` cells mean). Per client escaped: `mobile_dark` `0.025` (`10/10`),
  `custom_same` `0.055` (`10/10`, p95 `0.199`), `handheld_1bit` **`0.421`** (`5/12` inside, against
  the committed answers' `1.281` / `0/12`).
- **P3 met: the profile-only shortcut reproduces EXP-008 to `4.9e-11` cell** on all `32` cases, with
  the same per-client means (`1.281` / `0.060` / `0.027`) - the shortcut reads the search-run
  picture, it does not diverge from it.
- **P2 met: the ridge is real.** `11/12` aliased cases have a barrier ratio above `1.05` (mean
  **`2.274`**), mean boundary separation **`1.20`** cell, `0.875` interior minima per pooled line;
  on the solved clients the barrier is undefined where the answer already sits on the truth
  (`4/10` and `9/10` defined, all `1.000`).
- **P1 missed: `5/12` aliased cases escape to `<= 0.25` cell with a lower objective, against the
  pre-registered `8/12`.** What the escape does do is uniform: `12/12` aliased answers lower the
  objective and `12/12` move nearer the truth, the client's mean falling `1.281` -> **`0.421`**
  (`3.0x`) and its p95 `1.633` -> `1.301`, at `0.199` cell of travel from `1.254`.
- **Cost, separately, and it does not bind:** latency mean `1.951` s (`1.961` median, `2.159` p95,
  `2.248` max) against `5.0` s, `124.4` evaluations per case, job `182.0` s wall, peak commit
  `378,036,224` B (`360` MiB against `1.5` GiB) - **`6.7x` cheaper per case than EXP-009** and
  cheaper than EXP-006's `5.201` s, because no search is re-run.
- **The card's branch applies verbatim:** `basin-escape-stalls` with P2 met - the ridge is real and
  this escape family cannot cross it - so the next instrument is a **stronger escape** (more seeds, a
  wider box or a second ladder) over the same committed answers, not a new objective, renderer or
  learned registration head. EXP-002 stays unstarted and registration stays unsolved.
- **Next instrument (declared, not started):** the same profile-only reading with an escape budget
  sized from this receipt - the crest sits at half the `1.25`-cell gap, so a ring at `2.0`-`2.5`
  cell plus the same halving ladder keeps the seed count and therefore costs about this run's
  `1.95` s per case, and it would test whether the ridge's far side is reachable at all. No bar is
  re-scored.

### Pre-run amendment 2 (2026-11-18, the second launch, before any case was measured)

- The relaunch failed the same way one step later: `offset_cells` was handed the truth's *centre*
  where it takes a *quad* (`RuntimeError: shape '[4, 2]' is invalid for input of size 2`) after
  `105.5` s of population build. Again **no case was measured and no receipt was written**. The
  harness now reads both offsets through one helper, `basin_escape.offset_of(point_px, quad_px)`,
  whose signature makes the point/quad distinction explicit, and
  `tests/test_basin_escape.py::OffsetOfTests` pins its two contracts (V-209 in `docs/BUG_LOG.md`).
  No bar, predictor, grid or seed changed. Both failed launches are evidence that a pre-run smoke on
  a drawn case was the cheaper discipline here, and that is recorded rather than excused.

### Pre-run amendment 1 (2026-11-18, the first launch, before any case was measured)

- The first launch of the declared run failed at the harness's first per-case import
  (`ImportError: cannot import name 'offset_px' from 'tetris_vision.basin_escape'`) after `104.6` s,
  almost all of it the population build: **no case was measured and no receipt was written**. The
  name lives in `tetris_vision.objective_profile`; the harness's per-case imports are now at module
  scope so this class of defect fails at load time, and
  `tests/test_basin_escape.py::HarnessImportTests` loads the harness and asserts every name it uses
  (V-208 in `docs/BUG_LOG.md`). No bar, predictor, grid or seed changed, and the run was relaunched
  under the same card, draw and answers.

## EXP-009 - is the terminal objective's minimum displaced from the truth?

- Population: P1's 326 corner-visible cases, scored on the same **32-case stride draw** EXP-003,
EXP-005, EXP-006, EXP-007 and EXP-008 used (`index(i) = round(i * 300 / 31)`), imported from
EXP-003's builder so case identity cannot drift. Every corner error is in the case's
`appearance.effective_cell`.
- Admission: EXP-008's continuation search unchanged (same five-parameter family, nine declared
seeds, sieve, `16 -> 8 -> 4 -> 1` pyramid, box, template rule, start and `1.0/0.5/0.25/0.125`-cell
schedule), so this experiment's answers come from the same instrument that produced the pattern it
is asked about, plus two declared **sub-cell profiles of the terminal objective** - the matched
loss at the finest level's sigma, `0.125` cell, gain and bias fitted at every point:
  - around the **truth**, `13x13` offsets on `+/-1.5` cell at `0.25`-cell spacing (`169`
    evaluations), refined by four ternary steps on each axis (`0.5` cell -> `0.031` cell);
  - around the **found answer**, `9x9` offsets on `+/-0.5` cell at `0.125`-cell spacing (`81`
    evaluations), refined the same way.
  Offsets are in the centre's own lattice units and applied along its own `u`/`v` axes, while
  rotation and scale are held at the centre's values. This is therefore a **translation-only**
  profile: it can say whether the objective prefers the same *place*, and it cannot attribute an
  answer's error to rotation or scale. That limit is stated here, before the run, not discovered
  afterwards - and the card's Conclusion says what such a reading can and cannot settle.
- Metric: the same four corner errors and the same statistics as EXP-005 through EXP-008 - mean,
p95, max, counts inside `0.25` and inside `0.10`, the same statistics at the declared `2.5`-cell
start, and the **per-client split** - plus, per case, the answer's offset from the truth in cells
`(du, dv)`; the truth profile's minimiser offset and its dip `r(truth) - r(min)` as a fraction of
that case's matched start-to-truth gap; the answer profile's dip; the cosine between the two
offsets and their magnitude ratio; and, per profile, whether its minimiser landed on the declared
extent (`profile_edge`, a lower bound rather than a measurement). Cost is reported separately -
latency mean/median/p95/max against the `5.0` s bar, and the job's peak commit against the `1.5`
GiB ceiling - and never folded into the accuracy reading. The geometry-blind control is the same
continuation search against a constant raster at the template's mean colour; it must leave at
least `29/32` cases farther than `0.25`, otherwise the card reads `control-invalid`.
- Kill: **fail** (`objective-profile-stalls`) if the final mean is `> 0.25` cell, or p95 `> 0.40`,
or fewer than `29` of `32` inside `0.25`; **partial** (`objective-profile-partial`) if mean
`<= 0.25` and p95 `<= 0.40` but the pass band is missed - including the case where accuracy is met
and only the `5.0` s ceiling is not; **pass** (`objective-profile-recovers`) if mean `<= 0.10`,
p95 `<= 0.25`, at least `29/32` inside `0.25`, the control holds and the mean latency is `<= 5.0` s.
The declared start is `2.5` cells, so no reading is satisfied by doing nothing.
- Pre-registered predictors, reported beside the reading and never folded into it. The pattern to
be explained is EXP-008's: every case ended at a worse objective value than the truth's (`1-bit`
`5.13x`, mobile `2.51x`, custom-skin `1.25x`) and the `1-bit` answers were a consistent
`1.03`-`1.36`-cell displacement.
  - **P1 - the objective's minimum is displaced from truth, in the answers' direction and amount.**
    On `heldout_handheld_1bit`, at least **`8` of `12`** cases satisfy all three: the truth
    profile's minimiser is at least **`0.5` cell** from truth; `cosine(answer offset, profile
    offset) >= 0.5`; and `|answer offset| / |profile offset|` within **`[0.5, 2.0]`**. A profile
    whose minimiser sits on its declared extent counts for the first condition as a lower bound
    and is reported as such.
  - **P2 - the answers already sit at a local minimum of the terminal objective.** On the same
    client, at least **`10` of `12`** answer profiles have a dip below **`0.05`** of the case's
    matched start-to-truth gap, i.e. no cheap improvement is available by moving the answer.
  Each is a boolean; `explanation` is decided from them as `objective-displaced` (P1 met, whatever
  P2 says), `descent-lost` (P1 unmet, P2 met) or `explanation-inconclusive` (neither). A met
  predictor never makes the card pass: the verdict is the corner error against the bars.
- Cheapest instrument: one template render per case, EXP-008's `1,140`-warp search for the answers,
the same search against the geometry-blind template, `250` declared profile evaluations plus their
refinements - no training, no learned renderer, no second render draw and no per-client fitting.
- Cost: 32 cases, `<= 1.5 GiB` peak commit, `<= 20 min` wall, CPU only. **Declared expectation:
this instrument costs more than EXP-006's per case** (EXP-008 measured `3.460` s; the profiles add
`250` warps), so cost is reported separately and a **cheaper comparison is the declared next step
whenever the accuracy band is missed for cost reasons** - no bar is re-scored, before or after.
- Disk: `<= 0.1 GiB` retained (one report, its log, no weights).
- Decision: `objective-profile-recovers` would make the terminal objective usable for registration
and unblock EXP-002 subject to DIRECTION's three-seed paired block; `objective-profile-stalls`
with P1 met states the **objective as the wall** - no search of this loss can pass where its own
minimum is not the truth - and the next admissible work is to change the objective rather than the
optimiser; `objective-profile-stalls` with P1 unmet and P2 met says the loss is sound and the
answers are local minima of it, i.e. the descent is lost between basins and the next instrument is
a search-side one; `explanation-inconclusive` says the profile does not explain the pattern, and
that reading is published as such rather than replaced by a new hypothesis after the fact.

### Pre-run amendment (2026-11-18, before the declared EXP-009 run)

Disclosed before any drawn case was measured:

- The pre-run smoke ran population index `1`, `development-30261026-v2-heldout_mobile_dark` - a case
  outside the 32-case draw, exactly as EXP-008's smoke did - through the full harness: `139.1` s
  wall, peak commit `460,816,384` B, `passed`, exit `0`. Its readings are scratch evidence
  (`runs/exp009-smoke.json`), never a receipt.
- Two harness defects were fixed between the card's commit and this one, with no bar, predictor,
  grid, tolerance or client changed: `predictions()` raised `KeyError` when a summary lacked a
  declared client and now raises `ValueError` naming it (V-207 in `docs/BUG_LOG.md`), and each case
  now records its search, truth-profile, answer-profile and control latencies separately so the
  card's cost line can be read per phase instead of as one number.
- The smoke's timings are disclosed here because they are the only cost evidence available before
  the declared run: search `12.378` s, truth profile `2.392` s, answer profile `1.197` s, control
  `9.586` s on that one case. That search is slower than EXP-008's `3.46` s mean, so if the
  declared run's mean latency exceeds `5.0` s the card reads `partial` with `cost_bound: true` and
  cost is reported beside the accuracy, not instead of it. Nothing here changes the bars.
- Dip fractions are undefined on a case whose matched truth residual is not better than its start
  residual. Such a case publishes `null` with `matched_gap_positive: false`, counts as **not**
  satisfying P2 (the predictor claims an improvement is unavailable, and here the objective's own
  gap is the unsettled thing), and is excluded from the dip-fraction means with its count published
  as `dip_fraction_undefined_cases` - the same rule EXP-008 used for an undefined barrier.

### Result (2026-11-18)

**`objective-profile-stalls`, explanation `descent-lost`.** Mean **`0.507`** cell against the `0.25`
fail bar, p95 **`1.576`** against `0.40`, **`19/32`** cases inside `0.25` against the required `29`
(`17/32` inside `0.10`), max `1.709`; `32/32` improve on the `2.508` start, truth in the family
`32/32`, no box bindings, gains `0.987`-`0.990`, geometry-blind control clean (`0/32`, `5.244`
cells). Per client: `mobile_dark` `0.027` (`10/10`), `custom_same` `0.060` (`9/10`, p95 `0.200`),
`handheld_1bit` **`1.281`** (`0/12`, against EXP-006's `1.750`, EXP-007's `1.974` and EXP-008's
`1.281`).

- **Bars: mean missed, p95 missed, count missed, control met, latency missed.** Cost is published
  separately: mean `12.988` s (`13.377` median, `14.508` p95, `16.610` max) against the `5.0` s bar,
  phases search `9.662` / control `9.624` / truth profile `2.175` / answer profile `1.143` s, job
  `844.9` s wall, peak commit `466,825,216` B (`445` MiB against `1.5` GiB), `cost_bound: false`
  because the accuracy band is missed rather than the clock. The search's own `9.662` s is `2.8x`
  EXP-008's `3.460` s on identical code and the same `1,140` warps, so part of the clock is the host.
- **P1 missed, in its strongest form (`0/12` against `8/12`):** the truth profile's minimiser is
  exactly `(0, 0)` and its dip exactly `0.0` in **`32/32`** cases, so the terminal objective's minimum
  **is** the truth and the answers' `1.09`-`1.34`-cell displacement is not mirrored by the loss. The
  objective-as-the-wall branch is refuted by this card's own instrument.
- **P2 met (`12/12` against `10/12`):** every aliased answer is a local minimum of that same
  objective - answer-profile dip below `0.05` of the start-to-truth gap in `12/12` (pooled `32/32`,
  mean fraction `0.0062`, largest case `0.0423`).
- **The decision branch the card named in advance applies verbatim:** accuracy missed, P1 missed, P2
  met - the loss is sound and the descent stops at minima of it, so the next instrument is
  search-side, not objective-side. No bar, predictor, grid, tolerance or client was changed after the
  run, and no case was re-drawn.
- **Next instrument (declared, not started):** a **basin-escape reading over the answers already
  committed** in EXP-008's receipt - a declared multi-start or coarse-grid probe around each answer's
  basin, profiling only, `3.3` s per case instead of `13.0` s, with no search re-run and no new render
  draw. That is the cheaper comparison this result names as the next step; no bar is re-scored.

## EXP-004 - TENT-style adaptation on the 166 captures (deferred)

- Population: the 166 unlabelled captures for adaptation; P1 for the before/after negative-transfer check. No real accuracy is claimed because no real labels exist.
- Admission: a checkpoint that already passes EXP-002; adaptation limited to affine modulation and batch statistics for 100 steps; no real labels and no pseudo-label threshold added to the read path.
- Kill: held-out synthetic exact-board rate falls by **> 0.02**, or the pre-registered consistency metric improves by **< 0.02**, or calibration ECE worsens by **> 0.02**.
- Cheapest instrument: P1 before/after plus the consistency residual on the 166 captures; this cannot certify real accuracy, only negative transfer and consistency.
- Cost: <= 30 min, <= 4 GiB peak.
- Disk: <= 0.3 GiB retained.
- Decision: only runs after EXP-002 passes; kill means the transfer layer is abandoned, not retuned.

## EXP-015 - corpus v4 admission gate: the admitted population

*Entered 2026-11-20 before any EXP-015 receipt exists, under the D1 approval in
[OWNER_DECISIONS.md](OWNER_DECISIONS.md) section 2, which states this card's text is entered here
on a yes and launched from the commit that enters it. One card, one corpus question; no model, no
training.*

- Population: the admitted v4 population, `space="v4b"`. Training owns `6,912` groups x `3` views = **`20,736`** cases under `holdout-v1`'s `75 / 18.75 / 6.25` board-block proportions extended to a `9,216`-group space (`src/tetris_vision/holdout_v4.py`); development owns `1,728` groups and audit `576`. Twenty training-drawable configurations spanning `14` distinct appearance-family names, the declared continuous appearance set (gamma, contrast, palette jitter, blur, noise, capture side, crop fraction) crossed with the group/view space, and one admitted development client (`console_tiny_v4`) wholly outside the training cell band. The gate sample is `192` groups x `3` views x `3` splits = **`1,728`** cases (`runs/corpus-v4b-audit-r1.json`). Case and configuration counts are arithmetic over the committed pools, never model scores; the audit streams its sample and does not render all `27,648` cases.
- Admission: (1) **additive** - a new sampler space and a new client pool; `sample_case_v3`, `holdout.py`, `TRAIN_CLIENTS_V4` and the v3 split mapping are untouched, so every committed v3 case, the v3 drift pin and every committed v4 baseline case keep their pixels; (2) **continuous axes** - gamma, contrast, palette jitter, blur, noise, capture side and crop fraction drawn from declared ranges, with at least one emitting `>= 8` distinct values in the gate sample; (3) **configurations and the resolution band** - `>= 20` training-drawable configurations and at least one admitted development client whose band is wholly outside the training band. `scripts/v4_declaration.py` measures (1)-(3) arithmetically with no render and no model; its reading is the committed `docs/corpus-v4b-declaration.json` and it runs *before* this gate, not after it.
- Metric: the audit's own `verdict` and `defects`; `cases`, `groups`, `splits`; `population.training_cases`, `population.training_configs`, `population.training_families`, `population.development_bands`, `population.resolution`; every continuous axis with its distinct-value count and range; the holdout leakage result; the declared cell band of every admitted development client; and `accepted_cases`, which falls wherever a crop removed a declared panel.
- Kill: `corpus-v4-refused` if **any** of: the verdict is not `corpus-valid`; `defects` is non-empty; training cases `< 20,000`; training-drawable configurations `< 20`; no continuous axis emits `>= 8` distinct values; holdout leakage is non-empty; or no admitted development client has a cell band wholly outside `[10, 32]` px. A refusal names the failed condition and publishes no corpus.
- Cheapest instrument: `scripts/v4_declaration.py` - the admission arithmetic over committed pools and geometry, seconds, no render. Where the card's conditions are arithmetic, they are read there first; this gate adds only the rendered contracts (world validity, label integrity at the drawn inks, component and effect coverage).
- Cost: `1,728` cases at the measured v4 rate of `0.305` s/case (`526.687` s for `1,728` cases, `runs/corpus-v4-audit-r19-job.json`) is about `530` s, plus a `527` s v4-baseline control gate on its own receipt and a `49` s v3 control. Declared `1,800` s wall, `2,048` MiB commit, `1,728` work items, one thread. **Amended at entry:** [OWNER_DECISIONS.md](OWNER_DECISIONS.md) section 2.5 priced this gate at the v3 rate (`0.0571` s/case, `98.6` s); the v4 renderer costs `5.3x` that per case, so the figure above replaces it. No images are materialised.
- Disk: `< 0.1` GiB retained (report, summary, receipt, logs; no images, no weights), against the headroom in [SPACE_PLAN.md](SPACE_PLAN.md) section 3.
- Control: the v4 baseline gate (`--space v4`, same head) must still report `corpus-valid` with `0` defects on its own receipt, and `tests/test_corpus_drift.py` must still verify the v3 pin and its `72`-case probe. A v4b run that cannot reproduce the baseline is `control-diverges` and publishes no verdict.
- Decision: pass = PLAN Step 1's exit is measured and Step 2 may be pre-registered. Fail = no Step 2 run is admitted; the named condition is the next v4 revision, under a new card.

**Result (2026-11-20, `pass`, Step 1's exit measured).** The gate ran `1,728` cases in `561.562` s at
`116,740,096` B peak job commit (`111` MiB against the `2,048` MiB ceiling) at clean head `6acd763`:
`runs/corpus-v4b-audit-r3-job.json` is `passed`, the verdict is `corpus-valid`, `defects` is empty,
committed summary `docs/corpus-v4b-audit.json` with provenance copy
`docs/corpus-v4b-audit-receipt.json`. All twelve checks are true: `0` floating cells, `0` unsupported
components, ghost hard-drop `1,507/1,507` and 7-bag prefix `1,728/1,728` (`1.0` each), `0`
aliased-label violations while `15` cells stay type-unknown because a jittered ink collided with
another piece type, and `38,400` cells occupancy-unknown. The population block reads `20,736`
training cases over `20` training-drawable configurations and `14` distinct family names, `1,728`
development groups and `576` audit groups; the resolution axis measures **`held`**, `4 of 4` admitted
development clients wholly outside the `11.82-23.15` px training band (nearest `24.44` px). The gate
sample's continuous axes are palette jitter `1,728`, gamma `1,322`, contrast `1,266`, capture side
`624`, noise `485`, crop fraction `413` and blur `305`, every one far past the declared minimum of
`8`. Holdout leakage is empty and `training_ui` excludes both held-out development clients. The
baseline control gate (`--space v4`, head `e90c9ad`) also reports `corpus-valid` with `0` defects on
its own receipt `runs/corpus-v4-audit-r21-job.json` (`192.046` s, `131,727,360` B peak); against
committed `docs/corpus-v4-audit.json` its only substantive deltas are `accepted_cases`
`1,418 -> 1,417`, `component_coverage.hold` `1,453 -> 1,452` and `component_coverage.stats`
`1,728 -> 1,727` - all three from the one baseline `crop` case whose removed panels are now labelled
`unknown` (V-225), which is a label correction and not a pixel change, and its `world_validity`
block is identical (`59,676` occupied cells) - plus the three newly declared transform fields
reported `population-scoped` with a reason. `tests/test_corpus_drift.py` still verifies the v3 pin
and its `72`-case probe. **PLAN Step 1's exit is measured: the population is admitted and Step 2 (the
reader trial) may be pre-registered. This card admits no model and publishes no accuracy number.**

## EXP-018 - reader trial: one fair reader on the admitted population

*Entered 2026-11-20 before any EXP-018 receipt exists, under PLAN Step 2 and the D1 approval that
admitted corpus v4 ([OWNER_DECISIONS.md](OWNER_DECISIONS.md) section 2). `EXP-016` (the
`0 -> 2.5`-cell pricing curve) and `EXP-017` (the three-seed CPU/CUDA re-baseline) are already
allocated in that page and remain theirs, so this card takes the next free number. One reader, one
population, one budget: no lever, no arm search, no architecture selection.*

- Hypothesis: **one dense reader trained only on the admitted population (`space="v4b"`) recovers
  locked occupancy on clients it never trained on at or above the predeclared per-cell bar.** The
  single decision this card settles: does PLAN Step 2's fair trial pass at that bar, and if it does
  not, is the cause the budget (`not-learned`) or the transfer (`no-transfer`)? It settles nothing
  about real screenshots, active/ghost pose, or the type head.
- Population: the admitted population of EXP-015 in [CORPUS_V4_DESIGN.md](CORPUS_V4_DESIGN.md)
  section 11, whose gate is committed `docs/corpus-v4b-audit.json` (`corpus-valid`, `0` defects,
  population `admitted`, head `6acd763`). Two declared populations, both enumerated by
  `scripts/reader_trial_read.py --plan`, never inferred from a client count:
  **training mix** (diagnostic) `12` groups x `3` views = **`36`** boards, the same probe population
  the trainer evaluates, on the run's own seed; **held-out client split** (deciding) every
  development client x `5` cases = **`20`** boards - `mobile_dark_v4`, `mobile_light_v4`,
  `console_tv_v4`, `console_tiny_v4`, each declared `held_out` by its client - disjoint from the
  training mix by construction.
- Admission: committed `docs/corpus-v4b-audit.json` reports `corpus-valid` with
  `population.admitted` true (EXP-015's `pass`); one arm and one control, both declared above, with
  no lever flag set and no arm selected on any held-out board; the published reader and the
  published objective unchanged, so no new module, loss term, occupancy selector or
  `occupancy_*` flag enters the inference path; and the read recomputing model/scope identity from
  the checkpoint manifest and run summary. The four DIRECTION section 2 answers are already on
  record in the corpus design (mechanism: the existing dense read; information: the admitted
  population's continuous appearance axes; generalization: four unseen clients, two of them outside
  the training resolution band; population: the `20` held-out boards enumerated above).
- Arms and controls: **one arm, one control, no selection.**
  Arm: `train_m2_stream.py --model accuracy --corpus v4b --component-capacity 0 --steps 512
  --seed 20261026 --learning-rate .001 --capture-max-side 512 --evaluate-every 128
  --development-groups 8 --wall-seconds 1800 --admission runs/exp018-profile` - the published reader
  (`ModelConfig()`), the published objective (`stream-v1`, occupancy factor `1`, positive weight
  `1`), one thread, no lever flag set. The three literal commands, with their runner prefix and the
  absolute child path `run_bounded.py` requires (V-030), are reproduced in
  [CONTINUATION_STATE.md](CONTINUATION_STATE.md) under the EXP-018 handoff, because a wrapped
  absolute path in prose is not a launch command a reader can copy.
  The `--admission` directory is the runner's own square resource profile, launched first as
  `--profile-square --steps 2` (see Cost); it is a resource characterisation, not a result.
  Control: **the identical architecture at its untrained initialisation under the run's own seed**,
  scored on the same held-out boards by the same instrument, plus the all-empty baseline
  (`f1_all_empty_baseline`, `0.0` wherever any cell is occupied). The control prices what the
  training bought; it adds no run, only `20` more forwards.
- Metric: the declared gate triad, computed by `scripts/reader_trial_read.py` from the run's own
  checkpoint and never from the trainer's summary: **F1 at the fixed `0.0` crossing**
  (`f1_at_zero`, the gate), **the best value over a declared `41`-point sweep** `-1.0..1.0`
  (`f1_best_swept`, separation only, never the gate), and **the label-free per-board figure**
  (`f1_label_free_per_board`, each board decided at its own `otsu_board` crossing). Each population
  also reports `true_positive`/`false_positive`/`false_negative`, `known_cells`, `occupied_cells`,
  `prevalence`, `exact_boards`, `board_exact_rate`, and `by_client` blocks with the same triad, so a
  pooled number cannot hide one collapsed client. Aggregation is pooling over cells across boards,
  exactly `2TP/(2TP+FP+FN)`; per-client blocks pool the same way inside a client. The
  `coverage_curve` reports, at the declared label-free confidence floors `0.0, 0.25, 0.5, 1.0, 1.5,
  2.0, 3.0` logits, `coverage` (boards accepted), `exactness` (exact boards among accepted),
  `known_cells` and the board count - so "wrong" and "not determined" stay separate.
- Kill: the card is `not-learned` if `train.f1_at_zero < 0.70`; `no-transfer` if
  `train.f1_at_zero >= 0.70` and `heldout.f1_at_zero < 0.70`; `refused` if any gate below fails. The
  bar `0.70` is the repository's predeclared per-cell threshold, imported from
  `scripts/percell_gate.py` (`CELL_F1_THRESHOLD`) rather than restated, and it is applied unchanged
  to both populations. A `no-transfer` verdict also names its mechanism from the same counts
  (`coverage-limited`, `specificity-limited` or `both-limited`) instead of asserting one.
- Correctness and coverage gates, all required before any of the three figures is claimable:
  `corpus_valid` - committed `docs/corpus-v4b-audit.json` reports `corpus-valid` with
  `population.admitted` true; `run_complete` - the fit's summary status is `complete` at exactly
  `512` steps; `label_integrity` - no evaluation case is excluded and every scored board has at
  least one known cell, with the known mask coming from the renderer's own identifiability labels;
  `population_identity` - every held-out case's client is declared `held_out` and no held-out client
  appears in the training mix; `exclusion_budget` - at most `10%` of either population may be
  excluded. A failing gate publishes `refused` and no metric.
- Analysis plan: launch the profile, then the fit, then the read, in that order, each through
  `scripts/run_bounded.py` with its own receipt; the read recomputes model/scope identity from the
  checkpoint manifest and the run summary (`weights_sha256`, config, steps, corpus, seed) and
  refuses on any disagreement, so no handwritten model label enters the record. Report the triad for
  both populations and the control, the per-client blocks, and the coverage curve; a `pass` is only
  claimable when the control's figure is below the arm's on the same boards, which the report
  carries rather than the prose.
- Invalidation and exclusion: a case is excluded only when the read cannot form one `10x20` window
  or labels no known cell, and exclusions are counted and gated. The card is invalid if the corpus
  gate's committed verdict is not `corpus-valid`, if the fit's receipt does not name a clean head,
  if the checkpoint's weights or config disagree with the summary, or if the read runs outside a
  bounded job. A resumed or re-run fit needs a new card that names this one.
- Cheapest instrument: `scripts/reader_trial_read.py --plan` resolves the populations, the budgets
  and every report key in about a second, with no render, no model and no torch. It is run before
  the fit so a mis-declared population cannot cost a training run.
- Cost: measured, not assumed. `--model accuracy` costs `1.92`-`2.06` s/step on this trainer at
  `512` px on one CPU thread (`runs/m3-occres2-control-r1`, `runs/m22-stencil-*`, `64` steps at
  `122.7`-`131.7` s), so `512` steps is about `1,050` s, inside the trainer's own `1,800` s budget.
  The read is `76` boards (two populations plus the `20`-board control) at about `0.6` s each, about
  `50` s. The profile is `2` steps, about `10` s. Declared ceilings: profile `4,096` MiB / `600` s /
  `2` work items; fit `4,096` MiB / `3,600` s / `512` work items; read `4,096` MiB / `1,800` s /
  `76` work items; one thread each; total declared wall `6,000` s.
- Disk: `<= 0.25` GiB retained - three training snapshots plus the initial tensors of a
  `7.7`-million-parameter model (`~31` MB each), the checkpoint, the read report and the logs. No
  rendered images are kept.
- Control: the untrained-reader control described under Arms, plus the standing corpus
  precondition and `tests/test_corpus_drift.py`. A read whose control is not below the arm at the
  same bar on the same boards cannot be read as learning and is reported as `control-invalid` in
  the report body rather than as a verdict.
- Decision: `pass` = both populations at or above `0.70` F1 at `0.0`, every gate green, and the
  control below the arm; then PLAN Step 3 (real honesty) becomes admissible. Any other verdict
  publishes its number and its mechanism, and the next card is priced from that mechanism.
- Reading a pass: one fair reader, at a declared `512`-step budget on a CPU thread, transfers
  locked-cell occupancy to four unseen clients at the repository's own per-cell bar. It is a
  statement about generated clients at that budget - not about real screenshots, not about the
  complete state, and not a release claim.
- Reading a fail: `not-learned` means `512` steps did not fit the population it trained on, so the
  budget is the bound and the next card is a longer fit, not a new architecture. `no-transfer`
  means the population is learnable and the unseen clients are not, which is the direction-changing
  reading: the release gate is then out of reach for this architecture family at this corpus, and
  the coverage/abstention product in [PLAN.md](PLAN.md) section 6 becomes the deliverable, with the
  per-client blocks and the coverage curve as its denominator.

**Result (2026-11-21, `refused`, no metric claimable).** The three declared commands ran in order at
clean head `e6a451b`, each through `run_bounded.py`: the profile `passed` in `147.881` s at
`933,429,248` B peak (`runs/exp018-profile-job.json`), the fit ended `wall_partial` in `1,842.387` s
at `1,029,496,832` B peak with `488` of `512` steps (`runs/exp018-fit-job.json`), and the read ran in
`90.771` s at `633,872,384` B peak (`runs/exp018-read-job.json`); every receipt names `git_dirty:
false`. Three of the five declared gates fail, so the verdict is `refused` and no metric is
claimable. `run_complete` false: `wall_partial` at `488` steps, because corpus `v4b` measures
`3.4`-`3.9` s/step on this machine where the card priced v3's `1.92`-`2.06`, so the arm's own
`--wall-seconds 1800` cannot cover `512` steps (the runner's `3,600` s ceiling was never reached).
`label_integrity` false: `5` held-out cases excluded, all of `console_tiny_v4`, whose `3.2` px cells
sit below the reader's `10` px label floor and therefore carry no known cell. `exclusion_budget`
false: `5/20`, i.e. `25%` of the held-out population. `corpus_valid`
(`docs/corpus-v4b-audit.json` reports `corpus-valid`) and `population_identity` (every held-out case
is declared held out and disjoint from the training mix's clients) pass. For the record, and not as
a claim: on the `15` scorable held-out boards the arm reached `f1_at_zero 0.63785` against the
untrained control's `0.086448` on the same boards and the all-empty baseline's `0.0`, with
training-mix `0.606972` over `36` boards. The refusal is a cost and instrument finding rather than a
reading of the architecture: the next card must price `512` steps from the `v4b` measurement (about
`2,000` s) and must state what a sub-resolution held-out client means for `label_integrity` and
`exclusion_budget`. No section above was edited.
## EXP-019 - reader trial, budgeted: one fair reader on the read-admissible population

*Entered 2026-11-21 before any EXP-019 receipt exists. It replaces EXP-018 as the trial of record and
names it: EXP-018 is kept unmodified as the experiment at its original price, and its `refused`
verdict names exactly the two corrections made here - a fit stop priced from what corpus `v4b`
measurably costs, and a deciding population that contains no board the reader provably cannot label.
The scientific question, the arm, the control, the bar and the verdict vocabulary are EXP-018's. What
changes is the budget arithmetic and the read population, and the held-out claim narrows by exactly
one client because of the second change; that narrowing is stated below rather than left implicit.*

- Hypothesis: **one dense reader trained only on the admitted population (`space="v4b"`) recovers
  locked occupancy at or above the predeclared per-cell bar on every read-admissible held-out client
  it never trained on, under a budget that covers its own declared step count.** The decision this
  card settles is the one EXP-018 could not reach: with the cost and the population corrected, does
  the fair trial pass, and if not, is the cause the budget (`not-learned`) or the transfer
  (`no-transfer`)? It settles nothing about real screenshots, active/ghost pose, sub-resolution
  clients or the type head.
- Population: the admitted population of EXP-015 in [CORPUS_V4_DESIGN.md](CORPUS_V4_DESIGN.md)
  section 11, whose gate is committed `docs/corpus-v4b-audit.json` (`corpus-valid`, `0` defects,
  population `admitted`, head `6acd763`). Two declared populations, both enumerated by
  `scripts/reader_trial_read.py --plan --trial EXP-019`, never inferred from a client count:
  **training mix** (diagnostic) `12` groups x `3` views = **`36`** boards, the population the trainer
  probes, on the run's own seed; **held-out client split** (deciding) every *read-admissible*
  development client x `5` cases = **`15`** boards - `console_tv_v4` (band `13.033` px),
  `mobile_dark_v4` (`16.000` px), `mobile_light_v4` (`14.933` px), each declared `held_out` and
  disjoint from the training mix by construction.
  **Read admissibility is a declared population rule, not a per-run exclusion.** A development client
  enters the deciding population only when its effective cell band, derived from its own declared
  geometry at the reader's `512` px input side (`render_v4.declared_effective_cell` times the
  capture's own downscale), is at least `READ_CELL_FLOOR_PX = 10` - the very floor
  `losses.targets_for` applies when it decides whether a board is readable at all. The admitted
  population's resolution-holdout client `console_tiny_v4` measures **`3.200` px** by that rule and is
  therefore **outside the deciding population**: it cannot yield a known cell at the reader's input
  scale, so counting it would be counting a guaranteed exclusion, not a measurement. It is reported
  by `--plan` with its measured band and by the read's receipt, and it is not scored.
  **Claim change, stated plainly:** EXP-018's held-out claim covered four unseen clients; this card's
  covers three, and the resolution-holdout client is declared out of scope because it lies below the
  instrument's own label floor. That is narrower than EXP-018, not equal to it, and no figure here
  is comparable to EXP-018's.
- Admission: committed `docs/corpus-v4b-audit.json` reports `corpus-valid` with
  `population.admitted` true (EXP-015's `pass`); one arm and one control, both declared above, with
  no lever flag set and no arm selected on any held-out board; the published reader and the
  published objective unchanged, so no new module, loss term, occupancy selector or `occupancy_*`
  flag enters the inference path; the read recomputing model/scope identity from the checkpoint
  manifest and the run summary; and `--plan` printing the population rule, each client's measured
  band and the resulting board counts before the fit is launched. The four DIRECTION section 2
  answers are on record in the corpus design (mechanism: the existing dense read; information: the
  admitted population's continuous appearance axes; generalization: three unseen clients inside the
  `10`-`32` px band the reader was built for; population: the `15` held-out boards above).
- Arms and controls: **one arm, one control, no selection.**
  Arm: `train_m2_stream.py --model accuracy --corpus v4b --component-capacity 0 --steps 512
  --seed 20261026 --learning-rate .001 --capture-max-side 512 --evaluate-every 128
  --development-groups 8 --wall-seconds 2400 --admission runs/exp019-profile` - the published reader
  (`ModelConfig()`), the published objective (`stream-v1`, occupancy factor `1`, positive weight
  `1`), one thread, no lever flag set. The three literal commands, with their runner prefix and the
  absolute child path `run_bounded.py` requires (V-030), are reproduced in
  [CONTINUATION_STATE.md](CONTINUATION_STATE.md) under the EXP-019 handoff.
  The `--admission` directory is the runner's own square resource profile, launched first as
  `--profile-square --steps 2 --development-groups 8` (see Cost); it is a resource characterisation,
  not a result, and its probe width must cover the fit's (V-231).
  Control: **the identical architecture at its untrained initialisation under the run's own seed**,
  scored on the same held-out boards by the same instrument, plus the all-empty baseline
  (`f1_all_empty_baseline`, `0.0` wherever any cell is occupied). The control prices what the
  training bought; it adds no run, only `15` more forwards.
- Metric: the declared gate triad, computed by `scripts/reader_trial_read.py` from the run's own
  checkpoint and never from the trainer's summary: **F1 at the fixed `0.0` crossing**
  (`f1_at_zero`, the gate), **the best value over a declared `41`-point sweep** `-1.0..1.0`
  (`f1_best_swept`, separation only, never the gate), and **the label-free per-board figure**
  (`f1_label_free_per_board`, each board decided at its own `otsu_board` crossing). Each population
  also reports `true_positive`/`false_positive`/`false_negative`, `known_cells`, `occupied_cells`,
  `prevalence`, `exact_boards`, `board_exact_rate`, `excluded`/`excluded_cases`/`excluded_clients`
  and `by_client` blocks with the same triad, so a pooled number cannot hide one collapsed client.
  Aggregation is pooling over cells across boards, exactly `2TP/(2TP+FP+FN)`; per-client blocks pool
  the same way inside a client. The `coverage_curve` reports, at the declared label-free confidence
  floors `0.0, 0.25, 0.5, 1.0, 1.5, 2.0, 3.0` logits, `coverage` (boards accepted), `exactness`
  (exact boards among accepted), `known_cells` and the board count - so "wrong" and "not determined"
  stay separate.
- Kill: the card is `not-learned` if `train.f1_at_zero < 0.70`; `no-transfer` if
  `train.f1_at_zero >= 0.70` and `heldout.f1_at_zero < 0.70`; `refused` if any gate below fails. The
  bar `0.70` is the repository's predeclared per-cell threshold, imported from
  `scripts/percell_gate.py` (`CELL_F1_THRESHOLD`) rather than restated, and it is applied unchanged
  to both populations. A `no-transfer` verdict also names its mechanism from the same counts
  (`coverage-limited`, `specificity-limited` or `both-limited`) instead of asserting one.
- Correctness and coverage gates, all required before any of the three figures is claimable:
  `corpus_valid` - committed `docs/corpus-v4b-audit.json` reports `corpus-valid` with
  `population.admitted` true; `run_complete` - the fit's summary status is `complete` at exactly
  `512` steps; `label_integrity` - no evaluation case is excluded and every scored board has at
  least one known cell, with the known mask coming from the renderer's own identifiability labels;
  `population_identity` - every held-out case's client is declared `held_out` and no held-out client
  appears in the training mix; `exclusion_budget` - at most `10%` of either population may be
  excluded. The declared population contains no client below the reader's label floor, so the
  expected exclusion count is `0` by construction; an exclusion is therefore a real property of the
  drawn data (an occluded or cropped board the image does not determine), not a design artefact, and
  it is counted and printed in the receipt whichever way the gate decides. A failing gate publishes
  `refused` and no metric.
- Analysis plan: launch the profile, then the fit, then the read, in that order, each through
  `scripts/run_bounded.py` with its own receipt; the read recomputes model/scope identity from the
  checkpoint manifest and the run summary (`weights_sha256`, config, steps, corpus, seed) and
  refuses on any disagreement, so no handwritten model label enters the record. Report the triad for
  both populations and the control, the per-client blocks, the coverage curve and the exclusion
  accounting; a `pass` is only claimable when the control's figure is below the arm's on the same
  boards, which the report carries rather than the prose.
- Invalidation and exclusion: a case is excluded only when the read cannot form one `10x20` window
  or labels no known cell, and exclusions are counted and gated. The card is invalid if the corpus
  gate's committed verdict is not `corpus-valid`, if the fit's receipt does not name a clean head,
  if the checkpoint's weights or config disagree with the summary, if the read runs outside a
  bounded job, or if the fit stops short of `512` steps for any reason other than its declared
  ceiling being reached. A resumed or re-run fit needs a new card that names this one.
- Cheapest instrument: `scripts/reader_trial_read.py --plan --trial EXP-019` resolves the
  populations, the read-population rule with each client's measured band, the budgets and every
  report key in about a second, with no render, no model and no torch. It is run before the fit so a
  mis-declared population or an under-priced stop cannot cost a training run.
- Cost: measured, not assumed, and priced from this corpus rather than from v3. Corpus `v4b`
  measured `3.52` s/step median over `488` steps in `1,842.387` s (`runs/exp018-fit-job.json`), and a
  one-thread forward/backward at `512x512` measures `3.732` s
  (`runs/attempts/exp018-step-cost/benchmark.txt`); the v4 data path is `0.10` s/case, so the model
  on this machine is the cost. Priced at the measured upper bound `3.9` s/step: `512 x 3.9 = 1,996.8`
  s, plus four development probes at the measured `28.5` s each (`114` s) and `90` s of startup,
  final triads, snapshot and writes, is **`2,200.8` s worst case**. Declared fit stop **`2,400` s**
  (9% above that worst case, so every declared step fits even if every step is priced at the slowest
  measured rate) inside a runner ceiling of **`3,000` s**. Profile: `2` steps at `8` development
  groups measured `147.881` s, ceiling `4,096` MiB / `600` s / `2` work items. Read: `66` boards
  measured at `1.2` s/board (`90.771` s for `76` boards in EXP-018), ceiling `4,096` MiB / `1,200` s
  / `66` work items. The trainer's own field bound is `3,600` s, so the declared stop is admissible
  (V-233). Total declared wall `4,800` s; one thread each.
- Disk: `<= 0.25` GiB retained - three training snapshots plus the initial tensors of a
  `7.7`-million-parameter model (`~31` MB each), the checkpoint, the read report and the logs. No
  rendered images are kept.
- Control: the untrained-reader control described under Arms, plus the standing corpus
  precondition and `tests/test_corpus_drift.py`. A read whose control is not below the arm at the
  same bar on the same boards cannot be read as learning and is reported as `control-invalid` in
  the report body rather than as a verdict.
- Decision: `pass` = both populations at or above `0.70` F1 at `0.0`, every gate green, and the
  control below the arm; then PLAN Step 3 (real honesty) becomes admissible. Any other verdict
  publishes its number and its mechanism, and the next card is priced from that mechanism.
- Reading a pass: one fair reader, at a declared `512`-step budget on a CPU thread, transfers
  locked-cell occupancy to three unseen clients inside the reader's own resolution band at the
  repository's per-cell bar. It is a statement about generated clients at that budget - not about
  real screenshots, not about the complete state, not about sub-resolution clients, and not a
  release claim.
- Reading a fail: `not-learned` means `512` steps did not fit the population it trained on, so the
  budget is the bound and the next card is a longer fit, not a new architecture. `no-transfer` means
  the population is learnable and the unseen clients are not, which is the direction-changing
  reading: the release gate is then out of reach for this architecture family at this corpus, and
  the coverage/abstention product in [PLAN.md](PLAN.md) section 6 becomes the deliverable, with the
  per-client blocks and the coverage curve as its denominator.

**Result (2026-11-21, `not-learned`, head `39a2dc2`, `git_dirty: false`).** The profile, fit and read
ran in that order through `scripts/run_bounded.py` at the pre-registration head, and every declared
gate passed: `corpus_valid`; `run_complete` - the fit is `complete` at all `512` steps in `1,886.686`
s of a `2,400` s declared stop inside a `3,000` s ceiling (`runs/exp019-fit-job.json`);
`label_integrity`; `population_identity`; and `exclusion_budget` - with **`0` exclusions in the
`36`-board training mix and `0` in the `15`-board deciding population** (`3,000` known cells, every
board one full `10x20` window, `0.193333` prevalence), and `console_tiny_v4` (`3.200` px) outside the
population by the declared `10` px rule rather than counted as an exclusion. The reader reached
**`0.676824` F1 at `0.0` on the mix it trained on** (`0.682927` swept, `0.567029` label-free, `0`
exact boards; `844` TP / `684` FP / `122` FN), **`0.656033` on the three held-out clients**
(`0.674855` / `0.558708` / `0`; `console_tv_v4` `0.598086`, `mobile_dark_v4` `0.669546`,
`mobile_light_v4` `0.688057`), against an untrained control of `0.086448` (`0.158171` / `0.143293`,
`96` TP / `1,545` FP / `484` FN). The declared rule therefore returns **`not-learned`**: the mix is
`0.023176` below the `0.70` bar, so no transfer claim is made and the held-out figure is reported as
context, not as a result. Both mechanisms that refused EXP-018 are gone - the fit finished every
declared step inside its ceiling, and no admitted board was empty by construction. The binding
constraint is now the declared **step** budget: `512` steps at the measured `~3.5` s/step learn the
population to `0.677`, and the next card is a longer fit priced in steps and in seconds from this
receipt, not a new architecture. Receipts: `runs/exp019-profile-job.json` (`passed`, `144.241` s,
`921,583,616` B), `runs/exp019-fit-job.json` (`passed`, `1,886.686` s, `1,032,667,136` B),
`runs/exp019-read-job.json` (`passed`, `36.584` s, `633,090,048` B), report `runs/exp019-read.json`,
plan `runs/exp019-plan.json`.
## EXP-020 - reader trial: the same reader, actually allowed to train

*Entered 2026-11-21 before any EXP-020 receipt exists. It replaces EXP-019 as the trial of record and
names it. EXP-019 decided `not-learned` with every gate green and zero exclusions: the reader reached
`0.676824` F1 at `0.0` on the `36`-board mix it trained on, `0.023176` below the predeclared `0.70`,
after `512` declared steps. That is a budget result, not a mechanism result, so this card changes
exactly one declared number - the number of training steps - and holds every other declaration
fixed. It is the cheapest decisive test of whether the bar is reachable when the reader is actually
allowed to train.*

- Hypothesis: **the `0.023176` gap at `512` steps is a training-budget bound, not a capacity or
  representation bound.** The same published reader, on the same objective, seed, population,
  population rule, gates, bar and control, trained for `1,024` constant-rate steps instead of `512`,
  reaches `0.70` F1 at `0.0` on the mix it trained on and then decides transfer on the same three
  held-out clients. If the longer budget still lands below the bar, the bound is not the budget, and
  that is the information this card exists to buy.
- Population: **identical to EXP-019 and unchanged by this card.** The admitted population of EXP-015
  in [CORPUS_V4_DESIGN.md](CORPUS_V4_DESIGN.md) section 11, whose gate is committed
  `docs/corpus-v4b-audit.json` (`corpus-valid`, `0` defects, population `admitted`, head `6acd763`).
  Training mix (diagnostic) `12` groups x `3` views = **`36`** boards on the run's own seed; held-out
  client split (deciding) every *read-admissible* development client x `5` cases = **`15`** boards -
  `console_tv_v4` (band `13.033` px), `mobile_dark_v4` (`16.000` px), `mobile_light_v4`
  (`14.933` px), each declared `held_out` and disjoint from the training mix by construction.
  **Read admissibility is the same declared construction-time rule:** a development client enters the
  deciding population only when its effective cell band at the reader's `512` px input side, derived
  from its own declared geometry, is at least `READ_CELL_FLOOR_PX = 10` - the same floor
  `losses.targets_for` applies. `console_tiny_v4` measures `3.200` px by that rule and is outside the
  population, reported with its measured band and not scored; it is not an exclusion. The population
  math is unchanged, so the held-out claim stays at **three** clients.
  **Comparability, stated plainly:** these figures are **not comparable to EXP-018's**, which used a
  different, four-client population. They are **directly comparable to EXP-019's**: the same `36`
  training and `15` held-out boards, the same three clients, the same rule, gates, bar, control and
  read instrument - only the declared step count differs between the two cards.
- Admission: committed `docs/corpus-v4b-audit.json` reports `corpus-valid` with
  `population.admitted` true (EXP-015's `pass`); one arm and one control, both declared below, with no
  lever flag set (in particular **no learning-rate schedule lever and no `occupancy_*` flag** - the
  constant published rate is part of the arm, so budget is the only variable); the published reader
  and objective unchanged; the read recomputing model/scope identity from the checkpoint manifest and
  the run summary; and `--plan --trial EXP-020` printing the population rule, each client's measured
  band, both populations and every budget before the fit is launched. The four DIRECTION section 2
  answers are on record (mechanism: the existing dense read; information: the admitted population's
  continuous appearance axes; generalization: three unseen clients inside the `10`-`32` px band;
  population: the `15` held-out boards above), and the learning-path check is the measured probe
  curve from EXP-019: development cell accuracy `0.3189` at step `0`, `0.8142` at `128`, `0.8378` at
  `512`, with the held-out development loss bottoming at `6.766` at step `256` and the mix gate still
  `0.023176` short - a reader that is still improving but near a plateau, which is exactly when a
  budget doubling is decisive and cheap.
- Arms and controls: **one arm, one control, no selection.**
  Arm: `train_m2_stream.py --model accuracy --corpus v4b --component-capacity 0 --steps 1024
  --seed 20261026 --learning-rate .001 --capture-max-side 512 --evaluate-every 128
  --development-groups 8 --wall-seconds 4800 --admission runs/exp020-profile` - EXP-019's arm with
  `--steps 1024` and the stop priced for it, nothing else changed (constant rate, no schedule lever,
  one thread, no lever flag set). The three literal commands, with their runner prefix and the
  absolute child path `run_bounded.py` requires (V-030), are reproduced in
  [CONTINUATION_STATE.md](CONTINUATION_STATE.md) under the EXP-020 handoff.
  Control: **the identical architecture at its untrained initialisation under the run's own seed**,
  scored on the same `15` held-out boards by the same instrument, plus the all-empty baseline
  (`f1_all_empty_baseline`, `0.0` wherever a cell is occupied). It adds no run, only `15` forwards.
- Metric: **identical to EXP-019.** The declared gate triad from `scripts/reader_trial_read.py`, on
  the run's own checkpoint: **F1 at the fixed `0.0` crossing** (`f1_at_zero`, the gate), **the best
  value over the declared `41`-point sweep** `-1.0..1.0` (`f1_best_swept`, separation only, never the
  gate), and **the label-free per-board figure** (`f1_label_free_per_board`, each board decided at its
  own `otsu_board` crossing). Both populations report `true_positive`/`false_positive`/
  `false_negative`, `known_cells`, `occupied_cells`, `prevalence`, `exact_boards`, `board_exact_rate`,
  `excluded`/`excluded_cases`/`excluded_clients` and `by_client` blocks with the same triad, so a
  pooled number cannot hide one collapsed client. Pooling is over cells, `2TP/(2TP+FP+FN)`; the
  `coverage_curve` reports `coverage`, `exactness`, `known_cells` and boards at the declared
  label-free confidence floors `0.0, 0.25, 0.5, 1.0, 1.5, 2.0, 3.0` logits.
- Kill: **identical rule and bar.** `not-learned` if `train.f1_at_zero < 0.70`; `no-transfer` if
  `train.f1_at_zero >= 0.70` and `heldout.f1_at_zero < 0.70`; `refused` if any gate below fails;
  `pass` only when both populations are at or above the bar and the control is below the arm. `0.70`
  is imported from `scripts/percell_gate.py` (`CELL_F1_THRESHOLD`), never restated. A `no-transfer`
  verdict names its mechanism (`coverage-limited`, `specificity-limited` or `both-limited`) from the
  same counts.
- Correctness and coverage gates, **the same five**: `corpus_valid` (committed audit is
  `corpus-valid` with `population.admitted` true); `run_complete` (summary `complete` at exactly
  `1,024` steps); `label_integrity` (no evaluation case excluded, every scored board one full `10x20`
  window with at least one known cell); `population_identity` (every held-out case's client is
  `held_out` and no held-out client appears in the training mix); `exclusion_budget` (at most `10%`
  of either population excluded). The declared population contains no client below the reader's label
  floor, so the expected exclusion count is `0` by construction; an exclusion is a real property of
  the drawn board, counted and printed in the receipt whichever way the gate decides. A failing gate
  publishes `refused` and no metric.
- Analysis plan: launch the profile, then the fit, then the read, in that order, each through
  `scripts/run_bounded.py` with its own receipt at a clean head; the read recomputes identity from the
  checkpoint manifest and the run summary and refuses on disagreement. Report the triad for both
  populations and the control, the per-client blocks, the coverage curve and the exclusion
  accounting. A `pass` claims only what the numbers support: generated clients, locked-cell
  occupancy, the reader's own resolution band, at the declared budget.
- Invalidation and exclusion: a case is excluded only when the read cannot form one `10x20` window
  or labels no known cell, and exclusions are counted and gated. The card is invalid if the corpus
  gate's committed verdict is not `corpus-valid`, if any receipt does not name a clean head, if the
  checkpoint's weights or config disagree with the summary, if the read runs outside a bounded job,
  or if the fit stops short of `1,024` steps for any reason other than its declared ceiling being
  reached. **No resumption is declared:** the priced worst case (`4,311.6` s) and the declared stop
  (`4,800` s) both fit under the runner's hard `21,600` s cap, so the fit must be one bounded job. A
  resumed or re-run fit needs a new card that names this one.
- Cheapest instrument: `scripts/reader_trial_read.py --plan --trial EXP-020` resolves the
  populations, the population rule with each client's measured band, the budgets and every report key
  in about a second, with no render, no model and no torch - and it proves the population is
  identical to EXP-019's before the budget is spent.
- Cost: derived from the EXP-019 receipts, not estimated. EXP-019's fit completed `512` steps in
  `1,886.686` s of job wall (`1,820.3` s of loop) - median `3.52` s/step - and the isolated one-thread
  forward/backward at `512x512` measures `3.732` s, so `3.9` s/step is the measured slowest step.
  Priced at that slowest rate: `1,024 x 3.9 = 3,993.6` s, plus eight development probes at the measured
  `28.5` s each (`228` s) and `90` s of startup, final triads, snapshot and writes, is **`4,311.6` s
  worst case**; at the median rate it is `1,024 x 3.52 + 228 + 90 = 3,922.5` s. Declared fit stop
  **`4,800` s** (11.3% above the worst case) inside a runner ceiling of **`6,000` s** (25% above the
  stop, and far below the runner's `21,600` s hard cap). Profile: `2` steps at `8` development groups
  measured `144.241` s in EXP-019, ceiling `4,096` MiB / `600` s / `2` work items. Read: `66` boards
  measured `36.584` s in EXP-019, ceiling `4,096` MiB / `1,200` s / `66` work items. The trainer's
  field bound is the runner's `21,600` s hard ceiling (V-233), so the declared stop is admissible.
  Total declared wall `7,800` s; one thread each.
- Disk: `<= 0.25` GiB retained - three training snapshots plus the initial tensors, the checkpoint,
  the read report and the logs; no rendered images are kept.
- Control: the untrained-reader control described under Arms, plus the standing corpus precondition
  and `tests/test_corpus_drift.py`. A read whose control is not below the arm cannot be read as
  learning and is reported as `control-invalid` rather than as a verdict.
- Decision: `pass` = both populations at or above `0.70` F1 at `0.0`, every gate green, and the
  control below the arm; then PLAN Step 3 (real honesty) becomes admissible. Any other verdict
  publishes its number, its per-client blocks and its mechanism, and the next card is priced from
  that mechanism - not from a re-run of this one with a different budget.
- Reading a pass: the bar is reachable when the reader is allowed to train, so the direction stands
  at the declared budget; the transfer claim is limited to three generated clients inside the
  reader's own resolution band and says nothing about real screenshots, the complete state, the type
  head or sub-resolution clients.
- Reading a fail: a `not-learned` at `1,024` steps rules the budget out as the binding constraint at
  this constant rate and corpus - the next card must name a different mechanism (schedule, capacity
  or objective) with its own seven answers, not a third budget increase. A `no-transfer` means the
  population is learnable and the three unseen clients are not, which makes the coverage/abstention
  product in [PLAN.md](PLAN.md) section 6 the deliverable, with the per-client blocks and the
  coverage curve as its denominator.

## EXP-021 - reader trial: EXP-020's experiment, finished as one resumable trajectory

*Entered 2026-11-21 before any EXP-021 receipt exists. It replaces EXP-020 as the trial of record and
names it. EXP-020 asked the right question - is EXP-019's `0.023176` shortfall at `512` steps a
training-budget bound? - and answered nothing, because its fit was killed by the runner's wall clock
rather than by its hypothesis. `runs/exp020-fit-job.json` records `status: "wall_timeout"`,
`exit_code: 124` and `elapsed_seconds: 8021.305`, while `runs/exp020-fit/progress.json` stops at step
`245` with `797.0` s of loop time: the machine was suspended mid-run, roughly `7,200` s of wall clock
passed with no compute, the `6,000` s ceiling expired, and no `summary.json` was written. The last
committed snapshot is step `192`
(`runs/exp020-fit/training-snapshots/step-000192-f5efdf85b072447abee1c46bf950fc5e`). A `wall_partial`
is a failed card, not a result - no gate status, no number, no verdict - and EXP-020's body is left
frozen without a Result. **This card changes no scientific variable.** The hypothesis, the arm, the
`1,024`-step budget, the constant rate, the seed, the corpus, the population, the construction-time
`10` px rule, the five gates, the `0.70` bar, the decision rule, the control and the read are
EXP-019's and EXP-020's, unchanged. The only change is execution: the fit is four declared, bounded
segments that continue the same trajectory from that committed snapshot. The equivalence is not
assumed. The snapshot contract is the verified primitive - model tensors, complete AdamW state,
Torch CPU randomness, module modes, global step and three ledger byte prefixes - and it pins the
frozen source catalogue: this head computes the same catalogue the snapshot was taken under,
`6b9b0a2fc4e2beedfa0e532bc5d8558727954124839c7ae22ada43a1e03a7477`, so the continuation is the
pre-registered trajectory and not a new one. The card's first executed step is the native gate that
proves a continuous stream and a `3+3` segmented stream agree exactly on data, loss terms, gradients,
evaluations, every model/optimizer tensor and the next CPU RNG draw.

- Hypothesis: **the `0.023176` gap at `512` steps is a training-budget bound, not a capacity or
  representation bound.** The same published reader, on the same objective, seed, population,
  population rule, gates, bar and control, trained for `1,024` constant-rate steps instead of `512`,
  reaches `0.70` F1 at `0.0` on the mix it trained on and then decides transfer on the same three
  held-out clients. If the longer budget still lands below the bar, the bound is not the budget, and
  that is the information this card exists to buy. EXP-020 declared this hypothesis and banked `192`
  committed steps of it; those steps are not discarded, they are the prefix this card continues.
- Population: **identical to EXP-019's and EXP-020's, unchanged by this card.** The admitted
  population of EXP-015 in [CORPUS_V4_DESIGN.md](CORPUS_V4_DESIGN.md) section 11, whose gate is
  committed `docs/corpus-v4b-audit.json` (`corpus-valid`, `0` defects, population `admitted`, head
  `6acd763`). Training mix (diagnostic) `12` groups x `3` views = **`36`** boards on the run's own
  seed; held-out client split (deciding) every *read-admissible* development client x `5` cases =
  **`15`** boards - `console_tv_v4` (band `13.033` px), `mobile_dark_v4` (`16.000` px),
  `mobile_light_v4` (`14.933` px), each declared `held_out` and disjoint from the training mix by
  construction. **Read admissibility is the same declared construction-time rule:** a development
  client enters the deciding population only when its effective cell band at the reader's `512` px
  input side, derived from its own declared geometry, is at least `READ_CELL_FLOOR_PX = 10` - the same
  floor `losses.targets_for` applies. `console_tiny_v4` measures `3.200` px by that rule and is
  outside the population, reported with its measured band and not scored; it is not an exclusion. The
  population math is unchanged, so the held-out claim stays at **three** clients.
  **Comparability, stated plainly:** these figures are **not comparable to EXP-018's**, which used a
  different, four-client population. They are **directly comparable to EXP-019's and EXP-020's**: the
  same `36` training and `15` held-out boards, the same three clients, the same rule, gates, bar,
  control and read instrument - the declared step count and the execution shape are the only
  differences, and the execution shape is proven trajectory-neutral below.
- Admission: committed `docs/corpus-v4b-audit.json` reports `corpus-valid` with `population.admitted`
  true (EXP-015's `pass`); one arm and one control, both declared below, with no lever flag set (in
  particular **no learning-rate schedule lever and no `occupancy_*` flag** - the constant published
  rate is part of the arm); the published reader and objective unchanged; the read recomputing
  model/scope identity from the checkpoint manifest and the run summary; and `--plan --trial EXP-021`
  printing the population rule, each client's measured band, both populations and every budget before
  the first segment is launched. The four DIRECTION section 2 answers are on record (mechanism: the
  existing dense read; information: the admitted population's continuous appearance axes;
  generalization: three unseen clients inside the `10`-`32` px band; population: the `15` held-out
  boards above), and the learning-path check is the measured probe curve from EXP-019: development
  cell accuracy `0.3189` at step `0`, `0.8142` at `128`, `0.8378` at `512`, with the held-out
  development loss bottoming at `6.766` at step `256` and the mix gate still `0.023176` short - a
  reader that is still improving but near a plateau, which is exactly when a budget doubling is
  decisive and cheap. **Recovery admission, new and explicit:** a segment is admitted only when the
  snapshot contract matches the current recipe, runtime, parameter signature and frozen catalogue
  exactly (`sources/../training_snapshot.py` re-checks all of them and refuses otherwise), and the
  native gate `runs/exp021-recovery-gate/proof.json` is `passed` at this card's head before the first
  segment. A gate that is absent or failing makes every segment inadmissible.
- Arms and controls: **one arm, one control, no selection.**
  Arm: EXP-020's arm, unchanged in every declared flag - `--model accuracy --corpus v4b
  --component-capacity 0 --steps 1024 --seed 20261026 --learning-rate .001 --capture-max-side 512
  --evaluate-every 128 --development-groups 8` - executed as four segments, each with its own
  `--output`, `--max-new-steps 256`, `--wall-seconds 1300`, its own runner receipt and
  `--admission runs/exp021-profile`, continuing in order from the committed step-`192` snapshot:
  segment `1` resumes `runs/exp020-fit` to `448`, segment `2` resumes `runs/exp021-fit-1` to `704`,
  segment `3` resumes `runs/exp021-fit-2` to `960`, and segment `4` resumes `runs/exp021-fit-3` to
  `1,024`. The uncheckpointed suffix of the source attempt (steps `193`-`245` in
  `runs/exp020-fit`) stays in that run and is excluded from recovery, as the primitive's ledger
  contract specifies. The four verbatim commands, with their runner prefix and the absolute child
  path `run_bounded.py` requires (V-030), are reproduced in
  [CONTINUATION_STATE.md](CONTINUATION_STATE.md) under the EXP-021 handoff. The profile is re-run at
  this head (`runs/exp021-profile`, `2` square steps) rather than inherited, so every receipt this
  card depends on names its own head.
  Control: **the identical architecture at its untrained initialisation under the run's own seed**,
  scored on the same `15` held-out boards by the same instrument, plus the all-empty baseline
  (`f1_all_empty_baseline`, `0.0` wherever a cell is occupied). It adds no run, only `15` forwards.
- Metric: **identical to EXP-019's and EXP-020's.** The declared gate triad from
  `scripts/reader_trial_read.py`, on the run's own checkpoint: **F1 at the fixed `0.0` crossing**
  (`f1_at_zero`, the gate), **the best value over the declared `41`-point sweep** `-1.0..1.0`
  (`f1_best_swept`, separation only, never the gate), and **the label-free per-board figure**
  (`f1_label_free_per_board`, each board decided at its own `otsu_board` crossing). Both populations
  report `true_positive`/`false_positive`/`false_negative`, `known_cells`, `occupied_cells`,
  `prevalence`, `exact_boards`, `board_exact_rate`, `excluded`/`excluded_cases`/`excluded_clients`
  and `by_client` blocks with the same triad, so a pooled number cannot hide one collapsed client.
  Pooling is over cells, `2TP/(2TP+FP+FN)`; the `coverage_curve` reports `coverage`, `exactness`,
  `known_cells` and boards at the declared label-free confidence floors
  `0.0, 0.25, 0.5, 1.0, 1.5, 2.0, 3.0` logits.
- Kill: **identical rule and bar.** `not-learned` if `train.f1_at_zero < 0.70`; `no-transfer` if
  `train.f1_at_zero >= 0.70` and `heldout.f1_at_zero < 0.70`; `refused` if any gate below fails;
  `pass` only when both populations are at or above the bar and the control is below the arm. `0.70`
  is imported from `scripts/percell_gate.py` (`CELL_F1_THRESHOLD`), never restated. A `no-transfer`
  verdict names its mechanism (`coverage-limited`, `specificity-limited` or `both-limited`) from the
  same counts.
- Correctness and coverage gates, **the same five**: `corpus_valid` (committed audit is
  `corpus-valid` with `population.admitted` true); `run_complete` (the final segment's summary is
  `complete` at exactly `1,024` steps, and no segment ended outside a declared boundary);
  `label_integrity` (no evaluation case excluded, every scored board one full `10x20` window with at
  least one known cell); `population_identity` (every held-out case's client is `held_out` and no
  held-out client appears in the training mix); `exclusion_budget` (at most `10%` of either
  population excluded). The declared population contains no client below the reader's label floor, so
  the expected exclusion count is `0` by construction; an exclusion is a real property of the drawn
  board, counted and printed in the receipt whichever way the gate decides. A failing gate publishes
  `refused` and no metric.
- Analysis plan: the native recovery gate, then the profile, then the four segments in order, then the
  read, each through `scripts/run_bounded.py` with its own receipt at a clean head; every segment's
  summary must name the previous segment as its `resume.source_run` and the exact committed step, and
  the read recomputes identity from the final checkpoint manifest and the final run summary and
  refuses on disagreement. Report the triad for both populations and the control, the per-client
  blocks, the coverage curve and the exclusion accounting. A `pass` claims only what the numbers
  support: generated clients, locked-cell occupancy, the reader's own resolution band, at the declared
  budget.
- Invalidation and exclusion: a case is excluded only when the read cannot form one `10x20` window
  or labels no known cell, and exclusions are counted and gated. The card is invalid if the corpus
  gate's committed verdict is not `corpus-valid`, if any receipt does not name a clean head, if the
  checkpoint's weights or config disagree with the summary, if the read runs outside a bounded job, if
  the recovery gate is not `passed` at this head, if any segment's snapshot contract differs from the
  pre-registered recipe or catalogue, or if the trajectory stops short of `1,024` steps for any reason
  other than a controlled segment boundary. **Resumption is declared, and bounded:** the fit may end a
  segment at its own `1,300` s stop or be killed by its runner (`wall_partial`/`wall_timeout`) and
  continue from that segment's last committed snapshot in a new segment that keeps every declared
  number and adds no new one; only the committed prefix is carried, so no step is recomputed. A
  segment that ends at its declared `--max-new-steps` is a controlled `step_partial`, not a result; it
  carries no metric and no verdict, and only the final segment's `complete` summary at `1,024` steps
  is scored. This is not a re-run: the trajectory is one, the boundaries are declared, and the native
  gate plus the per-segment `resume.source_run`/contract checks are what make that claim testable.
- Cheapest instrument: `scripts/reader_trial_read.py --plan --trial EXP-021` resolves the
  populations, the population rule with each client's measured band, the budgets and every report key
  in about a second, with no render, no model and no torch - and it proves the population is
  identical to EXP-019's and EXP-020's before the remainder of the trajectory is spent.
- Cost: derived from the EXP-019 and EXP-020 receipts, not estimated. The measured cost is `3.9` s per
  step at the slowest observed step (isolated one-thread forward/backward `3.732` s; EXP-019's
  `512` steps in `1,886.686` s, median `3.52` s/step) and every completion probe is `28.5` s. EXP-020
  banked `192` committed steps, so **`832` steps remain**, executed as `256 + 256 + 256 + 64` with
  boundaries at `448`, `704`, `960` and `1,024`. A `256`-step segment is `256 x 3.9 = 998.4` s, plus
  `2` development probes at `128`-multiples (`57` s) and `60` s of startup, snapshot and writes, is
  **`1,115.4` s worst case** (`1,018.1` s at the median rate). The declared per-segment stop is
  **`1,300` s** (16.6% above that worst case) inside a runner ceiling of **`1,600` s** (23.1% above
  the stop, and far below the runner's `21,600` s hard cap). The last segment has `64` steps and `1`
  probe, `338.1` s worst case, inside the same stop. Across all four segments the worst case is
  `832 x 3.9 + 7 x 28.5 + 4 x 60 = 3,684.3` s (`3,368.1` s at the median) - the whole remaining fit
  costs less than EXP-020's priced `4,311.6` s because `192` steps are already banked. Profile: `2`
  steps at `8` development groups, ceiling `4,096` MiB / `600` s / `2` work items. Native recovery
  gate: parent `1,024` MiB / `600` s / `14` updates, children `640` MiB / `90` s. Read: `66` boards,
  ceiling `4,096` MiB / `1,200` s / `66` work items. Total declared wall
  `600 + 600 + 4 x 1,600 + 1,200 = 8,800` s; one thread each.
- Disk: `<= 0.25` GiB retained - the four segment runs with their snapshots and checkpoints, the
  profile, the gate's four small runs, the read report and the logs; no rendered images are kept.
- Control: the untrained-reader control described under Arms, plus the standing corpus precondition
  and `tests/test_corpus_drift.py`. A read whose control is not below the arm cannot be read as
  learning and is reported as `control-invalid` rather than as a verdict.
- Decision: `pass` = both populations at or above `0.70` F1 at `0.0`, every gate green, and the
  control below the arm; then PLAN Step 3 (real honesty) becomes admissible. Any other verdict
  publishes its number, its per-client blocks and its mechanism, and the next card is priced from
  that mechanism - not from a re-run of this one with a different budget.
- Reading a pass: the bar is reachable when the reader is allowed to train, so the direction stands
  at the declared budget; the transfer claim is limited to three generated clients inside the
  reader's own resolution band and says nothing about real screenshots, the complete state, the type
  head or sub-resolution clients.
- Reading a fail: a `not-learned` at `1,024` steps rules the budget out as the binding constraint at
  this constant rate and corpus - the next card must name a different mechanism (schedule, capacity
  or objective) with its own seven answers, not a third budget increase. A `no-transfer` means the
  population is learnable and the three unseen clients are not, which makes the coverage/abstention
  product in [PLAN.md](PLAN.md) section 6 the deliverable, with the per-client blocks and the
  coverage curve as its denominator.

## EXP-022 - reader trial: the budget test, with the reader's floor applied to the training stream

*Entered 2026-11-21 before any EXP-022 receipt exists. It replaces EXP-021 as the trial of record and
names it. EXP-021 finished EXP-020's declaration and then became invalid on its own terms: its third
segment was refused by the data stream. At step `928` the stream drew `handheld_light_v4` with an
effective cell band of `9.988` prepared pixels - just under the reader's own `READ_CELL_FLOOR_PX =
10` - so `targets_for` marked no cell readable and the trainer raised `curriculum input admission
requires at least one known locked cell` (`runs/exp021-seg3-job.json`: `failed`, exit `1`, step
`927`, last committed snapshot `896`; traceback kept at
`docs/evidence/exp022-training-floor/seg3-failure.stderr.log`). A scan of the whole declared window
at that head found exactly **one** such drawing in `1..1,024` (receipt
`runs/exp021-stream-scan-job.json`, `passed`, `134.011` s, `347,099,136` B; artifact
`docs/evidence/exp022-training-floor/scan.json`), and every sampled control step carried known
cells. This is the V-234 defect on the training side: the `10` px rule was applied to the read's
deciding population and never to the stream that trains the reader. **EXP-021 therefore has no gate
status, no number and no verdict**, and its card body stays frozen without a Result. This card keeps
every scientific quantity - mechanism, `1,024`-step budget, constant rate, seed, corpus, read
population, five gates, `0.70` bar, decision rule, control and read - and corrects the population
construction on the training side, exactly as EXP-019 corrected it on the read side. It changes no
model, optimizer, data-generation or budget number; it also archives the v3/v4 samplers, which the
frozen catalogue had omitted (V-237), so that this head's catalogue
`896db04da6219a5773a7c7d392d02fc210174bd128aa7c6f60e13498c79a0b61` actually pins the drawing.

- Hypothesis: **the `0.023176` gap at `512` steps is a training-budget bound, not a capacity or
  representation bound.** The same published reader, on the same objective, seed, population,
  population rule, gates, bar and control, trained for `1,024` constant-rate steps instead of `512`,
  reaches `0.70` F1 at `0.0` on the mix it trained on and then decides transfer on the same three
  held-out clients. If the longer budget still lands below the bar, the bound is not the budget, and
  that is the information this card exists to buy.
- Population: **the read side is identical to EXP-019's, EXP-020's and EXP-021's, unchanged by this
  card**: the admitted population of EXP-015 in [CORPUS_V4_DESIGN.md](CORPUS_V4_DESIGN.md) section
  11, gate `docs/corpus-v4b-audit.json` (`corpus-valid`, `0` defects, population `admitted`), with a
  training-mix probe of `12` groups x `3` views = `36` boards and a deciding held-out split of every
  read-admissible development client x `5` cases = `15` boards over `console_tv_v4` (`13.033` px),
  `mobile_dark_v4` (`16.000` px) and `mobile_light_v4` (`14.933` px). The construction-time `10` px
  rule still excludes `console_tiny_v4` (`3.200` px) from the deciding population, reported and not
  scored; it is not an exclusion, and the zero-exclusion expectation is unchanged. The held-out
  claim stays at **three** clients.
  **The training side is where this card changes one construction rule.** The stream is the declared
  `12`-group x `3`-view cycling grid on the run's own seed, admitting only drawings whose effective
  cell band at the reader's `512` px input side is at least the same `READ_CELL_FLOOR_PX = 10`; a
  refused position is served by the next position, and the walk is bounded at `64` skips. In this
  window exactly one position is refused (`928`), so step `928` is served by position `929` - which
  step `929` also serves, so one drawing is trained twice and `1,023` distinct drawings supply
  `1,024` steps. No position before `928` changes, which is why the `512`-step figure stays
  comparable to EXP-019's.
  **Comparability, stated plainly:** these figures are **not comparable to EXP-018's** (a different,
  four-client population). The read population, rule, gates, bar, control and instrument are
  **directly comparable to EXP-019's**; the training stream is identical to EXP-019's for steps
  `1..512` and identical to EXP-021's for steps `1..927`, and diverges only at the refused position.
- Admission: committed `docs/corpus-v4b-audit.json` reports `corpus-valid` with `population.admitted`
  true (EXP-015's `pass`); one arm and one control, both declared below, with no lever flag set (in
  particular **no learning-rate schedule lever and no `occupancy_*` flag**); the published reader and
  objective unchanged; the read recomputing model/scope identity from the checkpoint manifest and the
  run summary; and `--plan --trial EXP-022` printing the population rule, each client's measured
  band, both populations and every budget before the first segment. The four DIRECTION section 2
  answers are on record (mechanism: the existing dense read; information: the admitted population's
  continuous appearance axes; generalization: three unseen clients inside the `10`-`32` px band;
  population: the `15` held-out boards above), and the learning-path check is EXP-019's measured
  probe curve: development cell accuracy `0.3189` at `0`, `0.8142` at `128`, `0.8378` at `512`, with
  development loss bottoming at `6.766` at step `256` and the mix gate still `0.023176` short.
  **Stream admission, new and explicit:** at this card's head `docs/evidence/exp022-training-floor/scan_stream_admission.py`
  must report `0` sub-floor drawings across the `1,024` steps the arm will run, under a bounded job;
  the frozen catalogue must include `m2_stream_v4.py`, `m2_stream_v3.py` and `m2_stream_data.py`; and
  the trainer's own per-case admission must still refuse any case with no known cell, so a broken
  skip fails loudly instead of training on nothing.
- Arms and controls: **one arm, one control, no selection.**
  Arm: the same flags as EXP-019/020/021 - `train_m2_stream.py --model accuracy --corpus v4b
  --component-capacity 0 --steps 1024 --seed 20261026 --learning-rate .001 --capture-max-side 512
  --evaluate-every 128 --development-groups 8` - executed **fresh from step `0`** as four `256`-step
  segments (`0 -> 256 -> 512 -> 768 -> 1,024`), each with its own output, `--max-new-steps 256`,
  `--wall-seconds 1300`, its own runner receipt at a ceiling of `1,600` s, and
  `--admission runs/exp022-profile`; segment `1` has no `--resume-from`, segments `2..4` resume the
  previous segment. The fresh start is forced by EXP-022's own source: the floor rule and the
  archived samplers change the frozen catalogue, and the snapshot contract correctly refuses a
  cross-catalogue continuation. The four verbatim commands are in
  [CONTINUATION_STATE.md](CONTINUATION_STATE.md) under the EXP-022 handoff.
  Control: **the identical architecture at its untrained initialisation under the run's own seed**,
  scored on the same `15` held-out boards by the same instrument, plus the all-empty baseline
  (`f1_all_empty_baseline`, `0.0` wherever a cell is occupied). It adds no run, only `15` forwards.
- Metric: **identical to EXP-019's, EXP-020's and EXP-021's.** The declared gate triad from
  `scripts/reader_trial_read.py` on the run's own checkpoint: **F1 at the fixed `0.0` crossing**
  (`f1_at_zero`, the gate), the best value over the declared `41`-point sweep (`f1_best_swept`,
  separation only), and the label-free per-board figure (`f1_label_free_per_board`). Both populations
  report `true_positive`/`false_positive`/`false_negative`, `known_cells`, `occupied_cells`,
  `prevalence`, `exact_boards`, `board_exact_rate`, `excluded`/`excluded_cases`/`excluded_clients`
  and `by_client` blocks with the same triad; pooling is over cells, `2TP/(2TP+FP+FN)`; the
  `coverage_curve` reports the declared label-free confidence floors
  `0.0, 0.25, 0.5, 1.0, 1.5, 2.0, 3.0` logits.
- Kill: **identical rule and bar.** `not-learned` if `train.f1_at_zero < 0.70`; `no-transfer` if
  `train.f1_at_zero >= 0.70` and `heldout.f1_at_zero < 0.70`; `refused` if any gate below fails;
  `pass` only when both populations are at or above the bar and the control is below the arm. `0.70`
  is imported from `scripts/percell_gate.py` (`CELL_F1_THRESHOLD`), never restated; a `no-transfer`
  names its mechanism (`coverage-limited`, `specificity-limited` or `both-limited`).
- Correctness and coverage gates, **the same five**: `corpus_valid`; `run_complete` (the final
  segment's summary is `complete` at exactly `1,024` steps, and no segment ended outside a declared
  boundary); `label_integrity` (no evaluation case excluded, every scored board one full `10x20`
  window with at least one known cell); `population_identity` (every held-out case's client is
  `held_out` and disjoint from the training mix); `exclusion_budget` (at most `10%` of either
  population excluded). A failing gate publishes `refused` and no metric.
- Analysis plan: scan the corrected stream, then the profile, then the native recovery gate, then the
  four segments in order, then the read, each through `scripts/run_bounded.py` with its own receipt
  at a clean head. Two reproducibility checks are declared **before** the run: the fresh ledger's
  steps `1..927` must equal EXP-021's recorded rows for those steps on every data-recipe field, with
  the losses compared and any difference reported rather than assumed away; and segment `2`'s
  checkpoint at step `512` is compared with EXP-019's `15d043aa9f767bd1b12750da8250413185387fe6bb9f25a03ea57239a66a190c`,
  reported either way. Report the triad for both populations and the control, the per-client blocks,
  the coverage curve and the exclusion accounting.
- Invalidation and exclusion: a case is excluded only when the read cannot form one `10x20` window
  or labels no known cell, and exclusions are counted and gated. The card is invalid if the corpus
  gate's committed verdict is not `corpus-valid`, if any receipt does not name a clean head, if the
  checkpoint's weights or config disagree with the summary, if the read runs outside a bounded job,
  if the corrected scan finds any sub-floor drawing in the `1,024` steps, if the catalogue omits an
  imported sampler module, if more than `64` positions are skipped, or if the trajectory stops short
  of `1,024` steps for any reason other than a controlled segment boundary. **Resumption is
  declared, and bounded:** a segment may end at its own `1,300` s stop or be killed by its runner and
  continue from its last committed snapshot in a new segment that keeps every declared number and
  adds no new one, carrying only the committed prefix so no step is recomputed. A segment that ends
  at its declared `--max-new-steps` is a controlled `step_partial`, not a result; only the final
  segment's `complete` summary at `1,024` steps is scored.
- Cheapest instrument: `scripts/reader_trial_read.py --plan --trial EXP-022` resolves the
  populations, the rule with each client's band, the budgets and every report key in about a second
  with no render, no model and no torch; `docs/evidence/exp022-training-floor/scan_stream_admission.py`
  resolves the stream's admission for all `1,024` steps in `134.011` s, which is what found the one
  refused drawing before another segment was spent.
- Cost: derived from the receipts, not estimated. The slowest measured step is `3.9` s, the median
  `3.52` s, and a completion probe is `28.5` s. A `256`-step segment is `256 x 3.9 + 2 x 28.5 + 60 =
  1,115.4` s worst case (`1,018.1` s at the median); EXP-021's three measured segments ran `650.421`,
  `558.725` and `488.309` s, so the stop has wide margin. The declared per-segment stop is `1,300` s
  (16.6% above the worst case) inside a runner ceiling of `1,600` s (23.1% above the stop, far below
  the runner's `21,600` s hard cap). The fit is `1,024 = 256 + 256 + 256 + 256` steps; the whole
  fresh fit is `1,024 x 3.9 + 8 x 28.5 + 4 x 60 =
  4,461.6` s worst case (`4,072.5` s at the median), split as four ceilings of `1,600` s = `6,400` s.
  Scan `600` s (`134.011` measured), profile `600` s (`112.596` measured at EXP-021), native recovery
  gate `600` s (`116.411` measured), read `1,200` s; total declared wall `9,400` s, one thread each.
- Disk: `<= 0.30` GiB retained - four segment runs with their snapshots and checkpoints, the profile,
  the gate's four small runs, the read report, the committed scan evidence and the logs; no rendered
  images are kept.
- Control: the untrained-reader control described under Arms, plus the standing corpus precondition
  and `tests/test_corpus_drift.py`. A read whose control is not below the arm is reported as
  `control-invalid`, never as a verdict.
- Decision: `pass` = both populations at or above `0.70` F1 at `0.0`, every gate green, and the
  control below the arm; then PLAN Step 3 (real honesty) becomes admissible. Any other verdict
  publishes its number, its per-client blocks and its mechanism, and the next card is priced from
  that mechanism - not from a re-run of this one with a different budget.
- Reading a pass: the bar is reachable when the reader is allowed to train, so the direction stands
  at the declared budget; the transfer claim is limited to three generated clients inside the
  reader's own resolution band and says nothing about real screenshots, the complete state, the type
  head or sub-resolution clients.
- Reading a fail: a `not-learned` at `1,024` steps rules the budget out as the binding constraint at
  this constant rate and corpus - the next card must name a different mechanism (schedule, capacity
  or objective) with its own seven answers, not a third budget increase. A `no-transfer` means the
  population is learnable and the three unseen clients are not, which makes the coverage/abstention
  product in [PLAN.md](PLAN.md) section 6 the deliverable, with the per-client blocks and the
  coverage curve as its denominator.



### Result (2026-11-21) - `no-transfer`, explanation `specificity-limited`

*Recorded after the declared read at clean head `71fb44e`. The card body above is the
pre-registration and stays unedited; nothing in it was changed after the first receipt, and no
segment, run or read was repeated to look for a different verdict.*

- **Verdict of record: `no-transfer`.** The declared rule fires because `train.f1_at_zero =
  0.777297` clears the `0.70` bar and `heldout.f1_at_zero = 0.637138` does not
  (`runs/exp022-read.json`, `status: scored`, `--trial EXP-022`, checkpoint
  `b1233bca1476aa431666d48d3888286d23213f56fab54548d30a87d6412ccd34`, catalogue
  `896db04da6219a5773a7c7d392d02fc210174bd128aa7c6f60e13498c79a0b61`). The instrument's named
  mechanism is `specificity-limited`. The aggregate is committed at
  `docs/evidence/exp022-training-floor/result.json` so every figure below is recomputable without
  the run directory.
- **All five gates passed with `0` exclusions.** `corpus_valid` (`corpus-v4b-audit.json:
  corpus-valid`); `run_complete` (`status complete at 1024 steps`); `label_integrity` (`0` training
  and `0` held-out cases excluded); `population_identity` (the three held-out clients are declared
  and disjoint from the mix); `exclusion_budget` (at most `10%`). The `10` px rule excluded nothing
  on either side; `console_tiny_v4` stays outside the population by construction, as declared.
- **The declared triad, both populations and the control.**

| population | cases | known cells | F1 @ 0.0 | best swept (threshold) | label-free per board |
| --- | --- | --- | --- | --- | --- |
| training mix | 36 | 7,200 | **0.777297** | 0.778263 (0.05) | 0.599312 |
| held-out clients | 15 | 3,000 | **0.637138** | 0.678977 (-0.9) | 0.562594 |
| control (untrained, same seed) | 15 | 3,000 | 0.086448 | 0.158171 | 0.143293 |

- **The deficit is neither a decision offset nor an abstention problem.** The best value over the
  declared `41`-point sweep is `0.678977`, still `0.021023` below the bar, so no threshold near `0.0`
  buys `0.70`: the loss is in the shared representation, not in where the decision is cut. Both
  error directions are worse per cell than on the mix - held-out FP `220/3,000` (`7.33%`) against
  training `305/7,200` (`4.24%`), and held-out FN `206/3,000` (`6.87%`) against `158/7,200`
  (`2.19%`) - so a global bias shift cannot explain it either. `exact_boards` is `0` and
  `exactness` is `0.0` at **every** declared confidence floor on **both** populations, so the
  coverage/abstention product named as the reading of a `no-transfer` yields no exact board at any
  floor at this checkpoint and cannot be shipped as the remedy on this evidence.
- **Per-client blocks, held-out (F1 @ 0.0 / label-free).** `console_tv_v4` `0.645333 / 0.533742`
  (`13.033` px; TP `121`, FP `74`, FN `59`); `mobile_dark_v4` `0.643799 / 0.611382` (`16.000` px;
  TP `122`, FP `67`, FN `68`); `mobile_light_v4` `0.623810 / 0.547425` (`14.933` px; TP `131`, FP
  `79`, FN `79`). No client is an outlier: all three sit in `0.624`-`0.645`, so the loss is uniform
  across the three unseen appearances rather than carried by one of them.
- **The two reproducibility checks declared before the run, both reported.** (1) *Prefix identity:*
  the fresh trajectory's steps `1..927` match EXP-021's recorded rows on **all 32** ledger fields
  with **0** missing steps, and the losses are equal to the bit (`max |diff| = 0.0` over `927` rows;
  `gradient_norm`, `terms` and `sample_id` identical; only `elapsed_seconds` differs). Evidence:
  `docs/evidence/exp022-training-floor/replay-compare.json`. (2) *Checkpoint identity:* segment 2's
  step-`512` checkpoint is
  `15d043aa9f767bd1b12750da8250413185387fe6bb9f25a03ea57239a66a190c`, **bit-identical to EXP-019's**.
  Together they say the floor correction changed nothing before step `928`, so the `512`-step read
  stays directly comparable to EXP-019's and the new number differs only by the extra `512` steps.
- **The declared duplication, measured.** `1,024` steps consumed `1,023` distinct drawings: steps
  `928` and `929` share the drawing `training-20261335-v1-web_flat_v4-v4`
  (`image_pixels_sha256` `5dacecdf2be9...`), exactly the consequence the Population section declared
  when position `928` was refused. No other step repeats.
- **Cost, against the declared ceilings.** Scan `147.108` s (`600` declared), profile `75.434` s
  (`600`), native recovery gate `74.951` s (`600`), segments `557.155` / `564.980` / `560.587` /
  `569.732` s against `1,600` each, read `45.276` s (`1,200`). Measured wall `2,595.2` s of the
  declared `9,400` s (`27.6%`); the four segments used `2,252.5` s of `6,400` s. Peak job commit
  `1,045,696,512` B in the final segment; the read peaked at `636,039,168` B.
- **Retained disk: `0.711` GiB measured (`763,646,897` B), against this card's declared `<= 0.30`
  GiB - a `2.4x` overrun, recorded as V-239 and not smoothed.** The first measurement across the six
  run directories was `2,178` MiB before the sanctioned hard-link audit
  (`runs/space-audit-exp022-r1.json`, `99` files linked) and the retirement of this card's rolling
  weight snapshots (`runs/space-retire-exp022-r1.json`, `32` files, `1,482,262,770` B). Every
  `checkpoint` directory, ledger, receipt, code archive and probe render is retained; only weights
  and optimizer states went, which [SPACE_PLAN.md](SPACE_PLAN.md) section 5 permits and puts last.
  The tree is now `35.92` GiB by unique-inode accounting against its `36` GiB ceiling.
- **Two execution notes, recorded rather than smoothed.** The four segment commands were typed with
  `--resume`, which argparse resolves unambiguously to `--resume-from` (its only match); every
  resumed summary carries a `resume` record naming its source run, step and ledger-prefix hashes, so
  the continuation is evidenced, not assumed, and the handoff commands now use the full flag. The
  first corrected scan died after `2.377` s on a module import because the committed instrument
  resolved its root from `docs/`; that receipt is preserved as `runs/exp022-scan-job.json`, the fix
  is `71fb44e` (V-238), and the scan that counts is `runs/exp022-scan-r2-job.json` (`passed`,
  `147.108` s, `0` sub-floor drawings).
- **Comparability.** These figures are **not comparable to EXP-018's** (four-client population) and
  are **directly comparable to EXP-019's** on the read side: same population, rule, gates, bar,
  control and instrument, and the same trajectory through step `512`. Against EXP-019 (`512` steps:
  train `0.676824`, held-out `0.656033`) the extra `512` steps moved the mix `+0.100473` and the
  held-out read `-0.018895`: the budget bought training fit and did not buy transfer, which answers
  the hypothesis in the negative.
- **Reading it.** Per this card's own "Reading a fail": a `not-learned` would have ruled the budget
  out; a `no-transfer` says the population is learnable and the three unseen clients are not. The
  budget is therefore not the binding constraint on transfer and the next card does not raise it
  again. Because `f1_best_swept = 0.678977` rules out the decision offset and `exactness = 0.0` at
  every floor rules out abstention, the one cheap question left is whether these clients' pixels
  support the bar at all; the next card is priced in
  [CONTINUATION_STATE.md](CONTINUATION_STATE.md) as an appearance-adaptation upper-bound probe and is
  not written or run here.



## EXP-023 - adaptation upper-bound probe: do the three held-out clients' pixels carry the bar?

*Entered 2026-11-21 before any EXP-023 receipt exists. It replaces no card: EXP-022 keeps its
`no-transfer` verdict and this card answers the question that verdict left open.*

- Hypothesis: **EXP-022's held-out deficit is appearance transfer, not an information or capacity
  bound.** EXP-022 read `0.637138` F1 at `0.0` on the three held-out clients after training on the
  other twenty, with `f1_best_swept = 0.678977` (`0.021023` short of the bar) and `exactness = 0.0`
  at every declared confidence floor. If those clients' pixels do carry the bar, then a reader that
  has *seen* their appearance will read them at or above `0.70`, and the direction is
  appearance-invariant training. If even then it cannot, the bar is a capacity or objective bound
  and no amount of appearance exposure buys it. This is an **upper bound by construction**, never a
  transfer claim: the arm is trained on the deciding population's own clients.
- Comparability: these figures are **not comparable** to EXP-018's or EXP-019's transfer numbers -
  this arm is trained on its deciding clients, so it is an upper bound, and the only comparison the
  card licenses is the paired difference from EXP-022's `0.637138` measured on the identical `15`
  boards with the identical instrument.
- Population: **the read side is EXP-022's, unchanged** - the training mix probe of `36` boards, the
  deciding held-out split of `15` boards over `console_tv_v4` (`13.033` px), `mobile_dark_v4`
  (`16.000` px) and `mobile_light_v4` (`14.933` px), the untrained control on the same `15` boards,
  the same `10` px admission rule (so `console_tiny_v4` stays outside by construction), the same
  `0.70` bar and the same five gates plus the new adaptation gate. **The adaptation population is
  where this card adds one declared stream**: the training stream draws the development split's own
  clients at global groups `6912 + 64 + {0..15}` x `3` views on the run's seed `20261026`, cycling,
  with the same `10` px floor applied. The read enumerates groups `6912..6918`; the offset is `64`,
  so **no group, and by digest no board, that the read scores is ever trained on**, and that
  disjointness is a gate rather than a sentence. The development probe the trainer runs every `128`
  steps keeps the unshifted groups, exactly as in EXP-022, so the read boards' evaluation-only
  exposure is unchanged from the previous card.
- Admission: committed `docs/corpus-v4b-audit.json` reports `corpus-valid` with
  `population.admitted` true; one arm and one control, no lever flag (in particular no schedule
  lever and no `occupancy_*` flag); a warm start from EXP-022's saved inference weights, which the
  trainer accepts only when architecture, config, curriculum, seed and learning rate all match; and
  `--plan --trial EXP-023` printing the populations, the rule, the adaptation block and every
  budget before the first segment. The seven DIRECTION section 2 answers: **mechanism** the existing
  dense read, with the training stream's client distribution changed and nothing else; **information**
  the three clients' own rendered boards (the same generated pixels, a different appearance
  distribution), no label source is added; **generalization** measured on `15` fresh boards from
  those clients at a different group offset, against a `0.70` bar fixed before the run; **population**
  the `15` held-out boards and the `36`-board mix diagnostic above; **kill criterion** numeric, below;
  **cost** measured, below; **learning-path check** EXP-019's measured probe curve (`0.3189` at `0`,
  `0.8142` at `128`, `0.8378` at `512` development cell accuracy) says `256` steps is enough to move a
  warm-started read, and EXP-022's own four `256`-step segments are the throughput evidence.
- Arms and controls: **one arm, one control, no selection.**
  Arm: `train_m2_stream.py --corpus v4a --model accuracy --component-capacity 0 --steps 256
  --seed 20261026 --learning-rate .001 --capture-max-side 512 --evaluate-every 128
  --development-groups 8 --init-weights-from runs/exp022-fit-4 --admission runs/exp023-profile`,
  one bounded segment, `--wall-seconds 1300` inside a runner ceiling of `1,600` s. `v4a` is this
  card's declared corpus: the v4b admitted space with the training stream routed to the development
  block at offset `64`; probes and evaluations are untouched.
  Extension `EXP-023E`, declared now and used only when the primary is short: one further `256`-step
  segment of the same arm warm-started from the primary checkpoint (so `512` adaptation steps in
  total), read on the same `15` boards with the same gates and bar. Its source digest is resolved
  from the primary run's summary at read time, so the lineage is checked.
  Control: **the identical architecture at its untrained initialisation under the run's seed**,
  scored on the same `15` boards. Because the seed, config and instrument are EXP-022's, it must
  reproduce EXP-022's control exactly (`0.086448`); a different control means the identity drifted
  and the card is invalid.
- Metric: **identical to EXP-022's.** The declared triad on the run's checkpoint: F1 at the fixed
  `0.0` crossing (the gate), the best value over the declared `41`-point sweep (separation only),
  and the label-free per-board figure; both populations report TP/FP/FN, `known_cells`,
  `occupied_cells`, `prevalence`, `exact_boards`, `board_exact_rate`, every exclusion field and
  `by_client` blocks; the `coverage_curve` keeps the declared floors `0.0, 0.25, 0.5, 1.0, 1.5, 2.0,
  3.0`. The training-mix figure becomes the **retention diagnostic** for this card.
- Kill: **the bar is `0.70`.** `refused` if any gate fails; `adaptable` if the deciding
  population's `f1_at_zero >= 0.70` and every gate is green; `not-adaptable` otherwise. On
  `not-adaptable` at the primary, `EXP-023E` runs and its read is the verdict of record. `0.70` is
  imported from `scripts/percell_gate.py`, never restated. Retention is reported with its own
  declared floor (`0.60`) as the cost of adaptation; it does **not** change the verdict, because the
  probe asks what these clients' pixels support, not what the arm kept.
- Correctness and coverage gates: **the same five plus one.**
  `corpus_valid`; `run_complete` (summary `complete` at exactly `256` steps for the run being read);
  `label_integrity` (`0` exclusions on both populations, every scored board one full `10x20` window
  with at least one known cell); `population_identity` (every held-out case declared held out and
  disjoint from the mix's clients); `exclusion_budget` (at most `10%` of either population); and
  **`adaptation_identity`**, new here: the run's recorded corpus is `v4a` in both the arguments and
  the recovery contract; its saved initial tensors are EXP-022's recorded weights (or, for
  `EXP-023E`, the primary run's); every training drawing's client belongs to the three held-out
  clients and all three appear; and the set of pixel digests the arm trained on is disjoint from the
  `15` read boards' digests. A failing gate publishes `refused` and no metric.
- Analysis plan: the profile, then the arm, then the read, each through `scripts/run_bounded.py` with
  its own receipt at a clean head; report the triad for both populations and the control, the
  per-client blocks, the coverage curve, the exclusion accounting, the adaptation gate's six checks
  and the retention diagnostic. One reproducibility check is declared before the run: the control
  must reproduce EXP-022's `0.086448` F1 at `0.0` on the same `15` boards; if it does not, the run
  and the read are refused rather than reported.
- Invalidation and exclusion: a case is excluded only when the read cannot form one `10x20` window
  or labels no known cell, and exclusions are counted and gated. The card is invalid if the corpus
  gate's committed verdict is not `corpus-valid`, if any receipt does not name a clean head, if the
  checkpoint's weights or config disagree with the summary, if the read runs outside a bounded job,
  if the adaptation stream ever touches a read board's pixel digest or group, if the arm's
  initial-weight source is not the declared run, if the control differs from EXP-022's, or if the
  run stops short of its declared `256` steps for any reason other than a controlled boundary.
- Cheapest instrument: `scripts/reader_trial_read.py --plan --trial EXP-023` resolves the
  populations, the adaptation block, the bar and every budget in about a second with no render, no
  model and no torch; `tests/test_reader_trial_023.py` pins the routing (training groups `6976+`,
  probe group `6912`, empty pixel intersection) before any receipt exists.
- Frozen source: the catalogue at this card's head is `197d768cf654b4d4d51b636b8c132ef92b4a3a3641e2eb959fc86936f03381e1`, which covers
  `m2_curriculum.py`'s corpus routing and the trainer's admission whitelist; the receipts name
  it, and a change to any archived source is a new card, never an edit here.
- Cost: from the receipts, not estimates. EXP-022's `256`-step segments measured `557.155`,
  `564.980`, `560.587` and `569.732` s, so the declared inner stop is `1,300` s (2.28x the slowest
  measured segment) inside the runner's `1,600` s ceiling. Profile `600` s (EXP-022 measured
  `75.434`), read `1,200` s (EXP-022 measured `45.276`). Declared total `3,400` s; expected about
  `700` s. The extension, if used, adds `1,600` + `1,200` declared and about `615` s expected.
- Disk: **`<= 0.35` GiB retained** - one `256`-step run directory, the profile, the read report and
  the receipts. This follows V-239: the rolling training snapshots are retired after the fit under a
  receipted inventory, and the declared figure counts the segment's checkpoints, probes, code
  archive and the profile's own snapshot, not one run's footprint.
- Decision: `adaptable` means these clients' pixels carry the bar once their appearance is in the
  training stream, so the next direction is appearance-invariant training on the admitted axes;
  `not-adaptable` means even direct exposure at `256` (then `512`) steps does not reach `0.70`, so
  capacity or objective is implicated and the next card prices that instead. Either outcome is
  decisive and neither is a re-run of EXP-022.
- Expected outcome, written before the run so the result can falsify it: **`adaptable` at the primary,
  with the deciding population at about `0.72` F1 at `0.0` (declared expectation range
  `0.70`-`0.78`)**, the mix retained at about `0.65`-`0.75` (the `0.60` floor is the reporting
  line, not the verdict), and the control exactly `0.086448`. The falsifier is explicit: a deciding
  population below `0.70` makes this `not-adaptable`, and the card's `EXP-023E` then decides
  whether `256` adaptation steps were simply too few.
- Reading a pass: the pixels support the bar, so EXP-022's deficit is appearance transfer and the
  deliverable is appearance-invariant training whose cost is priced from this arm's measured
  retention.
- Reading a fail: at `512` adaptation steps the read still cannot reach `0.70` on clients it trained
  on, so the bound is not appearance either; the next card must price capacity or objective, with its
  own seven answers, and the transfer question is closed at this representation.



### Result (2026-11-21) - `adaptable`, explanation `appearance-transfer`

*Recorded after the declared read at clean head `2e2613c`. The card body above is the
pre-registration and stays unedited; the expectation it declared is compared below rather than
restated.*

- **Verdict of record: `adaptable`.** The deciding population reads **`0.833458`** F1 at `0.0`
  against the pre-registered `0.70`, all six gates pass, both populations have `0` exclusions, and
  the adaptation gate's six checks are green (`corpus v4a; trained clients 3; read boards trained on
  0`). Checkpoint
  `89cc8d7f500a202d67a8bd98e4a2bd1e8a05c70557bde8d12a4433052e47e651` at catalogue
  `197d768cf654b4d4d51b636b8c132ef92b4a3a3641e2eb959fc86936f03381e1`; `256` steps on corpus
  `v4a`; the aggregate is committed at `docs/evidence/exp023-adaptation/result.json`.
- **The declared triad, both populations and the control.**

| population | cases | known cells | F1 @ 0.0 | best swept (threshold) | label-free per board |
| --- | --- | --- | --- | --- | --- |
| training mix (retention diagnostic) | 36 | 7,200 | 0.505834 | 0.513710 (0.65) | 0.499206 |
| held-out clients (deciding) | 15 | 3,000 | **0.833458** | 0.844307 (1.00) | 0.786501 |
| control (untrained, same seed) | 15 | 3,000 | 0.086448 | 0.158171 | 0.143293 |

- **The arithmetic against the pre-registered criterion.** `0.833458 - 0.70 = +0.133458` at the fixed
  gate crossing, `0.844307 - 0.70 = +0.144307` at the best swept crossing, and the label-free figure
  is `0.786501`; the paired difference from EXP-022 on the identical `15` boards with the identical
  instrument is `0.833458 - 0.637138 = +0.196320`. Counts: TP `558`, FP `201`, FN `22` over `3,000`
  known cells (`580` occupied, prevalence `0.193333`). Every one of the three clients is above the
  bar on its own: `console_tv_v4` `0.858561` (label-free `0.785088`; TP `173`, FP `50`, FN `7`),
  `mobile_dark_v4` `0.846682` (`0.798301`; TP `185`, FP `62`, FN `5`), `mobile_light_v4`
  `0.801603` (`0.777143`; TP `200`, FP `89`, FN `10`).
- **The pre-registered expectation, and how the result compares to it.** The card declared
  `adaptable` at the primary with the deciding population "about `0.72` (`0.70`-`0.78`)". The
  measured `0.833458` is **above the declared range**: exposure to three clients moved the read
  further than the card expected, so the pass is stronger than the pre-registration claimed and the
  point estimate is reported as low rather than reframed after the fact.
- **The control reproduces EXP-022 exactly.** `0.086448` F1 at `0.0`, `0.158171` swept, `0.143293`
  label-free - identical to EXP-022's control block to every digit, which is the declared
  reproducibility check for seed, config and instrument identity. No threshold was fitted and no
  case was excluded on either side.
- **The adaptation gate, measured rather than asserted.** `runs/exp023-fit/training.jsonl` contains
  drawings from exactly `console_tv_v4`, `mobile_dark_v4` and `mobile_light_v4`, all from the
  development split at the declared offset (`64`), and the run's saved initial tensors are EXP-022's
  recorded weights (`b1233bca...`). The intersection of the trained pixel digests and the `15` read
  boards' digests is **empty**. The gate therefore certifies the claim the card makes: these clients'
  appearance was trained on, none of the scored boards was.
- **What adaptation costs the mix.** The retention diagnostic fell to `0.505834`
  (`0.505834 - 0.777297 = -0.271463` against EXP-022's mix), below the card's declared `0.60`
  reporting floor, with a `not-learned`-level mix figure. That is the price of a single-client-family
  arm and it does **not** change the verdict: the probe asked what these clients' pixels support, and
  the answer is that they support the bar comfortably. The next card has to price how to keep both.
- **Cost, against the declared ceilings.** Profile `82.032` s (`600` declared), fit `456.442` s
  against `1,600` (child `455.219` s, `256` steps), read `46.175` s against `1,200`. Measured total
  `584.649` s of the declared `3,400` s (`17.2%`); peak job commit `961,355,776` B in the profile and
  `933,343,232` B in the fit.
- **Retained disk: `0.1497` GiB measured (`160,725,911` B)** across `runs/exp023-fit` and
  `runs/exp023-profile`, inside the declared `<= 0.35` GiB. The rolling snapshot weights were retired
  after the read under `runs/space-retire-exp023-r1.json` (`12` files, `555,849,045` B, each with its
  sha256), keeping every checkpoint directory, ledger, receipt, code archive and probe render. The
  tree then needed one more step to sit under its `36` GiB ceiling; the completed EXP-018/019/020
  cards' rolling snapshots were retired under `runs/space-retire-018-020-r1.json` (`38` files,
  `1,760,186,744` B) and the tree measures `35.465` GiB by unique apparent bytes (`35.80` GiB by
  `du --block-size=1`). Those cards keep every checkpoint, receipt and ledger; EXP-020's step-`192`
  snapshot was its last saved state and is gone, which its invalid card already does not rely on.
- **The read of record.** The first read attempt, `runs/exp023-read-job.json`, was admitted and then
  killed by a runner restart before the child ran: the receipt says `admitted`, elapsed `0.148` s,
  and no report or log line was produced. The record stands as V-240. The scored read is
  `runs/exp023-read-r2-job.json` (`passed`, `46.175` s) at the same clean head, and
  `runs/exp023-read.json` is its output.
- **Comparability.** This is an **upper bound by construction**, so it is **not comparable** to
  EXP-018's or EXP-019's transfer figures, or to EXP-022's `0.637138`: the arm was trained on its
  deciding clients. The only comparison the card licenses is the paired difference above, measured on
  the identical boards with the identical instrument. No claim is made about real screenshots, the
  complete state, the type head or clients outside the admitted population.
- **Reading it.** The bar is reachable on these clients once their appearance is in the training
  stream, so EXP-022's deficit is **appearance transfer**, not an information or capacity bound. The
  direction that follows is appearance-invariant training: make the representation stop depending on
  client-specific ink so that a client never trained on reads like one that was. `EXP-024` is priced
  for that in [CONTINUATION_STATE.md](CONTINUATION_STATE.md) and is not written or run here.



## EXP-024 - appearance-randomized training: can the reader transfer *without* the test clients?

*Entered 2026-11-21 before any EXP-024 receipt exists. It replaces no card: EXP-022 keeps its
`no-transfer` verdict, EXP-023 keeps its `adaptable` upper bound, and this card asks the question
EXP-023's reading left: if the deficit is appearance transfer, does removing the client's own inks
from training make an untrained client readable?*

- Hypothesis: **the held-out deficit is the reader keying occupancy on client-specific ink, so an
  arm trained on the same mix - but with every drawing's seven piece inks and one garbage ink drawn
  from the admitted pool instead of the drawing client's palette - reads the untouched `15` held-out
  boards at or above `0.70` *and* holds the training mix at or above `0.70`.** Unlike EXP-023 this is
  a **transfer** claim: the arm trains on the twenty training clients only, and the three held-out
  clients are never drawn in training. The card's failure is as informative as its pass: `fit-only`
  means randomization is too blunt at this budget, `transfer-only` means the reader trades retention
  for transfer, `neither` means the axis costs more than it buys.
- Comparability: the read side is EXP-022's and EXP-023's instrument unchanged, so the held-out
  figure is directly comparable to `0.637138` (EXP-022) and `0.833458` (EXP-023, an upper bound
  trained on the deciding clients). This card's arm is **not** an upper bound: it never trains on a
  held-out client, so its held-out figure is the first genuine transfer measurement of the campaign
  that has appearance randomization in training.
- Population: **read side unchanged** - the training-mix probe of `36` boards, the deciding held-out
  split of `15` boards over `console_tv_v4` (`13.033` px), `mobile_dark_v4` (`16.000` px) and
  `mobile_light_v4` (`14.933` px), the untrained control on the same `15` boards, the same `10` px
  admission rule, the same `0.70` bar and the same six gates (five read gates plus
  `appearance_identity`). **Training stream:** the v4b admitted space's ordinary training split
  (twenty clients, the run seed's own training groups, cycling), `256` steps, with the declared ink
  axis below and nothing else changed. **The axis, declared exactly:** the pool is every
  `palette_v4` piece ink (`69`) and garbage ink (`10`) of `ALL_CLIENTS_V4B`; the four development
  clients contribute **no colour the training clients do not already have** (`0` development-only
  piece inks, `0` development-only garbage inks), so the arm introduces no held-out appearance while
  still letting every ink appear on every client's geometry. Each drawing draws seven distinct piece
  inks and one garbage ink without replacement, seeded by
  `(seed*2654435761) ^ (group_index*40503271) ^ (view*1000003) ^ 1598732974`, in the pool's exact
  colours (no per-drawing jitter on top, so membership is checkable); every other appearance axis
  (gamma, contrast, capture size, noise, blur, crop) keeps its v4b draw. The per-drawing recipe
  records `ink_draw = {pieces, garbage, pool_sha256}`, with pool digest
  `aeeb397b3671e7360af134a14817aa839be86ebb001db22a62c4655fffc92d63`.
- Read-gate handling: EXP-023's registry entry pins `status: complete` at `1,024` steps, which would
  refuse a `256`-step arm. EXP-024 therefore declares its **own** `TRIALS["EXP-024"]` entry at `256`
  steps with `verdict_rule: "retention"`; the reader's `run_complete` gate reads the trial's own
  budget, and no earlier entry is edited. The plan printer (`--plan --trial EXP-024`) exposes the
  populations, the rule, the appearance block and every budget before the first segment.
- Admission: committed `docs/corpus-v4b-audit.json` reports `corpus-valid` with
  `population.admitted` true; one arm and one control, no lever flag; a warm start from EXP-022's
  saved inference weights (`b1233bca...`), accepted only when architecture, config, curriculum, seed
  and learning rate all match, so the arm differs from EXP-022 in the ink axis and step budget only.
- Catalogue at entry: `34e7a7b8157fd0f7a2a1706e9011fbf6d73a6126321cf250f5318e365c6988b3`, and every
  receipt for this card carries it. It moved from EXP-023's `197d768c...` only because `v4r` joined
  `CORPORA`; no admitted client, family or existing corpus changed.
  The seven DIRECTION section 2 answers: **mechanism** the existing dense read, with the training
  stream's ink distribution changed and nothing else; **information** the same generated boards - no
  label source is added, and the ink pool adds no colour absent from the training clients' own
  palettes; **generalization** measured on `15` fresh boards from clients never trained on, against a
  `0.70` bar fixed before the run, with the mix held to the same bar; **population** the `36`-board
  mix and the `15` held-out boards above; **kill criterion** numeric, below; **cost** measured,
  below; **learning-path check** EXP-019's probe curve says `256` warm-started steps move a read, and
  EXP-022's four `256`-step segments plus EXP-023's `256`-step arm are the throughput evidence - and
  EXP-023's arm reached the bar in exactly this budget, so a shortfall here is attributable to the
  axis rather than to the step count.
- Arms and controls: **one arm, one control, no selection.**
  Arm: `train_m2_stream.py --corpus v4r --model accuracy --component-capacity 0 --steps 256
  --seed 20261026 --learning-rate .001 --capture-max-side 512 --evaluate-every 128
  --development-groups 8 --wall-seconds 1300 --checkpoint-every 64 --init-weights-from
  runs/exp022-fit-4 --admission runs/exp024-profile`, under `scripts/run_bounded.py` with the
  declared budgets. Control: `reader_trial_read.py --plan --trial EXP-024`'s untrained control on the
  same `15` boards and seed; its `f1_at_zero` must reproduce EXP-022's `0.086448` exactly.
- Gates and thresholds: `corpus_valid`, `run_complete`, `label_integrity`, `population_identity`,
  `exclusion_budget` as in EXP-022, plus **`appearance_identity`** with six checks that fail the
  verdict if any fails: the corpus is `v4r` in both the arguments and the recovery contract; every
  ledger row carries an `ink_draw` whose `pool_sha256` equals the live pool and whose colours are
  members; the axis is exercised (more than one distinct ink palette and at least `0.5` of the rows
  differ from their client's own palette); the trained clients are exactly the twenty training
  clients; no development client appears in the ledger; and the run used exactly `256` steps. The
  read's own `label_integrity`, `population_identity`, `run_complete` and `exclusion_budget` are
  unchanged, and `0` exclusions are expected on both populations. The sweep, the `0.70` bar and the
  label-free rule are EXP-022's, unchanged.
- **Verdict rule (the one this card was priced with):** `pass` **iff the training-mix population and
  the held-out population both hold `f1_at_zero >= 0.70`**. Retention is a deciding gate, not a
  reported side number (`retention`): a held-out pass with a mix below the bar is `transfer-only`, a mix pass with
  a held-out below the bar is `fit-only`, both below is `neither`, and any failed gate `refused`.
  Every number in the rule is F1 at the fixed `0.0` crossing; the swept figures are reported but do
  not decide.
- **Expected outcome, written before the run:** `pass` - **held-out `0.71` (declared range
  `0.68`-`0.75`) and mix `0.70` (declared range `0.67`-`0.74`)**. The card expects a narrow pass:
  removing the client's own inks should stop occupancy depending on colour, but at `256` steps the
  mix is expected to give back part of EXP-022's `0.777297`. Explicitly falsifiable: a held-out
  below `0.70` makes this `fit-only` or `neither` and says randomization is too blunt at this
  budget; a mix below `0.70` with a held-out above it makes this `transfer-only` and says the arm
  trades retention for transfer. The prediction is *not* "some learning happens": both populations
  must cross the bar or the card fails.
- Kill: **numeric** - any population below `0.70`, any failed gate, or any exclusion above
  `0` on the deciding populations kills the pass and the verdict says which term failed. A
  `refused` read is not a result and the arm is re-run, never reinterpreted.
- Cost: **declared, from EXP-023's measured receipts** - profile `600` s, fit `1,600` s, read
  `1,200` s: **`3,400` s declared, about `585` s expected** (`82.032` + `456.442` + `46.175`
  measured for the identical shape). Disk: **`<= 0.35` GiB retained** for one `256`-step arm plus
  the profile, with rolling snapshots retired after the read under a receipted inventory (V-239) and
  every checkpoint, ledger and receipt kept.
- Reproduce: the profile, the arm and the read are `scripts/run_bounded.py` jobs whose receipts are
  `runs/exp024-profile-job.json`, `runs/exp024-fit-job.json` and `runs/exp024-read-job.json`; the
  report is `runs/exp024-read.json` and its committed aggregate is
  `docs/evidence/exp024-appearance/result.json`.



### Result (2026-11-21) - `neither`, explanation `ink-randomization-costs-more-than-it-buys`

*Recorded after the declared read at clean head `c981ee2`. The card body above is the
pre-registration and stays unedited; the expectations it declared are compared below.*

- **Verdict of record: `neither`.** At the fixed `0.0` crossing the training mix reads
  **`0.605918`** and the held-out clients **`0.675127`**, both below the pre-registered `0.70`, so
  the both-populations rule fails on both terms and the card's stated reading applies verbatim:
  "randomization at this budget costs more than it buys". Checkpoint
  `466a4ed387a1f3c47ce9f28ab46da137e4cad3e413e77049dc0fec4bfbcf8094` at catalogue
  `34e7a7b8157fd0f7a2a1706e9011fbf6d73a6126321cf250f5318e365c6988b3`; `256` steps on corpus
  `v4r` warm-started from EXP-022's weights (`b1233bca...`); `0` exclusions on both populations; all
  six gates pass. The aggregate is committed at `docs/evidence/exp024-appearance/result.json`.
- **The declared triad.**

| population | cases | known cells | F1 @ 0.0 | best swept (threshold) | label-free per board |
| --- | --- | --- | --- | --- | --- |
| training mix (deciding, second term) | 36 | 7,200 | **0.605918** | 0.690096 (1.00) | 0.480523 |
| held-out clients (deciding) | 15 | 3,000 | **0.675127** | 0.719486 (1.00) | 0.577823 |
| control (untrained, same seed) | 15 | 3,000 | 0.086448 | 0.158171 | 0.143293 |

- **The arithmetic that decides pass/fail.** `0.605918 - 0.70 = -0.094082` for the mix and
  `0.675127 - 0.70 = -0.024873` for the held-out population, so **neither term holds** and the rule
  returns `neither`. The swept crossings are close but do not decide: mix `0.690096 - 0.70 =
  -0.009904`, held-out `0.719486 - 0.70 = +0.019486`. Had the card pre-registered the swept
  crossing it would read `transfer-only`; it pre-registered `0.0` and the verdict is `neither`, and
  that is the number reported. Counts: mix TP `901`, FP `1,107`, FN `65` over `966` occupied cells
  of `7,200` (prevalence `0.134167`); held-out TP `532`, FP `464`, FN `48` over `580` of `3,000`
  (prevalence `0.193333`). The held-out clients separately: `console_tv_v4` `0.620545` (TP `148`,
  FP `149`, FN `32`), `mobile_dark_v4` `0.711281` (TP `186`, FP `147`, FN `4`), `mobile_light_v4`
  `0.687500` (TP `198`, FP `168`, FN `12`) - one of three clears the bar on its own.
- **The pre-registered expectation, and how the result compares to it.** The card declared `pass`
  with held-out `0.71` (range `0.68`-`0.75`) and mix `0.70` (range `0.67`-`0.74`). Both measured
  figures fall **below their declared ranges**, not merely below the bar, so the prediction was
  falsified in the direction the card named as `neither`: the axis costs the mix more than it buys
  and the held-out gain is not yet enough to pay for it. Relative to the transfer baseline the
  held-out population did improve - `0.675127 - 0.637138 = +0.037989` over EXP-022 on the identical
  `15` boards - but `+0.037989` does not clear a fixed bar, and it is `0.158331` below EXP-023's
  trained-on-the-test-clients upper bound (`0.675127 - 0.833458`). The mix fell by `0.171379`
  (`0.605918 - 0.777297`) against EXP-022's own mix.
- **The control reproduces EXP-022 exactly.** `0.086448` at `0.0`, `0.158171` swept, `0.143293`
  label-free - identical to EXP-022 and EXP-023, so seed, config and instrument are unchanged and
  the difference is the axis plus the budget.
- **`appearance_identity`, measured.** The gate's six checks are green with the detail "corpus v4r;
  `256` drawings; `256` distinct ink palettes; randomized fraction `1.0`": the corpus is `v4r` in
  both arguments and recovery contract, every ledger row's `ink_draw.pool_sha256` equals the live
  pool (`aeeb397b...`) and every colour is a member, the axis was exercised in all `256` rows, the
  trained clients are exactly the twenty training clients, no development client appears in the
  ledger, and the run used exactly `256` steps. The pool adds no development-only colour, so no
  held-out appearance was introduced.
- **Coverage.** Held-out exactness is `0.0` at every declared floor; coverage is `1.0` (`15` boards),
  `0.866667` (`13`), `0.6` (`9`), `0.333333` (`5`), `0.133333` (`2`), `0` and `0` at `2.0` and
  `3.0` px. The mix's board-exact rate is `0.0`. Exposure alone is therefore not producing a
  deployment-grade read even where the cell F1 is closest.
- **Cost, against the declared ceilings.** Profile `85.045` s (`600` declared), fit `559.692` s
  against `1,600` (step loop `521.620` s, `256` steps at `2.038` s each), read `45.186` s against
  `1,200`. Measured total `689.923` s of the declared `3,400` s (`20.3%`); peak job commit
  `1,051,287,552` B in the fit and `620,920,832` B in the read.
- **Retained disk: `0.1519` GiB measured (`163,118,213` B)** across `runs/exp024-fit` and
  `runs/exp024-profile`, inside the declared `<= 0.35` GiB. Rolling snapshots were retired after the
  read under `runs/space-retire-exp024-r1.json` (`12` files, `555,849,045` B, each with its sha256),
  keeping every checkpoint, ledger, receipt, code archive and probe. The tree measures `35.617` GiB
  by unique apparent bytes (`35.96` GiB by `du --block-size=1`), under the `36` GiB ceiling.
- **The interruptions, and why the fit of record is a fresh run.** The first fit was killed by this
  session's `295` s command cap at step `134`, leaving `runs/exp024-fit-job.json` as `running` with
  no summary (V-241). Two receipted resume attempts failed on the trainer's admission model - the
  first because a resumed segment must carry the profile's warm-start declaration, the second
  because the trainer refuses `--resume-from` together with `--init-weights-from` - so the arm was
  re-run from step zero in the background as `runs/exp024-fit-r5-job.json` (`passed`, `256/256`,
  `559.692` s) at the same clean head and the same catalogue. The killed attempt's steps are
  reproduced by the final run's deterministic stream; its directory was retired and its receipt is
  kept. The read is `runs/exp024-read-job.json` (`passed`, `45.186` s) with no interruption.
- **Comparability.** This is the campaign's first genuine transfer measurement under appearance
  randomization: the arm trained on the twenty training clients only, so the held-out figure is not
  an upper bound. It is directly comparable to EXP-022's `0.637138` (same `15` boards, same
  instrument, no training on those clients) and to EXP-023's `0.833458` only as an upper bound.
  No claim is made about real screenshots, the complete state, the type head or clients outside the
  admitted population.
- **Reading it.** The axis is not inert - the held-out population gains `+0.037989` over the
  untrained-appearance baseline - but at `256` steps it costs the mix `0.171379` and leaves both
  terms short of the bar, while `256` distinct randomized palettes across `256` drawings show the
  axis was fully exercised. The next card therefore separates the two remaining explanations
  rather than retiring the direction: **EXP-025** continues the same axis to `1,024` steps
  warm-started from this checkpoint, with the identical populations, rule and bar; if both terms
  still miss at `1,024`, the axis is retired as too blunt for this reader rather than
  under-trained. It is priced in [CONTINUATION_STATE.md](CONTINUATION_STATE.md).



## EXP-025 - appearance-randomized training at the full budget: does 1,024 steps clear both bars?

*Entered 2026-11-21 before any EXP-025 receipt exists. It replaces no card: EXP-024 keeps its
`neither` verdict at `256` steps, and this card asks the question that verdict left - whether the
axis is under-trained or too blunt.*

- Hypothesis: **the `256`-step shortfall is budget, not axis.** EXP-024's randomized-ink arm read
  `0.605918` on the mix and `0.675127` on the held-out clients at the fixed `0.0` crossing, with
  both best-swept crossings within `0.02` of the bar and `256` distinct palettes exercising the
  axis fully. Continuing the same axis to `1,024` steps, warm-started from EXP-024's checkpoint,
  should lift both populations over `0.70`. If it does not, the axis is retired rather than
  extended again: this is the declared last arm for ink randomization.
- Comparability: the read side is EXP-022/023/024's instrument unchanged, so the held-out figure is
  directly comparable to `0.637138` (EXP-022), `0.833458` (EXP-023, upper bound) and `0.675127`
  (EXP-024). The arm never trains on a held-out client, so it is a transfer measurement, not an
  upper bound. It differs from EXP-024 only in the step budget and the warm start from EXP-024's
  weights; the corpus, ink axis, seed, learning rate, populations, bar and rule are identical.
- Population: **read side unchanged** - the training-mix probe of `36` boards, the deciding
  held-out split of `15` boards over `console_tv_v4` (`13.033` px), `mobile_dark_v4` (`16.000` px)
  and `mobile_light_v4` (`14.933` px), the untrained control on the same `15` boards, the same
  `10` px admission rule and the same `0.70` bar. **Training stream:** corpus `v4r` for `1,024`
  steps - the v4b admitted space's ordinary training split (twenty clients), each drawing's seven
  piece inks and one garbage ink drawn from the pool's exact colours under
  `(seed*2654435761) ^ (group_index*40503271) ^ (view*1000003) ^ 1598732974`, pool digest
  `aeeb397b3671e7360af134a14817aa839be86ebb001db22a62c4655fffc92d63`. The arm is a fresh `1,024`-step
  run warm-started from `runs/exp024-fit` (`466a4ed3...`), **not a resume**, because V-241 records
  that the trainer cannot both resume a run and satisfy a warm-start profile; the deterministic
  stream and the saved initial weights make that equivalent to continuing the trajectory.
- Catalogue at entry: `34e7a7b8157fd0f7a2a1706e9011fbf6d73a6126321cf250f5318e365c6988b3`, and
  every receipt for this card carries it - unchanged from EXP-024, because this card changes no
  catalogued source (`scripts/reader_trial_read.py` is not in the catalogue's source snapshot).
- Admission: committed `docs/corpus-v4b-audit.json` reports `corpus-valid` with
  `population.admitted` true; one arm and one control, no lever flag; a warm start accepted only
  when architecture, config, curriculum, seed and learning rate match. The seven DIRECTION section
  2 answers: **mechanism** the existing dense read, with the training stream's ink distribution
  randomized and nothing else; **information** the same generated boards, no label source added, and
  the pool adds no development-only colour; **generalization** measured on `15` fresh boards from
  clients never trained on, with the mix held to the same bar; **population** the `36`-board mix and
  the `15` held-out boards above; **kill criterion** numeric, below; **cost** measured, below;
  **learning-path check** EXP-019's probe curve and EXP-022's `1,024`-step mix (`0.777297`) show a
  `1,024`-step budget is enough to fit the mix, while EXP-024's `256` steps are the measured lower
  bound for this axis - the two bracket the declared budget.
- Arms and controls: **one arm, one control, no selection.**
  Arm: `train_m2_stream.py --corpus v4r --model accuracy --component-capacity 0 --steps 1024
  --seed 20261026 --learning-rate .001 --capture-max-side 512 --evaluate-every 128
  --development-groups 8 --wall-seconds 2500 --checkpoint-every 128 --init-weights-from
  runs/exp024-fit --admission runs/exp025-profile`, under `scripts/run_bounded.py` with the
  declared budgets. Control: the untrained reader on the same `15` boards and seed; its
  `f1_at_zero` must reproduce EXP-022's `0.086448` exactly.
- Gates and thresholds: `corpus_valid`, `run_complete`, `label_integrity`, `population_identity`,
  `exclusion_budget` as in EXP-022, plus **`appearance_identity`** with its six checks (corpus `v4r`
  in arguments and recovery contract; every ledger row's pool digest equal to the live pool and
  every colour a member; more than one distinct palette and at least `0.5` of rows differing from
  their client's own; the twenty training clients exactly; no development client; exactly `1,024`
  steps). The sweep, the `0.70` bar and the label-free rule are EXP-022's, unchanged.
- **Verdict rule:** `pass` **iff the mix and the held-out population both hold
  `f1_at_zero >= 0.70`**; a held-out pass with a mix below is `transfer-only`, a mix pass with a
  held-out below is `fit-only`, both below is `neither`, and any failed gate `refused`. The rule is
  `retention`, a deciding gate rather than a reported side number.
- **Expected outcome, written before the run:** `pass` - **mix `0.72` (declared range
  `0.69`-`0.75`) and held-out `0.71` (declared range `0.68`-`0.74`)**. The `1,024`-step budget is
  expected to recover most of EXP-024's mix cost and add a little held-out transfer. Explicitly
  falsifiable: both below the bar at `1,024` retires the ink-randomization axis under this card's
  own decision line; a mix below with a held-out above says the axis trades retention for transfer
  and prices a mixed axis (client ink on part of the stream) as EXP-026.
- Kill: **numeric** - any population below `0.70`, any failed gate, or any exclusion above `0` on the
  deciding populations kills the pass; `neither` retires the axis, `transfer-only` keeps it only via
  a mixed-axis card.
- Cost: **declared from EXP-024's measured `2.038` s per step** - profile `600` s, fit `2,600` s,
  read `1,200` s: **`4,400` s declared, about `2,170` s expected** (`85` + `2,130` + `45`).
- Disk: **`<= 0.35` GiB retained** for the arm and its profile after the rolling snapshots are
  retired under a receipted inventory; every checkpoint, ledger and receipt is kept.
- Decision: `pass` keeps ink randomization as the transfer mechanism and moves to a corpus-wide
  arm; `transfer-only` prices EXP-026 as the mixed axis (client ink kept on part of the stream);
  `fit-only` or `neither` **retires the appearance axis** for this reader and sends the direction to
  the next candidate in DIRECTION section 3 rather than another budget extension.
- Reproduce: receipts `runs/exp025-profile-job.json`, `runs/exp025-fit-job.json`,
  `runs/exp025-read-job.json`; report `runs/exp025-read.json`; aggregate
  `docs/evidence/exp025-appearance-1024/result.json`.



### Result (2026-11-21) - `fit-only`, explanation `randomization-fits-without-transferring`

*Recorded after the declared read at clean head `e0318e4`. The card body above is the
pre-registration and stays unedited; the expectations it declared are compared below.*

- **Verdict of record: `fit-only`.** The full-budget arm holds the training mix at **`0.738501`**
  (bar `0.70`) and leaves the held-out clients at **`0.656552`** (bar `0.70`), so exactly one term
  of the both-populations rule fails and the decision returns `fit-only`. Checkpoint
  `c60bb7e815c1ef5972ec1f31059f589718409b413d1b1b54c23bff4485e912bd` at catalogue
  `34e7a7b8157fd0f7a2a1706e9011fbf6d73a6126321cf250f5318e365c6988b3`; `1,024` steps on corpus
  `v4r` warm-started from EXP-024's weights (`466a4ed3...`); `0` exclusions on both populations; all
  six gates pass. The aggregate is committed at
  `docs/evidence/exp025-appearance-1024/result.json`.
- **The declared triad.**

| population | cases | known cells | F1 @ 0.0 | best swept (threshold) | label-free per board |
| --- | --- | --- | --- | --- | --- |
| training mix (deciding) | 36 | 7,200 | **0.738501** | 0.756627 (0.85) | 0.607109 |
| held-out clients (deciding) | 15 | 3,000 | **0.656552** | 0.675074 (0.45) | 0.573306 |
| control (untrained, same seed) | 15 | 3,000 | 0.086448 | 0.158171 | 0.143293 |

- **The arithmetic that decides pass/fail.** Mix `0.738501 - 0.70 = +0.038501` (holding); held-out
  `0.656552 - 0.70 = -0.043448` (not holding), so the rule returns `fit-only` rather than `pass`.
  The swept crossings do not rescue it either: mix `0.756627 - 0.70 = +0.056627`, held-out
  `0.675074 - 0.70 = -0.024926`. Counts: mix TP `867`, FP `515`, FN `99` over `966` occupied cells
  of `7,200` (prevalence `0.134167`); held-out TP `476`, FP `394`, FN `104` over `580` of `3,000`
  (prevalence `0.193333`). Held-out by client: `console_tv_v4` `0.598058` (TP `154`, FP `181`,
  FN `26`), `mobile_dark_v4` `0.690476` (TP `174`, FP `140`, FN `16`), `mobile_light_v4`
  `0.686775` (TP `148`, FP `73`, FN `62`) - none clears the bar alone.
- **The pre-registered expectation, and how the result compares to it.** The card declared `pass`
  with mix `0.72` (range `0.69`-`0.75`) and held-out `0.71` (range `0.68`-`0.74`). The mix landed
  inside its range and above its point estimate; the held-out fell **below its declared floor** and
  `0.043448` short of the bar. The prediction was therefore half right in the direction the card
  named: the budget recovers the mix, and it does not buy transfer.
- **The transfer arithmetic, at the repository's own claim resolution.** Against EXP-024's `256`
  steps the mix gained `0.132583` (`0.738501 - 0.605918`) while the held-out **fell** `0.018575`
  (`0.656552 - 0.675127`), and against EXP-022's no-appearance baseline the held-out is
  `+0.019414` (`0.656552 - 0.637138`) - **below the `0.020` F1 claim floor**, so the honest reading
  is that the held-out population is statistically indistinguishable from the baseline that never
  saw randomized inks. EXP-023's upper bound remains `0.176906` above it
  (`0.656552 - 0.833458`), so the appearance channel is real but this lever does not reach it.
- **What the extra budget bought.** Four times the steps moved the mix `+0.132583` and the held-out
  `-0.018575`; the axis was exercised slightly more (`1,023` distinct palettes in `1,024` draws
  versus EXP-024's `256` in `256`), so the difference is not exposure. Fitting the randomized mix
  harder buys mix accuracy without a transferable invariant: the reader fits the randomized
  *distribution*, not the geometry underneath it.
- **The control reproduces EXP-022 exactly.** `0.086448` at `0.0`, `0.158171` swept, `0.143293`
  label-free, identical to EXP-022/023/024.
- **`appearance_identity`, measured.** Six checks green with the detail "corpus v4r; `1,024`
  drawings; `1,023` distinct ink palettes; randomized fraction `1.0`": corpus `v4r` in arguments
  and recovery contract, every ledger row's pool digest equal to the live pool and every colour a
  member, the axis exercised in every row, exactly the twenty training clients, no development
  client, exactly `1,024` steps. The warm start is EXP-024's saved weights (`466a4ed3...`), so the
  arm differs from EXP-024 only in step budget.
- **Coverage.** Held-out exactness is `0.0` at every declared floor; coverage is `1.0` (`15`
  boards), `0.466667` (`7`), `0.466667` (`7`), `0.333333` (`5`), `0.133333` (`2`), `0.133333`
  (`2`) and `0.066667` (`1`) at `3.0` px. The mix's board-exact rate is `0.0`. Cell F1 above the
  bar on the mix still does not produce a deployment-grade read.
- **Cost, against the declared ceilings.** Profile `82.664` s (`600` declared), fit `2,117.425` s
  against `2,600` (step loop `2,077.688` s, `1,024` steps at `2.029` s each), read `47.290` s
  against `1,200`. Measured total `2,247.379` s of the declared `4,400` s (`51.1%`); peak job
  commit `1,082,212,352` B in the fit and `959,602,688` B in the profile.
- **Retained disk: `0.1561` GiB measured (`167,635,145` B)** across `runs/exp025-fit` and
  `runs/exp025-profile`, inside the declared `<= 0.35` GiB. Rolling snapshots were retired after the
  read under `runs/space-retire-exp025-r1.json` (`20` files, `926,415,688` B, each with its
  sha256), keeping every checkpoint, ledger, receipt, code archive and probe. The tree measures
  `33.273` GiB by unique apparent bytes (`33.62` GiB by `du --block-size=1`), under the `36` GiB
  ceiling; space was made before the arm by retiring the pre-v4 pilot rolling snapshots under
  `runs/space-retire-pilots-r1.json` (`128` files, `5.86` GB apparent, `2.5` GiB unique).
- **Decision taken.** The card's Decision line maps `fit-only` to retiring the appearance axis, and
  that is the reading recorded here: **pure per-drawing ink randomization is retired as a transfer
  mechanism** for this reader, at two exercised budgets (`256` and `1,024` steps) and with the
  held-out population indistinguishable from baseline. The operator rule for this run also priced
  a mixed-axis card when only the held-out misses, so **EXP-026 is priced** in
  [CONTINUATION_STATE.md](CONTINUATION_STATE.md) as the mixed axis - client ink kept on a declared
  half of the stream - but it is **not implemented**, and the pure form is not extended again.
- **Comparability.** The read instrument, populations, bar and rule are EXP-022's, unchanged, so
  the held-out figure is directly comparable to `0.637138` (EXP-022), `0.675127` (EXP-024) and
  `0.833458` (EXP-023, upper bound). No claim is made about real screenshots, the complete state,
  the type head or clients outside the admitted population.
- **Reading it.** Two budgets, full axis exercise, `0.738501` mix against `0.656552` held-out: the
  randomized stream teaches the reader to fit randomized appearance rather than to generalize over
  it. The appearance channel itself is not retired - EXP-023 measured it at `0.833458` when the
  deciding clients were in the stream - only this way of training toward it.



## EXP-026 - the mixed appearance axis: half the client's ink, half the pool, at full budget

*Entered 2026-11-21 before any EXP-026 receipt exists. It replaces no card: EXP-024 and EXP-025 keep
their verdicts, and this card tests the one appearance-stream variant they leave open.*

- Hypothesis: **pure randomization fails because it removes the distribution the reader can fit, not
  because ink does not matter.** EXP-025 held the mix at `0.738501` and left the held-out at
  `0.656552`; a mixed stream - a seeded half of the drawings keep the drawing client's own ink, the
  other half draw the admitted pool - should keep the mix at or above `0.70` while retaining enough
  invariance pressure to move the held-out population toward `0.70`. This is the last
  appearance-stream arm: if it also misses the held-out bar, the channel is retired and the open
  question becomes a capacity or objective bound.
- Comparability: the read side is EXP-022/023/024/025's instrument unchanged, so the held-out
  figure is directly comparable to `0.637138` (EXP-022), `0.675127` (EXP-024), `0.656552`
  (EXP-025) and `0.833458` (EXP-023, upper bound). The arm never trains on a held-out client, so it
  is a transfer measurement.
- Population: **read side unchanged** - the training-mix probe of `36` boards, the deciding held-out
  split of `15` boards over `console_tv_v4` (`13.033` px), `mobile_dark_v4` (`16.000` px) and
  `mobile_light_v4` (`14.933` px), the untrained control on the same `15` boards, the same `10` px
  admission rule and the same `0.70` bar.
- **The declared mixed axis.** Corpus `v4m`: the v4b admitted space's ordinary training split (twenty
  clients), `1,024` steps, warm-started from `runs/exp025-fit`
  (`c60bb7e815c1ef5972ec1f31059f589718409b413d1b1b54c23bff4485e912bd`). Each drawing's mode is a
  seeded coin, `random.Random((seed*2246822519) ^ (group_index*40503271) ^ (view*1000003) ^
  2246822519).random() < 0.5`: **client mode** keeps the drawing client's own (already jittered)
  palette, **pool mode** draws seven distinct piece inks and one garbage ink from the admitted pool
  under `(seed*2654435761) ^ (group_index*40503271) ^ (view*1000003) ^ 1598732974`, in the pool's
  exact colours. Pool digest
  `aeeb397b3671e7360af134a14817aa839be86ebb001db22a62c4655fffc92d63`; the pool contains no colour
  absent from the training clients' own palettes. Every drawing records
  `ink_draw = {mode, pieces, garbage, pool_sha256}`, and at the run seed the stream's `48` slots give
  a measured pool-drawn fraction of **`0.4668`** over `1,024` draws (`478` pool, `546` client).
- Catalogue at entry: `e9f32ef903e0e796a2d21eb6fa5f3bed0d26f59fd492a4572390e0a3e34c6b05`, and every receipt for this card carries it.
- Admission: committed `docs/corpus-v4b-audit.json` reports `corpus-valid` with
  `population.admitted` true; one arm and one control, no lever flag; a warm start accepted only
  when architecture, config, curriculum, seed and learning rate match. The seven DIRECTION section 2
  answers: **mechanism** the existing dense read, with the training stream's ink distribution mixed
  and nothing else; **information** the same generated boards, no label source added, no
  development-only colour in the pool; **generalization** measured on `15` fresh boards from clients
  never trained on, with the mix held to the same bar; **population** the `36`-board mix and the
  `15` held-out boards above; **kill criterion** numeric, below; **cost** measured, below;
  **learning-path check** EXP-022's `1,024`-step mix (`0.777297`) shows the budget fits the mix,
  EXP-025 shows the same budget with randomized ink fits it to `0.738501`, and EXP-024/025 show the
  held-out population does not follow, so this arm brackets the one remaining composition question.
- Arms and controls: **one arm, one control, no selection.**
  Arm: `train_m2_stream.py --corpus v4m --model accuracy --component-capacity 0 --steps 1024
  --seed 20261026 --learning-rate .001 --capture-max-side 512 --evaluate-every 128
  --development-groups 8 --wall-seconds 2500 --checkpoint-every 128 --init-weights-from
  runs/exp025-fit --admission runs/exp026-profile`, under `scripts/run_bounded.py` with the declared
  budgets. Control: the untrained reader on the same `15` boards and seed; its `f1_at_zero` must
  reproduce EXP-022's `0.086448` exactly.
- Gates and thresholds: `corpus_valid`, `run_complete`, `label_integrity`, `population_identity`,
  `exclusion_budget` as in EXP-022, plus **`appearance_identity`** with its six checks, now
  mode-aware: the corpus is `v4m` in arguments and recovery contract; every row's pool digest equals
  the live pool and every pool-mode colour is a member; every client-mode row carries exactly the
  client draw's own palette; the pool-drawn fraction lies in `[0.45, 0.55]` with more than one
  distinct palette; exactly the twenty training clients; no development client; exactly `1,024`
  steps. The sweep, the `0.70` bar and the label-free rule are EXP-022's, unchanged.
- **Verdict rule:** `pass` **iff the mix and the held-out population both hold
  `f1_at_zero >= 0.70`**; a held-out pass with a mix below is `transfer-only`, a mix pass with a
  held-out below is `fit-only`, both below is `neither`, any failed gate `refused`. The rule is
  `retention`, a deciding gate rather than a reported side number.
- **Expected outcome, written before the run:** `fit-only` - **mix `0.74` (declared range
  `0.71`-`0.77`) and held-out `0.66` (declared range `0.63`-`0.69`)**. Keeping half the client ink is
  expected to preserve the mix and not to buy transfer, because the held-out clients' ink is absent
  from the stream either way. A `pass` would falsify that reading and keep the appearance-stream
  channel open; `neither` would say the mixed composition costs the mix too and closes the channel
  even more firmly.
- Kill: **numeric** - any population below `0.70`, any failed gate, or any exclusion above `0` on the
  deciding populations kills the pass; a `refused` read is not a result and the arm is re-run, never
  reinterpreted.
- Cost: **declared from EXP-025's measured `2.029` s per step** - profile `600` s, fit `2,600` s,
  read `1,200` s: **`4,400` s declared, about `2,250` s expected** (`83` + `2,120` + `47`).
- Disk: **`<= 0.35` GiB retained** for the arm and its profile after the rolling snapshots are
  retired under a receipted inventory; every checkpoint, ledger and receipt is kept.
- Decision: `pass` keeps the appearance-stream channel and prices a follow-on arm (the mixed axis at
  a wider pool or on a second held-out family); `transfer-only` prices the same follow-on with the
  mix repaired; **`fit-only` or `neither` retires the appearance-stream channel and restates the
  open question as a capacity or objective bound**, with EXP-027 priced as the discriminating
  instrument: score the same checkpoint's `15` held-out boards twice under a paired appearance
  intervention (own ink versus a single training client's palette), so a jump of `>= 0.02` F1 says
  appearance is still the lever while a flat result says it is not.
- Reproduce: receipts `runs/exp026-profile-job.json`, `runs/exp026-fit-job.json`,
  `runs/exp026-read-job.json`; report `runs/exp026-read.json`; aggregate
  `docs/evidence/exp026-mixed-axis/result.json`.


### Result (2026-11-21) - `fit-only`, explanation `the-mix-returns-and-the-held-out-does-not-move`

*Recorded after the declared read at clean head `26f6cb6`. The card body above is the
pre-registration and stays unedited; the expectations it declared are compared below.*

- **Verdict of record: `fit-only`.** The mixed stream holds the training mix at **`0.82397`**
  (`+0.12397` over the `0.70` bar) and leaves the held-out clients at **`0.656766`**
  (`-0.043234`), so exactly one term of the both-populations rule fails and the decision returns
  `fit-only`. Checkpoint
  `a9fcba2c124b6bb1ab6bdc6954b97553bb30ec2febff45737a939214816e9450` at catalogue
  `e9f32ef903e0e796a2d21eb6fa5f3bed0d26f59fd492a4572390e0a3e34c6b05`; `1,024` steps on corpus
  `v4m` warm-started from EXP-025's weights (`c60bb7e8...`); `0` exclusions on both populations;
  all six gates pass. The aggregate is committed at
  `docs/evidence/exp026-mixed-axis/result.json`.
- **The declared triad.**

| population | cases | known cells | F1 @ 0.0 | best swept (threshold) | label-free per board |
| --- | --- | --- | --- | --- | --- |
| training mix (deciding) | 36 | 7,200 | **0.82397** | 0.828194 (0.45) | 0.654237 |
| held-out clients (deciding) | 15 | 3,000 | **0.656766** | 0.686109 (-0.55) | 0.603497 |
| control (untrained, same seed) | 15 | 3,000 | 0.086448 | 0.158171 | 0.143293 |

- **The arithmetic that decides pass/fail.** Mix `0.82397 - 0.70 = +0.12397` (holding); held-out
  `0.656766 - 0.70 = -0.043234` (not holding), so the rule returns `fit-only` rather than `pass`.
  The swept crossings do not rescue it either: mix `0.828194 - 0.70 = +0.128194`, held-out
  `0.686109 - 0.70 = -0.013891` - closer than EXP-025's swept miss of `0.024926`, but still short.
  Counts: mix TP `880`, FP `290`, FN `86` over `966` occupied cells of `7,200` (prevalence
  `0.134167`); held-out TP `398`, FP `234`, FN `182` over `580` of `3,000` (prevalence
  `0.193333`). Held-out by client: `console_tv_v4` `0.631579` (TP `114`, FP `67`, FN `66`),
  `mobile_dark_v4` **`0.734597`** (TP `155`, FP `77`, FN `35`) - the only one of the three above
  the bar - and `mobile_light_v4` `0.601399` (TP `129`, FP `90`, FN `81`).
- **The pre-registered expectation, and how the result compares to it.** The card declared
  `fit-only` with mix `0.74` (range `0.71`-`0.77`) and held-out `0.66` (range `0.63`-`0.69`). The
  verdict matched exactly and the held-out landed inside its range: `0.003234` below the declared
  point and `0.026766` above its floor. The mix landed **above** its range (`+0.08397` over the
  point, `+0.05397` over the ceiling), and that excess is not a clean composition effect: this arm
  continues EXP-025's `1,024` steps with a second `1,024` on a distribution closer to the read
  population, so the mix carries warm-start and budget stock EXP-025's `0.738501` does not. The
  mix was never the discriminating term; the held-out was.
- **The transfer arithmetic, at the repository's own claim resolution.** Against EXP-025's held-out
  `0.656552` the mixed stream is `+0.000214` - flat, three orders of magnitude below the `0.020`
  F1 claim floor. Against EXP-022's no-appearance baseline `0.637138` it is `+0.019628`, which is
  `0.000372` **below** the `0.020` floor, so the deciding population is indistinguishable from the
  baseline that never saw randomized inks. Against EXP-023's upper bound `0.833458` it is
  `-0.176692`. Per-client deltas against EXP-025: `console_tv_v4` `+0.033521`,
  `mobile_dark_v4` `+0.044121`, `mobile_light_v4` `-0.085376` - two small gains and one large loss,
  which is client-level noise rather than a transfer trend.
- **What the mixed axis bought, and what it did not.** Keeping half the client ink restored and
  exceeded the mix, but the held-out is unmoved. The composition hypothesis - that pure
  randomization failed because it removed the distribution the reader can fit, not because ink does
  not matter - is therefore **falsified in its productive form**: restoring that distribution did
  not restore transfer. The reader fits whatever ink distribution it is shown; stream appearance
  diversity is not the binding constraint on this reader at this budget.
- **The control reproduces EXP-022 exactly.** `0.086448` at `0.0`, `0.158171` swept, `0.143293`
  label-free, identical to EXP-022/023/024/025.
- **`appearance_identity`, measured.** Gate detail "corpus v4m; `1,024` drawings; `1,023` distinct
  ink palettes; pool-drawn fraction `0.4668`", six checks green: corpus `v4m` in arguments and
  recovery contract; every pool-mode row's digest equal to the live pool and every colour a member;
  every client-mode row carrying exactly the drawing's own palette; the mode coin **recomputed from
  the run seed**, so a relabeled row fails; the pool-drawn fraction inside `[0.45, 0.55]`; exactly
  the twenty training clients, no development client, exactly `1,024` steps. The pre-run
  measurement at the run seed was `478` pool / `546` client of `1,024` draws.
- **Coverage.** Held-out exactness is `0.0` at every declared floor; coverage is `1.0` (`15`
  boards), `0.4` (`6`), `0.266667` (`4`) and `0.066667` (`1`) at `1.0`/`1.5`, with `0.0` boards at
  `2.0`/`3.0` px. The mix's board-exact rate is `0.0`. The highest cell F1 in this programme still
  does not produce a deployment-grade whole-board read.
- **Cost, against the declared ceilings.** Profile `96.348` s (`600` declared), fit `2,254.717` s
  against `2,600` (step loop `2,214.154` s, `1,024` steps at `2.1623` s each), read `50.558` s
  against `1,200`. Measured total `2,401.623` s of the declared `4,400` s (`54.58%`); peak job
  commit `1,108,623,360` B in the fit, `957,624,320` B in the profile and `614,051,840` B in the
  read.
- **Interruption.** The first read admission, `runs/exp026-read-job.json`, was refused by the
  supervisor at `0.165` s (V-030: the child executable was passed as a relative forward-slash
  path); no child ran and no artifact was written, so the scored read is
  `runs/exp026-read-job-r2.json` (`passed`, `50.558` s). Both receipts are kept.
- **Retained disk: `0.1562` GiB measured (`167,726,002` B)** across `runs/exp026-fit` and
  `runs/exp026-profile`, inside the declared `<= 0.35` GiB. Rolling snapshots were retired after
  the read under `runs/space-retire-exp026-r1.json` (`20` files, `926,415,688` B, each with its
  sha256). The retired byte total is identical to EXP-025's because both arms wrote the same
  architecture on the same `128`-step schedule; the sha256 sets are disjoint. The tree measures
  `33.430` GiB by unique apparent bytes (`33.78` GiB by `du --block-size=1`),
  under the `36` GiB ceiling.
- **Decision taken: the appearance-stream channel is retired.** Neither composition failed
  narrowly: pure per-drawing randomization (EXP-024 at `256` steps, EXP-025 at `1,024`) and now the
  mixed axis each hold or exceed the mix and leave the held-out at the no-appearance baseline. The
  appearance channel is **not** retired as information - EXP-023 measured `0.833458` when the
  deciding clients were in the stream - but **composing the training stream's ink is closed as a
  lever for this reader at this budget**. The open question is restated as a **capacity or
  objective bound**: with appearance composition exhausted, the held-out gap is either the model's
  capacity to represent client-specific geometry from pixels at `1,024` steps, or the objective's
  target. `EXP-027` below is priced as the discriminating instrument.
- **`EXP-027`, priced from these receipts and not written or run.** A **paired ink-intervention
  read** on the frozen EXP-026 checkpoint: score each of the `15` held-out boards twice - once
  rendered with its client's own ink and once with a single training client's palette held fixed -
  with each pair differing in ink only. Declared reading: a `>= 0.02` F1 jump from own ink to
  training ink says appearance is still the lever and the stream composition was the wrong
  instrument; a flat result says the deficit is not appearance at all. Price: `600` s profile +
  `0` s fit (nothing is trained) + `1,200` s read = **`1,800` s declared, about `130` s expected**
  (`~90` s profile, `~40` s read of `45` boards), disk `<= 0.02` GiB. It needs its own `TRIALS`
  entry and a `paired_identity` gate: each pair differs in ink only, no duplicate renders, same
  board geometry, same `15` boards and the same `0.70` bar.
- **Comparability.** The read instrument, populations, bar and rule are EXP-022's, unchanged, so
  the held-out figure is directly comparable to `0.637138` (EXP-022), `0.675127` (EXP-024),
  `0.656552` (EXP-025) and `0.833458` (EXP-023, upper bound). No claim is made about real
  screenshots, the complete state, the type head or clients outside the admitted population.


## EXP-027 - does appearance carry usable information? A paired ink intervention on the frozen EXP-026 checkpoint

*Entered 2026-11-21 before any EXP-027 receipt exists. It replaces no card: EXP-024, EXP-025 and
EXP-026 keep their verdicts, and this card asks the one question their retirements leave open, at
the price of a read rather than an arm.*

- Hypothesis: **the appearance stream failed as a training instrument, and the appearance channel
  still carries usable information.** EXP-023 measured `0.833458` when the deciding clients'
  appearance was in training, while EXP-026's held-out is `0.656766`, indistinguishable from the
  no-appearance baseline. If the held-out deficit is appearance, then changing only a board's eight
  ink colours to a palette the reader trained on must move the read by at least the repository's
  `0.02` F1 claim floor. Nothing is trained here: the EXP-026 checkpoint is frozen, so a large move
  says the held-out appearance is still the lever and the retired stream compositions were the
  wrong instrument, while a flat move says the deficit is not appearance at all and the
  appearance-information reading is refuted.
- Comparability: the read side is EXP-022-026's instrument unchanged - the same `15` held-out
  boards, the same `10` px admission rule, the same known-cell labels, the same checkpoint and the
  same seed - so the own-ink arm must reproduce EXP-026's held-out `0.656766` exactly. Every
  paired delta is within-board and within-population, and each intervention palette is fixed
  before the run.
- Population: **read side unchanged** - the `15` held-out boards over `console_tv_v4` (`13.033` px),
  `mobile_dark_v4` (`16.000` px) and `mobile_light_v4` (`14.933` px), `5` each, every one declared
  `held_out` and enumerated by the same committed sampler; `0` exclusions permitted. There is no
  training population and no untrained control reader: the source run is the frozen checkpoint
  `a9fcba2c124b6bb1ab6bdc6954b97553bb30ec2febff45737a939214816e9450` and its control `0.086448` is
  already recorded in EXP-026.
- Admission: the committed `docs/corpus-v4b-audit.json` reports `corpus-valid` with
  `population.admitted` true; one read, no arm and no lever flag; the source checkpoint's digest
  must equal the declared one before any board is scored. The seven DIRECTION section 2 answers:
  **mechanism** re-render the identical board with a different eight-ink palette and score the same
  read; **information** no new pixels, no new labels and no development-only colour in either
  palette; **generalization** the deciding boards are held-out clients and neither intervention
  palette is their own; **population** the `15` held-out boards above; **kill criterion** numeric,
  below; **cost** measured, below; **learning-path check** EXP-023 shows the channel is worth
  `+0.176692` when it is trained on, EXP-026 shows the stream compositions do not reach it, so this
  read separates "the wrong instrument" from "no information" for about `75` s.
- **The intervention, declared.** Each board is rendered three times with every appearance field
  held fixed except the seven piece inks and the garbage ink: **own** (the drawing client's own
  jittered palette, which must reproduce EXP-026's pixels and F1), **training_palette** (the
  unjittered `palette_v4` inks of `access_hc_v4`, first in sorted training order and alias-free,
  digest `53dac41084c9a0433a8cb3c6f3dbb96d21e9f33a0ddd124022e255697b228a40`), and
  **unseen_palette** (the unjittered inks of `stream_dark_v4`, first audit client, never trained or
  read, alias-free, digest
  `6ceeaaa43218b86bc0d23a659c8a21fc3ada3eefc09873fbfae84a6b749ae366`, a diagnostic that prices the
  "any palette change moves the read" contrast reading). The intervention is the sampler's declared
  `ink_override` record: refused outside the v4b space, refused together with the training pool
  axis, and accepted only with exactly seven `#rrggbb` piece inks plus one garbage ink. Board
  geometry, state digest, capture side, background, grid, frame, ghost style and every other
  appearance field are identical inside a pair, and the labels and known-cell count must be
  identical too, so a pair differs in ink only.
- Metric: the gate triad on each condition (`f1_at_zero`, best swept, label-free per board) plus
  the paired deltas; the deciding quantity is
  `training_palette.f1_at_zero - own.f1_at_zero`, with the unseen palette's delta reported as the
  declared diagnostic and never as the verdict.
- Gates and thresholds: `corpus_valid`, `run_complete` (source summary complete at `1,024` steps
  and checkpoint digest equal to the declared `a9fcba2c...`), `label_integrity` (`0` exclusions and
  `200` known cells per board), `population_identity` (the declared `15` held-out boards, disjoint
  from the training mix's clients), `exclusion_budget` (at most `10%`), and **`paired_identity`**
  with nine checks: `15` complete pairs; one state/world/layout/capture/size per pair; identical
  labels and known-cell counts; identical non-ink appearance; exact declared inks in both
  intervention arms and no override on the own arm; three distinct pixel digests per pair; `15`
  distinct boards per condition; the declared checkpoint in both the run and the source read; and
  the own arm reproducing the committed EXP-026 held-out F1 exactly.
- **Verdict rule:** `appearance-information` **iff
  `training_palette.f1_at_zero - own.f1_at_zero >= 0.02`**; below `0.02` is
  **`appearance-information-refuted`**, stated plainly as the appearance-information reading being
  refuted at this checkpoint, not as a budget story. Any failed gate is `refused` and is not a
  result.
- **Expected outcome, written before the run:** `appearance-information`, delta **`0.035`** (declared
  range `0.020`-`0.060`), with the own arm reproducing `0.656766` exactly. The card expects the
  held-out deficit to be partly appearance because EXP-023's upper bound sits `0.176692` above it; a
  refutation would say the retired stream compositions were not the only reason the channel is
  closed.
- Kill: **numeric** - a paired delta below `0.02` refutes the appearance-information reading, any
  failed gate or any exclusion kills the claim outright, and an own arm that does not reproduce
  `0.656766` exactly invalidates the instrument; a `refused` read is re-run, never reinterpreted.
- Cost: **declared from EXP-026's measured `50.558` s for `66` boards** (`0.766` s per board) -
  profile `600` s for `3` renders, read `1,200` s for `45` boards (`15` pairs x `3` conditions):
  **`1,800` s declared, about `75` s expected**. There is no fit budget because nothing is trained.
- Disk: **`<= 0.02` GiB retained** - the read report and its job receipts only; no weights, no
  snapshots and no rendered images on disk.
- Decision: `appearance-information` keeps the appearance channel open and prices the next arm as
  appearance-matched adaptation on the deciding clients, the one composition left untried;
  **`appearance-information-refuted` retires appearance as the explanation of the held-out deficit**
  and restates the open question as capacity or objective, with the next instrument a capacity read
  rather than another appearance arm. Either verdict updates the four direction entry points only
  if the direction moves.
- Reproduce: receipts `runs/exp027-profile-job.json`, `runs/exp027-read-job.json`; report
  `runs/exp027-read.json`; aggregate `docs/evidence/exp027-appearance-information/result.json`.


### Result (2026-11-21) - `appearance-information-refuted`, explanation `ink-is-not-the-inference-lever`

*Recorded after the declared read at clean head `a59bc85`. The card body above is the
pre-registration and stays unedited; the expectations it declared are compared below.*

- **Verdict of record: `appearance-information-refuted`.** The own-ink arm reproduces EXP-026
  exactly at **`0.656766`**; giving the same boards the fixed palette of the training client
  `access_hc_v4` reads **`0.655602`**, a delta of **`-0.001164`** - below the declared `0.02` F1
  floor. The unseen audit palette (`stream_dark_v4`) reads `0.666667`, a diagnostic delta of
  `+0.009901`. Checkpoint
  `a9fcba2c124b6bb1ab6bdc6954b97553bb30ec2febff45737a939214816e9450` at catalogue
  `e9f32ef903e0e796a2d21eb6fa5f3bed0d26f59fd492a4572390e0a3e34c6b05`; `0` exclusions on every
  condition; all six gates pass. The aggregate is committed at
  `docs/evidence/exp027-appearance-information/result.json`.
- **Instrument catalogue.** The read's own source catalogue is
  `e19028511c6c9d46246565c40255b43110ed6b302e15e74335c133b673db3140`, recomputed from the
  committed sources at the read head `a59bc85` with no drift in `scripts`, `src`,
  `pyproject.toml` or `uv.lock`. It differs from EXP-026's fit-time catalogue `e9f32ef9...`
  because `m2_stream_v4.py` gained the declared `ink_override` v4b hook this read needs; the
  pre-registration did not carry a catalogue line, so this Result records it and the aggregate
  carries the same derivation.
- **The three conditions.**

| condition | cases | known cells | F1 @ 0.0 | best swept (threshold) | label-free per board |
| --- | --- | --- | --- | --- | --- |
| own ink (EXP-026 render) | 15 | 3,000 | **0.656766** | 0.686109 (-0.55) | 0.603497 |
| training palette (`access_hc_v4`) | 15 | 3,000 | **0.655602** | 0.683371 (-0.70) | 0.602801 |
| unseen palette (`stream_dark_v4`, diagnostic) | 15 | 3,000 | 0.666667 | 0.694002 (-0.55) | 0.600446 |

- **The arithmetic that decides the rule.** `0.655602 - 0.656766 = -0.001164`, which is `0.021164`
  below the declared `0.02` floor and `0.036164` below the declared `0.035` point estimate. The
  diagnostic is `0.666667 - 0.656766 = +0.009901`, also below the floor. Counts: own TP `398`,
  FP `234`, FN `182`; training palette TP `395`, FP `230`, FN `185`; unseen palette TP `406`,
  FP `232`, FN `174` - every condition over `580` occupied cells of `3,000` (prevalence
  `0.193333`). Per-client deltas for the training palette: `console_tv_v4` `-0.020150`
  (`0.631579` -> `0.611429`), `mobile_dark_v4` `+0.020648` (`0.734597` -> `0.755245`),
  `mobile_light_v4` `-0.009850` (`0.601399` -> `0.591549`); for the unseen palette: `+0.003518`,
  `+0.023543` and `0.0`. The two client moves at the resolution floor cancel, so the pooled delta
  is flat - which is exactly what the single-trajectory power rule says to expect.
- **The pre-registered expectation, and how the result compares to it.** The card declared
  `appearance-information` with delta `0.035` (range `0.020`-`0.060`). The measurement falsifies
  that in the refuting direction: the delta is `-0.001164`, `0.021164` below the declared floor and
  `0.036164` below the point estimate. The instrument half of the declaration held exactly: the
  own-ink arm reproduced EXP-026's `0.656766` and its pixel-for-pixel board set.
- **What it means.** Ink is not the inference-time lever. A palette the reader trained on does not
  help the held-out clients, and a palette it never saw is, if anything, `+0.009901` better - both
  far below the claim floor. Together with EXP-026 this closes the ink story at both ends: composing
  the training stream's ink does not transfer, and substituting a trained ink at inference does not
  move the read. The reader's held-out error is not a failure to recognise colours.
- **Where that leaves the open question.** The card's Decision line priced a *capacity* read on
  refutation, but the receipts make capacity the wrong instrument: EXP-023 measured `0.833458` on
  these same `15` boards with the same architecture and a `256`-step budget when the deciding
  clients were in training, so the representation is demonstrably sufficient. What EXP-027 removes
  is the last inference-time appearance explanation. The question is therefore restated as an
  **objective or learning-path bound**: the reader needs the deciding clients' structural
  appearance in its supervision, and no inference-time ink substitution supplies it. This is a
  deliberate deviation from the card's priced wording, recorded rather than papered over.
- **`paired_identity`, measured.** Nine checks green on all `15` pairs: complete pairs; one
  state/world/layout/capture/size per pair; identical labels and `200` known cells per board;
  identical non-ink appearance; exact declared inks in both arms and no override on the own arm;
  three distinct pixel digests per pair; `15` distinct boards per condition; the declared
  checkpoint in both the run and the source read; and the own arm reproducing the committed
  EXP-026 held-out F1 exactly. The gate detail reads "15 pairs; own 0.656766 against the committed
  EXP-026 read 0.656766; 15 distinct palette renders".
- **The refused read, kept.** The first scoring read (`runs/exp027-read-job.json`, `31.143` s,
  exit `2`) was refused by the reader's own `population_identity` gate: it compared the scored
  boards with all four development clients instead of the three the `10` px read floor admits. The
  gate was fixed at `a59bc85` and the fix is covered by tests for an extra and a missing client;
  the refused report is preserved as `runs/exp027-read-refused-gate.json` and none of its numbers
  is used. The scored read is `runs/exp027-read-r2-job.json`.
- **Cost, against the declared ceilings.** Profile `5.099` s (`600` declared), read `31.105` s
  against `1,200`. Measured total `36.204` s of the declared `1,800` s (`2.01%`); peak job commit
  `404,058,112` B in the profile and `534,560,768` B in the read. No fit budget was spent because
  nothing was trained.
- **Retained disk: `45,026` B (`0.000042` GiB)** across the profile report, both read reports, the
  scored report and three job receipts, far inside the declared `<= 0.02` GiB. No weights, no
  snapshots and no rendered images were written, so no retirement was needed. The tree measures
  `33.430` GiB by unique apparent bytes (`33.78` GiB by `du --block-size=1`), under the `36` GiB
  ceiling.
- **Decision taken.** `appearance-information-refuted` retires **appearance at inference as the
  explanation of the held-out deficit** and restates the open question as an objective or
  learning-path bound, in `docs/DIRECTION.md` section 4 as well as here. It does **not** retire
  EXP-023's result: training on the deciding clients' appearance still reaches `0.833458`, and that
  is now the only measured lever that closes the gap.
- **`EXP-028`, priced from these receipts and not written or run.** A **full appearance
  substitution read** on the same frozen checkpoint and the same `15` boards: each board is
  rendered twice, once with its own appearance and once with a training client's entire
  non-geometric appearance - palette, background, grid, frame, panel, ghost style, piece style and
  font - while layout, capture side and cell geometry stay the board's own. Declared rule: a
  `>= 0.02` F1 jump says the non-ink appearance is still the lever, so appearance-matched
  adaptation on unlabeled renders of the deciding clients is the next arm; a flat result says
  appearance is fully excluded at inference and the learning-path bound is measured, so the next
  step is a coverage or adaptation product decision rather than another appearance arm. Price:
  `600` s profile + `1,200` s read = **`1,800` s declared, about `30` s expected** (`30` boards at
  the measured `0.595` s per board), disk `<= 0.02` GiB. It needs its own `TRIALS` entry and an
  `appearance_override` hook carrying the same paired-identity gate.
- **Comparability.** The population, labels, `10` px admission rule, checkpoint and seed are
  EXP-026's, and the own arm reproduces its held-out figure exactly, so every delta here is a
  within-board, within-population comparison. No claim is made about real screenshots, the
  complete state, the type head or clients outside the admitted population.

## EXP-028 - does appearance outside the ink carry usable information? A paired non-ink appearance substitution on the frozen EXP-026 checkpoint

*Entered 2026-11-21 before any EXP-028 receipt exists. It replaces no card: EXP-027 keeps its
verdict and this card asks the one appearance question that read leaves open - whether the
structural look of a screenshot, rather than its eight ink colours, carries usable information for
the held-out read.*

- Hypothesis: **non-ink appearance still carries usable information for the held-out clients.**
  EXP-027 changed only a board's eight piece/garbage inks and moved the held-out read by
  `-0.001164`; the remaining appearance channel is the palette's other six colours and the seven
  declared style fields. If the held-out deficit is appearance, then lending a board a training
  client's entire non-ink appearance must move the read by at least the repository's `0.02` F1
  claim floor. Nothing is trained: the EXP-026 checkpoint is frozen, so a large move says the
  structural appearance is still the lever and appearance-matched adaptation is the next arm, while
  a flat move says appearance - ink and non-ink alike - is fully excluded at inference and the
  open question is a learning-path or coverage-product one.
- Comparability: the read side is EXP-022-027's instrument unchanged - the same `15` held-out
  boards, the same `10` px admission rule, the same known-cell labels, the same checkpoint and the
  same seed - so the own arm must reproduce EXP-026's held-out `0.656766` exactly. Every paired
  delta is within-board and within-population, and each substituted appearance is fixed before the
  run.
- Population: **read side unchanged** - the `15` held-out boards over `console_tv_v4` (`13.033` px),
  `mobile_dark_v4` (`16.000` px) and `mobile_light_v4` (`14.933` px), `5` each, every one declared
  `held_out` and enumerated by the same committed sampler; `0` exclusions permitted. There is no
  training population and no untrained control reader: the source run is the frozen checkpoint
  `a9fcba2c124b6bb1ab6bdc6954b97553bb30ec2febff45737a939214816e9450` and its control `0.086448` is
  already recorded in EXP-026.
- Admission: the committed `docs/corpus-v4b-audit.json` reports `corpus-valid` with
  `population.admitted` true; one read, no arm and no lever flag; the source checkpoint's digest
  must equal the declared one before any board is scored. The seven DIRECTION section 2 answers:
  **mechanism** re-render the identical board with a different nine-field non-ink appearance and
  score the same read; **information** no new pixels beyond the substituted appearance fields, no
  new labels, and the eight inks stay the drawing's own; **generalization** the deciding boards are
  held-out clients and neither substituted appearance is their own; **population** the `15`
  held-out boards above; **kill criterion** numeric, below; **cost** measured, below;
  **learning-path check** EXP-023 shows the appearance channel is worth `+0.176692` when the
  deciding clients are trained on, EXP-026 shows stream composition does not reach it and EXP-027
  shows ink at inference does not, so this read closes the appearance account either way for about
  `30` s.
- **The intervention, declared.** Each board is rendered three times with every appearance field
  held fixed except nine **non-ink** fields: **own** (the drawing client's own look, which must
  reproduce EXP-026's pixels and F1), **training_appearance** (the `palette` name, `piece`, `ghost`,
  `grid`, `frame`, `panel`, `background`, `font` and `effects` of `access_hc_v4`, the first client in
  sorted training order), and **unseen_appearance** (the same nine fields of `stream_dark_v4`, a
  held-out audit client never trained or read, a diagnostic that prices the "any appearance change
  moves the read" contrast reading). The board keeps its own **eight piece/garbage inks** (the
  `ink_override` axis EXP-027 already measured), its own continuous draw (`gamma`, `contrast`,
  `capture` side, `noise`, `blur`, `crop_fraction`), its own layout, capture side, canvas and cell
  geometry, and its own labels. The sampler's new `appearance_override` record is refused outside
  the v4b space, refused together with either ink axis, and accepted only with exactly those nine
  declared fields at declared values.
- **Deviation, recorded.** The EXP-027 Result priced this card as a "full appearance substitution
  ... palette, background, grid, frame, panel, ghost style, piece style and font". This
  pre-registration replaces the palette **name** (which supplies the six non-ink palette colours)
  but keeps the eight piece/garbage inks at the drawing's own values, because EXP-027 already owns
  the ink axis and a substitution that also replaced the inks would confound the two; the scope is
  therefore *appearance outside the ink*, and the decision rule is stated on that scope.
- Metric: the gate triad on each condition (`f1_at_zero`, best swept, label-free per board) plus
  the paired deltas; the deciding quantity is
  `training_appearance.f1_at_zero - own.f1_at_zero`, with the unseen appearance's delta reported as
  the declared diagnostic and never as the verdict.
- Gates and thresholds: `corpus_valid`, `run_complete` (source summary complete at `1,024` steps
  and checkpoint digest equal to the declared `a9fcba2c...`), `label_integrity` (`0` exclusions and
  `200` known cells per board), `population_identity` (the declared `15` held-out boards, disjoint
  from the training mix's clients), `exclusion_budget` (at most `10%`), and
  **`appearance_identity`** with eleven checks: `15` complete triples; one state/world/layout/
  capture/size per triple; identical labels and known-cell counts; identical inks and continuous
  draw across the triple; an exact declared nine-field substitution in both intervention arms and no
  override on the own arm; the rendered appearance differing from the own arm; the render metadata
  outside those nine fields identical across the triple; three distinct pixel digests per triple;
  `15` distinct boards per condition; the declared checkpoint in both the run and the source read;
  and the own arm reproducing the committed EXP-026 held-out F1 exactly.
- **Verdict rule:** `nonink-appearance-information` **iff
  `training_appearance.f1_at_zero - own.f1_at_zero >= 0.02`**; below `0.02` is
  **`nonink-appearance-refuted`**, stated plainly as non-ink appearance carrying no usable
  information at this checkpoint, not as a budget story. Any failed gate is `refused` and is not a
  result.
- **Expected outcome, written before the run:** `nonink-appearance-refuted`, delta **`0.010`**
  (declared range `-0.005`-`0.025`), with the own arm reproducing `0.656766` exactly. EXP-027's flat
  ink result and EXP-026's unmoved held-out both point at appearance being the wrong explanation;
  the point estimate only allows for the reader's per-client resolution.
- Kill: **numeric** - a paired delta below `0.02` refutes the non-ink appearance-information
  reading, any failed gate or any exclusion kills the claim outright, and an own arm that does not
  reproduce `0.656766` exactly invalidates the instrument; a `refused` read is re-run, never
  reinterpreted.
- Cost: **declared from EXP-027's measured `0.595` s per board** - profile `600` s for `3` renders,
  read `1,200` s for `45` boards (`15` triples x `3` conditions): **`1,800` s declared, about `30` s
  expected**. There is no fit budget because nothing is trained.
- Disk: **`<= 0.02` GiB retained** - the profile report, the read report and their job receipts
  only; no weights, no snapshots and no rendered images on disk.
- Decision: `nonink-appearance-information` keeps appearance at inference open and prices the next
  arm as appearance-matched adaptation on the deciding clients; **`nonink-appearance-refuted`**
  retires appearance at inference as an explanation of the held-out deficit - ink by EXP-027,
  non-ink by this card - and moves the programme to the learning-path or coverage-product question
  with no further appearance arm. Either verdict updates the four direction entry points only if
  the direction moves.
- Catalogue at entry:
  `2521938ae0fcb127b29c075774852ff5c1d67c87e7030be1199e9889fa2242aa`, recomputed from the
  committed sources this pre-registration adds (`m2_stream_v4.py`'s `appearance_override`,
  `reader_trial_read.py`'s `TRIALS["EXP-028"]` and the new instrument), so the EXP-022 live-drift
  guard and the read's own record name the same identity.
- Reproduce: receipts `runs/exp028-profile-job.json`, `runs/exp028-read-job.json`; report
  `runs/exp028-read.json`; aggregate `docs/evidence/exp028-nonink-appearance/result.json`.
### Result (2026-11-21) - `nonink-appearance-refuted`, explanation `appearance-at-inference-is-fully-excluded`

*Recorded after the declared read at clean head `d6a5c1d`. The card body above is the
pre-registration and stays unedited; the expectations it declared are compared below.*

- **Verdict of record: `nonink-appearance-refuted`.** The own arm reproduces EXP-026 exactly at
  **`0.656766`**; lending the same boards the nine non-ink appearance fields of the training client
  `access_hc_v4` reads **`0.662284`**, a delta of **`+0.005518`** - `0.014482` below the declared
  `0.02` F1 floor. The unseen audit appearance (`stream_dark_v4`) reads `0.670391`, a diagnostic
  delta of `+0.013625`, also below the floor. Checkpoint
  `a9fcba2c124b6bb1ab6bdc6954b97553bb30ec2febff45737a939214816e9450` at the read's source
  catalogue `2521938ae0fcb127b29c075774852ff5c1d67c87e7030be1199e9889fa2242aa`; `0` exclusions on
  every condition; all six gates pass. The aggregate is committed at
  `docs/evidence/exp028-nonink-appearance/result.json`.
- **The three conditions.**

| condition | cases | known cells | F1 @ 0.0 | best swept (threshold) | label-free per board |
| --- | --- | --- | --- | --- | --- |
| own appearance (EXP-026 render) | 15 | 3,000 | **0.656766** | 0.686109 (-0.55) | 0.603497 |
| training appearance (`access_hc_v4`) | 15 | 3,000 | **0.662284** | 0.681716 (-0.70) | 0.604389 |
| unseen appearance (`stream_dark_v4`, diagnostic) | 15 | 3,000 | 0.670391 | 0.686652 (-0.55) | 0.600111 |

- **The arithmetic that decides the rule.** `0.662284 - 0.656766 = +0.005518`, which is `0.014482`
  below the declared `0.02` floor and `0.004482` below the declared `0.010` point estimate. The
  diagnostic is `0.670391 - 0.656766 = +0.013625`, also below the floor - so even an appearance the
  reader never trained on moves the read by roughly the same small amount, and there is no
  measurable learned-look effect. Counts: own TP `398`, FP `234`, FN `182`; training appearance TP
  `403`, FP `234`, FN `177`; unseen appearance TP `420`, FP `253`, FN `160` - every condition over
  `580` occupied cells of `3,000` (prevalence `0.193333`). Per-client deltas for the training
  appearance: `console_tv_v4` `-0.031579` (`0.631579` -> `0.600000`), `mobile_dark_v4` `+0.022685`
  (`0.734597` -> `0.757282`), `mobile_light_v4` `+0.022777` (`0.601399` -> `0.624176`); for the
  unseen appearance: `-0.005881`, `+0.008932` and `+0.036899`. Two gains and one loss at the
  per-client resolution cancel, so the pooled delta is flat.
- **The pre-registered expectation, and how the result compares to it.** The card declared
  `nonink-appearance-refuted` with delta `0.010` (range `-0.005`-`0.025`). The verdict matched and
  the delta landed inside its range: `0.004482` below the point estimate and `0.010518` above its
  floor. The instrument half of the declaration held exactly: the own arm reproduced EXP-026's
  `0.656766` and its pixel-for-pixel board set.
- **What it means.** Appearance at inference is now excluded at both ends. Ink substitution moves
  nothing (EXP-027, `-0.001164`); substituting the palette's other six colours and all seven style
  fields moves `+0.005518`; and an unseen appearance moves `+0.013625`. None reaches the `0.020`
  claim floor, and the unseen arm is the largest of the three, which is the signature of a generic
  contrast effect rather than learned familiarity. The reader's held-out error is not an
  appearance-recognition failure of either kind.
- **Where that leaves the open question.** The appearance account is closed: composing the training
  stream's ink does not transfer (EXP-024/025/026), ink at inference does not move the read
  (EXP-027), and non-ink appearance at inference does not move it (this card). EXP-023's
  `0.833458` on the same architecture and budget still shows the channel is usable *when the
  deciding clients are in the supervision*, so the remaining question is the learning path:
  which supervision or objective supplies the deciding clients' structural appearance, or whether
  the programme moves to the coverage/adaptation product instead. No further appearance arm is
  priced by this Result; that is the next owner decision, not a silently started experiment.
- **`appearance_identity`, measured.** Eleven checks green on all `15` triples: complete triples;
  one state/world/layout/capture/size; identical labels and `200` known cells per board; identical
  inks and continuous draw; an exact declared nine-field substitution in both arms and no override
  on the own arm; the rendered appearance differing from the own arm; render metadata outside those
  nine fields identical; three distinct pixel digests per triple; `15` distinct boards per
  condition; the declared checkpoint in both the run and the source read; and the own arm
  reproducing the committed EXP-026 held-out F1 exactly. The gate detail reads "15 triples; own
  0.656766 against the committed EXP-026 read 0.656766; 15 distinct appearance renders".
- **Coverage.** Exactness is `0.0` at every declared floor for every condition. The own arm keeps
  `6`/`4`/`1`/`1` boards at `0.25`/`0.5`/`1.0`/`1.5` px (the training appearance `8`/`3`/`1`/`0`,
  the unseen `6`/`2`/`1`/`1`), so the flat F1 is not a coverage artefact and no condition produces
  a deployment-grade whole-board read.
- **Cost, against the declared ceilings.** Profile `4.695` s (`600` declared), read `47.536` s
  against `1,200`. Measured total `52.231` s of the declared `1,800` s (`2.90%`); peak job commit
  `403,456,000` B in the profile and `517,304,320` B in the read. No fit budget was spent because
  nothing was trained.
- **Retained disk: `26,203` B (`0.000024` GiB)** across the profile report, both job receipts and
  the scored report, far inside the declared `<= 0.02` GiB. No weights, no snapshots and no rendered
  images were written, so no retirement was needed. The tree measures `33.430` GiB by unique
  apparent bytes (`33.52` GiB by `du --block-size=1`), under the `36` GiB ceiling.
- **Decision taken.** `nonink-appearance-refuted` retires **appearance at inference as the
  explanation of the held-out deficit** in `docs/DIRECTION.md` section 4 as well as here, and
  records the open question as a learning-path or coverage-product one. It does **not** retire
  EXP-023's result: training on the deciding clients' appearance still reaches `0.833458`.
- **Comparability.** The population, labels, `10` px admission rule, checkpoint and seed are
  EXP-026's, and the own arm reproduces its held-out figure exactly, so every delta here is a
  within-board, within-population comparison. The intervention is the nine declared non-ink
  fields only; the eight inks, continuous draw, layout, capture side and cell geometry are held
  fixed. No claim is made about real screenshots, the complete state, the type head or clients
  outside the admitted population.

## EXP-029 - the lattice or the read: a paired granted-lattice read on the frozen checkpoint

Status: **pre-registered before any EXP-029 receipt exists.** Six reader arms (EXP-022 to EXP-028)
scored cells at the checkpoint's own predicted lattice, and the training receipts record what that
lattice is worth: `runs/exp026-fit/summary.json` reports `development.mean_geometry_error_cells =
3.048582` at the end of training against `2.238397` at its own untrained initialisation, a
`0.25`-cell bar and a deterministic raster instrument measured at `0.329`. M48 measured the
consequence for a fixed read: a `2.48`-cell displacement moves F1 from `0.974763` to `0.037152`.
The appearance campaign therefore measured appearance *through* a three-cell misregistration, and
its flat result is consistent with two worlds. This card separates them with one read and no
training.

- **Population:** the `36` training-mix boards (`12` groups x `3` views) and the declared `15`
  held-out boards over the three admitted development clients (`console_tv_v4`,
  `mobile_dark_v4`, `mobile_light_v4`), enumerated from the committed sampler. Both populations
  are reported; **the held-out split decides** and the mix is the second report DIRECTION section 7
  requires. No board is added, dropped or excluded by score.
- **Admission:** the source checkpoint is `runs/exp026-fit` at `1,024` complete steps with weights
  `a9fcba2c...`; corpus `v4b` reports `corpus-valid`; the instrument writes no weights. The arm is
  admitted only if (a) the `own` condition reproduces the committed EXP-026 held-out F1
  (`0.656766`) to `1e-9`, (b) the prepared raster is byte-identical between the two conditions of
  every pair, and (c) every scored board carries at least one known cell at the reader's own
  `10` px floor. The `lattice_identity` gate checks (a) and (b) on every scored pair.
- Kill: `oracle - own >= 0.02` F1 at the fixed `0.0` on the held-out split reads
  **`geometry-bound`**: the held-out deficit is the lattice, learned canonicalization is the
  binding stage, and no further appearance arm is admitted. `oracle - own < 0.02` reads
  **`read-bound`**: the cell read is the wall at a correct lattice, geometry work cannot buy the
  bar, and the next card is a read-side mechanism at the granted lattice. A `0.02`-to-`0.10`
  intermediate band still reads `geometry-bound` but is reported as one mechanism, not a verdict.
- **Cheapest instrument:** `scripts/reader_lattice_read.py` - the same weights, the same prepared
  pixels and the same forward pass scored twice, once at the model's own lattice and once with
  `decode_lattice` returning the target lattice for every stage. `--profile` prices one board in
  both conditions; `--plan` resolves the contract without torch.
- **Cost:** profile `600` s + read `1,200` s = **`1,800` s declared**, about `120` s expected
  (`102` renders and forwards at the measured ~`1` s per board). Nothing is trained.
- **Disk:** reports and receipts only, `<= 0.02` GiB, no weights, snapshots or rendered images.

The seven DIRECTION section 2 answers:

- **mechanism** - none is added: this is a measurement, and its treatment is the *removal* of the
  model's own lattice in favour of the target basis on an otherwise unchanged forward pass.
- **information** - it isolates one term of the existing read - the registration error - from the
  cell classifier, which no arm in the record separates for the v4 reader. The information gained
  is diagnostic, not a feature the model sees: it is the size of the registration term at the
  deciding population, in F1.
- **generalization** - the granted-lattice read is exactly the read that would exist at perfect
  canonicalization, so a `geometry-bound` verdict transfers to any client whose lattice a
  canonicalizer could recover; it is a bound on the stage, not on a corpus.
- **population** - the `15` held-out development boards, disjoint from the training mix, decide;
  the `36` mix boards are the second report.
- **kill criterion** - `0.02` F1, stated above, decided on the held-out split.
- **cost** - `1,800` s declared, about `2` minutes expected, `<= 0.02` GiB retained.
- **learning-path check** - it moves condition 1 (registration below ~0.1 cell) and condition 2 (a
  calibrated read at that lattice) of DIRECTION section 1 by saying which of them is short of the
  gate, and it retroactively prices EXP-024 to EXP-028 as measurements conditional on a lattice
  whose error is recorded in their own receipts.

Verdicts: `geometry-bound`, `read-bound`. The report is `runs/exp029-read.json`.

## EXP-030 - what does the available deterministic geometry stage actually buy?

Status: **pre-registered before any EXP-030 receipt exists.** EXP-029 granted the *target* lattice and
moved the held-out read `0.656766` -> `0.898894`; that is a ceiling, because no mechanism in the
record predicts a lattice. The mechanism the programme does have is the deterministic board-box plus
column-consensus stage, measured at `0.329` cells mean on its own population against the reader's own
`2.99`. This card prices that stage on the deciding boards, so the next question is "what does the
stage we have buy", not "what would a perfect lattice buy".

- **Population:** the declared `15` held-out development boards over `console_tv_v4`, `mobile_dark_v4`
  and `mobile_light_v4`, enumerated from the committed sampler. The oracle arm is carried from
  EXP-029 as a ceiling and **never** decides this card. No mix population: the stage's transfer to
  unseen clients is the question, and one decision population keeps the read at `45` boards.
- **Admission:** source checkpoint `runs/exp026-fit` at `1,024` complete steps with weights
  `a9fcba2c...`; `corpus-valid`; no weights written. The arm is admitted only if (a) the `own`
  condition reproduces the committed held-out `0.656766` to `1e-9`, (b) the stage's lattice is
  transformed into prepared units exactly as a target lattice is, and (c) the stage's own mean
  displacement is at or below `1.5` cells - above that a basis-convention error is more likely than
  a geometry error, and the run is refused rather than scored.
- Kill: `stage - own >= 0.02` F1 at the fixed `0.0` on the held-out split, with the `stage_sane`
  gate green, reads **`stage-transfers`**: the deterministic stage is the admissible *teacher* for a
  learned canonicalizer (student trained on its outputs), which is the form MODEL_DESIGN S1's
  fallback allows. Below `0.02`, or with an insane basis, reads **`stage-fails`**: the stage is
  retired on v4 and the next card is the read side at the granted lattice, not more geometry
  constants.
- **Cheapest instrument:** `scripts/reader_stage_read.py` - `box_search.detect_box` then
  `column_consensus.anchor_lattice` on the raw render, the basis scaled into the prepared capture and
  forced through `decode_lattice`, the same forward pass and the same pixels as EXP-029.
- **Cost:** profile `600` s + read `1,200` s = **`1,800` s declared**, about `120` s expected (`45`
  boards at the measured ~`1` s). Nothing is trained.
- **Disk:** reports and receipts only, `<= 0.05` GiB, no weights, snapshots or rendered images.

The seven DIRECTION section 2 answers:

- **mechanism** - a deterministic geometry estimator is substituted for the learned lattice on an
  otherwise unchanged forward pass. It is a measurement instrument, not a shipped stage; the
  admissible product form is a *student* trained on its outputs.
- **information** - it converts EXP-029's ceiling into the payoff of a stage that exists, and it
  separates "geometry is the wall" from "geometry is the wall and no available estimator reaches it".
- **generalization** - the stage's constants were declared for an earlier population, so a pass on v4
  is evidence that its rule transfers; a failure is evidence that it does not, and neither is a claim
  about learned canonicalization.
- **population** - the `15` held-out development boards decide; no mix population is scored.
- **kill criterion** - `0.02` F1, stated above, plus the `1.5`-cell basis-sanity ceiling.
- **cost** - `1,800` s declared, about `2` minutes expected, `<= 0.05` GiB retained.
- **learning-path check** - it moves condition 1 of DIRECTION section 1 directly: a stage that lands
  inside `0.25` cells makes the read's `0.899` attainable rather than hypothetical.

Verdicts: `stage-transfers`, `stage-fails`. The report is `runs/exp030-read.json`.

## EXP-031 - the wrong-convention control: is EXP-030's transfer a mechanism or an artefact?

Status: **pre-registered before any EXP-031 receipt exists.** EXP-030 forced the frozen reader onto
the deterministic stage's lattice and moved the held-out read `0.656766` -> `0.847703`
(`+0.190937`, `78.9%` of EXP-029's granted-lattice gap) at `1.695097` cells. Its own basis-sanity
gate was a `1.5`-cell **constant**, written on the assumption that the instrument transfers near its
home-population `0.329`; the transfer exceeds it, so the card returns `stage-fails` on a number while
its F1 says the stage works (V-244, open, and not re-scored). This card replaces the constant with a
**control**: the same anchors, the same pixels, the same forward pass, and a basis built from a
deliberately wrong convention.

- **Population:** the declared `15` held-out development boards over `console_tv_v4`, `mobile_dark_v4`
  and `mobile_light_v4`, enumerated from the committed sampler. Four conditions per board
  (`own`, `stage`, `flipped`, `oracle`); the oracle is a carried ceiling and never enters the rule.
- **Admission:** source checkpoint `runs/exp026-fit`, `1,024` complete steps, weights `a9fcba2c...`;
  `corpus-valid`; no weights written. Admitted only if (a) `own` reproduces the committed `0.656766`
  to `1e-9`, (b) `stage` reproduces EXP-030's `0.847703` to `1e-9` - the cross-card identity check -
  and (c) the swapped basis is at least `1.0` cell from the stage basis at the mean cell, i.e. the
  control is genuinely a different convention and not a rounding of the same one.
- Kill: the stage is **`stage-confirmed`** only if `stage - own >= 0.02` **and**
  `flipped - own < 0.02`, with every gate green. Any other outcome is **`stage-refuted`**:
  a comparable gain from the swapped convention means the transfer was a convention artefact, and
  the deterministic stage is retired regardless of its F1.
- **Cheapest instrument:** `scripts/reader_convention_read.py` - `box_search.detect_box` and
  `column_consensus.anchor_lattice` once per board, then `decode_lattice` forced to the stage basis
  and to the same basis with `u` and `v` exchanged.
- **Cost:** profile `600` s + read `1,200` s = **`1,800` s declared**, about `35` s expected (`60`
  boards at the measured ~`0.5` s). `stage_basis` is computed once per board and shared by two
  conditions, so the control is effectively free against EXP-030.
- **Disk:** reports and receipts only, `<= 0.05` GiB, no weights, snapshots or rendered images.

The seven DIRECTION section 2 answers:

- **mechanism** - none added. The arm is the *negative* of EXP-030's mechanism: the same estimator,
  the same origin, the axes exchanged.
- **information** - it converts a threshold into a control, so "the stage works" becomes a claim with
  a falsifier rather than a number above a constant.
- **generalization** - a control is about this basis and this population; it says nothing about a
  second wrong convention, which the card states as a limitation rather than implying away.
- **population** - the `15` held-out development boards decide; the oracle is a report only.
- **kill criterion** - `0.02` F1 on both terms, plus the `1.0`-cell separation requirement.
- **cost** - `1,800` s declared, about `35` s expected, `<= 0.05` GiB retained.
- **learning-path check** - it decides DIRECTION section 1's condition 1 ranking: confirmed keeps the
  deterministic stage as the teacher for a learned canonicalizer; refuted moves the ordering to the
  read side at the granted lattice and retires geometry constants on v4.

Verdicts: `stage-confirmed`, `stage-refuted`. The report is `runs/exp031-read.json`.

## EXP-032 - the learned canonicalizer: a student of the confirmed deterministic stage

Status: **pre-registered before any EXP-032 receipt exists.** EXP-031 confirmed by control that the
deterministic stage's lattice is geometry (`stage-confirmed`: stage `0.847703`, swapped-convention
`0.521607`, `0.326096` apart). The ranked next mechanism is that stage's *student*: a learned
predictor of the board basis that sees only prepared pixels, trained only on the training generator
mix, scored on the same fifteen held-out boards as `own 0.656766`, `stage 0.847703` and `oracle
0.898894`. Its target is the `0.051191` residual the control proved no longer contains registration
error.

- **Population:** the declared `15` held-out development boards over `console_tv_v4`, `mobile_dark_v4`
  and `mobile_light_v4` decide, enumerated from the committed sampler. Four arms per board (`own`,
  `stage`, `student`, `oracle`); the oracle is carried as a ceiling and never enters the rule. The
  student trains on the `36` declared training rows x `14` declared render seeds = **`504`
  drawings**, all from training clients; a held-out client in the training set fails the card.
- **Admission:** source checkpoint `runs/exp026-fit`, `1,024` complete steps, weights `a9fcba2c...`;
  `corpus-valid`; the reader is never trained or modified. Admitted only if (a) `own` reproduces
  `0.656766`, (b) `stage` reproduces `0.847703` and (c) `oracle` reproduces `0.898894`, each to
  `1e-9` from the one instrument that also scores the student, and the training drawings' clients are
  disjoint from the held-out clients.
- Kill: the student earns the standing read only if `student - stage >= 0.02` with every gate green;
  otherwise `student-fails`, the stage stays the standing read at `0.847703`, and the ordering is
  re-derived from that receipt. A tie is a failure: `0.02` is the programme's claim floor.
- **Cheapest instrument:** `scripts/reader_student_read.py` - a four-channel `96x192` view of the
  prepared capture, three stride-2 convolutions, `6` outputs reshaped to `(origin, u, v)`; the loss
  is the mean per-cell basis distance to the teacher in target cells, i.e. the metric the read is
  judged by. The teacher is `box_search.detect_box` + `column_consensus.anchor_lattice`, labelled as
  a teacher and admissible only because EXP-031 confirmed it by control.
- **Cost:** profile `900` s + read `1,800` s = **`2,700` s declared** (`504` drawings at the measured
  ~`0.6` s each, `14` epochs of `32` steps at `96x192`, then `60` held-out reads). Ceiling `6,144`
  MiB: the fit imports Torch plus a tiny net, and the frozen reader is the largest resident object.
- **Disk:** `<= 0.10` GiB - the journal, its receipt, logs, and a `~1` MB student state dict; no
  checkpoints, no rendered images, no optimizer state kept.

The seven DIRECTION section 2 answers:

- **mechanism** - a learned regressor of the board basis from the prepared capture, trained by
  distillation from the confirmed deterministic stage. No hand-written statistic, threshold or
  anchor is in the inference path; the stage's labels are training targets, not a runtime rule.
- **information** - what a learned prior adds over the fixed instrument: the stage measures `1.695097`
  cells on clients its constants were never fitted to, and the student sees the training mix's own
  client family, so it can interpolate geometry the stage's constants smooth over.
- **generalization** - the deciding population is the held-out client split, and the student never
  sees it: the teacher labels 504 training drawings only. A gain on the training mix is not a result.
- **population** - `15` held-out boards decide; `36` x `14` training drawings train; the oracle is a
  report only.
- **kill criterion** - `0.02` F1 over `0.847703`, all gates green, otherwise the stage stands.
- **cost** - `2,700` s declared, about `800` s expected, `<= 0.10` GiB retained.
- **learning-path check** - it decides the canonicalizer item itself: a student that clears the floor
  becomes the standing lattice read and the next mechanism's bar becomes its own score; a student
  that does not leaves `0.847703` standing and moves the ordering to structured decoding, whose case
  (`6.3%` per-cell error yields `0` exact boards at the granted lattice) does not depend on this card.

Verdicts: `student-confirmed`, `student-fails`. The report is `runs/exp032-read.json`.

## EXP-033 - the learned canonicalizer, repaired: an optimisation gate and a spatial head

Status: **pre-registered before any EXP-033 receipt exists. Replaces EXP-032, which it names.**

EXP-032 ran and failed at the instrument, not at the mechanism: its recorded loss curve starts at
`46.933238` and oscillates between `18` and `29` for fourteen epochs without approaching the teacher,
and its student arm reads `0.268507` at `14.45606` cells mean displacement - the fit never learned a
lattice, so that number measures a diverged optimisation. It is preserved unmodified as evidence
(V-247); the card's rule (`student-fails`) stands as written, because a card is not re-scored.

- **Why a new card and not an edit:** the recorded arm cannot be repaired inside EXP-032. This card
  declares the repair *before* its own receipt exists: (a) an **optimisation gate** on the training
  drawings the fit was given - final training distance `<= 0.75` cells - so a diverged fit reports
  `fit_converged: false` and its held-out number cannot be read as a mechanism result; (b) a
  **spatial head** (`4x8` pooled layout, `Linear(48*4*8, 128) -> 6`) instead of a global average
  pool, which discards exactly the position a basis is made of; (c) the **median prior** over the
  training labels instead of one sample's basis; (d) `lr 0.0008` for `24` epochs instead of `0.003`
  for `14`.
- **Population:** unchanged - the `15` held-out boards over `console_tv_v4`, `mobile_dark_v4` and
  `mobile_light_v4` decide; `36` declared training rows x `14` render seeds = `504` drawings train;
  four arms (`own`, `stage`, `student`, `oracle`), the oracle a report only.
- **Admission:** the same frozen checkpoint `runs/exp026-fit`, `a9fcba2c...`, `1,024` steps,
  `corpus-valid`; `own 0.656766`, `stage 0.847703` and `oracle 0.898894` must reproduce to `1e-9`
  from the same instrument; training clients disjoint from held-out clients.
- Kill: `student - stage >= 0.02` with every gate green, **including** `fit_converged`; otherwise
  `student-fails` and the stage stays the standing read at `0.847703`. The deciding rule is
  byte-identical to EXP-032's, so the two cards are comparable.
- **Cheapest instrument:** `scripts/reader_student_read.py --trial EXP-033`; all knobs come from the
  registry entry, not the code.
- **Cost:** `900` s profile + `1,800` s read = **`2,700` s declared**, about `250` s expected (the
  measured `166` s of drawing, `~20` s of fitting, `~30` s of reading in EXP-032).
- **Disk:** `<= 0.10` GiB - journal, receipt, log and a `~1.5` MB student state dict.

The seven DIRECTION section 2 answers: the mechanism, information, generalization, population and
learning-path answers are EXP-032's unchanged (a teacher-distilled regressor of the board basis,
scored on the held-out client split); **kill criterion** adds the `fit_converged` gate above;
**cost** is `2,700` s declared, `<= 0.10` GiB retained.

Verdicts: `student-confirmed`, `student-fails`. The report is `runs/exp033-read.json`.

## EXP-034 - the learned canonicalizer as a correction, not an absolute regression

Status: **pre-registered before any EXP-034 receipt exists. Replaces EXP-033; names EXP-032.**

Two fits failed to converge (EXP-032 `48.7 -> 18.7`, EXP-033 `48.7 -> 19.1` against a declared `0.75`
ceiling, both `fit_converged: false`, V-247/V-248). The reading is not that a student cannot be
learned; it is that these two students were asked the wrong question. An **absolute** basis
regressed from a `96x192` view must place a board corner to a fraction of a cell, which is
sub-pixel at that size - the information is not in the input the student was given.

This card asks the cheap version instead: regress a **correction to the reader's own basis**. The
reader already lands within `2.989956` cells, so the student only has to move a lattice it is handed,
and its last layer is zero-initialised: at step zero its read is exactly `own 0.656766`, so every
point of its score is earned against the learned baseline rather than against a constant.

- **Population:** unchanged and decisive - the `15` held-out boards over `console_tv_v4`,
  `mobile_dark_v4`, `mobile_light_v4`; `504` training drawings (`36` rows x `14` render seeds) from
  training clients only; four arms (`own`, `stage`, `student`, `oracle`), oracle a report only.
- **Admission:** frozen checkpoint `runs/exp026-fit`, `a9fcba2c...`, `1,024` steps, `corpus-valid`;
  `own 0.656766`, `stage 0.847703`, `oracle 0.898894` each reproduced to `1e-9` from the same
  instrument; training clients disjoint from held-out clients.
- Kill: `student - stage >= 0.02` with every gate green including `fit_converged` (final training
  distance `<= 0.75` cells). Otherwise `student-fails`, the stage stays the standing read at
  `0.847703`, and no further student variant is pre-registered without a new diagnosis.
- **Cheapest instrument:** `scripts/reader_student_read.py --trial EXP-034`, i.e. `mode:
  "correction"`: the same trunk and spatial head, `own + delta`, `lr 0.001` for `24` epochs.
- **Cost:** `900` s profile + `1,800` s read = **`2,700` s declared**; expected `~450` s (the `166` s`
  drawing budget plus one frozen forward per drawing to get the reader's own basis).
- **Disk:** `<= 0.10` GiB - journal, receipt, log, `~1.5` MB state dict.

The seven DIRECTION section 2 answers: mechanism, information, generalization and population are the
same teacher-distillation answer as EXP-032, scored on the held-out client split; **kill criterion**
is the floor plus `fit_converged`; **cost** `2,700` s declared and `<= 0.10` GiB; **learning-path
check** - if this correction cannot beat the stage, the canonicalizer item is exhausted at this
budget and structured decoding becomes the ranked mechanism, because its case does not depend on a
learned lattice at all.

Verdicts: `student-confirmed`, `student-fails`. The report is `runs/exp034-read.json`.

## EXP-035 - structured decoding at a granted lattice: does structure buy an exact board?

Status: **pre-registered before any EXP-035 receipt exists.** DIRECTION's first-ranked mechanism.

The record argues, and has never measured, that the `0.051191` residual to the oracle sits in the
per-cell labels rather than in the lattice: at the granted lattice the reader reads `0.898894` but `0`
of `15` exact boards, and EXACTNESS ARITHMETIC prices that as a `~6.3%` per-cell error against the
`0.17%` that `20/28` exact boards need. This card measures that argument with the cheapest possible
instrument: a structural decoder over the frozen reader's own probabilities, with no training, no
student, no fitted parameter and no change to the stage.

- **Claim under test.** At a granted lattice, a Tetris board is a set of column stacks; a decoder that
  restricts the read-out to column stacks and minimises expected cell disagreement can recover the
  reader's per-cell error into exact boards, so the residual is in the decoding. The opposite reading:
  the reader is wrong on *which* cells are occupied, so no structure recovers them and the residual is
  in the labels.
- **Null hypothesis (H0).** `oracle-structured` gains **`0`** exact boards over `oracle-threshold`, i.e.
  the measured residual is label error. **Refutation condition:** `oracle-structured` yields **>= `1`**
  exact board of `15` where `oracle-threshold` yields none - then the residual is in the decoding and
  structure is promoted to the read-out of record.
- **Population:** the `15` held-out boards over `console_tv_v4`, `mobile_dark_v4`, `mobile_light_v4`,
  enumerated from the committed sampler. Six arms: `{own, stage, oracle} x {threshold, structured}`.
  `own-threshold` must reproduce `0.656766`, `stage-threshold` `0.847703` and `oracle-threshold`
  `0.898894` to `1e-9` from this instrument, or the card is void.
- **Admission:** frozen checkpoint `runs/exp026-fit`, `a9fcba2c...`, `1,024` steps, `corpus-valid`,
  one raster per board, one declared seed. No training of any kind; nothing is fitted.
- Kill: `0` exact boards gained at the granted lattice retires structure as a path to
  exactness. The rule is fixed by this card - `oracle-structured` exact boards `>= 1` gives
  `residual-in-decoding`, otherwise `residual-in-labels`. All gates must be green or the
  verdict carries `gate_failed` and cannot be cited. The F1 delta at each lattice is reported beside
  exactness with the programme's `0.02` floor; a decoder that raises no exact board cannot claim a rank
  on F1 alone.
- **Descriptive bars, not gates:** `repair_cells` (cells a thresholded board must move to become a
  column stack) is reported per board with its declared `12`-cell scale, and `per_cell_error` is
  reported for every arm, so the exactness result is read beside the error that produced it.
- **Cost:** `900` s profile + `1,800` s read = **`2,700` s declared**, about `90` s expected (`90`
  frozen forwards, `200`-cell decodes).
- **Disk:** `<= 0.02` GiB - one journal, one receipt, one log. No weights are written.

The seven DIRECTION section 2 answers: **mechanism** - a structural constraint (column stacks) applied
to the frozen reader's probabilities, no hand-written statistic and no learned parameter; **information**
- it tests whether the information that is missing at `6.3%` per-cell error is *placement* (recoverable
by structure) or *identity* (not); **generalization** - scored on the held-out client split only;
**population** - the `15` held-out boards; **kill criterion** - `0` exact boards gained at the granted
lattice means structure is a diagnostic, not a path to exactness; **cost** `2,700` s declared,
`<= 0.02` GiB; **learning-path check** - this is the first-ranked item and it is decided by its own
number: a gain promotes structured decoding and re-prices exactness, a null moves the next card to the
coverage product with the per-cell error as the wall.

Verdicts: `residual-in-decoding`, `residual-in-labels`. The report is `runs/exp035-read.json`.

## EXP-036 - the coverage product on the standing read: does abstention separate wrong?

Status: **pre-registered before any EXP-036 receipt exists.** The plan's ranked item after EXP-035
("coverage product first"), run on the deterministic profile the record already stands on.

The record's standing read is the deterministic stage's lattice under the frozen reader: `0.847703`
F1 at the declared `0.0` crossing over `15` held-out boards, `6.3%` per-cell error and `0` exact
boards. EXP-035 put the residual in the per-cell labels, which leaves one ranked question: can the
read at least know when it is wrong? The coverage product abstains on boards whose own read is flat -
the label-free gap between the lowest occupied-side logit and the highest empty-side logit - and this
card asks whether the boards it keeps read better than the standing read.

- **Claim under test.** Wrong and not-determined are separable without labels: a declared confidence
  floor that still retains most boards reads above the standing `0.847703`. The opposite reading:
  confidence on this read is not informative, the curve is flat, and abstention buys nothing.
- **Null hypothesis (H0).** No declared floor at or above `0.60` retention reaches
  `0.847703 + 0.02 = 0.867703`. **Refutation condition:** a floor with `coverage >= 0.60` reports a
  pooled `0.0`-crossing F1 of `>= 0.867703`.
- **Population:** the `15` held-out boards over `console_tv_v4`, `mobile_dark_v4`, `mobile_light_v4`,
  enumerated from the committed sampler; one condition (`stage`), the same detector, the same
  crossing and the same scorer that produced `0.847703`. At the `0.0` floor the pooled F1 must
  reproduce `0.847703` to `1e-9` or the card is void.
- **Admission:** frozen checkpoint `runs/exp026-fit`, `a9fcba2c...`, `1,024` steps, `corpus-valid`,
  one raster per board, one declared seed, `15` of `15` boards read with none excluded. No training,
  nothing fitted, no threshold swept.
- Kill: the product is confirmed only if a declared floor retaining at least `0.60` of the boards
  reaches `0.867703` (`0.847703 + 0.02`); otherwise the verdict is `coverage-null` and it reports the
  best retained F1,
  its coverage and the shortfall to the bar. All gates must be green or the verdict carries
  `refused` and cannot be cited. A retained F1 is never reported as the full-population read.
- **Descriptive bars, not gates:** per-cell error and exact boards at every floor, so the curve is
  read beside the error it retains. The floors are the declared grid `0.0`, `0.25`, `0.5`, `1.0`,
  `1.5`, `2.0`, `3.0` from `reader_trial_read.COVERAGE_FLOORS`, not a fit.
- **Cost:** `600` s profile + `900` s read = **`1,500` s declared**, about `40` s expected (`15`
  frozen forwards).
- **Disk:** `<= 0.02` GiB - one journal, one receipt, one log. No weights are written.

The seven DIRECTION section 2 answers: **mechanism** - board-level abstention on the read's own
label-free confidence gap, so the product can refuse a board it cannot decide. **information** - the
only information used is the read's own logits; no target, no label, no second model. **generalization**
- scored on the same held-out client split that produced the standing read, with the training mix
untouched by this card. **population** - the `15` enumerated held-out boards. **kill criterion** -
numeric above (`0.867703` at `0.60` retention). **cost** - `1,500` s declared, about `40` s expected,
under `0.02` GiB. **learning-path check** - nothing is learned; the product changes only which boards
are reported, so it cannot become a hand-designed cell classifier, and it ships only if it beats the
standing read on its retained population.

## EXP-037 - the per-client basis correction: is the stage's error per-client or per-board?

Status: **pre-registered before any EXP-037 receipt exists.** V-249's closed entry names this as the
next hypothesis: the teacher's `2.612290`-cell mix error is a per-client *basis* error, tested by a
mix-validated per-client correction admitted against `docs/evidence/teacher-mix-v4.json`.

That artifact carries a scalar `cells` and `cases` per client, not a basis transform, so the
correction cannot be *applied* from the committed evidence. This card does not assert otherwise: it
measures the decomposition the hypothesis rests on - on the same fifteen held-out boards, with the
same stage read that produced `0.847703` - and reports the identity cell as its score.

- **Claim under test.** The stage's error on held-out clients is a per-client offset: a client's
  boards share one basis error, so a per-client term is the right shape to correct it. The opposite
  reading: the error is per-board variation, and no per-client correction can address it.
- **Null hypothesis (H0).** The between-client share of the squared offset is under `0.50`, or no
  client's mean offset reaches `1.0` cell. **Refutation condition:** share `>= 0.50` and some client's
  mean offset `>= 1.0` cell.
- **Population:** the `15` held-out boards over `console_tv_v4`, `mobile_dark_v4`, `mobile_light_v4`,
  enumerated from the committed sampler; one condition (`stage`), the same detector and scorer that
  produced `0.847703`. The `0.0`-crossing F1 must reproduce `0.847703` to `1e-9` or the card is void.
- **Admission:** frozen checkpoint `runs/exp026-fit`, `a9fcba2c...`, `1,024` steps, `corpus-valid`,
  one raster per board, one declared seed, `15` of `15` boards read with none excluded. No training,
  nothing fitted, no threshold swept.
- Kill: declared above - `basis-shared` only if the between-client share is at least `0.50` **and** a
  client's mean offset is at least `1.0` cell; otherwise `basis-per-board`. The score cell is the
  identity read, because no per-client transform exists in the committed artifacts to apply. All gates
  must be green or the verdict carries `refused` and cannot be cited.
- **Descriptive bars, not gates:** per-client mean offsets, their directions, within-client spread and
  per-board displacements are reported beside the verdict, so a reader sees the shape of the error.
- **Cost:** `600` s profile + `900` s read = **`1,500` s declared**, about `30` s expected (`15`
  frozen forwards plus one basis rebuild per board).
- **Disk:** `<= 0.02` GiB - one journal, one receipt, one log. No weights are written.

The seven DIRECTION section 2 answers: **mechanism** - the hypothesis is a per-client basis term; the
card measures whether such a term could explain the error. **information** - the read's own bases and
the measurement's reference lattice; no fitted quantity. **generalization** - the held-out client
split that produced the standing read. **population** - the `15` enumerated held-out boards.
**kill criterion** - numeric above (`0.50` share, `1.0` cell). **cost** - `1,500` s declared, about
`30` s expected, under `0.02` GiB. **learning-path check** - nothing is learned or fitted; the card
decides the shape of the next teacher card, it does not ship a read.

## EXP-038 - the per-board basis refinement: does a correction fitted on the mix transfer?

Status: **pre-registered before any EXP-038 receipt exists.** EXP-037 refused the per-client term and
named this one: `61.3%` of the stage's squared basis error is *within* a client, `4.803253` cells of
spread on the worst. This card applies a per-board correction and scores it on the held-out protocol,
instead of decomposing the error a second time.

- **Claim under test.** A per-board correction, fitted only where a fit belongs - the training mix -
  and driven by label-free board features, transfers to the held-out clients and lifts the read above
  the standing `0.847703`. The opposite reading: the correction does not transfer, and the per-board
  error stays where it is.
- **Null hypothesis (H0).** The refined arm reads under `0.847703 + 0.02 = 0.867703` on the `15`
  held-out boards. **Refutation condition:** the refined arm reads `>= 0.867703`.
- **Fit set (disjoint, asserted):** `training_population()`, `36` boards over the training split. The
  run asserts no fit board's name, split or client appears in the held-out enumeration; a shared
  board voids the card.
- **Fit:** ridge regression (`lambda = 1.0`, declared here) from eleven label-free features - the
  stage basis parameters, the anchor report's block counts, and the prepared image scale - to the
  per-board correction in cells. No held-out board, label or statistic enters the coefficients.
- **Population:** the `15` held-out boards over `console_tv_v4`, `mobile_dark_v4`, `mobile_light_v4`,
  enumerated from the committed sampler. Two arms, same checkpoint, detector, `0.0` crossing and
  scorer: `stage` (identity, no correction) and `refined`.
- **Admission:** frozen checkpoint `runs/exp026-fit`, `a9fcba2c...`, `1,024` steps, `corpus-valid`,
  one raster per board, one declared seed. No training, no threshold swept, no crossing fitted.
  The identity arm must reproduce `0.847703` to `1e-9` or the run is invalid.
- Kill: confirmed only if the refined arm reaches `0.867703` (`0.847703 + 0.02`); otherwise
  `refined-fails` with the measured margin. All gates must be green or the verdict carries `refused`
  and cannot be cited. The identity cell is never reported as a gain.
- **Descriptive bars, not gates:** per-board corrections, the fit's training RMSE against its
  no-correction baseline, and the refined arm's per-cell error and exact boards are reported beside
  the verdict.
- **Cost:** `600` s profile + `600` s fit + `900` s read = **`2,100` s declared**, about `90` s
  expected (`36` fit boards, `30` scored forwards). **Disk:** `<= 0.03` GiB - one fit journal, one
  read journal, one receipt, one log. No weights are written.

The seven DIRECTION section 2 answers: **mechanism** - a per-board correction of the stage's basis,
driven by features computable without labels. **information** - the stage's own basis and anchor
report; no held-out label and no held-out statistic. **generalization** - fitted on the training mix
and scored on the held-out client split, the only comparison that counts. **population** - `36` fit
boards, `15` held-out boards, enumerated and disjoint by assertion. **kill criterion** - numeric above
(`0.867703`). **cost** - `2,100` s declared, about `90` s expected, under `0.03` GiB.
**learning-path check** - the correction is a two-output ridge on eleven declared features, so it
cannot grow into a hand-designed classifier; if it does not transfer, it is refused rather than
widened.

## EXP-039 - the per-board self-consistency refinement: the last shape the basis refusals leave

Status: **pre-registered before any EXP-039 receipt exists.** EXP-037 refused the per-client constant and
EXP-038 refused the cross-board regression; both say the information that predicts a board's offset is
in that board's own pixels. This card tests the one shape that leaves: a shift chosen per board, from
that board's raster, with no fit and no cross-board function anywhere in it.

- **Claim under test.** A per-board shift selected from the board's own raster by the reader's own
  self-consistency carries enough signal to lift the held-out read above the standing `0.847703`. The
  opposite reading: the reader's confidence does not select the board's true shift, so the arm stays
  where it is and the stage basis is at its information limit.
- **Null hypothesis (H0).** The consistent arm reads under `0.847703 + 0.02 = 0.867703` on the `15`
  held-out boards. **Refutation condition:** the consistent arm reads `>= 0.867703`.
- **Selection, label-free, per board.** For each board the stage basis is held fixed except for a
  candidate shift, and the reader's own `0.0`-crossing decision is scored by the log-likelihood it
  assigns to that decision, `-log(1+exp(-|z|))` averaged over the `200` window cells. The highest mean
  score wins. The prior is uniform over the declared grid, so no weighting constant is invented; ties go
  to the smaller shift and then to the lexicographically first, so the choice is deterministic.
- **Grid, fixed here.** `+-2.0` cells at `0.5`-cell steps along the stage basis axes: `81` candidates,
  `2.828427` cells of reach. EXP-037's committed offsets run `0.197` to `13.005` cells, so the grid
  reaches `14` of `15` boards and cannot see `dev-6912-v1`'s `13.005`-cell offset. That board is
  reported separately in the aggregate rather than averaged away, and no larger grid is searched: a
  `26`-cell reach at this step is `105 x 105` forwards per board, and a local refinement is what the
  hypothesis claims to be.
- **Population:** the `15` held-out boards over `console_tv_v4`, `mobile_dark_v4`, `mobile_light_v4`,
  enumerated from the committed sampler. Two arms, same checkpoint, detector, `0.0` crossing and
  scorer: `stage` (identity) and `consistent` (the chosen shift).
- **Admission:** frozen checkpoint `runs/exp026-fit`, `a9fcba2c...`, `1,024` steps, `corpus-valid`, one
  raster per board, one declared seed. No training, no threshold swept, no crossing fitted, and no
  held-out offset, label or client identity is read during selection. The identity arm must reproduce
  `0.847703` to `1e-9` or the run is invalid.
- Kill: confirmed only if the consistent arm reaches `0.867703` (`0.847703 + 0.02`); otherwise
  `consistent-fails` with the measured margin. All gates must be green or the verdict carries `refused`
  and cannot be cited. The identity cell is never reported as a gain.
- **Descriptive bars, not gates:** each board's chosen shift beside EXP-037's measured offset, how many
  reachable boards move closer to their offset, and the arm's per-cell error and exact boards.
- **Cost:** `2,400` s declared, about `750` s expected (`1,245` forwards at the `0.6` s measured on
  EXP-038's read) . **Disk:** `<= 0.03` GiB - one read journal, one receipt, one log. No weights are
  written.

The seven DIRECTION section 2 answers: **mechanism** - a per-board shift of the stage basis, chosen by a
label-free self-consistency score on the reader's own decision. **information** - the board's own raster
under `81` candidate lattices; no held-out label, offset or client identity. **generalization** - the
shift is computed per board and never fitted, so nothing has to transfer: the test is whether a board's
own confidence finds its own offset. **population** - `15` held-out boards, enumerated. **kill
criterion** - numeric above (`0.867703`). **cost** - `2,400` s declared, about `750` s expected, under
`0.03` GiB. **learning-path check** - it adds no parameter and no fit, so it cannot grow into a
hand-designed classifier; if it fails, the lattice line closes on measurement and the next work is the
reader's occupancy head, not the lattice.

## EXP-040 - the occupancy head: what the checkpoint's head can reach, and what a head costs

Status: **pre-registered before any EXP-040 receipt exists.** The lattice line is closed on measurement
(EXP-037, EXP-038, EXP-039) and EXP-035 measured the residual as per-cell label error, so the recorded
next object is the reader's occupancy head. This card asks the question that decides whether the
existing head can carry it at all.

- **Claim under test.** No decision rule on the logits of the checkpoint's one cell-wise occupancy head
  reaches `0.847703 + 0.02 = 0.867703`; the loss is the head, not the `0.0` crossing. The opposite
  reading: a threshold on the same logits reaches the bar, and the next card is a calibrated crossing.
- **What the checkpoint exposes, measured not assumed.** `runs/exp026-fit` is `TetrisStateNet-M2` with
  `component_capacity: 0`: one `Linear(dim, 1)` occupancy head over the axial decoder, with `semantic`
  and `observability` beside it, and no component structure, no separate occupancy module and no
  per-component occupancy output. A different head is new parameters, and this card fits nothing: the
  population it may be scored on is the population it may not fit.
- **Pre-run arithmetic, stated before execution.** The `0.0` crossing reads `0.847703` at a `0.063`
  per-cell error. The oracle bound is the best F1 any threshold on these logits admits, so it can
  deliver at most the head's own ordering: predicted `[0.850, 0.880]`, i.e. at most `+0.032` over the
  `0.0` crossing and under the bar, verdict `readout-saturated`. **The ceiling this card can win is
  `0.051191`**, the whole lattice line's remaining worth to the oracle read, because the card never
  moves the lattice. **Any bound above `0.918894`** (`0.898894 + 0.02`, the best number this checkpoint
  has produced at any lattice) is too large to be a real read: it would mean the bound is selecting
  with the labels, and the card refuses that as instrument error rather than reporting it as a gain.
- **Exactness arithmetic.** The release gate needs `0.026%` per-cell error. The card reports the
  per-cell error at the bound beside `(1 - error)**200`, the per-board exact probability at `200` cells,
  so no exact-board claim can be made that the arithmetic forbids.
- **Admission:** frozen checkpoint `runs/exp026-fit`, `a9fcba2c...`, `1,024` steps, `corpus-valid`,
  one raster per board, one declared seed. No training, no threshold fitted on one board and applied to
  another, and no held-out label read before a score is taken. The identity arm must reproduce
  `0.847703` to `1e-9` or the run is invalid.
- **Population:** the `15` held-out boards over `console_tv_v4`, `mobile_dark_v4`, `mobile_light_v4`,
  enumerated from the committed sampler. **Nothing is fitted**, on this population or any other: the
  identity arm is the only scored number, and the bound selects its threshold with the labels and is
  therefore reported as a bound that can never be cited as a read.
- Kill: `readout-saturated` only when the oracle bound is under `0.847703 + 0.02 = 0.867703`; otherwise
  `readout-shortfall` with `bound - identity` as the gap a decision rule could win. All gates must be
  green or the verdict carries `refused`. The identity cell is never reported as a gain.
- **Mechanism diagnostic:** error rate by `|logit|` bucket. Errors as confident as the correct cells are
  the signature of a head that cannot express the cell; errors bunched near `0` are a decision point the
  read could still move.
- **Cost:** `900` s declared, about `20` s expected (`15` forwards, no fit). **Disk:** `<= 0.03` GiB -
  one read journal, one receipt, one log. No weights are written.

The seven DIRECTION section 2 answers: **mechanism** - none is added; the card measures the reach of the
head the checkpoint has. **information** - the head's own logits on the held-out boards; no new input.
**generalization** - nothing is fitted, so nothing has to transfer; the bound is over the deciding
boards themselves. **population** - `15` held-out boards, enumerated, fit population empty. **kill
criterion** - numeric above (`0.867703`). **cost** - `900` s declared, about `20` s expected, under
`0.03` GiB. **learning-path check** - it adds no parameter and no fit; if the bound is saturated, the
next object is a rebuilt head with `component_capacity > 0`, whose price is the measured `1,024`-step
fit (`2,254.717` s in `runs/exp026-fit-job.json`) plus its own corpus gate, and that must be its own
card because a rebuilt head is trained on the mix and the mix is not this card's population.

## EXP-041 - the capacity lever at the priced budget: does joint component structure replace the occupancy read?

Status: **pre-registered before any EXP-041 profile, fit or receipt exists.** EXP-040 closed the
readout: the checkpoint's one `Linear(dim, 1)` occupancy head admits at most `0.862637` even with a
label-chosen threshold, so the next object is parameters. This card spends the parameters the
repository can actually express.

- **Claim under test.** A fit with `component_capacity > 0` at the priced budget replaces the
  occupancy read iff its `0.0`-crossing F1 reaches `0.862637` (AGENTS clause 5, the head it
  replaces); it makes a claim iff it reaches `0.867703` (the bar). The two numbers are reported
  separately and never merged.
- **Mechanism, measured not assumed.** `component_capacity` is not a wider occupancy head. V-082
  measured the configuration parameter-identical across `10..64`: it bounds the component decoder's
  slots, adds M3 queue/hold decoders beside the unchanged `Linear(dim, 1)` occupancy head, and
  switches the input policy to `M3-final-capture-v1`. Twelve M3 occupancy lever passes
  (`M3_OCCUPANCY_*`) moved ordering but never the standing `0.0` F1, all at `64` steps. What is
  genuinely untested is this lever **at `1,024` steps on the `v4m` mix, read at the canonicalized
  stage lattice under the bar**. A refusal here is a verdict about the lever the checkpoint
  exposes, not about "a wider head" - the tree has no way to widen the occupancy head, and that
  absence is itself part of the result.
- **Pre-run arithmetic, stated before execution.** The lever must find `0.005066` F1 more than the
  old head's entire label-chosen ordering, plus `0.005066` again to claim: `0.862637` to replace,
  `0.867703` to claim. It cannot load the M2 trunk (config differs, the trainer refuses), so it
  starts fresh; the fresh-start confound is declared, not discovered later. Predicted
  `0.45-0.75` F1 at `0.0`, i.e. `refused`, because (a) a fresh start is weaker than the curated
  chain, and (b) twelve lever passes at `64` steps never moved this read. **Any F1 above
  `0.918894`** is refused as instrument error: it is the best number this checkpoint family has
  produced at any lattice.
- **Exactness arithmetic.** The release gate needs `0.026%` per-cell error. The card reports the
  per-cell error at `0.0` beside `(1 - error)**200`, so no exact-board claim follows from a single
  board. At the old head's `0.05` the per-board exact probability is `3.5e-5`.
- **Population:** Fit: the `v4m` training mix, `36` boards, `1,024` steps, seed `20261026`, no
  early stop. Scored: the `15` held-out boards over `console_tv_v4`, `mobile_dark_v4`,
  `mobile_light_v4` from the committed sampler, disjoint from the fit split. Nothing is fitted on
  the scored boards. The read also re-scores `runs/exp026-fit` through the same code path and must
  reproduce `0.847703` to `1e-9`, or the instrument is invalid.
**Amendment 1 (before any study receipt; the launch it replaces is `runs/exp041-profile-job.json`,
refused in `5.072` s at `1cacbd6`).** The first admission was refused at once: M3 component targets
require *unchanged fully valid source pixels*, and `v4m` frames above `512` px are resized, so the
capacity lever cannot train on the replacement's corpus at the published capture size (V-261). No
number was claimed from it. The arm is therefore moved to the lever's own published space, which is
also the only space it has ever been trained in: the default `v3` stream corpus under
`M3-final-capture-v1`, continued from the curated M3 start `runs/m3-percell-balance-r1` (weights
`9ae1fef9f649...`, `128` steps, seed `20261026`) at the published M3 objective (`component_capacity`
`64`, `component-identity-readout positional`, `component-endpoint-term length`, `occupancy-factor`
`4`, `occupancy-positive-weight` `4`, `occupancy-detail` `1`), for `1,024` new steps - sixteen times
the `64`-step budget at which twelve lever passes were refused. The scored population is unchanged:
the `15` held-out `v4b` boards, through the same read that reproduces `0.847703` on `runs/exp026-fit`.
**The confound is declared, not discovered later:** this arm trains in the `v3` space and is scored in
the `v4b` space, so a refusal measures the lever *and* the space together and cannot separate them;
the pre-run prediction stays `refused`, now for three stated reasons (cross-space transfer, the
unchanged linear occupancy head, and twelve prior lever refusals), and the arithmetic it must beat is
unchanged at `0.862637` to replace and `0.867703` to claim.

- Kill: `claimed` iff F1 at `0.0` >= `0.867703`; `replaced` iff >= `0.862637`; otherwise
  `refused`. Any gate failure yields `refused`. A best threshold chosen with the labels is reported
  only as a bound and is never the verdict.
- **Admission:** a two-step `--profile-square` run of the exact fit configuration, then the fit
  with `--admission` naming it. The profile is refused if corpus, curriculum, config or thread
  policy differs from the fit.
- **Cost:** profile `<= 420` s declared, about `40` s expected; fit `1,024` steps at `<= 3,200` s
  internal (`3,400` s runner), predicted about `2,550` s from the measured `2.478` s/step of the M3
  arms; read about `40` s. **Disk:** `<= 1.5` GiB - one checkpoint, one summary, snapshots at the
  declared interval, one journal.

The seven DIRECTION section 2 answers: **mechanism** - M3 component decoders, capacity `64`, the
only parameter-capacity lever the tree exposes. **information** - the same `v4m` synthetic stream;
no new input. **generalization** - trained on the mix, scored on the held-out client split.
**population** - `36` fit boards, `15` scored boards, disjoint. **kill criterion** - numeric above
(`0.862637` / `0.867703`). **cost** - `3,200` s declared, about `2,550` s expected, `<= 1.5` GiB.
**learning-path check** - it adds parameters and a fit, so it is its own card; it cannot inherit the
M2 trunk, and its fresh start is declared in the arithmetic rather than excused after the result.

### Result (2026-11-24) - `refused`

*Recorded after the declared read at clean head `014b05e`. The card body above is the pre-registration and
stays unedited; the expectations it declared are compared below.*

- **Verdict of record: `refused`.** The fitted head reads `0.639409` F1 at the `0.0` crossing
  (`0.211667` per-cell error, `0` exact boards): `-0.223228` to the `0.862637` replacement bar and
  `-0.228294` to the `0.867703` claim bar. Its label-chosen bound is `0.744388`, also below the
  replacement bar, so no threshold rescues the arm. All four gates pass (`population`, `reference`,
  `capacity`, `bound`); the reference re-scores `runs/exp026-fit` to `0.847703` on the same pass.
- **The declared prediction held.** The card predicted `refused` at `0.45-0.75`; the measured
  `0.639409` sits inside that range. The amendment's three stated reasons - cross-space transfer, the
  unchanged linear occupancy head, and twelve prior lever refusals - are the mechanism the result
  confirms.
- **Why, measured.** Errors run through every confidence band: `0.559809` at `|logit| < 0.5`,
  `0.342593` at `0.5-1`, `0.222` at `1-2` and `0.150483` at `>= 2`, against the M2 head's `2.1%` in
  the most confident band. That is a model that does not represent the scored population, not a
  displaced crossing.
- **What it refuses.** The capacity lever as a replacement path; a like-for-like test against the M2
  trunk until a v4-native capture path exists (V-261); and EXP-040's premise that `component_capacity`
  is a wider occupancy head (V-082).
- **Receipts.** Fit `runs/exp041-fit-r3-job.json` (`passed`, `2,286.741` s, head `c08665b`); read
  `runs/exp041-read-r3-job.json` (`passed`, `59.340` s, head `014b05e`); aggregate
  `docs/evidence/exp041-capacity/result.json`; narrative `docs/EXP041_CAPACITY.md`.
- **Cost against the declared ceilings.** Profile `112.532` s of `420`; fit `2,286.741` s of `3,200`
  (`3,400` runner); read `59.340` s. Disk `0.788` GiB of the declared `<= 1.5` (one checkpoint, its
  snapshots and the journals).

## EXP-042 - the capacity lever in its own space: does v4-native capture lift the arm?

Status: **pre-registered before any EXP-042 profile, fit or receipt exists.** EXP-041 refused the
capacity lever with the v3-to-v4b space change declared as an inseparable part of the result (V-261).
This card removes that confound and spends a pilot budget on the question it leaves open: with the
pixels drawn natively in the scored space, does the lever read at the head it replaces?

- **Claim under test.** A `component_capacity 64` fit trained on the v4 stream (`v4m`) through the
  native-capture path replaces the occupancy read iff its `0.0`-crossing F1 reaches `0.862637`
  (AGENTS clause 5, the head it replaces); it makes a claim iff it reaches `0.867703` (the bar).
  The two numbers are reported separately and never merged.
- **Mechanism, measured not assumed.** V-261 is closed by `--native-capture`: a v4 client whose saved
  capture exceeds the model side is drawn again with its playfield cell and its capture side scaled
  together, so the prepared pixels are the drawn pixels (no preparation resize) and every pixel is
  opaque (`valid` all true inside the raster), which is what `targets_for` requires for component
  targets. The policy is refused outside the v4 corpora, recorded in the recovery contract as
  `native_capture`, compared by the resource admission, and its per-case record names the redraw
  (`source_capture`, `source_cell`, `cell`, `attempts`, `image_size`). It changes no v3 pixel.
- **Pre-run arithmetic, stated before execution.** The v3 arm read `0.639409` at `0.211667` per-cell
  error (`-0.223228` to the replacement bar); its errors ran through every confidence band, which is
  the cross-space signature this card removes. The lever itself is unchanged - the same twelve M3
  queue/hold decoders beside the unchanged `Linear(dim, 1)` occupancy head - and the head it must
  beat is `0.862637`. Predicted `refused` at `0.55-0.80`: the space moves the arm by a large amount,
  but not by the `0.22` the v3 arm lost, and no capacity arm has yet moved the occupancy ordering.
  **Any F1 above `0.918894`** is refused as instrument error: it is the best number this checkpoint
  family has produced at any lattice.
- **Exactness arithmetic.** The release gate needs `0.026%` per-cell error; the card reports the
  per-cell error at `0.0` beside `(1 - error)**200`, so no exact-board claim follows from one board.
- **Population:** Fit: the `v4m` training mix, `36` boards, `256` steps, seed `20261026`, fresh start
  (the M3 chain is a v3-space artifact and inheriting it would reintroduce the confound), no early
  stop. Scored: the same `15` held-out `v4b` boards EXP-040 and EXP-041 read, disjoint from the fit
  split. Nothing is fitted on the scored boards. The read re-scores `runs/exp026-fit` through the same
  code path and must reproduce `0.847703` to `1e-9`, or the instrument is invalid.
- Kill: `claimed` iff F1 at `0.0` >= `0.867703`; `replaced` iff >= `0.862637`; otherwise `refused`.
  Any gate failure yields `refused`. A best threshold chosen with the labels is reported only as a
  bound and is never the verdict.
- **Admission:** a two-step `--profile-square` run of the exact fit configuration with
  `--native-capture --corpus v4m --capture-max-side 512`, then the fit with `--admission` naming it.
  The profile is refused if corpus, curriculum, capture policy, config or thread policy differs.
- **Cost:** profile `<= 420` s declared (about `60` s expected); fit `256` steps at `<= 1,500` s
  internal (`1,600` s runner), predicted about `600` s from the measured `2.29` s/step of the M3 arms
  at `512`; read about `60` s. **Disk:** `<= 0.8` GiB - one checkpoint, snapshots at the declared
  interval, one summary and its journals.

The seven DIRECTION section 2 answers: **mechanism** - the v4-native capture policy plus the M3
component decoders at capacity `64`; **information** - the v4 synthetic stream, no new input;
**generalization** - trained on the mix, scored on the held-out client split, both in v4;
**population** - `36` fit boards, `15` scored boards, disjoint; **kill criterion** - numeric above
(`0.862637` / `0.867703`); **cost** - `1,500` s declared, about `600` s expected, `<= 0.8` GiB;
**learning-path check** - it adds parameters and a fit, so it is its own card, and the capture policy
is a declared pixel recipe rather than a hand-designed statistic: it decides where pixels are drawn,
never which cell is occupied.

### Result (2026-11-24) - `refused`, with the confound removed

*Recorded after the declared read at clean head `0faa968`. The card body above is the pre-registration
and stays unedited; the expectations it declared are compared below.*

- **Verdict of record: `refused`.** The v4-native head reads `0.663170` F1 at the `0.0` crossing
  (`0.192667` per-cell error, `0` exact boards): `-0.199467` to `0.862637` and `-0.204533` to
  `0.867703`. Its label-chosen bound is `0.808950` (threshold `4.419709`), also below the replacement
  bar. All five gates pass - `population`, `reference`, `capacity`, `bound` and the new `native` gate
  (`native_capture True/True, side 512, max input pixels 262144 <= 262144`).
- **Capture, training and scoring all happened in v4.** The fit is `256` steps on `v4m` through
  `--native-capture` (`471.206` s of the `1,500` priced), the profile `170.307` s, the read `21.766` s
  on the same `15` held-out `v4b` boards, re-scoring `runs/exp026-fit` to `0.847703` on the same pass.
  V-261 is closed by this run.
- **The declared prediction held.** Predicted `refused` at `0.55-0.80`; `0.663170` sits inside it.
- **What the path changed, measured.** The v3 arm read `0.639409`; the v4-native arm reads `0.663170`,
  `+0.023761`. The space was therefore worth about `0.024` F1, not the `0.223228` gap: the cross-space
  confound was real but small, and the shortfall is the head and the `256`-step budget, not the space.
  The confidence profile agrees - `0.407407` below `0.5`, `0.246445` at `0.5-1`, `0.354582` at `1-2`
  and `0.150301` at `>= 2`, against the M2 head's `2.1%` in the most confident band.
- **What it refuses.** The capacity lever in its own space at the pilot budget; a claim that the
  v3-to-v4b transfer was the whole story; and EXP-040's "rebuilt occupancy head" reading of
  `component_capacity` (V-082) for good.
- **Receipts.** Profile `runs/exp042-profile-r2-job.json` (`passed`, `170.307` s); fit
  `runs/exp042-fit-r3-job.json` (`passed`, `471.206` s, checkpoint `8988686a9282`); read
  `runs/exp042-read-r3-job.json` (`passed`, `21.766` s, head `0faa968`); aggregate
  `docs/evidence/exp042-v4native/result.json`; narrative `docs/EXP042_V4NATIVE.md`.
- **Cost against the declared ceilings.** Profile `170.307` s of `420`; fit `471.206` s of `1,500`
  (`1,600` runner); read `21.766` s. Disk inside the declared `<= 0.8` GiB.

## EXP-043 - the declared trunk-width lever, run against 0.862637 in the v4-native space

- **Trial:** EXP-043. **One variable:** `--trunk-dimension` (`192` control, `240` lever). Every other
  argument is identical to EXP-042's fitted arm.
- **Question:** at a matched fresh start in the v4-native space, does a wider decision path reach the
  occupancy head's best possible read, `0.862637`, on the same `15` held-out boards?
- **Hypothesis (declared before any receipt):** the residual is a decision-path capacity bound, so the
  `240` arm clears `0.862637` where the `192` arm did not.
- **Null hypothesis:** width does not move the read; the `240` arm stays below `0.862637` and its
  difference from the control is inside the paired noise of one seed.
- **Prediction:** both arms `refused`; lever F1 in `0.63-0.72`; `lever - control` in `0.000-0.020`
  F1 (the v3 paired pass was `capacity_null` at this rung, and EXP-042 measured the head, not the
  space, as the binding term).
- Population: the same `15` held-out `v4b` boards EXP-042 read, enumerated by
  `reader_trial_read.heldout_population`; training is `v4m`, disjoint from them.
- **Candidate values:** exactly `192` and `240`, both admitted; no third rung and no tuning after the
  numbers. `240` is the declared wider identity (`TetrisStateNet-M3-W48x96x192x256-D240`).
- Admission: each arm must pass its own 2-step square profile with `--native-capture` at side
  `512`, and the read's `width` gate must see `config.dimension == arm`, `arguments.trunk_dimension
  == arm`, the matching architecture name, seed `20261026` and corpus `v4m`.
- Kill: a read below `0.862637` refuses the lever; a pair whose activation is
  indistinguishable (identical per-board F1 on all `15` boards) is `inactive`, not a null; a lever
  above the control but below the bar is reported as a width effect that does not pay for the bar.
- **Decision rule (fixed now):** the lever is **accepted** iff its `0.0`-crossing F1 on the `15`
  boards reaches `0.862637` (replacement) or `0.867703` (claim). Otherwise it is **rejected**, and
  the paired delta `lever - control` is reported as measured, never as a reason to accept.
- **Cheapest instrument:** the two `256`-step fits and their reads; no third arm, no sweep.
- Cost: profile `<= 420` s each, fit `<= 1,500` s internal (`1,600` runner) each, read `<= 900` s
  each, runner ceiling `4,096` MiB, `--threads 1`, one heavy job at a time.
- Disk: `<= 0.8` GiB for the two arms together (256-step fits keep at most three snapshots and no
  optimizer state).
- **Receipts:** profiles `runs/exp043-base-profile-job.json`, `runs/exp043-d240-profile-job.json`;
  fits `runs/exp043-base-fit-job.json`, `runs/exp043-d240-fit-job.json`; reads
  `runs/exp043-read-base.json`, `runs/exp043-read-d240.json`; aggregate
  `docs/evidence/exp043-trunkwidth/result.json`.
- **Seven answers.** **mechanism** more decision-path capacity at the `Linear(dimension, 1)` head;
  **information** none added (same pixels, labels and budget); **generalization** the deciding
  population is the held-out client split, not the training mix; **population** `15` held-out boards;
  **kill criterion** the numeric rule above; **cost** priced above; **learning-path check** the width
  fork is the recorded next object in CONTINUATION_STATE and AGENTS clause 5, and V-082 shows
  `component_capacity` cannot express it.

### Result (2026-11-24) - `rejected`: width moves the read by less than the claim floor

*Recorded after the declared reads at clean heads `688a579` (control) and `965129c` (lever). The card
body above is the pre-registration and stays unedited.*

- **Verdict of record: rejected.** The `240` lever reads `0.683138` F1 at the `0.0` crossing
  (`0.171` per-cell error) against `0.663170` for the `192` control: a paired delta of `+0.019968`,
  `-0.179499` to `0.862637` and `-0.184565` to `0.867703`. Both arms `refused`; the bound
  (`0.713351`) is also below the bar. All gates pass on both arms, including `width` and `native`.
- **The declared prediction held**: `refused`, lever inside `0.63-0.72`, delta inside `0.000-0.020`.
- **The size matters.** `+0.019968` is below the programme's own `0.020` claim floor, so the lever is
  not merely short of the bar: at this budget it is not a claimable improvement at all. It is positive
  on `11` of `15` boards, so the direction is real but small.
- **The control is an instrument check**: it reproduces EXP-042's `0.663170` / `0.192667` /
  bound `0.808950` to the digit.
- **Cost against the ceilings.** Profiles `63.391` s and `70.950` s of `420`; fits `470.020` s and
  `553.849` s of `1,500`; reads under `900` s each; both inside the `4,096` MiB ceiling and the
  `<= 0.8` GiB disk budget.
- **Receipts.** `runs/exp043-read-base-job.json`, `runs/exp043-read-d240-job.json`, the four
  profile/fit receipts, aggregate `docs/evidence/exp043-trunkwidth/result.json`, narrative
  `docs/EXP043_WIDTH.md`.

## EXP-044 - the longer v4-native schedule at both trunk widths

- Trial: EXP-044. **One variable:** `--trunk-dimension` (`192` control, `240` lever). Every other
  argument is identical to EXP-043's arms except the budget, which EXP-043's declared branch priced.
- Question: was EXP-043's `+0.019968` a budget artifact rather than a real null? At `1,024` steps
  in the v4-native space, do the two widths separate by more than the `0.020` claim floor, and does
  either reach `0.862637` on the same `15` held-out boards?
- Hypothesis (declared before any receipt): the width gap at `256` steps was budget-limited, so at
  `1,024` steps the lever clears the `0.020` F1 claim floor over the control while both arms may still
  sit below the replacement bar.
- Null hypothesis: the gap stays below `0.020` and the lever stays below `0.862637`, so width does
  not separate at any budget this programme can price.
- Prediction: both arms `refused`; control F1 in `0.68-0.76`; lever F1 in `0.70-0.78`; paired
  `lever - control` in `+0.005` to `+0.040`; positive on at least `9` of `15` boards; the lever below
  `0.862637`.
- Population: the same `15` held-out `v4b` boards EXP-042/EXP-043 read, enumerated by
  `reader_trial_read.heldout_population`; training is `v4m`, disjoint from them.
- Candidate values: exactly `192` and `240`; no third width, no seed change, no tuning after the
  numbers. `240` is the declared wider identity (`TetrisStateNet-M3-W48x96x192x256-D240`).
- Admission: each arm must pass its own 2-step square profile with `--native-capture` at side
  `512`; the read's `width` gate must see `config.dimension == arm`, `arguments.trunk_dimension ==
  arm`, the matching architecture name, seed `20261026`, corpus `v4m` and `steps == 1024`.
- Kill: a read below `0.862637` refuses the lever; a paired delta below the `0.020` F1 floor is
  reported as "width does not separate at this budget" and retires the rung; identical per-board F1 on
  all `15` boards is `inactive`. No re-run for a better seed.
- Decision rule (fixed now): the lever is **accepted** iff its `0.0`-crossing F1 reaches
  `0.862637` (replacement) or `0.867703` (claim). Separately, the width signal is **`above_floor`**
  iff `lever - control >= 0.020`. A read that misses the bar is `rejected` regardless of the signal.
- Cheapest instrument: the two `1,024`-step fits and their reads; no third arm, no sweep.
- Cost: profile `<= 420` s each; fit `<= 2,800` s internal (`3,200` s runner) each; read `<= 900` s
  each; runner ceiling `4,096` MiB; `--threads 1`; one heavy job at a time. Priced from EXP-043's
  measured `1.836` s/step (`192`) and `2.164` s/step (`240`), i.e. `~1,880` s and `~2,216` s.
- Disk: `<= 0.8` GiB for the two arms together (three snapshots, no optimizer state).
- **Receipts:** profiles `runs/exp044-base-profile-job.json`, `runs/exp044-d240-profile-job.json`; fits
  `runs/exp044-base-fit-job.json`, `runs/exp044-d240-fit-job.json`; reads
  `runs/exp044-read-base.json`, `runs/exp044-read-d240.json`; aggregate
  `docs/evidence/exp044-trunkwidth-longer/result.json`.
- Seven answers. **mechanism** more decision-path capacity at the `Linear(dimension, 1)` head,
  given enough optimisation to use it; **information** none added (same pixels, labels, widths); 
  **generalization** the deciding population is the held-out client split, not the training mix;
  **population** `15` held-out boards; **kill criterion** the numeric rule above; **cost** priced
  above; **learning-path check** it is the exact object EXP-043's declared branch named, at the same
  two widths.

### Result (2026-11-24) - `refused`: the width signal is real and budget-gated, the lever still short

*Recorded after the declared reads at clean heads (`runs/exp044-read-base-job.json`,
`runs/exp044-read-d240-job.json`, both at `08e7e72`). The card body above is the pre-registration and
stays unedited.*

- **Verdict of record: refused.** The `240` lever reads `0.756720` F1 at the `0.0` crossing
  (`0.117667` per-cell error) against `0.631462` for the `192` control (`0.221`): a paired delta of
  `+0.125258`, `-0.105917` to `0.862637` and `-0.110983` to `0.867703`. Both arms `refused`; the
  bounds (`0.792880` lever, `0.817494` control) are below the bar too. All gates pass on both arms,
  including `width` and `native`.
- **The width signal is above the floor**: `+0.125258 >= 0.020`, positive on `13` of `15` boards.
  The width axis is not inert at this budget; the 256-step `+0.019968` was a budget artefact.
- **The declared prediction is recorded as missed, not as held.** The verdict, the lever's range
  (`0.756720` inside `0.70-0.78`) and the positive count (13, predicted at least 9) held. The
  control missed low (`0.631462` against `0.68-0.76`) and the delta missed high (`+0.125258` against
  `+0.005` to `+0.040`). Both misses are in the aggregate's `missed_clauses`.
- **The control regressed with the budget.** `192` reads `0.631462` at 1,024 steps against
  `0.663170` at 256 (`-0.031708`), while the lever gained `+0.073582` (`0.683138 -> 0.756720`).
  Longer training is not uniformly better; it helps only the arm with the capacity to use it.
- **Cost against the ceilings.** Profiles `64.365` s and `71.033` s of `420`; fits `1,699.586` s and
  `1,899.184` s of the `2,800` s internal wall (`3,200` s runner); reads `23.323` s and `61.851` s of
  `900`; both inside the `4,096` MiB ceiling and the `<= 0.8` GiB disk budget.
- **Receipts.** `runs/exp044-read-base-job.json`, `runs/exp044-read-d240-job.json`, the four
  profile/fit receipts, aggregate `docs/evidence/exp044-trunkwidth-longer/result.json`, narrative
  `docs/EXP044_LONGER.md`; pre-registration commit `08e7e72`.
- **Disk deviation, recorded (V-270).** The card priced `<= 0.8` GiB on three snapshots, but
  `--checkpoint-every 128` retained eight training snapshots per fit: `815` MiB (`192`) and
  `1.1` GiB (`240`), `1.9` GiB for the two arms, plus `256`/`335` MiB for the admission profiles.
  No evidence was deleted. The claim and the reads are unaffected; the cost model is corrected.
- **Next object as the declared branch names it.** A signal above the floor with a read below the bar
  is the canonicalizer branch: scored at this measured `240`/`1,024` baseline on the same fifteen
  boards. No third width, no seed change, no schedule-length arm at `192`.

## EXP-045 - the learned canonicalizer against the deterministic stage at the 240/1,024 baseline

- Trial: EXP-045. One variable: **which canonicalizer places the lattice** for the frozen `240`
  checkpoint at 1,024 steps. Control is the deterministic stage's anchors (`box_search.detect_box`
  then `column_consensus.anchor_lattice`), whose read EXP-044 already committed at `0.756720`. Lever
  is the same frozen weights read at the checkpoint's own learned lattice (`decode_lattice`). No
  training, no new fit, no third condition beyond the oracle ceiling.
- Question: at the measured baseline, is the checkpoint's own learned lattice a better canonicalizer
  than the deterministic stage, and does either reach `0.862637` on the same `15` held-out boards?
- Hypothesis (declared before the aggregate exists): the end-to-end lattice learned as a by-product of
  the occupancy objective is weaker than the stage's anchors on the deciding clients, so the stage
  keeps rank and the learned canonicalizer needs its own lattice objective.
- Null hypothesis: the learned lattice matches or beats the stage (delta at or above `+0.020`), so the
  deterministic stage is no longer needed for placement.
- Prediction: lever F1 in `0.66-0.76`; paired `own - stage` in `-0.100` to `0.000`; positive on at
  most `4` of `15` boards; verdict `refused`; preference `stage-over-learned`; the granted-lattice
  oracle at or above `0.86`.
- Instrument disclosure (recorded, not hidden): before this card the reader's condition semantics were
  checked on `3` of the `15` deciding boards (`dev-6912-v0..v2`): `own` read `0.704545`, `0.727273`,
  `0.722689` and `stage` reproduced EXP-044's committed `0.813953`, `0.598131`, `0.784000` exactly.
  Those three values inform the prediction's range; the decision is over the pooled `15` boards and no
  parameter was tuned to them.
- Population: the same `15` held-out `v4b` boards EXP-042/043/044 read, enumerated by
  `reader_trial_read.heldout_population`; no training population is scored.
- Admission: the frozen checkpoint must be `runs/exp044-d240-fit` at weights
  `f2c7bbd1...c3f9f8c`, `status complete`, `1,024` steps, architecture
  `TetrisStateNet-M3-W48x96x192x256-D240`; the control condition must reproduce `0.756720` to `1e-9`;
  all `15` boards must score under every condition; the stage's own displacement must stay at or below
  `1.5` cells.
- Kill: a lever below `0.862637` is `refused`; a paired delta at or below `-0.020` makes the stage the
  preferred canonicalizer; a delta at or above `+0.020` makes the learned lattice preferred but claims
  nothing below the bar. No re-run for a better seed or a different threshold.
- Decision rule (fixed now): verdict `claimed` at or above `0.867703`, `replaced` at or above
  `0.862637`, else `refused`; separately `learned-over-stage` iff `own - stage >= +0.020`,
  `stage-over-learned` iff `<= -0.020`, else `tie`. The oracle is a ceiling and never decides.
- Cheapest instrument: one read of the frozen checkpoint with the existing stage instrument
  (`scripts/reader_stage_read.py --trial EXP-045`), three conditions, no fit.
- Cost: read `<= 900` s, `45` work items, `4,096` MiB, `--threads 1`; no training; the control is the
  committed EXP-044 read.
- Disk: `<= 64` MiB of new artifacts (one read JSON and its receipt, one aggregate); the EXP-044 fit
  stays under its own card's retained bytes and no snapshot is written.
- Receipts: `runs/exp045-read-job.json` (runner) and `runs/exp045-read.json` (read); control
  `runs/exp044-read-d240.json`; aggregate `docs/evidence/exp045-canonicalizer/result.json`.
- Seven answers. **mechanism** whether the checkpoint's learned placement is competitive with the
  deterministic stage's anchors at the same frozen weights; **information** none added (same pixels,
  same weights, same population); **generalization** the deciding population is the held-out client
  split; **population** `15` held-out boards; **kill criterion** the numeric rule above; **cost**
  priced above; **learning-path check** it is the canonicalizer branch EXP-044's Result named, using
  the instrument EXP-030 built rather than a new harness.

### Result (2026-11-24) - `refused`: the learned lattice loses, and the granted-lattice ceiling drops below the bar

*Recorded after the declared read at `a669309` (`runs/exp045-read-r3-job.json`). The card body above
is the pre-registration and stays unedited.*

- **Verdict of record: refused.** The checkpoint's own learned lattice reads `0.675567` at the `0.0`
  crossing against the deterministic stage's `0.756720`, a paired delta of `-0.081153`, positive on
  `1` of `15` boards. Against the bars: `-0.187070` to `0.862637`, `-0.192136` to `0.867703`. The
  rule's rank call is **`stage-over-learned`**: the deterministic stage remains the canonicalizer.
- **The control is an instrument check, and it held.** The stage condition reproduces EXP-044's
  committed `0.756720` to `1e-9`, board for board, on weights `f2c7bbd1` at `1,024` steps.
- **The oracle ceiling is the new number.** With the target lattice granted, the same frozen weights
  read `0.797222`, `-0.065415` short of `0.862637`. At EXP-029's checkpoint the granted read was
  `0.898894`; at this one it is `0.115672` lower. Even perfect geometry no longer reaches the bar,
  so the binding term has moved from the lattice to the occupancy head.
- **The prediction is recorded as missed on one clause.** Verdict, lever range (`0.675567` inside
  `0.66-0.76`), delta (`-0.081153` inside `-0.100` to `0.000`), positive count (`1`, at most `4`)
  and preference (`stage-over-learned`) all held; the oracle clause missed (`0.797222` against the
  predicted floor `0.86`), and the aggregate names it in `missed_clauses`.
- **Gate note, recorded rather than hidden.** `corpus_valid`, `label_integrity`,
  `population_identity`, `run_complete` and `source_identity` pass; `stage_sane` is red at
  `1.695097` cells against the inherited `1.5` constant (V-244, open, the same displacement EXP-030
  and EXP-031 measured). The refusal rests on the bar, not on that gate.
- **Cost.** Read `34.942` s of the `900` s cap, `45` work items, no fit, `4,096` MiB ceiling; one
  read JSON, one receipt and one aggregate, well inside the `64` MiB line. The two superseded
  attempts are history: `r1` died on an eager dict default, `r2` scored the wrong checkpoint and its
  `source_identity` gate refused it.
- **Next object, redrawn from the ceiling.** The learned canonicalizer is refused and the oracle says
  the head is now binding, so the next card is **the occupancy head at the stage lattice, at the
  `240`/`1,024` baseline**, not another lattice card. Receipts: `runs/exp045-read-r3-job.json`,
  `runs/exp045-read.json`, `docs/evidence/exp045-canonicalizer/result.json`,
  `docs/EXP045_CANONICALIZER.md`.

## EXP-046 - the occupancy head at the stage lattice, at the 240/1,024 baseline

- Trial: EXP-046. One variable: **the occupancy head** of the `240`/`1,024` v4-native fit. Control
  is the published `Linear(dim, 1)` head, whose stage-lattice read EXP-044 committed at `0.756720`
  on the fifteen held-out boards (weights `f2c7bbd1`). Lever is the same declared fit with a
  `64`-unit hidden layer between the cell feature and that same output layer
  (`Linear(240, 64) - GELU - Linear(64, 1)`), at the same seed `20261026`, `1,024` steps, corpus
  `v4m`, native capture and trunk dimension.
- Why the head is the object: EXP-045 measured the canonicalizer and refused it (`0.675567` learned
  against `0.756720` stage), while the granted-lattice ceiling for that *same* head fell to
  `0.797222`. That ceiling bounds geometry, not head capacity: it says no lattice reaches the bar
  with the existing head, so the remaining term is the head (EXP-040's label-chosen bound
  `0.862637` is that head's own measured saturation).
- Mechanism: a linear per-cell read cannot represent a nonlinear interaction among the `240` cell
  features; one hidden layer can gate and combine them before the logit. No feature, pixel, label
  or teacher is added.
- Ceilings, stated before the numbers: the **replacement bar `0.862637`** is the best read the head
  being replaced can produce with any threshold (AGENTS clause 5, EXP-040), and the **claim bar
  `0.867703`** is one `0.020` above the control. The oracle arm (granted lattice) is this head's
  geometry ceiling and never decides. EXP-045's `0.797222` is explicitly *not* a ceiling here: it
  bounds the old head under perfect geometry, not the new head's capacity.
- Decision rule (fixed now): verdict `claimed` at or above `0.867703`, `replaced` at or above
  `0.862637`, else `refused`; accepted only when every gate is green. Preference
  `head-over-control` iff the paired delta is at or above `+0.020`, `control-over-head` iff at or
  below `-0.020`, else `tie`. The sweep is reported for mechanism and never as the read.
- Prediction, registered before the fit: the head reads inside `0.76-0.82`, a paired delta inside
  `0.000` to `+0.060`, positive on at least `8` of `15` boards, preference `head-over-control`, and
  verdict `refused` (a real capacity gain below the replacement bar).
- Population and admission: `15` held-out development boards enumerated from the committed sampler;
  the fit admits `1,024` steps at `240` after a square resource profile, `4,096` MiB, `--threads 1`,
  seed `20261026`; no new fit beyond the one lever arm.
- Cheapest instrument: the lever fit itself (`scripts/train_m2_stream.py --head-hidden 64`) then one
  read at the stage lattice (`scripts/reader_head_read.py --trial EXP-046`), which also proves the
  paired initialization from `initial-weights.pt`.
- Cost: profile `<= 420` s, `2` work items; fit `<= 3,400` s runner and `2,800` s internal, `1,024`
  work items; read `<= 900` s, `30` items; all `4,096` MiB and one thread.
- Disk: `<= 0.6` GiB retained (one initial state `42` MB, eight snapshots `42` MB, logs and the
  read), inside the programme's `1.5` GiB ceiling; no optimizer state.
- Receipts: `runs/exp046-profile-job.json`, `runs/exp046-fit-job.json`,
  `runs/exp046-read-job.json`; control `runs/exp044-read-d240-job.json`; aggregate
  `docs/evidence/exp046-occupancy-head/result.json`.
- V-244 resolution (declared now): the stage-sanity gate is a *collapse guard*, not a quality bar.
  The genuine stage measures `1.695097` cells; EXP-031's deliberately wrong-convention control
  measures `9.574522`. This card declares `5.0` cells - above every genuine read and far below the
  wrong-basis collapse - and keeps the wrong-convention control as the real test. Historical cards
  keep their recorded gates; nothing is re-scored.
- Seven answers. **mechanism** a hidden layer can represent feature interactions the linear head
  cannot; **information** none added (same pixels, labels, trunk and data); **generalization** the
  deciding population is the held-out client split; **population** `15` held-out boards;
  **kill criterion** the numeric rule above; **cost** priced above; **learning-path check** it is the
  object EXP-040's ceiling and EXP-045's next-object clause both name, with the instrument EXP-045
  already built.
- Cost addendum (2026-11-24, before any read). The first admitted fit measured `4.482` s/step over
  its first `71` steps (`374.5` s), projecting `4,646` s for `1,024` steps - `2.4x` EXP-044's
  `1.85` s/step on this host. The declared `2,800` s internal / `3,400` s runner wall would have
  stopped it near `620` steps, so the wall - not the arm - would have truncated the run. The fit is
  re-issued under `6,800` s internal / `7,200` s runner with the same steps, seed, corpus, head and
  bars; the failed attempt is retained as history. No read existed when the wall was raised, and
  nothing in the decision rule or the prediction changes.

### Result (2026-11-24) - `refused`: the hidden head reads below the linear head at every lattice

- Verdict `refused`, preference `control-over-head`, accepted `false`. The lever reads `0.667463`
  at the stage lattice against the control's `0.756720`, paired delta `-0.089257`, positive on `2`
  of `15` boards, `0` unpaired. It is `0.195174` short of the replacement bar and `0.200240` short
  of a claim. All seven gates green, including `paired_initialization` (`269` shared tensors, `0`
  differ) and `stage_sane` (`1.695097 <= 5.0`).
- The lever is worse at every lattice: own `0.622248` (`0.217333` per-cell error), stage `0.667463`
  (`0.185667`), granted `0.683636` (`0.174000`); `0` exact boards in all arms. The granted ceiling
  is `0.073084` below the control's stage read, so perfect geometry cannot repair this head.
- The prediction missed four of five clauses - head range, delta, positive count, preference - and
  the verdict clause held. Recorded as missed, not rewritten.
- Scope: the head changes the loss's gradient path from step 1, so this is the whole training path
  with the head changed, not one fixed trunk decoded two ways; the granted arm isolates the head's
  representational ceiling. No follow-up head arm is admitted on this result.
- Cost and disk: profile `182.802` s; fit `2,601.03` s (`2.540` s/step), peak commit `1,161.5` MiB;
  read `35.743` s. The fit retained `1,069.9` MiB because `--checkpoint-every 128` wrote eight
  snapshots at `121.6` MiB (model plus optimizer), against the rule of at most three and none; the
  card's `0.6` GiB line and the programme's `1.5` GiB ceiling were both exceeded (total `2.14` GiB,
  V-279). Nothing was deleted; future cards price `122` MiB per snapshot and launch at most three.
- Population: `15` held-out development boards on the held-out client split, enumerated from the
  committed sampler; `0` excluded.
- Admission: `1,024` steps at `240` after the square resource profile, `4,096` MiB, `--threads 1`,
  seed `20261026`; the fit stop is `6,800` s internal under a `7,200` s runner cap (V-277).
- Kill: `refused` below `0.862637`; `replaced` at or above `0.862637`; `claimed` at or above
  `0.867703`; accepted only with every gate green.
- Next object, from the pre-declared branch: **the wall protocol** - a second independent mechanism
  with a measured cause before any further occupancy-head arm (`docs/DIRECTION.md` section 5). The
  deterministic stage remains the standing read.
- Receipts: `runs/exp046-profile-r4-job.json`, `runs/exp046-fit-r4-job.json`,
  `runs/exp046-read-job.json`; control `runs/exp044-read-d240-job.json`; aggregate
  `docs/evidence/exp046-occupancy-head/result.json`; narrative `docs/EXP046_OCCUPANCY_HEAD.md`.


## EXP-047 - the exactness price list: what per-cell error does the release gate actually need?

- Trial: EXP-047. One variable: **the decision layer**, at a fixed reader error. Three declared
  decoders read the same margin field - the reader's own `m > 0` crossing (`identity`), a
  maximum-likelihood solve under the corpus's own support invariant (`support`), and EXP-035's
  column-prefix decoder reproduced exactly as the **wrong-constraint control** (`prefix`). No model,
  no forward pass, no training: the labels come from the committed sampler's own targets.
- Why this is the object. EXACTNESS_ARITHMETIC section 1 converts the gate into `0.026%` per-cell
  error by assuming `200` independent bits. The best per-cell read *anyone* has measured out of
  these pixels is `0.54%` (M48, at the true lattice), which the product prices at `34%` exact -
  three times short of the gate before a learned reader is involved. So the binding question is not
  "can the reader improve", it is "does any legal structure convert a per-cell average into a
  per-board tail", and that has never been measured. The only prior attempt (EXP-035) used a column
  prefix, which is not a legal constraint: the probe run for this card found covered holes on the
  held-out boards (`runs/exp047-probe-r2-job.json`), and a prefix decoder cannot represent them.
- Mechanism: none is added to the reader. The instrument prices the decision layer: for a declared
  per-cell error `e`, what fraction of boards is exact after a maximum-likelihood solve restricted to
  boards in which every 4-connected component of occupied cells touches the floor - the invariant
  `corpus_validity.support_stats` already enforces and `scripts/corpus_audit.py` already fails. The
  reader is modelled as a Gaussian margin `N(+mu, s)` on occupied truth and `N(-mu, s)` on empty
  truth with `mu = s*Phi^-1(e)`, so the error rate is exactly `e`; widths `1.0` (primary) and `3.0`
  (an overconfident reader, whose errors sit further from the crossing and are harder to recover)
  are both declared.
- Information: none. This reads committed labels and adds a constraint, not evidence.
- Generalization: the constraint is the game's own rule, not a per-client constant, so its transfer
  argument is the physics; the deciding population is the held-out client split as always.
- Population: the `15` held-out development boards of `EXP-046`'s trial, enumerated from the
  committed sampler, `3` clients, `15` distinct pixel digests, every board with known cells.
- Decision rule (fixed now, by the measured `crossing_95` at width `1.0` - the per-cell error at
  which the support decoder first reaches `0.95` exact, interpolated in log `e`):
  `support-reaches-gate` at `e >= 0.02`; `support-marginal` at `0.0054 <= e < 0.02`;
  `support-short` when no crossing exists at or above `0.0054`. `0.02` is three and a half times
  the incumbent's granted per-cell error (`0.0427`), so a crossing there is reachable by learning;
  `0.0054` is the information ceiling's own measured error, so `support-short` says the floor
  invariant cannot buy the gate even at the best read anyone has measured.
- Admission: the declared `15` held-out boards, `1,024` MiB, `--threads 1`, `39,600` decodes, no
  checkpoint and no fit; admitted at the clean head that registers this card.
- Kill: `support-reaches-gate` at `crossing_95 >= 0.02`; `support-marginal` at
  `0.0054 <= crossing_95 < 0.02`; `support-short` below `0.0054`. The three-way numeric rule above is
  the kill criterion, and a grid-edge crossing is not an answer.
- Prediction, registered before the run: the crossing exists only below `0.005`, verdict
  `support-short`, because most single-cell errors sit inside a stack (producing a legal hole, not
  an unsupported component) and the floor invariant can only see floats. A `support-short` verdict
  retires **this decoder**, not the constraint family: it is the floor of the family, and the
  learned validity prior (MODEL_DESIGN S3) is the mechanism this curve prices the gap for.
- Cheapest instrument: this card itself - `scripts/exp047_exactness_price.py`, one bounded CPU job,
  no checkpoint, no fit, no snapshot.
- Cost: `<= 300` s wall, `1,024` MiB, `--threads 1`; `39,600` declared decodes
  (`11` rates x `2` widths x `40` draws x `3` arms x `15` boards), counted and refused above budget.
- Disk: `<= 4` MiB (one report JSON); no artifact of any kind is written.
- Receipts: `runs/exp047-price-job.json`; report `runs/exp047-price.json`; probe
  `runs/exp047-probe-r2-job.json`; aggregate `docs/evidence/exp047-exactness-price/result.json`.
- Seven answers. **mechanism** a maximum-likelihood solve over a legal-constraint set, contrasted
  against the wrong-constraint control; **information** none added; **generalization** the constraint
  is the game's rule, tested on held-out clients; **population** `15` held-out boards, declared;
  **kill criterion** the three-way numeric rule above; **cost** `300` s / `1,024` MiB / `4` MiB;
  **learning-path check** it prices condition 3 (identifiability and `unknown`) and condition 1
  (registration) into one currency - the per-cell error a reader must reach - which is the number
  every future card has been missing.

## EXP-048 - the exactness price list, localised: the per-cell error the release gate needs

- Trial: EXP-048, **replaces EXP-047** (V-282). EXP-047 measured the exactness curve but its grid
  stopped at `0.0026` per-cell error where the support decoder already read `0.855`, so its own
  question - "at what per-cell error does the gate open?" - fell in an unmeasured gap, and its
  monotonicity gate compared a Monte Carlo estimate for exact inequality at `600` samples a point.
- What changes, and only this: the grid is refined below `0.0026` (`0.0001, 0.00025, 0.0005, 0.001,
  0.0015, 0.002`) so the `95%` crossing is localised; the standard draws are **paired across rates**
  (one `z` per board/width/draw/cell, scaled by `mu = s*Phi^-1(e)`), which makes the curve a paired
  titration rather than independent Monte Carlo points; the sample count rises to `1,800` a point;
  and monotonicity is asserted within two binomial standard errors instead of against zero.
- Unchanged and unedited: the three decoders (`identity`, `support`, `prefix`), the noise model, the
  population, the exactness rule and EXP-047's three-way verdict rule
  (`support-reaches-gate` at `e >= 0.02`, `support-marginal` at `0.0054 <= e < 0.02`,
  `support-short` below `0.0054`). `scripts/exp047_exactness_price.py` and
  `runs/exp047-price.json` stay frozen as the failed instrument.
- Population: the same `15` held-out development boards of `EXP-046`'s trial, `3` clients, `15`
  distinct pixel digests, labels from the committed sampler's own targets.
- Decision rule (fixed now): the verdict rule above, applied to the width-`1.0` `support` crossing;
  plus `ceiling_agrees_with_the_record` (the support rate at `0.0054` must reproduce EXP-047's
  `0.726667` within `0.03`, so the paired draws are known not to have moved the population) and
  `monotone_in_noise` within two binomial standard errors.
- Admission: the same `15` held-out boards, `1,024` MiB, `--threads 1`, `194,400` decodes, no
  checkpoint and no fit; admitted at the clean head that registers this card.
- Kill: EXP-047's three-way rule unchanged - `support-reaches-gate` at `crossing_95 >= 0.02`,
  `support-marginal` at `0.0054 <= crossing_95 < 0.02`, `support-short` below `0.0054` - plus the
  `ceiling_agrees_with_the_record` and `monotone_in_noise` gates stated below.
- Prediction, registered before the run: the crossing lands between `0.001` and `0.002` per-cell
  error, verdict `support-short`, with the support rate at `0.0054` reproduced near `0.727` and the
  support-over-identity gain at that point near `2.5x` - because the floor invariant only sees cells
  that float, while most single-cell errors produce a legal hole. A `support-short` verdict retires
  this decoder, not the constraint family.
- Cost: `<= 600` s wall, `1,024` MiB, `--threads 1`; `194,400` declared decodes
  (`18` rates x `2` widths x `120` draws x `3` arms x `15` boards), counted and refused above budget.
- Disk: `<= 4` MiB, one report JSON, no artifact and no snapshot.
- Receipts: `runs/exp048-price-job.json`; report `runs/exp048-price.json`; aggregate
  `docs/evidence/exp048-exactness-price/result.json`; replaced instrument `runs/exp047-price.json`.
- Seven answers. **mechanism** a maximum-likelihood solve over a legal-constraint set against a
  wrong-constraint control, at a localised error grid; **information** none added; **generalization**
  the constraint is the game's rule, on held-out clients; **population** `15` held-out boards;
  **kill criterion** the numeric rule above; **cost** priced above; **learning-path check** it fixes
  the number every future reader card needs - the per-cell error at which the gate opens - which is
  the currency EXP-047's memo showed the programme had never priced.

## EXP-049 - the crossing selected correctly: the per-cell error the gate needs, and what structure is worth

- Trial: EXP-049, **replaces EXP-048** (V-283), which measured a clean curve but selected its
  crossing at the grid's first point. Three changes, nothing else: the crossing is the **last**
  per-cell error still reaching `0.95`, interpolated in log `e` between the last passing and first
  failing measured point; the grid is refined around both arms' crossings (`0.0002, 0.0003, 0.0004,
  0.0005, 0.0006, 0.00075, 0.0009, 0.001, 0.00125`); and each crossing carries a `400`-replicate
  board-clustered bootstrap interval over the `15` held-out boards.
- Unchanged and unedited: the decoders (`identity`, `support`, `prefix`), the noise model, the
  population, the paired draws, the exactness rule and EXP-047's three-way verdict rule.
  `scripts/exp047_exactness_price.py`, `scripts/exp048_exactness_price.py` and their reports stay
  frozen as the failed instruments.
- Decision rule (fixed now): the verdict rule above, applied to the width-`1.0` `support` crossing;
  plus `crossing_localised` (every reported crossing must have a measured passing point and a
  measured failing neighbour, so a grid-edge answer is refused rather than reported),
  `identity_matches_the_product` (the unconstrained arm must reproduce `(1-e)^n` within `0.03` at
  `0.0054`, which is what licenses EXACTNESS_ARITHMETIC's independence assumption),
  `ceiling_agrees_with_the_record` (support at `0.0054` reproduces EXP-048's `0.745556` within
  `0.03`) and `monotone_in_noise` within two binomial standard errors.
- Population: the held-out development boards of the preceding card's trial, every client of the
  admitted split, labels from the committed sampler's own targets; no model, no forward, no
  exclusions.
- Admission: the same population, `1,024` MiB, `--threads 1`, the declared decode budget of the
  instrument's own report, no checkpoint and no fit; admitted at the clean head that registers
  this card.
- Kill: the three-way numeric rule above, unchanged and unedited - `support-short` is `1` of its
  three bands - with `crossing_localised` refusing any crossing read at a grid edge.
- Prediction, registered before the run: the `identity` crossing lands at `0.00026` - the product's
  own `0.026%` - and the `support` crossing at `0.0009`, a `3.5x` relaxation of the per-cell
  requirement; verdict `support-short`. The floor invariant is worth `2.2x` in exact boards at the
  information ceiling's `0.54%` error but only a few-fold in required per-cell accuracy, because the
  gate lives in the regime where a single wrong cell kills a board and the floor rule cannot see it.
- Cost: `<= 600` s wall, `1,024` MiB, `--threads 1`; `259,200` declared decodes
  (`24` rates x `2` widths x `120` draws x `3` arms x `15` boards), counted and refused above budget.
- Disk: `<= 4` MiB, one report JSON; no artifact and no snapshot.
- Receipts: `runs/exp049-price-job.json`; report `runs/exp049-price.json`; aggregate
  `docs/evidence/exp049-exactness-price/result.json`; replaced instruments `runs/exp047-price.json`,
  `runs/exp048-price.json`.
- Seven answers. **mechanism** maximum-likelihood decoding over a legal-constraint set against a
  wrong-constraint control, with the crossing localised; **information** none added;
  **generalization** the constraint is the game's rule, on held-out clients; **population** `15`
  held-out boards with a clustered interval; **kill criterion** the numeric rule above; **cost**
  priced above; **learning-path check** it converts the release gate into the one number a reader can
  be held to - the per-cell error at which boards stop being exact - and prices what structure is
  worth in that currency.

- Grid addendum (2026-11-25, before any read). The first admission died on `KeyError: '0.117667|1.0'`
  (`runs/exp049-price-job.json`, `failed`, exit `1`): the refined grid dropped the current
  baseline's own per-cell error, which the measured-points block reports beside the other three
  committed reads. That point is restored, so the grid gains one rate; the resulting decode budget
  is the instrument's own declared budget, reported with the run.
  No report existed when the grid moved, and neither the decision rule nor the prediction changes.

## EXP-050 - the checkpoint audit: every committed reader priced against the measured requirement

- Trial: EXP-050, plan step `0b`. New instrument; nothing replaced, nothing edited. It reads every
  committed reader identity once and scores it in the currency EXP-049 measured, because no read in
  the programme has ever been scored there: the standing reads are F1 at `0.0` and exact boards
  against a head bar, and both are blind to the regime the release gate lives in.
- Decision rule (fixed now): on the incumbent's **own learned lattice**, `incumbent-meets-requirement`
  iff its per-cell error is at or below the measured requirement `0.000870657` **and** the priced
  support decoder rewrites enough of its errors to reach a `0.95` exact rate;
  `incumbent-constraint-reaches` iff the decoder alone reaches `0.95`; `incumbent-short` otherwise.
  Seven gates, all green required: `population` (exactly `90` declared board reads, no exclusion),
  `identity` (every checkpoint's weights sha matches its declared prefix), `reproduction`
  (the `d240-1024` read reproduces EXP-045's committed `0.675567` own and `0.756720` stage F1 within
  `0.01`), `threshold_consistency` (TP+FP+FN closes to `cells_wrong` on every record),
  `support_feasible` (every decoded board satisfies the support invariant), `structure_reported`
  (every board's error account closes as `after = before - repaired + introduced`, and a board with
  errors has a non-empty cluster block - a null report is refused) and `incumbent_priced` (every
  checkpoint carries a ratio whose arithmetic is re-derived from its own numbers).
- Population: the `15` held-out development boards of the preceding card's trial, every client of the
  admitted split, read blind at `max_side = 512` on two lattices (the checkpoint's own learned
  lattice and the deterministic stage's); labels from the committed sampler's own targets; six
  committed checkpoints (`exp026`, `exp042`, `exp043-d240`, `exp044-base`, `exp044-d240`,
  `exp046-r4`), the incumbent named `incumbent-m2-192-1024`.
- Admission: the same population, `4,096` MiB, `--threads 1`, no checkpoint produced and no fit; the
  support decoder is imported from EXP-047 rather than reimplemented, so the audit's decoder is the
  one the crossing was measured with; admitted at the clean head that registers this card.
- Kill: `incumbent-short` is `1` of its three bands; the gates above refuse a run whose population,
  identity, reproduction, arithmetic, feasibility, structure account or price does not close.
- Prediction, registered before the run: the incumbent reads near `0.09` per-cell error at its own
  lattice - about `100x` the requirement - and the support decoder repairs only the subset of its
  errors that floats, a minority at a `9%` error rate, so verdict `incumbent-short`; the audit's
  structural finding is that the floor rule is blind to most of a real reader's errors, which is the
  measured input a learned validity prior needs.
- Cost: `<= 1,800` s wall, `4,096` MiB, `--threads 1`; `270` declared forwards (`6` checkpoints x
  `15` boards x `3` lattices), `90` recorded board reads, counted and refused above budget.
- Disk: `<= 4` MiB, one report JSON; no artifact and no snapshot.
- Receipts: `runs/exp050-audit-job.json`; report `runs/exp050-audit.json`; aggregate
  `docs/evidence/exp050-checkpoint-audit/result.json`.
- Seven answers. **mechanism** a blind read of committed checkpoints scored in the gate's currency,
  with the priced constraint applied to the reader's real logits and its repair accounting closed;
  **information** none added (no labels reach a threshold, no board sets another's threshold);
  **generalization** held-out clients, six checkpoint identities; **population** `15` boards, so an
  exact rate is quantised in `1/15` steps; **kill criterion** the three-band rule and seven gates
  above; **cost** priced above; **learning-path check** it converts "the incumbent is far from the
  gate" from an inference over F1 into a direct measurement of the readers's per-cell error and of
  what the corpus's own rule can repair.

- Admission addendum (2026-11-25, before any read). The first admission died on its own population
  check (`runs/exp050-audit-job.json`, `failed`, exit `1`): the instrument fabricated a trial entry by
  copying the reader's default trial, whose read rule admits one client more than this card declares,
  so the population arrived larger than registered and the run refused it before reading a board. The
  fix removes the fabricated entry and names the preceding trial's rule explicitly, which admits the
  declared population - three clients of five boards each, the population the price list measured on.
  A ledger entry records the defect. No report existed when the prelude moved, and neither the
  decision rule, the gates nor the registered prediction changes.

## EXP-051 - the fit-health audit: is the residual the budget's, the fit's, or the corpus's

- Trial: EXP-051, plan step `0c`. New instrument; nothing replaced, nothing edited. It measures the
  three quantities the price curve consumes and the programme has never measured for a committed fit
  in one place: the per-cell error on the `36` cases the fit was shown, the per-cell error on the
  `15` held-out boards, and the occupancy term's own trajectory from the run's committed `curve.jsonl`
  - plus a `10`-bin reliability table, because the curve prices a *nominal* per-cell error and a
  miscalibrated head is one whose crossing does not sit where its nominal error says.
- Decision rule (fixed now): per fit, `budget-limited` iff the occupancy term falls by more than
  `-2.0` percent over the last tenth of the budget (steps are still buying accuracy);
  `fit-limited` iff the term is flat and the mix per-cell error exceeds half the held-out error (the
  reader cannot fit what it was shown); `corpus-limited` otherwise (it fits its mix well below the
  held-out error, so the wall is the held-out corpus). Seven gates, all green required:
  `population` (exactly `102` declared board reads, no exclusion, `36` mix and `15` held-out cases
  per fit), `identity` (weights sha against the declared prefix), `trajectory_present` (the term is
  present at every recorded step and the record length equals the checkpoint's trained steps),
  `accounting` (no null per-cell error, no exact board carrying wrong cells, every reliability table's
  bin counts closing to its cell count, every calibration error in `[0, 1]`), `verdict_populated`
  (**every** headline quantity is measured - a null report is refused), `requirement_priced` (the
  held-out error is stated as a ratio to `0.000870657` whose arithmetic is re-derived) and the
  two-checkpoint identity block.
- Population: the `36` declared training cases (twelve groups by three views) and the `15` held-out
  development boards of the preceding card's trial, at `max_side = 512`, on two committed fits - the
  standing reader (`runs/exp026-fit`, M2, trunk `192`, `1,024` steps) and the stage-lattice baseline
  (`runs/exp044-d240-fit`, trunk `240`, `1,024` steps).
- Admission: the same populations, `4,096` MiB, `--threads 1`, one own-lattice forward per board, no
  checkpoint produced and no fit; admitted at the clean head that registers this card.
- Kill: `corpus-limited` and `budget-limited` are `2` of its `3` bands; any gate above refuses the
  run, and `verdict_populated` refuses a run whose mix, held-out, trajectory, calibration or price
  quantity is missing.
- Prediction, registered before the run: both fits reproduce their `36`-case mix far better than the
  held-out boards - the mix is what the fit was shown - so the verdict lands `corpus-limited` for
  both unless the occupancy term is still falling faster than the band, in which case `budget-limited`
  is the answer and the next step is a longer budget rather than a decoder. The reliability table is
  expected to be close in aggregate (the head is fit on cell labels) while the crossing is not, which
  is the gap between a nominal per-cell error and the one the gate reads.
- Cost: `<= 1,200` s wall, `4,096` MiB, `--threads 1`; `102` declared board reads (two fits x
  fifty-one cases), counted and refused above budget.
- Disk: `<= 2` MiB, one report JSON; no artifact and no snapshot.
- Receipts: `runs/exp051-health-job.json`; report `runs/exp051-health.json`; aggregate
  `docs/evidence/exp051-fit-health/result.json`.
- Seven answers. **mechanism** a committed-artifact audit: mix-versus-held-out error, the occupancy
  term's trajectory, and a reliability table, each a declared number; **information** none added;
  **generalization** the mix/held-out contrast is the generalization measurement itself;
  **population** `36` mix and `15` held-out cases, two fits; **kill criterion** the three-band rule
  and seven gates above; **cost** priced above; **learning-path check** it decides whether the next
  card is a decoding card or a fitting card, which is the question the learned-validity-prior card
  cannot answer for itself.

## EXP-052 - the checkpoint audit re-issued: one gate expression, everything else EXP-050's

- Trial: EXP-052, plan step `0b`, **replaces EXP-050** (V-285). The read was sound and the gate was
  not: `threshold_consistency` asserted `true_positive + false_positive + false_negative ==
  cells_wrong`, which counts correct cells as errors and can never pass. One expression changes, to
  `false_positive + false_negative == cells_wrong`. The population, the six checkpoints, the two
  lattices, the priced decoder, the error-structure account, the pricing against `0.000870657`, the
  three-band verdict and the other six gates are EXP-050's, unedited.
- Decision rule (fixed now): as EXP-050's - on the incumbent's own learned lattice,
  `incumbent-meets-requirement` iff its per-cell error is at or below the measured requirement
  `0.000870657` **and** the priced support decoder reaches a `0.95` exact rate;
  `incumbent-constraint-reaches` iff the decoder alone reaches `0.95`; `incumbent-short` otherwise.
  Seven gates green required: `population`, `identity`, `reproduction`, `threshold_consistency`
  (the corrected expression), `support_feasible`, `structure_reported`, `incumbent_priced`.
- Population: the `15` held-out development boards of the preceding card's trial, every client of the
  admitted split, blind at `max_side = 512` on the checkpoint's own lattice and the deterministic
  stage's; six committed checkpoints, the incumbent named `incumbent-m2-192-1024`.
- Admission: the same population, `4,096` MiB, `--threads 1`, no checkpoint produced and no fit;
  admitted at the clean head that registers this card.
- Kill: `incumbent-short` is `1` of its three bands; any gate red refuses the run. Because the read is
  deterministic, the re-issue is also required to **reproduce EXP-050's measurements** - a different
  number would mean the failed run and the green run measured different things.
- Prediction, registered before the run: identical numbers to EXP-050's report on every checkpoint
  and both lattices, including the incumbent's `0.138666667` per-cell error at its own lattice, its
  `0.063` at the stage lattice, and the support decoder repairing `0` of its `416` errors; verdict
  `incumbent-short`; all seven gates green.
- Cost: `<= 1,800` s wall, `4,096` MiB, `--threads 1`; `270` declared forwards, `90` recorded board
  reads.
- Disk: `<= 4` MiB, one report JSON.
- Receipts: `runs/exp052-audit-job.json`; report `runs/exp052-audit.json`; aggregate
  `docs/evidence/exp052-checkpoint-audit/result.json`; replaced instrument `runs/exp050-audit.json`.
- Seven answers. **mechanism** as EXP-050's, with a gate that now tests the property it names and
  unit fixtures that exercise it before the run; **information** none added; **generalization**
  held-out clients, six identities; **population** `15` boards; **kill criterion** the three-band rule
  and seven gates; **cost** priced above; **learning-path check** a deterministic instrument that
  failed only on its own arithmetic is the cheapest possible place to learn that gates need tests.

## EXP-053 - the fit-health audit re-issued: the trajectory comes from the run's own evaluations

- Trial: EXP-053, plan step `0c`, **replaces EXP-051** (V-286). The mix-versus-held-out read and the
  reliability table are EXP-051's, unedited. The trajectory is not: EXP-051 took it from
  `curve.jsonl`, which records one board's loss per step, and branched a verdict on the sign of a
  window difference whose noise it never measured. This card reads the trajectory from the run's
  **committed evaluation record** (`evaluations.jsonl`: a real evaluation every `128` steps over `24`
  development images and the training branch, with a cell accuracy), reports the binomial standard
  error of the last point and the drop from the run's own peak, and declares a four-band rule.
- Decision rule (fixed now): `overfitting` iff the last development accuracy sits at least `0.02`
  below the run's own peak; else `budget-limited` iff the last evaluation gains at least `0.01` over
  the previous one; else `fit-limited` iff the mix per-cell error exceeds half the held-out error;
  else `corpus-limited`. Seven gates green required: `population` (`102` declared board reads, `36`
  mix and `15` held-out cases per fit), `identity`, `trajectory_present` (at least `3` evaluations,
  the last at the checkpoint's trained step), `trend_resolved` (a measured standard error over a
  non-zero cell count, so the band cannot branch on an unmeasured quantity), `accounting` (`no null
  per-cell error`, no exact board carrying wrong cells, every reliability table closing to its cell
  count, every calibration error in `[0, 1]`), `verdict_populated` (every headline quantity
  measured) and `requirement_priced` (the held-out error stated as a ratio to `0.000870657`).
- Population: the `36` declared training cases (twelve groups by three views) and the `15` held-out
  development boards of the preceding card's trial, at `max_side = 512`, on two committed fits - the
  standing reader (`runs/exp026-fit`) and the stage-lattice baseline (`runs/exp044-d240-fit`).
- Admission: the same populations, `4,096` MiB, `--threads 1`, one own-lattice forward per board, no
  checkpoint produced and no fit; admitted at the clean head that registers this card.
- Kill: any gate red refuses the run; `overfitting` and `corpus-limited` are `2` of its `4` bands.
- Prediction, registered before the run: the standing reader's development accuracy will be flat and
  within `0.02` of its peak with a mix error about half its held-out error, so `corpus-limited`; the
  `240`/`1,024` fit's development accuracy will sit below its peak by more than `0.02`, so
  `overfitting`, which is a different finding from EXP-051's `fit-limited` and the reason this card
  exists. Both are priced: the incumbent's held-out error stays near `0.138666667` (`159x` the
  requirement).
- Cost: `<= 1,200` s wall, `4,096` MiB, `--threads 1`; `102` declared board reads.
- Disk: `<= 2` MiB, one report JSON.
- Receipts: `runs/exp053-health-job.json`; report `runs/exp053-health.json`; aggregate
  `docs/evidence/exp053-fit-health/result.json`; replaced instrument `runs/exp051-health.json`.
- Seven answers. **mechanism** a committed-artifact audit whose trajectory is the run's own
  evaluation record and whose band is a declared numeric rule with a measured standard error;
  **information** none added; **generalization** the mix/held-out contrast plus the development
  trajectory are the generalization measurements; **population** `36` mix, `15` held-out, `24`
  development probe images, two fits; **kill criterion** the four-band rule and seven gates;
  **cost** priced above; **learning-path check** it decides whether the next card is a decoding card
  or a fitting card, and an overfitting fit is a different instruction from a flat one.
## EXP-054 - the learned validity prior: can it buy the `6.2x` the support rule could not?

- Trial: EXP-054, the second wall-protocol mechanism and the recorded next object of DIRECTION
  addendum eleven: **a learned validity prior over reachable boards** (MODEL_DESIGN S3), scored on the
  same `15` boards, the same declared Gaussian-margin reader and the same paired draws as the closed
  price list (EXP-047 to EXP-049), against the target and floor it was priced at.
- Decision rule (fixed now): the deciding quantity is the `prior` arm's `95%` exact crossing.
  `prior-reaches-target` iff it is at or above `0.0054` per-cell error, which is `>= 6.2` times the
  support crossing `0.000870657` and makes the best read on record (`0.54%`, M48) feasible at the
  gate; `prior-beats-support` iff above `0.000870657` but below `0.0054`; `prior-below-support` iff
  above the identity crossing `0.000244949` and at or below support; `prior-inert` iff at or below
  identity, or the arm never reaches `95%` in the grid. Ten gates green required: `run_complete`,
  `population_identity`, `prior_identity`, `prior_discriminates`, `lambda_declared`,
  `zero_noise_exact`, `reproduction`, `monotone_in_noise`, `crossing_localised`, `verdict_populated`.
- Population: the `15` held-out development boards of the `EXP-046` trial, all `3` clients of the
  admitted split, `200` known cells each. Training boards are **played games only**
  (`tetris_vision.play.simulate`) over all `14` archetypes and `24` declared seeds; negatives are
  three declared families (`flips`, `floating`, `cluster`) generated from those boards and split
  `75/25` into fit and validation. The `lambda` sweep runs on the validation split only.
- Admission: the same population, `2,048` MiB, `--threads 1`, `<= 1,800` s; no checkpoint produced,
  no fit of the reader, no corpus written; admitted at the clean head that registers this card.
- Kill: `prior-inert` or `prior-below-support` (a relaxation at or below the `3.55x` floor) is the
  declared negative outcome - the prior is then dropped from decoding and kept as a diagnostic,
  which is MODEL_DESIGN S3's own kill criterion for
  "no gain: the structural rules were not the missing term". A `lambda` chosen on the fifteen deciding
  boards voids the run rather than improving it, and any gate red refuses it: a re-issue is a new card
  naming this one, never an edit.
- Prediction, registered before the run: the prior beats identity and **does not** beat the support
  floor - relaxation over identity in `[1.0, 3.55]`, verdict `prior-below-support` - because `91.3%`
  of a real reader's errors are adjacent to another error and the corpus's own support rule is blind
  to them, while a prior trained on structural negations sees the same property. Validation AUC
  `>= 0.90` on all three negation families; the `identity` and `support` crossings reproduce
  EXP-049's `0.000244949` and `0.000870657` inside the declared tolerances.
- Cost: `<= 1,800` s wall, `2,048` MiB, `--threads 1`; `28,800` declared decodes, `<= 20,000,000`
  prior scores, `900` fit steps at batch `64`.
- Disk: `<= 8` MiB, one report JSON plus a weight digest; no weights retained.
- Receipts: `runs/exp054-prior-job.json`; report `runs/exp054-prior.json`; aggregate
  `docs/evidence/exp054-validity-prior/result.json`.
- Seven answers. **mechanism** a learned score over the `20x10` occupancy grid replaces the
  hand-written floor rule inside decoding (`argmax_y [ sum(margins) + lambda*E(y) ]`), with the
  decoder and `lambda` declared before the run; **information** no new pixels - it adds a prior over
  states, the only term the lattice work and the head work both left fixed; **generalization** the
  deciding boards are the held-out client boards the price list used, and the prior's own split is by
  board; **population** `15` deciding boards, `988` fit and `330` validation boards from played
  games; **kill criterion** the four-band rule and ten gates; **cost** priced above; **learning-path
  check** the price list already measured what the floor invariant is worth (`3.55x`) and the audit
  measured that a real reader's errors are invisible to it (`0` of `416` repaired), so this card
  tests the one mechanism the record has priced but never run, on the population that priced it.
## EXP-055 - the validity prior re-issued: the zero-noise gate asks the controls, and the attempt is reproduced

- Trial: EXP-055, **replaces EXP-054** (V-287). The prior, the population, the reader, the draws, the
  negation families, the `lambda` sweep, the decoder, the four verdict bands and nine of the ten gates
  are EXP-054's, unedited. One gate changes: `zero_noise_exact`, which required every arm to
  reproduce the truth at zero noise, becomes `zero_noise_control`, which requires it of the three
  control arms only (`identity`, `support`, `shuffled_prior`) and records the prior arm's rate as a
  diagnostic - a `lambda`-weighted decoder trades `+-1` nats of margin against prior confidence by
  construction, so asking it to be an identity fails a correct instrument. One gate is added:
  `reproduction_of_the_attempt`, because the report is deterministic, so the re-issue must measure
  EXP-054's four crossings, its chosen `lambda` and its three validation AUCs to `1e-12`.
- Decision rule (fixed now, unchanged from EXP-054): the `prior` arm's `95%` exact crossing.
  `prior-reaches-target` iff it is at or above `0.0054` per-cell error, which is `>= 6.2` times the
  support crossing `0.000870657`; `prior-beats-support` iff above that crossing but below `0.0054`;
  `prior-below-support` iff above the identity crossing `0.000244949` and at or below support;
  `prior-inert` iff at or below identity or never reaching `95%`. Eleven gates green required;
  the verdict bands and their numerals are not touched by this re-issue.
- Population: the `15` held-out development boards of the `EXP-046` trial, all `3` clients of the
  admitted split, `200` known cells each; training boards are played games only over all `14`
  archetypes and `24` declared seeds, with three declared negation families split `75/25` into fit
  and validation.
- Admission: the same population, `2,048` MiB, `--threads 1`, `<= 1,800` s; no checkpoint produced,
  no fit of the reader, no corpus written; admitted at the clean head that registers this card.
- Kill: `prior-inert` or `prior-below-support` - a relaxation at or below the `3.55x` support
  floor - is the declared negative outcome, in which case the prior is dropped from decoding and kept as a diagnostic (MODEL_DESIGN S3's own kill criterion). A
  gate red still refuses the run, and any further re-issue is a new card naming this one - no edited
  gate, no re-tuned `lambda` and no re-chosen negation family after the crossings are read.
- Prediction, registered before the run: the re-issue reproduces EXP-054 exactly - crossings
  `identity 0.000262074`, `support 0.001260731`, `prior 0.000884007`, `shuffled_prior 0.000262074`,
  `lambda 0.2`, AUCs `0.961106`/`0.985066`/`0.935393` - reads `prior-below-support` (`0.701x` the
  support crossing, `3.373x` the identity crossing, against the `6.2x` target and the `3.55x` floor),
  and turns the ten green gates for `passed`. The measurement is not re-tuned: the prior arm stays
  below the hand-written floor rule even though the supplied error structure predicated it would.
- Cost: `<= 1,800` s wall, `2,048` MiB, `--threads 1`; `28,800` declared decodes, `<= 20,000,000`
  prior scores, `900` fit steps at batch `64`.
- Disk: `<= 8` MiB, one report JSON plus a weight digest; no weights retained.
- Receipts: `runs/exp055-prior-job.json`; report `runs/exp055-prior.json`; aggregate
  `docs/evidence/exp055-validity-prior/result.json`; replaced instrument `runs/exp054-prior.json`.
- Seven answers. **mechanism** as EXP-054's: a learned score over the `20x10` occupancy grid inside
  decoding, `argmax_y [ sum(margins) + lambda*E(y) ]`, decoder and `lambda` declared before the run;
  **information** none added; **generalization** held-out client boards, the prior split by board;
  **population** `15` deciding boards, `988` fit and `330` validation boards; **kill criterion** the
  four-band rule and eleven gates; **cost** priced above; **learning-path check** a re-issue that
  changes only a gate and asserts the same numbers is the cheapest way to separate "the instrument
  measured something" from "the gate was wrong", exactly as EXP-052 separated the audit from its gate.

## EXP-056 - attributing the joint head's loss: lattice, ghost layer, weighting or local feature support

- Trial: EXP-056, an extension of the `joint-layer-read` instrument that measured EXP-055's successor
  (the stage-lattice joint head, `runs/joint-layer-read-r6.json`, V-291). It replaces no card because
  the joint head was run without one; that omission is the first thing this card fixes. The r6 arm is
  retained unchanged as the control and must reproduce to the digit before any new number is written.
- Decision rule (fixed now): the primary arm is **`stage_4_uniform`** - one linear `30 -> 4` softmax
  over `empty/locked/active/ghost` at the M55 stage lattice, fitted with **uniform** (maximum-
  likelihood) weights, leave-one-ancestry-group-out on the same `12` groups, same seed, steps and
  features as r6. `beat` iff its locked errors are `< 16`, `tie` iff `16`, `lose` otherwise, against
  the fixed true-lattice read's `16` and against r6's `25`. The seven remaining arms are declared
  attribution arms and may not be promoted after their numbers are read: `stage_3_uniform` isolates
  the weighting, `stage_4_inverse` isolates the ghost class, `true_*` isolates the lattice, and
  `true_3_inverse` re-runs the r3 pairing under the same gate. Three diagnostics are declared:
  the share of r6's `67` false actives that are ghost cells, the mean per-fold AUC of the
  active-vs-locked probe from the same thirty local features at each lattice, and that probe's
  shuffled-label control.
- Population: the same `28` v3 training-mix boards and committed anchored `2,986`-cell subset as r6
  (`2,986` of `5,600` cells), with `35` scored active and `28` scored ghost cells and `309` locked
  cells; `12` ancestry groups, `3` of which hold no active cell.
- Admission: the same population, `1,200` MiB, `<= 900` s wall, `--work-items 28`, `--threads 1`;
  no checkpoint, no corpus write, no reader fit, no label or threshold change; admitted at the clean
  head that registers this card.
- Kill: any red gate refuses the run before its report is written - the `11` r6 reproduction gates
  (locked errors, active TP/FP/FN, legacy false-on-empty/locked, exact and joint-exact boards,
  confusion, fixed `309/16/0`, fixed-stage `32`), the `28/28` feature hashes, the committed
  `0.329292`-cell stage mean and the label-equality replay. A primary arm at `>= 25` locked errors is
  the declared negative: no recovery from r6. If the true-lattice active-vs-locked mean per-fold AUC
  is `<= 0.65` and its shuffled control is within `0.05` of `0.50`, the cell-local feature support is
  the measured cause for this population and no further per-cell head on these thirty statistics is
  admitted.
- Prediction, registered before the run: r6's `67` false actives split with `20`-`28` on ghost cells,
  leaving `39`-`47` on genuinely empty cells; `stage_4_uniform` reads `17`-`23` locked errors with
  active recall `<= 0.50`, so the verdict is `lose` but better than r6; `stage_3_uniform` lands within
  `2` locked errors of `stage_4_uniform` (the weighting matters more than the ghost class); the
  true-lattice active-vs-locked mean per-fold AUC is `0.70`-`0.85` and the stage-lattice value
  `0.60`-`0.80`, with both shuffled controls in `[0.45, 0.55]`.
- Cost: `<= 900` s wall, `1,200` MiB, `28` work items, `--threads 1`; `8` arms x `12` folds of
  `300`-step LBFGS plus `6` separability probes x `12` folds and their `6` shuffled controls; no
  accelerator.
- Disk: `<= 8` MiB, one report JSON and one receipt; no weights, no snapshots.
- Receipts: `runs/joint-layer-read-r7-job.json`; report `runs/joint-layer-read-r7.json`; control
  `runs/joint-layer-read-r6.json`; narrative `docs/EXP056_JOINT_ATTRIBUTION.md`.
- Seven answers. **mechanism** an eight-arm factorial on one committed population separates the four
  candidate terms (lattice, ghost layer, class weighting, cell-local support) that the r6 negative
  conflated; **information** no new pixels and no new labels - the ghost cells were always in the
  population, previously forced into `empty`; **generalization** leave-one-ancestry-group-out on the
  same `12` groups, and the separability probe uses the same split; **population** the fixed
  `2,986`-cell anchored subset of the `28` v3 boards; **kill criterion** the `11`-gate r6
  reproduction plus the `0.65` / `0.05` separability floor; **cost** priced above; **learning-path
  check** r6 measured a loss but could not name its cause, and every successor it named (a
  target-lattice extractor or a displacement-robust separation) is priced differently depending on
  whether the cause is geometry, the missing ghost class, the weighting, or the local feature
  support - so this is the cheapest decisive instrument before either successor is built.

## EXP-057 - the stage basis on the error-carrying boards: does the sub-row floor offset explain v0?

- Trial: EXP-057, an audit of the M55 stage basis on the four boards that carry any r8 stage error,
  with one declared estimator correction. It adds no model arm: the control is the committed M55
  `column_consensus.anchor_lattice` applied to the same detected boxes (r8: fixed read `32` locked
  errors, `24/28` exact; declared primary head `28`, `25/28` exact, `17/28` joint).
- Decision rule (fixed now): the candidate is **`floor_snap`**. When the consensus floor is kept and
  its ink bottom is at or below the M55 box bottom, set the y origin to `floor.bottom + 1.0` px - the
  renderer's one-pixel mino inset - instead of `box.bottom + rows*pitch`, which can only move whole
  rows; otherwise keep the M55 origin. The fix is accepted iff, on the declared population and the
  same folds, the fixed read's locked errors are `< 32`, its exact boards are `> 19/28`, the declared
  primary head's locked errors are `< 28`, and no board loses more than one exact board. The y-origin
  error on `training-20261031-v0` must fall from `0.154` to `<= 0.05` cells. A candidate that reduces
  v0 but regresses the population is not admissible as a global fix.
- Population: the same `28` v3 boards and `2,986` committed anchored cells (`35` active, `28` ghost,
  `309` locked) over the `12` ancestry groups; the four error-carrying boards are
  `training-20261030-v1`, `-v2`, `training-20261031-v0` and `training-20261035-v2`.
- Admission: the same population, `1,200` MiB, `<= 900` s, `--work-items 28`, `--threads 1`; no
  checkpoint, no corpus or label write, no new head, weighting or capacity arm; the only change is
  the stage basis.
- Kill: any red gate refuses the run before the report is written - label equality, `28/28` feature
  hashes, the fixed `309/16/0` and `4.98e-7` logit reproduction, the committed `0.329292` stage mean,
  and the r8 before-numbers (`32`/`24/28`, `28`/`25/28`/`17/28`). The sub-row floor offset is killed as
  the mechanism if the candidate leaves `training-20261031-v0` at `>= 10` fixed locked errors or the
  population fixed read at `>= 32`; the audit then reports the residual signed x/y offsets and the
  per-cell logits that separate an x/pitch residual from an appearance residual.
- Prediction, registered before the run: v0's fitted origin moves `396 -> 398`, its displacement
  `0.172 -> 0.077` cells, and its `25` fixed errors fall to `0`-`2`; the population fixed read reads
  `15`-`20` errors with `21`-`24/28` exact; the primary head reads `10`-`16` with `22`-`25/28` exact
  and `20`-`24/28` joint; no board loses an exact board. The appearance is `clean/flat/dense` with
  `layer_cues`, so any residual is the `1` px x offset, not thin ink.
- Cost: `<= 900` s wall, `1,200` MiB, `28` work items, `--threads 1`; one replay, three candidate
  bases (`floor_snap`, `floor_snap + refined x`, true) and the declared `4`-class uniform head at the
  primary basis; no accelerator.
- Disk: `<= 8` MiB, one report JSON and one receipt; no weights, no snapshots.
- Receipts: `runs/stage-basis-audit-r1-job.json`; report `runs/stage-basis-audit-r1.json`;
  narrative `docs/EXP057_STAGE_BASIS.md`.
- Seven answers. **mechanism** the M55 `row_correction` rounds the floor offset to whole rows, so
  v0's `1` px shortfall is discarded while v1/v2's `12` px shortfall snaps to `398`; a continuous
  floor snap removes the sub-row offset; **information** no new pixels or labels - the consensus
  floor is already computed on every board; **generalization** the same `12` groups and folds, and
  the population before/after; **population** the fixed `2,986`-cell anchored subset; **kill
  criterion** the `< 32` / `> 19/28` / `< 28` / no-regression rule and the `>= 10` v0 floor;
  **cost** priced above; **learning-path check** r8 localized `25` of `32` fixed stage errors to one
  board at a `0.172`-cell mean offset and named a per-board basis audit; this is that audit, and it
  decides between the sub-row floor offset and an x/pitch or appearance residual before any new head
  or lattice card is admitted.
- Result (r1, post-run): `runs/stage-basis-audit-r1.json` at head `9ef72da`, `passed`, exit `0`,
  `19.697` s, peak `417,902,592` B. The fixed read is `10` errors / `22/28` exact and the head `11`
  / `20/28` / `18/28`; v0 is `0` fixed and `0` head. It fails the no-regression rule: the three
  flush-floor `training-20261034` boards move `0 -> 1` fixed and `0 -> 1` head each. The r1 report's
  acceptance predicate used the total v0 displacement (`0.076923 > 0.05`); the card's y-origin
  criterion was `0`. EXP-058 registers the strict boundary.

## EXP-058 - the flush-floor boundary: a strict sub-row snap on the same population

- Trial: EXP-058, the registered refinement of EXP-057 after its audit (`runs/stage-basis-audit-r1.json`,
  receipt `runs/stage-basis-audit-r1-job.json`). EXP-057's `floor_snap` (`floor.bottom >= box.bottom`)
  corrected v0 (`25 -> 0` fixed errors, `28 -> 11` head) but moved the three `training-20261034` boards,
  whose consensus floor is flush with the detected box bottom (`445 == 445`), from `0` to `1` fixed
  errors each; the population read was `10` errors / `22/28` exact (head `11`, `20/28` exact, `18/28`
  joint), so the candidate failed the card's no-regression rule. This card tests the strict boundary:
  a floor that only touches the box is the frame's own bottom line, not a mino inset.
- Decision rule (fixed now): the candidate is **`floor_snap_strict`**. When the consensus floor is kept
  and its ink bottom is **strictly below** the M55 box bottom (`floor.bottom > box.bottom`), set the y
  origin to `floor.bottom + 1.0` px - the renderer's one-pixel mino inset; when the floor is flush with
  the box (`==`) or above it, keep the M55 origin. This is the same one-sided sub-row correction, with
  the flush case excluded because the audit measured it as the frame line. No other change: same fixed
  read, same declared `4`-class uniform head, same population, folds and ancestry groups; no new head,
  weighting or capacity arm.
- Acceptance: fixed locked errors `< 32`, fixed exact `> 19/28`, head locked errors `< 28`, no board
  regresses from exact, and v0's y-origin error `<= 0.05` cells. The total v0 displacement (including
  the untouched x) is reported separately; the x residual is not a registration acceptance gate.
- Population: the same `28` v3 boards and `2,986` anchored cells (`35` active, `28` ghost, `309`
  locked) over the `12` ancestry groups.
- Admission: the same population, `1,200` MiB, `<= 900` s, `--work-items 28`, `--threads 1`; no
  checkpoint, corpus or label write.
- Kill: any red gate refuses the run before the report is written (labels, `28/28` hashes, fixed
  `309/16/0` and `4.98e-7`, stage mean `0.329292`, r8 before-numbers). The sub-row floor offset is
  killed as the mechanism if the strict candidate leaves `training-20261031-v0` at `>= 10` fixed
  locked errors or the population fixed read at `>= 32`; the report then carries the residual signed
  x/y offsets and per-cell logits that separate an x/pitch residual from an appearance residual.
- Prediction, registered before the run: the strict snap applies to v0 among the boards that change
  the read; v0's y origin `396 -> 398`, y-origin error `0.154 -> 0`, total displacement `0.172 ->
  0.077` (the `1` px x remains), fixed v0 `25 -> 0`; the population fixed read `7` errors with
  `25/28` exact; the primary head `3` errors with `26/28` exact and `18`-`19/28` joint; the three
  `20261034` boards stay exact. The remaining fixed errors are the anisotropic `23` px boards
  (`20261030-v1` `2`, `-v2` `2`, `20261035-v2` `3`).
- Cost: `<= 900` s wall, `1,200` MiB, `28` work items, `--threads 1`; one replay, four candidate
  bases and the declared `4`-class uniform head at each; no accelerator.
- Disk: `<= 8` MiB, one report JSON and one receipt; no weights, no snapshots.
- Receipts: `runs/stage-basis-audit-r2-job.json`; report `runs/stage-basis-audit-r2.json`; narrative
  `docs/EXP057_STAGE_BASIS.md` (extended).
- Seven answers. **mechanism** the whole-row `row_correction` discards v0's `1` px floor shortfall;
  the strict continuous snap restores it and leaves the flush frame lines alone; **information** no
  new pixels or labels - the consensus floor is already computed on every board; **generalization**
  the same `12` groups and folds, and the population before/after; **population** the fixed
  `2,986`-cell anchored subset; **kill criterion** `< 32` / `> 19/28` / `< 28` / no regression and
  the `>= 10` v0 floor; **cost** priced above; **learning-path check** EXP-057 measured the
  flush-floor collateral, so this card changes only the basis boundary, not the read, the head or
  the population.
- Result (r2/r3, post-run): `runs/stage-basis-audit-r2.json` at head `e9fbd34` and
  `runs/stage-basis-audit-r3.json` at head `cc75358`, both `passed`, exit `0` (`20.314` s /
  `421,453,824` B and `20.127` s / `421,228,544` B); r3 is the same candidate after the rule was
  extracted into `scripts/floor_snap.py`. Accepted: fixed `32 -> 7` / `25/28` exact, head `28 -> 8`
  / `23/28` / `21/28`, v0 `25 -> 0` at y-origin `0`, no fixed regression. The fixed prediction is
  exact; the head prediction `3` / `26/28` / `18`-`19/28` is missed (`8` / `23/28` / `21/28`) by the
  fold-refit redistribution on `20261030-v0`/`-v2` (`0 -> 2` each) and `20261035-v2` (`0 -> 1`).

## EXP-059 - the 23 px residual: a threshold calibration against the fixed read's seven errors

- Trial: EXP-059, the per-cell audit of the strict `floor_snap` fixed read's residual `7` locked
  errors on the four `cell_size 23` boards (`training-20261030-v0`, `-v1`, `-v2`,
  `training-20261035-v2`; `711` anchored cells, `5` locked). It is an instruments-only audit: no
  checkpoint, no label or corpus write; the fixed read and the declared `4`-class uniform head are
  the r3 versions.
- Decision rule (fixed now): the candidate is **`regime_threshold`**. The fixed read's logits are
  unchanged; for each of the three error-bearing 23 px boards, choose one decision threshold from a
  grid spanning the 23 px logits (step `0.05`) that minimises the fixed locked errors on the other
  three 23 px boards (leave-one-board-out), tie to the threshold closest to `0`; apply it to the
  held-out board; all other boards keep threshold `0`. This is an instrument calibration, not a new
  head, weighting, capacity, label policy or feature.
- Acceptance: fixed locked errors `< 7`, fixed exact `>= 25/28`, the declared primary head's locked
  errors `<= 8`, its joint exact `>= 21/28`, and no board's fixed errors increase.
- Kill: the candidate is killed if the fixed read remains at `>= 7` errors, any of the `28` boards'
  fixed errors increases, the exact count falls below `25/28`, the head exceeds `8`, or joint falls
  below `21/28`. The pitch/phase/aperture hypothesis is separately killed if the five FPs persist at
  the true basis and the `20261030-v0`/`-v2` control (same detected geometry and appearance) keeps
  `0` vs `2` fixed errors; the false-grid hypothesis is killed if `20261030-v1`'s stage box is not
  the source of its two FNs.
- Population: the same `28` v3 boards and `2,986` anchored cells (`35` active, `28` ghost, `309`
  locked) over the `12` ancestry groups; the 23 px group is four boards (`180/180/180/171` anchored
  cells) with `5` locked cells and the fixed read's `7` errors (`2` FN on `-v1`, `2` FP on `-v2`,
  `3` FP on `20261035-v2`).
- Admission: the same population, `1,200` MiB, `<= 900` s, `--work-items 28`, `--threads 1`; no
  checkpoint, no corpus or label write.
- Prediction, registered before the run: the five FPs are not locked cells (active/bevel, ghost or
  empty); the two FNs are the only two locked cells on `20261030-v1`, whose stage box is a false
  grid at `4.885` cells in y while its true basis is isotropic `17.42` px; the true fixed read
  catches those two but adds two FPs, so the count persists; the `20261030-v0`/`-v2` pair shares the
  same detected geometry and appearance (`0` vs `2` fixed errors); the stage pitch anisotropy
  (`0.976`-`1.013`) is an estimator effect, not the true board (`u_t = v_t`). The leave-one-board-out
  threshold will be `0` or will trade one board for another; the fixed read will stay at `7` or lose
  the v0 exact board; the head stays `8` / `23/28` / `21/28`; the candidate is killed.
- Cost: `<= 900` s wall, `1,200` MiB, `28` work items, `--threads 1`; one replay, three head fits
  (stage, strict, true), the per-cell rows and the threshold sweep; no accelerator.
- Disk: `<= 8` MiB, one report JSON and one receipt; no weights, no snapshots.
- Receipts: `runs/regime-audit-r1-job.json`; report `runs/regime-audit-r1.json`; narrative
  `docs/EXP059_REGIME_AUDIT.md`.
- Seven answers. **mechanism** the fixed read's binary locked threshold cannot separate the active
  bevel/ghost/empty cells from locked, and one board's false grid supplies the two FNs; the
  threshold is the only candidate that can touch true-basis errors; **information** no new pixels or
  labels - the per-cell logits, classes and patch geometry are already in the committed replay;
  **generalization** the same `12` groups and folds, with a leave-one-board-out threshold on the
  four 23 px boards; **population** the fixed `28` boards / `2,986` cells and the `4`-board / `711`
  cell group; **kill criterion** fixed `< 7`, exact `>= 25/28`, head `<= 8`, joint `>= 21/28`, no
  board regression; **cost** priced above; **learning-path check** r3 left the `7` as the named
  residual; this audit measures whether a threshold, a pitch/phase fix or the fold refit can explain
  them before any new head or detector is admitted.

**Result (measured 2026-11-26, r3): the predicted kill was missed - the candidate passed.** The
leave-one-board-out thresholds were `0.45` (`-v1`), `0.30` (`-v2`) and `0.45` (`20261035-v2`), not
`0`; the fixed read moved `7 -> 5` (`3` FP / `2` FN), exact stayed `25/28`, no board regressed, and
the head stayed `8` / `23/28` / `21/28`. The `-v1` false grid supplies the two FNs (no threshold
repairs them; the target-local oracle is `2` errors at `-1.45` or `0.0`), the `-v2` two active
cells remain (`0.393559`/`0.407509` above the selected `0.30`; the target oracle is `0.45`), and the
`20261035-v2` threshold removes two of three stage-basis empty FPs, leaving the `9.232493` cell.
The true basis's nine group FPs are all active cells, not the same seven; the 4-class head resolves
eight of the nine at the granted basis (`20261035-v2` target `182` is its one head error). The
proving run is `runs/regime-audit-r3-job.json` at clean head `e94e7ef`, with
`scripts/regime_threshold.py` digest `582d1382...`; r1 (exit `1`, interface) and the inline r2 are
retained. Narrative `docs/EXP059_REGIME_AUDIT.md`.
## EXP-060 - the false-grid frame and the 23 px tie: a far tie-break against the residual five

- Trial: EXP-060, a second pre-registered read of the same `28` v3 boards / `2,986` anchored cells
  as r3, with two objects. (1) The strict fixed read's residual `5` after EXP-059: can a
  label-free, board-generic tie-break in the committed leave-one-board-out calibration clear the
  `-v2` active pair (and possibly the `20261035-v2` `33` empty) without a regression? (2) The
  `-v1` false-grid frame and the `20261035-v2` x/phase registration: score every candidate the
  committed `box_search` detector generated, score the true-basis frame under the identical
  objective, and decide whether the wrong frame is a clear win, a tie, or a near-tie and whether a
  board-generic raster-only candidate can select it. No head, weighting or capacity arm is run;
  the granted-lattice head remains diagnostic.
- Decision rule (fixed now): the candidate is **`regime_tie_far`**. The committed
  `regime_threshold` calibration chooses, for each of the three error-bearing 23 px boards, one
  threshold from the `0.05` grid that minimises the fixed locked errors on the *other* three 23 px
  boards; the committed tie-break is the threshold closest to `0`. The candidate keeps the grid and
  the leave-one-board-out fit and changes only the tie-break: **the largest threshold in the fit
  tie**, the far positive member, with the target board's labels unread. This is an instrument
  calibration on the fixed read, not a per-board constant, not the oracle, not a new head.
  For the registration object the diagnostic is fixed too: the true-basis frame is scored with the
  detector's own `score_box` objective; the winner, every candidate, the true frame's score and the
  signed margin are reported. A wrong frame is **correctable** only if its true-basis frame is a
  near-tie or better (relative margin `<= 0.10`), the detector's own generators already contain a
  candidate at that frame, and a label-free guard selects it; otherwise the wrong frame is the
  best candidate the admitted rule can produce and the object is a measured kill.
- Acceptance: fixed locked errors `< 5` (i.e. at most `4`), fixed exact `>= 25/28`, the declared
  primary head's locked errors `<= 8`, its joint exact `>= 21/28`, and no board's fixed errors
  increase against the r3 candidate's per-board read.
- Kill: the candidate is killed if the fixed read stays at `>= 5` errors, any of the `28` boards'
  fixed errors increases, exact falls below `25/28`, the head exceeds `8`, or joint falls below
  `21/28`. The false-grid registration hypothesis is killed if the true-basis frame's relative
  score margin is `> 0.10` (a clear win for the wrong grid) **or** the true frame is not in the
  detector's candidate set and no board-generic raster-only generator can place it; a near-tie
  that no admitted candidate can select is a kill of the selectable defect, not of the scoring
  rule. The `0.45`-specific question is answered separately: `0.45` is the `-v2` target-local
  oracle; a general fit-tie rule may select another member (the far tie), and that is reported as
  the rule it is, never as `0.45`.
- Population: the same `28` v3 boards and `2,986` anchored cells (`35` active, `28` ghost, `309`
  locked) over the `12` ancestry groups; the 23 px group is four boards (`180/180/180/171` anchored
  cells, `5` locked) with the r3 candidate's `5` errors (`-v1` `42/52` FN, `-v2` `161/162` FP,
  `20261035-v2` `33` FP).
- Admission: the same population, `1,200` MiB, `<= 900` s, `--work-items 28`, `--threads 1`; no
  checkpoint, no corpus or label write; every r3 gate green before the report is written.
- Prediction, registered before the run: the far thresholds are `9.35` (`-v1`), `9.35` (`-v2`)
  and `1.45` (`20261035-v2`); `-v2`'s two active cells (`0.393559`/`0.407509`) fall below `9.35`
  and the `-v2` locked cell is read at its own logit (predicted `1` FN if it is below `9.35`);
  `20261035-v2`'s `33` (`9.232493`) stays above `1.45` (predicted `1` FP); `-v1`'s two locked FNs
  are below every threshold (predicted `2` FN). Fixed read predicted `4` (`1` FP / `3` FN) /
  `25/28` exact, against r3's `5`; no board regresses; head `8` / `23/28` / `21/28`; joint `21/28`.
  For the registration: the `-v1` and `20261035-v2` winning frames have `wall_support 0.0` and win
  on the `cell_uniformity` term (`0.959`/`0.978`), not on grid/wall support; the true-basis frame is
  predicted to be a near-tie (relative margin `<= 0.10`) but is **not** one of the two generated
  candidates, so the wrong frame is the best frame the admitted generators can produce; the
  near-tie is a kill of the selectable defect. The `20261035-v2` `x` fit is predicted to remain
  unplaceable from the block edges (the committed reason is "the edge phase sits outside the
  drawing band: not resolvable from block edges") at a signed `+1.907372`-cell x offset.
- Cost: `<= 900` s wall, `1,200` MiB, `28` work items, `--threads 1`; one replay, the fixed read at
  stage/strict/true, the declared 4-class head at strict, the r3 threshold reconstruction, the
  `tie_far` sweep and the 28-frame score.
- Disk: `<= 8` MiB, one report JSON and one receipt; no weights, no snapshots.
- Receipts: `runs/regime-audit-r4-job.json`; report `runs/regime-audit-r4.json`; narrative
  `docs/EXP060_REGISTRATION_AUDIT.md`; the r3 receipt remains the baseline.
- Seven answers. **mechanism** the committed calibration's tie-break is arbitrary closest-to-zero;
  the fit-error tie also contains far thresholds that clear the `-v2` active pair, and the
  false-grid frame is a content-driven candidate on a `no_grid`/`no_border` board, not a pitch or
  phase failure; **information** no new pixels, labels, head or feature - the fixed logits, the
  detector candidates and the true-basis score are already committed; **generalization** the same
  `12` groups and folds, leave-one-board-out on the four 23 px boards, and all `28` boards for the
  regression rule; **population** the fixed `2,986` cells and the `711`-cell 23 px group;
  **kill criterion** fixed `< 5` / exact `>= 25` / head `<= 8` / joint `>= 21` / no regression, and
  the `0.10` true-frame margin with the candidate-set condition; **cost** priced above;
  **learning-path check** r3 measured the five and named the false grid, the `-v2` pair and the
  `33` empty; this read separates a tie-break calibration from a registration repair before any
  new detector or head is admitted.

- Result (r4 (`runs/regime-audit-r4-job.json` `passed`, exit `0`, `16.266` s, peak `417,763,328` B, `28` items, one thread, `git_head 0033f97`, `git_dirty: false`)). **Accepted.** The far tie selects `1.5` for all three
  targets (fit ties `22`/`25`/`22`), not the predicted `9.35`/`9.35`/`1.45` - a
  recorded prediction miss. Fixed `5 -> 3` (`1` FP / `2` FN), exact `25 -> 26`,
  head `8` / `23/28` / `21/28` and joint `21/28` unchanged, `no_regress: true`,
  per-board delta `-2` on `20261030-v2` and `0` elsewhere. The `-v2` oracle `0.45`
  also gives `0`, but the admitted general rule selects `1.5` and gives `0` without
  it (`admitted_rule_selects_045: false`). **Registration killed:** `-v1`'s true
  frame outscores the winner `1.375646` vs `1.297856` (relative `-0.059937`,
  near-tie) yet is not a detector candidate (`raster_candidate: false`,
  `wall_support_guard: false`); `20261035-v2` is the analogue at `1.393477` vs
  `1.388407` (`-0.003652`); `correctable_boards` is empty across all `28` boards
  although `21` are near-ties and `5` flip. The `x` phase stays at `+1.907372` with
  the edge-phase reason and `columns: 0`.

## EXP-061 - candidate coverage: the true-basis frame emitted, against the `-v1` locked pair

- Mechanism. r4 measured that the committed detector never generates the board's
  true-basis frame while the committed objective already scores it above the
  winning frame: `-v1` `1.375646` vs `1.297856`, `20261035-v2` `1.393477` vs
  `1.388407` (`scripts/box_search.py`: `score = wall+grid+(1-uniformity)+0.5*stack`,
  `scored.sort(key=-score)`, so higher wins). The hypothesis is that the two
  `20261030-v1` locked FNs at `42/52` are a **candidate-coverage** defect, not a
  scoring, pitch or ink defect: emit the origin grid around the granted basis and
  the committed rule will select the true frame.
- Fix. A committed module `scripts/regime_origin_emission.py` emits every frame on
  a declared origin grid (`ORIGIN_STEPS` = `-1.0, -0.5, -0.25, 0, 0.25, 0.5, 1.0`
  cells on both axes, identical for every board) around the granted lattice, keeps
  the granted `u`/`v`, scores each with `score_box`, and returns the winner.
  `scripts/regime_origin_audit.py` (r5) selects `max(detector winner, emitted best)`
  per board, re-reads the fixed head at that lattice, and refits the declared
  far tie-break on the resulting logits. Nothing keys on a board id; the granted
  lattice makes this an instrument and a teacher, never an inference path.
- Population: the r3/r4 population unchanged: `28` boards, `2,986` anchored fixed
  cells (`35` active, `28` ghost, `309` locked), `12` ancestry groups, the four
  23 px boards and all `28` for the regression rule.
- Admission: `1,200` MiB, `<= 900` s, `--work-items 28`, `--threads 1`, one replay,
  `scripts/run_bounded.py`; every r3 and r4 gate green before any verdict is written
  (fixed `7`/`32`/`16`, strict `3`/`26` at the far tie, head `8`/`23`/`21`).
- Kill: fixed `>= 3` errors, registered before the run. The candidate-coverage hypothesis is **falsified** if the
  emission read's fixed locked errors are `>= 3` (no improvement on r4's `3`), or any
  of the `28` boards' fixed errors increase against r4, or fixed exact falls below
  `26/28`. It is **accepted** only if fixed `< 3`, exact `>= 26`, every per-board
  error is `<=` r4's, head `<= 8` and joint `>= 21/28`.
- Prediction, registered before the run. The emitted true frame wins on `-v1`
  (`+0.077790`) and on `20261035-v2` (`+0.005070`). At `-v1`'s true basis `42/52`
  become TPs (true logits `+2.918732`/`+7.369772`) and `161/162` become FPs
  (`+0.311084`/`+0.883272`), so that board's fixed errors stay `2` at offset `(0,0)`
  and the emitted read is predicted **not** to reach `< 3` unless a non-zero
  neighbour separates the two cell groups; `20261035-v2`’s `33` is cleared at its
  true basis while three active cells appear, so that board is predicted to regress
  `1 -> 3`. Predicted verdict: **falsified**, fixed `>= 3`, with the miss recorded.
- Cheapest instrument. The emission grid alone (28 x 49 frames) scored with the
  committed objective, before any head is read; the fixed re-read follows only the
  selected frame.
- Cost: `<= 900` s wall, `1,200` MiB, `28` work items, one thread, one replay.
- Disk: `<= 8` MiB, one report JSON and one receipt; no weights, no snapshots.
- Receipts. `runs/regime-origin-r5-job.json`, report `runs/regime-origin-r5.json`;
  narrative `docs/EXP061_ORIGIN_EMISSION.md`; r4 remains the baseline.
- Seven answers. **mechanism** the committed generators never emit the frame the
  committed objective prefers; **information** no new pixels, labels, head or
  feature - the granted basis, the objective and the fixed head are already
  committed; **generalization** the same `12` groups and folds, all `28` boards for
  the regression rule; **population** `2,986` fixed cells, `711` in the 23 px group;
  **kill criterion** fixed `< 3` / exact `>= 26` / no regression / head `<= 8` /
  joint `>= 21`; **cost** priced above; **learning-path check** r4 killed the
  registration at fixed `3` and named the generator's coverage as the implicated
  assumption, so this is the one arm that tests it before any new detector family.

## EXP-062 - the emission arm's decomposition: zero-offset truth, neighbour argmax, threshold collateral

Replaces EXP-061 (which it names, as the failed first pass it repairs).

- Why a successor. r5 (`runs/regime-origin-r5-job.json`, `passed`, exit `0`,
  `43.227` s, peak `428,806,144` B) measured the emission arm at fixed `3 -> 73`
  (`38` FP / `35` FN), exact `16`, `accepted: false`. Its two numeric fields agree
  with its tables, but its one-line `plain` summary garbled the emission exact
  count (`exact 25 -> 26`, `head exact 26 -> 16`), so it is retained and not cited
  as closing evidence. r5's outcome also confounds two effects: the emitted grid's
  argmax sits on the grid edge on several boards (the objective does not peak at the
  granted origin), and the far tie-break refits to `10.35` on the emission logits,
  which manufactures false negatives population-wide.
- Change. The same instrument with three declared diagnostics computed before any
  verdict, and a summary string that prints only the figures its tables carry.
- Diagnostics. (i) **zero-offset**: select the granted frame only (`offset (0,0)`),
  which is the mechanism in its cleanest form, and read the fixed head there;
  (ii) **at the r4 thresholds**: the emission logits read at the r4 far-tie
  thresholds instead of the refitted ones, isolating threshold collateral;
  (iii) **argmax at the grid edge**: how many boards' emitted argmax has
  `|dx| = 1` or `|dy| = 1`, i.e. how often the objective is still rising at the
  edge of the declared grid rather than peaking at the granted origin.
- Kill: fixed `< 3` required, registered before the run. The candidate-coverage mechanism is **falsified** if
  any of the three readings fails to reach fixed `< 3` with exact `>= 26` and zero
  per-board regressions against r4. It is **accepted** only if one of them reaches
  fixed `< 3`, exact `>= 26`, no board regresses, head `<= 8`, joint `>= 21`.
- Population: `28` boards, `2,986` fixed cells, `711` in the 23 px group.
- Admission: `1,200` MiB, `<= 900` s, `28` items, one thread, one report.
- Cost: `<= 900` s wall, `1,200` MiB, `28` work items, one thread.
- Disk: `<= 8` MiB, one report JSON and one receipt.
- Prediction, registered before the run. Zero-offset is predicted to read `3`
  (`-v1` `2`, `-v2` `0`, `20261035-v2` `3`, others as r4) - the `-v1` pair clears
  but the board does not improve, and `20261035-v2` regresses `1 -> 3`. The
  r4-threshold reading is predicted below `73` but still `> 3`. More than half of
  the `21` selected boards are predicted to sit on the grid edge. Predicted
  verdict: **falsified** on all three.
- Receipts. `runs/regime-origin-r6-job.json`, report `runs/regime-origin-r6.json`;
  r5 retained; narrative `docs/EXP061_ORIGIN_EMISSION.md`.

- Result (EXP-061, r5 `runs/regime-origin-r5-job.json` `passed`, exit `0`, `43.227` s,
  head `522d862`). **Falsified.** Fixed `3 -> 73` (`38` FP / `35` FN), exact `16`,
  `accepted: false`; `21` boards selected an emitted frame. The summary string garbled
  the emission exact count, so r5 is retained and EXP-062 re-runs it.
- Result (EXP-062, r6 `runs/regime-origin-r6-job.json` `passed`, exit `0`, `42.66` s,
  peak `427,888,640` B, head `6706780`, `git_dirty: false`). **Falsified on all three
  readings.** Grid arm `73` / `16`, r4-threshold `72` / `17`, zero-offset `5` / `24`.
  Zero-offset per-board: `-v0 2`, `-v1 0`, `-v2 0`, `20261035-v2 1`, plus `+1` on
  `20261026-v2` and `20261034-v1`; `no_regress: false`. The `-v1` pair clears exactly
  as the mechanism predicts, and the arm is still refused. Predictions missed: expected
  zero-offset `3` with `-v1 2` / `v35 3`; measured `5` with `-v1 0` / `v35 1`; expected
  more than half of the selected frames on the grid edge, measured `8/21`.

## EXP-063 - per-cell frame admission from local ink evidence

- Mechanism. Frame-level selection is closed (`EXP-061`/`EXP-062`: the granted frame
  clears `20261030-v1`'s pair but costs `-v0` `0 -> 2` and `+1` on two boards). The
  remaining question is narrower: is a *cell* admissible at the granted frame when its
  strict-frame patch is background and its granted-frame patch is filled? That is the
  signature of misregistration, and it is local, label-free and already computed.
- Fix. A committed module `scripts/regime_cell_admission.py` decides per cell from the
  two `cell_features` vectors and the board's own grey standard deviation: admit iff
  `strict interior std <= 0.25 * board std` and `granted interior std >= 0.50 * board
  std`. Shares of the board's own scale, no fitted value, no board id, and no read of
  the locked or error lists. `scripts/regime_admission_audit.py` applies it to every
  cell whose two-frame prediction differs, keeps the committed far-tie thresholds, and
  records the separability of the gain and loss cells per feature.
- Population: the r3/r4 population unchanged - `28` boards, `2,986` anchored fixed
  cells (`35` active, `28` ghost, `309` locked), `12` ancestry groups, all `28` boards
  for the regression rule.
- Admission: `1,200` MiB, `<= 900` s, `--work-items 28`, `--threads 1`, one replay via
  `scripts/run_bounded.py`; r4's read reproduced as a gate (fixed `3` / `26`, head
  `8` / `23` / `21`) before any verdict is written.
- Kill: fixed `>= 3` errors, registered before the run. The cell-admission mechanism is
  **falsified** if the admitted read's fixed locked errors are not strictly below `3`,
  or any of the `28` boards' fixed errors increase against r4, or exact falls below
  `26/28`. It is **accepted** only if fixed `< 3`, the `20261030-v1` per-board count is
  `0`, exact `>= 26`, no board regresses, head `<= 8` and joint `>= 21/28`.
- Cost: `<= 900` s wall, `1,200` MiB, `28` work items, one thread, one replay.
- Disk: `<= 8` MiB, one report JSON and one receipt; no weights, no snapshots.
- Prediction, registered before the run. `20261030-v1`'s strict frame is `4.885190`
  cells off in y, so its `42/52` patches are background while their granted patches are
  filled: admitted. `20261030-v0` is `0.063179` cells off, so its `161/162` patches are
  filled at the strict frame and are **not** admitted; the same is predicted for the
  `20261026-v2` and `20261034-v1` gain cells. Predicted read: fixed `3 -> 1`
  (`-v1` `0`, `-v2` `0`, `20261035-v2` `1`), exact `27/28`, no regression, head
  unchanged `8` / `23/21` - **accepted**.
- Separability. The receipt reports, for the gain cells (`-v1`'s `42/52`) and the loss
  cells (`-v0`'s `161/162` and the two `+1` boards' cells), each candidate feature's
  per-class range and the best single-threshold accuracy, so a refusal is a measurement.
- Receipts. `runs/regime-admission-r7-job.json`, report `runs/regime-admission-r7.json`;
  narrative `docs/EXP063_CELL_ADMISSION.md`; r4 and r6 remain the baselines.

## EXP-064 - per-cell admission from ink mass against the board's paper

- Mechanism. `EXP-063` was falsified at r9: the std rule admitted `0/19` differing
  cells, because a solidly filled patch is as *flat* as background - the interior std is
  `0.0` on both the `-v1` gain cells and the `-v0` loss cells. The mechanism still
  stands (the `-v1` pair is misregistered into background), but occupancy has to be
  read from the patch *mean* against the board's own paper colour, not from its spread.
- Fix. The same committed module gains `ink`: the distance between a patch's mean sRGB
  colour and the board's paper colour (median block colour over its 200 cells), in units
  of the board's grey std. Declared rule: admit the granted-frame read for a cell iff
  `strict ink <= 0.15` and `granted ink >= 0.35`. Both are shares of the board's own
  scale; no board id, no fitted value, no read of the locked or error lists.
- Population: the r3/r4 population unchanged - `28` boards, `2,986` anchored fixed
  cells (`35` active, `28` ghost, `309` locked), `12` ancestry groups, all `28` boards.
- Admission: `1,200` MiB, `<= 900` s, `--work-items 28`, `--threads 1`, one replay via
  `scripts/run_bounded.py`; r4's read reproduced as a gate (fixed `3` / `26`, head
  `8` / `23` / `21`) before any verdict is written.
- Kill: fixed `>= 3` errors, registered before the run. **Falsified** if the admitted
  read's fixed locked errors are not strictly below `3`, or any of the `28` boards'
  fixed errors increase against r4, or exact falls below `26/28`. **Accepted** only if
  fixed `< 3`, `20261030-v1` at `0`, exact `>= 26`, no board regresses, head `<= 8` and
  joint `>= 21/28`.
- Cost: `<= 900` s wall, `1,200` MiB, `28` work items, one thread, one replay.
- Disk: `<= 8` MiB, one report JSON and one receipt; no weights, no snapshots.
- Prediction, registered before the run. `-v1`'s `42/52` have strict ink `0.0` (their
  strict patches are flat paper) and filled granted patches, so they are admitted; the
  `-v0` pair reads `strict ink` at or above the empty bound because its strict lattice
  is only `0.063179` cells off and its patches sit on a block. Predicted read: fixed
  `3 -> 1` (`-v1` `0`, `-v0` `0`, `-v2` `0`, `20261035-v2` `1`), exact `27/28`, no
  regression, head unchanged `8` / `23/21` - **accepted**. The `20261035-v2` cell `33`
  is not harvestable by this rule (the granted patch is empty there, and granting it
  moves the board's error to cell `182`).
- Separability. The receipt reports both the std and ink readings per gain and loss
  cell with per-feature ranges and the best single-threshold accuracy.
- Receipts. `runs/regime-admission-r10-job.json` and
  `runs/regime-admission-r11-job.json`, reports `runs/regime-admission-r10.json` and
  `runs/regime-admission-r11.json`; r9 (`0/19` admitted, fixed `3`) is retained as the
  falsified first rule; r4 and r6 remain the baselines.

- Result (EXP-063, r9). **Falsified by its own admission test**: `0` of `19` differing
  cells admitted, read unchanged at fixed `3` / exact `26`, deltas `{}`, group
  `{-v0 0, -v1 2, -v2 0, 20261035-v2 1}`. Cause: a solidly filled patch and flat
  background share an interior std of `0.0`, so the spread rule cannot read occupancy.
  Two earlier receipts failed inside the instrument (r7, r8; V-298) and are retained.

- Result (EXP-064, r10). `passed`, exit `0`, `14.116` s, peak `418,439,168` B, head
  `49101cf`, `git_dirty: false`; `5` of `19` cells admitted. Fixed `3 -> 2`, exact
  `26 -> 27`, FP `1 -> 2`, FN `2 -> 0`; `20261030-v1` reaches `0` (its `42/52` clear),
  `-v0` / `-v2` unchanged at `0`, and `20261035-v2` regresses `1 -> 2` through cell
  `182`: `delta {-v1: -2, 20261035-v2: +1}`, `no_regress: false`, `accepted: false`,
  `kill: true`. Head unchanged `8` / `23/28` / `21/28`. Best single-feature separation
  `0.894737` (`strict_ink`, `strict_logit`), so the gain and loss classes are not
  separable by local evidence; the pair is correctable per cell but only at the cost of
  the active cells at the same true frame. Re-issued as r11 (`runs/regime-admission-r11-job.json` `passed`, exit
  `0`, `13.802` s, peak `418,177,024` B, head `5b01659`) with the registered prediction
  and `prediction.misses = [\"fixed_errors\", \"v35\", \"no_regress\"]` in the receipt;
  every admission number is identical to r10's.

## EXP-065 - per-cell frame admission from a learned locked-vs-active layer head

- Mechanism. `EXP-064` was refused at r11 for one reason: its hand ink rule cannot tell a
  locked cell from an active one, so it clears `20261030-v1`'s pair (`2 -> 0`) and also
  admits `20261035-v2`'s three real active cells (`1 -> 2`). The record's next object is
  the one mechanism that can carry that distinction - a head that models locked and active
  occupancy jointly - and `EXP-056` measured the layer cue to exist in the same thirty
  statistics (active-vs-locked mean per-fold AUC `0.928`, pooled `0.939`). This card asks
  whether that cue survives at the granted frame on exactly the five disputed cells.
- Fix. A committed module `scripts/regime_layer_head.py` holds the declared, label-free
  part: board-normalised feature vectors (block means against the board's own paper colour
  and grey scale, in board-std units) and the admission predicate. The head is one linear
  `3`-class softmax over `empty / locked / active` (ghost scored as empty, as in EXP-056),
  fitted by the committed `joint_layer_read.fit_head` (LBFGS, `300` iterations, one seed
  per fold, uniform class weights), leave-one-ancestry-group out over the `12` groups. Rule,
  fixed before the run: admit the granted-frame read for a cell iff its strict patch is
  background (`ink <= 0.15`), its granted patch is filled (`ink >= 0.35`) - both EXP-064's
  committed bounds - and the held-out head's granted-frame argmax is `locked` at the `0.0`
  crossing. Three arms are declared: `board_both` (primary, `60` board-normalised features),
  `raw_both` (`60` raw features) and `board_granted` (`30` granted-frame features). The
  EXP-064 ink rule is recomputed in the same receipt as the control.
- Population: the r3/r4 population unchanged - `28` boards, `2,986` anchored fixed cells
  (`35` active, `28` ghost, `309` locked), `12` ancestry groups, all `28` boards for the
  regression rule; r4's read reproduced as a gate (fixed `3` / `26`, head `8` / `23` / `21`)
  and r11's ink control reproduced as a gate (fixed `2` / `27`, v35 `2`).
- Admission: `1,200` MiB, `<= 900` s, `--work-items 28`, `--threads 1`, one replay through
  `scripts/run_bounded.py`; no checkpoint, corpus or image is written.
- Kill: fixed `>= 3` errors, registered before the run. **Falsified** if the admitted read's
  fixed locked errors are not strictly below `3`, or any of the `28` boards' fixed errors
  increase against r4, or exact falls below `26/28`. **Accepted** only if fixed `< 3`,
  `20261030-v1` at `0`, exact `>= 26`, no board regresses, head `<= 8` and joint `>= 21/28`.
  The head is an admission gate only: its own whole-population read is expected to be worse
  than the fixed read (`EXP-056` measured `8` locked errors at the granted frame), and a
  head read is never substituted for the fixed statistic.
- Cost: `<= 900` s wall, `1,200` MiB, `28` work items, one thread, one replay, three head
  fits of `12` folds each.
- Disk: `<= 8` MiB, one report JSON and one receipt; no weights, no snapshots.
- Prediction, registered before the run. `-v1`'s `42/52` are locked cells whose granted
  patches are filled, and `20261035-v2`'s `172/182/192` are that board's active piece at its
  own frame, so the layer feature should separate them: predicted admitted read fixed
  `3 -> 1` (`-v1` `0`, `-v0` `0`, `-v2` `0`, `20261035-v2` `1`), exact `27/28`, no
  regression, head unchanged `8` / `23/21` - **accepted**. Registered risk, stated as part
  of the prediction: if the head pools palettes across boards it may call all five cells
  `locked`, reproducing r11's shape (fixed `2`, v35 `2`, `no_regress: false`) and killing
  the card.
- Separability. The receipt reports, per differing cell, the ink readings, the head's class
  probabilities under all three arms, the controls (`ink_only`, `layer_only`,
  `layer_and_ink`) and a within-board leave-one-out nearest-centroid layer accuracy for
  every board that carries both classes, so a refusal states what the statistics can carry.
- Receipts. `runs/regime-layer-r13-job.json`, report `runs/regime-layer-r13.json`;
  narrative `docs/EXP065_LAYER_ADMISSION.md`; r4 and r11 remain the baselines. The r12
  receipt is a retained launch refusal (`launch_refused`, exit `1`, `0.129` s, head
  `32b3bd9`, `git_dirty: false`): the runner's V-030 rule refuses a relative child
  executable with forward slashes, so no study ran under it. The card is amended here,
  before any study receipt exists, and the deciding run is r13.
- Result (EXP-065, r14). `passed`, exit `0`, `17.568` s, peak `418,758,656` B, head
  `2f62ed5`, `git_dirty: false`; `3` of `19` differing cells admitted. Fixed `3 -> 3`,
  exact `26 -> 26`, FP `2`, FN `1`; delta `{-v1: -1, 20261035-v2: +1}`, group
  `{-v0 0, -v1 1, -v2 0, v35 2}`, `no_regress: false`, `accepted: false`, `kill: true`.
  The head admits `-v1` `52` (locked probability `1.0`) and refuses `-v1` `42` as
  `active` (`0.0`), while admitting `20261035-v2` `182`/`192` as `locked` (`1.0`) and
  refusing `172` as `active` (`0.000007`). Its whole-population read is `11` locked
  errors / `22` exact, with locked recall `0.993528` and active recall `0.742857`; the
  `raw_both` and `board_granted` arms read `9` / `22` and `9` / `21`. The EXP-064 ink
  control reproduces r11 inside the run (`5` admitted, fixed `2`, exact `27`).
  Prediction miss: measured fixed `3` / v1 `1` / v35 `2` / exact `26` against the
  registered `1` / `0` / `1` / `27`, so `prediction.misses` names five entries. r13
  (`runs/regime-layer-r13-job.json`, `passed`, head `03ccee8`) is the superseded attempt
  with identical decision numbers and the V-299 diagnostic denominator; r12 is retained
  as a `launch_refused` receipt (V-030 rule). Narrative
  `docs/EXP065_LAYER_ADMISSION.md`.

## EXP-066 - per-cell frame admission from the ghost shadow under the active piece

- Mechanism. The three refused mechanisms (spread, ink, learned layer head) all read the
  cell's own patch. This card tests evidence none of them can express: the corpus draws the
  active piece's hard-drop ghost at `ghost_alpha` (`110` of `255`) as a tint of the piece's
  own colour, in the piece's columns, beyond a paper gap. A locked cell has stack or paper
  below it; a falling active cell has paper and then that faint tint; a piece that rests on
  its landing position has no visible ghost at all, because the tint coincides with the
  opaque piece. That precondition is the object of the card as much as the head is.
- Fix. `scripts/regime_ghost_shadow.py` builds eight label-free column statistics per cell
  at the granted frame - `own_ink`, `shadow_peak` (largest `ink * hue_match` below),
  `shadow_gap`, `shadow_mass`, `faint_ratio` (peak ink over own ink), `paper_gap` (rows
  under the committed empty bound immediately below), `ink_offset` and `under_ink` - and the
  declared admission predicate. `scripts/regime_ghost_audit.py` fits the committed head
  family (one linear `3`-class softmax, uniform weights, leave-one-ancestry-group out) on
  two arms: `ghost` (the eight statistics, primary) and `ghost_ink` (the eight plus the two
  committed ink readings).
- Population: the r3/r4 population unchanged - `28` boards, `2,986` anchored fixed cells
  (`35` active, `28` ghost, `309` locked), `12` ancestry groups, all `28` boards for the
  regression rule. The `35` anchored active cells are the supply population: the run counts
  how many of them have a ghost strictly below in their own column and paper under them,
  because a mechanism whose precondition is absent is a different finding from one that
  reads and fails.
- Admission: `1,200` MiB, `<= 900` s, `--work-items 28`, `--threads 1`, one replay through
  `scripts/run_bounded.py`; no checkpoint, corpus, image or model run.
- Gates, before this arm's verdict: r4's read (fixed `3` / `26`, head `8` / `23` / `21`),
  the EXP-064 ink control (`5` admitted, fixed `2`, exact `27`, v35 `2`) and the EXP-065
  layer arms (`layer_only` `4` / `4` / `25`, `layer_and_ink` `3` / `3` / `26`, `board_both`
  head `11` / `22`). Any deviation raises before a report is written.
- Kill: fixed `>= 3` errors, registered before the run. **Falsified** if the admitted read's
  fixed locked errors are not strictly below `3`, or any of the `28` boards' fixed errors
  increase against r4, or exact falls below `26/28`. **Accepted** only if fixed `< 3`,
  `20261030-v1` at `0`, exact `>= 26`, no board regresses, head `<= 8` and joint `>= 21/28`.
- Cost: `<= 900` s wall, `1,200` MiB, `28` work items, one thread, one replay; three head
  fits (the layer `board_both` control and the two ghost arms) of `12` folds each.
- Disk: `<= 8` MiB, one report JSON and one receipt; no weights, no snapshots.
- Prediction, registered before the run. The ghost cue is absent exactly where it would
  have to work. `20261035-v2`'s three active cells are at rows `17`/`18`/`19` of column `2`
  and row `19` is the floor, so the piece rests on its landing position: the ghost coincides
  with it and no tint is drawn below, giving `paper_gap 0`, `shadow_peak 0` and the same
  profile as a cell at the bottom of a stack. `20261030-v1`'s locked pair is at rows `4`/`5`
  of column `2` while that board's active piece is at row `16`, so any ghost is at least
  `11` rows below, past stack or paper, and belongs to the piece rather than to those cells.
  Predicted read: the head calls the five disputed cells `locked` (as the r14 primary did on
  `182`/`192` and the ink rule did on all five) and admits all five, so fixed `3 -> 2`,
  exact `26 -> 27`, `-v1` `0`, `-v0` `0`, `-v2` `0`, `20261035-v2` `2`, `no_regress: false`
  - **falsified**. Registered risk: if the far shadow in `-v1`'s column is read as evidence
  of active, the head refuses `42`/`52`, the read stays `3` / `26` with `0`-`1` admitted,
  and the patient is falsified in a different shape - the misses list says which.
- Separability. The receipt reports, for each of the eight statistics, the gain and loss
  ranges and the best single-threshold accuracy over the `19` differing cells, beside the
  EXP-065 table, plus the supply counts and every supplied cell's `fall_distance`,
  `paper_gap`, `shadow_gap` and `faint_ratio`.
- Receipts. `runs/regime-ghost-r16-job.json`, report `runs/regime-ghost-r16.json`;
  narrative `docs/EXP066_GHOST_SHADOW.md`; r4, r11 and r14 remain the baselines. The
  r15 receipt is a retained instrument failure (`failed`, exit `1`, `16.958` s, head
  `69913a9`, `git_dirty: false`): the ghost block read the granted lattice from
  `targets`, which an earlier block in the same harness rebinds to the list of threshold
  targets (V-300). No report was written; the card is amended here, before any study
  receipt exists, and the deciding run is r16.
- Result (EXP-066, r16). `passed`, exit `0`, `19.955` s, peak `565,530,624` B, head
  `40fb869`, `git_dirty: false`; the ghost admission admits `0` of `19` differing cells and
  the read is unchanged at fixed `3` / exact `26` (delta `{}`, `no_regress: true`,
  `accepted: false`, `kill: true`). The supply count is the finding: `0` of `35` anchored
  active cells have a ghost cell below them in their own column and `0` have paper
  immediately below, so the reduced-alpha ghost is never rendered where it would have to be
  read, and the primary head calls all five disputed cells `active`. The `ghost_ink`
  sensitivity arm admits `1` cell (`-v1` `42`) and reads `2` / `26` with no regression, but
  it does not clear the pair and its single admission is not attributable between the ghost
  statistics and the two ink readings. Best single-threshold separation on the disputed
  cells is `0.894737` (`faint_ratio`) - the same ceiling the thirty statistics had.
  Prediction miss: measured `3` / `2` / `1` / `26` / `true` against the registered
  `2` / `0` / `2` / `27` / `false`; `prediction.misses` names four entries. r15 is the
  retained instrument failure (V-300). Narrative `docs/EXP066_GHOST_SHADOW.md`.

## EXP-067 - the same ghost shadow read toward the floor (the EXP-066 direction defect)

- Mechanism. EXP-066's eight column statistics are computed on the wrong side of the cell.
  `Lattice` in `src/tetris_vision/state.py` is bottom-first: the origin is the bottom-left
  boundary and `v` points toward upper rows (`v = (0, -16)` on every training capture), so
  the cell physically below a cell at row `r` is `r-1`, not `r+1`.
  `scripts/regime_ghost_shadow.py` scanned `range(row+1, ...)` and its supply test compared
  `ghost_row > line`; both walk up the board while the module's docstring, its feature names
  and the EXP-066 card say below. The corpus spawns the active piece at the top of the well
  and draws its hard-drop ghost at the landing: on `training-20261029-v0` the active cells
  are rows `16`-`17` and the ghost cells rows `10`-`11`. The corrected statistic is the same
  eight numbers read toward the floor (`row-1 .. 0`, `ghost_row < line`); no feature, arm,
  gate or decision rule changes. V-301 records the defect and retains r16 unedited.
- Information. No new feature and no new parameter: the same eight statistics, now a function
  of the raster on the side the corpus draws the ghost. What changes is the evidence they can
  see. For an active cell the rows below are paper and then a reduced-alpha tint of the
  piece's own colour at the landing; for a locked cell they are stack (full-strength ink in
  any hue) or the floor. EXP-066 measured the mirror image, where the neighbour above an
  active cell is another active cell, which is why `under_ink` equalled `own_ink` and
  `paper_gap` was `0.0` at every active cell it reported.
- Generalization. The ghost is a client-appearance axis in `render_v4`
  (`alpha`/`outline`/`dotted`/`shadow`/`none`), and only some boards draw it, so the receipt
  splits the head's active recall by whether the board draws a ghost and reports the split as
  a diagnostic. The features are colour distance from the board's own paper and a hue match,
  both normalised by the board's own scale, and the held-out split is unchanged
  (leave-one-ancestry-group out).
- Population: r3/r4 unchanged: `28` boards, `2,986` anchored fixed cells (`35` active, `28`
  ghost, `309` locked), `12` ancestry groups, training mix, so every number is a diagnostic
  (DIRECTION section 7). The `35` anchored active cells remain the supply population.
- Admission: `1,200` MiB, `<= 900` s, `--work-items 28`, `--threads 1`, one replay through
  `scripts/run_bounded.py`; no checkpoint, corpus, image or model run. The r11 ink control
  (`5` / `2` / `27`), the r14 layer arms (`4` / `4` / `25`, `3` / `3` / `26`, `board_both`
  head `11` / `22`), the r4 fixed read (`3` / `26`) and the EXP-066 `ghost_only` control
  (`5` / `8` / `22`) gate the arm before its verdict.
- Kill: retire the ghost channel unless the admitted read reaches fixed `< 3` errors with no
  board rising and exact `>= 26`. **Accepted** only if fixed `< 3`, `20261030-v1` at `0`, exact
  `>= 26`, no board regresses, head `<= 8` and joint `>= 21/28` - unchanged from EXP-066 so the
  two receipts are directly comparable.
- Cost: `<= 900` s wall, `1,200` MiB, `28` work items, one thread, one replay; three head
  fits of `12` folds each.
- Disk: `<= 8` MiB, one report JSON and one receipt; no weights, no snapshots.
- Prediction, registered before the run. (1) Supply: the corrected test finds a ghost below
  `16` of the `35` anchored active cells - only cells on the nonempty boards whose client
  draws a ghost can supply one - with `30` of `35` showing paper immediately below and `15`
  showing both. (2) Read: the head reads the five disputed cells `locked` and admits `2` of
  them (`-v1` `42`/`52`, whose below-profile is stack rather than paper), giving fixed
  `3 -> 2`, exact `26 -> 27`, `-v1` `0`, `-v0` `0`, `-v2` `0`, v35 `1`, no regression,
  **accepted**. (3) Separability: `under_ink` reaches `>= 0.947368` on the `19` differing
  cells, above the `0.894737` ceiling the mirrored profile produced. Registered risk: the two
  disputed boards draw no ghost (`20261030-v1` and `20261035-v2` both replay with
  `ghost.status == "absent"`), so any admission on them would come from the stack-below
  signature rather than the ghost; if that signature cannot separate locked from active - the
  EXP-063/064 lesson - the head admits `0`, the read stays `3` / `26`, and the falsification
  is the mirror's equal: the cue the correction supplies is not present where the read needs
  it.
- Separability. Per statistic, the gain and loss ranges and the best single-threshold
  accuracy over the `19` differing cells, plus the supply counts, per-board ghost status and
  the head's active recall split by whether the board draws a ghost.
- Receipts. `runs/regime-ghost-r17-job.json`, report `runs/regime-ghost-r17.json`; narrative
  `docs/EXP067_GHOST_DIRECTION.md`. r4, r11 and r14 remain the baselines; r16 is retained as
  the mirrored-profile measurement and is not re-scored.
- Instrument amendment (before the deciding receipt). `runs/regime-ghost-r17-job.json` is a
  retained instrument failure (`failed`, exit `1`, `62.442` s, peak `565,620,736` B, head
  `751b929`, `git_dirty: false`): the new ghost-board recall split read `row["class"]` off the
  fixed population, which carries only `locked`/`active` flags, so the run raised `KeyError`
  at report assembly and wrote no report (V-302). The split now reads `active_flags`; no
  feature, arm, gate, prediction or decision rule changes. The deciding run is r18.
- Result (EXP-067, r18). `passed`, exit `0`, `62.635` s, peak `564,977,664` B, head `07eca0b`,
  `git_dirty: false`; every gate reproduced (`28/28` feature hashes, logit difference
  `4.98282851424392e-07`, `309/16/0`, stage mean `0.329292`, fixed `32`/`24`, strict `7`/`25`,
  true `16`/`19`, heads `28`/`25`/`17`, `8`/`23`/`21`, `11`/`19`/`15`, and the `ink_only`
  `5`/`2`/`27`, `layer_only` `4`/`4`/`25`, `layer_and_ink` `3`/`3`/`26`, `board_both` `11`/`22`
  controls exactly). The corrected direction finds a ghost below `19` of the `35` anchored
  active cells (r16's mirrored profile found `0`), on `11` of the `28` boards; `with_paper_below`
  is `0`, because the committed `0.15` empty bound admits no grid-lined empty row, so `paper_gap`
  and `ink_offset` are near-degenerate at that bound. The primary `ghost` arm admits `1` cell
  (`-v1` `42`), reads fixed `3 -> 2` (false positive `1`, false negative `1`) with exact
  `26 -> 26`, delta `{-v1: -1}`, `no_regress: true`, `accepted: false`. This is the first
  mechanism in the line to move the fixed count without regressing a board, and it is the first
  that is neither accepted nor killed by its own numeric criterion: fixed `2 < 3`, no board
  rises, exact `26` does not fall below `26` (the report's `kill` field is the code's
  `not accepted`, not this criterion). The wall is `-v1` `52`, whose corrected below
  profile is stack (`under_ink 9.404787`, `paper_gap 0.0`, `faint_ratio 1.147568`) and which the
  head still calls `active`; neither disputed board draws a ghost at all (`20261030-v1` and
  `20261035-v2` replay with `ghost.status == "absent"`), so the ghost cue is absent exactly where
  the read needs it. The head's active recall is `0.857143` (`0.6` mirrored), but it is no higher
  on the ghost-bearing boards than on the others (`0.842105` over `19` cells versus `0.875` over
  `16`), so the gain is not attributable to the ghost. Best single-threshold accuracy on the
  `19` differing cells is `0.842105` (`shadow_gap`, `ink_offset`, `faint_ratio`), below the
  `0.894737` the mirrored profile reached; `paper_gap` still has zero range overlap and reaches
  only `0.789474`. Prediction misses: supply `19` against the registered `16`, paper `0` against
  `30`, and the read's `v1` (`1`) and `exact` (`26`) against `0` and `27`; `fixed_errors` `2`,
  v35 `1` and `no_regress: true` hit. The `ghost_ink` sensitivity (eight statistics plus the two
  committed ink readings) admits `2` and reads fixed `1` / exact `27` with `-v1` `0` and v35 `1`;
  it is not promoted here - it was registered as a sensitivity, it carries two ink features that
  the card cannot attribute, and its per-board regression block is not in this report - so the
  combined configuration needs its own card. r17 is the retained instrument failure (V-302).
  Narrative `docs/EXP067_GHOST_DIRECTION.md`.

## EXP-068 - the combined ghost-shadow and ink head as the primary arm

- Mechanism. EXP-067 read the eight column statistics toward the floor and refused them on `-v1`
  `52`, but its registered sensitivity - the eight statistics plus the strict and granted ink
  readings - admitted `2` and read fixed `1` with `-v1` `0`. A sensitivity is not promoted from a
  report, so this card re-registers that configuration as the primary arm with its own gate,
  prediction and acceptance. Nothing is added or retuned: the matrix is the eight column
  statistics concatenated with `strict_ink` and `granted_ink`, the head is the same linear
  3-class softmax with uniform weights and leave-one-ancestry-group-out folds, and the admission
  predicate is unchanged. The ghost-only arm is still computed and reported beside it.
- Information. The two patch readings say how far the cell's own patch sits from the board's paper
  at the strict and the granted frames; the column statistics say what is below it. EXP-064's
  ink-only rule reached fixed `2` with v35 paying `+1`; EXP-067's ghost-only arm reached fixed `2`
  with `-v1` still at `1`. The combination is the first configuration measured to reach both
  `-v1` `0` and v35 `1`, and this card exists to test whether that survives its own per-board
  block rather than a sensitivity summary.
- Generalization. Both terms are the same committed instruments applied to the same raster: the
  ink readings are EXP-064's `0.15`/`0.35` bounds on patch means, the column statistics are
  normalised by the board's own paper and scale, and the split remains leave-one-ancestry-group
  out. The ghost term is only available on the `11` of `28` boards that draw a ghost, so the
  card reports the arm's recall split and does not claim the ghost is what carries the gain.
- Population: r3/r4 unchanged - `28` boards, `2,986` anchored fixed cells (`35` active, `28`
  ghost, `309` locked), `12` ancestry groups, training mix, so every number is a diagnostic
  (DIRECTION section 7).
- Admission: `1,200` MiB, `<= 900` s, `--work-items 28`, `--threads 1`, one replay through
  `scripts/run_bounded.py`; no checkpoint, corpus, image or model run. The r11 ink control
  (`5` / `2` / `27`), the r14 layer arms (`4` / `4` / `25`, `3` / `3` / `26`, `board_both` head
  `11` / `22`), the r4 fixed read (`3` / `26`) and the r18 ghost-only arm (admitted `1`, fixed
  `2`, exact `26`, `-v1` `1`) gate the combined arm before its verdict.
- Kill: falsify the combination unless fixed `< 2` - the ghost-only arm's read - and no board
  rises above r4 and exact stays `>= 26`; fixed `>= 2`, any board rising, or exact `< 26`
  retires it. **Accepted** only if fixed `<= 1`, `20261030-v1` at `0`, exact `>= 27`, no board
  regresses, head `<= 8` and joint `>= 21/28`.
- Cost: `<= 900` s wall, `1,200` MiB, `28` work items, one thread, one replay; two head fits of
  `12` folds each.
- Disk: `<= 8` MiB, one report JSON and one receipt; no weights, no snapshots.
- Prediction, registered before the run. The r18 sensitivity reproduces: admitted `2`, fixed
  `1` (one false positive, no false negative), exact `27`, `-v1` `0`, `-v0` `0`, `-v2` `0`,
  v35 `1`, `no_regress: true`, **accepted**; active recall on the `35` anchored active cells
  `>= 0.77`; supply unchanged at `19` of `35` with a ghost below. Registered risk: the r18
  report carries only `-v1` and v35 for its sensitivity, so the two admitted cells may include
  one whose granted read is wrong on a board the summary did not show; if any board rises, or if
  fixed stays at `2`, the card is falsified and the combination stays a lead rather than a
  reading. A second risk is attribution: the gain may come entirely from the two ink readings,
  which this card can only measure as a difference between the combined and ghost-only arms.
- Separability. Both arms in full (locked errors, false positives/negatives, exact, per-class
  recall, per-board delta), the admitted cell list with both arms' classes, and the ghost supply
  with its per-board split.
- Receipts. `runs/regime-ghost-r19-job.json`, report `runs/regime-ghost-r19.json`; narrative
  `docs/EXP068_COMBINED_ARM.md`. r4, r11, r14 and r18 remain the baselines.
- Result (EXP-068, r19). `passed`, exit `0`, `68.375` s, peak `564,633,600` B, head `40d84a7`,
  `git_dirty: false`; every gate and control reproduced (`28/28` feature hashes, logit
  difference `4.98282851424392e-07`, `309/16/0`, stage mean `0.329292`, fixed `32`/`24`,
  strict `7`/`25`, true `16`/`19`, heads `28`/`25`/`17`, `8`/`23`/`21`, `11`/`19`/`15`,
  `ink_only` `5`/`2`/`27`, `layer_only` `4`/`4`/`25`, `layer_and_ink` `3`/`3`/`26`,
  `board_both` `11`/`22`). The combined arm admits `2` cells, both on `-v1` (`42` and `52`), and
  the fixed read becomes **`1`** error (`1` false positive, `0` false negatives) with exact
  `26 -> 27`, delta `{training-20261030-v1: -2}`, `no_regress: true`, `accepted: true`. Group:
  `-v0` `0`, `-v1` `0`, `-v2` `0`, v35 `1`. The prediction was exact (`fixed_errors` `1`, `v1`
  `0`, `v0` `0`, `v2` `0`, v35 `1`, exact `27`, `no_regress: true`, no misses). Controls:
  `ghost_only` (the combined head's class without the ink gate) admits `3` and reads `1` / `27`;
  `ghost_and_ink` admits `2` and reads `1` / `27`. Supply is unchanged (`19` of `35` with a
  ghost below, `11` of `28` boards; `with_paper_below` `0`), and the combined head's active
  recall is *lower* on ghost-bearing boards than on the others (`0.631579` over `19` cells
  versus `0.9375` over `16`), so the ghost term is not what carries the read: the two ink
  readings plus the stack-below signature are. The standing fixed locked-cell read is therefore
  `1/2,986 = 0.0335%` on the deciding population, against r4's `3/2,986 = 0.1005%` and the
  `0.0871%` requirement, with `27/28` exact boards; the head stays `8/2,986` and diagnostic.
  Narrative `docs/EXP068_COMBINED_ARM.md`.

## EXP-069 - the mirrored frame admission: the stage-filled, granted-background cell

- Mechanism. The accepted combined arm admits a cell only when its *stage* patch looks empty and
  its granted patch looks filled. The one remaining fixed error is the mirror case, and its
  numbers are in `runs/regime-ghost-r19.json` (`cells`, `training-20261035-v2` target `33`,
  column `3`, row `3`): at the granted frame the patch is flat paper (`mean rgb` `[10, 15, 24]`,
  `std` `[0, 0, 0]`, granted logit `-14.764869`), while at the stage frame the same cell's patch
  is filled (strict logit `9.232493`, `strict_pred 1`). The cause is that board's basis, not the
  cell: its stage origin is `[130.0, 473.0]` with `u = 16.75` against a true origin
  `[98.46875, 472.504909]` with `u = 16.53125`, an x offset of `+1.907372` cells, so the stage
  patch samples an occupied neighbour about two columns to the right. This card adds the mirrored
  admission: admit the granted-frame read iff the strict patch is filled (`ink >= 0.35`) and the
  granted patch is background (`ink <= 0.15`). That is EXP-064's two committed bounds with their
  roles swapped - no new constant, no head, no board id, no ghost state.
- Information. No new feature and no new parameter. What the rule gains is the ability to act on
  the frame disagreement in the false-positive direction, which the accepted predicate is
  structurally unable to see: its first clause requires the stage patch to be background, so a
  cell whose stage patch is genuinely filled can never be admitted however wrong the frame is.
- Generalization. The predicate is frame-relative, not board-relative: it fires only where the two
  frames disagree about occupancy, and it does not name the 23 px group, the board or its offset.
  The failure it repairs is a registration alias, which any board whose basis is off by more than
  one cell can produce. Measured on one board here; the acceptance is diagnostic.
- Population: the r3/r4 population unchanged - `28` boards, `2,986` anchored fixed cells
  (`35` active, `28` ghost, `309` locked), `12` ancestry groups, training mix, so every number is
  a diagnostic (DIRECTION section 7). The arm's effect is concentrated on `20261035-v2`.
- Admission: `1,200` MiB, `<= 900` s, `--work-items 28`, `--threads 1`, one replay through
  `scripts/run_bounded.py`; no checkpoint, corpus, image or model run. The run gates the r11 ink
  control (`5`/`2`/`27`), the r14 layer arms (`4`/`4`/`25`, `3`/`3`/`26`, `board_both` `11`/`22`),
  the r4 fixed read (`3`/`26`), the EXP-068 combined read (`1`/`27`), the ghost-only arm
  (`admitted 1`, `2`/`26`), the ghost supply (`19` of `35`, `11` of `28` boards) and the
  ghost-bearing/ghost-free active-recall split.
- Kill: retire the mirrored admission unless the combined read reaches fixed `< 1` - that is,
  `0` - with no board rising above r19 and exact `>= 27`; a combined read at `1` or above, any
  board rising, or exact `< 27` falsifies it. **Accepted** only if fixed `0`, exact `28/28` and
  no board regresses.
- Cost: `<= 900` s wall, `1,200` MiB, `28` work items, one thread, one replay; two head fits of
  `12` folds each and three threshold applications.
- Disk: `<= 8` MiB, one report JSON and one receipt; no weights, no snapshots.
- Prediction, registered before the run. The mirrored predicate fires on exactly the three
  `-v35` cells where the stage read says locked and the granted read says empty (`33`, `170`,
  `190`), and on no others, because admission is restricted to cells where the two frames already
  disagree; `33` is admitted by the ink bounds and flips to empty, while `170` and `190` are
  already below the `1.5` tie threshold and are no-ops. Predicted: `mirror_admitted` `3`,
  combined fixed `1 -> 0`, exact `27 -> 28`, `no_regress: true`, **accepted**; mirror-alone (from
  the r4 baseline) `3 -> 2` with the same three cells. Registered risk: if `170` or `190` carries
  grant ink above `0.15` (the well's alpha border inside a 21 px patch), `mirror_admitted` falls
  to `2` or `1` and only the admitted count misses; if one of the three has a granted logit above
  the `1.5` threshold, the combined read stays at `1` and the arm is falsified on the criterion it
  was registered against.
- Separability. Every mirror cell with both ink readings, both logits and both predictions, the
  mirror-alone and combined reads with per-board delta against r4 and r19, the overlap with the
  ghost admission, and the ghost supply split.
- Receipts. `runs/regime-ghost-r20-job.json`, report `runs/regime-ghost-r20.json`; narrative
  `docs/EXP069_MIRROR_ADMISSION.md`. r4, r11, r14, r18 and r19 remain the baselines.
- Result (EXP-069, r20). `passed`, exit `0`, `54.983` s, peak `565,223,424` B, head `251985a`,
  `git_dirty: false`; every gate and control reproduced (`28/28` feature hashes, logit difference
  `4.98282851424392e-07`, `309/16/0`, stage mean `0.329292`, fixed `32`/`24`, strict `7`/`25`,
  true `16`/`19`, heads `28`/`25`/`17`, `8`/`23`/`21`, `11`/`19`/`15`, `ink_only` `5`/`2`/`27`,
  `layer_only` `4`/`4`/`25`, `layer_and_ink` `3`/`3`/`26`, `board_both` `11`/`22`, the EXP-068
  combined read `1`/`27`, the ghost-only arm `3` admitted / `1`/`27`, supply `19` of `35` on
  `11` of `28` boards, and the ghost split `0.631579` / `0.9375`). The mirrored predicate admits
  exactly `3` cells, all on `20261035-v2` (`33`, `170`, `190`), with `strict_ink`
  `20.195469` / `18.940218` / `18.948121` against `granted_ink 0.0` at all three, and no overlap
  with the ghost admission. Mirror-alone from the r4 baseline reads `3 -> 2` errors (`0` false
  positives, `2` false negatives - the `-v1` pair remains), exact `26 -> 27`, delta
  `{v35: -1}`, `no_regress: true`. Combined with the accepted ghost-and-ink admission it reads
  **fixed `1 -> 0`, exact `27 -> 28`, `0` false positives, `0` false negatives, delta
  `{v35: -1}`, `no_regress: true`, `accepted: true`**, and the registered prediction is exact
  with no misses (`mirror_admitted 3`, `fixed 0`, `exact 28`, `no_regress true`). The fixed
  locked-cell read is therefore `0/2,986` with `28/28` exact boards on the deciding population,
  with the granted frame used as a per-cell instrument; the stage frame alone is unchanged at
  `7` strict / `3` post-threshold errors, and the head is unchanged at `8`/`23`/`21`. Narrative
  `docs/EXP069_MIRROR_ADMISSION.md`.

## EXP-070 - the accepted ceiling stratified by the client's ghost axis

- Mechanism. No mechanism is added. The accepted read - EXP-068's combined ghost-plus-ink head and
  EXP-069's mirrored admission, both on the granted-frame per-cell instrument with EXP-064's
  committed ink bounds - is evaluated unchanged, and its fixed locked-cell errors, false
  positives, false negatives and exact boards are reported separately for the boards whose client
  draws a ghost and the boards whose client draws none. The stratum is the renderer's own state
  (`state.ghost.status == "observed"`), cross-checked against the anchored ghost cells, so no
  board id, appearance name or offset enters the rule.
- Information. None is added. The question is whether the aggregate zero hides where the work was
  done or whether a stratum is too thin to certify anything: a correct cell cannot offset an
  error in another stratum, but the five admitted cells could all sit in one stratum, and a
  stratum with few locked cells cannot support its zero. The card therefore reports per-stratum
  locked-cell counts and admissions beside the errors.
- Generalization. The stratum is a client-appearance axis (ghost style), not a board grouping:
  both strata span the training mix and both are measured from the same replay. No transfer
  claim is made; the ghost-style axis is the same one EXP-066/067 measured as supply.
- Population: the accepted population unchanged - `28` boards, `2,986` anchored fixed cells
  (`35` active, `28` ghost, `309` locked), `12` ancestry groups. r20 measured the split at `11`
  ghost-bearing and `17` ghost-free boards; the run recomputes it from the replayed state and
  refuses any other count.
- Admission: `1,200` MiB, `<= 900` s, `--work-items 28`, `--threads 1`, one replay through
  `scripts/run_bounded.py`; no checkpoint, corpus, image or model run. The run gates the r4 read
  (`3`/`26`), the EXP-068 combined read (`1`/`27`), the EXP-069 accepted read (`0`/`28`), the
  r11 ink control (`5`/`2`/`27`), the r14 layer arms (`4`/`4`/`25`, `3`/`3`/`26`, `board_both`
  `11`/`22`), the ghost-only arm (`3` admitted, `1`/`27`), the ghost supply (`19` of `35` on
  `11` of `28`) and the ghost-bearing/ghost-free recall split (`0.631579`/`0.9375`).
- Kill: falsify the stratum-uniform hypothesis if either stratum's fixed errors are not `0`, if
  either stratum's exact boards fall below its board count, if the aggregate leaves `0/2,986`
  with `28/28`, if the strata do not sum to the accepted read's errors/FP/FN/exact, or if any
  board's stratum disagrees with the ghost its client draws. A stratum with fewer than `3` boards
  or fewer than `20` locked cells is declared **underpowered**, not robust.
- Cost: `<= 900` s wall, `1,200` MiB, `28` work items, one thread, one replay; two head fits of
  `12` folds each and three threshold applications, exactly as r20.
- Disk: `<= 8` MiB, one report JSON and one receipt; no weights, no snapshots.
- Prediction, registered before the run. The accepted read is unchanged, so both strata are
  clean by arithmetic: ghost-bearing `11` boards, `0` errors (`0` FP / `0` FN), `11/11` exact,
  `0` admitted cells; ghost-free `17` boards, `0` errors (`0` FP / `0` FN), `17/17` exact, `5`
  admitted cells (`2` by the combined arm on `20261030-v1`, `3` by the mirrored arm on
  `20261035-v2`); aggregate `0/2,986`, `28/28`. The r4 baseline errors sit entirely in the
  ghost-free stratum (`3`: the `-v1` pair and the `-v35` cell), the ghost stratum starts and
  ends at `0`. Registered risk: the ghost stratum's cross-check fails if a ghost is drawn outside
  the anchored cells, in which case the receipt is a retained instrument failure and the check is
  corrected before a deciding run; the only prediction that can miss on the mechanism is the
  admitted split, which would relocate the work to one stratum and change what the line may
  attempt next.
- Separability. Per stratum: boards, anchored cells, locked and active cells, drawn anchored ghost
  cells, fixed errors with FP/FN, exact boards, r4 baseline errors, admissions by arm, and the
  certifying flag; the aggregate block is asserted against the accepted read before the strata
  are reported.
- Receipts. `runs/regime-ghost-r21-job.json`, report `runs/regime-ghost-r21.json`; narrative
  `docs/EXP070_GHOST_STRATUM.md`. r4, r11, r14, r18, r19 and r20 remain the baselines.
- Instrument amendment (before the deciding receipt). `runs/regime-ghost-r21-job.json` is a
  retained instrument failure (`failed`, exit `1`, `7.487` s, peak `341,753,856` B, head
  `bc9cf19`, `git_dirty: false`): the stratum block's local `errors` count shadowed the imported
  `errors()` helper from `stage_basis_audit`, which earlier blocks call in the same function
  scope, so the run raised `UnboundLocalError` and wrote no report (V-303). The count is now
  `stratum_errors`; no stratum definition, gate, prediction or read changes. The deciding run is
  r22.

### Result (r22)

`runs/regime-ghost-r22-job.json` `passed`, exit `0`, `55.684` s wall (`54.105` s in the report),
peak `565,825,536` B, head `9f06c41`, `git_dirty: false`, `28` items, one thread; report
`runs/regime-ghost-r22.json`. r21 is the retained instrument failure (V-303).

| stratum | boards | anchored cells | locked | active | anchored ghost cells | fixed errors | FP / FN | exact | r4 errors | admitted |
|---|---|---|---|---|---|---|---|---|---|---|
| ghost-bearing | `11` | `1,199` | `194` | `19` | `28` | `0` | `0` / `0` | `11/11` | `0` | `0` |
| ghost-free | `17` | `1,787` | `115` | `16` | `0` | `0` | `0` / `0` | `17/17` | `3` | `5` (`2` combined, `3` mirrored) |
| aggregate | `28` | `2,986` | `309` | `35` | `28` | `0` | `0` / `0` | `28/28` | `3` | `5` |

`accepted: true`, `kill: false`, `underpowered: []`, registered prediction with zero misses.
Both strata clear the registered power criterion (`11` boards / `194` locked and `17` boards /
`115` locked, against `>= 3` boards and `>= 20` locked cells), so neither is reported as
underpowered. The strata sum to the accepted block by construction and the run refuses if they do
not; a board whose stratum disagrees with the ghost its client draws also refuses the run.

All prior gates reproduce unchanged: `r4` `3`/`26` (`1` FP / `2` FN), EXP-068 combined `1`/`27`
with `2` admitted, EXP-069 combined `0`/`28` with the mirror admitting `3`, `ink_only`
`5`/`2`/`27`, `layer_only` `4`/`4`/`25`, `layer_and_ink` `3`/`3`/`26`, `board_both` `11`/`22`,
`ghost_only` `3`/`1`/`27`, supply `19` of `35` on `11` of `28` boards, split
`0.631579`/`0.9375`, `28/28` feature hashes, logit difference `4.98e-07`, `309`/`16`/`0`,
stage mean `0.329292`. The report is block-identical to r20 apart from the new `stratum` key, the
audit script's provenance hash and the two extended text fields.

The finding is not only that both strata are clean but where the work sits: all `5` admitted
cells and all `3` r4 errors are on ghost-free boards, and the ghost-bearing stratum is exact
before and after the admitting arms (`0` errors at r4, `0` after, `0` admissions). The ceiling
is therefore not carried by the ghost channel, and no ghost-bearing board needed the new heads or
was harmed by them.

## EXP-071 - a dense origin generator, and the admitted read on a recovered frame

- Mechanism. A per-board candidate generator, not a new score. For each board the committed
  detector's own box (frame, `u`, `v`) is translated over a declared origin grid - coarse
  `dx in {-2.0..+2.0}` and `dy in {-6.0..+6.0}` cells at `0.5`-cell steps, then fine
  `+-0.4` cells at `0.1`-cell steps around the coarse argmax - and every candidate is scored by
  the **unchanged** committed objective `box_search.score_box` (wall support, grid alignment, cell
  uniformity, stack containment; no term, weight or constant is added). Selection is the argmax,
  ties broken to the smaller `|dx|+|dy|` then smaller `dx`, then smaller `dy`. The selected frame
  becomes the board's recovered lattice, and the accepted read is then scored twice: as it stands,
  and with the recovered frame taking the granted frame's role for admitted cells. A wrong-
  convention control repeats the coarse sweep with `u` and `v` swapped, as EXP-031's control did
  for the stage read. The search bounds are prior-record arithmetic: EXP-060 measured the two
  offsets this population carries at `(+0.937068, +4.885190)` and `(+1.907372, -0.029976)` cells.
- Information. None is added: the raster, the committed detector's box and the committed
  objective only. No label, board id, client id, granted coordinate or previous receipt enters the
  selection, and no model is fitted or run.
- Generalization. The granted frame is an instrument: a read that consumes it cannot ship to real
  captures, which never carry one. This card measures how much of that frame a raster-only
  generator recovers, on the training mix only. It is a teacher/instrument result under DIRECTION
  section 3, not a release or held-out claim.
- Population: the accepted population unchanged - `28` boards, `2,986` anchored fixed cells
  (`309` locked, `35` active, `28` ghost) and the EXP-070 strata (`11` ghost-bearing, `17`
  ghost-free). The sweep is per board and uses no population statistic.
- Admission: `1,200` MiB, `<= 900` s, `--work-items 28`, `--threads 1`, one replay through
  `scripts/run_bounded.py`; no training, no checkpoint, no corpus change. The run gates the r4
  read (`3`/`26`), the EXP-068 combined read (`1`/`27`), the EXP-069 accepted read (`0`/`28`),
  the EXP-070 stratum split (`11` boards / `194` locked / `0` errors and `17` / `115` / `0`), the
  r11 ink control (`5`/`2`/`27`), the r14 layer arms (`4`/`4`/`25`, `3`/`3`/`26`, `board_both`
  `11`/`22`), the ghost-only arm (`3`/`1`/`27`), the ghost supply (`19` of `35` on `11` of `28`)
  and the recall split (`0.631579`/`0.9375`).
- Kill: refused if (a) the recovered mean cell displacement is not below `0.15` (stage `0.329292`),
  or either `20261030-v1` or `20261035-v2` is recovered worse than `0.50` cells, or any board's
  displacement worsens by more than `0.25` cells; (b) the wrong-convention control does not read
  at least `0.50` mean displacement, since then the recovery is a convention artefact; (c) the
  admitted read with the recovered frame in the granted role leaves `0` errors / `28/28`, i.e., it
  changes any admitted cell's decision; or (d) any prior gate above does not reproduce.
- Cheapest instrument. The sweep itself, on the committed raster, at the committed detector's own
  box: `306` candidates a board (`225` coarse, `81` fine) plus `225` for the control, `~20` ms a
  score.
- Cost: `<= 900` s wall, `1,200` MiB, `28` work items, one thread, `~8.6k` objective evaluations
  plus `~6.3k` for the control, one extra feature pass and fold application for `2,986` cells.
- Disk: `<= 8` MiB, one report and one receipt; no weights, no snapshots.
- Prediction, registered before the run. EXP-060 measured that the true frame *outscores* the
  emitted candidate on both residual boards (`1.375646` vs `1.297856` on `-v1`, `1.393477` vs
  `1.388407` on `-v35`), so a generator that emits it should select it: mean displacement
  `0.329292 -> <= 0.15` (predicted `0.14`); `-v35` recovered within `0.25` cells and `-v1` within
  `0.50` (its detected pitch `17.8` against `17.42` leaves a scale term a translation cannot
  remove); no board worsening by more than `0.25`; swapped-convention control `>= 0.50` mean.
  Read side: with the recovered frame in the granted role, `0` errors / `28/28` exact, because the
  five admitted cells sit on the two boards the sweep should recover and their granted logits are
  steep (`9.232493` stage against `-14.764869` granted on `-v35` cell `33`). Secondary and
  deliberately non-flattering: the *bare* read at the recovered frame will be worse than the
  strict read's `7` and nearer the true frame's `16`, because the bare head at the granted lattice
  is already `16` false positives - measured in r22, `fixed_true` `16`/`19` against `fixed_strict`
  `7`/`25`. A better lattice alone therefore does not improve the bare read; what it can do is let
  the admitted instrument stand without the granted frame.
- Separability. Per board: stage offset, recovered offset, stage displacement, recovered
  displacement, the base score (which must reproduce the detector's own recorded score at offset
  `0` - an instrument check), the coarse and fine winning scores, and the per-board admitted read
  before and after. Per stratum: mean stage displacement, mean recovered displacement, and fixed
  errors under the recovered frame.
- Receipts. `runs/regime-ghost-r23-job.json`, report `runs/regime-ghost-r23.json`; narrative
  `docs/EXP071_RECOVERED_FRAME.md`.
- Why this card and not the capacity ladder. The record's fallback is EXP-053, and it is taken only
  if the registration object is blocked. It is not: EXP-060 killed the *emitted candidate set* and
  named the generator's origin coverage as the untested assumption, with the scoring rule already
  preferring the true frame where it is generated. EXP-029/EXP-045 refused the learned
  canonicalizer, EXP-037 the per-client constant, EXP-038 the cross-board regression and EXP-039
  the reader-confidence selection; none of them emitted candidates and scored them with the
  detector's own objective. This card is that missing arm; the capacity ladder remains next if it
  is refused.
- Instrument amendment (before the deciding receipt). Two receipts are retained as failed attempts:
  `runs/regime-ghost-r23-job.json` (`failed`, exit `1`, `20.757` s, peak `568,803,328` B, head
  `aafcf15`, `git_dirty: true`) and `runs/regime-ghost-r24-job.json` (`failed`, exit `1`,
  `20.967` s, peak `568,483,840` B), both with `TypeError: list indices must be integers or
  slices, not str` at the new block's granted-lattice lookup. The block read `targets`, which the
  ghost section rebinds from the granted-lattice dict to a four-board list, so the lookup indexed
  a list with a sample id (V-304). The granted lattice is read from `truth_lattices`, which the
  ghost section does not rebind. No sweep bound, score, tie rule, prediction or gate changes. The
  deciding run is r25.
- Instrument amendment, second (before the deciding receipt). `runs/regime-ghost-r25-job.json` is
  retained (`failed`, exit `1`, `21.021` s, peak `567,971,840` B, head `71233b6`, `git_dirty:
  false`): the sweep was based on the *fitted* anchor pitch (`anchor_lattice`'s `u`/`v`) rather
  than the detector's emitted box, so the block's own base-score gate refused it on
  `training-20261026-v2` - the gate did its job (V-305). The base box is now the emitted
  `boards[sample]` (frame, `origin`, `u`, `v`), whose score reproduces the detector's recorded
  score on all `28` boards (checked offline before this amendment). No bound, step, tie rule,
  prediction or acceptance term changes. The deciding run is r26.
- Instrument amendment, third (before the deciding receipt). Two more receipts are retained and
  neither is evidence: `runs/regime-ghost-r26-job.json` is an interrupted execution (the tool's
  `295` s wait cap killed the supervisor while the report was still being written; its receipt
  reads `running` with no report) and `runs/regime-ghost-r27-job.json` `failed` (exit `1`,
  `635.723` s, peak `568,934,400` B, head `5ec610c`, `git_dirty: false`) at report time with
  `TypeError: 'function' object is not subscriptable`: the block's nested `def sweep` shadowed the
  committed `sweep` artifact that the provenance block reads, after the whole measurement had
  already run (V-306). The helper is now `search_box`, and the third member of the
  scope-rebinding class triggers the standing instrument `tests/test_scope_contract.py`, which
  fails any nested `def` that shares a name with a value in the same function. No bound, step, tie
  rule, prediction, gate or acceptance term changes. The deciding run is r28, launched detached
  with a log under the same declared ceiling.

### Result (r28): refused

`runs/regime-ghost-r28-job.json` `passed`, exit `0`, `371.352` s wall, peak `569,733,120` B, head
`303a997`, `git_dirty: false`, `28` items, one thread; report `runs/regime-ghost-r28.json`.
r26 (interrupted), r27 (V-306), r23/r24 (V-304) and r25 (V-305) are retained; none is evidence.

| | stage | recovered | control (swapped basis) |
|---|---|---|---|
| mean cell displacement | `0.329292` | `1.911356` | `1.216648` |
| boards within `0.25` cells | `26` | `12` | - |
| `20261030-v1` | `5.085774` | `4.202139` | - |
| `20261035-v2` | `1.974197` | `2.231336` | - |

Five of the six registered checks fail: the mean is `1.911356` not below `0.15`, both residual
boards are far outside `0.50` (`v35` is *worse* than its stage frame), `15` boards worsened by
more than `0.25`, and the admitted read with the recovered frame in the granted role leaves `2`
errors / `27` exact (both false negatives on `-v1`). Only the control check passes, and it passes
in the wrong direction: the swapped-basis sweep's mean (`1.216648`) is *closer* to the granted
lattice than the own-basis sweep's (`1.911356`).

The registered prediction missed on six of seven terms (mean, `v35`, `v1`, read errors, read
exact, bare). The bare read at the recovered frame is `189` errors (`90` FP / `99` FN) against the
strict frame's `7` and the granted frame's `16` - the sweep's frames are not near the granted ones.

**The measured cause, and why the arm was refused rather than re-tuned.** The objective's maximum
is displaced from the granted basis, mostly vertically: mean `|dy|` is `1.704` cells against mean
`|dx|` `0.539`, and the winning move is worth `0.082501` objective points on average (`0.499739`
at most). The worst cases are boards whose stage frame was already right - `20261027-v1` sits at
`0.054625` cells and is moved to `5.234016`, `20261037-v1` at `0.083333` to `5.142038`, for score
gains of `0.0541` and `0.4997`. Only `3` of `28` winners sit on the coarse grid boundary, so this
is not a search-extent artefact: the argmax is interior and systematically displaced. The
inference the card drew from EXP-060 was invalid - "the true frame outscores the emitted
candidate" is a pairwise comparison, not an argmax statement, and on `-v35` the dense argmax lands
`2.231336` cells out while the true frame would have scored `1.393477` against the emitted
`1.388407`.

All prior gates reproduce unchanged: r4 `3`/`26`, EXP-068 `1`/`27` (`accepted`), EXP-069
`0`/`28` (`accepted`), the EXP-070 stratum split `11` boards / `194` locked / `0` errors and `17`
/ `115` / `0` (`accepted`), aggregate `0` / `28/28` / `2,986`, plus the r11/r14/ghost controls.
No bound, step, tie rule or gate is changed by this result; the arm is refused at its registered
criteria and the lattice line's raster-only criteria are closed (narrative
`docs/EXP071_RECOVERED_FRAME.md`).

## EXP-072 - the width ladder read at every retained checkpoint

- Mechanism. No new model and no training. The two EXP-044 fits (`runs/exp044-base-fit`, trunk
  `192`, the control; `runs/exp044-d240-fit`, trunk `240`, the lever; same seed, corpus and
  `1,024`-step budget) retained every checkpoint from step `128` to `1,024`, eight each. Each snapshot's
  `tensors.pt` is verified against its own manifest digest and its model tensor signature, loaded
  into the model its fit's checkpoint config declares, and read at the stage lattice on the same
  `15` held-out boards with the same declared path EXP-044 used (`reader_convention_read.score_case`,
  `reader_occupancy_read.pooled`). The read is `identity` F1 at the `0.0` crossing, the label-chosen
  best-threshold bound (reported, never the verdict), per-cell error, exact boards and per client.
- Information. None is added: committed weights, committed population, committed labels. The only
  new decisions are two declared selection rules.
- Generalization. This is a model-side capacity question on the held-out client split, not the
  deterministic read. It cannot change `0/2,986`, which is a granted-frame instrument, and it is
  not a release claim.
- Population: the same `15` held-out boards (`reader_trial_read.heldout_population`) across the
  three admitted development clients, `5` each, plus the `36`-case training mix only as the fits'
  own committed context. The deterministic fixed read is untouched.
- Admission: `4,096` MiB, `<= 2,400` s, `--work-items 18`, `--threads 1` (the fits' own declared thread
  count, so the final-step read reproduces EXP-044 exactly; this card makes no timing claim).
  Two bounded receipts, not one: r1 tried the gate instrument and the reads in a single job and
  the read phase died silently one second after the gate block, because `regime_ghost_audit`
  deletes every `tetris_vision*` module from `sys.modules` and rewrites `sys.path`. r2 runs
  `--gates-only` as one job and the `16` checkpoint reads (`8` per arm) as another, carrying the
  gate block across as `runs/exp072-gate-block.json` with the gate report's digest.
- Gates. (i) The ghost-audit report must equal r28's block for block except `elapsed_seconds` -
  which carries r4 `3`/`26`, EXP-068 `2`/`27`, EXP-069 `0`/`28`, both EXP-070 strata at `0` with
  the `11`/`194` and `17`/`115` split, and EXP-071 refused with `recovered_mean` `1.911356`.
  (ii) The final-step reads must reproduce EXP-044's published F1 - `0.631462` for `192` and
  `0.756720` for `240` - to `1e-6`. (iii) Every checkpoint must score all `15` boards and all
  three clients, with the client set unchanged across arms.
- Kill: the width lever is refused as a capacity point if its best-checkpoint F1 is below the
  replacement bar `0.862637` or below the control's best plus the `0.020` claim floor; it is
  reported as `unsettled-by-budget` only if `240` clears both at a checkpoint that is not the
  final step. Either way the card is refused unless the gates above hold, because a read whose
  instrument does not reproduce cannot decide anything.
- Cheapest instrument. The `16` committed-checkpoint reads; no fit, no search, no new data.
- Cost: `<= 2,400` s wall, `4,096` MiB, `18` work items, `1` declared thread, `16` model loads and
  `240` board reads (`16 x 15`), plus the gate instrument (`340`-`756` s measured across the
  attempts).
- Disk: `<= 8` MiB for one report, one gate block, one row ledger and the receipts; no weights
  written, no snapshots added.
- Prediction, registered before the run. EXP-053 measured that the final step is a regression for
  the lever (development accuracy peaks at step `512`, `0.823889`, and ends at `1024`, `0.707778`)
  while the control is flatter, so the ladder must be read off-peak. Predicted: the control's
  development peak is step `128` (committed `development.cell_accuracy` `0.798333`) and is
  undertrained, so its peak read is *below* its final (`<= 0.60`, point `0.55`); the lever's peak is
  step `512` and reads above its final (`0.75-0.82`, point `0.79`). Best-over-checkpoints: control
  `0.68-0.75` (point `0.72`) and lever `0.78-0.84` (point `0.81`), both at steps `512`-`768`, so
  the lever clears the `0.020` floor against the control (`+0.09`) but stays below `0.862637` and
  is **refused**; exact boards stay `0` for both, as EXP-044 and EXP-052 measured. Per client the
  lever is predicted positive in at least `2` of `3` clients at its best checkpoint.
- Separability. Per arm and checkpoint: step, model digest, dev accuracy from the run's own
  evaluation ledger, F1 at `0.0`, label-chosen bound, per-cell error, exact boards, per-client F1
  and per-board rows; the two selection rules are applied to those columns and nothing else.
- Receipts. Deciding pair `runs/exp072-gates-job-r7.json` and `runs/exp072-read-job-r7.json`,
  both `passed` at head `52ed74d` with `git_dirty: false`; report `runs/exp072-ladder.json`, gate report
  `runs/exp072-gates.json`, gate summary `runs/exp072-gate-block.json`, ledger
  `runs/exp072-ladder-rows.jsonl`; narrative `docs/EXP072_SNAPSHOT_LADDER.md`. Retained attempts:
  r1 `runs/exp072-ladder-job.json`, r2 `runs/exp072-gates-job.json`, r3
  `runs/exp072-read-job-r3.json`, r4 `runs/exp072-read-job-r4.json`, r5
  `runs/exp072-read-job-r5.json`, r6 `runs/exp072-gates-job-r6.json` and
  `runs/exp072-read-job-r6.json` (its read job recorded `git_dirty: true` because this card was
  edited while it started).
- Why this card now. The record's licensed object after EXP-071 is the converged-fit capacity
  ladder (DIRECTION addendum twenty-six). It is not blocked: both fits and every checkpoint are
  present and verified, so the ladder can be re-derived from committed artifacts without spending
  a fit. EXP-053 left it open by disqualifying the final steps as capacity points; this card is
  the re-derivation it asked for, and it is the last model-side object the record names.

- Failures retained. r1 (`runs/exp072-ladder-job.json`, `425` s, exit `1`):
  gate and reads in one job. The gate report was written and is identical to r28, then
  the read phase exited `1` with no diagnostic at all. Cause measured in the
  instrument: `regime_ghost_audit` removes every `tetris_vision*` module from
  `sys.modules` (line 199) and strips its frozen paths from `sys.path`, so the class
  identities the read path bound at import time are orphaned and the re-imported ones
  are different objects. Detection class: cross-instrument process state. Instrument:
  the phase split plus the digest-carrying gate block; closed by the r2 gate and read
  receipts both passing. The failed receipt and its log are kept as the record of r1.

- Correction retained. The gate line above first quoted EXP-068 as `1`/`27`; the r2
  gate job reproduced r28 exactly and refused on that quoted number, because the
  mirrored arm alone reads `2` errors and `27` exact boards (its admission was
  accepted on the pair of ink bounds, and EXP-069's combined read is the `0`/`28` one).
  The card now carries the measured counts; nothing else in the gate block moved.

- Result (gate r7, read r7 - the deciding pair, both at one clean head `52ed74d`; r3, r5 and r6
  are retained as earlier attempts that reproduce the same numbers). The gate job
  reproduced r28 block for block except its elapsed time:
  r4 `3`/`26`, EXP-068 accepted with its mirrored arm at `2`/`27`, EXP-069 combined `0`/`28`, both
  EXP-070 strata at `0` (`11` boards and `194` locked cells; `17` and `115`), aggregate
  `0`/`28`/`2,986`, and EXP-071 refused with `recovered_mean` `1.911356` against stage `0.329292`
  and control `1.216648`, its read at `2` errors and `28`/`28` features. Both final-step reads
  reproduce EXP-044 to the digit (`0.631462`, `0.756720`) and every checkpoint scores `15` boards,
  `3` clients and `3,000` cells.
- The ladder, read at every retained checkpoint (F1 at the `0.0` crossing; dev accuracy is the
  run's own committed `development.cell_accuracy`):

  | step | `192` dev | `192` F1 | `240` dev | `240` F1 |
  | --- | --- | --- | --- | --- |
  | 128 | 0.798333 | 0.621866 | 0.786111 | 0.492991 |
  | 256 | 0.737778 | 0.663170 | 0.766667 | 0.683138 |
  | 384 | 0.711111 | 0.588539 | 0.775556 | 0.637844 |
  | 512 | 0.797778 | 0.683855 | 0.823889 | 0.704341 |
  | 640 | 0.739444 | 0.644168 | 0.805000 | 0.742594 |
  | 768 | 0.782778 | 0.737637 | 0.823889 | 0.745530 |
  | 896 | 0.548333 | 0.467206 | 0.803889 | 0.744837 |
  | 1,024 | 0.731111 | 0.631462 | 0.707778 | 0.756720 |

- Verdict: **refused**. At its best checkpoint the control reads `0.737637` (step `768`) and the
  lever `0.756720` (step `1,024`), a paired `+0.019083` that is `0.000917` below the `0.020` floor
  and `0.105917` below the `0.862637` replacement bar. The lever is ahead in all three clients
  (`+0.018724`, `+0.026576`, `+0.011929`) and every checkpoint of both arms scores `0` exact
  boards, with best per-cell error `0.117667` (lever) against `0.127333` (control). The
  development-selected points are worse than each arm's best for both fits: `0.621866` against
  `0.737637` for the control, `0.704341` against `0.756720` for the lever.
- Prediction tally: `6` of `10` held (both development-peak steps, the control's best range, the
  refusal itself, zero exact boards, `3`/`3` clients positive). The misses are all magnitude
  errors in the lever's favour: the control peak read `0.621866` against `<= 0.60`, the lever's
  peak read `0.704341` against `0.75`-`0.82`, its best `0.756720` against `0.78`-`0.84`, and the
  best-vs-best delta `0.019083` against `>= 0.020`. The registered shape was right and the
  registered size was too generous by `0.001`-`0.05`.
- What this licenses. The width rung is refused at every point either fit reached: the highest F1
  any checkpoint of either arm produces on these `15` boards is `0.756720`, and the best-vs-best
  gap is below this programme's own `0.020` floor. EXP-044's `+0.125258` was a step-parity reading;
  once each arm is credited with its own best step the width lever is worth at most `0.019083`, so
  no further re-reading of these weights can re-open it. The development probe is also measured as
  a ranking instrument here: it picked steps whose held-out reads are `0.116` and `0.052` worse
  than each arm's best, so a `9`-scored-board dev accuracy near `0.80` does not order checkpoints.
- What this does not license. Not a wall on trunk width: one seed, this corpus, this head and this
  budget. It does not touch the certified `0/2,986` read, which is a granted-frame instrument, it
  is not a release or held-out claim, and it does not change what the read depends on. It does not
  license a third width, a seed re-roll or a longer schedule at `192`.
- Next object. The model-side ladder is now refused at the only points the record can price, and
  the read-side axes are closed. No lever on either side moves per-cell error toward the release
  gate (`0.026%`), whose binding term is per-cell label error, so the next card is either a
  per-cell-error object or the wall protocol with two independent mechanisms and a measured cause.

## EXP-073 - the per-cell-error object: checkpoint ensembling over committed weights

- Mechanism. One aggregation over weights that already exist. Each EXP-044 fit retained eight
  checkpoints, and EXP-072 measured that their held-out F1 swings by up to `0.27` across steps of
  one trajectory (`0.467206` to `0.737637` for the control, `0.492991` to `0.756720` for the
  lever) while the development probe does not order them. A swing that large at fixed weights and
  fixed data is variance, not signal. The arm is the mean logit over all eight checkpoints of an
  arm, cell by cell, read at the unchanged `0.0` crossing (mean logit `0` is mean probability
  `0.5`). No parameter is fitted, no threshold is chosen and no checkpoint is selected.
- Information. None is new: the same committed weights, the same `15` held-out boards, the same
  labels. The arm adds one declared decision (mean over all eight) and nothing else.
- Generalization. This is a held-out-split mechanism result and cannot be anything else: variance
  reduction over a single trajectory's checkpoints is measured on the deciding population, and the
  training-mix arm is a declared diagnostic in its own job. It cannot move the release gate, which
  needs `0.026%` per-cell error against the granted-lattice oracle's `0.898894` F1 (about `6.3%`),
  so its ceiling is stated before the run: **this card can at most approach the granted-lattice
  oracle and cannot reach the release gate**.
- Population: the same `15` held-out boards (`reader_trial_read.heldout_population`) across the
  three admitted development clients, `5` each, `3,000` known cells; the training mix (`36` cases)
  only in the diagnostic job, on the lever arm.
- Admission: `4,096` MiB; `--work-items 1` for the gate job and `18` for the read jobs;
  `--threads 1` (single-thread basis, so the single-checkpoint reads reproduce EXP-072 exactly);
  wall caps `900` s (gate), `1,200` s (held-out read), `2,400` s (training-mix diagnostic). Three
  bounded receipts, because V-307 shows the gate instrument cannot share a process with a read.
- Gates. (i) The ghost audit must equal `runs/regime-ghost-r28.json` block for block except
  `elapsed_seconds`: r4 `3`/`26`, EXP-068 accepted with the mirrored arm at `2`/`27`, EXP-069
  combined `0`/`28`, EXP-070 strata `11`/`194`/`0` and `17`/`115`/`0` with aggregate `0`/`28`/
  `2,986`, EXP-071 refused at `1.911356`. (ii) Each of the `16` single-checkpoint reads must
  reproduce EXP-072's committed row for that arm and step to `1e-6`, and the derived ladder
  decision must equal recorded `0.737637` at step `768` (control), `0.756720` at step `1,024`
  (lever), paired `+0.019083`, verdict `refused`. (iii) Every read must score `15` boards, `3`
  clients and `3,000` cells, and both arms' client sets must be identical.
- Kill: the ensemble is refused as a replacement if its F1 is below `0.862637`; it is accepted as
  a per-cell-error mechanism only if it beats the arm's own best single checkpoint by at least the
  `0.020` claim floor with at least `2` of `3` clients positive and at least `11` of `15` boards
  non-negative. Anything else is a retained negative with no re-tuning: no second aggregation
  rule, no checkpoint subset, no threshold search in this experiment.
- Cheapest instrument. The `16` committed-checkpoint reads the ladder already needed, one mean per
  cell. No fit, no search, no new data.
- Cost: `<= 4,500` s total across three jobs (`900` gate + `1,200` held-out read + `2,400`
  diagnostic), `4,096` MiB per job, `18` work items, `1` thread, `16` model loads on the deciding
  population plus `8` on the diagnostic.
- Disk: `<= 8` MiB: two reports, one gate block, a per-cell logit cache (`15 x 8 x 200` and
  `36 x 8 x 200` floats) and the receipts; no weights written, no snapshots added.
- Prediction, registered before the run. Variance across the eight checkpoints is large and mostly
  independent of the labels, so averaging eight should beat the best single checkpoint: **lever
  ensemble `0.80`-`0.84` (point `0.82`) against its best single `0.756720`**, control ensemble
  `0.78`-`0.82` (point `0.80`) against `0.737637`, so both arms clear the `0.020` floor against
  their own best single (`+0.06` on the lever), positive in `3` of `3` clients and non-negative on
  at least `11` of `15` boards; per-cell error `0.09`-`0.11` for the lever ensemble against
  `0.117667`; `0` exact boards (predict `0`, since `0.10` per-cell error makes a 200-cell exact
  board a `1e-9` event); and **both ensembles still below `0.862637`**, so the object is accepted
  as a mechanism and refused as a replacement. The diagnostic is predicted to show the same
  direction on the training mix, `0.03`-`0.06` above the lever's best single there.
- Separability. Per arm and checkpoint: F1, per-cell error, exact boards, per-client and per-board
  rows (the EXP-072 reproduction); per arm and ensemble: the same columns plus the delta against
  that arm's best single, the label-chosen bound of the ensemble (reported only) and its per-cell
  error. The two registered thresholds are applied to those columns and nothing else.
- Receipts. `runs/exp073-gates-job.json`, `runs/exp073-read-job.json`,
  `runs/exp073-train-job.json`; reports `runs/exp073-ensemble.json`,
  `runs/exp073-train-mix.json`; narrative `docs/EXP073_ENSEMBLE_READ.md`.
- Why this card now, and not the wall protocol. EXP-072 leaves two candidates: a per-cell-error
  object with its own ceiling, or the section 5 wall protocol. The wall protocol is not licensed
  yet, by its own first clause: a cheap decisive instrument has not been run, and checkpoint
  averaging is exactly that instrument, costing eight committed model loads and no fit. Declaring
  a wall before running it would violate section 5.4 (buy the measurement before the run) and
  section 5's converse (a direction with a feasibility argument is attacked first). The
  per-cell-error object is therefore taken, with the ceiling stated above so that a positive
  result cannot be mistaken for progress toward the release gate.

- Result (gate, read and diagnostic jobs, all `passed`, exit `0`, at head `4850308` with
  `git_dirty: false`). The gate job reproduced r28 block for block (`identical_to_r28: true`,
  `574.6` s): r4 `3`/`26`, EXP-068 accepted with the mirrored arm at `2`/`27`, EXP-069 combined
  `0`/`28`, EXP-070 strata `11`/`194`/`0` and `17`/`115`/`0` with aggregate `0`/`28`/`2,986`,
  EXP-071 refused at `1.911356`. The read job reproduced EXP-072 exactly: all `16` single-checkpoint
  rows matched to `1e-6` and the re-derived ladder decision equals the record (`0.737637` at step
  `768`, `0.756720` at step `1,024`, paired `+0.019083`, `refused`).
- The arm, mean logit over all eight checkpoints, read at the unchanged `0.0` crossing:

  | arm | best single | ensemble F1 | delta | per-cell error | exact |
  | --- | --- | --- | --- | --- | --- |
  | `192` | 0.737637 (step 768) | 0.703611 | -0.034026 | 0.158667 (was 0.127333) | 0 |
  | `240` | 0.756720 (step 1,024) | 0.766714 | +0.009994 | 0.109333 (was 0.117667) | 0 |

  Per client, lever ensemble against the lever's best single: `console_tv_v4` `0.707424` against
  `0.709402` (`-0.001978`), `mobile_dark_v4` `0.788671` against `0.783333` (`+0.005338`),
  `mobile_light_v4` `0.801636` against `0.775348` (`+0.026288`); the control's ensemble is worse in
  all three clients (`-0.027843`, `-0.031229`, `-0.042282`). The lever ensemble is non-negative on
  `8` of `15` boards, the control's on `1` of `15`.
- Verdict: **refused**, as a mechanism and as a replacement. The lever's `+0.009994` is
  `0.010006` under the `0.020` floor and it is non-negative on `8` of `15` boards, short of the
  required `11`; the control's ensemble is `0.034026` *below* its best single. Both ensembles are
  below `0.862637`, and the ensemble's label-chosen bound (`0.773273` for the lever) is *lower* than
  the best single's (`0.792880`), so this is not a threshold-placement artefact: averaging moves the
  operating point as well as the ranking.
- What the refusal measures. The `0.27` F1 swing across checkpoints of one trajectory is not
  zero-mean jitter that averaging can cancel. The members disagree systematically: the mean of the
  control's checkpoints sits `0.034` below its best member, and the lever's mean sits just under its
  final member. The fit is drifting between different estimators rather than sampling one function,
  so a cheap aggregation cannot raise per-cell error at this budget, and the trajectory's variance
  is signal about the fit's stability, not an ensemble opportunity.
- Prediction tally: `3` of `10` held (lever per-cell error `0.109333` against `0.09`-`0.11`, zero
  exact boards, both below `0.862637`). The seven misses are all size or sign of the ensemble gain:
  lever `0.766714` against `0.80`-`0.84`, control `0.703611` against `0.78`-`0.82`, neither clearing
  the floor, `2` of `3` clients, `8` of `15` boards, the "accepted as a mechanism" clause, and the
  diagnostic, which read `0.627201` against its best single `0.643544` (`-0.016343`) instead of the
  predicted `+0.03`-`0.06`.
- What this licenses. The cheap decisive instrument that DIRECTION section 5.4 requires before a
  wall has now been run for the per-cell-error object, and it is refused on both populations. The
  record's remaining per-cell-error mechanisms are exhausted: capacity heads (EXP-041/042/046),
  trunk width (EXP-044/072), lattice and canonicalization (EXP-029-039, EXP-071), structured
  decoding (EXP-035), coverage (EXP-036) and now checkpoint aggregation. It does not touch the
  certified `0/2,986` granted-frame read, it is not a release or held-out claim, and it changes
  nothing about the granted-frame dependency.
- Next object. The section 5 wall protocol is now the licensed card and no longer premature: a
  cheap instrument has been bought and run, two independent mechanisms (capacity and geometry) are
  measured, and the bound is arithmetic rather than narrative (the granted-lattice oracle's
  `0.898894` F1 is about `6.3%` per-cell error against a `0.026%` release gate). No re-tuning here:
  no second aggregation rule, no checkpoint subset and no threshold search on this read.

## EXP-074 - the wall receipt: the pointwise read-out ceiling at the granted lattice

- Mechanism. No new model and no training: a measurement over weights that already exist. Every
  read-out rule the record has tried - threshold, threshold shift, per-client constant, per-board
  refinement, structured decoding, coverage, width, capacity head, checkpoint aggregation - is a
  pointwise function of one checkpoint's per-cell logits (or of a selection among them). A ceiling
  for all of them exists and has never been measured: the set of cells that **every** committed
  checkpoint of the lever arm misclassifies when the target lattice is granted. No pointwise rule
  over these weights can classify those cells correctly, whatever threshold, shift, subset or
  aggregation it uses. The arm is that union, measured once.
- Information. None is added: the same eight committed checkpoints, the same `15` held-out boards,
  the same labels, the same read path, with the target lattice granted as an instrument ceiling
  (never as a product claim).
- Generalization. The ceiling is stated on the held-out client split and nowhere else. It is a
  bound on read-out rules at perfect geometry; it cannot be mistaken for an accuracy claim, and it
  says nothing about what a different corpus, head or budget could do.
- Population: the same `15` held-out boards (`reader_trial_read.heldout_population`) across the
  three admitted development clients, `5` each, `3,000` known cells.
- Admission: `4,096` MiB; `--work-items 1` for the gate job, `18` for the read job; `--threads 1`;
  wall caps `900` s (gate) and `1,200` s (read). Two bounded receipts, per V-307.
- Gates. (i) The ghost audit must equal `runs/regime-ghost-r28.json` block for block except
  `elapsed_seconds`: r4 `3`/`26`, EXP-068 accepted with the mirrored arm at `2`/`27`, EXP-069
  combined `0`/`28`, EXP-070 strata `11`/`194`/`0` and `17`/`115`/`0` with aggregate `0`/`28`/
  `2,986`, EXP-071 refused at `1.911356`. (ii) EXP-072's ladder: each of the eight stage-lattice
  rows in `runs/exp073-logits-240.npz` must equal `runs/exp072-ladder.json` for the lever arm to
  `1e-6`, and the ladder decision must still read `0.756720` at step `1,024` with `+0.019083`
  against the control's `0.737637`. (iii) EXP-073's ensemble: `runs/exp073-ensemble.json` must still
  read `0.703611` (control) and `0.766714` (lever, `+0.009994`) with both refusals recorded.
  (iv) The step-`1,024` granted-lattice read must reproduce EXP-045's committed `0.797222` to
  `1e-6` - the source-identity check for this instrument. (v) Every read scores `15` boards, `3`
  clients and `3,000` cells.
- Kill: the wall is **refused** (not declared) if the union error is at or below `0.000870657`,
  the exactness requirement (EXP-049's measured `95%` support crossing), or if the union
  implies an F1 at or above `0.862637`, because then some pointwise rule over these committed
  weights could reach the gate and the wall would be false. The wall is **accepted** otherwise, and
  in that case the number that must hold is stated as arithmetic: the union error divided by
  `0.000870657` is the factor by which every pointwise read-out rule is short.
- Cheapest instrument. One granted-lattice pass over the eight committed checkpoints (`8 x 15`
  board reads); the stage-lattice logits are already committed by EXP-073 and are reused by digest.
- Cost: `<= 2,100` s across two jobs (`900` gate + `1,200` read), `4,096` MiB, `18` work items,
  `1` thread, `8` model loads and `120` board reads.
- Disk: `<= 8` MiB: one report, one gate block, one logit cache (`8 x 15 x 200` floats) and the
  receipts; no weights written, no snapshots added.
- Prediction, registered before the run. The eight checkpoints disagree cell by cell, so their
  intersection of errors is much smaller than any single error rate but far above the requirement.
  Predicted: granted-lattice per-checkpoint F1 `0.74`-`0.80` (step `1,024` exactly `0.797222` by
  the source-identity gate), union per-cell error `1.0%`-`2.5%` (point `1.8%`, i.e. `30`-`75` cells
  of `3,000` wrong in every checkpoint), which is `11`-`29x` the `0.000870657` requirement (point
  `21x`); the union above the requirement on at least `14` of `15` boards and in `3` of `3`
  clients; the stage-lattice union (reused logits) `3%`-`6%`, larger than the granted one; and the
  implied `(1-e)^200` exact-board probability at the union error below `10%` (point `2.6%`). The
  wall is predicted **accepted**, with the pointwise factor at or above `11x`.
- Separability. Per checkpoint: granted F1, per-cell error, exact boards, per-client and per-board
  rows. Per union: the cell count, the per-cell error, its ratio to `0.000870657` and to
  `0.000244949`, the implied exact probability, and the same columns per board and per client.
  Nothing else enters the decision.
- Receipts. `runs/exp074-gates-job.json`, `runs/exp074-read-job.json`; report
  `runs/exp074-ceiling.json`, logits `runs/exp074-granted-logits.npz`; narrative
  `docs/EXP074_WALL_RECEIPT.md`.
- Why this card now. The section 5 protocol needs four things and the record now has all four:
  two independent mechanisms measured and refused (capacity: EXP-041/042/046/072; structure and
  geometry: EXP-029-039, EXP-054/055/071), a cheapest decisive instrument already run and refused
  (EXP-073), and a cause stated as a bound. What was missing is the bound itself in the currency
  that decides it: `0.000870657` per-cell error for a `95%` exact board under the support rule
  (EXP-049), against a best measured read of `0.54%`. This card measures the pointwise ceiling that
  makes the arithmetic binding for every rule the record has tried, which is exactly what section
  5.3 requires and what EXP-073 could not supply. Nothing here re-tunes a refused arm.

- Result (r1, `runs/exp074-gates-job.json` and `runs/exp074-read-job.json`, both `passed`, exit `0`,
  at head `c5a3fe8` with `git_dirty: false`). The measurement is valid and reproduced every gate: the
  ghost audit equals r28 block for block (`764.1` s), the eight stage-lattice rows reproduce
  EXP-072's lever ladder with no problem, EXP-073's ensemble still reads `0.703611` and `0.766714`
  (`+0.009994`), and the step-`1,024` granted read is exactly EXP-045's `0.797222`.
- What was measured. Granted-lattice per-checkpoint F1 across the eight lever checkpoints: `0.544843`
  (step `128`), `0.700558`, `0.652418`, `0.738386`, `0.775758`, `0.792982` (step `768`), `0.773623`,
  `0.797222` (step `1,024`). The cells **every** checkpoint misclassifies: `69` of `3,000`
  (`2.300%` per-cell error), `26.417x` EXP-049's `0.000870657` support requirement and `93.897x` its
  `0.000244949` identity requirement, above the requirement on `15` of `15` boards and in `3` of `3`
  clients, implying a `(1-e)^200` exact-board probability of `0.009526`. The stage-lattice union is
  `77` cells (`2.567%`). The union's oracle bound F1 is `0.943857`.
- **This card is failed, not decided.** Its second kill clause ("refused if the union implies an F1
  at or above `0.862637`, because then some pointwise rule could reach the gate") is invalid: the
  union bound is an oracle that is told which cells are in the union and corrected everywhere else,
  so no pointwise rule can attain it. The clause fired at `0.943857` and wrote `wall: refused`
  against a measurement that says the opposite. The measurement stands; the criterion is retracted
  as V-310, and the decision is re-issued as EXP-075, which is the card that decides the wall.
- Retained: `runs/exp074-gates-job.json`, `runs/exp074-read-job.json`, `runs/exp074-ceiling.json`,
  `runs/exp074-granted-logits.npz`. The knot this card unties is kept: the union is `26.417x` the
  requirement on every board and every client, which is the arithmetic the re-issued card decides on.

## EXP-075 - the wall receipt, re-issued: the pointwise ceiling decides exactness

- Mechanism. The decision EXP-074 could not make, with a rule that can only be falsified by the
  arm's own reachable set. The measurement is EXP-074's, retained and unchanged: the cells every
  committed lever checkpoint misclassifies at the granted lattice, re-derived from
  `runs/exp074-granted-logits.npz` and `runs/exp073-logits-240.npz` by digest. No model is loaded and
  nothing is re-read from disk weights, so the union cannot move between the two cards. The single
  change is the decision rule, which now uses only the union's per-cell error against EXP-049's
  requirement; the union's oracle bound F1 is reported and explicitly excluded from the decision by a
  `criterion_check` block (V-310).
- Information. None is added and none is re-measured: the same committed logits, the same `15`
  boards, the same labels. This card decides; it does not measure.
- Generalization. The wall is stated on the held-out client split for these committed weights, at
  perfect geometry, and for pointwise read-out rules. It is not an accuracy claim and not a release
  claim; constrained decoding is bounded separately by EXP-049's measured `3.55x` structure ceiling
  against the `6.2x` gap and EXP-055's `3.37x` validity prior.
- Population: the same `15` held-out boards (`reader_trial_read.heldout_population`), three admitted
  development clients, `5` each, `3,000` known cells, read from the committed logits.
- Admission: `4,096` MiB; `--work-items 1` for the gate job, `18` for the decide job; `--threads 1`;
  wall caps `900` s and `120` s. Two bounded receipts.
- Gates. (i) The ghost audit must equal `runs/regime-ghost-r28.json` block for block except
  `elapsed_seconds`. (ii) The granted-logit cache must carry `8 x 15 x 200` entries and its own
  digest, and the per-checkpoint granted F1 recomputed from it must equal EXP-074's committed rows and
  `0.797222` at step `1,024` to `1e-6`. (iii) EXP-072's ladder report and EXP-073's ensemble report
  must be unchanged by digest and by number (`0.737637`, `0.756720`, `+0.019083`, `0.703611`,
  `0.766714`, `+0.009994`). (iv) Every count is over `15` boards, `3` clients and `3,000` cells.
- Kill: the wall is **refused** if and only if the union error is at or below `0.000870657`, the
  threshold of EXP-049's measured `95%` support crossing, because then a pointwise read-out
  rule over these committed weights could in principle reach the exactness gate. It is **accepted**
  otherwise, and the factor by which every such rule is short is the union error divided by that
  requirement. The union's oracle bound F1 is never a reachability test, and the report asserts it.
- Cheapest instrument. Arithmetic on two committed logit caches; no model load, no board read.
- Cost: `<= 1,020` s across two jobs (`900` gate + `120` decide), `4,096` MiB, `18` work items,
  `1` thread, `0` model loads.
- Disk: `<= 2` MiB: one report, one gate block and the receipts; no weights, no snapshots, no new
  logits.
- Prediction, registered before the run. The wall is **accepted**: union `69` cells of `3,000`
  (`2.300%`), `26.417x` the support requirement and `93.897x` the identity requirement, above it on
  `15` of `15` boards and in `3` of `3` clients, implying `(1-e)^200 = 0.009526`; the stage-lattice
  union `77` cells (`2.567%`); the union's oracle bound `0.943857` reported and ignored. The factor
  the wall states is `26.4x`.
- Separability. Union cells and errors, per-cell error, both ratios, the implied exact probability,
  per-board and per-client rows, the per-checkpoint granted F1 list, and the `criterion_check` block;
  the decision reads only the union error against `0.000870657`.
- Receipts. `runs/exp075-gates-job.json`, `runs/exp075-read-job.json`; report `runs/exp075-wall.json`;
  narrative `docs/EXP075_WALL_RECEIPT.md`.
- Why this card now. EXP-074's measurement is valid and its criterion is retracted (V-310); the
  record's rule is that a re-run gets a new card naming the one it replaces, and this card does that
  with no new measurement, no re-tuning and no second read of the same weights.

- Result (r2, `runs/exp075-gates-job-r2.json` and `runs/exp075-read-job-r2.json`, both `passed`,
  exit `0`, at head `ea159f5` with `git_dirty: false`; gate `712.3` s, decide `0.7` s, `0` model
  loads). Verdict: **wall accepted**, at `26.417x` the requirement.
- What the deciding report verifies, in order. (i) The ghost audit equals
  `runs/regime-ghost-r28.json` block for block: r4 `3`/`26`, EXP-068 accepted with the mirrored arm
  at `2`/`27`, EXP-069 combined `0`/`28`, EXP-070 strata `11`/`194`/`0` and `17`/`115`/`0` with
  aggregate `0`/`28`/`2,986`, EXP-071 refused at `1.911356`. (ii) EXP-072's ladder: all eight lever
  rows recomputed from the committed stage logits match the report with no problem, and the decision
  still reads `0.737637` at step `768`, `0.756720` at step `1,024`, paired `+0.019083`, `refused`.
  (iii) EXP-073's ensemble: `0.703611` (control, `-0.034026`) and `0.766714` (lever, `+0.009994`),
  both refused as mechanism and replacement. (iv) EXP-074's measurement: every granted row
  recomputed from `runs/exp074-granted-logits.npz` matches, step `1,024` is exactly `0.797222`, and
  the whole union block compares equal to the retained report.
- The bound, in the gate's own currency. The cells every committed lever checkpoint misclassifies at
  the granted lattice: `69` of `3,000` (`2.300%`), above EXP-049's `0.000870657` support requirement
  on `15` of `15` boards and in `3` of `3` clients (`2.300%`, `2.500%`, `2.100%`), `26.417x` that
  requirement and `93.897x` its `0.000244949` identity requirement; the implied `(1-e)^200` exact
  board probability is `0.009526`. Per-board union errors: `2, 7, 5, 6, 3, 7, 7, 5, 4, 3, 3, 3, 1,
  5, 8` of `200`. The stage-lattice union is `77` cells (`2.567%`). The oracle bound F1 `0.943857`
  is reported and excluded by `criterion_check`, with the reason recorded (V-310).
- What this licenses. The release verdict can now be stated as a **measured wall** rather than as an
  unreached target: on this corpus, head, budget and population, no pointwise read-out rule over the
  eight committed checkpoints can reach the exactness gate even with perfect geometry, and it misses
  by `26.417x`; the constrained route is bounded separately at `3.37x` measured against the `6.2x`
  needed (EXP-055) and `3.55x` against the same gap (EXP-049). Together they close section 5's four
  clauses: two independent mechanisms, a measured cause, the bound as arithmetic, and the cheap
  instrument run first.
- What this does not license. Not a wall on reading in general: the bound is for pointwise read-out
  rules over these committed weights at this budget and population, and it is stated at a granted
  lattice that no product may use. It does not touch the certified `0/2,986` granted-frame read,
  which is a teacher and instrument and is unaffected; it is not a release or held-out accuracy
  claim; and it changes nothing about the granted-frame dependency. No new aggregation, selection,
  threshold, seed or schedule is licensed by it.
- Next object. With the wall stated, the record has no licensed read-side or model-side activation
  lever at this baseline: capacity, width, lattice, structure, coverage and aggregation are each
  refused, and the wall says why. The next card must therefore bring a **new information source or a
  new objective**, not another read-out of these weights - P3's unlabelled real captures (EXP-017
  scope: unsupervised adaptation and plausibility review only) or a card that changes what the model
  is trained to predict. Anything that reads these logs again is refused before a receipt exists.

## EXP-076 - not opened: neither licensed candidate admits in this workspace

- Why a card exists at all. EXP-075 closed the read side and licensed two candidates: P3's unlabelled
  captures, or a fit that changes what the model is trained to predict. The instruction attached to the
  choice was to take P3 only if the captures exist here and the card is runnable without inventing data,
  otherwise the other candidate, and to stop and document if neither is runnable. This card records the
  measurement that decides that question; it is registered so the refusal has the same shape as every
  other card, with its population, admission, kill, cost and disk filled in.
- Population: for P3, the `166` frames named by `data/real-pilot-drafts/manifest.jsonl` - of which `0`
  carry `permission.training: true`, `0` carry `permission.evaluation: true`, `166` are
  `review.status: draft`, `166` are `population: unclassified`, `0` carry an annotation, and whose
  pixels are not in this workspace at all (`image_root` is the neighbouring `tetrguide` tree). For the
  objective candidate, the usual `15` held-out boards, which is not the binding term.
- Admission: `0` of `2` licensed arms admit here. P3 fails `population` and `learning-path` - no
  admissible frame, no permitted scope, no reviewed provenance. The objective arm fails
  `learning-path` and `information`: every objective-defining flag the harness exposes already has a
  measured verdict (M4's placed target `0.762448` AUC against `0.822643`; M3's support anchor; EXP-046's
  head `0.667463` against `0.756720`; EXP-041 `0.639409`; EXP-042 `0.663170`; EXP-043 `+0.019968`;
  EXP-044 `0.756720`; the `legacy-m3` occupancy farm is frozen), and a genuinely new predicted
  quantity needs a head or tap in `src/tetris_vision/model.py`, which `60` of the `106` committed
  aggregates under `docs/evidence/` cite, so the rule demands a re-issue pass over those `60`
  artifacts before a card may read the new head. A loss-only change needs no re-issue (`0` of `106`
  cite `losses.py`) but re-parameterises the same prediction and would be null by construction.
- Kill: the card is refused before any receipt if fewer than `1` licensed arm admits with a numbered
  cause; the audit returns `0` admissible arms of `2`, so EXP-076 is refused at registration, with no
  run, no gate and no read.
- Cheapest instrument. The audit itself: `167` manifest lines and `106` evidence aggregates, read as
  files, in under a second; no model, no corpus render, no fit.
- Cost: `0` s of compute and `0` MiB beyond the two documents. The fit that would follow a re-issue is
  priced at `1,899.2` s (EXP-044's matched `240`/`1,024` receipt) plus a `660`-`765` s ghost gate, and
  is explicitly not spent here.
- Disk: `0` MiB of run artifacts; two markdown documents and no weights, snapshots or logits.
- Prediction, registered before the audit was written down. Both arms refuse, with these counts:
  `0` training-permitted frames, `0` evaluation-permitted frames, `166` drafts, `60` of `106` evidence
  aggregates citing the frozen model source. All four held.
- Receipts. None, by design: this card's decision is a property of committed files, not of a run. The
  evidence is `docs/EXP076_BLOCKED.md` and the two audit commands recorded there; `runs/` holds nothing
  for EXP-076 and no job was launched.
- What it does not do. It does not run a training arm, does not read the committed logs, does not
  reopen the wall, and does not touch the certified `0/2,986` granted-frame read or the granted-frame
  dependency. It is a refusal, not a negative result.

## EXP-077 - the column-context read-out at the committed baseline

- Why this card, and what it moves. M4's conclusion named the structural change the evidence points
  at: "the occupancy head needs cell-relative vertical context - a per-column stack profile, or a tap
  that sees the column below the cell". That mechanism exists in the tree as `--occupancy-column 1`:
  each cell's occupancy feature additionally sees the mean decoder cell feature strictly below and
  strictly above it in its own column plus the two span fractions, through a `2*dimension+2 ->
  dimension` projection that is zero-initialised, so step zero is exactly the published function. It
  was measured once, by M5, at `64` steps in the M3-era objective and read through an AUC/F1 sweep
  whose arm sat at `0.312087` F1: AUC rose `+0.017048`, F1 and precision fell, and the pass concluded
  the vertical structure was not the missing information. It has **never** been measured at the
  committed baseline the current bar is defined at - the `240`-wide, `1,024`-step, v4-native,
  stage-lattice read of EXP-044/EXP-045 - which is where `0.756720` and `0.862637` live. This card
  puts the same mechanism at that baseline and reads it with the same instrument. No code changes: the
  tap is a frozen, zero-initialised flag, so no digest moves and no evidence needs re-issuing.
- What is deliberately not built, and why. The arm as first described also named "supervised by a
  per-column stack profile". That half is not implemented, because the verdict does not need it and
  its only path is the one thing that would break the comparison: a profile target is a new loss term
  or head, the training entry point is a single `main()` with no injection seam, and `losses.joint_loss`
  is frozen and cited by committed evidence. A new loss path would either edit frozen sources or
  replace the training loop, and a different loop confounds the paired comparison with the `0.756720`
  control. The tap is the information path the profile would have supervised; if the tap does not pay
  at this baseline, the profile has nothing to organise, and if it does, the profile becomes its own
  card. Dropping the profile is a stated decision, not an omission.
- Population: the EXP-045 held-out population - `15` boards, `3` admitted development clients
  (`console_tv_v4`, `mobile_dark_v4`, `mobile_light_v4`), `3,000` known cells - read at the
  deterministic stage's lattice, which is the standing instrument.
- Admission: `4,096` MiB; profile job `400` s wall at `2` steps; fit `2,800` s wall at `1,024` steps,
  `--threads 1`, seed `20261026`; ghost gate `900` s; read `400` s. Four bounded receipts, one
  process each.
- Gates. (i) The corpus report must still read `corpus-valid`. (ii) The fit's declared identity must
  be `complete` at `1,024` steps with its checkpoint at the declared step. (iii) The ghost audit must
  equal `runs/regime-ghost-r28.json` block for block except `elapsed_seconds` - the r4 baseline,
  EXP-068, EXP-069, the EXP-070 stratum split, EXP-071's structural reproduction. (iv) The read's own
  `own`/`stage`/`oracle` conditions must all be present on `15` of `15` boards.
- Kill: the lever is refused if its stage-lattice F1 is below `0.862637`, the replacement bar, or if
  its paired delta against the control `0.756720` is below the `0.020` claim floor; it is accepted
  only if it reaches `0.862637`. There is no tuning after the read.
- Cheapest instrument. The tap already exists; the cheapest decisive arm is one fit at the matched
  recipe with the flag on, and the same read EXP-045 used.
- Amendment before any receipt. The first fit attempt was launched with a `2,800` s cap on EXP-044's
  measured `1,899` s for this recipe. The arm runs slower - the column projection adds a
  `2*dimension+2 -> dimension` read per cell - and the observed rate (`0.311`-`0.373` steps/s over
  steps `211`-`412`) projected `2,750`-`3,300` s, so the attempt was stopped at step `412` rather than
  let it die at its own wall, and the cap is raised to `3,600` s. No receipt exists from that attempt
  and it is not evidence; the declared cost below is corrected to the measured rate.
- Second amendment before any receipt. The `4,096` MiB reservation is refused at admission: the host's
  commit stood at `36.7` GB against a `40.79` GB stop threshold, so a `4` GiB reservation crosses it
  (`memory_pressure`, `os_commit_reservation`, exit `125`, no child launched). The arm declares
  `2,048` MiB instead, which is `1.8x` this recipe's measured peak (`1.12` GiB at EXP-044, `1.03` GiB
  at this arm's own profile run) and fits the host budget. Admission is a declaration of a ceiling,
  not a request for the peak, and the measured peak is what the receipts report. The first fit at
  `2,048` MiB was refused by the harness itself (`failed`, exit `1`, `6.2` s, peak `0.28` GiB): the
  admission join compares the fit's declared ceiling with the profile's, and the profile had been
  taken at `4,096`. A fresh `2`-step profile at `2,048` MiB is therefore taken first - the profile is
  the arm's declaration, so it must carry the same ceiling - and the fit follows it.
- Cost: `90` s profile + `~3,300` s fit at the measured rate + `~700` s gate + `~35` s read, one job
  at a time, each at `2,048` MiB.
- Disk: three snapshots at `--checkpoint-every 384` (V-279's cadence), ~`122` MiB each, `~366` MiB
  total plus logs, against `1.5` GiB per card and `2.34` GiB tree headroom.
- Prediction, registered before the profile job exists. The arm is **refused**: stage-lattice F1 in
  `0.746`-`0.776`, paired delta `-0.010` to `+0.010` (below the `0.020` floor either way), per-cell
  error unchanged within `1` point of the control's `9.7%`, and `0` exact boards. The reason is M5's
  measured shape: the column summary can say a column has material but not which row is filled, so at
  a `1,024`-step budget it should move recall more than precision and end below the floor.
- Separability. Stage/own/oracle F1, per-board rows, per-client means, per-cell error, exact-board
  count, and the paired delta against `0.756720`; the verdict reads only the stage-lattice F1 and the
  floor.
- Receipts. `runs/exp077-profile-job.json`, `runs/exp077-fit-job.json`, `runs/exp077-gates-job.json`,
  `runs/exp077-read-job.json`; report `runs/exp077-read.json`; narrative `docs/EXP077_COLUMN_READ.md`.
- Why this card now. It is the one structural change the record itself names, it costs no code and no
  provenance, and it is the last unmeasured arm at the baseline every bar in this programme is defined
  at. Whatever it returns, the column question is answered at the only budget that matters.

- Result (r5, one clean pass at head `c92f613` with `git_dirty: false`). Verdict: **refused**.
  Stage-lattice F1 `0.744620` against the control's reproduced `0.756720`: paired delta `-0.012100`
  (below the `0.020` floor), mean per-board delta `-0.019604`, `5` of `15` boards positive, `-0.118017`
  to the `0.862637` bar and `-0.123083` to the `0.867703` claim bar. The learned lattice degrades
  further (`0.571116` against `0.675567`, `-0.104451`) and the granted lattice does not rescue it
  (`0.793080` against `0.797222`, `-0.004142`; per-cell error `34.289%` against `33.718%`), so the
  loss is the read and not the placement. Per client at the stage lattice: `0.688131` / `0.759803` /
  `0.738856` against the control's `0.697592` / `0.761958` / `0.786051` - two clients down, the
  largest fall on `mobile_light_v4` (`-0.047195`), with the worst board `dev-6917-v0`
  (`0.764706` against `0.880000`, `-0.115294`) and the best `dev-6915-v2` (`+0.059431`). `0` exact
  boards in both arms.
- Receipts. `runs/exp077-profile-r3-job.json` (`passed`, `2` steps), `runs/exp077-fit-r5-job.json`
  (`passed`, exit `0`, `2,652.7` s, peak `1.14` GiB, `1,024` steps, checkpoint round-trip exact),
  `runs/exp077-gates-r4-job.json` (`passed`, ghost audit identical to `runs/regime-ghost-r28.json`,
  `0` problems), `runs/exp077-control-read-job.json` (`45.6` s) and `runs/exp077-read-job.json`
  (`45.7` s), both `passed` at the same head; report `runs/exp077-read.json`, aggregate
  `runs/exp077-result.json`, narrative `docs/EXP077_COLUMN_READ.md`.
- Gates, and the two that are trial properties. The ghost audit, corpus validity, label integrity,
  population identity, run completeness and the control reproduction (the control read returns
  exactly `0.756720`) are green. `source_identity` is red for the arm only because the EXP-045
  trial's reference constant *is* the control's own read - no other checkpoint can equal it - and
  the paired control read in this pass is what proves the instrument still reproduces; `stage_sane`
  is red in both reads because the stage's mean displacement on this population sits above the
  trial's sanity ceiling, which is a property of the trial and the population, not of the arm.
- Prediction check. Registered: refused, stage F1 in `0.746`-`0.776`, delta in `-0.010`-`+0.010`,
  zero exact boards. Held: refused, zero exact boards. Missed: the F1 band (the arm landed `0.001380`
  below it) and the delta band (`-0.012100` against a `-0.010` bound). The miss is recorded rather
  than reframed: the arm is `0.0021` worse than the registered worst case, in the direction M5's
  mechanism argument predicts, but outside the band this card set.
- Attempts retained, not counted as evidence. `runs/exp077-fit` (killed at step `412` when the
  measured rate projected past the declared `2,800` s; no receipt), `runs/exp077-fit-r2` and
  `runs/exp077-fit-r3` (the second was refused by the harness admission join at `6.2` s because its
  `2,048` MiB ceiling did not match the profile's `4,096`; the third never started), and the
  `memory_pressure` refusals at `4,096` and `2,048` MiB recorded in the card's amendments. The clean
  r5 chain is the one that decides.

## EXP-078 - the local-evidence read path: does a per-cell raster patch beside the latent clear the head's own ceiling?

*Entered 2026-11-27 before any EXP-078 receipt exists. One card, one arm, one control read; no corpus,
population, digest or threshold change.*

- Hypothesis: **the occupancy decision's limit is what it is allowed to see, not the context it is
given.** The published head reads a pooled `240`-dimensional decoder latent. The same pixels support
`0.974763` F1 at `0.54%` per-cell error from thirty deterministic colour statistics at the true
lattice (M48), the existing head's own label-chosen ceiling is `0.862637` (EXP-040), and the
`240`/`1,024` read is `0.756720` at the stage lattice and `0.797222` at the granted one (EXP-045).
If the missing quantity is the step *inside* a cell and at its edges, a raster patch read at the
cell's own resolution should raise the head's ceiling toward the pixel bound. If it does not, the
patch is another refused raster term and the read path is not this read's wall.
- Population: EXP-045's `15` held-out boards, unchanged - development groups `6912..6918` x `3`
views under the `10`-px admission rule. No training board is a read board; the v4 corpus gate and
its audit artifact are untouched.
- Admission: the committed `docs/corpus-v4b-audit.json` reports `corpus-valid`; a `2`-step profile
through `scripts/run_bounded.py` at the declared `2,048` MiB ceiling; one arm and one control read,
no second arm, no seed change, no threshold change. The card is registered before the profile, the
fit and both reads.
- Mechanism: `--cell-evidence 1` samples a fixed `5x5` grid over the cell's interior (`+-0.45` cell
units, `75` values per cell) from the prepared raster at the stage's own predicted lattice, projects
it through a learned `75 -> 240 -> 240` map, and concatenates that embedding with the decoder latent
before the unchanged pointwise head, which widens to `Linear(480, 1)`. The published head's draw is
consumed first and the RNG restored, so every other tensor keeps the control's initialization. `0`
adds no tensor, parameter or draw and is exactly the published function.
- Information: the raster's in-cell structure at the cell's own placement - the quantity a pooled
embedding keeps only as an average. No label, population statistic, threshold, prevalence, neighbour
value or second cell enters it, and no sample moves: the grid is read at the lattice the decoder
already predicted.
- Generalization: every number is scored on the held-out client split at both lattice conditions;
the training mix is never a read population.
- Kill: **the arm must reach `0.862637` granted-lattice F1, the existing head's own label-chosen
ceiling, or the read path is refused.** The deciding number is the arm's granted-lattice ceiling
over the declared `41`-point sweep, which is like for like with `0.862637` because both are chosen
with the labels; the `0.0` crossing is reported beside it and is not the bar. Secondary and not
deciding: the stage-lattice `0.0` read against `0.756720`, the per-`200` wrong-cell count at both
lattices, and the distance to the `0.974763` pixel bound.
- Cheapest instrument: each read is `~46` s at the rate EXP-077 measured; the profile is `2` steps.
No new instrument is written beyond an aggregate that applies this card's rule.
- Cost: fit at `2,048` MiB, `2` work items, `1` thread, wall `5,400` s inside the runner's ceiling;
reads `46` s each; ghost audit `~20` s. Declared total `6,200` s. **Amendment before any receipt:**
the card declared `3,600` s by analogy with EXP-077's `2,652.7` s, and the `2`-step profile measured
`3.75` s per step after its first step (`68.6` s total for two steps including the initial probes) at
peak `1,055.4` MiB - `1,024` steps at that rate is about `3,840` s, which does not fit the declared
cap. The cap is raised to `5,400` s, `1.4x` the projected cost, before the fit is launched. This is
the same card-ordering lesson EXP-077 recorded: the cap is priced from the profile, not from the
previous arm.
- Disk: **`<= 1.5` GiB retained** - one fit directory at three snapshots, two read reports, the
profile snapshot and the receipts.
- Expected outcome, written before the run so the result can falsify it: **refused**, granted-lattice
ceiling in `0.780`-`0.860`, stage `0.0` read in `0.730`-`0.790`, zero exact boards. The declared
reason: the patch is read at the *predicted* lattice, whose measured `1.695`-cell stage displacement
corrupts the very in-cell structure the arm adds, so the granted condition is the only clean test of
the mechanism and the stage condition is expected to fall below the control. If the granted ceiling
also misses `0.862637`, the read path is not the binding term at this budget and the pixel bound is
reached by the statistics, not by the trunk.
- Invalidation: a read whose control does not reproduce `0.756720` (stage) and `0.797222` (granted)
exactly is void; a checkpoint whose config differs from the run's declared arguments is void; a fit
that stops short of `1,024` steps for any reason other than its wall is not evidence; a re-run gets a
new card and names this one.

### Result (2026-11-27) - `refused`, granted ceiling `0.709210` against the `0.862637` bar

- **The control reproduces the record exactly**: stage `0.756720` and granted `0.797222`, with the
  `source_identity` gate green; three snapshots, `1,024` steps, checkpoint round-trip exact.
- **The arm is worse at every lattice.** Stage `0.680823` (`-0.075897`), stage ceiling `0.689705`,
  granted `0.697706` (`-0.099516`), and the deciding number - the granted-lattice label-chosen
  ceiling - `0.709210`, which is `-0.153427` from `0.862637` and `-0.265553` from the `0.974763`
  pixel bound. Cells wrong per `200`: `29.87` granted against `19.47`, `37.80` at the checkpoint's
  own lattice against `32.40`.
- **Paired at the stage lattice**: mean `-0.076500`, `1` of `15` boards positive, worst
  `dev-6913-v0` `-0.197349`, best `dev-6916-v1` `+0.031281`; worse on all three clients
  (`0.633734` / `0.691897` / `0.690472` against `0.697592` / `0.761958` / `0.786051`).
- **Gates**: the standing block is `passed` with `0` problems; `control_reproduced` true;
  `source_identity` red by construction and `stage_sane` red as a trial property, in both reads.
- **The loss is not placement.** The arm's own predicted-lattice displacement improved
  (`2.714031` against `2.888360` cells), and the granted condition - where no registration error
  remains - still fell `0.099516`. Giving the head the cell's raw patch made the decision worse.
- **Prediction check**: registered refused, ceiling `0.780`-`0.860`, stage read `0.730`-`0.790`,
  zero exact boards. Held: refused, zero exact boards. Missed: both bands - the ceiling by
  `0.070790`, the stage read by `0.049177`. The card expected a redundant-but-harmless patch and
  measured a harmful one; the miss is recorded, not reframed.
- **Retained, not evidence**: `runs/exp078-profile` (its receipt pairs with a launch that failed on a
  forward-slash child path, V-030), `runs/exp078-profile-r2` (refused by the runner's exclusive
  receipt open), `runs/exp078-profile-r3` (`git_dirty: true`, aggregate uncommitted),
  `runs/exp078-fit` (refused by the admission join at `4.2` s), and `runs/exp078-gates-job.json`
  (killed with its supervisor at the tool's `295` s synchronous ceiling; receipt stuck at `running`).
  The clean chain is `profile-r4` -> `fit-r2` -> `gates-r2` -> the two reads.
- **What it licenses**: nothing on the read side. It closes the "give the head more input" family at
  this baseline and leaves the pixel bound unreached by raw evidence; it does not license a claim
  that the bound is unreachable in general. For unsupervised adaptation the implication is one line:
  not worth building now, because the deficit survives the granted lattice and adaptation can only
  move confidence and the operating point.
- **Documents**: `docs/EXP078_CELL_EVIDENCE.md`, `docs/DIRECTION.md` addendum thirty-three, the
  continuation checkpoint, `runs/exp078-result.json`.

## EXP-079 - the trunk-frozen discriminator: was EXP-078's loss capacity, or is the patch redundant?

*Entered 2026-11-27 before any EXP-079 receipt exists. One arm, one control read; no new population,
corpus, seed, lattice or threshold.*

- Question: EXP-078's local-evidence read reached a granted-lattice ceiling of `0.709210` against the
  `0.862637` bar, with the control at `0.837174`, at the same `1,024` steps that had to train the trunk
  and the head together. Was the head under-trained - capacity or optimisation - or does the `5x5`
  patch carry nothing the trunk does not already carry through the detail tap?
- Hypothesis: hold the trunk fixed at EXP-078's own trained checkpoint and give the head-side
  parameters the whole budget. If the loss was capacity, the same trunk plus an undivided head must
  recover; if the patch is redundant, no amount of head capacity recovers it.
- Population: EXP-045's `15` held-out boards, unchanged - development groups `6912..6918` x `3` views
  under the `10`-px admission rule. No training board is a read board.
- Admission: the committed `docs/corpus-v4b-audit.json` reports `corpus-valid`; a `2`-step profile at
  the declared `2,048` MiB ceiling; one arm and one control read. The trunk is `runs/exp078-fit-r2` -
  the same trunk the joint arm trained - loaded and frozen; the head-side parameters (`cell_evidence.*`,
  `occupancy.*`) are restored to the model's own seeded initialization before the first step, so the
  head learns from scratch and the trunk never moves. Same seed `20261026`, learning rate `.001`,
  `1,024` steps, corpus `v4m`, native capture at `512`, trunk `240`, and both lattice conditions.
- Mechanism: `--freeze-trunk 1`, refused without `--cell-evidence 1` and without
  `--init-weights-from`, and refused beside `--freeze-backbone`. Every parameter outside the two
  head-side prefixes gets `requires_grad = False`; the optimizer is built from the trainable
  parameters only; the run refuses to publish if any frozen tensor moved or carries a gradient.
- Information: none. Same pixels, same `5x5` grid at the same lattice, same `75 -> 240 -> 240`
  projection and `480`-wide head. Only the set of movable parameters changes.
- Generalization: scored on the held-out client split at both lattice conditions; the training mix is
  never a read population.
- Decision rule, pre-registered and deciding on ONE number - the fit's granted-lattice label-chosen
  ceiling over the declared `41`-point sweep:
  - **`budget-binding`** if that ceiling is at or above `0.862637`, the bar the joint arm missed by
    `0.153427`;
  - **`overlap-explains`** if it is below `0.837174`, the control checkpoint's own granted ceiling,
    i.e. what the same pixels already give without the patch;
  - **`budget-partial`** if it lies in `[0.837174, 0.862637)`: capacity was a real constraint and not
    a sufficient one, and neither exclusive branch is selected.
  The same-trunk anchor is reported beside it - EXP-078's joint fit on this exact trunk reached
  `0.709210`, so the head-only delta against it is the direct capacity measurement - and `0.974763` is
  reported as the pixel bound and never decides.
- Kill: the branch rule above is the kill and it is numeric - `budget-binding` at or above `0.862637`,
  `overlap-explains` below `0.837174`, `budget-partial` between them. A red gate, a control read that
  does not reproduce `0.756720` / `0.797222`, or a frozen-trunk report naming one moved tensor voids
  the branch and is published as `void`, never as a branch. No retuning of the rule, the seed, the
  config or the architecture after the number exists; a re-run gets a new card and names this one.
- Cheapest instrument: each read is `~46` s at the rate EXP-078 measured; the profile is `2` steps.
  No new instrument beyond the aggregate that applies this rule.
- Cost: profile `~70` s, fit wall `5,400` s (`1.5x` EXP-078's measured `2,619.0` s for the same
  `1,024` steps), reads `46` s each, standing gate block `446` s, suite `375` s. Declared total
  `6,400` s.
- Disk: **`<= 1.5` GiB retained** - EXP-078's fit measured `465` MB at three snapshots, so one fit
  directory, one profile, two read reports and the receipts fit well inside it.
- Expected outcome, written before the run so the result can falsify it: **`overlap-explains`**,
  granted ceiling in `0.720`-`0.835`, stage `0.0` read in `0.700`-`0.760`, zero exact boards. The
  declared reason: the frozen trunk is EXP-078's, which spent `1,024` steps co-adapting to the patch,
  so this arm starts from the most favourable trunk the path has ever had; if a fresh head on that
  trunk still cannot reach what the no-patch trunk already gives, the patch supplies no information
  the trunk lacks rather than too little training.
- *Amended 2026-11-27, before any EXP-079 receipt exists:* the optimizer owns every parameter, as
  the run's snapshot contract requires it to sign each named tensor exactly once. The freeze is
  `requires_grad = False` on every non-head tensor, which is stricter in the way that matters: the run
  asserts it twice, at the start and again in its own record (`no gradient`, `no moved tensor`), and
  refuses to publish a checkpoint otherwise. The original wording, "the optimizer is built from the
  trainable parameters only", described an optimizer the snapshot refuses to sign; the freeze itself
  is unchanged.
- Confound, declared with the rule: the frozen trunk is the patch-trained trunk, not the control's,
  so `0.837174` is a cross-trunk comparison while the `0.709210` same-trunk delta is the direct one.
  Both are reported and the branch rule uses the pre-registered thresholds exactly as written.
- **Result (`runs/exp079-result.json`): `overlap-explains`.** The fit's granted-lattice label-chosen
  ceiling is `0.693038` - below the `0.837174` overlap floor, `0.169599` under the `0.862637` bar and
  `0.281725` under `0.974763`; the stage ceiling is `0.677914` against control `0.787687` and the joint
  arm's `0.689705`. Reads at `0.0`: stage `0.655738` (`-0.100982`), granted `0.670549` (`-0.126673`).
  Cells wrong per `200`: stage `28.00` and granted `26.40`, against control `23.53`/`19.47` and the
  joint arm's `32.07`/`29.87` - so the freed head repairs `3.07`/`3.47` per `200` and stays `6.93`
  behind the no-patch control. Same-trunk delta against the joint arm: **`-0.016172`**. Paired stage
  mean `-0.088381`, `3` of `15` positive, `0` exact boards both conditions. The freeze held (`264`
  frozen tensors, `0` moved, `0` gradients), the control reproduced `0.756720`/`0.797222` exactly, and
  the standing gate block is `passed` in `424.5` s with `0` problems. Prediction: the branch held,
  both bands missed low (`-0.026962` and `-0.044262`), zero exact boards held.
- **Reading:** capacity was not what bound EXP-078 - freeing it outright made the arm slightly worse
  than the joint fit - so the `5x5` patch carries nothing the trunk does not already carry through the
  detail tap, and the local-evidence read direction is **closed, not repriced**. Since the deficit
  survives with capacity freed, adaptation cannot reach it (it moves confidence and the operating
  point, not the information before the decision) and unsupervised adaptation is not worth building.
  Retained non-evidence, all named in `docs/EXP079_TRUNK_FROZEN.md`: `runs/exp079-profile` (job
  identity), `-r2` (snapshot signature), `runs/exp079-fit` and `-profile-r3` (declared work-item
  shape).

## EXP-083 - the pixel channel: is `0.54%` the ceiling, and how much frame error does it tolerate?

*Entered 2026-11-27 before any EXP-083 receipt exists. Read-only: no training of the reader, no
corpus, no label policy, no checkpoint. Three arms, three controls, one displacement sweep.*

- Question: the whole programme rests on one sentence - "the task is not information-limited",
  because thirty colour statistics reach `0.974763` F1 (`0.54%` per-cell error) at the true lattice
  (M48). Two things about that sentence have never been measured. (1) `0.54%` is the accuracy of
  thirty *crude* statistics on `28` training-mix boards; it is not an information-theoretic ceiling,
  and EXP-049 showed that at `0.0871%` the release gate becomes reachable under support decoding. So
  does more of the same raster carry less error than `0.54%`? (2) The frame the read needs is priced
  in the record by a single M48 point (`2.48` cells takes `0.974763` to `0.037152`) and a `0.25`-cell
  bar with no measured basis. How much lattice error does this channel actually tolerate, on the
  population the claims are made on?
- Hypothesis: per-cell error at a granted lattice is a property of the *statistic*, not of the
  pixels. A statistic that samples a `7x7` grid of the cell's own interior, the step across each of
  its four boundaries, its four neighbours and its pixel spread sees strictly more of the same raster
  than a `3x3` mean, so if the channel is richer than `0.54%` this arm finds it; and if the errors are
  boundary/anti-aliasing events rather than missing resolution, no amount of extra sampling moves
  them, which is the honest form of "ceiling".
- Population: **Fit**, the `v4b` *training* split, groups `0..63` x views `0/1/2` = `192` boards,
  every known cell, seed `20261026`. **Deciding, primary**: EXP-045's `15` held-out boards (the same
  population every committed read reports, so the numbers sit beside `0.856333` / `0.882667` /
  `0.885000`). **Deciding, extended**: a declared census of the `v4b` *development* split, the first
  `200` development groups x `3` views = `600` boards, `3` held-out clients, reported as its own block
  and never pooled with the primary. No training board is a read board; no read board selects a
  constant.
- Admission: `docs/corpus-v4b-audit.json` reports `corpus-valid`; a `2`-board profile under the
  declared ceiling; no source under `src/tetris_vision` changes, so no catalogue allowance moves.
  The read-out is fitted on the training split only, at the **granted** lattice, and applied
  unchanged to every held-out sampling - no parameter is fitted on a scanned board.
- Mechanism: three declared per-cell statistics over the same raster and lattice.
  **A30** is the committed instrument, `pixel_ceiling.cell_features` (3x3 interior sRGB means plus
  per-channel interior spread, `30` values), reproduced byte-for-byte so the record's own read is in
  the comparison rather than beside it. **A158** adds, per cell and in the cell's own `(a, b)` frame:
  a `7x7` grid of interior sRGB means at `+-0.45` cell (`147`), the grey step across each of the four
  cell boundaries (inner strip `0.75..1.00` against outer strip `1.00..1.25`, `4`), the grey mean of
  each of the four neighbouring cells (`4`), and a `9x9` pixel spread (`3`). **A158-N** is the same
  features through a declared `158 -> 64 -> 1` GELU network (`2,000` full-batch Adam steps, lr
  `1e-3`, seed `20261026`) so a linear read-out is not mistaken for the statistic's limit. Two
  estimators, one declared ridge (`1.0`, `40` IRLS iterations, standardisation clipped at `+-8`) -
  `pixel_ceiling.logistic_fit`'s own, unchanged.
- Information: A158 reads `128` more raster values per cell than A30 from the same patch; A158-N adds
  no information and only tests whether the added values are used linearly.
- Generalization: every score is on held-out clients; the fit population is the training split and
  the deciding population the development split, by construction. A30 is the record's own statistic,
  so an A158 gain is a gain against the instrument that defines the ceiling, not against a baseline
  chosen here.
- Decision rule, pre-registered on ONE number - the best arm's per-cell error at the granted lattice
  on the `15`-board primary population, `e*`:
  - **`gate-reachable`** if the support-decoded exact-board rate for that arm is `>= 0.95`;
  - **`channel-expands`** if `e* <= 0.00486` (`0.54%` less a declared `10%`) and the decode is below
    `0.95`: the pixels carry strictly more than the record credits, and the gap to the gate is now a
    measured number rather than the `6.2x` extrapolation;
  - **`ceiling-confirmed`** if `e* > 0.00486`: extra sampling of the same raster does not buy `10%`
    of the error, so `0.54%` is earned as this channel's limit rather than assumed.
  Reported beside the branches and never deciding: `A30`'s own error (the reproduction), the
  stage-lattice error of every arm (the frame cost), and the support-decode rate of every arm.
- Kill: three controls and three branches, all numeric (`3` controls, `2` thresholds). **`instrument-invalid`** and no branch published if (a) the
  within-group label-shuffled fit does not collapse to an error above `0.90` on the primary
  population, (b) any arm is more accurate at the stage lattice than at the granted one, or (c) the
  truth boards are not all supported under the decode invariant. No retuning of a statistic, ridge,
  seed, step count or population after a number exists; a re-run gets a new card and names this one.
- Frame sweep, declared before the run: on the `15`-board primary population and the winning arm,
  the lattice origin is displaced by `d` cells along `+u` and along `+v`, `d` in
  `{0, 0.25, 0.5, ..., 2.5}` (`11` displacements per axis, `d = 0` shared), and the read is reported
  at each. The declared quantity is `d_90` - the largest `d` at which the per-cell error stays within
  `10%` of its `d = 0` value - and `d_gate`, the largest `d` at which support decoding still holds the
  `0.95` exact rate. This is the approved EXP-016 curve (`OWNER_DECISIONS.md` section 3, D2 "yes"),
  run on the deciding population instead of the M3 training boards; the population difference is
  declared rather than papered over, and no bar is changed by it.
- Cheapest instrument: the features are deterministic and the fit is `192` boards; the whole
  instrument is one script and one bounded job. The cheap decisive test was the A30 reproduction, and
  it is inside the run rather than a separate card.
- Cost: profile `~60` s; fit `~90` s (`192` boards, three arms, plus the shuffle control); primary
  read `~60` s; the sweep `~60` s; the `600`-board census `~1,200` s. Declared envelope
  `--memory-mib 3072 --wall-seconds 5400 --work-items 615`, one thread, CPU.
- Disk: `<= 0.05` GiB retained - one report JSON per pass and no features and no weights (the
  features are procedural from seeds, so they are never stored).
- Expected outcome, written before the run so the result can falsify it: **`ceiling-confirmed`**, with
  `e*` in `0.0050`-`0.0065` for A158 and A158-N, `A30` within `0.0010` of it, the stage-lattice error
  `0.10`-`0.16`, and `0` exact boards for every arm. The declared reason: a `3x3` grid already resolves
  the interior of a `23`-px cell at `~5` px, the inks are flat, and the residual errors are boundary
  and anti-aliasing events rather than missing resolution - so the thirty statistics are near this
  channel's limit and the record's sentence is right for the wrong reason. The frame prediction,   in the same spirit: `d_90` between `0.25` and `0.50` cells, i.e. the deterministic stage's `1.695`
  cells on these clients is `3`-`7x` outside what the channel tolerates, which would make the frame
  the binding term by measurement rather than by assumption.
- *Scope note 1 (2026-11-27, before the declared pass). Two arithmetic corrections, no scientific
  change.* (a) **The shuffle clause as written is unattainable.** It asked a shuffled fit to err on
  more than `0.90` of cells, but an all-empty predictor errs on exactly the occupied cells, so a read
  that has lost the label-pixel association converges to `error = prevalence`, and on this population
  that is near `0.21`; `0.90` is above what chance can produce. The clause is corrected to its
  intended form before the declared pass: the control collapses when the shuffled fit's error is at
  least `prevalence - 0.05` (no better than the empty baseline) **and** the winning arm is at least
  `0.10` below the shuffled fit's error. (b) **The work-item cap under-counted the pass.** The sweep
  is `20` displaced readings x `15` boards and the shuffle control is `2` arms x `15` boards, so the
  declared work is `192` fit + `15` granted + `15` stage + `300` sweep + `30` shuffle + `600` census
  = `1,152`, not `615`; the envelope is `1,400`. No branch threshold, arm, population, statistic,
  estimator or seed changes. The `6`-board plumbing profile (`runs/exp083/smoke-r2.json`) is not a
  value under this card - it declares no population and fits six boards - and is retained only as a
  job identity.

## EXP-084 - the frame requirement, measured in the exactness gate's own currency

*Entered 2026-11-27 before any EXP-084 receipt exists. It opens because EXP-083's declared pass
measured two things at once: the pixel read is exact on `10` of `15` primary boards and on `301` of
`446` census boards at the **granted** frame, and it loses `9` of those `10` boards by a quarter of a
cell of displacement. That makes geometry the binding term, and a bar that has never been priced on
the population where the read is actually exact. One read, one interpolation, no new statistic.*
- Question: how close must the frame be before the pixel read passes the release bar, on the boards
  the read already gets right? The record's only frame number is a bar (`0.25` cells from EXP-001's
  card) and a single M48 point (`2.48` cells collapses the read); neither is the displacement at
  which `95%` of boards are exact, and neither was measured on held-out clients.
- Population: EXP-083's declared census, unchanged - the first `200` development groups x `3` views
  of `v4b`, boards with all `200` cells known (`446` boards, `89,200` cells, `3` held-out clients).
  No board trains the read; the read is EXP-083's `A158N` refit identically (same features, seed,
  `2,000` full-batch steps) and the refit is proved by reproducing EXP-083's census exact rate.
- Admission: EXP-083's receipt exists and is `scored`; this pass fits the same read once and reads
  the same boards. No corpus, label, threshold, arm or branch of EXP-083 changes.
- Mechanism: for each board the lattice **origin** is interpolated along the straight line from the
  deterministic stage's estimate to the truth in `8` steps (`t = 0, 1/8, ..., 1`), the basis (`u`,
  `v`) held at the stage's, and the read is re-evaluated at each step. The displacement of each step
  is measured in cell units against the truth origin. No statistic is refitted per step; only the
  sampling moves.
- Information: none. This prices geometry; it adds no per-cell evidence.
- Generalization: held-out clients only, the same three the census uses.
- Decision rule, pre-registered on one number - `d_95`, the displacement at which at least `95%` of
  the boards are exact, read off the displacement-ordered curve by linear interpolation between the
  last step below and the first step at or above the bar, per board, then taken as the `95th`
  percentile of those per-board crossings:
  - **`frame-requirement-measured`** if the `t = 1` step reproduces EXP-083's census exact rate on
    these boards exactly, and `d_95` is defined;
  - **`unreached`** if no step at or inside `2.5` cells clears `95%`; the best rate and its
    displacement are then the result and the gate is out of reach through geometry alone;
  - **`control-diverges`** if the reproduction fails, in which case nothing is published.
  Reported beside it and never deciding: the stage's own displacement distribution on these boards
  (mean, median, p95), the exact rate at `t = 0`, and the per-client breakdown.
- Kill: the reproduction gate above is the kill; a divergence publishes no `d_95`. No threshold, seed,
  population or opening state may be changed after the first number exists.
- Cheapest instrument: one fit and `8` readings per board; the fit is the only cost that is not
  linear in the population, and it is the same fit EXP-083 already paid for.
- Cost: fit `~600` s, reads `446 x 8` at `~0.05` s = `~180` s, stage `~90` s. Declared envelope
  `--memory-mib 3072 --wall-seconds 3600 --work-items 4000`, one thread, CPU.
- Disk: `<= 0.01` GiB - one JSON, no weights, no features.
- Expected outcome, written before the run: **`frame-requirement-measured`**, with `d_95` between
  `0.10` and `0.30` cells and a stage displacement whose median is `~1.0`-`2.0` cells, i.e. the
  deterministic stage is `5`-`15x` further out than the bar the read needs. The declared reason:
  EXP-083's sweep lost nine of ten exact boards by a quarter cell, so the curve turns between `0.0`
  and `0.25` and the interpolation lands inside that bracket.
- **Result (`runs/exp084/report-r1.json`): `control-diverges`, `status: void`.** The declared pass
  reproduced `98` of `446` exact boards at its endpoint against the reference card's `301`, because the
  card's interpolation moved the origin alone while its control required the endpoint to be the granted
  lattice. V-312 records the defect; no `d_95` from this pass is published, and the report is retained
  as a failed attempt. Superseded by EXP-085, which moves the whole basis.

## EXP-085 - the frame requirement, re-issued: the whole basis is interpolated

*Entered 2026-11-27 after EXP-084 returned `control-diverges` (V-312), before any EXP-085 receipt
exists. It replaces EXP-084 and changes exactly one thing: the interpolation's state.*

- Question: EXP-084's, unchanged - how close must the frame be before the pixel read passes the
  release bar, on the boards the read already reaches.
- Population: EXP-083's declared census, unchanged - the first `200` development groups x `3` views of
  `v4b` (`446` boards, `89,200` cells, `3` held-out clients). The read is EXP-083's `A158N`, refit
  identically (same features, seed, `2,000` full-batch steps).
- Admission: EXP-083's receipt is `scored`; EXP-084's is `void` and is replaced, not repaired.
- Mechanism: for each board the lattice is interpolated **in all three of its components** - origin,
  `u` and `v` - along the straight line from the deterministic stage's estimate to the truth, in `8`
  steps, and the read is re-evaluated at each. At `t = 1` the sampling **is** the granted lattice by
  construction, which is what makes the reproduction control meaningful. The displacement of a step is
  the mean over the `200` cell centres of their distance from the truth centres, in cell units.
- Information: none; it prices geometry.
- Generalization: held-out clients only.
- Decision rule, unchanged from EXP-084 and pre-registered on `d_95`: per board that is exact at
  `t = 1`, the largest displacement at which it is still exact; `d_95` is the `95th` percentile of
  those per-board reachable displacements. **`frame-requirement-measured`** if the `t = 1` step
  reproduces EXP-083's census exact rate on these boards exactly and `d_95` is defined;
  **`unreached`** if no step clears `95%` of the boards; **`control-diverges`** if the reproduction
  fails, in which case nothing is published.
- Kill: the reproduction gate, numeric (`301` of `446`, `1` number). No threshold, seed, population or
  opening state may change after the
  first number exists.
- Cheapest instrument: one fit and `8` readings per board, reusing EXP-083's functions unchanged.
- Cost: fit `~300` s, reads `446 x 8` at `~0.05` s, stage `~90` s. Declared envelope
  `--memory-mib 3072 --wall-seconds 3600 --work-items 4000`, one thread, CPU.
- Disk: `<= 0.01` GiB - one JSON.
- Expected outcome, written before the run: **`frame-requirement-measured`**, `t = 1` reproducing
  `301` of `446` exactly, `d_95` between `0.05` and `0.30` cells, and a stage displacement whose mean
  is `~1.0`-`1.7` cells but whose median is far below it - EXP-083's stage lattice read `2/15` on the
  deciding boards, and the census's own stage exact rate was `34` of `446` in the void pass's opening
  step. A wide spread between median and mean is expected and is itself the finding: the stage is exact
  on most boards and far out on a few.
- **Result (`runs/exp085/report-r1.json`): `unreached`, control reproduced.** `t = 1` reads `301` of
  `446` exactly, matching EXP-083. `d_95 = 0.064041` cells; the median reachable board is exact only at
  `t = 1`; no displacement reaches `95%` because the perfect frame reads `67.5%`. Report
  [EXP085_FRAME_REQUIREMENT.md](EXP085_FRAME_REQUIREMENT.md).

## EXP-086 - which half of the win was the win: the committed statistic through the same network

*Entered 2026-11-27 after EXP-083's declared pass, before any EXP-086 receipt exists. It exists because
EXP-083's winning arm changed two things at once and therefore cannot attribute its own result.*

- Question: EXP-083's `A158N` beat the committed instrument by `6.5x` in per-cell error and took the
  census exact rate from `34` of `446` to `301` of `446`. It changed the statistic (`30` values to `158`)
  **and** the read-out (linear to a `64`-unit network). Which half carries the gain? If the committed
  thirty statistics through the same network also read `301` of `446`, then the pixels were always
  enough, the `3x3`-statistic line failed because of its *linear read-out*, and the feature work in
  EXP-083 is not the contribution.
- Population: EXP-083's, unchanged - fit `192` training boards (`38,400` cells), score the `15` deciding
  boards and the `446`-board census, same seed.
- Admission: EXP-083's receipt is `scored`; the fit split, the census and the read application are the
  same code path. No new features, no new population.
- Mechanism: `A30N` - `pixel_ceiling.cell_features` (the committed `30`-value statistic) through the
  identical declared network (`30 -> 64 -> 1`, GELU, `2,000` full-batch Adam steps, lr `1e-3`, seed
  `20261026`). The only changed variable is the width of the input layer.
- Information: none added to `A30`; the network can express interactions between the `30` values that the
  logistic cannot.
- Generalization: held-out clients only.
- Decision rule, pre-registered on one number - `A30N`'s census exact rate:
  - **`readout-carries`** if it is at least `0.623` (`278` of `446`, within `5` points of `A158N`'s
    `301`): the committed statistic suffices and the linear read-out was the limit;
  - **`features-carry`** if it is below `278` while `A158N` reproduces `301`;
  - **`control-diverges`** if `A158N` does not reproduce `301` of `446` on this pass, in which case
    nothing is published.
  Reported beside it: `A30N`'s per-cell error, its exact rate on the `15` deciding boards, and the same
  three numbers for `A158N` in the same pass.
- Kill: the reproduction gate, numeric (`301` of `446`). No threshold, seed, arm or population may
  change after the first number.
- Cheapest instrument: one fit; the features are the committed function, already digested.
- Cost: fit `~120` s, census read `~120` s. Envelope `--memory-mib 3072 --wall-seconds 1800
  --work-items 700`, one thread, CPU.
- Disk: `<= 0.01` GiB - one JSON.
- Expected outcome, written before the run: **`features-carry`**, `A30N` between `120` and `230` of `446`.
  The declared reason: the `3x3` grid cannot see the step across a cell's boundary, and EXP-083 measured
  that a linear read of the richer statistic is *worse* than the committed one (`0.032276` against
  `0.024865`), so the richer values are not usable without the network - which cuts both ways, and leaves
  this genuinely open rather than settled by the earlier pass.

## EXP-087 - the union of the two statistics, and whether the read-out's width is now the limit

*Entered 2026-11-27 after EXP-086's declared pass (`readout-carries`), before any EXP-087 receipt
exists. EXP-086 says the two statistics invert per client, which is the fingerprint of complementary
information; this card asks the two questions that follow from it in one pass.*

- Question: (1) `A30N` wins `mobile_dark_v4` by `56` boards and `A158N` wins `console_tv_v4` by `44`, so
does a read over the **union** of the two statistics (`188` values) beat both? (2) `A30N`'s read-out is
`64` units fitted on `192` boards; EXP-086 took the committed statistic from `34` to `312` of `446` by
changing the estimator alone, so is the next term the read-out's **width** rather than its non-linearity?
- Population: EXP-083's and EXP-086's, unchanged - fit `192` training boards (`38,400` cells), score the
  `15` deciding boards and the `446`-board census, same seed, same granted lattice.
- Admission: EXP-086's receipt is `scored` and its two arms reproduce in this pass; no new features, no
  new population, no new pixels.
- Mechanism: four declared reads over the same raster and the same lattice. **`A30N`** and **`A158N`**
  exactly as declared in EXP-083/086 (`64` units, GELU, `2,000` full-batch Adam steps, lr `1e-3`, seed
  `20261026`) - these are the controls and must reproduce `312` and `301` of `446`. **`A188N`** is the
  concatenation `[A30 | A158]` through the same `64`-unit net. **`A30W`** is `A30` through a `256`-unit
  net with everything else identical.
- Information: `A188N` adds no new pixels - it is the union of two statistics already measured on this
  population, and its gain, if any, is the interaction between them. `A30W` adds no information at all;
  it adds parameters.
- Generalization: held-out clients only; the fit population is the training split and the deciding
  population the development split, by construction.
- Decision rule, pre-registered on the census exact count (denominator `446`) with both controls green:
  - **`union-expands`** if `A188N >= 332` (`max(312, 301) + 20`);
  - **`width-expands`** if `A188N < 332` and `A30W >= 332`;
  - **`readout-saturated`** if `A188N < 332` and `A30W < 332`: neither union nor width moves it by `20`
    boards, so the next increment is the statistic or the population, not the estimator;
  - **`control-diverges`** if `A30N != 312` or `A158N != 301`, in which case nothing is published.
  Reported beside them: every arm's per-cell error and per-client exact counts, because EXP-086 showed
  exactness and mean error disagree and the client split is where the information is.
- Kill: the two reproductions, numeric (`312` and `301` of `446`). No threshold, seed, arm, width or
  population may change after the first number.
- Cheapest instrument: one pass, four fits over the same `38,400` fit cells; the features are already
  procedural and the two control arms are already declared.
- Cost: four fits (`~250` s), one census read (`~150` s). Envelope `--memory-mib 3072
  --wall-seconds 1800 --work-items 900`, one thread, CPU.
- Disk: `<= 0.05` GiB - one JSON, no weights retained.
- Expected outcome, written before the run: **`union-expands`**, `A188N` at `355`-`385` of `446`,
  `A30W` at `315`-`325`. The declared reason: the per-client inversion is too clean to be noise and a
  `64`-unit net over `188` inputs is not obviously under-parameterised for `38,400` fit cells, so the
  union should win and the width should not. This card is where that belief is falsifiable.

- **Result (`runs/exp087/report-r1.json`): `width-expands`, both controls reproduced.** `A30W` (`256`
  units) reads `334` of `446` exactly at `0.003621` and `13` of `15` deciding boards at `0.001667`;
  `A188N` reads `273`, below both of its parts, so the union at the same width dilutes rather than adds.
  Report [EXP087_UNION_WIDTH.md](EXP087_UNION_WIDTH.md).

## EXP-088 - the capacity ladder: is the read saturating, or still capacity-limited?

*Entered 2026-11-27 after EXP-087's declared pass (`width-expands`), before any EXP-088 receipt exists.
One point on the width axis is not a curve, and the next card's choice depends on where the curve turns.*

- Question: the committed thirty statistics read `34` of `446` under logistic regression, `312` under a
  `64`-unit net and `334` under a `256`-unit net, with the deciding set's error falling `0.005` ->
  `0.001667` over the last step. Does the ladder keep paying at `512` and `1024` units on the same
  `38,400` fit cells, or has the read saturated at a width the fit population can support?
- Population: EXP-083/086/087's, unchanged - fit `192` training boards (`38,400` cells), score the `15`
  deciding boards and the `446`-board census, same seed, same granted lattice, same statistic (`A30`).
- Admission: EXP-087's receipt is `scored` and its two points reproduce in this pass as controls; no new
  features, no new population, no new pixels, no new losses.
- Mechanism: `A30` through `4` nets of width `64`, `256`, `512`, `1024` (`30 -> W -> 1`, GELU,
  `2,000` full-batch Adam steps, lr `1e-3`, seed `20261026`). The only varied quantity is `W`.
- Information: none added at any width; this is a parameter-count axis alone, and every width is fitted
  on the same `38,400` cells, so wider nets can only win by expressing more of what those thirty values
  already contain.
- Generalization: held-out clients only; the width is chosen by the declared rule, never by the census.
- Decision rule, pre-registered on the census exact count (`446`), with both controls green:
  - **`ladder-continues`** if `width 1024` is at least `20` boards above `width 512`;
  - **`capacity-saturates`** if that step is under `20` boards - the read is then limited by the fit
    population or the statistic, not by the estimator's width;
  - **`control-diverges`** if width `64` is not `312` or width `256` is not `334`, in which case nothing
    is published.
  Reported beside them: every width's per-cell error, F1 and per-client exact counts; the step from
  `256` to `512`; and the deciding-set exact count at each width.
- Kill: the two reproductions, numeric (`312` at width `64`, `334` at width `256` of `446`). No threshold,
  seed, width, step count or population may change after the first number.
- Cheapest instrument: one pass, four fits of the same features; the two control points are already
  declared and the features are procedural.
- Cost: four fits (`~400` s), one census read (`~150` s). Envelope `--memory-mib 3072
  --wall-seconds 2400 --work-items 900`, one thread, CPU.
- Disk: `<= 0.05` GiB - one JSON, no weights retained.
- Expected outcome, written before the run: **`capacity-saturates`**, width `512` at `336`-`348` and
  width `1024` at `338`-`356`. The declared reason: `38,400` fit cells is the same order as a
  `1024`-unit net's parameter count, and the remaining errors look like boundary and anti-aliasing
  events rather than unresolved interactions. Both of this pass's two predecessors were falsified in the
  direction of *more* capacity helping, so this expectation is written against that recent evidence
  rather than with it.

- **Result (`runs/exp088/report-r1.json`): `ladder-continues`, both controls reproduced.** Widths `64/256/512/1024`
  read `312`/`334`/`321`/`380` of `446` exactly at `0.004439`/`0.003621`/`0.004518`/`0.001984`, and the
  deciding boards `10`/`13`/`13`/`14` of `15` at `0.005`/`0.001667`/`0.001667`/`0.001333`. The `512`
  regression below `256` is the card's own warning realised: one point is not a curve, and one seed is
  not a result. Report [EXP088_CAPACITY.md](EXP088_CAPACITY.md).

## EXP-089 - three seeds at the ladder's top: is `380` of `446` a result or a draw?

*Entered 2026-11-27 after EXP-088's declared pass (`ladder-continues`), before any EXP-089 receipt
exists. It exists because the width axis is demonstrably noisy and this programme may not build on the
best draw from it.*

- Question: EXP-088's top point (`1024` units) reads `380` of `446` and `14` of `15` exactly, but width
  `512` read `321`, *below* `256`'s `334`, with nothing else changed. Is `380` reproducible across seeds,
  or is it a favourable draw on a noisy axis?
- Population: EXP-083/086/087/088's, unchanged - fit `192` training boards (`38,400` cells), score the
  `15` deciding boards and the `446`-board census, same granted lattice, same statistic (`A30`).
- Admission: EXP-088's receipt is `scored`, its width-`64` and width-`256` points already reproduced in
  that pass, and this pass reproduces its width-`1024` point at the declared seed as its control; no new
  features, no new population, no new pixels.
- Mechanism: the width-`1024` read (`30 -> 1024 -> 1`, GELU, `2,000` full-batch Adam steps, lr `1e-3`)
  fitted at three declared seeds - `20261026` (the control, the seed every arm in this line has used),
  `20261027`, `20261028`. Nothing else varies: same features, same labels, same steps, same lattice.
- Information: none added; this is a seed axis on an already-declared read, and its only purpose is to
  measure how much of `380` is the seed.
- Generalization: held-out clients only; the seeds are declared before the run and the verdict is on the
  spread, never on the best draw.
- Decision rule, pre-registered on the three census exact counts (`446` each), with the control green:
  - **`seed-stable`** if the minimum is at least `360` and the spread (max - min) is at most `20` boards:
    `380` is then a property of the read rather than of the draw, and the next card may build on it;
  - **`seed-fragile`** if the minimum is under `360` or the spread exceeds `20`: the top of the ladder is
    a draw, and no card may cite `380` as the read's number until a width is found whose spread is small;
  - **`control-diverges`** if seed `20261026` is not `380` of `446`, in which case nothing is published.
  Reported beside them: every seed's per-cell error, F1, deciding-board count and per-client exact counts.
- Kill: the control reproduction, numeric (`380` of `446` at seed `20261026`). No threshold, seed, width,
  step count or population may change after the first number.
- Cheapest instrument: three fits of one already-declared read on features that are already procedural;
  no census beyond the one already declared.
- Cost: three fits (`~1,350` s each, measured at EXP-088) plus three census reads (`~150` s each).
  Envelope `--memory-mib 3072 --wall-seconds 6600 --work-items 1200`, one thread, CPU. The `2.5x` cost
  under-estimate that EXP-088's card recorded is corrected here by using its measured fit time.
- Disk: `<= 0.05` GiB - one JSON, no weights retained.
- Expected outcome, written before the run: **`seed-stable`**, counts between `368` and `386` with a
  spread of `6`-`18` boards. The declared reason: `512`'s regression is a single draw on a discrete
  exactness statistic where one cell flips one board, and the `1024` read's per-cell error (`0.001984`)
  is low enough that seed noise should move boards by single digits, not tens. If the spread is over
  `20`, that is itself the finding and it bounds every width claim in this line.

- **Result (`runs/exp089/report-r1.json`): `seed-fragile`, control reproduced.** Seeds
  `20261026`/`20261027`/`20261028` read `380`/`378`/`356` of `446` at
  `0.001984`/`0.002074`/`0.002724`, a spread of `24` boards with the minimum under the `360` floor; the
  deciding boards read `14` of `15` at all three seeds, at `0.001333` and with identical counts. The
  census spread is entirely in the two weak clients (`mobile_dark_v4` moves `14` boards, `console_tv_v4`
  `11`) while `mobile_light_v4` moves `1`, and the third seed changes failure mode (`2` -> `47` false
  negatives). `380` is withdrawn as the read's number - it is `356`-`380` of `446` - and `512`'s
  `321`-against-`334` gap is retracted as a non-monotonicity, because a `24`-board seed spread makes a
  `13`-board gap between two single draws unreadable. Report [EXP089_SEEDS.md](EXP089_SEEDS.md).

## EXP-090 - where the frame's error lives: a two-factor decomposition of `1.954` cells into translation and pitch

*Entered 2026-11-27 after EXP-089, before any EXP-090 receipt exists. EXP-085 priced the frame at
`d_95 = 0.064` cells and left it as the largest term; this card is the decomposition the
"error corrections do not transfer" clause requires before any frame refiner is proposed.*

- Question: the stage's displacement is mean `1.954` cells with median `0.159682` - a near-compliant
  population plus a far tail. Is that error **translation** (the board's origin is off, so all `200`
  cell centres shift together), **pitch** (the basis `u`, `v` is wrong, so the displacement ramps across
  rows or columns), or **coupled** (neither alone repairs it)? The displacement summary cannot say, and
  the answer decides which frame mechanism is admissible next.
- Population: EXP-085's, unchanged - the first `200` development groups x `3` views of `v4b`, the `446`
  boards with all `200` cells known; fit on the same `192` training boards (`38,400` cells, prevalence
  `0.146823`). No new pixels, no new sampler shape, no deciding-board slice added.
- Admission: EXP-085's report is `scored` with `reproduced: true`; this pass refits EXP-083's `A158N`
  identically and must reproduce EXP-085's published numbers before it publishes anything.
- Mechanism: the read samples cell `(r, c)` at `origin + (c + 0.5) u + (r + 0.5) v`. A translation error
  moves every sample by one vector; a pitch error moves row `r` by `r` times the pitch error. The two
  factors are therefore separable by construction, and separable in the read's exactness by substituting
  one factor at a time with the truth. Six lattices per board, each a declared mix of the stage's and the
  truth's three vectors: `stage` (`S`), `origin_x` (truth `origin.x` only), `origin_y` (truth
  `origin.y` only), `origin` (both), `basis` (truth `u`, `v` with the stage origin), `granted` (`G`,
  both).
- Information: none added - the same committed `158`-statistic read at the same scale. This is a
  decomposition of a measured quantity, and it is the pass the correction clause requires before a
  per-board frame refiner may be proposed.
- Generalization: held-out development clients only; every arm is reported by client and no arm is
  selected by its census number.
- Decision rule, pre-registered on exact boards of `446`, with `S = 34` and `G = 301` fixed by the
  control and the gap `G - S = 267`, and shares `(E_arm - 34) / 267`:
  - **`translation-carries`** if the `origin` share is at least `0.50` and at least the `basis` share;
  - **`basis-carries`** if the `basis` share is at least `0.50` and at least the `origin` share;
  - **`coupled`** if neither share reaches `0.50`;
  - **`control-diverges`** if the control fails, in which case nothing is published.
  Reported beside the verdict and not decision-bearing: the `origin_x` and `origin_y` shares, every
  arm's per-cell error and per-client exact count, each board's pitch ratios
  (`|stage.u| / |truth.u| - 1`, `|stage.v| / |truth.v| - 1`), the angle between `u` and `v` against the
  truth's, the origin offset in truth cells, and the mean displacement of each five-row band.
- Kill: the control reproduction, numeric - granted `301` of `446` and stage `34` of `446` exact, stage
  displacement mean `1.954009`, median `0.159682`, `p95` `7.950348`, each to `1e-6`. No threshold, seed,
  statistic, population or arm may change after the first number.
- Cheapest instrument: one refit of an already-declared read plus six reads of the already-declared
  census; no model training, no new features, no search.
- Cost: `~330` s - EXP-085 measured `335.2` s for the same fit and nine reads of the same `446` boards,
  and this pass reads six. Envelope `--memory-mib 3072 --wall-seconds 3600 --work-items 4000`, one
  thread, CPU.
- Disk: `<= 0.02` GiB - one JSON with `446` per-board rows, no weights retained.
- Expected outcome, written before the run: **`coupled`**, with the origin share predicted `0.25`-`0.45`
  and the basis share `0.10`-`0.30`. The declared reason: the median board is `0.16` cells out and the
  mean is `1.95`, so the population splits into boards a last eighth of a cell away (which an origin fix
  can reach) and a tail five to twenty cells out (which it cannot), and `console_tv_v4`'s `1.453517`-cell
  median is that tail. If the origin share alone clears `0.50`, the next card is a per-board translation
  estimator and `E_origin` is its ceiling; if the basis share clears `0.50`, the stage's pitch is the
  object and EXP-037/038's refusal of cross-board basis corrections is what a new card must answer.

- **Result (`runs/exp090/report-r1.json`): `coupled`, control reproduced to `1e-6`.** Truth origin with the
  stage basis reads `98` of `446` (`0.2397` of the `267`-board gap) and truth basis with the stage origin
  reads `88` (`0.2022`), so neither single factor carries the frame; `origin_x`/`origin_y` alone read
  `52`/`56`, `24` boards short of their joint result. The `251` boards within `0.25` cells have median
  `abs(pitch_u)` `0.00647` and none above `5%`; the `195` beyond carry median origin offset `1.09345` cells
  and `50.8%` with a pitch error above `5%` (max `99%`), a wrong-grid regime, and `145` of those `195` are
  exact at the truth lattice. A pitch ratio `r` costs `10r` cells of mean displacement, so `0.064` cells is
  a `~0.64%` pitch requirement that the near population's `0.65%` median only just meets. Report
  [EXP090_FRAME_DECOMPOSITION.md](EXP090_FRAME_DECOMPOSITION.md).

## EXP-091 - one feed-forward frame estimate: can a single map carry the frame?

*Entered 2026-11-27 after EXP-090, before any EXP-091 value exists. EXP-090 refused a translation-only
and a basis-only per-board arm (`98` and `88` of `446`) and admitted one mechanism: a single joint
per-board frame estimate that may move to a different grid.*

- Question: can one feed-forward map from the raster to the lattice - no candidate set, no score, no
  search - reach the frame's requirement, or does the frame need a selection step that EXP-013 and
  EXP-039 refused?
- Population: fit on `512` training groups x `3` views of `v4b` (`1,536` boards from the split this read
  is trained on); scored on EXP-083/085/090's `446`-board development census, unchanged, and reported a
  second time on a declared `64`-group training-mix slice (`192` boards, disjoint from the read's
  `64`-group fit and from the regressor's `512`), as the two-population rule requires.
- Admission: EXP-090's report is `scored` with its control reproduced; this pass refits the declared
  `A158N` read identically and must reproduce its `34` and `301` of `446` before it publishes anything.
- Mechanism: one regression, jointly over the four coordinates EXP-090 measured to be the whole frame
  (the stage's lattice is exactly axis-aligned - `0.0` degrees of angle error on all `446` boards), from
  a `192 x 192` grey canvas of the capture (aspect preserved, zero-padded) plus the stage's own six
  lattice values as priors, to `(a_x, a_y, 10 p_x, 10 p_y)`: the truth origin in stage cells and ten
  times the truth-to-stage pitch ratios. Predicted lattice = the stage origin plus the predicted shift
  along the stage basis, with each pitch scaled by `1 + p`. No snapping, no candidate, no search.
- **The refused ancestors, answered.** EXP-013 refused candidate re-ranking: an enumerated candidate set
  scored by a learned reader, with its own control invalid. EXP-039 refused per-board self-consistency
  selection over `81` lattice candidates, because the criterion is not maximised at the truth lattice
  when the read is wrong. This card has no candidate set, no score and no criterion to optimise; its
  supervision is the procedural truth lattice on the training split - the state information the read
  already trains on - never the read's response, and one lattice is emitted per board. If this map
  cannot reach the bar, the measured finding is that the frame is not recoverable by a single
  feed-forward estimate at this data scale, so a selection step would be necessary, and that is the
  refused class: the card then refuses the mechanism and names that as the fault.
- Information: the pixels plus the stage's lattice. No new feature statistic, no threshold and no anchor
  rule; the stage enters as a prior on the answer, not as an anchor to snap to.
- Generalization: fit on the training split only; scored on held-out development clients, and the
  training-mix slice is a diagnostic that cannot decide the verdict.
- Decision rule, pre-registered on exact boards, with `S = 34` and `G = 301` fixed by the control:
  - **`control-diverges`** unless the stage arm reads `34`, the granted arm `301`, and the census `446`;
  - **`joint-carries`** iff `E >= 168` (a `0.50` share of the `267`-board gap), `E_near >= 89` (strictly
    above the origin arm's `88` on the `251` near boards) and `F >= 37` (`0.25` of the `145` far boards
    that are exact at the truth);
  - **`joint-partial`** iff `E >= 99` (strictly above both single-factor totals, `98` and `88`) and the
    grant conditions do not all hold;
  - **`joint-refused`** otherwise.
  Reported beside the verdict: per-cell error, mean displacement before and after, every client's exact
  count before and after, the near/far split, and the training-mix diagnostic.
- Kill: the control reproduction, numeric (`34` and `301` of `446`, census `446`). No resolution, seed,
  step count, clip, population or threshold may change after the first number. The predicted pitch
  multiplier is clipped to `[0.05, 6.0]` and the shift to `+/- 40` cells only as a declared safety bound,
  non-binding on all but one measured target (`p_v = -0.995`).
- Cheapest instrument: one fit of a declared `~53k`-parameter convolutional regressor on geometry that is
  already procedural, plus three reads of the declared census.
- Cost: `~1,100` s - `1,536` training boards at `0.22` s/board for the stage (`~340` s), case loads,
  `3,000` Adam steps at batch `32`, and `638 + 192` census and warm-slice stage reads. Envelope
  `--memory-mib 3072 --wall-seconds 3600 --work-items 6000`, one thread, CPU.
- Disk: `<= 0.10` GiB - one JSON with per-board rows, no weights retained.
- Expected outcome, written before the run: **`joint-partial`**, `E` between `100` and `150`, far
  conversion under `37`. The declared reason: one joint map should beat either single-factor
  substitution because it carries both factors, but a `192`-pixel canvas cannot resolve the `~0.6%` pitch
  the requirement needs (`0.064` cells over `10` rows) on `1,536` boards, and the wrong-grid regime is
  multimodal over `5%`-`99%`, which a regression averages rather than selects. If `E <= 98`, the card is
  refused and the fault is the mechanism, not the budget.

## EXP-092 - the joint frame as a general affine: re-issuing EXP-091 after V-313

*Entered 2026-11-27 after `EXP-091` failed before its first value (V-313), before any `EXP-092` value
exists. It replaces `EXP-091` (`d0510ab`), whose four-parameter premise the truth's rotation falsifies; it
names that card and keeps its population, currency, bars and envelope unchanged, as a re-issue must.*

- Question: can one feed-forward map from the raster to the lattice - no candidate set, no score, no
  search - reach the frame's requirement, or does the frame need a selection step that EXP-013 and
  EXP-039 refused?
- Population: EXP-091's, unchanged - fit on `512` training groups x `3` views (`1,536` boards); scored on
  EXP-083/085/090's `446`-board development census and, as the required second report, a declared
  `64`-group training-mix slice (`192` boards disjoint from the read's and the regressor's fits).
- Admission: EXP-090's report is `scored` with its control reproduced; this pass refits the declared
  `A158N` read identically and must reproduce its `34` and `301` of `446` before it publishes anything.
- Mechanism: one regression over the **six** affine coordinates - the truth origin in stage cells
  (`a_x`, `a_y`) and the four entries of the truth basis in the stage's coordinates
  (`X = S^-1 [u_t, v_t]`, regressed as `10 (X - I)`) - from a `192 x 192` grey canvas plus the stage's
  six lattice values, to one lattice per board: `u = S X[:,0]`, `v = S X[:,1]`,
  `origin = stage.origin + S a`. `S` is the stage's basis as columns, so rotation, shear and pitch are all
  expressible. No snapping, no candidate, no search.
- Why six and not four: the pre-run check found the stage image-axis aligned and the truth rotated by
  `0.5`-`0.7` degrees on `custom_tile_v4` and `web_glass_v4` - `0.18`-`0.24` cells of drift over the
  board's `20` rows, against a `0.064`-cell requirement (V-313). The four-parameter form was the fault;
  the map, its supervision and its bars are unchanged.
- **The refused ancestors, answered.** EXP-013 refused candidate re-ranking (an enumerated candidate set
  scored by a learned reader, its own control invalid); EXP-039 refused per-board self-consistency
  selection over `81` candidates, because the criterion is not maximised at the truth lattice when the
  read is wrong. This card has no candidate set, no score and no criterion; its supervision is the
  procedural truth lattice on the training split, never the read's response, and one lattice is emitted
  per board. If this map cannot reach the bar, the measured finding is that the frame is not recoverable
  by a single feed-forward estimate at this data scale, so selection would be necessary - and that is the
  refused class: the card then refuses the mechanism and names that as the fault.
- Information: the pixels plus the stage's lattice as a prior. No new statistic, threshold or anchor rule.
- Generalization: fit on the training split only; scored on held-out development clients, with the
  training-mix slice as a diagnostic that cannot decide the verdict.
- Decision rule, pre-registered on exact boards, `S = 34` and `G = 301` fixed by the control:
  - **`control-diverges`** unless the stage arm reads `34`, the granted arm `301`, and the census `446`;
  - **`joint-carries`** iff `E >= 168` (`0.50` of the `267`-board gap), `E_near >= 89` (strictly above the
    origin arm's `88` on the `251` near boards) and `F >= 37` (`0.25` of the `145` far boards exact at
    the truth);
  - **`joint-partial`** iff `E >= 99` (strictly above both single-factor totals, `98` and `88`) and the
    grant conditions do not all hold;
  - **`joint-refused`** otherwise.
  Reported beside the verdict: per-cell error, mean displacement before and after, every client's exact
  count before and after, the near/far split, each board's truth-to-stage rotation, and the training-mix
  diagnostic.
- Kill: the control reproduction, numeric (`34` and `301` of `446`, census `446`). No resolution, seed,
  step count, clip, population or threshold may change after the first number. The predicted affine is
  clipped only as a declared safety bound - shift `+/- 40` cells, matrix entries to `[-2, 6]` - which is
  non-binding except on the one measured target with `|stage.v| / |truth.v| = 0.005`.
- Cheapest instrument: one fit of a declared `~53k`-parameter convolutional regressor on geometry that is
  already procedural, plus three reads of the declared census.
- Cost: `~1,100` s - `1,536` training boards at `0.22` s/board for the stage (`~340` s), case loads,
  `3,000` Adam steps at batch `32`, and `638 + 192` census and warm-slice stage reads. Envelope
  `--memory-mib 3072 --wall-seconds 3600 --work-items 6000`, one thread, CPU.
- Disk: `<= 0.10` GiB - one JSON with per-board rows, no weights retained.
- Expected outcome, written before the run: **`joint-partial`**, `E` between `100` and `150`, far
  conversion under `37`. The declared reason: one joint map should beat either single-factor substitution
  because it carries every factor, but a `192`-pixel canvas cannot resolve the `~0.6%` pitch the
  requirement needs on `1,536` boards, and the wrong-grid regime is multimodal over `5%`-`99%`, which a
  regression averages rather than selects. If `E <= 98`, the card is refused and the fault is the
  mechanism, not the budget.

- *Scope note 1 (2026-11-27, before any EXP-092 value). The stage prior is an input condition, and the fit
  population gets a floor.* (a) **The mechanism's input is the stage's lattice.** `detect_box` raises
  `the capture carries no structure to register against` on some training captures, and the first
  EXP-092 attempt (`runs/exp092-job-r1.json`, `failed`, exit `1`, `498.2` s, head `4a2bdca`) stopped on
  one of them after `0` values were computed. A board without a stage prior cannot be presented to a map
  whose target is the truth frame *in the stage's basis*, so those boards are skipped and counted, never
  given a truth-derived prior; the scoring population is untouched, and a census board without a prior
  would void the control rather than be replaced. (b) **The fit population has a floor.** If fewer than
  `1,024` of the declared `1,536` training boards carry a stage prior, the population no longer carries
  the claim and the pass is recorded `void` as `population-short`. No threshold, arm, currency or scoring
  population changes. The ordering proof is that `runs/exp092-job-r1.json` is `failed` with no report
  written, so no value informed this note.

- **Result (`runs/exp092/report-r2.json`): `joint-refused`, control reproduced (`34` / `301` / `446`).** The
  map read `0` of `446` exact at `1,535` fit boards and `5.598` cells of mean displacement against the
  stage's `1.954`, and it destroyed the `34` boards the stage already had (`0` of the `251` near boards).
  Its own fit population moved only `4.203262` -> `4.077893` cells in `3,000` steps. **Confounded, and not
  the deciding evidence:** `541` of `1,535` fit targets and `75` of `446` census targets fell outside the
  declared clip (`X` in `[0.7, 1.5]`), which the card's kill clause called non-binding on all but one
  measured target - the measured census range is `-0.995` to `0.787` (V-314). Re-issued as `EXP-093` with
  only the bound corrected. Report [EXP092_FRAME_REGRESSION.md](EXP092_FRAME_REGRESSION.md).

## EXP-093 - the same affine map with a bound the data fits: re-issuing EXP-092 after V-314

*Entered 2026-11-27 after `EXP-092` measured `joint-refused` with a clip that excluded `541` of its
`1,535` training targets (V-314), before any `EXP-093` value exists. It replaces `EXP-092` (`50acb50`) and
changes nothing but that clip.*

- Question: can one feed-forward map from the raster to the lattice - no candidate set, no score, no
  search - reach the frame's requirement, or does the frame need a selection step that EXP-013 and
  EXP-039 refused?
- Population: EXP-092's, unchanged - `512` training groups x `3` views (`1,536` boards, of which `1,535`
  carry a stage prior under scope note 1's input condition), the `446`-board development census, and the
  declared `64`-group training-mix slice (`192` boards).
- Admission: EXP-090's control reproduced in EXP-092 (`34` stage, `301` granted, `446` boards); this pass
  refits the declared `A158N` read identically and must reproduce the same three numerals. EXP-092's
  refusal is retained as history, not as the deciding evidence, because its bound (V-314) was binding.
- Mechanism: EXP-092's six-coordinate affine regression, unchanged in architecture, resolution
  (`192 x 192`), optimiser, learning rate, weight decay, seed (`20261026`), step count (`3,000`) and batch
  (`32`). The only change is the declared safety bound, set from EXP-090's measured target range on this
  census - pitch ratio `-0.995` to `0.787` and origin shift to `26.656` cells - so `X` is clipped to
  `[0, 3]` and the shift to `+/- 30` cells, which represents every measured target.
- **The refused ancestors, answered.** EXP-013 refused candidate re-ranking and EXP-039 refused
  per-board self-consistency selection over `81` candidates. This card has no candidate set, no score and
  no criterion; its supervision is the procedural truth lattice on the training split, never the read's
  response, and one lattice is emitted per board. If this map cannot reach the bar, the finding is that
  the frame is not recoverable by a single feed-forward estimate at this data scale, so selection would be
  necessary - the refused class - and the card refuses the mechanism and names that as the fault.
- Information: the pixels plus the stage's lattice as a prior. No new statistic, threshold or anchor rule.
- Generalization: fit on the training split only; scored on held-out development clients, with the
  training-mix slice as a diagnostic that cannot decide the verdict.
- Decision rule, pre-registered on exact boards, `S = 34` and `G = 301` fixed by the control:
  - **`control-diverges`** unless the stage arm reads `34`, the granted arm `301`, and the census `446`;
  - **`joint-carries`** iff `E >= 168` (`0.50` of the `267`-board gap), `E_near >= 89` (strictly above the
    origin arm's `88` on the `251` near boards) and `F >= 37` (`0.25` of the `145` far boards exact at
    the truth);
  - **`joint-partial`** iff `E >= 99` (strictly above both single-factor totals, `98` and `88`) and the
    grant conditions do not all hold;
  - **`joint-refused`** otherwise.
  Reported beside the verdict: per-cell error, mean displacement before and after, every client's exact
  count before and after, the near/far split, each board's truth-to-stage rotation, the count of targets
  outside the bound in the fit and in both scoring populations, and the training-mix diagnostic.
- Kill: the control reproduction, numeric (`34` and `301` of `446`, census `446`). No population,
  resolution, architecture, seed, step count, clip or threshold may change after the first number.
- Cheapest instrument: one fit of the same `~53k`-parameter regressor plus three reads of the declared
  census; no new pixels, no new population.
- Cost: `~3,400` s - EXP-092 measured `3,357.9` s at this exact configuration, peak `1.42` GiB. Envelope
  `--memory-mib 3072 --wall-seconds 5400 --work-items 6000`, one thread, CPU.
- Disk: `<= 0.10` GiB - one JSON with per-board rows, no weights retained.
- Expected outcome, written before the run: **`joint-refused`**, `E <= 60`. The declared reason: the bound
  was binding on the fit, so a fair test can only improve the fit's own population, and EXP-092's fit
  moved that population `4.203262` -> `4.077893` cells in `3,000` steps; a `~53k`-parameter globally
  pooled map at `192` pixels has not shown it can localise a grid to a fraction of a cell, and the
  near-board failure (where the old bound never bound: `0` of `251` outside) is not repaired by widening
  it. If `E >= 99`, the bound was the fault and the mechanism stands for a larger card.

- **Result (`runs/exp093-job-r1.json`): no value - the run consumed its ceiling.** The bounded job at head
  `87b9fde` with `git_dirty: false` ended `wall_timeout`, exit `124`, elapsed `5,400.004` s, peak job commit
  `1,454,166,016` B (`1.39` GiB), and wrote no report, so this card carries no census, no fit and no
  verdict: the mechanism is neither refused nor admitted by it. The envelope was sized from EXP-092's
  measured `3,357.9` s for the identical population and step count plus sixty percent, and this machine
  spent more than that on the same work (V-315). Re-issued as `EXP-094`, keeping every parameter and
  adding stage checkpoints and per-stage clocks.

## EXP-094 - the same map under ceilings measured on this machine, in stages that checkpoint

*Entered 2026-11-27 after `EXP-093` exhausted its `5,400` s ceiling and wrote no report (V-315), before any
`EXP-094` value exists. It replaces `EXP-093` (`9da095e`, script `87b9fde`) since that card's run yielded
nothing, and changes no part of its computation: population, resolution, architecture, seed, step count,
batch, optimiser, learning rate, weight decay, bounds, control, currency and bars are EXP-093's, unchanged.*

- Question: can one feed-forward map from the raster to the lattice - no candidate set, no score, no
  search - reach the frame's requirement, or does the frame need a selection step that EXP-013 and
  EXP-039 refused?
- Population: EXP-093's, unchanged - `512` training groups x `3` views (`1,536` boards, of which `1,535`
  carry a stage prior under scope note 1's input condition), the `446`-board development census, and the
  declared `64`-group training-mix slice (`192` boards). A board without a stage prior is skipped and
  counted, exactly as scope note 1 declared; fewer than `1,024` fit boards voids the pass as
  `population-short`.
- Admission: EXP-090's control, reproduced by the same declared `A158N` read refit identically - `34`
  stage, `301` granted, `446` boards. Anything else is `control-diverges`.
- Mechanism: EXP-092/093's six-coordinate affine regression over a `192 x 192` grey canvas plus the
  stage's six lattice values, unchanged in architecture, resolution, optimiser, learning rate, weight
  decay, seed (`20261026`), step count (`3,000`) and batch (`32`), with `X` clipped to `[0, 3]` and the
  origin shift to `+/- 30` cells. **The only change is execution:** the work runs as three bounded stages
  - `population`, `fit`, `score` - sharing one cache directory, the population checkpointing every `64`
  groups and resuming from its checkpoint, the trained weights saved between stages, and each stage
  printing a flushed clock so a short ceiling localises itself.
- *Why staging cannot change the answer.* The reference form is one process. Here the population is built
  by the same seeded group-and-view loop in the same order into the same arrays; the net is built after
  the cache is loaded, with `torch.manual_seed(20261026)` called immediately before `build_net` and no
  torch random draw between them in either form; the batch indices come from
  `np.random.default_rng(20261026)` as before; the read MLP is refit from the cached features and labels by
  the same deterministic call; scoring reads the same cached arrays. Same tensors, same order, one thread.
- **The refused ancestors, answered.** EXP-013 refused candidate re-ranking and EXP-039 refused per-board
  self-consistency selection over `81` candidates. This card has no candidate set, no score and no
  criterion; its supervision is the procedural truth lattice on the training split, never the read's
  response, and one lattice is emitted per board. If this map cannot reach the bar, the finding is that
  the frame is not recoverable by a single feed-forward estimate at this data scale, so selection would be
  necessary - the refused class - and the card refuses the mechanism and names that as the fault.
- Information: the pixels plus the stage's lattice as a prior. No new statistic, threshold or anchor rule.
- Generalization: fit on the training split only; scored on held-out development clients, with the
  training-mix slice as a diagnostic that cannot decide the verdict.
- Decision rule, pre-registered on exact boards, `S = 34` and `G = 301` fixed by the control:
  - **`control-diverges`** unless the stage arm reads `34`, the granted arm `301`, and the census `446`;
  - **`joint-carries`** iff `E >= 168` (`0.50` of the `267`-board gap), `E_near >= 89` (strictly above the
    origin arm's `88` on the `251` near boards) and `F >= 37` (`0.25` of the `145` far boards exact at
    the truth);
  - **`joint-partial`** iff `E >= 99` (strictly above both single-factor totals, `98` and `88`) and the
    grant conditions do not all hold;
  - **`joint-refused`** otherwise.
  Reported beside the verdict: per-cell error, mean displacement before and after, every client's exact
  count before and after, the near/far split, each board's truth-to-stage rotation, the count of targets
  outside the bound in the fit and in both scoring populations, the three stage clocks, and the
  training-mix diagnostic.
- Kill: the control reproduction, numeric (`34` and `301` of `446`, census `446`). No population,
  resolution, architecture, seed, step count, clip or threshold may change after the first number.
- Cheapest instrument: the same one fit of the same `~53k`-parameter regressor plus three reads of the
  declared census, executed as three bounded jobs instead of one; no new pixels, no new population.
- Cost: measured on this machine, and the ceilings it sets. The smoke path check
  (`runs/exp094/smoke-c-job.json`, a path check and not evidence) measured `0.75` s per population board,
  `0.51` s per step and `1.65` s per scored board here; times the declared `1,535` boards, `3,000` steps
  and `638` scored boards that is `~1,150`, `~1,540` and `~1,050` s, `~3,740` s in total, against
  EXP-092's measured `3,357.9` s for the same work. Ceilings are set above twice each measured stage cost:
  population `--memory-mib 3072 --wall-seconds 3000 --work-items 4000`, fit `--wall-seconds 3300
  --work-items 3000`, score `--wall-seconds 2400 --work-items 700`, one thread, CPU, `--work-items`
  recorded per stage as the declared unit count. A stage that exhausts its ceiling leaves its checkpoint
  and is re-run under a fresh receipt with this same card commit, the reuse recorded in
  `staged.population_resumed`; no parameter changes.
- Disk: `<= 0.20` GiB - the cached population (`1,535 x 192 x 192` uint8 plus six-coordinate targets), the
  read features, the weights and one JSON with per-board rows.
- Expected outcome, written before the run: **`joint-refused`**, `E <= 60`, as EXP-093 declared before its
  run and as no value has since contradicted. The declared reason is unchanged: the bound was binding on
  the fit, so widening it can only improve the fit's own population, and EXP-092's fit moved that
  population `4.203262` -> `4.077893` cells in `3,000` steps; a `~53k`-parameter globally pooled map at
  `192` pixels has not shown it can localise a grid to a fraction of a cell, and the near-board failure
  (where the old bound never bound: `0` of `251` outside) is not repaired by widening it. If `E >= 99`,
  the bound was the fault and the mechanism stands for a larger card.

- **Result of the fit stage (`runs/exp094-fit-r1.json`, `runs/exp094-fit-r2.json`): no weights, so no
  value.** The population stage passed (`runs/exp094-pop-r1.json`, `1,215.444` s, `1,535` boards, `95`
  fit targets outside the clip). The fit was then attempted twice: r1 was stopped at `188.142` s by the
  runner's memory guard (`memory_pressure`, exit `125`, our job peaked at `1.08` GiB while the desktop's
  commit reached `40.80` GB against the guard's `40.79` GB line - ambient pressure, not our footprint),
  and r2 ran to its ceiling (`wall_timeout`, exit `124`, `3,300.005` s) at step `2,130` of `3,000` at
  `1.531` s/step, saving nothing because the stage wrote weights only on completion. The card therefore
  carries no census and no verdict; the mechanism is still neither refused nor admitted by it. Re-issued
  as `EXP-095` with the fit chunked and every ceiling measured at this load.

## EXP-095 - the same map, fit in chunks that resume exactly, under ceilings measured at this load

*Entered 2026-11-28 after `EXP-094`'s population stage completed and both of its fit attempts wrote no
weights (V-315, second instance), before any census value exists. It replaces `EXP-094` (`7783e55`, the
commit that registered it) and changes no part of its computation: population, resolution, architecture,
seed, step count, optimiser, learning rate, weight decay, bounds, control, currency and bars are EXP-093's,
unchanged. What changes is that the `3,000`-step schedule may be executed in chunks.*

- Question: can one feed-forward map from the raster to the lattice - no candidate set, no score, no
  search - reach the frame's requirement, or does the frame need a selection step that EXP-013 and
  EXP-039 refused?
- Population: EXP-094's, unchanged and already built: `512` training groups x `3` views (`1,536` boards,
  `1,535` with a stage prior, `web_sticker_v4` refusing `1`), the `446`-board development census, and the
  `64`-group training-mix slice (`192` boards). The built population is reused from
  `runs/exp094-pop-r1.json` (cache `runs/exp094/cache/population.npz`, built at head `7783e55`), because
  it is the same seeded construction the card declares; the reuse is recorded in the report's `staged`
  block and its receipt is cited beside this card.
- Admission: EXP-090's control, reproduced by the same declared `A158N` read refit identically - `34`
  stage, `301` granted, `446` boards. Anything else is `control-diverges`.
- Mechanism: EXP-093's six-coordinate affine regression over a `192 x 192` grey canvas plus the stage's
  six lattice values - unchanged in architecture, resolution, optimiser, learning rate (`1e-3`), weight
  decay (`1e-4`), seed (`20261026`), step count (`3,000`), batch (`32`), clip (`X` in `[0, 3]`, shift
  `+/- 30` cells). **The only change is that the schedule may run in chunks:** each bounded job takes at
  most `600` steps and checkpoints the net, the Adam state, the batch generator's bit-generator state and
  the step counter; the next chunk restores all four and continues.
- *Why chunking cannot change the answer.* The trajectory depends on exactly four things - the initial
  weights (`torch.manual_seed(20261026)` immediately before `build_net`), the batch indices
  (`np.random.default_rng(20261026)`), the optimiser state, and the order of the steps. A chunk boundary
  saves and restores all four, so the next chunk draws the same indices and takes the same step from the
  same state an uninterrupted run would have reached. Measured, not argued: a `2 + 2` chunked smoke fit
  (`runs/exp094-eq-b1-job.json`, `runs/exp094-eq-b2-job.json`) reproduced a single-chunk fit
  (`runs/exp094-eq-a-job.json`) exactly - `first_loss 1.220986`, `last_loss 3.279789`,
  `displacement_before 3.162855`, `displacement_after 3.134748`, all identical to six decimals - and
  resumed at step `2` of `4` as recorded. The full run's chunk transcripts are kept as receipts, so the
  schedule can be audited step by step.
- **The refused ancestors, answered.** EXP-013 refused candidate re-ranking and EXP-039 refused per-board
  self-consistency selection over `81` candidates. This card has no candidate set, no score and no
  criterion; its supervision is the procedural truth lattice on the training split, never the read's
  response, and one lattice is emitted per board. If this map cannot reach the bar, the finding is that
  the frame is not recoverable by a single feed-forward estimate at this data scale, so selection would be
  necessary - the refused class - and the card refuses the mechanism and names that as the fault.
- Information: the pixels plus the stage's lattice as a prior. No new statistic, threshold or anchor rule.
- Generalization: fit on the training split only; scored on held-out development clients, with the
  training-mix slice as a diagnostic that cannot decide the verdict.
- Learning-path check: the fit's own population displacement is reported before and after the schedule
  (`4.154410` before, measured identically in both `EXP-094` fit attempts and independent of them), so a
  schedule that learns nothing is visible as a flat displacement rather than inferred from the census.
- Decision rule, pre-registered on exact boards, `S = 34` and `G = 301` fixed by the control:
  - **`control-diverges`** unless the stage arm reads `34`, the granted arm `301`, and the census `446`;
  - **`joint-carries`** iff `E >= 168` (`0.50` of the `267`-board gap), `E_near >= 89` (strictly above the
    origin arm's `88` on the `251` near boards) and `F >= 37` (`0.25` of the `145` far boards exact at
    the truth);
  - **`joint-partial`** iff `E >= 99` (strictly above both single-factor totals, `98` and `88`) and the
    grant conditions do not all hold;
  - **`joint-refused`** otherwise.
  Reported beside the verdict: per-cell error, mean displacement before and after, every client's exact
  count before and after, the near/far split, each board's truth-to-stage rotation, the count of targets
  outside the bound in the fit (`95` of `1,535`, measured in the population stage) and in both scoring
  populations, every chunk's clock, and the training-mix diagnostic.
- Kill: the control reproduction, numeric (`34` and `301` of `446`, census `446`). No population,
  resolution, architecture, seed, step count, clip, chunk boundary count or threshold may change after
  the first number; a chunk boundary is not a parameter, since the equivalence above is measured.
- Cheapest instrument: the population already built, one `3,000`-step fit in chunks of at most `600`, and
  three reads of the declared census; no new pixels, no new population, no re-run of the build.
- Cost: measured at this load, and the ceilings it sets. Population `1,215.444` s for `1,535` boards
  (`runs/exp094-pop-r1.json`). Fit `1.531` s/step at step `2,000` of the run that timed out
  (`runs/exp094-fit-r2.json`), so a `600`-step chunk costs `~919` s and the whole schedule `~4,593` s;
  chunk ceiling `--memory-mib 3072 --wall-seconds 1800 --work-items 600`, `1.96` times the measured chunk
  cost. Score `1.65` s/board in the smoke path check times `638` boards is `1,053` s at light load, times
  the `3.0` contention factor this machine showed (`1.531 / 0.51` s per step) is `~3,160` s; ceiling
  `--memory-mib 3072 --wall-seconds 3600 --work-items 700`. A chunk that exhausts its ceiling keeps its
  state and is re-run under a fresh receipt with this same card commit, resuming at the recorded step; no
  parameter changes.
- Disk: `<= 0.25` GiB - measured `0.16` GiB across the cache: the population (`56.9` MB), its retained
  partial checkpoint (`56.9` MB), the read features (`48.6` MB), the fit state with Adam (under `1` MB),
  the weights and one JSON with per-board rows.
- Expected outcome, written before the run: **`joint-refused`**, `E <= 60`, exactly as EXP-093 and
  EXP-094 declared before their runs and as no value has since contradicted. The declared reason is
  unchanged: the bound was binding on the fit, so widening it can only improve the fit's own population,
  and EXP-092's fit moved that population `4.203262` -> `4.077893` cells in `3,000` steps; a
  `~53k`-parameter globally pooled map at `192` pixels has not shown it can localise a grid to a fraction
  of a cell, and the near-board failure (where the old bound never bound: `0` of `251` outside) is not
  repaired by widening it. If `E >= 99`, the bound was the fault and the mechanism stands for a larger
  card.
- **Result (`runs/exp095-score-r1.json` `passed`, exit `0`, report `runs/exp095/report-r1.json`): `joint-refused`,
  `0` of `446`, and the widened bound is not the fault.** Control reproduced exactly (`34` stage, `301`
  granted, `446` boards). Joint mean displacement `16.458035` against the stage's `1.954009`, per-cell
  error `0.229518` against `0.126491`, `0` of `251` near and `0` of `195` far boards exact, worse than the
  stage on `386` of `446` and beyond `10` cells on `298`. The fit's own population moved `4.154410` ->
  `3.780314` cells (`0.37` of a cell, `9.0%`) while its loss fell `2.554864` -> `1.331555`, and the
  training-mix diagnostic has the same shape (`4`/`3`/`139` of `192` exact; mean `3.733781` ->
  `3.920169`, joint worse on `100` of `191`). **EXP-092's clip confound is closed:** `95` of `1,535` fit
  targets and `17` of `446` census targets fall outside the widened `X` in `[0, 3]`, `+/- 30` bound against
  `541` and `75` before, and census displacement got `2.9x` worse (`5.598` -> `16.458`) rather than better.
  The decisive arm needs no bound at all: on the `251` boards within `0.25` cells, where `0` targets fall
  outside and the stage reads `34`, the map read `0`. The mode is a wrong basis, not a runaway origin:
  the third `10 (X - I)` entry has median `10.9188` and exceeds `1` on `82.7%` of boards, and displacement
  correlates `0.85`-`0.89` with the predicted basis and origin magnitudes. Execution at clean head
  `f9fd61e`: population reused (`1,215.444` s, `512` groups, `resumed: false`), fit `2,916.589` s in five
  `600`-step chunks (`889.093`, `498.087`, `521.055`, `507.581`, `500.773` s), score `324.037` s,
  `4,456.07` s total, `1.28` GiB peak job commit. One recording defect: the report's `card` header reads
  `EXP-094` because the instrument was written for that card, while `card_commit` (`f9fd61e`) and
  `replaces` name this one. Narrative
  `docs/EXP095_FRAME_REGRESSION.md`, committed copy `docs/exp095-frame-regression-r1.json`. What this
  refuses is the continuous pooled joint map; a frame card that survives must decide a grid discretely or
  supervise the basis differently.
## EXP-096 - the discrete grid decision: a finite alphabet of frames, its ceiling, and a learned selector

*Entered 2026-11-28 after EXP-095 refused the continuous pooled map (`joint-refused`, `0` of `446` at
`16.458035` cells against the stage's `1.954009`) and named a discrete grid decision as the one remaining
form of a per-board frame estimate. It replaces no card: EXP-095's card and result stand as recorded. The
following is fixed before this card's head exists and before any census value of it.*

- Question: can a per-board frame be decided as one of a finite set of declared lattices - the discrete
  form EXP-095 left open - or is a finite alphabet arithmetically unable to carry a `0.064`-cell
  requirement?
- Population: EXP-094/095's cached fit population, unchanged (`runs/exp094/cache/population.npz`,
  `1,535` boards with a stage prior built at `7783e55`, `95` targets outside the emitter's clip, cited by
  `runs/exp094-pop-r1.json`); EXP-083/085/090's `446`-board development census; the `64`-group
  training-mix slice (`192` boards). The score stage builds the census and the slice exactly as
  EXP-092..095 did, and nothing else is rendered.
- Admission: EXP-090's control, reproduced by the same declared `A158N` read refit identically - `34`
  stage, `301` granted, `446` boards. Anything else is `control-diverges`.
- Mechanism: a finite alphabet of frame transforms in EXP-095's own parameterisation - the truth origin
  in stage cells and `10 (X - I)`, `X = S^-1 [u_t, v_t]`. Class `0` is the identity, so "the stage's grid
  is already right" is always decidable. The remaining classes are k-medoids of the *training* target
  distribution, clipped exactly as the emitter clips, at `K = 16, 64, 256, 1535`; `K = 1,535` is the
  whole fit population and is the maximum alphabet this data scale offers. The emitted lattice of class
  `k` on a board is `predicted(stage, class_k)` - the same construction, clipping and basis as the
  continuous map, so both forms share an answer space and a metric. A classifier on EXP-095's trunk emits
  `K_select = 64` logits and the selected class's lattice is the frame. Alphabet, `K_select`, seed and
  budget are fixed by the training split alone.
- *What the alphabet can and cannot do, stated before the run.* On the training split, at `180` sampled
  boards, the identity class displaces `4.0706` cells on average; the oracle (truth-chosen) class
  displaces `2.0051` at `K=16`, `1.0122` at `64`, `0.4888` at `256` and `0.2863` at `1535`, and the share
  inside `0.25` cells is `0.300`, `0.400`, `0.744` and `0.933`. The alphabet therefore has real resolution
  on the population it was built from. Two things remain unknown before the run and are what it decides:
  whether a *held-out* board lands near a *training* frame, and whether a classifier can pick the class.
  This is prior arithmetic on the training split, and it cannot decide the verdict.
- Information: the pixels plus the stage's lattice, as EXP-092..095. No new statistic, threshold, anchor
  rule or read response enters the decision; the selection is supervised by the procedural truth lattice,
  never by the read's output, which is what distinguishes this from EXP-013's candidate re-ranking and
  EXP-039's per-board self-consistency selection.
- Generalization: fitted on the training split only; scored on held-out development clients, with the
  training-mix slice as a diagnostic that cannot decide the verdict.
- Learning-path check: the selector's top-1 accuracy on its own training labels, against the largest-class
  base rate, is reported before and after the schedule, so a selector that learns nothing is visible as
  accuracy at the base rate rather than inferred from census exactness. The oracle ceilings are reported
  beside it, so the selector is never confused with the alphabet's own bound.
- Decision rule, pre-registered on exact boards, `S = 34` and `G = 301` fixed by the control:
  - **`control-diverges`** unless the stage arm reads `34`, the granted arm `301`, and the census `446`;
  - **`grid-carries`** iff the selector reads `E >= 168` (`0.50` of the `267`-board gap), `E_near >= 89`
    (strictly above the origin arm's `88` on the `251` near boards) and `F >= 37` (`0.25` of the `145` far
    boards exact at the truth);
  - **`grid-partial`** iff `E >= 99` (strictly above both single-factor totals, `98` and `88`) and the
    grant conditions do not all hold;
  - **`grid-refused`** otherwise.
  Reported beside the verdict: every arm's exact boards, per-cell error and mean displacement; the oracle
  ceiling at each `K` in both exact boards and displacement; the selector's fit and census top-1 accuracy
  against the base rate; every `K`'s nearest-class displacement on the census; the near/far split; and
  every stage's clock.
- Kill: the control reproduction, numeric (`34` and `301` of `446`, census `446`). No population, alphabet
  size, `K_select`, resolution, seed, step count, batch, learning rate, weight decay or threshold may
  change after the first number; if the fit cannot complete inside its chunks it is resumed from its
  checkpoint at the same card commit and the reuse is recorded.
- Cheapest instrument: one classifier fit at `64` classes on the cached population, and `7` reads per
  census board (stage, granted, selector and four oracle arms); no new population, no re-render of the
  fit boards.
- Cost: alphabet under `10` s (k-medoids on `1,535 x 6` at four alphabet sizes); fit
  `1,500` steps at the measured `0.83`-`1.53` s/step on this machine is `1,245`-`2,295` s, run as three
  `500`-step chunks with a `--memory-mib 3072 --wall-seconds 1200 --work-items 500` ceiling each; score
  `446` boards x `7` reads at the measured `0.17` s/read is `~530` s plus the declared census build
  `~150` s, ceiling `--memory-mib 3072 --wall-seconds 2400 --work-items 446`. Disk: `<= 0.10` GiB - the
  alphabet arrays under `1` MB, the fit state with Adam under `1` MB, the weights, and one JSON with
  per-board rows.
- Expected outcome, written before the run: **`grid-refused`**, `E <= 60`. The declared reason: EXP-095
  measured that a pooled map cannot localise a grid, and this card changes the output alphabet rather than
  the inference - a `64`-class selector can only ever emit `1/64` of the frame's possible positions, the
  training split's own oracle at `K=64` still displaces `1.0122` cells, and a held-out board must land
  near a *training* frame rather than its own. If `E >= 99`, the discrete form carries selection
  information the continuous map lacked, the fault was the output alphabet, and the next frame card is a
  finer alphabet at a declared resolution.

- **Result (`runs/exp096-score-r1-job.json` `passed`, exit `0`, report `runs/exp096/report-r1.json`):
  `grid-refused`, and the wall is the decision rather than the alphabet.** Control reproduced exactly
  (`34` stage, `301` granted, `446` boards). The `64`-class selector read `34` of `446` exact boards at
  `2.538938` cells (`0.128621` per-cell),
  `34` of `251` near and `0` of
  `195` far, against bars of `168` / `89` / `37` and `99` for a partial. Its exact set
  is the stage's board for board (`34` shared, `0` lost, `0` gained), and it
  chose the identity class on `420` of `446` boards (`249` near,
  `171` far). It was not the alphabet: under a truth-chosen class the declared sizes read
  `34` at `K = 16`, `67` at `K = 64`, `49` at `K = 256`, `195` at `K = 1535`, and
  the largest (`1536` classes, the whole fit population plus identity) reaches
  `83.4%` of the census within `0.25` cells and
  `70.9%` within `0.064` cells — `0.60` of the `267`-board gap,
  a `grid-partial` ceiling that the selector did not approach. Its own-label accuracy went
  `0.345928` -> `0.465147` against a `0.345928` base
  rate, so it learned the class distribution and still chose the prior on held-out boards; agreement with
  its own alphabet's oracle class was `24.9%`. The ceiling is not monotone in `K`
  (`67` at `64` against `49` at `256`) because
  the oracle picks on mean displacement while exactness is a tail event. Execution at clean head `566847f`:
  alphabet `1.103` s, fit `1432.946` s in three `500`-step chunks
  (`407.474, 405.774, 696.078` s), score `399.653` s, `1833.702` s total, `1.28` GiB peak job
  commit. Narrative `docs/EXP096_GRID_FRAME.md`, committed copy `docs/exp096-grid-frame-r1.json`. The frame
  has no admitted instrument and a measured representation ceiling of `195` of `446`; a
  bigger alphabet or a longer schedule on this selector would re-measure the same thing.
## EXP-097 - the reader's own confidence as the decision signal: can a margin rank lattices?

*Entered 2026-11-28 after EXP-096 (`grid-refused`, `34` of `446`) measured that the alphabet was not the
wall: with the truth choosing the class, the training population's own `1,536` lattices read `195` of `446`
(`0.60` of the `267`-board gap), while the trained classifier chose the identity class on `420` of `446`
boards. The open object it named is a decision signal that is not the read's predicted response. This card
tests the one family the records leave open, and it fixes its bars before any number of its own exists.*

- Question: does the reader's confidence - how far its logits sit from its own decision boundary - rank
  candidate lattices well enough to select exact boards above the stage's `34` of `446`?
- Population: EXP-083/085/090/096's `446`-board development census and the `64`-group training-mix slice
  (`192` boards), built by the same score stage as EXP-092..096. The cached read features
  (`runs/exp094/cache/read.npz`) are reused to refit the same `A158N` read identically, and the eight
  candidate lattices are enumerated from EXP-096's committed alphabet
  (`runs/exp096/cache/alphabet.npz`, built at `566847f`). No new population, no new pixels, no fit.
- Admission: EXP-090's control, reproduced by the same declared `A158N` read refit identically - `34` stage,
  `301` granted, `446` boards. Anything else is `control-diverges`.
- Mechanism: for each board, eight declared candidate lattices - the stage's own (class `0`, the identity)
  plus the seven classes the *training* split assigns most boards to in EXP-096's `64`-class alphabet - are
  read with the same reader, and **the emitted frame is the candidate whose read is most confident**, where
  confidence is the mean `|logit|` over the board's known cells. The read's predicted state is never
  compared between candidates and no candidate is scored by agreement with another; only the model's
  distance from its own decision boundary is used. Ties go to the lower candidate index, identity first.
- *Why this is not a re-run of a refused form.* EXP-013 refused candidate re-ranking whose criterion was the
  candidates' predicted states, and EXP-039 refused per-board self-consistency selection over `81`
  candidates - both score candidates by *what they predict*. EXP-037 refused a per-client constant (the
  between-client share of the squared basis error is `0.386758`, with `61.3%` of it inside a client) and
  EXP-038 a per-board ridge over eleven label-free geometric features; both are corrections *to* a lattice,
  not a decision *among* lattices. EXP-045 and EXP-046 refused lattice heads and occupancy-head shapes;
  EXP-096's classifier learned the class prior from pixels and collapsed onto it. None of those asks whether
  the reader's confidence separates a right lattice from a wrong one while the reader's prediction is
  ignored, which is this card's whole question.
- Information: the reader's per-cell logits at each candidate, plus the stage's lattice as the identity
  candidate and the training split's class membership for the seven others. No truth lattice enters the
  decision, no geometric statistic and no new threshold is introduced.
- Generalization: the candidates come from the training split's class distribution only; the decision is made
  per board on held-out development clients, with the training-mix slice as a diagnostic that cannot decide
  the verdict.
- Learning-path check: for every board the card reports whether the confidence-chosen candidate is the most
  exact one available, the candidate set's own exact ceiling (a board counts if *any* of the eight reads it
  exactly), and the share of boards on which the confidence choice and the exact choice coincide, so a
  signal that does not rank is visible as selection at chance rather than inferred from the total.
- Decision rule, pre-registered on exact boards, `S = 34` and `G = 301` fixed by the control:
  - **`control-diverges`** unless the stage arm reads `34`, the granted arm `301`, and the census `446`;
  - **`margin-carries`** iff the confidence-chosen arm reads `E >= 54` (control plus `20` boards, this
    programme's smallest claim) with `E_near >= 34` (never worse than the stage on the boards the stage
    already reads) and `F >= 10` (of the `195` far boards, the translation arm's count);
  - **`margin-partial`** iff `E >= 44` (control plus `10`) and the carry conditions do not all hold;
  - **`margin-refused`** otherwise.
  Reported beside the verdict: the eight-candidate exact ceiling and the displacement-chosen candidate's own
  arm, so a refusal that is the candidate set's bound is distinguishable from a refusal that is the signal's.
- Kill: the control reproduction, numeric (`34` and `301` of `446`, census `446`). No population, candidate
  set, statistic, seed, tie-break or threshold may change after the first number.
- Cheapest instrument: no training at all - `10` reads per census board (stage, granted and the eight
  candidates) on the cached reader and population, with the census and slice built exactly as EXP-092..096
  built them.
- Cost: the read refit is the same call EXP-095's score stage made (`149.4` s to the census population
  line); the scoring pass is `446` boards x `10` reads at the measured `0.17` s/read (`~760` s) plus the
  declared census build (`~150` s), ceiling `--memory-mib 3072 --wall-seconds 2400 --work-items 446`, one
  thread, CPU, no `--gpu-mib`. Disk: `<= 0.05` GiB - one JSON with per-board rows and the eight candidate
  vectors; no weights are written.
- Expected outcome, written before the run: **`margin-refused`**, `E <= 40`. The declared reason: EXP-096
  measured that the stage is already exact on `34` near boards and on a wrong grid for the `195` far ones,
  and the reader was fitted at the granted lattice, so its confidence should be high wherever the ink fills
  the cells a lattice places - including on a wrong grid that still contains a whole board. Confidence
  measures how far a cell's logit sits from the boundary, not whether the cell is the right one. If
  `E >= 44`, confidence carries selection information that no prediction-based criterion did, and the next
  card is a confidence-ranked search over a wider candidate set.

- **Result (`runs/exp097-score-r1-job.json` `passed`, exit `0`, report `runs/exp097/report-r1.json`):
  `margin-partial` - confidence ranks lattices on the near boards and cannot reach the far ones.** Control
  reproduced exactly (`34` stage, `301` granted, `446` boards). The confidence-chosen arm read `55` of
  `446` exact boards at `1.977482` cells
  (`0.142724` per-cell), a `+21` move that clears the card's `20`-board margin while staying `43` below EXP-090's origin arm (`98`), with `55` of `251` near and
  `0` of `195` far - so the carry bar failed only on the far
  condition (`0` of `10`). The set bounds that: of the eight declared
  candidates, `69` boards have an exact one (a `+35`
  ceiling over the control), the truth-nearest choice reads `67`, and
  only `1` of the `195` far boards have any exact candidate. The statistic is
  not flat: mean margin over exact candidates `11.498178` against `8.749408` over wrong ones
  (`+2.748770`), the confidence choice matching the exact one on
  `0.123` of boards and the truth-nearest one on
  `0.491`, converting `30` boards onto an exact
  non-identity candidate while still sending `136` to identity. Execution at clean
  head `6b0e81f`: read refit `70.303` s, scoring `329.428` s,
  `329.428` s total, `1.24` GiB peak job commit, no fit and no weights. Narrative
  `docs/EXP097_MARGIN_SELECT.md`, committed copy `docs/exp097-margin-select-r1.json`. Confidence is the first
  signal to improve on the stage's frames, and the priced next step is the same statistic over the full
  `64`-class alphabet. The card's declared prediction (`margin-refused`, `E <= 40`) missed by `15` boards:
  the signal is stronger than pre-registered, and its own far condition is what returns `margin-partial`.
## EXP-098 - the confidence decision over the whole alphabet: do the far boards get a candidate they can win?

Status: **pre-registered before any EXP-098 receipt exists.** EXP-097 tested the one decision signal the
record still left open - the reader's mean `|logit|` over a board's known cells - over eight declared
candidates (the identity and the seven classes the training split assigns most boards to) and read `55` of
`446` exact boards against the stage's `34`: `margin-partial`, `+21`, every board of it on the near
population. Its record states the cause and prices this card: only `1` of the `195` far boards had an exact
candidate among those eight, while EXP-096's alphabet holds `64` rows of which those eight are a subset.
This card is that step, and nothing else changes.

**Which prior records justify it, and what the refused forms rule out.**

- EXP-096 (`grid-refused`) measured that the alphabet is not the wall: with the truth choosing, its
  `1,536`-row alphabet reaches `195` of `446`, while the trained `64`-class selector returned exactly the
  stage's `34` boards and chose identity on `420` of `446`, so the missing object is a decision signal.
- EXP-097 (`margin-partial`) measured that a confidence statistic ranks: mean margin `11.498178` over exact
  candidates against `8.749408` over wrong ones, `30` boards moved onto an exact non-identity candidate,
  `55` of `446` chosen exactly - and that its bound was reach, not ranking, since only `1` far board
  offered an exact candidate at all.
- EXP-013 refused candidate re-ranking by the read's *own predicted response*, and EXP-039 refused the
  per-board self-consistency of that response. This card compares no predicted state with any other and
  imposes no joint constraint the predictions must satisfy: it orders candidates by the magnitude of each
  read's margin, a property of how confident the reader is, while what it predicts is ignored. It is
  therefore not a re-run of either refused form, and no predicted occupancy enters the decision.
- EXP-037 refused a per-client constant and EXP-038 a cross-board regression of the basis error, so nothing
  here is fitted or transferred: the decision is computed from the board's own `64` reads, and no
  correction is carried between boards or clients.
- EXP-094-096 fix the population, the reader and the alphabet this card reuses unchanged, which is why the
  control is comparable to every arm since EXP-094.

- Question: does the confidence decision over the alphabet EXP-096 measured choose the exact lattice on
  enough more boards than the `34`-board stage to clear the declared margin, and does it reach the
  pre-registered oracle-territory count that EXP-097's eight candidates already proved attainable?
- Population: EXP-083/085/090/096/097's `446`-board development census (the first `200` development groups
  in three views, `CHANNEL_SEED`, `SPACE`, boards whose known mask is full) and the `191`-board
  training-mix slice (the last `64` training groups, the same construction). The reader is refit from
  `runs/exp094/cache/read.npz` (`fit_rich`, `fit_labels`); the candidates are the committed
  `runs/exp096/cache/alphabet.npz` rows `classes_64` (`64` rows, row `0` the identity) with `labels` only
  used to *report* class frequencies, never to choose. No board, view or class is added or removed.
- Admission: numeric, checked inside the run before the census is spent. The stage arm must read `34` and
  the granted arm `301` of `446` boards, else the run is `control-diverges` and void. The vectorised
  `exp096_grid_frame.class_displacements` must agree with EXP-094's scalar `displacement` on at least `400`
  sampled (board, class) pairs with `max |difference| < 1e-9`, else the run stops before scoring. The
  candidate set's own ceiling must be `>= 69`, EXP-097's committed eight-candidate ceiling - a bound this
  set cannot miss, since those eight rows are inside it - else the cached alphabet changed and the run
  stops.
- Kill: with `E` the chosen arm's exact boards, `N` its near exact boards (stage displacement `<= 0.25`
  cells, `251` boards) and `F` its far ones (`195` boards):
  - **`control-diverges`** unless the stage arm reads `34` and the granted arm `301` of `446` boards;
  - **`margin-oracle`** iff `E >= 69` (the oracle-territory count: EXP-097's measured `69` boards with an
    exact candidate among eight rows of this same alphabet, a committed lower bound on this set's ceiling)
    and `N >= 34` and `F >= 10`;
  - **`margin-carries`** iff `E >= 61` and `N >= 34` and `F >= 10`, where `61 = 34 + ceil(0.75 * 35)` and
    `35 = 69 - 34` is the headroom the committed ceiling implies over the control - three quarters of it;
  - **`margin-partial`** iff `E >= 56` (strictly above EXP-097's measured `55` on one eighth of the
    candidates, so widening the set must not lose boards) and the carry conditions do not all hold;
  - **`margin-refused`** otherwise.
  The oracle-territory and carry conditions are reported separately, so a run that reaches the first but
  not the second cannot be misread as a carry, and one that misses the first is refused as a solution even
  if it keeps improving.
- Cheapest instrument: the three-board smoke run through `scripts/run_bounded.py`
  (`runs/exp098-smoke-job.json`), which exercises the candidate construction, the emitter check, the four
  arms and the verdict arithmetic at ~`30` s; it is a path check and never evidence.
- Cost: no fit and no weights. `446` census and `191` training-mix boards at `64` candidate reads plus the
  stage and granted controls each - `42,042` lattice reads at the `26` ms/read EXP-097 measured, about
  `1,093` s, plus the `70` s reader refit and `~180` s of population construction: `~1,350` s declared.
  Ceiling `--memory-mib 3072 --wall-seconds 3600 --work-items 446`, one thread, CPU.
- Disk: one report JSON - `446` rows of `64` margins, `64` displacements and `64` exact flags, at most
  `8 MiB` declared - and no snapshots, weights or boards. That is inside the `2.34` GiB apparent headroom
  [SPACE_PLAN.md](SPACE_PLAN.md) records against the COMPUTE.md ceiling.
- Predicted outcome, declared before the run: **`margin-partial`, `56 <= E <= 60`.** EXP-097 converted `55`
  of the `69` boards its eight-candidate set could reach (`0.797`), so more candidates should not lose
  boards; but the same statistic must now separate the right row from `56` more near-ties, and at eight
  candidates it matched the exact choice on only `0.123` of boards, so the expectation is above `55` and
  short of the `61` carry bar. A miss either way is recorded as a miss.
- Replaces: nothing. It is the step EXP-097's own record priced, and EXP-097 is neither re-run nor edited.

- **Result (`runs/exp098-score-r1-job.json` `passed`, exit `0`, report `runs/exp098/report-r1.json`):
  `margin-refused` - the whole alphabet offers the confidence decision no board the eight did not.**
  Control reproduced exactly (`34` stage, `301`
  granted, `446` boards). Choosing among all `64` alphabet classes by the
  reader's mean `|logit|` read `55` of `446` exact boards at
  `2.313404` cells, `+21` over the stage and no change against EXP-097's eight-candidate `55`, with `55` near and
  `0` far; the carry bars were `61`/`34`/`10`, the
  partial floor `56` and the oracle-territory bar `69` (missed). The
  set's ceiling, measured here directly for the first time by reading every class, is `69` of
  `446` boards - the same `69` the eight rows reached, so the other `56` classes add
  no exact board - with `17` boards offering two or more, and
  `1` of `195` far boards offering one. The nearest-class oracle's committed
  `67` under-counts because the nearest class under the alphabet metric is not always exact. The
  statistic's margin gap is `+4.819078` (`11.498178` exact against
  `6.679100` wrong), its choice matching the exact one on `0.123`
  of boards, converting `30` onto an exact non-identity class while still choosing identity on
  `131`. Emitter agreement with EXP-094's scalar reference:
  `1024` pairs, maximum absolute difference
  `0.000e+00`, proven before any board was scored.
  Execution at clean head `4aee51f`: refit `69.479` s, scoring
  `466.878` s, `1.26` GiB peak, no fit and no weights. The declared prediction
  (`margin-partial`, `56`-`60`) missed by one board at the floor. Narrative
  `docs/EXP098_ALPHABET_MARGIN.md`, committed copy `docs/exp098-alphabet-margin-r1.json`.
## EXP-099 - the confidence decision over every training lattice: does the far population finally get candidates?

Status: **pre-registered before any EXP-099 receipt exists.** EXP-098 read `64` rows on every census board,
measured that set's ceiling at exactly `69` of `446`, and found `1` of `195` far boards with an exact
candidate: its medoids are k-medoids of the training targets, and no medoid lands on a far board's lattice.
Its record and this card's predecessor name the next step in the same words - the alphabet EXP-096 measured
at its largest, `1,536` rows (identity plus every training target), whose truth-chosen ceiling is `195` of
`446`. This card runs that step and nothing else: same statistic, same population, same reader, wider set.

**Which committed records justify it, and what the refused forms rule out.**

- EXP-096 (`grid-refused`) measured the alphabet ladder on this population: `34` at `K = 16`, `67` at
  `K = 64`, `49` at `K = 256`, `195` at `K = 1535`. The largest alphabet is the only one that reaches the
  far boards, and its `195` is a truth-chosen ceiling - it says what the representation is worth if the
  right row were chosen, not that any signal can choose it.
- EXP-097 (`margin-partial`) and EXP-098 (`margin-refused`) measured the confidence statistic at two
  reaches - eight declared rows (`55` of `446`, `+21` over the stage, all near) and all `64` medoids (`55`
  again, ceiling `69`, `1` far board reachable). Together they fix the object: the statistic is not the
  binding term at `64` rows, the alphabet's **coverage** is. This card moves coverage to its measured
  maximum and keeps the statistic identical.
- **What EXP-096 rules out:** a *trained classifier* over the alphabet (it returned the stage's `34` and
  chose identity on `420` of `446`) and any claim that a bigger alphabet or longer schedule on that
  selector helps. This card trains nothing.
- **What EXP-097 rules out:** a decision over a hand-picked subset. It is exactly why this card does not
  choose eight or sixty-four rows on any prior, frequency or otherwise - all `1,536` are read on every
  board.
- **What EXP-098 rules out:** the reading that `64` medoids are enough, and the shortcut of trusting a
  nearest-class arm: reading every class showed the medoid set's ceiling is `69`, while a nearest-class
  oracle of the same set had read `67`. This card measures its own ceiling the same way, by reading every
  row, and carries no oracle number into the verdict.
- EXP-013 refused candidate re-ranking by the read's own predicted response and EXP-039 refused per-board
  self-consistency of that response: nothing here compares predicted states, imposes a joint constraint, or
  uses a prediction as a criterion. The decision is the magnitude of each read's own margin.
- EXP-037 refused a per-client constant and EXP-038 a cross-board regression: nothing is fitted or
  transferred; each decision comes from that board's own reads.

- Question: with every training lattice as a candidate, does the reader's confidence choose the exact one
  on enough boards to clear the declared margin over the `34`-board stage - and does the far population,
  `0` of `195` at the stage, finally get decided rather than merely offered?
- Population: EXP-083/085/090/096/097/098's `446`-board development census (first `200` development groups,
  three views, `CHANNEL_SEED`, `SPACE`, full known mask) and the `191`-board training-mix slice (last `64`
  training groups, same construction). Reader refit from `runs/exp094/cache/read.npz`; candidates are all
  `1,536` rows of `runs/exp096/cache/alphabet.npz` (`classes_1535`, row `0` the identity). No board, view or
  row is added or removed, and `labels` is used only to report frequencies.
- Admission: numeric, checked before the census is spent. The stage arm must read `34` and the granted arm
  `301` of `446` boards, else `control-diverges` and void. The vectorised emitter must agree with EXP-094's
  scalar `displacement` on at least `400` sampled (board, class) pairs with `max |difference| < 1e-9`; the
  cached-module read-out must agree with the committed `channel.apply_mlp` on the first scored board's
  features with `max |difference| < 1e-5` (the pricing probe measured `0.0`); otherwise the run stops before
  scoring. The set's own ceiling must be `>= 195` once measured, since EXP-096's truth-chosen arm read `195`
  for this alphabet and that arm chooses from these rows.
- Kill: with `E` the chosen arm's exact boards, `N` its near exact boards (stage displacement `<= 0.25`
  cells, `251` boards) and `F` its far ones (`195` boards):
  - **`control-diverges`** unless the stage arm reads `34` and the granted arm `301` of `446` boards;
  - **`margin-oracle`** iff `E >= 155` and `N >= 34` and `F >= 10`, where `155 = 34 + ceil(0.75 * 161)` and
    `161 = 195 - 34` is the headroom EXP-096's committed truth-chosen ceiling implies;
  - **`margin-carries`** iff `E >= 115` and `N >= 34` and `F >= 10`, where `115 = 34 + ceil(0.5 * 161)` -
    half of the committed headroom, so a carry means the wider set is genuinely being used and the far
    population is decided;
  - **`margin-partial`** iff `E >= 70` (strictly above EXP-098's measured `69`-board ceiling, so the wider
    alphabet must add reach) and the carry conditions do not all hold;
  - **`margin-refused`** otherwise.
  The oracle and carry conditions are reported separately from the partial floor, so a run that adds reach
  without deciding far boards cannot be read as either a carry or a failure.
- Cheapest instrument: the three-board smoke run through `scripts/run_bounded.py`
  (`runs/exp099-smoke-job.json`) at the same `1,536` rows, ~`95` s including the reader refit; it is a path
  check and never evidence. The pricing probe (`runs/exp099-probe-job.json`, one board, `400` rows) measured
  the cadence below and is cited for cost only.
- Cost: no fit and no weights. `978,816` lattice reads (`446 x 1,536` census, `191 x 1,536` warm) at the
  measured `2.828` ms of features plus `0.202` ms of cached read-out per read - `2,964.6` s projected -
  plus the `68` s reader refit and `~180` s of population construction: `~3,215` s, about `54` minutes.
  Declared ceiling `--memory-mib 3072 --wall-seconds 5400 --work-items 446`, one thread, CPU. If it exceeds
  the wall the receipt is recorded as failed and the step is re-entered only with a cheaper declared
  instrument, not by extending the ceiling in place.
- Disk: one report JSON with per-board summaries (no per-candidate arrays), at most `4 MiB` declared, and
  no snapshots, weights or boards. Inside the `2.34` GiB apparent headroom [SPACE_PLAN.md](SPACE_PLAN.md)
  records.
- Predicted outcome, declared before the run: **`margin-partial`, `70 <= E <= 114`.** The reachable set
  grows from `69` to `195`, so the count should exceed `69`; but the statistic captured `0.797` of the
  `64`-row ceiling by choosing among `64` near-ties, and `1,536` rows turn every choice into a much finer
  tie, so half the committed headroom is the optimistic end of the plausible range. A miss either way is
  recorded as a miss.
- Replaces: nothing. EXP-096, EXP-097 and EXP-098 are cited, not re-run or edited.

- **Result (`runs/exp099-score-r1-job.json` `passed`, exit `0`, report `runs/exp099/report-r1.json`):
  `margin-refused` - the alphabet's coverage arrives and the confidence decision collapses.**
  Control reproduced exactly (`34` stage, `301`
  granted, `446` boards). Choosing among all `1536` alphabet rows by the reader's
  mean `|logit|` read `3` of `446` exact boards at `7.635197`
  cells - `-31` against the stage, so `31` boards **below** the control - with
  `2` near and `1` far, against the `115` /
  `34` / `10` carry bars, the `70` floor and the `155`
  oracle-territory bar (missed). Coverage is not the limit here: `283` of
  `446` boards have an exact row (`256` with two or
  more, `38` far) and the nearest-row arm reads `195`, reproducing EXP-096's
  `195`. The margin statistics name the mechanism: mean margin `11.575224` over
  `10255` exact reads against `8.773122` over `674801` wrong
  ones, yet the argmax is exact on `0.007` of boards, coincides with the
  nearest row on `0.002`, never chooses identity (`0` of
  `446`), and lands at `7.635197` cells on average with `432` of `446` choices
  (`0.969`) more than `2` cells off - a lattice that falls off the board predicts an empty grid
  with very large logits and wins the argmax. Both agreements were proven before scoring: emitter
  `48` pairs at
  `0.000e+00`, cached read-out
  `200` logits at
  `0.000e+00`. Execution at clean head `daef830`: refit
  `69.285` s, scoring `3653.669` s inside the declared `5,400` s
  ceiling, `0.98` GiB peak, no fit and no weights. The declared prediction (`margin-partial`,
  `70`-`114`) missed in the opposite direction. Narrative
  `docs/EXP099_ROWSET_MARGIN.md`, committed copy `docs/exp099-rowset-margin-r1.json`.
## EXP-100 - the predicted row, not the margin: a content-conditioned decision that conditions on *what* the read predicts

Status: **pre-registered before any EXP-100 receipt exists.** EXP-099 read all `1,536` rows of EXP-096's
alphabet, measured that `283` of `446` boards have an exact candidate (`38` of `195` far) with the
nearest-row arm at `195`, and then measured the `|logit|`-magnitude decision collapsing to `3` of `446` -
`31` boards **below** the stage - because a lattice that lands off the board predicts an almost empty grid
with very large logits, and a margin cannot tell that certainty from being right. Its record names the next
signal in one phrase: one that normalises for **what** the read predicts rather than only the size of its
margin. This card implements exactly that and nothing else.

### Why this is not a rerun of EXP-096, EXP-097, EXP-098 or EXP-099

- **Not EXP-096** (`grid-refused`): that card trained a pixel classifier over the alphabet and it returned
  the stage's own `34` boards, choosing identity on `420` of `446`. This card trains nothing, and its
  criterion is not a learned function of the pixels.
- **Not EXP-097 or EXP-098** (`margin-partial`, `margin-refused`): both selected by the *magnitude* of the
  reader's margin over `8` then `64` candidate rows. This card's statistic contains no `|logit|` and no
  threshold on confidence at all; the argmax is over agreement of the *predicted occupancy pattern* with a
  training-split population prior.
- **Not EXP-099** (`margin-refused`, `3` of `446` at `1,536` rows): the same reach, a different criterion.
  EXP-099's failure mode is this card's premise - the quantity it maximised grows when the prediction is
  empty - so a criterion that ignores magnitude entirely is the direct test of whether the content carries
  the selection information the magnitude destroyed.
- **Not EXP-013, not EXP-039.** EXP-013 refused candidate re-ranking by the read's own *predicted response*
  compared against a target-like quantity, and EXP-039 refused the per-board *self-consistency* of the
  predictions - one prediction of a board checked against another prediction of the same board. This card
  does neither: every candidate is scored against one fixed vector measured on the **training split only**
  before the run (`read.npz`'s `fit_labels`, the occupancy labels the reader was fitted on, `38,400`
  entries = `192` boards x `200` cells), and no candidate's prediction is compared with another candidate's
  prediction on the same board. There is no joint constraint for the predictions to satisfy and no target
  lattice is consulted.

**Which committed records justify the mechanism.**

- EXP-099's census: `283` exact-candidate boards, `38` far, nearest-row arm `195`, and the measured collapse
  of the magnitude rule to `3` with `0.968` of its choices more than `2` cells off - the failure this card
  answers.
- EXP-096's truth-chosen reading of `195` for this alphabet: the order of magnitude a real selection signal
  would have to reach, and the reason the bars below use `195` rather than the larger measured `283`.
- EXP-094 and EXP-095 fix the population, the reader, the census protocol and the granted-lattice control
  this card reuses unchanged, so its arms are comparable to every frame arm since EXP-094.
- The training-split priors rule in DIRECTION: a population-level prior fitted on the training split only is
  admissible supervision; this card uses exactly one, `fit_labels`, and reads it from the committed cache.

- Question: with the reach EXP-099 measured (`283` exact-candidate boards, `38` far), does a decision that
  uses only the **content** of each candidate's predicted row - its agreement with the training population's
  per-cell occupancy prior - choose exact lattices on more boards than the `34`-board stage, by the declared
  margin, and reach the oracle-territory threshold?
- Population: EXP-083/085/090/096/097/098/099's `446`-board development census (first `200` development
  groups, three views, `CHANNEL_SEED`, `SPACE`, full known mask) and the `191`-board training-mix slice (last
  `64` training groups, same construction). Reader refit from `runs/exp094/cache/read.npz`. Candidates: all
  `1,536` rows of `runs/exp096/cache/alphabet.npz` (`classes_1535`, row `0` the identity). Prior: the
  per-cell mean of `read.npz`'s `fit_labels` reshaped to `192 x 200`, computed once before scoring and
  recorded in the report; no census or training-mix board enters it.
- Admission: numeric, checked before the census is spent. The stage arm must read `34` and the granted arm
  `301` of `446` boards, else `control-diverges` and void. The vectorised `class_displacements` must agree
  with EXP-094's scalar `displacement` on at least `400` sampled pairs with `max |difference| < 1e-9`, and the
  cached read-out must agree with the committed `channel.apply_mlp` on the first scored board's `100` logits
  with `max |difference| < 1e-5`, else the run stops before scoring.

  **Second pre-run correction, before any EXP-100 receipt that scores a board:** the shape clauses
  above first read `384` boards x `100` cells, from treating the reader's board as ten by ten. The
  reader's cell count is `200` (ten wide, twenty tall), so the prior is `192` boards x `200` cells and
  `200` values; the three-board smoke printed `192` and `200`. The smoke scored no census board, so the
  correction is recorded here rather than after a scored run. The prior must be a proper per-cell
  frequency vector: `200` values, every one in `[0, 1)`, mean in `(0.10, 0.20)` - the cached `fit_labels`
  mean is `0.146823` and the cells the training split never occupies keep a prior of exactly `0`.
  **Pre-run correction, before any EXP-100 receipt that scores a board:** this clause first read `(0, 1)`,
  and the three-board smoke's prior check returned a minimum of `0.0` - the top rows of a tetris stack are
  never occupied - so the admitted range is corrected here rather than after a scored run. The smoke
  scored no census board and its receipt is a path check. The measured set ceiling must be `>= 195`, EXP-096's truth-chosen reading for this
  alphabet.
- Kill: with `E` the chosen arm's exact boards, `N` its near exact boards (stage displacement `<= 0.25`
  cells, `251` boards) and `F` its far ones (`195` boards):
  - **`control-diverges`** unless the stage arm reads `34` and the granted arm `301` of `446` boards;
  - **`content-oracle`** iff `E >= 155` and `N >= 34` and `F >= 10`, where `155 = 34 + ceil(0.75 * 161)` and
    `161 = 195 - 34` is the headroom EXP-096's committed truth-chosen reading implies;
  - **`content-carries`** iff `E >= 115` and `N >= 34` and `F >= 10`, where `115 = 34 + ceil(0.5 * 161)` -
    the same half-headroom bar EXP-099 was scored against, so the two signals are compared on one arithmetic;
  - **`content-partial`** iff `E >= 70` (strictly above EXP-098's measured `69`-board ceiling, i.e. the
    content signal decides boards the magnitude family never could) and the carry conditions do not all hold;
  - **`content-refused`** otherwise.
  The verdict vocabulary is `content-*`, distinct from `margin-*`, so no reader can confuse this record with
  the refused family's.
- Cheapest instrument: the three-board smoke run through `scripts/run_bounded.py`
  (`runs/exp100-smoke-job.json`), ~`105` s at the same reach; a path check, never evidence.
- Cost: no fit and no weights. One read of each of the `1,536` rows on `446` census and `191` training-mix
  boards - `978,816` reads - at the cadence EXP-099's pricing probe measured
  (`runs/exp099-probe-job.json`: `2.828` ms of features plus `0.202` ms of cached read-out per read,
  `2,964.6` s projected) plus the `68` s reader refit and `~180` s of population construction: `~3,215` s.
  Declared ceiling `--memory-mib 3072 --wall-seconds 5400 --work-items 446`, one thread, CPU. If it exceeds
  the wall the receipt is recorded as failed and the step is re-entered only with a cheaper declared
  instrument, never by extending the ceiling in place.
- Disk: one report JSON with per-board summaries (no per-candidate arrays) and one `100`-value prior, at most
  `4 MiB` declared, no snapshots or weights. Inside the `2.34` GiB apparent headroom
  [SPACE_PLAN.md](SPACE_PLAN.md) records.
- Predicted outcome, declared before the run: **`content-refused`, `E <= 69`.** The prior is a per-cell
  average over `192` training boards, so it describes the typical board's occupancy profile and not this
  board's: a candidate whose prediction matches the profile can be exact, but many wrong lattices predict
  the same profile equally well, and the tie-break is the lower index with the identity first - which floors
  the arm near the stage's `34` rather than lifting it. A miss either way is recorded as a miss.
- Replaces: nothing. EXP-096 to EXP-099 are cited, not re-run or edited.

- **Result (`runs/exp100-score-r1-job.json` `passed`, exit `0`, report `runs/exp100/report-r1.json`):
  `content-refused`, and the arm lands `34` boards below the stage.** Control reproduced exactly (`34`
  stage, `301` granted, `446` boards). Choosing among all `1536` rows by the predicted
  occupancy's mean absolute distance from a `192`-board training-split prior - no `|logit|` in
  the decision - read `0` of `446` exact boards at `24.333734` cells against the
  stage's `1.954009`, with error `0.176637` against `0.126491`, `0`
  near and `0` far against the `115` / `34` / `10`
  bars, the `70` floor and the `155` oracle bar (missed). Reach is present
  and re-measured exactly - `283` of `446` boards (`38` far), nearest
  row `195` - so the decision converted `0.000` of it. The statistic's own numbers give the
  reason: a thresholded prediction is binary and the mean-absolute optimum against a prior of mean
  `0.146823` is its `0.5`-binarisation, fill `0.069821`, so the criterion selects predictions
  emptier than any real board (`0.207960` true fill) and a lattice `24.333734` cells off;
  `1.738` candidates tie at best on average (max `157`) and the decision visits `136`
  distinct rows, so this is not tie-breaking but the criterion. The training-mix slice is the only place it
  beats the stage (`20` of `191` against `4`), still below the nearest row's
  `195`. All three checks were proven before scoring: emitter
  `48` pairs at `0.000e+00`,
  cached read-out `200` logits at
  `0.000e+00`, prior range `[0.000000, 0.822917]`
  mean `0.146823`. Execution at clean head `0f494f1`: refit `69.313` s, scoring
  `3513.458` s inside the declared `5,400` s, `0.99` GiB peak, no fit and no weights.
  The card's `400`-pair emitter clause was met on only `48` pairs inside
  the scored run and was proven separately at `400` pairs, max |difference| `0.0`, in
  `runs/exp100-check-r3-job.json` (`passed`, `git_dirty: false`); no scored number depends on it. The declared prediction (`content-refused`, `E <= 69`) held. Narrative
  `docs/EXP100_PRIOR_CONTENT.md`, committed copy `docs/exp100-prior-content-r1.json`.
## EXP-101 - evidence the candidate's own output does not contain: the predicted row against the observed pixels at that candidate's own cells

Status: **pre-registered before any EXP-101 receipt that scores a board exists.** EXP-100 closed the second
of the two content forms the record had named and said what the next one has to be: a decision that adds
evidence the candidate's own output does not contain. This card implements the one form the record leaves
open - for each candidate lattice, measure the board's own pixels **at that candidate's own cells** and ask
whether the read's predicted row sits where those pixels show occupancy - and nothing else.

### Why this is not a rerun or a variant of EXP-096, EXP-097, EXP-098, EXP-099 or EXP-100

- **No `|logit|` term, anywhere.** The reader's logits are used once, through their sign at `0`, to say which
  of the board's known cells the candidate predicts occupied. No margin, no confidence, no threshold on
  magnitude enters the statistic. EXP-097 (`55` of `446`), EXP-098 (`55`, ceiling `69`) and EXP-099 (`3`) all
  ranked by that magnitude and are the family this card does not touch.
- **The predicted row is never compared with another prediction.** EXP-100 ranked a candidate's predicted
  occupancy against a training-split *prior* - a second frequency vector, not this board's evidence - and read
  `0` of `446` at `24.333734` cells because the mean-absolute optimum against a frequency is its bare
  `0.5`-binarisation (fill `0.069821` against the boards' `0.207960`). This card compares the prediction with
  **observed input pixels of the board being decided**, sampled at the candidate's own cells, so its reward
  cannot be satisfied by emptiness: an empty prediction leaves nothing on ink and scores zero separation.
- **It is not EXP-039's refused self-consistency.** EXP-039 refused a per-board constraint in which one
  prediction of a board was checked against another prediction of the same board. Here there is one prediction
  per candidate and one *observation*; the observation is the input image, not a model output, and no pair of
  predictions is ever compared.
- **It is not EXP-096's discrete grid frame.** That card trained a pixel classifier over the alphabet and
  returned the stage's own exact set (`34` of `446`, identity on `420`). This card trains nothing, fits
  nothing and has no parameters: the evidence is a declared deterministic per-cell statistic of the board's
  grey levels in the cell's own frame, labelled an instrument, and the decision is an argmax over candidates.
- **It is not EXP-013.** EXP-013 refused re-ranking by the read's own predicted response against a
  target-like quantity; the quantity here is neither target-derived nor model-derived.
- **It is not a margin arm at a new reach.** The reach is the same `1,536` rows EXP-099 and EXP-100 measured,
  so the three signals are compared on one population, one alphabet and one reader.

**Which committed records justify the mechanism.**

- EXP-099's census: `283` of `446` boards have an exact candidate (`256` with two or more), `38` of the `195`
  far boards carry one, and the nearest-row arm reads `195`. The information is in the set; what failed was
  every ranking of it by output.
- EXP-096's truth-chosen reading of `195` for this alphabet, which is what the bars below are built on.
- EXP-094 and EXP-095 fix the population, the reader, the census protocol and the granted-lattice control that
  this card reuses unchanged.
- EXP-100's record states the open form in its own words: per-candidate consistency between the prediction and
  the pixels at that candidate's own cells, the one content form EXP-039 does not cover.

- Question: with the reach EXP-099 measured and the two output-ranked signals refused, does a decision that
  adds evidence the candidate's output does not contain - the board's own pixels at the candidate's own cells -
  choose exact lattices on more boards than the `34`-board stage, by the declared margin?
- Population: EXP-083/085/090/096/097/098/099/100's `446`-board development census (first `200` development
  groups, three views, `CHANNEL_SEED`, `SPACE`, full known mask) and the `191`-board training-mix slice (last
  `64` training groups, same construction). Reader refit from `runs/exp094/cache/read.npz`. Candidates: all
  `1,536` rows of `runs/exp096/cache/alphabet.npz` (`classes_1535`, row `0` the identity). No prior, no fit: the
  only fixed quantity is the sampling grid declared below, and it is not fitted to any label.
- Admission: numeric, checked before the census is spent.
  1. The stage arm must read `34` and the granted arm `301` of `446` boards, else `control-diverges` and void.
  2. The vectorised `class_displacements` must agree with EXP-094's scalar `displacement` on at least `400`
     sampled pairs (`50` boards x `8` rows) with `max |difference| < 1e-9`, proven inside this receipt.
  3. The cached read-out must equal the committed `channel.apply_mlp` on the first scored board's `200`
     logits with `max |difference| < 1e-5`, proven inside this receipt.
  4. **The sampling itself is checked:** for the first scored board, recomputing the per-cell evidence with the
     lattice's origin shifted by exactly one `u` must reproduce the original values on at least `90%` of the
     non-border cells with median absolute difference `< 1e-9`. A sampler that mis-indexes would pass a naive
     determinism check and fail this one.
  5. The measured set ceiling must be `>= 195`, EXP-096's truth-chosen reading for this alphabet.
  Any failure stops the run before a board is scored.

  **Pre-run correction, before any EXP-101 receipt that scores a board:** the statistic's `centre` and
  `spread` were first taken over the candidate's own `200` cells. That makes the quantity
  lattice-dependent, and its own translation check refuses it (`180` compared cells, share identical
  `0.0`, median difference `0.1037`), because the shifted lattice normalises by a different
  population. They are now the prepared raster's grey median and MAD, measured once per board, and the
  check compares identical pixel samples: share identical `1.0`, median difference `0.0`. The smoke that
  found it (`runs/exp101-smoke-job.json`, failed on this check) scored no board and is retained; the
  passing smoke (`runs/exp101-smoke-r2-job.json`) proves the corrected form.
- Statistic, declared exactly: for a candidate lattice `L` and the board's raster, sample the grey level at a
  `3 x 3` grid inside each cell (`a, b` in `0.2 .. 0.8`, nearest pixel), average it per cell, take
  `evidence(c) = |grey(c) - centre| / (spread + 1e-9)`, where `centre` and `spread` are the prepared
  raster's grey median and MAD **measured once per board** - a board-relative, theme-agnostic measure
  of how unlike the board's typical pixel each cell looks - and score
  `agreement(L) = mean(evidence over predicted-occupied known cells) - mean(evidence over predicted-empty
  known cells)`. The decision is the largest `agreement`; ties go to the lower candidate index, identity first.
  Both terms are observations and predictions of the *same* candidate at the *same* cells, so no candidate is
  compared with another.
- Kill: with `E` the chosen arm's exact boards, `N` its near exact boards (stage displacement `<= 0.25` cells,
  `251` boards) and `F` its far ones (`195` boards):
  - **`control-diverges`** unless the stage arm reads `34` and the granted arm `301` of `446` boards;
  - **`pixel-oracle`** iff `E >= 155` and `N >= 34` and `F >= 10`, where `155 = 34 + ceil(0.75 * 161)`;
  - **`pixel-carries`** iff `E >= 115` and `N >= 34` and `F >= 10`, where `115 = 34 + ceil(0.5 * 161)` and
    `161 = 195 - 34` is the headroom EXP-096's committed truth-chosen reading implies;
  - **`pixel-partial`** iff `E >= 70` - strictly above EXP-098's measured `69`-board ceiling - and the carry
    conditions do not all hold;
  - **`pixel-refused`** otherwise. The vocabulary is `pixel-*`, distinct from `margin-*` and `content-*`.
- Cheapest instrument: the three-board smoke run through `scripts/run_bounded.py`
  (`runs/exp101-smoke-job.json`), ~`110` s at the same reach; a path check, never evidence.
- Cost: no fit and no weights. One read of each of the `1,536` rows on `446` census and `191` training-mix
  boards - `978,816` reads - plus the per-cell sampling, priced by this card's own probe
  (`runs/exp101-probe-job.json`: `2.6537` ms of features, `0.3041` ms of read-out and `0.1867` ms of cell
  evidence per candidate, `3.1446` ms in total, `3,076.7` s for the reads, `3,326.7` s including the `70` s
  reader refit and `~180` s of population construction). Declared ceiling
  `--memory-mib 3072 --wall-seconds 5400 --work-items 446`, one thread, CPU. If the run exceeds the wall the
  receipt is recorded as failed and the step re-enters only with a cheaper declared instrument, never by
  extending the ceiling in place.
- Disk: one report JSON with per-board summaries (no per-candidate arrays) and no weights, at most `4 MiB`
  declared, inside the headroom [SPACE_PLAN.md](SPACE_PLAN.md) records.
- Predicted outcome, declared before the run: **`pixel-partial`, `70 <= E <= 114`.** The evidence is measured
  at the candidate's own cells, so a lattice displaced by a cell or more puts its predicted occupied cells on
  the board's empty background and loses the separation the right lattice keeps - which is why this signal can
  move the stage where a prior and a margin could not. It should not reach the carry bar: the prediction is
  thresholded, so a candidate whose occupied set is small and lands on the inkiest cells can still score well,
  and at `1,536` near-duplicate rows many candidates share that property. A miss either way is recorded as one.
- Replaces: nothing. EXP-096 to EXP-100 are cited, not re-run or edited.

- **Result (`runs/exp101-score-r1-job.json` `passed`, exit `0`, report `runs/exp101/report-r1.json`):
  `pixel-refused`.** Control reproduced exactly (`34` stage, `301` granted, `446` boards).
  Choosing among all `1536` rows by the board's own pixels at each candidate's own cells - predicted-
  occupied cells' evidence minus predicted-empty cells', logits used only through their sign - read
  `2` of `446` exact boards at `8.840716` cells against the stage's
  `1.954009`, error `0.266435` against `0.126491`, `2` near
  and `0` far against the `115` / `34` / `10` bars, the
  `70` floor and the `155` oracle bar (missed); `-32` against the
  stage. Reach re-measured exactly: `283` of `446` boards (`38` far),
  nearest row `195`, so the decision converts `0.007` of it. The statistic's own numbers:
  chosen agreement `10.153415` against the stage's `6.202085`, `1.000` candidates
  tied at best on average (max `1`), `159` distinct rows visited, chosen fill
  `0.224462` against the boards' `0.207960`; training-mix `3` of `191`
  against the stage's `4`. Admissions proven inside the receipt: emitter
  `400` pairs at `0.000e+00`,
  read-out `200` logits at
  `0.000e+00`, sampling `180` cells at
  share identical `1.000`. Execution at clean head `5312e1f`: refit
  `70.746` s, scoring `3618.972` s inside the declared `5,400` s,
  `0.98` GiB peak, no fit. The declared prediction (`pixel-partial`, `70 <= E <= 114`)
  missed. Narrative `docs/EXP101_CELL_AGREEMENT.md`, committed copy
  `docs/exp101-cell-agreement-r1.json`.
## EXP-102 - the read that feeds a selector: exact support decoding of the granted-lattice read

Status: **pre-registered before any EXP-102 receipt that scores a board exists.** EXP-101 closed every ranking
of the alphabet and named the one priced step it left open: not another score over candidates, but the read
that produces them - direction B, constrained decoding toward the support requirement. This card measures
exactly that and nothing else.

### What is different here: the output of the read changes, and no candidate is ranked

- **No candidate lattice is scorable in this card.** The arm reads the board at the **granted** lattice only -
  one lattice per board, the truth lattice every read in this programme has been scored at - and the candidate
  alphabet of EXP-096 to EXP-101 is not loaded, not sampled and not ranked. There is no argmax over rows, no
  score per candidate, and no selection of any kind.
- **The change is in what the read outputs.** The standing read thresholds its per-cell logits at zero. This
  card decodes the same logits at the same lattice under the corpus support invariant with EXP-082's
  committed broken-profile dynamic program, imported unchanged, and asks how many boards the read then gets
  exactly right. Same reader, same pixels, same lattice, different output rule.
- **What this is not.** It is not EXP-082's arm: that card decoded the held-out checkpoint's margins on `15`
  held-out boards and the `28` certified probe boards and read `0` exact. This card decodes the *stage-era
  pinned reader* on the `446`-board census at the granted lattice, where the thresholded read already reads
  `301` exact boards, and its bars are built from that baseline. It does not re-run, re-derive or re-quote
  EXP-082's numbers; it imports its decoder and cites its validity gates.

### What EXP-096, EXP-097, EXP-098, EXP-099, EXP-100 and EXP-101 rule out, by name and number

- **EXP-096 (`grid-refused`, `34` of `446`):** a learned pixel classifier over a declared lattice alphabet
  read exactly the stage's own exact set. Refused: learning a selector over the alphabet.
- **EXP-097 (`margin-partial`, `55` of `446`):** the reader's confidence over `8` candidate rows.
- **EXP-098 (`margin-refused`, `55` of `446`, measured `64`-class ceiling `69`):** the same statistic over
  the `64` medoids.
- **EXP-099 (`margin-refused`, `3` of `446`):** the same statistic over all `1,536` rows, `31` boards below
  the stage, while that alphabet measured `283` reachable boards with `38` far and a nearest-row arm at
  `195`. Refused: the whole `|logit|`-magnitude family at reaches `8`, `64` and `1,536`.
- **EXP-100 (`content-refused`, `0` of `446`):** a candidate's predicted occupancy scored against a
  training-split prior; the mean-absolute optimum against a frequency is its bare binarisation.
- **EXP-101 (`pixel-refused`, `2` of `446`):** a candidate's predicted row scored against the board's own
  pixels at that candidate's own cells. Refused: ranking by prediction-versus-observation, and with it every
  ranking tried since EXP-096.
- **Therefore** the population this card measures is not a candidate set. If the constrained read lifts the
  granted-lattice exact count, the selector problem changes shape - there is more exact output to select from
  - and that is precisely the lever EXP-101's record prices. If it does not, direction B's constrained-
  decoding half is refused and the fit-population half is what remains.

- Question: with the reader, the population, the lattice and the census protocol unchanged, does decoding the
  granted-lattice margins under the corpus support invariant instead of thresholding them at zero read more
  than the `301` exact boards the thresholded read reads on the same `446` boards, and by how much against the
  committed support requirement?
- Population: EXP-083/085/090/096/097/098/099/100/101's `446`-board development census (first `200`
  development groups, three views, `CHANNEL_SEED`, `SPACE`, full known mask) and the `191`-board training-mix
  slice (last `64` training groups, same construction). Reader refit from `runs/exp094/cache/read.npz`. Every
  board is read at its **granted** lattice (plus the stage lattice for the control), so no alphabet is
  consulted.
- Admission: numeric, checked before any board's decode is believed.
  1. The stage arm must read `34` and the granted thresholded arm `301` of `446` boards, else
     `control-diverges` and void. Both are computed in this run by the EXP-094 census protocol; neither is
     copied.
  2. **The truths must be decodable at all:** every one of the `446` census truth boards must satisfy the
     support invariant, else `read-void` - a decode cannot return an unsupported board, so a board whose truth
     is unsupported could never be read exactly at this lattice.
  3. **The decoder must be proven on this population before it is believed:** with margins fixed at `+12` on
     each known occupied cell and `-12` on each known empty cell, the decode must return the truth on **all
     `446` census boards**. This is EXP-082's own validity gate, applied to this population, and it is the
     instrument that separates "the constraint set is wrong" from "the read is wrong".
  4. The vectorised `class_displacements` must agree with EXP-094's scalar `displacement` on at least `400`
     sampled pairs (`50` boards x `8` rows) with `max |difference| < 1e-9`, proven inside this receipt.
  5. The cached read-out must equal the committed `channel.apply_mlp` on the first scored board's `200`
     logits with `max |difference| < 1e-5`, proven inside this receipt.
  Any failure stops the run before a board is counted.
- Kill: with `E` the constrained arm's exact boards of `446`, `e_c` its per-cell error, `L` the same run's
  thresholded granted-lattice per-cell error, and the near (`251`) and far (`195`) split by the stage's
  displacement:
  - **`control-diverges`** unless the stage arm reads `34` and the thresholded granted arm `301`;
  - **`read-void`** if any census truth is unsupported or the replay gate fails on any board;
  - **`read-oracle`** iff `E >= 369` and `e_c <= 0.000871`. The oracle bar is committed arithmetic, not a
    preference: the support-invariant requirement the record carries is `0.000871` per-cell error
    ([EXACTNESS_ARITHMETIC.md](EXACTNESS_ARITHMETIC.md) section 1), which over `446 x 200 = 89,200` cells
    admits at most `77` wrong cells, and a board with any wrong cell is not exact, so at least
    `446 - 77 = 369` boards must be exact if the requirement is met;
  - **`read-carries`** iff `E >= 335` and `e_c < L`, where `335 = 301 + ceil(0.5 * 68)` and `68 = 369 - 301`
    is the distance from this run's own thresholded baseline to that requirement;
  - **`read-partial`** iff `E >= 308` and `e_c < L`, where `308 = 301 + ceil(0.10 * 68)`;
  - **`read-refused`** otherwise. The vocabulary is `read-*`, distinct from `margin-*`, `content-*` and
    `pixel-*`.
- Cheapest instrument: the three-board smoke run through `scripts/run_bounded.py`
  (`runs/exp102-smoke-job.json`), ~`110` s; a path check, never evidence.

- **Cost-control amendment, before any scored board exists.** The first launched pass
  (`runs/exp102-score-r1-job.json`, retained, still marked `running` because it was killed rather than
  finished) completed the whole `446`-board census decode in `110` s and then stalled in the training-mix
  diagnostic slice: EXP-082's dynamic program's state count grows with board density, and it did not
  finish `191` boards. Since the census is the deciding population and the slice is a diagnostic, the
  cheaper declared instrument is the same census with a bounded diagnostic of `6` training groups
  (`18` boards, `--warm-groups 6`, recorded in the report's `declared` block). No board was scored in the
  aborted pass - it wrote no report - so this is a cost decision on a pass that produced no measurement,
  and it is stated here rather than silently narrowed.
- Cost: no fit and no weights. One refit of the pinned reader, the `446`- and `191`-board construction, two
  reads per board (granted and stage) and one decode plus one truth replay per census board, priced by this
  card's own probe (`runs/exp102-probe-job.json`: `3.83` ms read, `15.1` ms decode and `34.6` ms replay per
  board, `282.1` s projected in total including the refit and construction). Declared ceiling
  `--memory-mib 3072 --wall-seconds 1800 --work-items 446`, one thread, CPU. If the run exceeds the wall the
  receipt is recorded as failed and the step re-enters only with a cheaper declared instrument.
- Disk: one report JSON with per-board summaries and one aggregate per arm, at most `4 MiB` declared, inside
  the headroom [SPACE_PLAN.md](SPACE_PLAN.md) records.
- Predicted outcome, declared before the run: **`read-refused`, `E <= 307`.** EXP-082's card records that
  its constrained decode added no exact board on the population it was built for, and the invariant only
  forbids boards whose components fail to reach the floor: the cells still wrong are the ones the reader is
  confident about, so a support constraint has nothing to correct unless a confident error happens to float
  a component. The probe's boards are consistent with that - their truth replays are exact while most of
  their decoded reads are not. A miss either way is recorded.
- Replaces: nothing. EXP-082 is imported, cited and not edited; EXP-094 to EXP-101 are cited, not re-run.
## EXP-102b - the same read-side decode on the population a decode can actually reach

Status: **pre-registered before any EXP-102b receipt exists.** This card replaces `EXP-102` and is not a
variant of any refused form: it measures the same read-output change EXP-102 measured, on the population the
constraint set allows. EXP-102 was `read-void` by its own admission rule, which required every one of the `446`
census truths to satisfy the support invariant; two do not (`mobile_dark_v4` and `console_tv_v4`), and a decode
that can only return supported boards can never read those two exactly. The voided pass is committed
(`runs/exp102-score-r2-job.json`, `passed`, `git_dirty: false`) and its numbers are the inputs below.

### What is measured, and what is deliberately unchanged

- **The mechanism is unchanged:** EXP-082's committed broken-profile dynamic program, imported unchanged,
  decoding the same reader's granted-lattice margins instead of thresholding them at zero. No fit, no alphabet,
  no candidate row, no ranking.
- **The population is corrected, and only the population:** the arm, its bars, its error and its split are
  scored on the `444` census boards whose truth satisfies the invariant. The control stays on all `446`.
- **What carries over from the voided pass, and why that is not tuning:** `444` reachable boards and a
  thresholded baseline of `300` on them are read from that pass's committed report, and this run recomputes both
  and asserts them before scoring. The bars are arithmetic on those two committed numbers and the committed
  `0.000871` requirement - not a choice made after seeing the arm.
- **Still not a refused form.** EXP-096's learned grid selector, EXP-097/098/099's margin over `8`/`64`/`1,536`
  rows, EXP-100's output-content criterion and EXP-101's prediction-versus-observation criterion all rank
  candidates; this card scores no candidate. Its subject is the read's output rule, which is what EXP-101's
  record priced.

- Question: on the `444` census boards a supported decode can represent, does decoding the granted-lattice
  margins under the support invariant read more exact boards than thresholding the same margins, and by how much
  against the committed requirement?
- Population: the `444` of EXP-083/085/090/096/097/098/099/100/101's `446`-board development census whose truth
  satisfies the support invariant (all `192` known cells, granted lattice), plus the bounded `18`-board
  training-mix diagnostic (`6` groups, the declared cost control of EXP-102). Reader refit from
  `runs/exp094/cache/read.npz`.
- Admission: numeric, checked before any board's decode is believed.
  1. The control must reproduce on all `446` boards: stage `34`, thresholded granted `301`, else
     `control-diverges` and void.
  2. The reachable population must be exactly `444` boards and its thresholded baseline exactly `300` exact
     boards, else `population-diverges` and void.
  3. The replay gate must hold on every reachable board: margins fixed at `+12` on known occupied cells and
     `-12` on known empty cells must decode back to the truth, `448` comparisons over `444` boards with `0`
     failures, else `read-void`.
  4. The vectorised `class_displacements` must agree with EXP-094's scalar `displacement` on at least `400`
     sampled pairs with `max |difference| < 1e-9`, and the cached read-out must equal the committed
     `channel.apply_mlp` on the first scored board's `200` logits with `max |difference| < 1e-5`, both proven
     inside this receipt.
- Kill: with `E` the decode's exact boards of `444`, `e_c` its per-cell error and `L` the thresholded read's
  per-cell error on the same `444` boards, near (`251` boards of the `446`, reported on the reachable subset)
  and far (`195`):
  - **`read-oracle`** iff `E >= 367` and `e_c <= 0.000871`. Arithmetic, not preference: `444` boards x `200`
    cells = `88,800` cells, and `0.000871` of them admits at most `77` wrong cells, so at least
    `444 - 77 = 367` boards must be exact if the committed requirement is met
    ([EXACTNESS_ARITHMETIC.md](EXACTNESS_ARITHMETIC.md) section 1);
  - **`read-carries`** iff `E >= 334` and `e_c < L`, where `334 = 300 + ceil(0.5 * 67)` and
    `67 = 367 - 300`;
  - **`read-partial`** iff `E >= 307` and `e_c < L`, where `307 = 300 + ceil(0.10 * 67)`;
  - **`read-refused`** otherwise.
- Cheapest instrument: the three-board smoke run (`runs/exp102-smoke-r3-job.json`), ~`75` s; a path check.
- Cost: no fit and no weights; one refit, the `446`-board census construction, two reads plus one decode and
  one replay per census board, and the `18`-board diagnostic. The voided pass measured this pass at
  `268.627` s in total including its own refit and construction, so the declared ceiling is
  `--memory-mib 3072 --wall-seconds 1800 --work-items 446`, one thread, CPU. If the run exceeds the wall the
  receipt is recorded as failed and the step re-enters only with a cheaper declared instrument.
- Disk: one report JSON, at most `4 MiB` declared, inside the headroom [SPACE_PLAN.md](SPACE_PLAN.md) records.
- Predicted outcome, declared before the run: **`read-partial`, `307 <= E <= 333`.** This is a confirmation,
  not a blind test, and it says so: the voided pass already measured this arm at `315` of its `444` reachable
  boards with `15` recovered and none broken among them, and its report is committed. What this card adds is a
  pre-registered verdict on the population the requirement is stated over, with the bars fixed before the run
  and the reproduction of both of its inputs asserted. A miss either way is recorded.
- Replaces: `EXP-102` (`read-void`), which stays committed and unedited.

- **Result, EXP-102 (`runs/exp102-score-r2-job.json` `passed`, `git_dirty: false`, report
  `runs/exp102/report-r2.json`): `read-void` by its own admission rule.** The decode itself measured `315`
  of `446` exact against the thresholded `301`,
  recovering `15` boards and breaking `1`, but
  `2` census truths violate the support invariant, so two boards can never
  be decoded exactly and the card's rule voids it. Retained, unedited.
- **Result, EXP-102b (`runs/exp102b-score-r3-job.json` `passed`, exit `0`, report
  `runs/exp102b/report-r3.json`): `read-partial` on the reachable population.** Control reproduced exactly on all
  `446` boards (`34` stage, `301`
  thresholded granted); reachable population `444` with baseline `300` reproduced. The
  decode reads **`315` of `444`** at error `0.003502` against `0.003851`
  (`+15`), `162` near and `153` far against the baseline's
  `156` / `144`, against the `307` /
  `334` / `367` bars and the committed `0.000871` requirement. The exact
  optimum changed `40` boards, recovered `15`, broke `0`, wrong cells `342` ->
  `311`. Replay gate `0` failures on `444`
  boards; emitter `400` pairs and read-out
  `200` logits both at `0.0`. Bounded diagnostic (`18` boards):
  `12` against `11`. Execution at clean head
  `fb5d437`: `265.779` s inside the declared `1,800` s, `0.97` GiB peak, no fit. The declared prediction
  (`read-partial`, `307 <= E <= 333`) held. Narrative
  `docs/EXP102_SUPPORT_DECODE.md`, committed copies `docs/exp102-support-decode-r2.json` and
  `docs/exp102b-support-decode-r3.json`. A first reachable attempt (`runs/exp102b-score-r1-job.json`,
  `passed`, retained) voided itself on a scoping bug in the admission counter: it counted the two unreachable
  boards' replay failures as reachable ones, which the card's clause does not. Fixed before the scored pass;
  its measurement (`315` of `444`,
  `0.003502`) is identical to the pass reported here.
## EXP-103 - the reader fitted on eight times the training population, with the exact decode in place

Status: **pre-registered before any EXP-103 receipt exists.** One correction was made before any scored
board and is disclosed here rather than edited away: the fit population is **`1,535` boards / `307,000`
cells**, not the `1,536` / `307,200` this card first wrote. The count is measured, not chosen - the first
attempt (`runs/exp103-score-r1-job.json`, `failed`, retained, no board scored) built the fit cache and its
admission refused `307,000` against the card's `307,200`; one of the `1,536` views has a granted lattice
that leaves a cell unknown and is dropped, exactly as the committed EXP-083/094 fit builder drops such
views. Every bar, the requirement, the ceiling and the prediction are unchanged: none of them depends on
the fit count. EXP-102/EXP-102b closed the read's output rule:
the granted-lattice read decoded under the support invariant reads `315` of the `444` reachable census boards
at `0.003502` per-cell error, a `read-partial` carry worth `0.224` of the distance to the committed `0.000871`
requirement. Their record prices exactly one next step - the other half of direction B, "a larger fit
population, scored with this decode in place" - and this card is that step. It changes the *reading population*,
not the ranking of any candidate: no alphabet is loaded and no candidate row is scored.

### Where a larger fit population comes from, settled before the fit

The obstacle is not whether data exists but which data is admissible. The three exclusions and how each is
met, with counts measured from the committed sampler (`reader_trial_read._split_groups("v4b")`):

- **No capture is touched.** The fit population is procedural: `sample_case_v4(group, view, "training", SEED,
  space="v4b")` renders the committed client zoo from seeds. The `166` captures (`0/166` admissible) are not
  read, referenced or enumerated anywhere in this card's instrument.
- **No evaluation board enters the fit.** The sampler's training split holds **`6,912`** groups and the
  development split **`1,728`** groups starting at group index **`6,912`**; the two sets are disjoint and the
  receipt asserts `max(fit groups) < min(census groups)` before a board is scored.
- **No support-excluded board is reused as evidence.** EXP-082's invariant constrains what a *decode may
  return*; it says nothing about which boards may be fit. The fit labels are the granted-lattice occupancy the
  corpus declares. On the evaluation side the ceiling stands exactly as EXP-102b measured it: **`444`** of
  `446` census boards are reachable, and the two that are not are named - `development-30268021-v1-
  mobile_dark_v4-v4` (`mobile_dark_v4`) and `development-30268135-v1-console_tv_v4-v4` (`console_tv_v4`).

Sizing arithmetic, all of it prior record plus the split count above:

| | committed read (EXP-083/094 `runs/exp094/cache/read.npz`) | this card's fit |
|---|---|---|
| training groups | `64` (groups `0..63`) | **`512`** (groups `0..511`) |
| boards (three views each) | `192` | **`1,535`** |
| cells at the `200`-cell lattice | `38,400` | **`307,000`** |
| evaluation boards | `446` census, `444` reachable | unchanged |
| overlap with evaluation | none | none, asserted in the receipt |

The enlargement is `8.0x` in boards and cells and consumes `512` of the training split's `6,912` groups;
`6,400` groups remain unpriced. The training-mix diagnostic uses the split's *last* `64` groups (`6,848..6,911`),
which lie outside the fit's `0..511`, so the diagnostic is out-of-fit and, as always, cannot decide anything.

- Question: at the same features, the same `64`-unit MLP, the same seed, the same `2,000` steps, the same
  granted lattice and the same committed decoder, does fitting on `1,536` training-split boards instead of
  `192` read more exact census boards than the `315` of `444` EXP-102b committed?
- Population: fit on training groups `0..511` at three views (`1,536` boards, `307,200` cells); evaluate on the
  same `446`-board development census EXP-083 through EXP-102b used, of which `444` are reachable under the
  support invariant; diagnostics on the training split's last `64` groups (`192` boards).
- Admission: numeric, checked before any census board is believed.
  1. The fit population must be exactly `1,535` boards and `307,000` cells at the committed read's `158`
     feature width, with `max(fit group) < min(census group)`, else `control-diverges`.
  2. The stage control must reproduce on all `446` census boards: `34` exact, else `control-diverges`.
  3. The reachable population must be exactly `444` boards, the two unsupported truths named above, else
     `control-diverges`.
  4. The replay gate must hold on every reachable board: margins fixed at `+12` on known occupied cells and
     `-12` on known empty cells decode back to the truth on all `444` reachable boards, `0` failures,
     else `read103-void`.
  5. The vectorised `class_displacements` must agree with EXP-094's scalar `displacement` on at least `400`
     sampled pairs with `max |difference| < 1e-9`, and the granted decode read-out must equal the committed
     `channel.apply_mlp` on the first scored board's `200` logits with `max |difference| < 1e-5`, both proven
     inside this receipt before scoring.
- Kill: with `E` the enlarged fit's exact boards of `444`, `e_c` its per-cell error and the committed
  EXP-102b decode read as the baseline (`315` exact at `0.003502` per-cell error over the same `444` boards):
  - **`read103-oracle`** iff `E >= 367` and `e_c <= 0.000871`. Arithmetic, not preference: `444` boards x `200`
    cells = `88,800` cells, and `0.000871` of them admits at most `77` wrong cells, so at least
    `444 - 77 = 367` boards must be exact if the committed requirement is met
    ([EXACTNESS_ARITHMETIC.md](EXACTNESS_ARITHMETIC.md) section 1);
  - **`read103-carries`** iff `E >= 341` and `e_c < 0.003502`, where `341 = 315 + ceil(0.5 * 52)` and
    `52 = 367 - 315`;
  - **`read103-partial`** iff `E >= 321` and `e_c < 0.003502`, where `321 = 315 + ceil(0.10 * 52)`;
  - **`read103-refused`** otherwise - including a larger fit that *loses* boards, which is a measurement,
    not a reason to re-run.
  The thresholded read of the *same* enlarged fit is reported beside the arm as the ceiling this fit reaches
  without the decoder (`granted` arm). It attributes the decode's contribution; it is not a bar, and the
  committed `301` of `446` / `300` of `444` stay the historical ceiling it must be read against.
- Cheapest instrument: the three-board, six-board-fit smoke run (`runs/exp103-smoke-r4-job.json`), `6.6` s;
  it already proves the feature-width, separation and emitter paths.
- Cost: one refit and one scored pass, no training of any trunk and no weights beyond the `64`-unit MLP.
  Measured by `runs/exp103-probe-job.json` (report `runs/exp103/cost-probe.json`) on `24` fit boards:
  `0.1146` s/board for the feature path and `0.35` s/board for the fit, projecting `1,535` boards to
  `176` s of features and `538` s of fitting; with the `446`-board census construction and decode at the
  `268.627` s EXP-102 measured for the same census, the declared ceiling is
  `--memory-mib 3072 --wall-seconds 1500 --work-items 446`, one thread, CPU. If the run exceeds the wall the
  receipt is recorded as failed, the fit cache it wrote is reused, and the step re-enters at
  `--fit-groups 256` (`768` boards, `153,600` cells) with a new card that names this one.
- Disk: the fit cache `runs/exp103/cache/fit-512.npz` at `307,000 x 158` float64 = `388 MiB`, at most `400`
  MiB declared, inside the headroom [SPACE_PLAN.md](SPACE_PLAN.md) records; one report JSON under `4` MiB and
  no snapshots.
- Predicted outcome, declared before the run: **`read103-partial`, `321 <= E <= 340`**, with `e_c < 0.003502`.
  The honest alternative is declared too: the same `2,000` steps over eight times the cells can move a
  `64`-unit head anywhere, so a null or a loss is recorded as `read103-refused` and closes the population
  lever rather than inviting a re-run at another size.
- Replaces: nothing. It is the step EXP-102/EXP-102b's record prices, and it keeps that record's `444`-board
  evaluation population, decoder and requirement unchanged.

### What this is not, by name and number

Every ranking of candidates is closed by committed receipts, and this card reads none of them. It scores no
alphabet row, loads no class vector, and its arm is a *fit population*, not a *selection rule*:

- **EXP-096** (`grid-refused`, `runs/exp096/report-r1.json`): the learned `64`-class grid selector read `34` of
  `446` exact boards at `2.538938` cells (`0.128621` per-cell), `34` near and `0` far - the stage's own count,
  so learning to *choose* a lattice bought nothing. This card never chooses a lattice: the granted lattice is
  given, as in every EXP-094-to-EXP-102b arm.
- **EXP-097** (`margin-partial`, `runs/exp097/report-r1.json`): the confidence decision over the same
  eight-row alphabet read `55` of `446` at `1.977482` cells (`0.142724`) - `+21` over the stage and `43` below
  EXP-090's origin arm. This card has no confidence statistic and no reach-8 arm.
- **EXP-098** (`margin-refused`, `runs/exp098/report-r1.json`) and **EXP-099** (`margin-refused`,
  `runs/exp099/report-r1.json`): the whole `|logit|`-magnitude family, at `64` classes (`55` of `446`) and at
  all `1,536` rows (`3` of `446` at `7.635197` cells) - the alphabet's coverage arrives and the confidence
  decision collapses. No `|logit|` aggregate appears in this card's mechanism.
- **EXP-100** (`content-refused`, `runs/exp100/report-r1.json`): the output-content form over `1,536` rows read
  `0` of `446` at `24.333734` cells, `34` boards below the stage. This card uses no prior-content distance.
- **EXP-101** (`pixel-refused`, `runs/exp101/report-r1.json`): prediction-versus-observation over `1,536` rows
  read `2` of `446` at `8.840716` cells (chosen agreement `10.153415` against the stage's `6.202085`). This
  card compares no candidate's row to the pixels.
- **EXP-102/EXP-102b** (`read-partial`, `runs/exp102b/report-r3.json`): the read's output rule, decoded under
  the support invariant, at `315` of `444` and `0.003502`. That decode is *carried over unchanged* here - this
  card does not re-test it, and its `315` is the baseline the new fit must beat.

If EXP-096 to EXP-101 were right, a candidate-ranking form cannot move the stage; this card does not attempt
one. If EXP-102b was right, the decode is worth `+15` boards and the read that feeds it is the remaining
object - which is the one variable, and the only variable, that changes here.
## EXP-103b - the enlarged fit scored against a protocol control, because the stage is read-dependent

Status: **pre-registered before any EXP-103b receipt exists**, and it replaces `EXP-103`, which stays committed and
unedited. EXP-103 measured the enlarged fit and its own card voided it: clause 2 required the stage arm to
reproduce the committed `34` of `446`, and with a refitted reader it reads `42`. The clause was wrong, not the
measurement - the stage arm is `apply_mlp(model, rich_features(pixels, stage))`, so its exact count is a property
of *the read being scored*, and every committed `34` since EXP-083 was the same `192`-board read counted again.
A control that changes when the treatment changes is not a control. This card replaces it with the control that
does not move, and discloses what is already known.

Disclosure, because it cannot be hidden: EXP-103's scored pass exists
(`runs/exp103-score-r2-job.json`, `passed`, `git_dirty: false`, report `runs/exp103/report-r2.json`). It read the
decode arm at `398` of `444` at `0.000968` per-cell error, with the thresholded read of the same fit at `381` at
`0.001149` and the stage diagnostic at `42`. This card's prediction is therefore a confirmation, not a blind
test, and says so; what it adds is a pre-registered verdict against a control that survives a refit, with every
bar fixed before the re-run.

- Question: with the reader fitted on the whole `512`-group training population and EXP-082's decoder in place,
  does the read clear the committed `read-partial` bar and the `read103-carries` bar - and is the committed
  `0.000871` per-cell requirement reached, or only the board count?
- Population: fit on training groups `0..511` at three views - **`1,535` boards / `307,000` cells** (one view of
  the `1,536` has an incomplete granted lattice and is dropped, as EXP-083/094 drop such views; the count is
  measured in EXP-103's pass and asserted here). Evaluation on the same `446`-board development census, of which
  **`444`** are reachable under the support invariant; the two excluded truths are
  `development-30268021-v1-mobile_dark_v4-v4` (`mobile_dark_v4`) and
  `development-30268135-v1-console_tv_v4-v4` (`console_tv_v4`). Training split `6,912` groups, development split
  `1,728` starting at group `6,912`; disjoint, asserted in the receipt. Diagnostics on the split's last `64`
  groups, outside the fit.
- Admission: numeric, checked before any census board is believed.
  1. **Protocol control** - the census construction must reproduce exactly: `446` boards built, `444` reachable,
     `2` unsupported truths, else `read103b-protocol`.
  2. The fit population must be exactly `1,535` boards / `307,000` cells at the committed read's `158` feature
     width, with `max(fit group) = 511 < 6912 = min(census group)`, else `read103b-protocol`.
  3. The replay gate must hold on every reachable board (`+12`/`-12` margins decode back to the truth), `0`
     failures on `444`, else `read103b-void`.
  4. The vectorised emitter must agree with EXP-094's scalar reference on `400` pairs (`< 1e-9`) and the granted
     read-out must equal the committed `apply_mlp` on the first scored board's `200` logits (`< 1e-5`), both
     proven inside this receipt.
  5. The stage arm is reported as a **diagnostic** and conditions nothing. It is read-dependent by construction;
     its committed `34` is quoted as the historical number and never recomputed into a condition.
- Kill: with `E` the exact count of the `444` reachable boards and `e_c` its per-cell error, against the
  committed EXP-102b decode (`315` at `0.003502`, the baseline this arm must beat):
  - **`read103b-oracle`** iff `E >= 367` and `e_c <= 0.000871` (`444 - floor(0.000871 x 444 x 200) = 367`;
    [EXACTNESS_ARITHMETIC.md](EXACTNESS_ARITHMETIC.md) section 1);
  - **`read103b-carries`** iff `E >= 341` and `e_c < 0.003502`, with `341 = 315 + ceil(0.5 x 52)` and
    `52 = 367 - 315`;
  - **`read103b-partial`** iff `E >= 321` and `e_c < 0.003502`, with `321 = 315 + ceil(0.10 x 52)`;
  - **`read103b-refused`** otherwise.
  A verdict above the oracle board count with an error above the requirement is `carries`, and that is the
  distinction this ladder exists to make: boards and per-cell error are not interchangeable, and
  [EXACTNESS_ARITHMETIC.md](EXACTNESS_ARITHMETIC.md) forbids declaring a target whose two halves disagree.
- Cheapest instrument: the six-board smoke run (`runs/exp103-smoke-r4-job.json`), `6.6` s, which exercises the
  fit, separation, emitter and read-out paths.
- Cost: one refit and one scored pass with the fit cache already written; measured `764.255` s in EXP-103's
  identical pass. Declared ceiling `--memory-mib 3072 --wall-seconds 1500 --work-items 446`, one thread, CPU. If
  the wall is exceeded the receipt is recorded as failed and the step re-enters only at a smaller declared
  population with a new card.
- Disk: the existing fit cache only (`runs/exp103/cache/fit-512.npz`, `388` MiB); no new artifact beyond one
  report JSON under `4` MiB.
- Predicted outcome, declared before the re-run and stated as a confirmation: **`read103b-carries`**, with
  `341 <= E <= 380` and `0.000871 < e_c < 0.003502` - the board count clears the oracle bar while the per-cell
  error stays above the requirement. A different outcome is recorded as it lands.
- Replaces: `EXP-103` (`control-diverges`), whose measurement stands in its own receipt and whose control clause
  this card corrects.

### What this is not

Nothing here ranks a candidate. No alphabet is loaded, no class vector is read, no row is scored, and the
decoder is EXP-082's committed one, imported unchanged. The refused forms stay refused and are not re-run:
EXP-096's learned `64`-class grid selector (`34` of `446` at `2.538938` cells), EXP-097's confidence decision
over the eight-row alphabet (`55` at `1.977482`, `+21`), EXP-098's and EXP-099's `|logit|`-magnitude family at
`64` classes (`55`) and all `1,536` rows (`3` at `7.635197`), EXP-100's output-content form (`0` at
`24.333734`, `34` below the stage) and EXP-101's prediction-versus-observation form (`2` at `8.840716`). The
only variable that differs from EXP-102b is the fit population; the only variable that differs from EXP-103 is
the control clause.

- **Result, EXP-103 (`runs/exp103-score-r2-job.json` `passed`, `git_dirty: false`, report
  `runs/exp103/report-r2.json`): `control-diverges`, and the divergence is the finding.** The
  enlarged fit measured `398` of `444` at `0.000968`, but the card's clause 2 required the stage
  arm to reproduce `34` and the stage arm is read-dependent: it read `42` with the refitted reader. A control
  that moves with the treatment is not a control. Retained, unedited.
- **Result, EXP-103b (`runs/exp103b-score-r1-job.json` `passed`, exit `0`, report
  `runs/exp103b/report-r1.json`): `read103b-carries` against the protocol control.** Protocol control
  reproduced (`446` boards, `444` reachable, `2`
  unsupported truths); fit population exactly `1,535` boards / `307,000`
  cells (training groups `0..511`, disjoint from the census's first group
  `6912`). At the same features, head, seed, steps, lattice and committed decoder,
  the enlarged fit read **`398` of `444`** at `0.000968` against the committed EXP-102b decode's
  `315` at `0.003502` (`+83`), `228` near and
  `170` far against `156` / `144`, against the `321` / `341` / `367` bars and
  the committed `0.000871` requirement. This fit's own thresholded read read `381` at
  `0.001149`; the decoder changed `29` boards, recovered `17`, broke `0`, wrong
  cells `102` -> `86`. Stage diagnostic `42` (read-dependent, conditions nothing).
  Out-of-fit training-mix diagnostic (`191` boards): `164` decoded against `156`
  thresholded. Replay gate `0` failures on `444` boards;
  emitter `400` pairs and read-out `200`
  logits both at `0.0`. Execution at clean head `536e8d3`: `793.841` s inside the declared `1,500` s,
  `1.51` GiB peak. The declared prediction (`read103b-carries`, `341 <= E <= 380`) missed.
  Narrative `docs/EXP103_ENLARGED_FIT.md`, committed copies `docs/exp103-enlarged-fit-r2.json` and
  `docs/exp103b-enlarged-fit-r1.json`.

- **Adjudication (2026-11-28, `docs/EXP103_ADJUDICATION.md`, generator `runs/_exp103_adjudicate.py`,
  artifact `docs/exp103-adjudication.json`): `read103b-carries` is not admissible.** The authorizing mandate
  required the card to reproduce the stage control `34/446`; EXP-103 made that an admission and read
  `42`, so it closed `control-diverges` by its own rule, and EXP-103b's replacement control was
  chosen after the measurement was known - a protocol change, not a passed test. The measurement stands as
  measured and reproducible (`398` of `444` at `0.000968`, `+83`
  against the committed decode's `315` at `0.003502`), but the record carries it
  as `read103b-unadmitted`. The finding that stands is arithmetic: the stage arm is the scored read, so it reads
  `42` with this fit (`0.124122` per-cell) against `34` with the committed one. The
  enlargement question is now a [ruling request](RULING_REQUEST_STAGE_CONTROL.md) with three options, their board
  and cell counts, their evidence and their compute cost. The declared prediction bound `341 <= E <= 380` was
  missed by `18` boards; the board count is above the `367` oracle count
  while the per-cell error is above the committed `0.000871`, so nothing here reaches the
  requirement. Two receipts this card cited were `git_dirty: true` (`runs/exp103-probe-job.json`,
  `runs/exp103-smoke-r4-job.json`); clean re-runs at `9a1e789` (`runs/exp103b-probe-job.json`,
  `runs/exp103b-smoke-job.json`) supersede them.

## EXP-104 - the reader fitted on 2,048 training-split groups, with the frozen-read control inside the run

Status: **pre-registered before any EXP-104 scored receipt exists**, 2026-11-29, under the standing owner grant in
[AGENTS.md](../AGENTS.md). It replaces `EXP-103b`, whose measurement stands and whose verdict stays
`read103b-unadmitted`: the control that pass used was chosen after its number was known.

The [ruling request](RULING_REQUEST_STAGE_CONTROL.md) priced one further enlargement and named the control that
does not move. This card takes the `32x` size - `2,048` of the training split's `6,912` groups, cap `6,144`
boards / `1,228,800` cells - and attaches the frozen-read control, implemented inside the instrument rather than
beside it.

- Question: with the reader fitted on `2,048` training-split groups and EXP-082's decoder in place, does the read
  move toward the committed `0.000871` per-cell requirement from EXP-103b's `0.000968` at `1,535` boards - and do
  the board count and the per-cell error agree about where it stands?
- Population: fit on training groups `0..2047` at three views. The probe measured **`6138` boards /
  `1227600` cells** kept of the cap's `6,144` boards / `1,228,800` cells: `6` boards drop to the
  incomplete-granted-lattice rule EXP-083/094/103 apply, not to a policy change. Cached as float32 (`741.1` MiB,
  `574.8` s, `runs/exp104/cache/fit-2048.npz`). Evaluation on the same `446`-board development census, `444` reachable, the
  two unsupported truths named in EXP-103's card; diagnostics on the split's last `64` groups.
- Dtype: features are cached and fitted as float32, with mean and scale accumulated in float64 over the stored
  values (`scripts/exp104_enlarged_fit.py::_fit_float32`). EXP-103b fitted a float64 cache. The dtype is the only
  difference from that pass besides the population and the control, and the report states it beside every
  comparison.
- Admission: all of it inside the receipt before any census board is believed.
  1. **The frozen-read control first.** The committed `192`-board read (`runs/exp094/cache/read.npz`) is refitted
     inside the run from pixels and must read `34` stage and `301` of `446` granted before the treatment model is
     scored. A mismatch writes a refusal report with verdict `exp104-frozen-read-refusal`, scores nothing, and is
     re-entered only after the mis-wiring is found and fixed.
  2. The fit population must be exactly `6138` boards / `1227600` cells at the committed `158` feature width,
     with `max(fit group) = 2047 < 6912 = min(census group)`, else `exp104-protocol`.
  3. The census construction reproduces: `446` boards, `444` reachable, `2` unsupported truths, else
     `exp104-protocol`.
  4. The replay gate holds on every reachable board (`+12`/`-12` margins decode back), `0` failures on `444`,
     else `exp104-void`.
  5. The emitter agrees with EXP-094's scalar reference on `400` pairs, and the cached read-out equals the
     committed `apply_mlp` on `200` logits.
- Kill: with `E` the exact count of the `444` reachable boards and `e_c` its per-cell error, against the committed
  EXP-102b decode (`315` at `0.003502`):
  - **`exp104-oracle`** iff `E >= 367` and `e_c <= 0.000871`;
  - **`exp104-carries`** iff `E >= 341` and `e_c < 0.003502`;
  - **`exp104-partial`** iff `E >= 321` and `e_c < 0.003502`;
  - **`exp104-refused`** otherwise, with `exp104-protocol` for a failed admission, `exp104-void` for a failed
    replay gate, and `exp104-frozen-read-refusal` for a control that does not reproduce.
- Cheapest instrument: the smoke run (`1` census group, `2` fit groups), which exercises the refit, the control,
  the read-out agreement and the refusal path.
- Cost: one refit and one scored pass over the cache. The ruling prices the `2,048`-group pass at `3,066.06` s
  under a `3,300` s declared ceiling; the frozen-read control measured `136` s in the smoke, which the ceiling
  absorbs. Declared `--memory-mib 1280 --wall-seconds 3300 --work-items 446`, one thread, CPU. The receipt records
  elapsed against `3,300` s; a run that exceeds it is recorded as failed host evidence and re-entered, never
  widened to pass.
- Disk: the float32 fit cache `741.1` MiB plus one report JSON under `6` MiB; no snapshots and no new
  population artifact.
- Predicted outcome, declared before scoring: **`exp104-carries`** - the board count at or above the `341` carry
  bar while the per-cell error stays above `0.000871`, or the reverse. The prediction is not a claim and is
  recorded beside the result.

### What this is not

Nothing here ranks a candidate: no alphabet is loaded and no row is scored, and the decoder is EXP-082's
committed one, imported unchanged. No threshold moves, `read103b-unadmitted` stays unadmitted, and the frame
admission's measured nulls are untouched by this card (`0.756720` at `11.7667%`, abstention `coverage-null`, wall
`26.417x`).


## EXP-105 - EXP-104's scored pass re-entered under a wall measured on this machine

Status: **pre-registered before any EXP-105 scored receipt exists**, 2026-11-29, under the standing owner grant in
[AGENTS.md](../AGENTS.md). It replaces `EXP-104`: the question, population, control, admission ladder, kill criteria,
bars and prediction are EXP-104's unchanged, and only the declared wall and memory move, with the runs that forced
both named below.

- Question: with the reader fitted on `2,048` training-split groups (`32x`) and EXP-082's decoder in place, does the
  read move toward the committed `0.000871` per-cell requirement from EXP-103b's `0.000968` at `1,535` boards - and do
  the board count and the per-cell error agree about where it stands? Unchanged from EXP-104.
- Population: EXP-104's, measured by the same probe and not re-measured here - `6138` boards / `1227600` cells at
  width `158` from the float32 cache `runs/exp104/cache/fit-2048.npz` (`777,071,322` B), census `446` boards, `444`
  reachable, `2` unsupported truths, diagnostics on the split's last `64` groups.
- Admission: EXP-104's five, verbatim - the frozen-read control first (`34` stage and `301` of `446` granted, else
  `exp104-frozen-read-refusal` with nothing scored); the fit population exactly `6138`/`1227600` with
  `max(fit group) = 2047 < 6912`; the census `446`/`444`/`2`; `0` replay failures on `444`; the emitter and read-out
  agreements.
- Kill: EXP-104's ladder, verbatim - `exp104-oracle` iff `E >= 367` and `e_c <= 0.000871`; `exp104-carries` iff
  `E >= 341` and `e_c < 0.003502`; `exp104-partial` iff `E >= 321` and `e_c < 0.003502`; `exp104-refused` otherwise,
  with `exp104-protocol`, `exp104-void` and `exp104-frozen-read-refusal` for the three admission failures.
- Cheapest instrument: EXP-104's smoke run, which exercises the refit, the control, the read-out agreement and the
  refusal path.
- Cost: `--memory-mib 3072 --wall-seconds 5400 --work-items 446`, one thread, CPU. The measured floor is the control's
  `131.3` s plus the census build's `231.4` s plus the `446`-board control pass, and the fit did not finish in the
  `2,520` s that `3,300` s left for it while `2,118` s was the ruling's projection; `5,400` s is `3,300` plus `1,800`,
  the same `50%` headroom the earlier price carried over its own estimate. Memory is `3,072` because `1,280` raised
  `MemoryError` inside the census build (`runs/exp104-score-r1-job.json`), and the wall-capped pass peaked at
  `1,993.2` MiB (`runs/exp104-score-r2-job.json`). A run that exceeds `5,400` s is host evidence and is re-entered,
  never widened to pass.
- Disk: no new artifact. The cache is EXP-104's and the report is one JSON under `6` MiB; the spent receipts are
  retained.
- Predicted outcome, unchanged: **`exp104-carries`** - the board count at or above the `341` carry bar while the
  per-cell error stays above `0.000871`, or the reverse. The prediction is not a claim.

## EXP-106 - the frame-robust read: train the read-out inside the admissible frame band

Status: **pre-registered before any EXP-106 receipt exists**, 2026-11-30, under the standing owner grant in
[AGENTS.md](../AGENTS.md). It opens no new data, no corpus axis and no threshold: it changes one mechanism, the
distribution the read-out is fitted on, and is scored at the frame a product may use.

- Question: does a read-out fitted on **misregistered** observations of the correct labels tolerate the stage
  frame's own error, where nine arms that tried to *estimate* that frame (EXP-095 to EXP-101) were refused? The
  frame is the largest measured term in the product gap: the same read reads `301` of `446` exact at the granted
  lattice and `34` of `446` at the stage's ([EXP085_FRAME_REQUIREMENT.md](EXP085_FRAME_REQUIREMENT.md),
  [EXP089_SEEDS.md](EXP089_SEEDS.md)), and `d_95 = 0.064` cells is the displacement within which that read is
  exact on `95%` of the boards it can reach. Every refused arm chose a lattice and then read at it; none trained
  the read to survive a wrongly chosen one.
- Mechanism: the read-out is fitted on per-cell features sampled at lattices drawn from a **declared band** around
  the true frame - the origin moved up to `0.35` cell on each axis, the pitch scaled by up to `0.6%` - so each
  cell is seen as it actually appears under a stage-class frame error. At inference the read is unchanged: one
  lattice in, `200` logits out. The band is measured, not fitted: `251` of the `446` census boards sit within
  `0.25` cells of the truth and their stage pitch median is `0.65%` (EXP-090), and `0.35` cell is deliberately
  sub-cell, so a cell's label is never a neighbouring cell's occupancy.
- Information: the fit sees `5x` the per-cell observations it saw before (`153,600` cells instead of `38,400`)
  drawn from a distribution the deciding population actually shows, instead of `1x` at a frame the population
  never shows. It adds no feature, no parameter and no arm-selection.
- Generalization: every score is on the `v4b` development split's held-out clients, which contribute no fit board;
  the band is a property of the frame, not of a client, and its per-client effect is reported.
- Population: the census EXP-083/089/104 fix - the first `200` development groups x `3` views with all `200`
  cells known, `446` boards, `89,200` cells, `3` held-out clients, `444` representable under the support
  invariant and `2` unsupported truths excluded from the scored set. Fit population: the committed `192` boards
  (`64` training groups x `3` views), the same population EXP-104's frozen-read control refits.
- Arms and controls: **C** the committed recipe (`158` features at the granted lattice, `channel.fit_mlp`
  unchanged, `2,000` full-batch Adam steps, seed `20261026`); **J** the same recipe on the five declared draws
  (identity plus the band's four corners); **C_M** and **J_M** the same two models with test-time marginalisation,
  the mean logit over the frame and its four `0.25`-cell neighbours. **The control is C**: it must reproduce the
  committed `34` stage / `301` of `446` granted read inside this run, or the pass is `frame-robust-refusal` with
  every number marked inadmissible.
- Admission: numeric, checked inside the run before any arm is scored. The control (`C`, the committed recipe at
the granted lattice on the committed `192` boards) must reproduce `34` of `446` exact at the stage lattice and
`301` of `446` at the granted one, else `frame-robust-refusal` and every number is inadmissible. The census must be
`446` boards / `444` representable / `2` unsupported truths with `0` replay failures on the `444`; the fit
population must be `192` boards (`38,400` identity cells, `192,000` band cells) with `max(fit group) = 63 < 6912`,
and each fit's features and labels must agree in length or the instrument refuses before fitting. The two fits
are the committed `channel.fit_mlp` unchanged - no step, seed, width or feature moves.
- Metric: exact boards and pooled per-cell error at the **stage** frame are the endpoint; the same two at the
  granted frame are the no-loss check; the displacement curve (`0`, `+/-0.25`, `0.5`, `1.0` cells on both axes)
  is reported so the mechanism's reach is visible rather than inferred. The exact support decode is run at the
  stage frame for every arm, because that is the read a product would use.
- Kill: numeric and arithmetic from the record's own count. The gate is `95%` of `446` = `424` boards; from the
  control's `34` the gap is `390`. **`frame-robust-carries`** iff J reaches `34 + ceil(0.50 x 390)` = **`229`**;
  **`frame-robust-moves`** iff J reaches `34 + ceil(0.10 x 390)` = **`73`** **and** keeps the granted read
  at `286` exact boards or more with error `<= 0.004422` (being `301 - 15` and `0.003845 x 1.15`);
  **`frame-robust-trades-read`**
  iff it reaches **`73`** without the granted check; **`frame-robust-inert`** otherwise. The marginalisation arms are
  judged by the same `73` bar and are reported as secondary, never as the primary.
- Cheapest instrument: the `--smoke` pass, which exercises the band sampler, both fits, every frame, the decode
  and the control-refusal path on `2` fit groups and `1` census group.
- Cost: `--memory-mib 3072 --wall-seconds 2400 --work-items 446`, one thread, CPU. The measured parts it scales
  from: a `192`-board fit at `2,000` steps is `90` s (EXP-083), so the `5x` band fit is priced at `~450` s; the
  census render is `~200` s and the frame/decode pass `~400` s. `2,400` s is the ceiling, not a target; a run that
  exceeds it is host evidence and is re-entered, never widened to pass.
- Disk: one report JSON under `8` MiB and its receipt. No weights are retained; the two read-outs are
  `158 -> 64 -> 1` and are reproducible from the seed, the band and the population.
- Learning-path: this moves condition 1 of [DIRECTION.md](DIRECTION.md) section 1 (registration), which is the
  only condition measured to cost more than the read. It does not move conditions 2-4, and it cannot make a board
  exact whose stage error is a whole cell: the band is deliberately sub-cell and the `195` boards beyond `0.25`
  cells are a second regime (EXP-090), so a null here retires invariance and leaves the far regime to a
  frame-conditioned read, not to a wider band.
- Expected outcome, written before the run: **`frame-robust-moves`** or **`frame-robust-inert`** - J at `55`-`85`
  stage exact boards against the control's `34`, a granted loss of at most `10` boards, and a relative error
  reduction of at least `15%` at the `0.25`-cell displacements. Marginalisation is predicted to add at most `8`
  boards over J and not to clear its own bar. The prediction is not a claim, and a null is the more informative
  result: it would say the frame's last eighth of a cell is not reachable by invariance training.
- What it does not touch: the read at the granted frame (`396` of `444` at `0.001025`, EXP-104), the
  `read103b-unadmitted` status, the `26.417x` wall (EXP-075, scoped to the `240`/`1,024` weights), the frame
  admission's measured nulls (`0.756720` at `11.7667%`, abstention `coverage-null`), the `166` captures
  (`0/166`) and every threshold in the record. No product claim follows from a pass.
## EXP-107 - the tail client: is its board determinable at the stage's own lattice?

Status: **pre-registered before any EXP-107 receipt exists**, 2026-11-30, under the standing owner grant in
[AGENTS.md](../AGENTS.md). It opens no new data, no corpus axis and no threshold: it measures one client's
boards under one declared candidate ladder and one declared mechanism, and it uses no capture outside the
committed census.

- Question: EXP-106 found the stage frame's residue is a tail (`194` of `444` boards beyond a quarter cell,
  none exact, `p95` `7.95` cells) concentrated in one client. Is that tail an **information deficit** - the
  board cannot be determined from the granted inputs, so no read can fix it - or a **stage/read term** a
  declared mechanism can recover? Re-derived from the committed report's own per-board rows, the same read
  reads `console_tv_v4` `106` of `145` exact at the granted lattice (`0.003172` per cell) and `0` of `145` at
  the stage's (`0.228310`), while `mobile_dark_v4` reads `44` of `149` granted (`0.008389`) and `10` of `149`
  stage (`0.066879`) and `mobile_light_v4` `150` of `150` granted (`0.000000`) and `24` of `150` stage
  (`0.087600`). So the tail client's occupancy *is* present in the granted inputs, and the client whose read
  is weak is a different one. The open question is whether a mechanism may select the placement without the
  labels.
- Mechanism: one supervised **candidate selector**. For each board the instrument builds `13` declared
  stage-relative placements (the stage itself, plus `+/-0.5`, `+/-2` and `+/-8` cells along each axis), extracts
  the same committed `158` per-cell values at each, and a `158 -> 4 -> 8 -> 1` encoder pooled over the board
  scores the `13` placements jointly; the argmax is read with the frozen committed read. **The selector never
  sees the read's output**: its input is the multi-candidate feature set, which is the information the read
  does not have. That is the distinction from the refused label-free rankings (EXP-099 to EXP-101), which
  scored a candidate by the read's own logits (EXP-099), by the candidate's predicted rows against the pixels
  (EXP-101) or by board-level plausibility (EXP-100). The trained weights (`645` parameters) are fitted on the
  training split's own boards through the same stage, with the candidate carrying the fewest wrong cells as the
  label.
- Information: the selector's declared source is the `13` placements' per-cell features - `13x` the feature
  extraction of a single-placement read, and the only new information in the card. It adds no pixel, no
  capture and no label: the labels are the corpus's own, used on the training split and on the scoring, as the
  control uses them. The granted lattice is an instrument and is never an input to the selector.
- Generalization: the fit population is the committed `64` training groups x `3` views (`192` boards); the
  selector adds `22` further training groups x `3` views (`66` boards), disjoint from the census; the census is
  the committed `200` development groups x `3` views, whose three clients are held out and contribute no fit
  board.
- Population: the census EXP-083/089/104/106 fix - `446` boards, `89,200` cells, `3` held-out clients, `444`
  representable under the support invariant and `2` unsupported truths scored separately. The primary is
  `console_tv_v4`'s `145` boards; `mobile_dark_v4` (`149`) and `mobile_light_v4` (`150`) are the no-regression
  controls and are reported alongside.
- Arms and controls: **C** the committed read (`158` features at the granted lattice, `channel.fit_mlp`
  unchanged, `2,000` full-batch Adam steps, seed `20261026`) applied at the stage lattice; it must reproduce
  `34` of `446` stage and `301` of `446` granted, and per client `0`/`10`/`24` stage and `106`/`44`/`150`
  granted on the `444` representable boards, or the pass is `tail-refusal` and every arm number is inadmissible.
  **R** the reach instrument - no fit, no selection - the same read at all `13` candidates, reporting the
  smallest declared radius at which each board is exact; it is a bound on what any selector over this ladder
  could win and is never a product mechanism. **S** the selector above.
- Admission: numeric, checked before any arm is scored. `C` must reproduce `34`/`446` stage, `301`/`446`
  granted and the per-client `0`/`10`/`24` and `106`/`44`/`150` exactly; the census must be `446` boards,
  `444` representable, `2` unsupported truths, `0` replay failures on the `444`; each board must carry exactly
  `13` candidate blocks; the selector population must be non-empty and its features and labels agree in length;
  and the read's fit is the committed `channel.fit_mlp` with no step, seed, width or feature moved.
- Metric: exact boards and mean per-board per-cell error at the stage frame, per client, for `C`, `R` and `S`.
  `R`'s recovery-radius histogram (boards first exact at `0.5`, `2`, `8` cells, or at none) is the cause
  measurement: a tail that becomes exact at `0.5` is a refinement term; one that needs `8` is a detection
  failure; one that never becomes exact is an information deficit. The exact support decode is run at the
  selector's choice so the product read is visible beside the raw read.
- Kill: numeric and arithmetic from the control's own count. The tail client is at `0` of `145`; the `95%` gate
  is `138` boards and the gap is `138`. **`tail-carries`** iff `S` reaches `0 + ceil(0.50 x 138)` = **`69`**
  tail-client boards **and** neither control client loses a board (`mobile_dark_v4 >= 10`,
  `mobile_light_v4 >= 24`); **`tail-moves`** iff `S` reaches `0 + ceil(0.10 x 138)` = **`14`** under the same
  no-regression condition; **`tail-trades`** iff it reaches `14` while regressing a control client; and
  **`tail-inert`** otherwise. A pass that recovers one client and loses another is a refusal, never a win.
- Cheapest instrument: the `--smoke` pass, which exercises the `13`-candidate cube, the selector's fit and
  choice, every candidate block, the decode and the control-refusal path on `2` fit groups, `1` selector group
  and `1` census group.
- Cost: `--memory-mib 3072 --wall-seconds 3600 --work-items 446`, one thread, CPU. Measured parts it scales
  from: EXP-106's scored pass rendered `446` boards x `10` placements in `1,300` s, i.e. `0.29` s per
  board-placement. This card's placements are `13 x 444` census (`5,772`), `13 x 66` selector (`858`) and `192`
  at the granted lattice for the fit, so `6,822 x 0.29` = `1,978` s, plus the stage at `0.22` s/board over
  `510` boards (`112` s), the census render (`200` s) and the two fits (`90` s + `30` s): `~2,410` s. The
  declared `3,600` s is the ceiling with a `1.5x` margin, not a target; a run that exceeds it is host evidence
  and is re-entered, never widened to pass.
- Disk: one report JSON under `2` MiB (`444` boards x `13` candidate flags and errors) and its receipt. No
  weights are retained; the selector's `645` parameters are reproducible from the seed, the ladder and the
  population.
- Learning-path: this moves condition 1 of [DIRECTION.md](DIRECTION.md) section 1 (registration) on the one
  client where the residue lives, and it is the card EXP-106's record asked for: it does not touch the read's
  granted quality, the wall or the product claim. If it recovers boards it converts the frame term from "a tail
  no arm reaches" into "a selection the features can see"; if it does not, the radius histogram says whether
  the next object is a refinement (exact at `0.5`), a detector (exact only at `8`) or the product's coverage
  boundary (never exact under the ladder).
- Rejected directions, and why. **Frame estimation** (EXP-095 to EXP-101: pooled affine map, grid selector,
  read-output ranking, predicted-row agreement, plausibility) - refused, and not re-run as though open.
  **Sub-cell invariance training** (EXP-106) - refused at `2.8x` the granted error with no stage gain.
  **A wider invariance band** - inadmissible above half a cell, where a draw reads a neighbour's cell under
  this cell's label. **A per-client constant or a cross-board regression** (EXP-037, EXP-038 and the standing
  rule in [AGENTS.md](../AGENTS.md)) - refused, and this client's own spread refutes it before a fit: median
  `1.454949` cells against a `p95` of `7.95`, with only `15` of `145` boards within a quarter cell, so no
  constant is closer than the stage already is. **Board-level abstention** (`coverage-null`) - refused.
  **Higher-resolution capture or multi-scale features** - they change the photometry, not the geometry, and
  cannot move a `1.45`-cell displacement; the granted-frame read already reaches `0.003172` on this client at
  the current resolution, so resolution is not the measured deficit. **Re-ranking the detector's own
  hypotheses** - it needs the stage to expose alternatives it does not currently return, which is a runtime
  change outside this instrument; it is recorded as the natural follow-up if the ladder fails, not smuggled in
  here. **Multi-view voting** - the corpus's three views are separate captures of the same state, not a stream,
  and the read fails on all of them at the stage frame, so there is no view to vote from.
- Expected outcome, written before the run: **`tail-inert`** or **`tail-moves`** - the reach histogram is
  predicted to be bimodal, with the near boards recovering at `0.5`-`2` cells and the far ones never exact
  under the ladder, and the selector is predicted to pick the stage or one of the `2`-cell candidates on most
  boards. A recovery of `14` or more tail-client boards without a control regression is the informative
  positive; the more likely null says the tail is a detection failure at a scale the ladder does not reach,
  and that the honest move is the product's per-client coverage boundary rather than another read.
- What it does not touch: the read at the granted frame (`396` of `444` at `0.001025`, EXP-104), the
  `read103b-unadmitted` status, the `26.417x` wall (EXP-075, scoped to the `240`/`1,024` weights), the frame
  admission's measured nulls (`0.756720` at `11.7667%`, abstention `coverage-null`), the `166` captures
  (`0/166`) and every threshold in the record. No product claim follows from a pass.
## EXP-108 - the basis-spanning family: can a declared scale-and-shift recover the tail client?

Status: **pre-registered before any EXP-108 receipt exists**, 2026-11-30, under the standing owner grant in
[AGENTS.md](../AGENTS.md). It opens no new data, no corpus axis and no threshold: it changes the candidate
*family* - scale as well as shift - and is scored on the committed census.

- Question: EXP-107 refused single-axis **translation** of the stage's basis with reach `0` on
  `console_tv_v4` and scoped that refusal to translation. Its cause probe measured what is left: rotation
  exactly `0.0` degrees, a **pitch** error whose per-axis ratios are `0.983017` (`u`) and `0.993072` (`v`) at
  the median, `1.8645%` / `52.00%` (`median` / `p95`), `27` of `146` boards already inside the `0.6%` band, and
  `20` of `mobile_light_v4`'s `24` recovered boards in-band. Does a family that **scales the stage's basis and
  shifts its origin in two dimensions** recover the tail client's boards, where translation alone could not?
- Mechanism: `36` declared placements per board - four pitch pairs crossed with nine origins - read by the
  frozen committed read and scored by the supervised selector of EXP-107, unchanged in form. Pitch pairs are
  the **reciprocal of the measured pitch ratios**, not a widening: `(1.000, 1.000)` identity, `(1.017, 1.007)`
  both axes, `(1.017, 1.000)` `u` alone, `(1.000, 1.007)` `v` alone. The two single-axis pairs exist so a gain
  can be attributed to one axis rather than to "pitch" as a block. Origins are the stage's own and the eight
  points at `0.6` cells (both axes and both diagonals), which is EXP-107's `2`-cell rung replaced by a rung the
  measured near population actually occupies.
- Information: the selector's declared source is the `36` placements' per-cell features - `36/13 = 2.77x` the
  feature extraction of EXP-107 and `36x` that of a single-placement read - and the read's output is never an
  input. No pixel, capture, label or corpus axis is added: the labels are the corpus's own, used on the training
  split and to score, exactly as the control uses them.
- Generalization: the fit population is the committed `64` training groups x `3` views (`192` boards); the
  selector adds `10` further groups x `3` views (`30` boards), disjoint from the census; the census is the
  committed `200` development groups x `3` views, whose three clients contribute no fit board.
- Population: the census EXP-083/089/104/107 fix - `446` boards, `200` groups x `3` views, `444` representable
  under the support invariant, `2` unsupported truths scored separately. Primary `console_tv_v4` (`145`),
  no-regression controls `mobile_dark_v4` (`149`) and `mobile_light_v4` (`150`).
- Arms and controls: **C** the committed read (`158` features, `channel.fit_mlp` unchanged, `2,000` full-batch
  Adam steps, seed `20261026`) at the stage lattice; it must reproduce `34`/`446` stage, `301`/`446` granted and
  per client `0`/`10`/`24` and `106`/`44`/`150`, else `basis-refusal` and no arm number is admissible.
  **B** the family's oracle reach - no fit, no selection - the same read at all `36` placements, reported per
  pitch pair and per radius; a bound, never a product. **S** the selector above. **F** the exactness falloff:
  the read at the granted lattice displaced by `{0, 0.03, 0.06, 0.12, 0.25}` cells on both axes at once, which
  measures the radius a discrete family must resolve.
- Admission: numeric, checked before any arm is scored. `C` must reproduce the `5` figures above exactly; the
  census must be `446` boards / `444` representable / `2` unsupported truths, with the same `2` replay failures
  as the committed pass (both on the unsupported truths, `0` on the `444`); every board must carry exactly `36`
  candidate blocks and `5` falloff flags; the selector population must be non-empty and the fit is the committed
  `channel.fit_mlp` with no step, seed, width or feature moved.
- Metric: exact boards and mean per-board per-cell error at the stage frame, per client, for `C`, `B` and `S`;
  the whole `4 x 9` family tabulated per client so the best pitch pair at each radius is readable rather than
  selected after the fact; and the falloff curve as the density bound. The exact support decode is run at the
  selector's choice.
- Kill: numeric and arithmetic from the tail client's **board count** (`145`, not its granted count - V-322).
  The `95%` gate is `ceil(0.95 x 145) = 138` boards and the gap from the control's `0` is `138`.
  **`basis-carries`** iff `S` reaches `0 + ceil(0.50 x 138)` = **`69`** tail boards **and** neither control
  client loses a board (`mobile_dark_v4 >= 10`, `mobile_light_v4 >= 24`); **`basis-moves`** iff `S` reaches
  `0 + ceil(0.10 x 138)` = **`14`** under the same no-regression condition; **`basis-trades`** iff it reaches
  `14` while regressing a control client; **`basis-inert`** otherwise. A recovery on the tail client that
  regresses either control client is a refusal, never a win.
- Cheapest instrument: the `--smoke` pass, which exercises the `36`-placement cube, the falloff cube, the
  selector's fit and choice, every candidate block and the control-refusal path on `2` fit groups, `1` selector
  group and `1` census group.
- Cost: `--memory-mib 3072 --wall-seconds 3900 --work-items 446`, one thread, CPU. Measured rate: EXP-107
  rendered `13` placements x `444` boards in `191.7` s per `100` boards, i.e. `0.1475` s per board-placement.
  This card's placements are `36 x 444` census (`15,984`), `36 x 30` selector (`1,080`), the falloff `5 x 444`
  (`2,220`) and `5 x 30` (`150`): `19,434 x 0.1475` = `2,867` s, plus the read's fit (`87` s), the selector's
  fit (`30` s), the stage at `0.22` s over `474` boards (`104` s) and the census render (`200` s): `3,288` s.
  The declared `3,900` s wall is that estimate with an `18%` margin, not a target. **The family was sized by
  this line**: `45` placements (`5 x 9`, adding a `1.05` rung) price at `3,530` s and `54` at `4,159` s, so
  `36` is the largest family admitted inside the ceiling - the `1.00`-`1.06` range is covered to `1.017`, and
  the `1.05`/`1.06` rungs are refused on cost and on cause, because they sit on the `52%` `p95` detection tail
  that a candidate grid cannot represent anyway.
- Disk: one report JSON under `2` MiB (`444` boards x `36` candidate flags and errors plus `5` falloff flags)
  and its receipt. No weights retained; the selector's `645` parameters are reproducible from the seed, the
  family and the population.
- Learning-path: this moves condition 1 of [DIRECTION.md](DIRECTION.md) section 1 on the one client where the
  residue lives, and it is the card EXP-107's scope named. It does not touch the read's granted quality, the
  wall or the product claim. If it recovers boards the frame term becomes a selection a discrete family can
  make; if it does not, the falloff curve says whether the exactness radius is finer than the admitted family
  can resolve - a capacity bound on the family, not on the client.
- Rejected directions, and why. **Frame estimation** (EXP-095 to EXP-101: pooled affine map, grid selector,
  read-output ranking, predicted-row agreement, plausibility) - closed, not re-opened: this card estimates no
  lattice, it scores a declared set. **Output-only ranking** (EXP-099 to EXP-101) - closed: the selector never
  sees the read's output. **Board-level abstention** (`coverage-null`) - closed. **Translation-only families**
  (EXP-107) - closed by measurement, reach `0` of `145`, and not re-run: every candidate here carries a scale.
  **Sub-cell invariance training** (EXP-106) - refused at `2.8x` the granted error. **A wider invariance band** -
  inadmissible above half a cell. **A per-client constant or a cross-board regression of the basis** (EXP-037,
  EXP-038 and the standing rule) - refused; the pitch multipliers are fixed population medians, not fitted, and
  the selector is a selection over placements, not a predictor of the error. **A continuous estimator** of the
  lattice - that is EXP-095's closed family; the card is a discrete family on purpose. **A finer origin grid**
  (`0.15` cells) - `11 x 11 x 4` = `484` placements, `21,400` s, refused on cost; the falloff instrument
  measures whether density or the read is the binding term instead.
- Expected outcome, written before the run: **`basis-inert`** - the pitch correction should lower the family's
  mean error below the stage's (the median correction is the measured one) without making boards exact, because
  the exactness radius measured by EXP-106 (`d_95 = 0.064` cells) is finer than the `0.6`-cell origin rung, and
  the selector is predicted to choose the identity or the both-axes pair. A recovery of `14` or more tail
  boards without a control regression is the informative positive.
- What it does not touch: EXP-107's ladder, thresholds and verdict; the granted read (`396` of `444` at
  `0.001025`, EXP-104); `read103b-unadmitted`; the `26.417x` wall (EXP-075, scoped to the `240`/`1,024`
  weights); the frame admission's nulls; the `166` captures (`0/166`). No product claim follows from a pass.
## EXP-108b - the basis-spanning family, re-issued with the census accounting reconciled

Status: **pre-registered before any EXP-108b receipt exists**, 2026-11-30, under the standing owner grant in
[AGENTS.md](../AGENTS.md). It **replaces EXP-108**, which is not edited: that card's mechanism, family, bars and
cost are unchanged here, and what changes is the population accounting its report printed.
[EXP-108's report](EXP108_BASIS_SPAN.md) is kept as history with its accounting marked superseded.

- Why a new card: EXP-108's report printed the control as `34`/`446` stage and `301`/`446` granted beside a
  scored census of `444` boards and per-client granted counts summing to `300`, so a reader could take `301/444`
  as the baseline (V-324). The committed EXP-106 report resolves it: of `446` rows, `444` are representable under
  the support invariant and `2` are unsupported truths; **one of those two is granted-exact**, which is why the
  granted count is `301` over all rows and `300` over the `444`. No instrument can reproduce `301` against `444`,
  and the control was never failing - it was reported with one numerator and two denominators at once.
- Question: unchanged, and this card does not re-open it - does a family that scales the stage's basis per
  axis and shifts its origin in two dimensions recover the tail client's boards, where EXP-107's translation
  reached `0` of `145`?
- Population: reconciled and fixed for every arm, table and entry point.
  `446` rows = `444` representable + `2` unsupported truths. Per client, **rows / representable**:
  `console_tv_v4` `146` / `145`, `mobile_dark_v4` `150` / `149`, `mobile_light_v4` `150` / `150`. The **scored
  census is the `444`**, so every exact-board count in the report is over `444`, and the tail client's
  denominator is `145` of its `146` rows. The bars are drawn from `145` (V-322), unchanged from EXP-108.
- Mechanism: unchanged, and not re-derived here - `36` declared placements - pitch pairs `(1.000, 1.000)`, `(1.017, 1.007)`,
  `(1.017, 1.000)`, `(1.000, 1.007)`, the reciprocals of the measured pitch ratios, crossed with the stage's own
  origin and the eight points at `0.6` cells - read by the frozen committed read and scored by the supervised
  selector over the placements' per-cell features, which never sees the read's output.
- Information: unchanged - the `36` placements' per-cell features, `2.77x` EXP-107's feature extraction. No pixel,
  capture, label or corpus axis added.
- Generalization: unchanged - read fitted on the committed `192` training boards, selector on `30` further
  training boards, census on `200` development groups x `3` views with all three clients held out.
- Arms and controls: **C** the committed read at the stage lattice. It must reproduce, and the admission now
  names both denominators: `34`/`444` stage and `300`/`444` granted **on the representable census**, which is
  `34`/`446` and `301`/`446` **over all rows**, with per-client `0`/`10`/`24` stage and `106`/`44`/`150`
  granted summing to `34` and `300`, and per-client rows `146`/`150`/`150` summing to `446`. Any mismatch is
  `basis-refusal` and no arm number is admissible. **B** the family's oracle reach over the `36` placements.
  **S** the selector. **F** the exactness falloff at `0`, `0.03`, `0.06`, `0.12`, `0.25` cells on both axes.
- Admission: numeric, checked before any arm is scored: the `8` control figures above, both denominators, all
  four per-client sums, `36` candidate blocks and `5` falloff flags per board, a non-empty selector population,
  and the committed `channel.fit_mlp` with no step, seed, width or feature moved.
- Metric: unchanged - exact boards and mean per-board per-cell error at the stage frame per client for `C`, `B`
  and `S`; the `4 x 9` family tabulated per client so the best pitch pair at each radius is readable; the falloff
  curve as the density bound. Every stated total is the sum of its parts: the tail client's `145` boards, the
  census `444`, and the granted `300` on that census.
- Kill: unchanged, and drawn from board counts - V-322. The `95%` gate is `ceil(0.95 x 145)` = **`138`** and the gap
  from the control's `0` is `138`. **`basis-carries`** iff `S` reaches `ceil(0.50 x 138)` = **`69`** tail
  boards **and** neither control client loses a board (`mobile_dark_v4 >= 10`, `mobile_light_v4 >= 24`);
  **`basis-moves`** iff `S` reaches `ceil(0.10 x 138)` = **`14`** under the same no-regression condition;
  **`basis-trades`** iff it reaches `14` while regressing a control client; **`basis-inert`** otherwise. A
  recovery that regresses a control client is a refusal, never a win.
- Cheapest instrument: `--smoke` on `2` fit groups, `1` selector group and `1` census group.
- Cost: unchanged ceiling of a `3,900` s wall, `3,072` MiB and `446` work items:
  `--memory-mib 3072 --wall-seconds 3900 --work-items 446`. EXP-108 measured
  `967.190` s for the same work, so this pass is re-issued inside the same declared budget and its receipt
  records the cost actually paid. `36` placements is the largest family the measured `0.0817` s per placement
  admits; `45` and `54` price at `3,530` s and `4,159` s and stay refused.
- Disk: one report JSON under `2` MiB and its receipt; no weights retained.
- Learning-path: the same as EXP-108, with one addition - the record now carries a tested statement of *how* the
  census is counted, which any later control must reuse rather than re-derive.
- Rejected directions (unchanged from EXP-108, restated because the card replaces it): frame estimation
  (EXP-095 to EXP-101) closed, not re-opened; output-only ranking (EXP-099 to EXP-101) closed; board-level abstention
  (`coverage-null`) closed and not re-run;
  translation-only families (EXP-107) closed by measurement and not re-run; sub-cell invariance
  (EXP-106) refused; a wider band inadmissible; per-client constants and cross-board regressions (EXP-037,
  EXP-038) refused; a continuous estimator is EXP-095's closed family; a `0.15`-cell grid is `484` placements
  at `21,400` s and refused on cost.
- Expected outcome, written before the run: **`basis-inert`** with the control passing on both denominators -
  the family's mean error falls below the stage's without reaching the `14`-board bar, and the selector's
  per-client regression stands. A recovery of `14` or more tail boards without a control regression is the
  informative positive.
- What it does not touch: EXP-107's and EXP-108's numbers and verdicts (both retained as history), the granted
  read (`396` of `444` at `0.001025`), `read103b-unadmitted`, the `26.417x` wall, the frame admission's nulls,
  the `166` captures. No product claim.
#### EXP-109 (withdrawn, not a card) - the selection route: can record geometry choose the placement without the client?

**Question:** EXP-108b's family is inert (`basis-inert`, reach `2`/`32`/`75`) and its **client-free**
selector reads `2`/`2`/`44` exact and `6`/`6`/`77` decoded against committed stage counts `0`/`10`/`24`, so
`mobile_dark_v4` **falls** `10 -> 6`: the delivered selector violates the no-regression clause. The
label-chosen per-client rule - what a selector that knew the client would pick - is the family's best pitch
pair at the stage origin, `2`/`15`/`43` exact. Does a selector restricted to information **observable at
inference** reproduce those per-client choices without naming the client, and can the no-regression clause
hold without it?

**Mechanism:** the same `36` declared placements as EXP-108/108b (four pitch pairs `(1,1)`, `(1.017,1.007)`,
`(1.017,1)`, `(1,1.007)` crossed with nine origins at `0.6` cells), the same committed exact support decode,
and a scorer that sees **only record geometry** - image width and height, aspect, the stage's own cell pitch
and anisotropy in pixels, the board's pixel extent and position, cell area - together with the candidate's own
parameters. No client field, no case name, no label and no read output reaches arm `G`. Arm `S` is EXP-108's
feature-pooled scorer trained on the same boards, so the two arms differ in inputs and not in budget. Arm `P`
is the label-chosen per-client rule: an instrument, never a product.

**Information:** one run analyses: the census and the selector population are both **training-split** boards,
so no arm sees a development client; `G`'s inputs are computed from the raster and the stage lattice alone.
What is **not** available: client identity, phase, the post, the truth, the seed, any cross-view agreement.
The pass declares up front that a geometry-conditioned selector which merely re-derives the client is a
finding about a proxy, not about the client, and that is what the report must say if it happens.

**Generalization:** across the three held-out clients and their `444` representable boards. The reading that
matters is per client, not pooled: a client-free selector is useful only if `console >= 0`, `mobile_dark_v4`
does not fall below `10` and `mobile_light_v4` does not fall below `24`.

**Population:** the committed census exactly - `446` rows = `444` representable + `2` unsupported truths, of
which one is granted-exact - scored on both denominators: control `34`/`444` stage and `300`/`444` granted,
`34`/`446` and `301`/`446` over rows, per-client rows `146`/`150`/`150` and representable `145`/`149`/`150`,
per-client stage `0`/`10`/`24` and granted `106`/`44`/`150`. Admission fails unless every one of those
figures and both denominators and all four sums close. The tail client is `console_tv_v4` at `145` boards
(V-322), its gate `138`, its move bar `14` and its carry bar `69`.

**Admission:** the control must reproduce `34`/`444` stage and `300`/`444` granted (`301`/`446` all rows) with
every per-client count and sum closing, the replayed decode must return every committed board, and both
scorers must be fitted on the same `30` boards - EXP-108b's selector population, so arm `S` is
comparable to the delivered `2`/`2`/`44`. (Amended before the run, not after: the selector population was
declared at `60` boards and cut to `30` to hold the cube inside the `3,072` MiB ceiling.) `C` is the committed baseline named above; no other number is
compared to a remembered one.

**Kill:** the selection route is **closed** unless a client-free arm keeps every client at or above its committed
stage count - `console >= 0`, `mobile_dark_v4 >= 10`, `mobile_light_v4 >= 24` - and serves at least one client at
its label-chosen level (`2`/`15`/`43`). `selection-trades` if any client falls, `selection-safe-inert` if none
falls but none is served, `selection-holds` if the no-regression clause holds and at least one client reaches its
oracle figure. A pass that only reproduces `2` of `145` tail boards does not move the family: the `2-of-145`
recovery and the `106`/`76`/`5`/`0`/`0` falloff carry no weight the arithmetic does not support.

**Cost:** declared `17,136` placements (`16,056` census + `1,080` selector population) at the measured
`0.0817` s per placement plus the control read's `60` fits: about `1,950` s, declared wall `2,700` s, declared
peak `3,072` MiB. Measured wall, peak RSS and `git_dirty` are recorded in the receipt whatever they are.

**Disk:** about `1.1` MB for the report (one row per board), no other artifact.

**Learning-path:** a client-free selector that holds no regression and serves the clients at their label-chosen
levels moves the family's binding term from selection to resolution, which EXP-108b already localised at the
`0.03`-cell rung. A selector that trades one client for another closes the selection route and leaves the
family where EXP-108b left it.

**Rejected directions, not re-opened:** a continuous estimator of the basis (closed by EXP-095 and EXP-038);
a client field or a case-name lookup (not available at inference, and the point of the pass); a wider family
(`more pitch pairs or finer origins` would re-run EXP-107's and EXP-108's cost argument - `not re-run`, `not
re-opened`); a decoder change (EXP-082's decode is imported unchanged); pooling the three clients into one
score (V-322's board-denominator error, `not re-opened`).

**Expected outcome:** most likely `selection-safe-inert` or `selection-trades`: geometry separates the mobile
and console families by aspect and pitch, so a geometry scorer can plausibly hold the mobile clients where the
feature selector dropped `mobile_dark_v4` from `10` to `2`, but it cannot be expected to reach the label-chosen
`15`/`43` without the labels.

**What it does not touch:** the granted read (`396` of `444` at `0.001025`), `read103b-unadmitted`, the
`26.417x` wall, the frame admission's nulls, the `166` captures, EXP-107's and EXP-108's verdicts, and any
product claim. This pass happens at the census only.

**Replaces:** nothing. EXP-108b remains the governing family card and is not edited.
## EXP-109b - the selection route, re-issued with the record's card syntax: can record geometry choose the placement without the client?

**Replaces EXP-109, and nothing else.** EXP-109's pass (`runs/exp109-job-r1.json`) is a complete run of this
design; its card wrote its clauses as bold labels rather than the `- Field:` bullets every other card uses, and
`tests/test_workflow_contract.py` requires the bullet form. Cards are not edited after their run, so the design is
re-issued unchanged - same arms, same family, same bars, same thresholds - and re-run. No criterion moves: this
card is a reformat of EXP-109, and if its numbers differ from the EXP-109 pass, that is a determinism finding and
not a licence to prefer either.

- Question: does a selector restricted to information **observable at inference** reproduce the family's
  per-client choices without naming the client, and can the no-regression clause hold without it? The family is
  `basis-inert` (reach `2`/`32`/`75`); its features-only selector reads `2`/`2`/`44` exact and `6`/`6`/`77`
  decoded against committed stage `0`/`10`/`24`, so `mobile_dark_v4` **falls** `10 -> 6`; the label-chosen
  per-client rule is `2`/`15`/`43`.
- Mechanism: the same `36` declared placements as EXP-108/108b (four pitch pairs `(1,1)`, `(1.017,1.007)`,
  `(1.017,1)`, `(1,1.007)` crossed with nine origins at `0.6` cells), the same committed exact support decode, and
  a scorer that sees **only record geometry** - image width and height, aspect, the stage's own cell pitch and
  anisotropy in pixels, the board's pixel extent and position, cell area - together with the candidate's own
  parameters. Arm `S` is EXP-108b's feature-pooled scorer on the same `30` boards, `300` steps and learning rate,
  so `S` must replicate `2`/`2`/`44` and the two arms differ only in inputs. Arm `P` is the label-chosen
  per-client pair: an instrument, never a product.
- Information: one run analyses; the census and the selector population are both training-split boards; no arm
  sees a development client. Not available to any arm: client identity, phase, the post, the truth, the seed, any
  cross-view agreement. A geometry selector that merely re-derives the client is a finding about a proxy.
- Generalization: across the three held-out clients and their `444` representable boards, read per client: a
  client-free selector is useful only if `console >= 0`, `mobile_dark_v4` does not fall below `10` and
  `mobile_light_v4` does not fall below `24`.
- Population: the committed census exactly - `446` rows = `444` representable + `2` unsupported truths, of which
  one is granted-exact - scored on both denominators: control `34`/`444` stage and `300`/`444` granted,
  `34`/`446` and `301`/`446` over rows, per-client rows `146`/`150`/`150` and representable `145`/`149`/`150`,
  per-client stage `0`/`10`/`24` and granted `106`/`44`/`150`. The tail client is `console_tv_v4` at `145` boards
  (V-322), its gate `138`, its move bar `14`, its carry bar `69`.
- Admission: the control must reproduce `34`/`444` stage and `300`/`444` granted (`301`/`446` all rows) with every
  per-client count and sum closing, all `446` census boards present and all `444` representable, arm `S` must
  reproduce `2`/`2`/`44`, and both scorers must be fitted on the same `30` boards. `C` is the committed baseline
  named above.
- Kill: selection is **closed** at the committed stage counts `0`/`10`/`24` unless a client-free arm keeps every
  client at or above its own count (`console >= 0`, `mobile_dark_v4 >= 10`, `mobile_light_v4 >= 24`) and serves at
  least one client at its label-chosen level (`2`/`15`/`43`). `selection-trades` if any client falls below `0`/`10`/`24`,
  `selection-safe-inert` if none falls and none is served, `selection-holds` if the clause holds and at least one
  client reaches its oracle figure. A pass that only reproduces `2` of `145` tail boards does not move the family.
- Cost: declared `17,136` placements (`16,056` census + `1,080` selector population) at the measured `0.0817` s
  per placement plus the control read's `192` fits: about `1,950` s, declared wall `2,700` s, declared peak
  `3,072` MiB. The EXP-109 pass paid `1,775.391` s and `2,912,329,728` B; measured wall, peak and `git_dirty` are
  recorded in the receipt whatever they are.
- Disk: about `1.0` MB for the report, no other artifact.

**Learning-path:** a client-free selector that holds no regression and serves the clients at their label-chosen
levels moves the family's binding term from selection to resolution, which EXP-108b localised at the `0.03`-cell
rung. A selector that trades one client for another closes the selection route and leaves the family where
EXP-108b left it.

**Rejected directions, not re-opened:** a continuous estimator of the basis (closed by EXP-095 and EXP-038); a
client field or a case-name lookup (not available at inference, and the point of the pass); a wider family
(`more pitch pairs or finer origins` re-runs EXP-107's and EXP-108's cost argument - `not re-run`,
`not re-opened`); a decoder change (EXP-082's decode is imported unchanged); pooling the three clients into one
score (V-322's board-denominator error, `not re-opened`); the delivered `6`/`6`/`77` read as a recovery (V-325).

**Expected outcome:** `selection-trades` or `selection-safe-inert`: geometry separates console from mobile by
aspect, so a geometry scorer can plausibly hold the mobile clients where the feature selector dropped
`mobile_dark_v4` from `10` to `2`, but it cannot reach the label-chosen `15`/`43` without the labels.

**What it does not touch:** the granted read (`396` of `444` at `0.001025`), `read103b-unadmitted`, the `26.417x`
wall, the frame admission's nulls, the `166` captures, EXP-107's and EXP-108's verdicts, and any product claim.
Keypoint *spread* and per-record colour statistics are not among the covariates and nothing here speaks to them.
## EXP-110 - the full record-observable covariate set: keypoint spread and the record's own colour

- Question: does a selector restricted to **every covariate actually present in the record** - EXP-109b's eleven
  image covariates, **keypoint scale and spread**, and **per-record colour and skin statistics** - reproduce the
  oracle per-client gains, and can the no-regression clause (`console` stage `>= 0`, `mobile_dark_v4` not below
  `10`) hold without naming the client? EXP-109b closed the route on geometry alone (`G4` `0`/`2`/`3`, dark
  `10 -> 2`, light `24 -> 3`) and named these two families as untested. This pass tests them.
- Mechanism: the same `36` declared placements (four pitch pairs `(1,1)`, `(1.017,1.007)`, `(1.017,1)`,
  `(1,1.007)` crossed with nine origins at `0.6` cells), the same committed exact support decode, the same
  `30`-board selector population, `300` steps, learning rate `3e-3` and seed. Arm `G5` is a `32`-input scorer
  ( `26` covariates + the candidate's `6` parameters) reading: size, aspect, cell pitch, anisotropy, board extent
  and position, cell area; the **grid-line edge profiles against the stage's own lattice** (best-peak offset sd in
  cells per axis, share of predicted lines found, peak strength over profile mean); and the record's **colour and
  skin** (mean R/G/B, luma mean and sd, saturation, weighted hue cosine and sine, gradient energy). Arms `S`
  (EXP-108b's feature selector) and `G4` (EXP-109b's geometry selector) are re-fitted on the same boards, so the
  three arms differ in inputs and nothing else.
- Information: one run analyses; the census and the selector population are both training-split boards. Not
  available to any arm: client identity, phase, the post, the truth, the seed, cross-view agreement, and any
  label-derived quantity. The stage exposes a lattice and not a keypoint list, so "keypoint spread" is measured
  as the raster's line peaks against that lattice and is named exactly that, not as a detected keypoint set.
- Generalization: across the three held-out clients and their `444` representable boards, read per client. A
  client-free selector is useful only if `console >= 0`, `mobile_dark_v4 >= 10` and `mobile_light_v4 >= 24`.
- Population: the committed census exactly - `446` rows = `444` representable + `2` unsupported truths, of which
  one is granted-exact - scored on both denominators: control `34`/`444` stage and `300`/`444` granted,
  `34`/`446` and `301`/`446` over rows, per-client rows `146`/`150`/`150` and representable `145`/`149`/`150`,
  per-client stage `0`/`10`/`24` and granted `106`/`44`/`150`. The tail client is `console_tv_v4` at `145` boards
  (V-322), its gate `138`, its move bar `14`, its carry bar `69`.
- Admission: the control must reproduce `34`/`444` stage and `300`/`444` granted (`301`/`446` all rows) with every
  per-client count, both denominators and all six sums closing; `446` census boards must be present with `444`
  representable; arm `S` must reproduce `2`/`2`/`44` and arm `G4` must reproduce `0`/`2`/`3`, or the instrument is
  refused as broken. The baseline named above is `C`, the committed read; no other number is compared to a
  remembered one.
- Kill: selection stays **closed** at the counts `0`/`10`/`24` unless `G5` keeps every client at or above its own
  committed count (`console >= 0`, `mobile_dark_v4 >= 10`, `mobile_light_v4 >= 24`) and serves at least one client
  at its label-chosen level (`2`/`15`/`43`). `covariate-trades` if any client falls, `covariate-safe-inert` if
  none falls and none is served, `covariate-holds` if the clause holds and at least one client reaches its oracle
  figure, `covariate-refusal` if the control, the `S` replication or the `G4` continuity fails.
- Cost: declared `17,136` placements (`16,056` census + `1,080` selector population) at the measured `0.0817` s
  per placement plus `192` control-read fits and three selector fits: about `2,000` s, declared wall `2,700` s,
  declared peak `3,584` MiB. Measured wall, peak RSS and `git_dirty` are recorded in the receipt whatever they are.
  (Amended before this pass ran, not after: the peak was declared at `3,072` MiB, and the runner's launch-budget
  rule requires `1.25x` the family's largest measured peak - `2,750.7` MiB at `runs/exp109b-job-r1.json`, so
  `3,438.3` MiB - which `3,072` does not clear. Nothing else moved.)
- Disk: about `1.4` MB for the report (one row per board carrying `26` covariates), no other artifact.

**Learning-path:** if `G5` holds no regression and serves a client, the selection route is rescued on covariates
that exist at inference and the family's binding term is resolution, as EXP-108b localised it. If it trades a
client, the closure extends to the mission's enumerated covariate families and the record states which covariate
separates which client pair and which does not - printed from the instrument's per-covariate table, not asserted.

**Rejected directions, not re-opened:** a continuous estimator of the basis (EXP-095, EXP-038); the client field or
a case-name lookup (not available at inference); a wider family (`more pitch pairs or finer origins` - `not
re-run`); a decoder change (EXP-082's decode, imported unchanged); pooling the clients into one score (V-322);
reading the delivered `6`/`6`/`77` as a recovery (V-325); `301/444` (V-324).

**Expected outcome:** a real chance of `covariate-holds` on `mobile_light_v4`: the two mobile clients differ in
skin, so colour may express the split that geometry could not. If the held-out clients' colours fall outside the
training mix, `G5` will fit its `30` boards and still trade - the report prints each arm's training accuracy so
the two cases are distinguishable.

**What it does not touch:** the granted read (`396` of `444` at `0.001025`), `read103b-unadmitted`, the `26.417x`
wall, the frame admission's nulls, the `166` captures, EXP-107's, EXP-108's and EXP-109's verdicts, and any
product claim. The `2`-of-`145` tail and the `106`/`76`/`5`/`0`/`0` falloff carry no weight in this verdict.
## EXP-110b - the full record-observable covariate set, re-issued with a separability table that computes (V-328)

**Replaces EXP-110, and nothing else.** EXP-110's pass ran to completion (`runs/exp110-job-r2.json`, `passed`,
control `34`/`444` and `300`/`444`, `S` `2`/`2`/`44`, `G4` `0`/`2`/`3`, `G5` `0`/`8`/`8`, verdict
`covariate-trades`), but its **separability table printed `0.0` for every covariate**: the mobile client list was
filtered from the per-board label list (`290` entries) instead of the distinct client set, so `len(mobile) == 2` was
never true and the gap branch never ran. The mechanism numbers are untouched by that defect; the table is the
pass's stated reason, so the instrument is corrected and the pass re-issued. Recomputed offline from the committed
rows, the true mobile gaps are `hue_sin` `20.778`, `hue_cos` `4.830`, `blue` `2.493`, `saturation` `1.644` - the
clients are separable by colour, which is exactly what this re-issue must print from the instrument rather than
from this paragraph.

- Question: does a selector restricted to **every covariate actually present in the record** - EXP-109b's eleven
  image covariates, **keypoint scale and spread**, and **per-record colour and skin statistics** - reproduce the
  oracle per-client gains, and can the no-regression clause (`console` stage `>= 0`, `mobile_dark_v4` not below
  `10`) hold without naming the client?
- Mechanism: the same `36` declared placements (four pitch pairs `(1,1)`, `(1.017,1.007)`, `(1.017,1)`,
  `(1,1.007)` crossed with nine origins at `0.6` cells), the same committed exact support decode, the same
  `30`-board selector population, `300` steps, learning rate `3e-3` and seed. Arm `G5` is a `32`-input scorer
  (`26` covariates + the candidate's `6` parameters): size, aspect, cell pitch, anisotropy, board extent and
  position, cell area; the **grid-line edge profiles against the stage's own lattice** (best-peak offset sd in
  cells per axis, share of predicted lines found, peak strength over profile mean); and the record's **colour and
  skin** (mean R/G/B, luma mean and sd, saturation, weighted hue cosine and sine, gradient energy). Arms `S` and
  `G4` are re-fitted on the same boards, so the three arms differ in inputs and nothing else. The only change from
  EXP-110 is that the separability table now groups the distinct clients.
- Information: one run analyses; the census and the selector population are both training-split boards. Not
  available to any arm: client identity, phase, the post, the truth, the seed, cross-view agreement, and any
  label-derived quantity. The stage exposes a lattice and not a keypoint list, so "keypoint spread" is measured as
  the raster's line peaks against that lattice and is named exactly that.
- Generalization: across the three held-out clients and their `444` representable boards, read per client. A
  client-free selector is useful only if `console >= 0`, `mobile_dark_v4 >= 10` and `mobile_light_v4 >= 24`.
- Population: the committed census exactly - `446` rows = `444` representable + `2` unsupported truths, of which
  one is granted-exact - scored on both denominators: control `34`/`444` stage and `300`/`444` granted,
  `34`/`446` and `301`/`446` over rows, per-client rows `146`/`150`/`150` and representable `145`/`149`/`150`,
  per-client stage `0`/`10`/`24` and granted `106`/`44`/`150`. The tail client is `console_tv_v4` at `145` boards
  (V-322), its gate `138`, its move bar `14`, its carry bar `69`.
- Admission: the control must reproduce `34`/`444` stage and `300`/`444` granted (`301`/`446` all rows) with every
  per-client count, both denominators and all six sums closing; `446` census boards must be present with `444`
  representable; arm `S` must reproduce `2`/`2`/`44` and arm `G4` must reproduce `0`/`2`/`3`, or the instrument is
  refused as broken; and the separability table must report a non-zero mobile gap for at least the colour family,
  which is the check that EXP-110 lacked.
- Kill: selection stays **closed** at the counts `0`/`10`/`24` unless `G5` keeps every client at or above its own
  committed count (`console >= 0`, `mobile_dark_v4 >= 10`, `mobile_light_v4 >= 24`) and serves at least one client
  at its label-chosen level (`2`/`15`/`43`). `covariate-trades` if any client falls, `covariate-safe-inert` if none
  falls and none is served, `covariate-holds` if the clause holds and at least one client reaches its oracle
  figure, `covariate-refusal` if the control, the `S` replication, the `G4` continuity or the table fails.
- Cost: declared `17,136` placements (`16,056` census + `1,080` selector population) at the measured `0.0817` s
  per placement plus `192` control-read fits and three selector fits. The `EXP-110` pass measured `2,414` s and
  `3,148,062,720` B, so the runner's launch-budget rule prices this family at `1.25x` that - `3,017` s and `3,753`
  MiB - and the declaration is wall `3,300` s, peak `3,840` MiB. Measured wall, peak RSS and `git_dirty` are
  recorded in the receipt whatever they are.
- Disk: about `1.4` MB for the report (one row per board carrying `26` covariates), no other artifact.

**Learning-path:** if `G5` holds no regression and serves a client, the selection route is rescued on covariates
that exist at inference. If it trades a client, the closure extends to the mission's enumerated covariate families,
and the table printed by this instrument says which family separates which client pair - including the case where a
family separates them and the *rule* still fails to transfer from the training clients to the held-out ones.

**Rejected directions, not re-opened:** a continuous estimator of the basis (EXP-095, EXP-038); the client field or a
case-name lookup (not available at inference); a wider family (`not re-run`); a decoder change (EXP-082, unchanged);
pooling the clients into one score (V-322); reading `6`/`6`/`77` as a recovery (V-325); `301/444` (V-324).

**Expected outcome:** `covariate-trades` again, on the arms' numbers: `G5` fits its `30` boards better than `G4`
(`0.633` against `0.500` training accuracy) and still reads `0`/`8`/`8`, so the re-issue's value is the table and
its admission check, not a changed verdict.

**What it does not touch:** the granted read (`396` of `444` at `0.001025`), `read103b-unadmitted`, the `26.417x`
wall, the frame admission's nulls, the `166` captures, EXP-107's, EXP-108's and EXP-109's verdicts, and any product
claim. The `2`-of-`145` tail and the `106`/`76`/`5`/`0`/`0` falloff carry no weight in this verdict.
## EXP-111 - the enlarged read's admission, decided by a clustered interval over census states

Status: **pre-registered before any EXP-111 scoring receipt exists**, 2026-11-30, under the standing owner grant
in [AGENTS.md](../AGENTS.md) and the settlement recorded in
[RULING_REQUEST_STAGE_CONTROL.md](RULING_REQUEST_STAGE_CONTROL.md) (2026-11-29: the census construction is
approved, the frozen-read control needs no approval because it is stricter, and the **size is a card parameter**).
It **supersedes `read103b-unadmitted`** as the enlargement's governing read. EXP-103b, EXP-103 and EXP-104 are not
edited and their own statuses stand; this card's read is a new, distinct pass.

- Question: with the control question settled and the size a card parameter, does the reader fitted on `1,024`
  training-split groups - the one priced size no pass has run - meet the relaxed release requirement
  `0.000870657` per cell on the `444`-board development census, judged by whether a **clustered** interval over
  census states covers it? May the enlargement be admitted where `read103b-unadmitted` could not be?
- Mechanism: the committed pixel channel (`158` features, `240`-unit MLP, `2,000` full-batch Adam steps, seed
  `20261026`) fitted on `1,024` training-split groups x `3` views = **`3,068` boards / `613,600` cells** (measured
  by the build-only probe `runs/exp111/probe.json`, receipt `runs/exp111-probe-r4-job.json` at `3cbd89b`, cached
  `370.4` MiB `float32`), read at the **granted** lattice and decoded by EXP-082's exact support decode imported
  unchanged. No alphabet, no candidate row, no threshold and no frame arm.
- Information: the census rasters and their granted lattices. Not available: client identity, phase, the truth's
  provenance and any label-derived quantity. The fit population is disjoint from the census by group block
  (`max(fit groups) < min(development groups)`), asserted inside the run.
- Generalization: the three held-out development clients. The interval is drawn over **census states**, not
  boards, because each state is rendered by all three clients (`~149` groups x `3` views = `446` rows); a
  board-level interval would treat three views of one state as independent draws.
- Population: the committed census exactly - `446` rows = `444` representable + `2` unsupported truths, of which
  one is granted-exact. Per-client rows `146`/`150`/`150`; representable `145`/`149`/`150`. Bar population is the
  `444`.
- Metric: per-cell error `e = (FP + FN) / known_cells` over the `444`, with a **clustered percentile interval**
  (`2.5`/`97.5`) from `10,000` bootstrap replicates that resample census groups (states) and keep every board of
  a chosen state; seed `20261130`. Beside it: exact boards, per-client error and exact count, and the near/far
  split at `0.25` cells of stage displacement.
- Admission: the frozen-read control must reproduce `34`/`446` stage and `301`/`446` granted **before any
  treatment number is computed** (committed `192`-board read refitted inside the run from
  `runs/exp094/cache/read.npz`); the census must be `446` boards / `444` representable / `2` unsupported truths;
  replay must fail on `0` of the `444`; the fit population must equal the declared `3,068` boards / `613,600`
  cells; the emitter must agree with EXP-094's scalar reference on `400` pairs at `< 1e-9`. A failure is the
  result, recorded as a refusal, never a number.
- Kill: numeric and read from the interval. **`exp111-admitted`** iff the clustered upper bound is `<= 0.000870657`;
  **`exp111-misses`** iff the clustered lower bound is `> 0.000870657`; **`exp111-indeterminate`** iff the interval
  covers the requirement without its upper bound falling below it. `exp111-void` if replay fails,
  `exp111-protocol` if the census does not reproduce, `exp111-control-refused` if the frozen read diverges. Only
  `admitted` licenses a capability sentence; `indeterminate` is reported as **not admitted**.
- Complete state: **board exactness is measured here; queue, hold and `all_three` are not** - this read has no
  queue or hold head. The report says `not measured` for those terms and never substitutes the board-only count
  for the gate's complete-state figure (the only complete-state measurement in the record is
  `runs/fullparse-read-r1.json`'s `15` cases, `0/15`, and EXP-080's certified `28` cases, hold `1/25`; neither is
  this population).
- Cost: declared wall **`2,800` s**, memory **`3,072` MiB**, `446` work items, one CPU thread. Priced from
  measured stages: the fit at `1,024` groups is `3,068 x 0.3284` s = `1,007.5` s (EXP-104's measured `2,015.682` s
  for `6,138` boards), the census build `218` s, the frozen-read control `~144` s, the census decode `~410` s -
  `~1,780` s, and the `813` s fit-population build is already paid and cached. The declared ceiling is that
  estimate with a `57%` margin, not a target; a run that exceeds it is host evidence and is re-entered, never
  widened to pass.
- Disk: the report is about `1` MB (one row per scored board). The fit cache is `370.4` MiB `float32`, retained
  beside EXP-104's `740.6` MiB `float32` cache, inside the `1.5` GiB retained-bytes line; no weights are kept, and
  the model reproduces from the cache, the seed and the committed schedule.

**Learning-path:** if the interval admits, the enlargement becomes the record's capability read and its number,
population and interval are cited together; if it misses or is indeterminate, the three-point curve
(`512` groups `0.000968`, `1,024` groups this pass, `2,048` groups `0.001025`) says whether the population lever is
saturated at the dtype it is fitted in - a measurement that bounds the read-side lever rather than a new arm. In
both directions the gate's other terms (queue, hold) and the frame stay exactly where they were, and no product
claim follows.

**Rejected directions, not re-opened:** re-scoring `read103b` in place (this is a new labeled read); the stage arm
as a control (read-dependent, EXP-103's finding); seeding or re-running for a better interval (the rule is fixed
here); widening the card after the interval is seen; treating the `444` boards as independent draws (the interval
is clustered over states); substituting board exactness for complete state; three seeds (a separate card); the
audit split; any frame family.

**Expected outcome, written before the run:** **not admitted**, with a point near `0.00099` - between the
`512`-group read's `0.000968` and the `2,048`-group read's `0.001025` - and an interval of roughly `+/-0.00012`.
The informative positive is an upper bound at or below `0.000870657`, which would require the point to land below
about `0.00075`; the informative negative is a lower bound above the requirement, which would say the lever is
saturated at every size the record has run.

**What it does not touch:** the granted read (`396` of `444` at `0.001025`, EXP-104), `read103b-unadmitted`'s own
status as a pass (it remains unadmitted; this card is its successor), the `26.417x` wall (scoped to the
`240`/`1,024` weights), the frame admission's nulls, `coverage-null`, the `166` captures (`0/166`), and any
product claim.

## EXP-112 - the variance read: can per-cell error be resolved against the requirement at all?

Status: **pre-registered before any EXP-112 census row or scoring output exists**, 2026-11-30, under the standing
owner grant in [AGENTS.md](../AGENTS.md) and the settlement in
[RULING_REQUEST_STAGE_CONTROL.md](RULING_REQUEST_STAGE_CONTROL.md) (2026-11-29: the census construction is
approved, the frozen-read control needs no approval because it is stricter, and the sizes are card parameters).
It **does not revise EXP-111**: `exp111-indeterminate` stands as written, and this card measures the term that
verdict named as binding - interval precision, not the fit.

- Question: EXP-111's interval `[0.000564330, 0.001131243]` over `200` states covers the `0.000870657`
  requirement while its point `0.000833333` sits below it. Is that a property of the read or of the census's
  **cluster count**? With the read frozen and the state population enlarged to the whole held-out pool, does the
  clustered interval stop covering the requirement - and if not, how many states would it take?
- Mechanism: the model EXP-111's shards wrote, loaded from `runs/exp111/model.npz` and **not refitted** (no fit
  population, no seed, no step count and no learning rate is touched by this pass). The census is every
  development group: `1,728` groups x `3` client views = **`5,184` boards**, read at the granted lattice and
  decoded by EXP-082's committed exact support decode imported unchanged. No alphabet, no candidate row, no
  threshold, no frame arm.
- Information: the census rasters and their granted lattices. Not available: client identity, phase, the truth's
  provenance and any label-derived quantity. The fit population EXP-111 used is disjoint from this census by
  group block; this pass spends no fit at all.
- Generalization: the three held-out development clients, over the **whole** held-out state pool (`1,728`
  states). The interval is drawn over states, as in EXP-111, because each state is rendered by all three
  clients; a board-level interval would treat three views of one state as independent draws.
- Population: `5,184` rows, one per (state, client view). Representable rows are counted, not assumed: EXP-111's
  rate implies about `23` unsupported truths, and the report states the measured count. Per-client rows are
  `1,728` each. The bar population is the representable set.
- Metric: per-cell error `e = (FP + FN) / known_cells` over the representable rows, with a **clustered percentile
  interval** (`2.5`/`97.5`) from **`10,000`** bootstrap replicates resampling census **states**, seed
  **`20261130`**. Beside it: the half-width, its ratio to EXP-111's `0.000283`, exact boards, per-client error
  and the near/far split at `0.25` cells of stage displacement.
- Admission: the frozen-read control must reproduce `34`/`446` stage and `301`/`446` granted on the committed
  `200`-state census **before any treatment number is computed**; the census must hold all `5,184` rows; replay
  must fail on `0` of the representable rows; no fit may run, and the model's sha256 is recorded. A failure is
  the result, recorded as a refusal, never a number.
- Kill: numeric and read from the enlarged interval. **`exp112-resolved-admitted`** iff the upper bound is
  `<= 0.000870657`; **`exp112-resolved-misses`** iff the lower bound is `> 0.000870657`; **`exp112-unresolved`**
  iff the interval still covers the requirement. `exp112-control-refused` if the frozen read diverges, and
  `exp112-protocol` if the census does not reproduce. On `unresolved` the report must state the half-width, its
  ratio to `0.000283`, and the cluster count `n* = clusters x (half_width / |point - requirement|)^2` that would
  separate the gap, so the record answers the question instead of merely re-measuring it.
- Complete state: **queue, hold and `all_three` are not measured** - they are out of scope for this pass, which
  changes only the state population of a board read. The report says `not measured` for those terms and never
  substitutes the board-only count for the gate's complete-state figure.
- Cost: the census is `5,184` boards at the measured `1.453` s/board = `7,532` s, so it is sharded into **four**
  jobs of `432` groups (`1,296` boards, `~1,882` s each); one score job runs the control (`184` s), the decode
  (`~330` s) and the bootstrap (`~60` s). Declared ceiling **`2,800` s per job**, memory **`2,048` MiB**, one CPU
  thread. Pre-run arithmetic on variance: `0.000283 x sqrt(200 / 1,728) = 0.0000963` predicted half-width, and a
  predicted `n* ~ 11,500` states - more than the `1,728` held-out states that exist, which is the answer this
  card is built to confirm or refute, not to assume.
- Disk: census arrays `1.31` GB (`float32` features, `1,728 x 3` rows, memory-mapped), inside the `1.5` GiB
  retained line, beside EXP-104's caches and the EXP-111 report; the score report is about `3` MB. No weights are
  written by this pass.

**Learning-path:** if the interval resolves, the record gains a decided per-cell number at this census and the
requirement is either met or missed there. If it stays unresolved at the whole held-out pool, the resolution
question is answered **negatively for this census construction** - no enlargement of the fit and no re-slicing of
these states can decide it - and the next lever is a different variance structure (a new generator block with
more states, i.e. a new split), which is a later card, not this one. Either way no threshold, bar, decoder,
corpus or frame moves.

## EXP-113 - settling V-333 by execution: the decoder's exact scope on partial known-cell masks

Status: **pre-registered before any EXP-113 measurement exists**, 2026-11-30, under the standing owner grant in
[AGENTS.md](../AGENTS.md). It changes no threshold, no claim status and no declared decision rule: it settles what
`scripts/exact_decode.py` actually does, which is what V-333 recorded as unproven.

- Question: V-333 asserts the committed exact decoder's frontier is unbounded on a board whose known-cell mask is
  partial, and EXP-112 therefore never decoded `1,348` of its `5,184` census rows. Is that true when executed on
  real census boards, and if it is, is exact decoding definable on a partial mask at all - or is the scope of the
  decoder's exactness statement narrower than "validated"?
- Mechanism: the committed decoder imported unchanged (`exact_decode.solve` via `decode_exact`), executed on real
  boards from the committed EXP-112 census with the frozen EXP-111 model. A faithful copy of the committed DP
  (`solve_pinned`, nothing pinned) adds a frontier cap so an unbounded frontier is a recorded refusal rather than
  a killed job. Its fidelity is checked first: on real full-mask boards it must return the committed decoder's
  score and board exactly. Partial-mask rows are then decoded by pinning the unlabelled cells to EXP-047's support
  descent - the completion rule that instrument has always had ("unknown cells carry `margin == 0` and are never
  scored, but may be used as support") - and the DP is exact over the labelled cells.
- Information: the census's cached features, the frozen model, the support invariant. No new rendering, no
  threshold, no fitted weight, no change to the metric.
- Generalization: all `5,184` census rows (`1,728` states x `3` clients), full-mask and partial-mask alike; there
  is no held-out question here, the question is what the code does.
- Population: every row of the committed EXP-112 census. Reconciliation is exhaustive: `5,184` = decoded +
  undecodable-with-reason, with **zero unexplained rows**.
- Metric: the frontier width reached by the committed algorithm at each cell; the count of rows in each class; and
  the per-cell error with the clustered interval on the reconciled decoded set, compared with EXP-112's
  `[0.000849379, 0.001061330]` over `3,812` boards.
- Admission: the copy-fidelity check must reproduce the committed decoder on at least `12` real full-mask boards
  before any partial-mask number is used (score and board identical); the census must hold `5,184` rows; the
  frontier cap must fire as a recorded refusal, never as an allocation failure.
- Kill: **`exp113-bounded`** iff every one of the `5,184` rows is classified as decoded or undecodable with a
  stated reason and the reconciled interval is reported; **`exp113-unbounded`** if any row resists classification;
  **`exp113-control-failed`** if copy fidelity fails. No verdict here changes `exp112-unresolved`,
  `exp111-indeterminate` or `read103b-unadmitted`.
- Complete state: **queue, hold and `all_three` are not measured** and are out of scope; the board figure is not
  substituted for them.
- Cost: two jobs inside the declared **`2,800` s** ceiling - the evidence job (`12` partial + `12` full boards at
  the `150,000`-state cap) and the reconciliation job (`5,184` rows: `3,836` committed decodes plus `1,348`
  bounded partial decodes, plus the cluster bootstrap). Memory **`1,536` MiB**, one thread.
- Disk: two JSON reports, about `1` MB total; no new arrays, no weights, the census is read memory-mapped.

**Learning-path:** if the boundary proves out, the decoder's claim is narrowed in the record from "validated" to
"validated on full-mask boards, and on partial masks exact over the labelled cells modulo EXP-047's completion",
with the exponential-co-optimality argument stated beside it; the `1,348` rows gain a class and a reason, and the
interval is re-reported on whatever decodes.

## EXP-114 - what decision the declared corpus can support: the cluster ceiling on the requirement

Status: **pre-registered before any EXP-114 measurement exists**, 2026-11-30, under the standing owner grant in
[AGENTS.md](../AGENTS.md). It moves no threshold, no claim status and no decision rule; it measures whether the
*declared corpus* can reach the precision those rules need.

- Question: EXP-112 priced `n* = 2,824` states to separate the `0.000083` gap at a clustered `95%` two-sided
  interval and found `1,728` available. The declared v4b block (`holdout_v4.BOARD_BLOCKS`) gives development
  `1,728` and audit `576`. Does **any** allocation inside the declared corpus reach `n*`, and if not, how far short
  is it and what would the read have to be for `2,304` states to decide?
- Mechanism: closed-form cluster-robust variance for the per-cell ratio, computed from the committed census's own
  per-state totals `(wrong, known)` - the same estimator EXP-112's cluster bootstrap approximated. No rendering,
  no refit, no new checkpoints; the split sizes come from the committed declarations, not from prose.
- Information: the committed `5,184`-row census (features + the frozen EXP-111 model + labels), `n = 1,728`
  clusters, the committed requirement `0.000870657`, and `holdout_v4.BOARD_BLOCKS`.
- Generalization: this is a bound on the corpus as declared, not on any sample. It applies to every future pass
  that scores the requirement on this split.
- Population: every state of the committed development split (`1,728`) and the declared audit block (`576`),
  `2,304` in total; the metric is unchanged (per-cell error over known cells, clustered by state).
- Metric: cluster-robust standard error of the ratio at `1,728` clusters; `n*` for the two-sided `95%`, one-sided
  `95%` and one-sided `90%` rules; the maximum attainable `n` (`2,304`); the smallest gap decididable at `2,304`;
  and the point estimate that would be needed at `2,304` to clear the requirement under the standing rule.
- Admission: the closed-form standard error must reproduce EXP-112's recorded half-width `0.000105975` (within
  `1%`) **before** any ceiling number is used; the census must hold `5,184` rows and `1,728` scored states; the
  declared blocks must sum to `9,216` groups.
- Kill: **`exp114-corpus-cannot-decide`** iff `n*(95% two-sided) > 2,304`; **`exp114-corpus-can-decide`**
  otherwise; **`exp114-control-failed`** if the standard-error control misses. No verdict here changes
  `exp112-unresolved`, `exp111-indeterminate` or `read103b-unadmitted`.
- Complete state: **queue, hold and `all_three` are not measured**; the board figure is not substituted for them.
- Cost: one job, declared **`2,800` s** ceiling, `1,536` MiB, one thread - `3,812` committed decodes plus
  arithmetic (`~70` s expected, measured under the same code path as EXP-113's reconcile).
- Disk: one JSON report, under `10` KB; no arrays, no weights, the census read memory-mapped.

**Learning-path:** if the corpus cannot decide, the finding is a corpus bound, not a measurement failure, and the
record must say plainly that the requirement is unreachable inside the declared block - with the two owner-level
routes priced (a larger declared corpus, or a weaker pre-registered rule) and the point estimate that would make
`2,304` states sufficient. No new generator block is opened under this card.

## EXP-115 - the corpus ceiling, controlled on the bootstrap itself (replaces EXP-114)

Status: **pre-registered before any EXP-115 measurement exists**, 2026-11-30, under the standing owner grant in
[AGENTS.md](../AGENTS.md). It replaces EXP-114, which is retained as a failed pass: EXP-114's admission required its
closed-form standard error to reproduce EXP-112's recorded percentile half-width within `1%`, and it missed by
`1.21%` (`0.000107261` vs `0.000105975`, `runs/exp114/report.json`, verdict `exp114-control-failed`). The numbers it
would have reported are therefore refused, and this card controls on the estimator that produced the record instead
of on a different one.

- Question: does any allocation inside the declared v4b corpus reach the states the requirement needs, and how far
  short is it?
- Mechanism: the same cluster bootstrap EXP-112 ran (states resampled with replacement, `10,000` replicates, seed
  `20261130`, percentile `2.5/97.5`), first at the committed `1,728` clusters - where it must reproduce the recorded
  interval - then at the declared ceiling `2,304`, where the same states are resampled at that count so the
  half-width is measured rather than extrapolated. `n*` is then read from the measured pair, with the exponent
  checked against the `1/sqrt(n)` prediction instead of assumed.
- Information: the committed census's per-state totals `(wrong, known)`, the frozen EXP-111 model, the committed
  requirement, and `holdout_v4.BOARD_BLOCKS`.
- Generalization: a bound on the corpus as declared, not on any sample.
- Population: the `1,728` development states and the declared `576`-state audit block, `2,304` in total; metric
  unchanged.
- Admission: the `1,728`-cluster bootstrap must reproduce EXP-112's recorded point `0.000953568` and interval
  `[0.000849379, 0.001061330]` to within `1e-6` relative **before** any ceiling number is used; the declared blocks
  must sum to `9,216` groups.
- Kill: **`exp115-corpus-cannot-decide`** iff `n* > 2,304`; **`exp115-corpus-can-decide`** otherwise;
  **`exp115-control-failed`** if the reproduction misses.
- Complete state: **queue, hold and `all_three` are not measured**; the board figure is not substituted.
- Cost: one job, `2,800` s ceiling, `1,536` MiB, one thread - `3,812` committed decodes plus two bootstraps
  (`~90` s expected).
- Disk: one JSON report under `10` KB; no arrays, no weights.

**Learning-path:** if the corpus cannot decide, record the shortfall in states and the point estimate that would
make `2,304` sufficient, and price only owner-level routes (a larger declared corpus, or a weaker pre-registered
rule). No generator block is opened and no rule is chosen from this data.

## EXP-116 - the corpus cannot admit: the admission inequality and what each size buys

Status: **pre-registered before any EXP-116 measurement exists**, 2026-12-01, under the standing owner grant in
[AGENTS.md](../AGENTS.md). It changes no threshold, no requirement and no claim status; it measures what the
standing decision rule can return at *any* corpus size, and prices the sizes.

- Question: EXP-115 showed the declared corpus's `2,304` non-training states do not separate the `0.000083` gap.
  But the rule reads the **upper** bound (`EXP-111`: `admitted` iff `upper <= 0.000870657`), and a percentile
  interval brackets its own point, which is `0.000953568` - already `1.0952x` the requirement. Can any number of
  states admit this read, or can corpus growth only ever produce a decisive **miss** - and if so, what does each
  affordable size buy for that verdict?
- Mechanism: the committed census's per-state totals `(wrong, known)` and the record's own cluster bootstrap
  (states resampled with replacement at a declared count, `10,000` replicates, seed `20261130`, percentile
  `2.5`/`97.5`). Two thresholds follow from `point -+ half_width(n)` on the same estimator: admission at `n`
  requires `point <= requirement - half_width(n)`, which is strictly below the requirement for every finite `n`;
  a decisive miss at `n` requires `point > requirement + half_width(n)`. No rendering, no refit, no decode change:
  the `3,812` decodes re-run exactly as EXP-113's reconcile ran them, on EXP-111's model with `refit: false`.
- Information: the census features, labels and frozen model, the committed requirement, and
  `holdout_v4.BOARD_BLOCKS`. Not available: any new state, any fitted weight, any client identity.
- Generalization: the whole held-out development pool (`1,728` states), and resampled corpora of declared sizes
  standing in for corpora that do not exist. A resampled interval is the record's estimator applied at that size,
  not a claim about a specific future corpus.
- Population: `5,184` census rows; `3,812` representable and scored as in EXP-112/113; `1,728` state clusters;
  resample sizes `2,304` (development + audit), `2,699` (measured `n*`), `3,264` and `6,737`.
- Metric: the clustered interval at each size; the point each size would require to admit and to miss; per size
  the new states, boards at three views, rendering seconds at EXP-112's measured `1.453` s/board and the additive
  `GROUP_SPACE` it would need; the audit-split bound; the zero-error corpus bound; and the modelled probability of
  a decisive miss, **labelled as a model calibrated on the two measured endpoints, never as a measurement**.
- Admission: the `1,728`-cluster bootstrap must reproduce EXP-112's point `0.000953568` and interval
  `[0.000849379, 0.001061330]`, and the `2,304`-cluster run must reproduce EXP-115's
  `[0.000865123, 0.001046037]` together with its exponent `0.5504` and `n* = 2,699.116`, each within `1e-6`
  relative **before any curve number is used**; the census must hold `1,728` scored states; the declared blocks
  must sum to `9,216` groups.
- Kill: **`exp116-corpus-cannot-admit`** iff the admission threshold `requirement - half_width(n)` lies below the
  measured point at every considered size with `n > 1,728` and the curve is reported;
  **`exp116-admission-reachable`** iff some such size has `requirement - half_width(n) >= point`;
  **`exp116-control-failed`** if either reproduction misses.
- Complete state: **queue, hold and `all_three` are not measured**; the board figure is not substituted.
- Cost: one job, `900` s ceiling, `1,536` MiB, one thread - `3,812` committed decodes plus five bootstraps
  (`~60`-`120` s expected).
- Disk: one JSON report under `20` KB; no arrays, no weights, the census read memory-mapped.

**Learning-path:** if no size admits, the states route is closed by arithmetic rather than by purchase: admission
needs a read improvement of at least `8.7%` at infinite corpus (`19.8%` at the declared `1,728`), and the purchase
curve states what each size buys for the *opposite* verdict. The record then says plainly that a larger corpus is
a purchase of confidence in a miss, not a route to admission, so the next object is read-side or the product path
- not another corpus block. No generator block is opened, no `GROUP_SPACE` or `BOARD_BLOCKS` change is made, and
`exp111-indeterminate`, `exp112-unresolved` and `exp115-corpus-cannot-decide` stand as written.

## EXP-117 - the residual census: the `64` cells that separate this read from the requirement, and where they sit

Status: **pre-registered before any EXP-117 measurement exists**, 2026-12-01, under the standing owner grant in
[AGENTS.md](../AGENTS.md). It changes no threshold, requirement, claim status, corpus, frame or rule; it is a
recompute-only attribution of the read the record already has.

- Question: EXP-116 closed the corpus route by arithmetic - admission needs a read `>= 8.7%` better at *any*
  corpus. In the units the read is actually scored in that gap is finite and small: `3,812` boards x `200` known
  cells = `762,400` cells, `727` of them wrong (`727 / 762,400 = 0.000953568`), and the requirement `0.000870657`
  admits at most `663` wrong cells - so **`64` cells**, `8.8%` of this read's errors, separate it from the
  requirement. Where are those cells? Is the residual concentrated in a **local** stratum - a single cell
  position, row, column or board - whose complete repair would close the `64`, or is it diffuse, so that no
  spatially targeted read change can close it?
- Mechanism: the committed decode re-run unchanged (EXP-113's reconcile path: `exp113_partial_decode.margins` ->
  `exact_decode.decode_exact` on EXP-111's frozen `runs/exp111/model.npz`, `refit: false`), then a per-cell census
  of the wrong cells. Each wrong cell is attributed by client, view, row (`0`-`19`), column (`0`-`9`), truth
  occupancy, error type (false positive / false negative), the board's stage displacement (near `<= 0.25` / far,
  EXP-112's split) and its own `|margin|` quartile. For each stratum the report gives the cells it holds, the
  wrong cells it holds, its error rate, its share of all wrong cells, and the **oracle bound** - the point if
  every wrong cell in that stratum were corrected for free, `(727 - wrong_S) / 762,400`, labelled an oracle bound
  and never a read improvement or an available lever. No render, no fit, no decode change, no new state.
- Information: the committed census (`runs/exp112/census`, `5,184` memory-mapped rows), EXP-111's frozen model and
  the committed requirement. Not available: any new board, any refit, any rule chosen from this data.
- Generalization: the whole held-out development pool that EXP-112 scored (`1,728` states / `3,812` representable
  boards). No subsetting; no audit-split or complete-state behaviour is claimed.
- Population: `5,184` census rows, `3,812` scored exactly as EXP-112 scored them, `1,728` state clusters,
  `762,400` known cells and `727` wrong cells expected.
- Metric: exact cell counts (known, wrong, exact boards), the admission capacity `663` cells and the gap `64`;
  wrong-cell counts and error rates by each declared stratum; the worst cell position, row, column and board and
  their shares; the board-level distribution of wrong cells; the board count whose complete repair would remove
  `64` cells; and, as a secondary line, the threshold read's own cell count to show what the support decode
  contributes.
- Admission: the pass is scored only if this recompute reproduces EXP-112 exactly - point `0.0009535676810073452`,
  interval `[0.0008493788449372147, 0.0010613297305997126]`, `3,812` boards, `3,407` exact, `1,728` clusters - each
  within `1e-6` relative, and the totals reconcile to `762,400` known cells and `727` wrong cells.
- Kill: **`exp117-residual-local`** iff some **local** stratum (one cell position of `200`, one row of `20`, one
  column of `10`, or one board of `3,812`) has a complete repair that removes `>= 64` cells, which is reported
  with the stratum and its oracle point; **`exp117-residual-diffuse`** iff no local stratum removes `64`, so the
  best local repair is reported with the cells it would need; **`exp117-control-failed`** if the recompute misses
  EXP-112. Whole-population strata (a client, a view, an error type) trivially exceed `64` cells and are reported
  as population bounds only - repairing an entire client for free is not a lever and is never counted as one.
- Complete state: **queue, hold and `all_three` are not measured**; the board figure is not substituted.
- Cost: one job, `900` s ceiling, `1,536` MiB, one thread - `3,812` committed decodes plus arithmetic (`~60`-`120`
  s expected).
- Disk: one JSON report under `40` KB; the census read memory-mapped, no arrays written.

**Learning-path:** if the residual is diffuse, the read route closes with an attribution instead of a percentage:
the `64` cells are spread across every local stratum, so no client-, row-, column- or position-targeted change can
close them, and the only remaining read object is a whole-read change that must be pre-registered against the
`64`-cell gap. If it is local, the named stratum is the first pre-registerable read lever since EXP-111 and is
priced before anything is built. Nothing moves: `exp111-indeterminate`, `exp112-unresolved`,
`exp115-corpus-cannot-decide`, `exp116-corpus-cannot-admit` and `read103b-unadmitted` stand; no generator block,
no `GROUP_SPACE`/`BOARD_BLOCKS` change, no refit and no rule chosen from this data.

## EXP-118 - the residual under truth: is the floor concentration the read's or the population's?

Status: **pre-registered before any EXP-118 measurement exists**, 2026-12-02, under the standing owner grant in
[AGENTS.md](../AGENTS.md). It changes no threshold, requirement, claim status, corpus, frame or rule; it is a
recompute-only conditioning of the read the record already has.

- Question: EXP-117 put the `64`-cell gap in the floor rows (`0`-`4`, `446` of `727`, `61.3%`) and the middle
  columns (`3`-`7`, `593`, `81.6%`) and named what it could not separate: the floor is also where occupancy is
  densest, so those errors may be a property of the **read** (it errs more wherever the stack is, at equal truth) or
  of the **population** (there are more occupied cells near the floor to disagree with, and the `64` cells have no
  local address at all). Which is it, and does any local stratum's **excess over its truth-class prediction** still
  cover the `64` cells?
- Mechanism: the committed decode re-run unchanged (EXP-113's reconcile path: `exp113_partial_decode.margins` ->
  `exact_decode.decode_exact` on EXP-111's frozen `runs/exp111/model.npz`, `refit: false`), then a per-cell census
  conditioned on truth. The record already has two conditional rates because it has two error classes: of `158,154`
  occupied truth cells, `314` are read empty (a false negative, `0.001985`); of `604,246` empty truth cells, `413`
  are read occupied (a false positive, `0.000683`) - the read errs `2.905x` more often on an occupied cell. A
  stratum `S` is therefore *predicted by the population* to hold
  `expected(S) = N_occupied(S) * 314/158,154 + N_empty(S) * 413/604,246` wrong cells, and its **excess** is
  `observed(S) - expected(S)`: the part the truth classes do not explain. The pass computes that excess for a cell
  position, a row, a column, a board, and each of those crossed with truth occupancy, and reports the client
  crosses `(client x row)` and `(client x column)` as separability bounds only. No render, no fit, no decode change,
  no new state.
- Information: the committed census (`runs/exp112/census`, `5,184` memory-mapped rows with per-cell `labels` and
  `truth_supported`), EXP-111's frozen model, EXP-112's committed point and interval and EXP-117's committed class
  totals. Not available: any new board, any refit, any rule chosen from this data, any render.
- Generalization: the whole held-out development pool EXP-112 scored (`1,728` states / `3,812` representable
  boards), uncut. No audit-split behaviour is claimed, no subset is selected, and no number here is a training-fit
  number.
- Population: `5,184` census rows, the same `3,812` boards EXP-112 scored, `1,728` state clusters, `762,400` known
  cells (`158,154` occupied, `604,246` empty), `727` wrong cells (`314` false negatives, `413` false positives)
  expected.
- Metric: for every stratum `S` the observed wrong cells, the truth-class cell counts (`N_occupied`, `N_empty`), the
  population-predicted wrong cells `expected(S)`, the **excess** `observed - expected`, the conditional rates by
  class, the excess per board, and the **oracle point** if that stratum's excess were removed for free,
  `(727 - max(excess, 0)) / 762,400`, labelled a bound and never a lever; the identity that the excess sums to zero
  over a partition; and one modelled line at most, labelled: the excess in units of its Poisson expectation
  `sqrt(expected(S))`, a model calibrated on the measured totals and never a measurement.
- Admission: the pass is scored only if this recompute reproduces EXP-112 exactly - point
  `0.0009535676810073452`, interval `[0.0008493788449372147, 0.0010613297305997126]`, `3,812` boards, `3,407`
  exact, `1,728` clusters - within `1e-6` relative, and reproduces EXP-117's committed totals to the digit:
  `762,400` known, `727` wrong, `314` false negatives, `413` false positives, `158,154` occupied, `604,246`
  empty. Otherwise `exp118-control-failed`.
- Kill: **`exp118-residual-read`** iff some **local** stratum - a cell position of `200`, a row of `20`, a column
  of `10`, a board of `3,812`, or one of those crossed with truth occupancy - has an excess of `>= 64` cells, the
  gap EXP-117 found; it is reported with the stratum, its truth-class counts, its excess and its oracle point.
  **`exp118-residual-population`** iff no local stratum reaches `64`, so the concentration EXP-117 found is
  occupancy density and the `64` cells have no local address. **`exp118-control-failed`** if the recompute misses
  EXP-112 or EXP-117. A client-crossed or whole-population stratum is a separability bound and is never counted as
  a local answer.
- Complete state: **queue, hold and `all_three` are not measured**; the board figure is not substituted.
- Cost: one job, `900` s ceiling, `1,536` MiB, one thread - `3,812` committed decodes plus arithmetic
  (`~90`-`180` s expected).
- Disk: one JSON report under `80` KB; the census read memory-mapped, no arrays written.

**Learning-path:** if the excess survives at a local stratum, the concentration is the read's, at equal truth, and it
has a named lattice, so the next card prices a read change there - `stage_displacement` is already known inexact
(`346` of `3,812` boards placed the stage exactly in EXP-112's census) and is the one geometric term in the record
that could carry it. If the excess dissolves, the `64` cells are the population's dense floor, no lattice-targeted
change exists, and the read route's only remaining object is a whole-read change pre-registered against the `64`
cells. Nothing moves: the requirement `0.000870657`, the decision rule, `exp111-indeterminate`,
`exp112-unresolved`, `exp115-corpus-cannot-decide`, `exp116-corpus-cannot-admit`, `exp117-residual-local` and
`read103b-unadmitted` stand; no generator block, no `GROUP_SPACE`/`BOARD_BLOCKS` change, no refit and no rule
chosen from this data.

## EXP-119 - one lattice feature or three calibrations? Column `4`'s phantom excess, conditioned on truth and client

Status: **pre-registered before any EXP-119 measurement exists**, 2026-12-02, under the standing owner grant in
[AGENTS.md](../AGENTS.md). It changes no threshold, requirement, claim status, corpus, frame or rule; it is a
recompute-only conditioning of the read the record already has. Its receipt names do not collide with the suite receipt
already on disk: this card's job is `runs/exp119-phantom-job.json` and its gate suite is `runs/exp120-suite-r1-job.json`,
neither of which is `runs/exp119-suite-r1-job.json`.

- Question: EXP-118 found the `64`-cell gap is the read's at equal truth, and its best address is column `4` on empty
  cells - `184` of `196` wrong cells there are phantom pieces (`141.17` excess, `2.205x` the gap), the floor rows keep
  `184.42` - and left one thing unsaid: `console_tv_v4` carries `+143.00` excess and `console_tv_v4 x column 4` alone
  carries `146.36`, while `mobile_dark_v4`'s best column is `7` (`38.68`) and `mobile_light_v4` reads **zero** wrong
  cells. So is column `4`'s phantom excess **one lattice feature shared by the two error-carrying clients**, each at its
  own scale, or **each client's own calibration**? Holding truth fixed at the empty class, which is it?
- Mechanism: the committed decode re-run unchanged (EXP-113's `exp113_partial_decode.margins` -> `exact_decode.decode_exact`
  on EXP-111's frozen `runs/exp111/model.npz`, `refit: false`), then the empty-cell false positives counted per client
  and per column. Per carrying client `c` the observable is the **within-client uplift**
  `rho_c = (FP_c,col4 / N_empty,c,col4) / (FP_c / N_empty,c)`: column `4`'s empty-cell error rate over the client's own
  empty-cell error rate. It divides out each client's own overall calibration by construction, so it is the same
  observable for both clients, and it is counted rather than fitted. A shared lattice feature predicts `rho_c > 1` for
  both clients with the two uplifts inside a declared band; three calibrations predict they differ, or that only one
  client shows it. The pass also reports each client's per-column profile and a leave-one-client-out prediction of the
  other's counts, labelled a descriptive line and never the verdict.
- Information: the committed census (`runs/exp112/census`, `5,184` memory-mapped rows with per-cell `labels`), EXP-111's
  frozen model, EXP-112's committed point and interval, EXP-118's committed column-`4` and client figures. Not available:
  any new board, any refit, any render, any rule chosen from this data.
- Generalization: the whole held-out development pool EXP-112 scored (`1,728` states / `3,812` boards), uncut. No
  audit-split behaviour and no subsetting; nothing here is a training-fit number.
- Population: `5,184` census rows, `3,812` boards, `1,728` state clusters, `762,400` known cells (`158,154` occupied,
  `604,246` empty), `727` wrong (`314` false negatives, `413` false positives); the three clients carry `374` / `39` / `0`
  empty-cell false positives of `379` / `348` / `0` observed - so only `console_tv_v4` and `mobile_dark_v4` can test the
  question, and `mobile_light_v4` reads nothing at all and is unconstrained by either answer.
- Metric: per client and column the empty cells, the empty-cell false positives and their rate; `rho_c` per carrying
  client with a `95%` cluster-bootstrap interval (`10,000` replicates, seed `20261202`, the record's own estimator -
  state clusters resampled, counts recomputed); the ratio `rho_console / rho_dark` with its interval; the declared
  equivalence band `[1/1.5, 1.5]` on that ratio; and the half-widths, so an underpowered answer is visible rather than
  argued.
- Admission: the pass is scored only if this recompute reproduces EXP-112 exactly - point
  `0.0009535676810073452`, interval `[0.0008493788449372147, 0.0010613297305997126]`, `3,812` boards, `1,728`
  clusters, `3,407` exact, `762,400` known, `727` wrong, `314` false negatives, `413` false positives - within `1e-6`
  relative, and EXP-118's column `4` to its reported precision: `196` observed, `12` false negatives, `184` false
  positives, excess `126.21810146006041` cells (within `0.005`), the empty-cell excess `141.16801104186044` (within
  `0.005`), the floor's `184.41621728311105` (within `0.005`) and the three client excesses `143.0030204914816` /
  `102.26349816001235` / `-245.26651865149398` (each within `0.005`). Otherwise `exp119-control-failed`.
- Kill: **`exp119-shared-lattice`** iff both carrying clients' `rho_c` intervals lie strictly above `1` **and** the
  interval on `rho_console / rho_dark` lies inside the declared band `[1/1.5, 1.5]`; **`exp119-per-client`** iff that
  ratio interval lies entirely outside the band, or exactly one carrying client's interval lies strictly above `1` while
  the other's upper edge is `<= 1`, so the term the decision rests on is that client's and, under EXP-038's rule, must be
  fitted on it; **`exp119-cannot-separate`** iff neither holds because a carrying client's interval is too wide - then the
  report names, as a labelled model on the `1/sqrt(n)` scaling calibrated at the measured console client, the phantom
  count that client would need at column `4`, and no lean is recorded. `mobile_light_v4` never decides either way.
- Complete state: **queue, hold and `all_three` are not measured**; the board figure is not substituted.
- Cost: one job, `900` s ceiling, `1,536` MiB, one thread - `3,812` committed decodes plus `10,000` cluster bootstraps on
  `1,728 x 3 x 10` counts (`~180`-`240` s expected).
- Disk: one JSON report under `60` KB; the census read memory-mapped, the bootstrap counts `1,728 x 3 x 10` integers.

**Learning-path:** if the two carrying clients share the uplift, column `4` is one lattice feature, so a change to that
cell-position's features transfers across the carrying clients at their own scales, and the next card prices that change
against the oracle bounds it must beat (`0.000696485`, `0.000768405`), on the population it decides. If they do not share
it, the term is per-client and must be fitted on the client it decides; `mobile_light_v4` then stays open, because it
reads nothing at all and neither answer explains it. If the data cannot separate them, the only admissible next object is
the measurement that would, named with its count. Nothing moves: the requirement `0.000870657`, the decision rule,
`exp111-indeterminate`, `exp112-unresolved`, `exp115-corpus-cannot-decide`, `exp116-corpus-cannot-admit`,
`exp117-residual-local`, `exp118-residual-read` and `read103b-unadmitted` stand; no generator block, no
`GROUP_SPACE`/`BOARD_BLOCKS` change, no refit and no rule chosen from this data.

## EXP-125 - the read wall, stated in the gate's currency: what admission needs and how far every measured mechanism is

Status: **pre-registered before any EXP-125 measurement exists**, 2026-12-02, under the standing owner grant in
[AGENTS.md](../AGENTS.md). It changes no threshold, requirement, claim status, corpus, frame or rule; it is a
recompute-only statement of the wall at the read the census is scored from. Its receipt names do not collide with the
suite receipts already on disk: this card's job is `runs/exp125-job.json` and its gate suite is
`runs/exp125-suite-r1-job.json`.

- Question: EXP-116 closed the corpus route and EXP-120 showed the fit-size curve is not monotone toward admission, but
  the record's standing wall - EXP-075's `2.300%` per-cell union at `26.417x` the requirement - is scoped to the
  `240`/`1,024` weights of the `0.847703` baseline, while the census is now scored from EXP-111's `1,024`-group model at
  `404` of `444` and `0.000833`. So the wall the direction needs is not yet stated in the gate's currency: how far is the
  best read the record has from **admission**, which requirement binds at which term, and what is the smallest measured
  target that would admit?
- Mechanism: none is fitted, rendered, decoded or bootstrapped. The pass reads eight committed reports - EXP-111,
  EXP-112, EXP-115, EXP-116, EXP-117, EXP-118, EXP-120 and EXP-085 - asserts every figure it cites against the report that
  carries it (refusing on any mismatch), and computes the identities: each read's ratio to the requirement and to the
  admission point the declared corpus carries, the improvement each would have to buy, the frame requirement against the
  stage's measured displacement, the perfect-frame exactness against the `0.95` gate, the residual's `64` cells and their
  margin concentration, and each local oracle point with the declared half-width added back.
- Information: the eight committed reports named above; no new board, no render, no decode, no fit, no bootstrap. Not
  available: any census read of the `2,048`-group tier, any product frame, any per-client fit.
- Generalization: the populations the cited reports declare - the `1,728`-state / `3,812`-board census, the `444`
  reachable census boards at the granted lattice, and EXP-085's `446` held-out boards. Every figure is reported against
  its own population and lattice and no two lattices are pooled.
- Population: `docs/exp112-variance-r1.json` (point `0.0009535676810073452`, `3,812` boards, `1,728` states, `762,400`
  known cells, `727` wrong), `docs/exp111-admission-r1.json` (`444` reachable boards, `404` exact,
  `0.0008333333333333334`), `docs/exp115-ceiling-r1.json` (`2,304`-state ceiling, half-width `9.0457071650627e-05`),
  `docs/exp116-admission-reach-r1.json` (admission points at `1,728`/`2,304`/`2,699`/`3,264`/`6,737`),
  `docs/exp117-cell-residual-r1.json` (`64`-cell gap, `663` admitted cells, margin quartiles),
  `docs/exp118-truth-conditioned-r1.json` (column-`4`-empty oracle `0.0007684050222431003`),
  `docs/exp120-lever-recheck.json` (three tiers, admission point `0.000780199928349373`),
  `docs/exp085-frame-requirement-r1.json` (`d_95 = 0.064041`, stage mean `1.954009` / median `0.159682` / p95
  `7.950348`, `301` of `446` exact at a perfect frame).
- Metric: per-cell error in the gate's currency (`0.000870657`) and its ratio to the requirement and to the admission
  point `0.000780199928349373` the declared corpus carries; the improvement each read would need; the frame requirement
  in cells against the stage's measured displacement; exact-board share at a perfect frame; the residual's gap in cells
  and its margin-quartile concentration; and `oracle_point + half_width_at_declared` for each local stratum.
- Admission: the pass is scored only if every cited figure equals the committed report's own value and the cited
  verdicts read `exp111-indeterminate` (its interval covering the requirement), `exp116-corpus-cannot-admit` (its
  `admits_at` empty), `exp120-enlargement-worse` (all eight of its checks true) and `exp112-unresolved`; otherwise
  `exp125-control-failed`, naming the first mismatch.
- Kill: **`exp125-read-wall-stated`** iff all seven hold - the census point above the requirement
  (`0.0009535676810073452 > 0.000870657`), above the admission point (`1.2222x`); the best measured granted-lattice point
  above the admission point (`0.0008333333333333334 > 0.000780199928349373`, `1.0681x`); every measured fit tier above
  the admission point (`0.000968`, `0.0008333333333333334`, `0.001025`); `admits_at` empty at every size to `6,737`;
  `d_95 = 0.064041` below the stage's median displacement `0.159682` (`2.49x` short); and the perfect-frame exactness
  `301` of `446` (`0.674888`) below the `0.95` gate. **`exp125-wall-refused`** otherwise, naming the failing clause -
  which is the case in which a measured mechanism in the record already admits and the wall must not be written.
- Complete state: queue, hold and `all_three` are not measured; the board figure is not substituted.
- Cost: one job, `300` s ceiling, `512` MiB, one thread, eight JSON reports read and no work item beyond them (`~1` s
  expected).
- Disk: one JSON report under `40` KB; no artifact, no snapshot, no render.

**Learning-path:** if the wall holds, the read side is closed in the gate's currency at the read the census is scored
from, and the record must stop citing EXP-075's `26.417x` as the current bound - it binds weights the census no longer
uses. The reopening conditions are then arithmetic and named: a change that repairs column `4`'s phantom excess (oracle
point `0.000696485`, which with the declared half-width still sits under the requirement), a per-client fit that EXP-119
could not separate and that EXP-038's rule requires be fitted on the client it decides, or a frame at `0.064041` cells -
the first is the direction's next card and the owner's, the third has no admitted mechanism. If the wall is refused, the
admitting clause is the next card and this pass names it. Nothing moves: the requirement `0.000870657`, the decision
rule, `exp111-indeterminate`, `exp112-unresolved`, `exp115-corpus-cannot-decide`, `exp116-corpus-cannot-admit`,
`exp117-residual-local`, `exp118-residual-read`, `exp119-cannot-separate`, `exp104-carries` and `read103b-unadmitted`
stand; no generator block, no `GROUP_SPACE`/`BOARD_BLOCKS` change, no refit and no rule chosen from this data.

## EXP-126 - reviewer-recorded cell supervision: what a limited human record buys

Status: **pre-registered before any EXP-126 fit exists**, 2026-12-04, under the owner's 2026-12-04
amendment in [AGENTS.md](../AGENTS.md) rule 1. It changes no existing threshold, bar or claim; the read
side stays what EXP-125 measured, and nothing here is a real-capture label. Its names do not collide
with the receipts already on disk: the December-2 `exp126` suites under `runs/` (`r1` `failed` at
`68ba8e9`, `r2` `failed` at `930dc0e`, `r3` `memory_pressure` at `d3de67b`, `r4` `passed` at
`4c3cf5c`) predate this card and are kept as history, as do `runs/exp126-suite-r5-job.json` (a launch
stopped before it could close) and `runs/exp126-suite-r6-job.json` (a launch on a dirty tree), and
`runs/exp126-suite-r7-job.json` (`failed`, the stale citation this state replaces). This card's job is
`runs/exp126-job.json` and its gate suite is `runs/exp126-suite-r8-job.json`.

- Question: the record now has one supervision channel it never had - a person's recorded occupancy at a
  refused cell (`review.json`, `training_admissible: true`). Does fitting that channel move the held-out
  read, and how many reviewed cells does a measurable move need?
- Mechanism: `scripts/review_labels.py` binds an admissible record to the read whose stored bytes hash to
  its `document_sha256` and emits one row per recorded occupancy cell. The fit keeps the synthetic corpus
  as the corpus supervision and adds a masked term at exactly those cells; no unlabelled cell is filled,
  no reviewed value is written into a read document, and nothing is inferred for a slot the record does not
  name.
- Information: the recorded cells, the read they bind to and that read's `model_id`. Not available: a
  real-capture label, an annotation pass over a board, or a reviewed value for a cell the read settled.
- Generalization: the paired three-seed block on the held-out client split the standing read is scored on
  ([DIRECTION_REVIEW.md](../DIRECTION_REVIEW.md) P1); a gain on the training generator mix is not a result.
- Population: `3` of the `19` stored reads carry a review block, and each board refuses `200` of `200`
  cells, so one board can supply at most `200` cell labels; the reviewed boards are the fitting side and no
  deciding board is ever a board a person reviewed.
- Admission: at least `8` reviewed boards carrying at least `4` cells each (`32` cells), the binder emitting
  that many rows, and a three-seed paired block. Today `1` record is stored and it is **opted out**
  (`training_admissible: false`), so the census records `exp126-insufficient-labels` and no fit is admitted.
- Kill: numeric - kill the arm if the paired held-out per-cell F1 gain over the standing read is below
  `0.020` at any seed, or if the recorded-cell term alone is below `0.020`.
- Cheapest instrument: `scripts/review_labels.py` (census and rows, no model, no fit), `~1` s.
- Cost: the census is `~1` s; the fit, when admitted, is a `1,024`-step calibration at the measured
  schedule of EXP-044 (`~2,255` s on this host, one thread).
- Disk: the row set (`< 10` KB at `200` cells) and one receipt; a fit keeps at most three snapshots
  (ceiling `366` MiB, [SPACE_PLAN.md](../SPACE_PLAN.md)).
- Complete state: queue, hold and `all_three` are not measured; the board figure is not substituted.
**Learning-path:** the card's design was measured by EXP-127 rather than left unmeasured:
`runs/exp127-frontier-r8-job.json` (`passed`, exit `0`, `78.161` s, clean at `2606870`) reports a held-out
per-cell F1 ceiling of `0.016135` at `96` simulated reviewed cells, `0.003865` below the `0.020` floor, so the
channel is priced and the floor is **unreachable** at this declaration
([REVIEW_FRONTIER_RESULT.md](REVIEW_FRONTIER_RESULT.md)); the measured winner is the read's own
least-confident-cell selection, not a uniform draw. Nothing here reopens the read wall, changes a threshold
or permits a real-capture label.


## EXP-127 - the review channel's label-efficiency frontier, measured by a simulated reviewer

Status: **pre-registered before the fit and then measured**, 2026-12-04, under
[EXP-126](EXPERIMENT_CARDS.md) and [REVIEW_FRONTIER_RESULT.md](REVIEW_FRONTIER_RESULT.md). Its receipt is
`runs/exp127-frontier-r8-job.json` (`passed`, exit `0`, `78.161` s, peak job commit `735,719,424` B, clean
at `2606870`, report `docs/exp127-frontier-r8.json`, byte-identical to the earlier `-r7` and `-r6`);
`runs/exp127-frontier-r1..r5-job.json` are the refused attempts kept as history, and
`runs/exp127-plan-r1-job.json` is the plan receipt. The closing suite is
`runs/exp127-review-frontier-suite-r4-job.json` (`passed`, exit `0`, `3,471` tests `OK` in `349.933` s,
`354.381` s job, peak `928,542,720` B, clean at `2606870`); `-r3` failed on child spawns under host
pressure, `-r2` was stopped by the agent, and `-r1` failed on the stale gate citation. **Every reviewed cell is a
simulation**: the synthetic generator's own truth at a training-split board outside the corpus draw, labelled as
such everywhere.

- Question: how many reviewed cells does a limited record buy, what does a held-out per-cell F1 gain look like
  against the label count, and which cells should a reviewer label so that the budget goes furthest?
- Mechanism: `scripts/review_frontier.py` reads the frozen EXP-044 checkpoint at the read's stage lattice, and
  fits a two-parameter logistic recalibration of the read's own per-cell logit (`a*logit + b`) to the corpus
  term plus a masked reviewer term at exactly the selected cells. The corpus term and the reviewer's record each
  carry one unit of total weight, so nothing else is fitted and no other constant is hidden.
- Information: the read's logits, the corpus boards' truth and the reviewer's simulated cells. Not available: a
  real-capture label, a person's review, or an annotation pass.
- Generalization: the development split's held-out boards (`20` boards, `3,000` cells). A gain on the training
  generator mix is not that result, and no deciding board was trained or reviewed.
- Population: `36` training boards (`7,200` cells) for the corpus term; `12` reviewer boards per seed
  (training groups `100..103` x three views) and three seeds; `20` held-out deciding boards. The audit
  split's boards carry **no** readable cell (its clients sit below the reader's own label floor), which is why
  the reviewer's boards are declared as training groups outside the corpus draw.
- Admission: the simulated reviewer's labels are the only new information; the corpus term is the standing
  read. A fit is admitted only with the whole declared populations and a three-seed paired block.
- Kill: the channel stands as priced but un-admitted if the paired held-out per-cell F1 gain over the standing
  read is below `0.020`. It was measured at `0.016135` at `96` reviewed cells (`-0.005637` minimum seed) and
  the floor is unreachable at this declaration; a smaller label count does not reach it either.
- Cheapest instrument: `scripts/review_frontier.py` - one read pass (`92` boards) and 36 two-parameter fits,
  `78.161` s measured.
- Reproduce it: one documented command, copied as written from the repository root on a clean tree:

  ```powershell
  .venv/Scripts/python.exe -X utf8 scripts/run_bounded.py --memory-mib 4096 --wall-seconds 1800 --work-items 92 --threads 1 --receipt runs/exp127-frontier-r10-job.json -- "C:/Users/micha/Code/tetris-state-vision/.venv/Scripts/python.exe" -X utf8 scripts/review_frontier.py --report docs/exp127-frontier-r10.json
  ```

  It writes `runs/exp127-frontier-r10-job.json` and `docs/exp127-frontier-r10.json`, which must reproduce
  the numbers this card publishes; the report proves the default by running (its `selection.default` and
  its `selection.winner` are both `uncertainty`) and labels the reviewer as a simulation.
- Cost: `0.22` s per board at EXP-081's measured stage cost, `92` boards, plus the tiny fits.
- Disk: one journey report (`< 40` KB) and one receipt; no snapshot, no model weights written.
- Complete state: queue, hold and `all_three` are not measured; the board figure is not substituted.
**Learning-path:** the measured frontier is the number this card publishes: `0.016135` at `96` reviewed cells,
`0.016939` selection gain over uniform at `384` cells, and the `uncertainty` selection rule as the pipeline's
declared default (`--select uncertainty`, the measured winner). No card re-opens the read wall, admits a
real-capture label or claims the floor met.

## EXP-128 - the wheel's example artifact is a deterministic synthetic fit, not noise

Status: **pre-registered before the fit**, 2026-12-04, under the standing visibility
contract and rule 1 of AGENTS.md. Its instrument is `scripts/build_example_checkpoint.py`;
the measured receipt and report are appended to this card after the run.

**Amendment 1, 2026-12-04, before any fit: the declared input side is `960`.** The
first attempt at `480` was refused at corpus admission
(`runs/example-checkpoint-build-r2-job.json`: `failed`, exit `1`): `20261105 sparse
clean` placed its board at `5.8` px per cell, below the read floor, so the declared
`36`-render corpus could not be admitted at `480`. A bounded 3-step profile at `960`
(`runs/example-profile-r1-job.json`: `passed`, exit `0`, peak `742,244,352` B) then
measured all `36` renders at all `200` cells readable, `1.028` s for 3 steps
(`0.343` s/step), which projects about `206` s inside the re-declared `2,400` s wall.
The corpus, seeds and `600` steps are unchanged; no fit had been measured at either
side when this amendment was declared.

- Question: can the wheel carry one small, deterministic example artifact whose read of
the documented demo is substantive - a board, its image-supported lattice, settled cells
and typed occupied cells - while every slot stays `needs_review` and `unknown` is never
filled, on an installation with only the wheel and no file from a checkout?
- Mechanism: `scripts/build_example_checkpoint.py` fits `TetrisStateNet-M2` (`647,098`
  parameters) on `36` declared renders from the shipped generator (`12` seed values
  `20261101..20261112` x `3` appearances `clean`, `no_grid`, `independent_previews`,
  densities cycling `empty`, `sparse`, `dense`) at seed `20261202`, `600` AdamW steps,
  one CPU thread, `torch.use_deterministic_algorithms(True)` and a declared `960` input
  side. It then generates the documented `count 3` demo (`state-20261204-dense-diverse-clean`)
  and reads it with the artifact it wrote.
- Information: the generator's own scene truth and the rendered pixels. Not available: a
  real capture, a person's review, a corpus label or any benchmark answer.
- Generalization: none is claimed. The demo seed is outside the fit corpus, and no
  accuracy number, held-out F1 or geometry figure is measured, reported or tuned. The
  artifact is an example for the tool contract, not a reader claim.
- Population: `36` declared synthetic renders for the fit; one deterministic demo read
  for admission. There is no accuracy population and no deciding board.
- Admission: the fit completes inside the declared `1,536` MiB and `2,400` s, the weights
  stay inside `4 MiB`, and the demo read is `needs_review` with a board, a lattice, at
  least one settled cell and at least one typed cell, and no refused cell given a type.
- Kill: a demo read with no board or lattice, `0` settled cells, `0` typed cells, or an
  `accepted` decision refuses the build; a noise read is not shipped.
- Cheapest instrument: `scripts/build_example_checkpoint.py` through `scripts/run_bounded.py`;
  its measured reward is the single demo read it admits.
- Cost: `600` CPU steps at the profile's measured `0.343` s/step (about `206` s), one
  `36`-render corpus and one demo
  generation; the measured wall time is recorded with the receipt.
- Disk: one artifact (about `2.7 MiB` of weights) and one report (`< 40` KB); no
  snapshot and no optimizer state are retained.
- Reproduce it: one documented command, copied as written from the repository root on a
  clean tree:

  ```powershell
  .venv\Scripts\python.exe scripts\run_bounded.py --memory-mib 1536 --wall-seconds 2400 --work-items 21600 --threads 1 --receipt runs\example-checkpoint-r3-job.json -- .venv\Scripts\python.exe -X utf8 scripts\build_example_checkpoint.py --output <new directory> --report <new report>
  ```

  On the same host, torch and one CPU thread the new manifest's `weights_sha256` must
  equal the packaged artifact's; a mismatch refuses the rebuild as not reproducible.
- Complete state: queue, hold and the real captures are not measured; the `166` captures
  remain the owner's **no**.


**Result (2026-12-04) - the fit is measured, admitted and reproducible.** The first declaration at the
`480` side was refused at corpus admission before any fit (`runs/example-checkpoint-build-r2-job.json`:
`failed`, exit `1`; `20261105 sparse clean` at `5.8` px per cell). The 3-step profile at `960`
(`runs/example-profile-r1-job.json`: `passed`, exit `0`, `1.028` s, peak `742,244,352` B) read all `200`
cells of all `36` declared renders. The declared fit then passed inside the amended envelope
(`runs/example-checkpoint-r3-job.json`: `passed`, exit `0`, `162.893` s job, `158.447` s fit, peak
`1,077,571,584` B of the declared `1,536` MiB and `2,400` s; `git_dirty: true` at `8e7f98a`): `600`
steps, one thread, `647,098` parameters, weights `4fbe9115b3b7db6d33fa07879ce9689dc985a4188c9419de93d2fa57b395740c`
and `2,643,099` B, inside the `4 MiB` limit; the logged losses are `11.600591` at step `1`, `1.609519` at
`100`, `2.865424` at `200`, `3.573941` at `300`, `1.548844` at `400`, `4.241461` at `500` and `1.638374` at
`600`. The admitted demo read (`docs/example-checkpoint-r2.json`) is `needs_review` with board and lattice
true, `200` settled cells, `28` typed cells, `0` unknown, `0` hidden, active and ghost `observed`, queue and
hold `unknown`, and the three review rows `untyped_occupied_cells`, `queue_visibility` and `hold_status`.
The rebuild into a new directory, priced against the fit's receipt, passed and wrote byte-identical weights
(`runs/example-checkpoint-rebuild-r1-job.json`: `passed`, exit `0`, `164.868` s, `1,072,431,104` B peak,
admitted at `1,536` MiB and `2,400` s against the fit's `1,284.6` MiB and `203.616` s requirement). The
wheel-only proof then passed at the clean head (`runs/artifact-check-r18-job.json`: `passed`, exit
`0`, `106.629` s, `581,902,336` B peak, `git_dirty: false` at `da0683a`;
[artifact-check-r11.json](artifact-check-r11.json)):
both clean installs, the dense `read` (exit `0`, `200` settled, `28` typed), the console review and export
(valid pair), the library, `validate`, every documented exit, the `15`-render batch with `61` exclusions,
the base install's `8` `read-unavailable` and the missing-data `6` `checkpoint-missing`. No accuracy number
is measured, tuned or claimed, and no real capture or person's label enters the fit.

## EXP-129 - the frame audit on the real population: how wrong is the read's lattice, per axis and per client group?

Status: **pre-registered before the run**, 2026-12-05, under the owner's lattice-supervision
amendment (AGENTS.md, [REAL_BOX_CONVENTION.md](REAL_BOX_CONVENTION.md)). Its instrument is
`scripts/exp129_frame_audit.py`; the receipt and report are appended after the run.

- Question: on the `166` declared captures, how far is the shipped read's lattice from the box's
  lattice, measured per axis (signed pitch error, origin offset in label cells, per-cell
  displacement), and does the error have one sign in every client group or not?
- Mechanism: read each capture once with the packaged `example-checkpoint` through
  `ImageParser`/`read_image`, compare `document.state.board.lattice` with the lattice the
  annotation document carries (box: `pitch = w/10, h/20`, square cells), and report
  `frame_error_cells` - the RMS displacement of the `200` cell centres in label-cell units -
  beside the signed per-axis pitch errors and the origin offset. Nothing is fitted.
- Information: the pixels and the box. Not available: occupancy, a layer, a queue entry or any
  per-cell label - a real board has none, so this card cannot produce an accuracy number and
  does not claim one.
- Generalization: none claimed. The fit population is empty and the deciding population is the
  declared `166`; every group is reported separately and never only pooled.
- Population: `166` boards in `6` declared groups - `tetrio-singleplayer` `113`,
  `tetrio-tetra-league` `20`, `tetrio-quickplay` `14`, `fourtris` `11`, `fourwide` `6`,
  `blueprint` `2`.
- Admission: the manifest passes `scripts/corpus_tools.py` with the annotation digests it
  records; every capture yields a document carrying a lattice (`166/166`); the pre-registered
  shape is recorded in the commit that registers this card so the run can falsify it - pitch
  error `y` `-15.7%` to `-30.5%` in every group, `x` `-36.2%` to `+6.6%`, `|dx|` `0.1` to `3.05`
  cells, `|dy|` `0.79` to `1.65`, boxes `19.96` rows tall at aspect `0.5021`.
- Kill: fewer than `4` of the `6` groups showing a one-signed median `y` pitch error refuses the
  single-correction line: the population is then heterogeneous per client and EXP-130/EXP-131
  are re-scoped per group before any correction is fitted.
- Cheapest instrument: `scripts/exp129_frame_audit.py` through `scripts/run_bounded.py`; its
  measured reward is the per-group frame error itself, which no other run can supply.
- Cost: `166` forward passes at the measured `1.2` s each (about `200` s); declared `2048` MiB,
  `1800` s and `332` work items at `--threads 4`, under `runs/exp129-frame-audit-r1-job.json`.
- Disk: one report under `1` MiB; no image, corpus or checkpoint is written.
- Limit stated before the run: a box is an axis-aligned rectangle, so it measures `origin`, `u`
  and `v` and **cannot measure rotation**. Rotation is reported as not measured, never as zero.

Result (2026-12-05): **run, admitted.** `runs/exp129-frame-audit-r3-job.json` (`passed`, exit `0`,
`52.863` s, clean at `56d5511`, peak job commit `832,933,888` B under the declared `2,048` MiB);
`runs/exp129-frame-audit-r1-job.json` was refused at admission (V-030, a relative child executable
with forward slashes) and `-r2` at the launch budget (an unpriced declaration), both retained. All
`166/166` captures carry a lattice. The median `frame_error_cells` is `2.843` (`p10` `1.680`, `p90`
`4.962`, max `8.940`); the median signed pitch error is `-18.9%` in `y` and `-5.9%` in `x`, with
`|dx|` `1.70` and `|dy|` `0.99` cells. Every one of the six groups is one-signed negative in `y`
(`tetrio-singleplayer` `-18.6%`, `tetrio-tetra-league` `-18.3%`, `tetrio-quickplay` `-15.7%`,
`fourtris` `-24.4%`, `fourwide` `-27.0%`, `blueprint` `-30.5%`) and only `2` of `166` boards are
positive anywhere, so the kill does not fire and the single-correction line is admitted. Rotation
is not measured. Report `docs/exp129-frame-audit.json`.

## EXP-130 - the label-free square basis: is one invariant enough to fix the frame?

Status: **pre-registered before the run**, 2026-12-05; arithmetic on EXP-129's stored lattices.
Its instrument is `scripts/exp130_square_basis.py`.

- Question: the labels prove square cells in all six groups (`10/20` aspect, `0.5021`
  measured), so does forcing `|u| = |v| = sqrt(|u| |v|)` - keeping the origin and both signs -
  cut the frame error without fitting anything?
- Mechanism: `scripts/exp130_square_basis.py` takes EXP-129's per-board read and label
  lattices, rescales each read basis to its own geometric mean, and re-scores
  `frame_error_cells`. No forward pass, no fit, and no label is read at inference beyond the
  box that defines the metric.
- Information: the read's own basis. The invariant (square cells) is a property the `166` boxes
  already establish, not a per-board input.
- Generalization: applies to every group with no fit population, so the held-out question is
  whether it holds where nothing was tuned - reported per group.
- Population: the same `166` boards in `6` groups.
- Admission: EXP-129's report exists at its commit and carries every board's read and label
  lattice; the invariant is stated before the score is read.
- Kill: the arm is refused unless it beats the stage frame error in at least `5` of the `6`
  groups and worsens no group by more than `0.25` cells.
- Cheapest instrument: `scripts/exp130_square_basis.py`, one second of arithmetic.
- Cost: under `1` s and no forward pass; declared `512` MiB, `300` s and `166` work items under
  `runs/exp130-square-basis-r1-job.json`.
- Disk: one report under `1` MiB.

Result (2026-12-05): **run, refused.** `runs/exp130-square-basis-r1-job.json` (`passed`, exit `0`,
`2.296` s, clean at `8cc2acb`). The square basis cuts the median frame error in
`tetrio-singleplayer` by `0.319` cells, in `tetrio-quickplay` by `0.104` and in
`tetrio-tetra-league` by `0.018`, and it **worsens** `fourtris` by `0.289`, `blueprint` by `0.203`
and `fourwide` by `0.098`. `3` of `6` groups improve against the `5` the card requires, and the
worst regression `0.289` exceeds the `0.25` allowance, so the label-free invariant is refused: the
read is not uniformly off-square, and the fourtris-family basis is already near square in a way the
invariant breaks. Report `docs/exp130-square-basis.json`.

## EXP-131 - a per-axis scale and origin offset fitted on one client, decided on the other four

Status: **pre-registered before the run**, 2026-12-05; arithmetic on EXP-129's stored lattices.
Its instrument is `scripts/exp131_group_fit.py`.

- Question: does a single four-number correction (scale and offset per axis) fitted on
  `tetrio-singleplayer` transfer to the four groups it was not fitted on, and beat EXP-130?
- Mechanism: `scripts/exp131_group_fit.py` fits `(s_x, s_y, o_x, o_y)` minimising
  `frame_error_cells` on the `115` fit boards (`113` singleplayer plus `2` blueprint, which
  cannot decide anything), applies it unchanged to all `166`, and reports the held-out four
  groups separately. The pre-flight arithmetic is printed before the fit: the fitted mean
  predicted magnitude against the deciding population's already-measured mean offset, per
  AGENTS "Error corrections do not transfer across populations" clause 3.
- Information: the read's own lattice and the box. No occupancy and no per-cell label.
- Generalization: this is the card's whole question. The `51` boards of `tetrio-tetra-league`,
  `tetrio-quickplay`, `fourtris` and `fourwide` decide; the fit group decides nothing.
- Population: fit on `115` boards, decide on `51` boards in `4` held-out groups.
- Admission: EXP-129's and EXP-130's reports exist at their commits; the pre-flight magnitude
  ratio is below `2.0x` or the card is refused before the fit.
- Kill: refused if the held-out `frame_error_cells` misses the `0.05`-cell improvement on both
  the stage arm and EXP-130's, or if any held-out group is worse than the stage arm - an
  improvement on the fit group alone is reported as such and not shipped.
- Cheapest instrument: `scripts/exp131_group_fit.py`, arithmetic only.
- Cost: under `1` s; declared `512` MiB, `300` s and `166` work items under
  `runs/exp131-group-fit-r1-job.json`.
- Disk: one report under `1` MiB.

Result (2026-12-05): **run, `refused-preflight` - and the refusal is an instrument defect, not a
result.** `runs/exp131-group-fit-r1-job.json` (`passed`, exit `0`, `4.730` s, clean at `5f0825b`).
The fit landed on `s_x = s_y = 1.12` (the grid's own bound, so the optimum was outside it) and the
pre-flight compared a pixel-space magnitude with a cell-space offset, reading `17.4897` against the
`2.0` limit. The held-out numbers it refused were a median `2.986` -> `1.348` cells with all four
held-out groups improved and none harmed. This card is not edited; V-360 records the defect and
EXP-131B re-runs the same correction with a pre-flight that shares one unit. Report
`docs/exp131-group-fit.json`.

## EXP-132 - six declared v4 clients that match what the owner photographed, and the accuracy cost of the frame

Status: **pre-registered before the run**, 2026-12-05. This is the only card in the line that can
produce an occupancy number for the real population, because only a corpus supplies cell labels.
Its instrument is `scripts/exp132_real_client_match.py`.

- Question: with six `v4` clients declared from the measured signature of the owner's groups
  (pitch `27` to `55` px per cell, the `10x20` aspect, their image sizes and skins), what does
  the frame error measured in EXP-129 cost in per-cell F1 and exact boards, and does the
  EXP-130 or EXP-131 correction recover it?
- Mechanism: `src/tetris_vision/clients_v4.py` gains the six clients, `render_case_v4` draws
  `40` boards per client, and the harness trains nothing: it reads the same frozen checkpoint at
  three lattices - stage, EXP-130's square basis, EXP-131's fitted correction - and scores
  per-cell F1, exact boards and the gate triad, reporting the training mix and the held-out
  client split separately.
- Information: the generator's own scene truth and the rendered pixels; the correction is the
  arithmetic EXP-130 and EXP-131 already declared.
- Generalization: reported on the training mix and on the held-out client split. Only the
  held-out split decides, and the clients are declared from a real measurement rather than
  chosen for a result.
- Population: `6` clients x `40` boards = `240` boards, `48,000` cells, at the population's own
  pitch and aspect.
- Admission: `scripts/corpus_audit_v4.py` reports `corpus-valid` over the new clients; each
  client's rendered pitch is inside `27` to `55` px per cell and its playfield aspect inside
  `2%` of the `10/20` aspect the `166` boxes measure.
- Kill: below `0.020` per-cell F1 over the stage arm on the held-out client split, the frame
  correction is refused as an accuracy lever - that is the programme's claim floor - and a gain
  confined to the training mix is reported and not shipped.
- Cheapest instrument: `scripts/exp132_real_client_match.py`, `240` renders and `720` reads.
- Cost: `240` renders and `720` forward passes, measured before the run and declared with the
  receipt under `runs/exp132-real-client-match-r1-job.json`.
- Disk: procedural corpus (seeds and hashes only, no retained images); one report under `2` MiB.

Result (2026-12-05): **run; the stage arm is the deliverable and the corrected arms are refused as
instruments.** `runs/exp132-real-client-match-r1-job.json` (`passed`, exit `0`, `176.096` s, clean
at `575c610`). Six clients are declared from the measured groups (`pitch 27.32 .. 43.47` px/cell,
aspect `1.0` within `0.42%` of the `0.5021` the boxes measure), `240` boards are drawn and read.
At the stage frame the read is at `0.371` per-cell F1 over all `240` boards (`0.389` on the `120`
held-out-client boards), **`0` exact boards**, a median frame error of `3.518` cells and `0` refused
cells. The identity resampling arm reproduces the stage arm exactly (`instrument_f1` `0.0`), so the
pipeline is sound; the rectified arm nevertheless made the frame **worse** (probe: `3.44` -> `5.77`
cells, F1 `-0.144`), because the shipped read re-registers on the warped pixels instead of
inheriting the granted frame - `decode_partial` reads `output["lattice"]` and has no override. The
card's frame-effect kill is therefore unevaluable here, not satisfied, and no delta is claimed. The
occupancy number the card exists for is the stage `0.371`, against the `0.756720` the same read
scores on the EXP-045 synthetic stage population: the population shift costs about `0.39` F1 and
every exact board. Report `docs/exp132-real-client-match.json`.

## EXP-133 - the owner's 26 notes as a refusal benchmark: does the read see the ambiguity a person saw?

Status: **pre-registered before the run**, 2026-12-05. Its instrument is
`scripts/exp133_refusal_benchmark.py`.

- Question: on the boards the owner annotated as ambiguous - `invis mod`, attack text over the
  board, an active piece resting flush with the stack - does the shipped read refuse, or does it
  settle cells it cannot see?
- Mechanism: read all `166` captures and score the document's own refusals - cells with
  `occupied: null`, an `unknown` active or ghost layer, and `decision: needs_review` - against
  the owner's notes, which are the only accuracy-shaped supervision the captures carry. No cell
  label is inferred from a note, and a note never becomes a corpus label.
- Information: the pixels and the owner's notes.
- Generalization: none claimed; the measurement is on the declared `166`.
- Population: `26` noted boards against the `140` that carry no note, in the six declared
  groups.
- Admission: every capture yields a document (`166/166`); the notes are read from
  `runs/classify/groups.json` with the digest that file records.
- Kill: below `0.10` more refused cells on the noted boards than on the unnoted ones, the notes
  cannot serve as refusal supervision, and a rate that is lower on the noted boards than on the
  unnoted ones refuses it outright.
- Cheapest instrument: `scripts/exp133_refusal_benchmark.py`, one read pass over `166` images.
- Cost: `166` forward passes at the EXP-129 rate (about `200` s); declared `2048` MiB, `1800` s
  and `332` work items under `runs/exp133-refusal-benchmark-r1-job.json`.
- Disk: one report under `1` MiB.
Result (2026-12-05): **run, the kill fires.** `runs/exp133-refusal-benchmark-r1-job.json`
(`passed`, exit `0`, `152.3` s, clean at `078ba24`). All `166` boards are read: `26` noted against
`140` unnoted. The read refuses **no cell on any board** - `0.0` mean refused cells on both sides,
a refused-cell rate of `0.0` on both, no `unknown` active or ghost anywhere, and `decision:
needs_review` on `166/166` - so the refused-cell share differs by `0.0`, far inside the `0.10` the
kill requires. The notes cannot serve as refusal supervision at this checkpoint: the read has no
refusal behaviour to supervise, which is the "unknown is not empty" failure stated as a measurement
rather than an opinion. Report `docs/exp133-refusal-benchmark.json`.

## EXP-131B - the same four-number correction with a pre-flight that shares one unit

Status: **pre-registered before the run**, 2026-12-05, replacing EXP-131, whose pre-flight
compared a pixel-space magnitude with a cell-space offset and returned `refused-preflight` on that
defect (V-360). EXP-131 is not edited. Its instrument is `scripts/exp131_group_fit.py`, now
carrying `preflight_arithmetic`.

- Question: with the pre-flight computed entirely in cell units, does a single four-number
  correction fitted on one client transfer to the four it never saw, and by how much?
- Mechanism: unchanged from EXP-131 - `u' = s_x u`, `v' = s_y v`, `origin' = origin + o_x u + o_y v`,
  fitted by deterministic coordinate descent on `frame_error_cells` over the `115` fit boards and
  applied unchanged to all `166`. The pre-flight now compares `sqrt(o_x^2 + o_y^2)` cells with
  `|origin_offset_cells|` cells. The scale grid is widened to `0.85` to `1.35` because EXP-131's
  `s_x = s_y = 1.12` railed on that card's `0.88` to `1.12` bound, and a parameter that rails on a
  bound is reported as railed rather than as a fit.
- Information: the read's own lattice and the box. No occupancy and no per-cell label.
- Generalization: the `51` boards of `tetrio-tetra-league`, `tetrio-quickplay`, `fourtris` and
  `fourwide` decide; the fit group decides nothing.
- Population: fit on `115` boards, decide on `51` boards in `4` held-out groups.
- Admission: EXP-129's and EXP-130's reports exist at their commits; the corrected pre-flight
  ratio is below `2.0` or the card is refused before the score is read; no parameter rails on a
  grid bound, or the rail is reported beside the fit.
- Kill: refused if the held-out `frame_error_cells` misses the `0.05`-cell improvement on both the
  stage arm and EXP-130's, or if any held-out group is worse than the stage arm.
- Cheapest instrument: `scripts/exp131_group_fit.py`, arithmetic only.
- Cost: under `1` s; declared `512` MiB, `300` s and `166` work items under
  `runs/exp131b-group-fit-r1-job.json`.
- Disk: one report under `1` MiB.

Result (2026-12-05): **run, `correction-admitted`.** `runs/exp131b-group-fit-r1-job.json`
(`passed`, exit `0`, `4.687` s, clean at `b586949`); `runs/exp131b-group-fit-r1-job.json` is the
closing receipt. The fit is isotropic at `s_x = s_y = 1.2136` with `o_x = +0.818`, `o_y = -0.818`
cells, no parameter on a grid bound, and a pre-flight ratio of `0.4379` (`1.157` cells predicted
against `2.642` measured). On the `51` held-out boards the median `frame_error_cells` falls from
`2.986` to `1.172` (`-1.814`), which also beats EXP-130's square arm by `1.819`; the four held-out
groups all improve (`tetrio-tetra-league` `-1.754`, `tetrio-quickplay` `-1.943`, `fourtris`
`-1.375`, `fourwide` `-1.722`) and none is harmed, so the kill does not fire. This is the first
frame repair in the record that was fitted on one population and transferred to four it never saw.
Report `docs/exp131b-group-fit.json`.

## EXP-134 - the frame the read is told, and what it settles when it is unsure

Status: **pre-registered before the run**, 2026-12-05. Its instrument is
`scripts/exp134_lattice_input.py`; the read-side object it scores is
`ImageParser.parse_image(..., lattice=...)` with `runtime.read_cells`.

- Question: on the declared real-match clients, what does the read gain when the four numbers that
  fix a board's rectangle are handed to its sampling instead of predicted by it, and does the read's
  own per-cell confidence identify the cells it gets wrong well enough to abstain?
- Mechanism: the frame enters the forward pass as an input, so the occupancy head's samples exist at
  the cells it is asked about. Nothing is resampled, no weight moves, and the two declared lattice
  levers (residual, board refinement) are skipped while a frame is granted, so a granted frame
  cannot be silently displaced by a learned term. EXP-132's corrected arms had to resample pixels
  and its own identity arm refused that instrument; this arm has no resampling term.
- Information: four numbers per board (`origin`, `u`, `v`), plus the read's own occupancy logit per
  cell. No occupancy label, no per-cell annotation, nothing fitted in this card.
- Generalization: EXP-131B's correction was fitted on `115` real captures and decided on `51` it
  never saw. This card applies it unchanged, unfitted, to six corpus clients that are not the fit
  population at all; the three held-out clients decide.
- Population: EXP-132's six declared real-match clients, `240` boards (`40` per client: `120`
  training-population and `120` held-out-client boards). Same seeds as EXP-132, so the `own` arm is
  a direct re-measurement of that report.
- Admission: EXP-132's report exists; the `own` arm must reproduce its per-board `stage` F1 to
  `1e-9` or the instrument changed and the card is refused before its arms are read.
- Kill: two verdicts, both at the `0.020` claim floor.
  - **frame.** Refused unless `corrected` beats `own` by at least `0.020` F1 on the held-out
    clients, `truth` also clears `0.020` (a repair that does not show at the exact frame is not a
    frame effect), and neither control clears `0.020`: `inverted` (the opposite four numbers) and
    `doubled` (the same four numbers at twice the magnitude). A control that clears it refuses the
    arm as "any change helps".
  - **abstention.** Refused unless per-cell F1 at `90%` coverage exceeds full-coverage F1 by at
    least `0.020` on the held-out clients, and the median per-board AUROC of `|logit|` for the
    read's own cell error is at least `0.60`. A read whose confidence ranks its errors backwards is
    refused outright, whatever the curve buys.
- Cheapest instrument: `scripts/exp134_lattice_input.py`, one read pass per arm over `240` boards,
  the per-cell logits taken from the same forward passes.
- Cost: `1,200` forward passes at the EXP-129 rate (about `300` s); declared `2048` MiB, `2400` s
  and `1,200` work items under `runs/exp134-lattice-input-r1-job.json`.
- Disk: one report under `1` MiB.
Result (2026-12-05): **run, `frame-admitted` and `abstention-refused`.**
`runs/exp134-lattice-input-r3-job.json` is the closing receipt (`passed`, exit `0`, `299.697` s,
clean at `1d819d7`); `runs/exp134-lattice-input-r2-job.json` (`passed`, `299.825` s, clean at
`d591f6f`) is retained as the run this one re-issues, and reproduces every group and arm to the digit
because the only change between them renamed the granted-frame entry point so the ordinary `forward`
stays pixel-only (a `12`-board re-read before the full re-issue matched all five arms at `0.0`).
`runs/exp134-lattice-input-r1-job.json` is retained as interrupted - a `295`-second foreground poll
stopped its supervisor before it wrote a report, and its receipt still reads `running`.

The `own` arm reproduces EXP-132's per-board `stage` F1 exactly on all `240` boards (max absolute
difference `0.0`), so the read-side change moved nothing the shipped path measures. On the `120`
held-out-client boards the read at its own frame reads `0.388668` and at EXP-131B's four numbers
`0.488673` (`+0.100004`, five times the floor), against `0.438463` at the renderer's exact frame
(`+0.049795`). Both controls fall: the opposite correction reads `0.356968` (`-0.031701`), and the
doubled one leaves the image on all `240` boards, refuses all `200` cells and reads `0.0`. On the
three training-population clients the correction is `+0.169923` (`0.353502` -> `0.523424`) and the
exact frame `+0.248747`; over all `240` boards the arms read `0.371085` (`own`), `0.506048`
(`corrected`) and `0.520356` (`truth`). No registered arm produces an exact board, and no arm refuses
a cell: the frame moves accuracy and leaves "unknown is not empty" exactly where EXP-133 found it.

The ordering is the part worth keeping: the exact frame is **worse** than the corrected one on the
held-out clients, and it collapses one client outright (`realmatch_fourwide` `0.066866` against its
own `0.318104` and the corrected `0.374777`) while being far better on the three training clients
(`0.602249` against `0.523424`). A frame that is more accurate by RMS displacement is therefore not
automatically a better frame for this read: what the read prefers is the box its training
distribution had, which the four-number correction restores and the exact box does not.

Abstention is refused on its own clause. At `90%` coverage the exact-frame arm's per-cell F1 rises
`0.024250`, but the median per-board AUROC of `|logit|` for the read's own cell error is `0.142212` -
far below `0.60` and *inverted*: a confident cell is more likely wrong than an uncertain one,
because the read over-predicts occupancy and its confident positives are the false ones. Abstaining
at the bottom of the shipped margin therefore costs F1 on the shipped frame (`0.388668` ->
`0.368115` at `90%`) and buys `+0.002221` on the corrected one (`0.488673` -> `0.490894`). The
read's confidence cannot supervise refusal; a refusal head needs its own signal. Report
`docs/exp134-lattice-input.json`.

## EXP-135 - the occupancy head at the frame, graded against its `0.862637` ceiling

Status: **pre-registered before the run**, 2026-12-05. Its instrument is
`scripts/exp135_head_at_frame.py`; it reads through `runtime.read_cells` /
`ImageParser.parse_image(..., lattice=)`, the entry EXP-134 admitted.

- Question: at the frame EXP-134 admitted, what does the checkpoint's own occupancy read-out actually
  read on held-out clients, how far is it from the head's recorded ceiling `0.862637`, and does the
  corrected frame help, tie or hurt the head that is already in the artifact?
- Mechanism: none is added. The head is the frozen `Linear(dim, 1)` occupancy read-out, scored from
  the same per-cell logits the document thresholds, at three frames: its own prediction, EXP-131B's
  four-number correction of that prediction, and the renderer's frame. The only new computation is a
  measurement: the exact label-chosen bound over every distinct crossing the pooled logits support,
  which is how EXP-040 defined the head's ceiling.
- Information: pixels and the frame. The label-chosen numbers read the cell truth to place a
  *bound*, never to place a decision the read ships, and the shipped crossing stays `0.0`.
- Generalization: EXP-131B's correction was fitted on `115` captures and decided on `51` it never saw;
  here it is applied unfitted to three corpus clients that are not the fit population, and only the
  held-out clients are read.
- Population: the three held-out real-match clients (`realmatch_fourtris`, `realmatch_fourwide`,
  `realmatch_blueprint`), `40` boards each, `120` boards total, on EXP-132's seeds so the `own` arm is
  a direct re-measurement of that report.
- Admission: EXP-132's and EXP-134's reports exist; the `own` arm must reproduce EXP-132's per-board
  `stage` F1 to `1e-9` on all `120` boards, or the instrument changed and the card is refused before
  its arms are read.
- Kill: two verdicts, both at numeric bars (`0.020` F1 and `0.862637`).
  - **frame.** `help` if the corrected frame's pooled held-out F1 at `0.0` beats the own frame's by at
    least `0.020`; `hurt` if it is at least `0.020` below it; otherwise `tie`. A `hurt` verdict retires
    the frame arm as an accuracy route and the card says so.
  - **head.** The head meets its ceiling only if the corrected frame's pooled label-chosen bound
    reaches `0.862637`; the ceiling was measured on fifteen boards of a different population at the
    stage lattice, so the report states that difference and this population's own bound beside it. A
    bound below `0.862637` is the recorded finding with its figures, and it refuses any further frame
    arm as a route to that ceiling.
- Cheapest instrument: `scripts/exp135_head_at_frame.py`, three read passes per board over `120`
  boards, the per-cell logits taken from those passes.
- Cost: `360` forward passes at the EXP-129 rate (about `120` s); declared `2048` MiB, `1800` s and
  `360` work items under `runs/exp135-head-at-frame-r1-job.json`.
- Disk: one report under `1` MiB.

### EXP-135 - result

Status: **read**, and the head is measured where its frame was admitted. The closing receipt is
`runs/exp135-head-at-frame-r3-job.json` (`passed`, exit `0`, `94.59` s, clean at `c9620da`); the
report is `docs/exp135-head-at-frame.json`. Three runs, each one the record of a repair:

- `-r1` (`passed`, `101.872` s, clean at `919fd7b`) read through `runtime.read_cells` and built a
  document per arm. Its report was written to the same path as the re-issue and was replaced by it
  before it could be kept - [BUG_LOG.md](BUG_LOG.md) V-362. Its figures survive in
  `runs/exp135-head-at-frame-r1.log` and in its receipt, which is how the comparison below is made.
- `-r2` (`passed`, `94.685` s, clean at `f9ed5ad`) is the same measurement after the cell-level entry
  `runtime.occupancy_at_frame` took the harness's read (`read_cells` still returns the document and
  nothing in it moved), and it matches `-r1` on **every arm and headline figure at `0.0`** - pooled
  `0.455637997701` / `0.542272482499` / `0.522487668053`, board means `0.388668408449` /
  `0.488672643959` / `0.438462915368`, label-chosen bounds `0.506692625943` / `0.555290373906` /
  `0.546640141468`, median frame error `4.109511400471` / `2.259704777745` / `0.000000472715`, and
  the same verdicts.
- `-r3` (`passed`, `94.59` s, clean at `c9620da`) is the closing run: it carries the report guard and
  the per-client block, and it matches `-r2` on all `3,916` common numeric fields at `0.0`.

**Admission.** The `own` arm reproduces EXP-132's per-board `stage` F1 on all `120` boards with a
maximum absolute difference of `0.0`, so the instrument did not change between the cards.

**Measured**, `120` held-out boards (three clients, `40` each), one frozen checkpoint, the shipped
`0.0` crossing:

| arm | pooled F1 | per-cell error | board mean | board median | zero-F1 boards | exact | median frame error | label-chosen bound | at error |
|---|---|---|---|---|---|---|---|---|---|
| own frame | `0.455638` | `21.7042%` | `0.388668` | `0.398020` | `13` | `0` | `4.110` | `0.506693` | `25.3375%` |
| EXP-131B correction | `0.542272` | `21.2500%` | `0.488673` | `0.532033` | `8` | `0` | `2.260` | `0.555290` | `23.2917%` |
| exact frame | `0.522488` | `20.5708%` | `0.438463` | `0.577352` | `11` | `0` | `0.000000` | `0.546640` | `17.0917%` |

**The frame verdict is `help`.** At the crossing the read ships, the transferred correction is
`+0.086634` pooled F1 over the own frame, well past the `0.020` floor, and `+0.100004` in board mean.
It is `help` because the frame moves accuracy in the direction EXP-134 predicted; it is not a claim
that the frame is the objective.

**The head verdict is short, by a measured amount.** Against `0.862637` the corrected frame's
label-chosen bound of `0.555290` is `-0.307347`, and the shipped crossing is `-0.320365`
(`0.542272`). This population's own bound is the honest comparator - the ceiling was measured on
fifteen boards of a different population at the stage lattice - and on this population no crossing of
any arm reaches `5%` per-cell error at all (`bound_at_error_floor` is `null` on all three), so
EXP-040's constrained definition of the bound has no member here. The best per-cell error any
label-chosen crossing of this head achieves on held-out clients is `17.0917%` (exact frame), against
the `0.05` the ceiling's definition assumes.

**What the numbers say about the head.** The frame moves F1 by `+0.086634` while per-cell error moves
only `21.7042%` -> `21.2500%` (`-0.4542` points): the read errs on about one cell in five at every
frame, and the correction changes *which* boards it fails catastrophically (zero-F1 boards `13` ->
`8`) far more than how often it errs. The exact frame has the best median board F1 of the three arms
(`0.577352` against `0.532033` and `0.398020`) and not the best mean, because `realmatch_fourwide`
collapses under it (`0.066923` against its own `0.318111` and the corrected `0.374848`) while
`realmatch_fourtris` (`0.615697`) and `realmatch_blueprint` (`0.632769`) improve: the mechanism
EXP-134 recorded is visible in the distribution, not only in the mean.

**Kill applied.** The frame reads `help`, so the frame arm stands as an accuracy route as far as this
crossing goes. The head reads below its ceiling, so this card refuses any further frame arm as a
route to `0.862637`: a `0.307347` gap produced by a `0.4542`-point move in per-cell error is not
closed by better framing. The next object is the `fourwide` mechanism, not another frame.

**Not claimed.** No UI surface was exercised. The label-chosen numbers place a bound and never a
decision the read ships; the shipped crossing stays `0.0` and its refusals are unchanged. EXP-131B's
correction is applied here unfitted to three clients that are not its fit population, and the
ceiling is compared across populations rather than substituted for this one.

## EXP-136 - why the exact frame is the best by median and the worst by mean

Status: **pre-registered before its gated run**, 2026-12-05. Its instrument is
`scripts/exp136_fourwide_mechanism.py`. A three-board-per-client probe shaped the instrument; the
bars below are fixed before the `120`-board run and are not edited after it.

- Question: EXP-135 measured a split it could not explain - the exact frame holds the best median
  board F1 (`0.577352`) and the worst mean (`0.438463`), with `realmatch_fourwide` collapsed to
  `0.066923`. Is that collapse a frame error, an outlier board, a degenerate cell population, or a
  property of what the frame puts under a cell?
- Mechanism: none is added. The card measures the sampled content each frame places under a cell -
  the pixel spread inside the cell interior, a deterministic **instrument** that enters no inference
  path - beside the head's own per-cell ranking and the board's label-chosen bound, so a bias is
  never read as a ranking and a ranking is never read as a frame.
- Information: pixels and the three frames only. The label-chosen numbers place bounds and
  instruments; the shipped read keeps its `0.0` crossing and its refusals.
- Generalization: the same three held-out clients, EXP-131B's correction still applied unfitted to
  three clients that are not its fit population.
- Population: EXP-135's `120` held-out boards (seeds `700000 + global_client_index*1000 + index`),
  one frozen checkpoint, nothing trained.
- Admission: every arm's per-board F1 at `0.0` must reproduce `docs/exp135-head-at-frame.json` to
  `1e-9` on all `120` boards (`360` values), or the instrument changed and the run is refused.
- Kill: three numeric bars (`1.25x`, `3x`, `0.75` and `0.85`), decided on the run's own medians.
  - The flat-interior account is **accepted** only if (i) at the exact frame `realmatch_fourwide`'s
    occupied interior spread is below `1.25x` its empty spread, (ii) `realmatch_fourtris` and
    `realmatch_blueprint` at the exact frame show occupied spread at least `3x` their empty spread,
    and (iii) the exact-frame `logit_auroc` median on `realmatch_fourwide` is below `0.75` while
    both other clients are at least `0.85`.
  - If any bar fails the account is **refused**: the card states which bar failed and does not hunt
    for a second cause inside the same run.
  - Either way the card records whether any frame ordering may be claimed; it may not claim a
    delta below `0.020` F1 on the deciding population.
- Cheapest instrument: `scripts/exp136_fourwide_mechanism.py`, three reads per board plus a `5x5`
  interior sample per cell.
- Cost: `360` read passes (about `120` s); declared `2048` MiB, `1800` s and `360` work items under
  `runs/exp136-fourwide-mechanism-r1-job.json`.
- Disk: one report under `2` MiB.

### EXP-136 - result

Status: **read; the flat-interior account is accepted on all three bars, and cross-frame monotonicity
is refused.** Receipt `runs/exp136-fourwide-mechanism-r1-job.json` (`passed`, exit `0`, `205.218` s,
clean at `f2b98bd`); report `docs/exp136-fourwide-mechanism.json`. Admission held: all `360` per-board
values (three arms x `120` boards) reproduce `docs/exp135-head-at-frame.json` at `0.0`.

**The split is arithmetic, and it is a bimodal board distribution.** Over the `120` boards the exact
frame is the best arm on `65` boards by F1 and on `79` by label-chosen bound (own `19`/`17`,
corrected `53`/`41`), and its median is the highest of the three (`0.577352` against `0.532033` and
`0.398020`). Its median comes from the `80` boards it improves - median `0.675242` - while the `40`
`realmatch_fourwide` boards sit at a median of `0.061072`. The mean is linear, so those `40` boards
carry `40 x 0.066923/120 = 0.022308` of it and the exact frame lands at `0.438463`, below the corrected `0.488673`, which never collapses.

**Premise corrected.** The card asked why the exact frame is "the worst by mean". Measured across all
three arms it is not: the own frame's mean is `0.388668`, lower than the exact frame's `0.438463`. The
accurate statement - and the one every page now carries - is that the exact frame has the best median
of the three and the worse mean of the two frames that move from the read's own frame toward the true
one (`0.438463` against the correction's `0.488673`, a `0.050210` deficit with a `0.045319` median
advantage). The pre-registered text is left as written, as a card is not edited after its run; the
test `tests/test_frame_order_limitation.py` pins the corrected form. Median and mean are not disagreeing about the frame;
they are weighting the same two blocks differently.

**The collapse is what the frame puts under a cell, not where the cell is.** The exact arm samples the
lattice the renderer drew (`render_case_v4` builds `Board(rows, final_lattice)`, and `_cell_box` is
exactly `origin + column*u + row*v`), so the frame is right; the pixels inside its cells are not
informative for this read on this client. Measured medians over `120` boards, occupied/empty interior
spread in grey levels, then the board's own label-separability of that statistic and the head's
per-cell ranking:

| client | arm | pitch px | occupied std | empty std | ratio | std AUROC | logit AUROC | F1@0 | bound |
|---|---|---|---|---|---|---|---|---|---|
| fourtris | own | `32.75` | `28.38` | `10.37` | `2.74` | `0.650` | `0.834` | `0.396` | `0.595` |
| fourtris | corrected | `39.75` | `42.97` | `11.16` | `3.85` | `0.813` | `0.898` | `0.526` | `0.672` |
| fourtris | exact | `43.47` | `23.26` | `1.86` | `12.50` | `0.976` | `0.936` | `0.616` | `0.748` |
| fourwide | own | `20.55` | `5.39` | `7.37` | `0.73` | `0.483` | `0.732` | `0.318` | `0.455` |
| fourwide | corrected | `24.94` | `9.43` | `7.63` | `1.24` | `0.550` | `0.740` | `0.375` | `0.524` |
| fourwide | exact | `37.16` | `0.64` | `1.03` | `0.62` | `0.599` | `0.598` | `0.067` | `0.379` |
| blueprint | own | `32.18` | `33.73` | `11.15` | `3.02` | `0.670` | `0.861` | `0.451` | `0.574` |
| blueprint | corrected | `39.05` | `49.52` | `11.72` | `4.23` | `0.802` | `0.893` | `0.565` | `0.689` |
| blueprint | exact | `43.30` | `25.87` | `2.81` | `9.22` | `0.975` | `0.941` | `0.633` | `0.755` |

`realmatch_fourwide` draws flat pieces with `grid="none"` over a well that is a `0.94` shade of a
solid background, so at its true pitch an occupied cell's interior is uniform - `0.64` grey levels of
spread against `1.03` for an empty cell, a ratio of `0.62`, so an occupied cell is *flatter* than an
empty one. The other two clients draw bevelled pieces with grid lines and show `12.50x` and `9.22x`
the structure on occupied cells. The head's ranking follows the structure it is handed: `0.598` on
fourwide at the exact frame, the lowest cell of the table, against `0.936` and `0.941` on the two
clients whose skins carry detail. At the mis-scaled frames every sampled patch straddles drawn-cell
boundaries, so the read still has edges to work with on fourwide (`0.732`, `0.740`) - which is why
the read prefers a frame that is `6.5` cells wrong to one that is exact.

**Per-board evidence.** The fourwide boards that collapse all collapse together: seed `704004`
(`56` occupied) reads `0.194` at the exact frame against `0.376` own and `0.630` corrected, `704029`
`0.180` / `0.455` / `0.463`, `704032` `0.176` / `0.500` / `0.598`, `704015` `0.124` / `0.468` /
`0.621`; seeds `704012` (`18` occupied) and `704023` (`16`) read `0.000` at the exact frame against
`0.242` and `0.247` own. No fourwide board exceeds `0.194` under the exact frame, and the two boards
with `0` occupied cells (`704013`, `704027`) read `0` in every arm because there is nothing to find.
At the other end the exact frame's best boards are `703003` (`0.866`, fourtris), `705001` (`0.892`)
and `705015` (`0.871`, blueprint), all far above their own-frame reads.

**Kill applied.** Bar (i) `0.62 < 1.25` held, bar (ii) `12.50` and `9.22` against `3` held, bar (iii)
`0.598 < 0.75` with `0.936` and `0.941` against `0.85` held. The flat-interior account stands.

**One mechanical repair.** `runs/suite-checkpoint-r14-job.json` failed on this card's own `- Kill:`
line, which said "numeric" without a digit; the workflow contract requires a digit on that line. The
line now carries the bars (`1.25x`, `3x`, `0.75`, `0.85`) that the run already applied, and no bar,
population or figure moved. The failed suite is retained.

**Verdict: no frame ordering may be claimed across these clients.** A frame that is geometrically
exact is the best frame for this read on two clients and the worst on the third, because the frames
change what the per-cell decision can see and not only where it looks. The recorded rule for later
summaries is therefore per client: the pooled mean of a frame arm mixes an improved block with a
collapsed one and must not be read as the frame's value, and no card may claim that a frame repair is
monotone in frame error on this population.

**Not claimed.** No UI surface was exercised. The interior-spread statistic is a deterministic
instrument and enters no inference path; the label-chosen bounds and AUROCs are instruments, never a
shipped rule, and the shipped read keeps its `0.0` crossing. EXP-131B's correction is still applied
unfitted to three clients outside its fit population.

## EXP-137 - is the interior-structure signal a refusal head?

Status: **pre-registered before its gated run**, 2026-12-05. Instrument
`scripts/exp137_refusal_head.py`; the bar is written into the script's `BAR` and committed with this
card, so the run applies it mechanically and no bar can move after a result is seen.

- Question: EXP-136 measured a per-cell pixel spread under the read's cells. Is that statistic a
  usable uncertainty head for the occupancy read - does it rank the read's own errors well enough to
  become the refusal signal the record lacks - or does it fail as well?
- Mechanism: none is added. The spread is a deterministic statistic, so this card measures whether
  the *information* exists. A shipped refusal rule must consume it as a feature of a learned head,
  never as a threshold on the statistic (AGENTS rule 3), and the card says so in its verdict.
- Information: pixels at the frame. No truth enters the signal; truth enters only to score it, as an
  instrument readout.
- Generalization: the three held-out clients only, nothing fitted here.
- Population: EXP-135's `120` boards, identical seeds, one frozen checkpoint, three arms
  (`own` shipped frame, `corrected`, `truth`).
- Admission: all `360` per-board F1 values (three arms x `120` boards) must reproduce
  `docs/exp135-head-at-frame.json` at `1e-9`, or the run is refused.
- Kill: three numeric bars (`0.520`, `0.520`, `0.020`), all on the **`own`** frame, because that is
the frame a refusal rule would ship on. The signal **clears** only if (i) its pooled AUROC for the read's per-cell error is at
  least `0.520` (this programme's `0.020` AUC claim floor over chance), (ii) its median per-board
  AUROC is at least `0.520` (the board population is bimodal, so the median is reported beside the
  pooled figure), and (iii) it beats the shipped margin `-|logit|` by at least `0.020` in pooled AUROC
  at the same frame - a refusal head must carry a signal the incumbent does not already have.
  Any bar missed is a **refusal**, recorded with per-board evidence; no bar is repaired after the run.
- Declared diagnostic, not a bar: a no-fit rank average of the two signals, so the card can say
  whether the structure signal adds anything to the margin at all.
- Recorded-contradiction clause: the record states the margin "anti-ranks the read's own errors
  (`0.142212`)". If this run measures a different orientation of that quantity, the card states the
  discrepancy with both numbers and does not restate the old verdict as if it were unchecked.
- Cheapest instrument: `scripts/exp137_refusal_head.py`, three reads per board plus the `5x5`
  interior sample.
- Cost: `360` read passes (about `200` s); declared `2048` MiB, `1800` s, `360` work items under
  `runs/exp137-refusal-head-r1-job.json`.
- Disk: one report under `2` MiB.
### EXP-137 - result

Status: **read; the signal is refused on two of the card's three bars.** Receipt
`runs/exp137-refusal-head-r1-job.json` (`passed`, exit `0`, `163.893` s, clean at `ed2b48a`); report
`docs/exp137-refusal-head.json`. Admission held: all `360` per-board F1 values (three arms x `120`
boards) reproduce EXP-135 at `0.0`. The bar was written into the instrument's `BAR` and committed
before the run (`ed2b48a`), so it was applied mechanically and could not move.

**One mechanical repair.** `runs/suite-checkpoint-r16-job.json` failed on this card's `- Kill:` line,
which said "three numeric bars" without carrying the digits on that line; the committed instrument
already held `0.520`/`0.520`/`0.020` and the run applied them. The line now states the same three
numbers explicitly and **no bar moved**. The failed suite is retained.

**The bar, as registered and as measured** (all on the shipped `own` frame):

| bar | registered | measured | holds |
|---|---|---|---|
| pooled AUROC of `-spread` for the read's per-cell error | `>= 0.520` | `0.5412` | yes |
| median per-board AUROC, same signal | `>= 0.520` | `0.4760` | **no** |
| pooled advantage over the shipped margin `-|logit|` | `>= 0.020` | `-0.2755` | **no** |

**Why the pooled figure passes and the median fails is the same bimodality EXP-136 found.** The
structure signal clears chance on `46` of `120` boards, and the count is not spread across clients:
`realmatch_fourwide` clears on `32` of `40`, `realmatch_fourtris` on `7`, `realmatch_blueprint` on
`7`. Its pooled `0.5412` is a client mix, not a property of the read.

**Worse than weak - its direction depends on the frame.** At the shipped frame an error cell has
*more* interior spread than a correct one (`16.11` against `11.03` grey levels, so `-spread` is the
wrong heading and the board median `0.4760` sits below chance); at the exact frame an error cell has
*less* (`2.74` against `4.80`, median `0.5551`). A statistic that reverses heading between two frames
of the same pixels is measuring how much drawn-cell boundary the grid straddles, not how uncertain the
read is, and it cannot be a shipped uncertainty head on that evidence.

**Per board** (shipped frame; spread AUROC for error / margin `/` F1 at `0.0`): the weakest are
`703017` `0.2633` / `0.8208` / `0.705`, `705019` `0.2949` / `0.8374` / `0.000`, `703033` `0.3006` /
`0.8643` / `0.574`, `703035` `0.3114` / `0.9012` / `0.293`, `703023` `0.3177` / `0.8421` / `0.579`; the
strongest are `705002` `0.6563` / `0.7983` / `0.800`, `704038` `0.6440` / `0.8530` / `0.141`, `704007`
`0.6374` / `0.7645` / `0.506`, `704033` `0.6356` / `0.8295` / `0.230`, `704027` `0.6295` / `0.8391` /
`0.000`. On every one of those boards the margin, correctly oriented, outranks the structure signal.

**The recorded-contradiction clause fired, and this is the card's second finding.** The record says the
shipped margin "anti-ranks the read's own errors (`0.142212`)". Measured here: the median per-board
AUROC of `-|logit|` for the read's error is `0.8578` at the exact frame and `0.8371` at the shipped
frame, and its complement - `|logit|` as a *certainty* score against error - is `0.1422` at the exact
frame, which is the recorded `0.142212` to four places. So the two figures are one quantity read in
opposite orientations: the margin carries a strong error ranking (`0.8167` pooled at the shipped
frame, `0.80`-`0.86` on every client), and what failed in EXP-134 was the *abstention policy*, not the
signal. The old sentence is not restated here as a verdict; it is corrected.

**Abstention does not follow from ranking.** Dropping the `10%` least-certain visible cells at the
shipped frame moves pooled F1 `0.4556` -> `0.4556` on the structure signal and `0.4556` -> `0.4470` on
the margin; at the exact frame the margin's abstention *gains* (`0.5225` -> `0.5605`). A ranking is not
a policy, and the record has no measured rule that turns either ranking into a better board answer.

**Path to a shipped rule: none on this evidence.** Had the bar cleared, the path would have been a
learned head consuming the spread as a feature (never a threshold on a deterministic statistic, AGENTS
rule 3), fitted on the training clients and decided here. It did not clear, and the spread is refused
as an uncertainty head. The margin's ranking is the only measured signal, and it does not convert to
F1 at the shipped frame.

**Not claimed.** No UI surface. Nothing is trained; no threshold, gate or frozen scope moves; the
`166` captures remain **no** for occupancy. The structure statistic remains an instrument that enters
no inference path, and the held-out clients are outside the fit population of the correction applied
to the `corrected` arm.
## EXP-138 - what does a refused cell do to the board's answer?

Status: **pre-registered before its gated run**, 2026-12-06. Instrument
`scripts/exp138_refusal_rule.py`; the bars are written into the script's `BAR` and committed with this
card, so the run applies them mechanically and no bar can move after a result is seen.

- Question: EXP-137 refused the refusal *signal* and left the *rule* open: the ranking exists in the
  margin (`0.8167` pooled, `0.8371` median per board) but the only measured policy deletes the
  least-certain decile before scoring, moving pooled F1 `0.455638` -> `0.447011`. If a refused cell is
  instead carried as an unknown and decided by the board's own structure, does the board read better by
  at least `0.020`?
- Mechanism: a column's pile has one surface, so a column reads as a bottom prefix of occupied cells.
  Each column's cut is the maximum-agreement breakpoint over a declared evidence set - a prefix-sum
  argmax, no labels, no threshold, no fitted parameter, ties to the lowest cut. The rule decides only
  the cells the read refused; every other cell keeps the shipped `logit > 0`. Nothing is trained.
- Information: the refused set is the read's own `|logit|` decile, so no truth enters the rule. Truth
  enters only to score it, and the report measures where the prior is false (holes) per board.
- Generalization: the three held-out clients only, nothing fitted; each client's pooled and median gain
  are reported and the pooled bar cannot be carried by one client.
- Population: EXP-135's `120` held-out boards, identical seeds, one frozen checkpoint. The prior's
  validity on that population was measured before this card from the same sampler without the model:
  `71` of `120` boards carry a hole, `5.5%` of cells, so the constraint is a strong prior and not a
  guarantee, and the report re-measures it.
- Admission: the `own` arm must reproduce `0.4556379977` pooled F1 at `1e-12` on the untouched shipped
  path, the `drop` arm must reproduce EXP-137's `0.447011` at `1e-6`, and all `360` per-board F1 values
  (three arms x `120` boards) must reproduce `docs/exp135-head-at-frame.json` at `1e-9`; any miss and the
  run is refused before a verdict is read.
- Kill: five numeric bars (`0.020`, `0.020`, `0.000` with a `0.50` client share, `0.020`, `0.020`), all on the shipped `own` frame except the fourth, which is the `truth` frame.
  The rule **clears** only if (i) pooled F1 gain over `base` is at least `0.020`; (ii) the median
  per-board gain is at least `0.020`, so a bimodal mix cannot carry a pooled pass; (iii) every client's
  median per-board gain is at least `0.000` and no single client supplies more than `0.50` of the pooled
  gain, which is EXP-137's failure mode made mechanical; (iv) the same rule gains at least `0.020` at the
  `truth` frame, so the effect is not an artefact of which frame's boundary a cell straddles; and (v) the
  rule is not worse than the `monotone_all` control by more than `0.020`, so a constraint that never
  needs a refusal cannot be credited to the refusal. Any bar missed is a **refusal**; no bar is repaired
  after the run.
- Declared controls and diagnostics, not bars: `drop` (the incumbent rule), `occupied` (the literal
  "unknown is not empty" reading of the refused set) and `monotone_all` (the constraint fitted on and
  applied to every cell); per-board refused-cell hit rates for `base` and `third`, the flips the rule
  made, and the interior spread on error cells (EXP-137's statistic, reported so the two refusals can be
  read together).
- Cheapest instrument: `scripts/exp138_refusal_rule.py`, three reads per board plus prefix-sum cuts.
- Cost: `360` read passes (about `200` s); declared `2048` MiB, `1800` s, `360` work items under
  `runs/exp138-refusal-rule-r1-job.json`.
- Disk: one report under `2` MiB.
### EXP-138 - result

Status: **read; the third-state rule is refused on three of the card's five bars.** Receipts
`runs/exp138-refusal-rule-r1-job.json` (`failed`, exit `1`, `181.103` s, clean at `86bad21`) and
`runs/exp138-refusal-rule-r2-job.json` (`passed`, exit `0`, `264.062` s, clean at `ee0506c`); report
`docs/exp138-refusal-rule.json`. The bars were written into `BAR` and committed with this card at
`86bad21`, before either run, and none of them moved.

**One instrument repair, no bar moved.** `-r1` read all `120` boards and every arm and then died at
the write: a `numpy` bool is not a JSON value, so a gate comparison took the whole run's numbers with
it (V-364). `json_ready` converts numpy scalars at the one boundary; `-r2` is the named run and `-r1`
is retained as the record of the repair.

**Gates held.** All `360` per-board F1 values reproduce `docs/exp135-head-at-frame.json` at `0.0`, the
untouched shipped path reproduces `0.4556379977009091` at `1e-12`, and the incumbent `drop` arm
reproduces EXP-137's `0.447011` at `1e-6` - so the arms differ only in what a refused cell does.

| bar (shipped frame unless stated) | needed | measured | |
|---|---|---|---|
| pooled F1 gain over `base` | `>= 0.020` | `+0.020101` | pass |
| median per-board gain | `>= 0.020` | `+0.010173` | **fail** |
| every client's median board gain | `>= 0.000` | `0.000000` (`fourtris`) | pass, at exactly zero |
| one client's share of the pooled gain | `<= 0.50` | `0.381497` | pass |
| same gain at the `truth` frame | `>= 0.020` | `+0.006872` | **fail** |
| `third` against `monotone_all` | `>= -0.020` | `-0.028650` | **fail** |

**Pooled, by arm** (`own` / `truth`): `base` `0.455638` / `0.522488`; `drop` `0.447011` / `0.560542`;
`third` `0.475739` / `0.529360`; `occupied` `0.485281` / `0.494503`; `monotone_all` `0.504390` /
`0.556205`. Per-board medians against `base`: `third` `+0.010173` (`68` of `120` improved), `occupied`
`+0.038784` (`86`), `monotone_all` `+0.041298` (`86`), `drop` `-0.013848` (`38`).

- **The claim is refused, and the pooled pass is a mix.** `+0.020101` clears `0.020` by `0.000101`
  while the median board moves `+0.010173`, and the mix is one client's absence: `fourtris` gains
  `+0.017113` pooled with a median board gain of `0.000000`, a mean of `-0.006577` and `17` of `40`
  boards improved, against `fourwide` `+0.025240`/`+0.033513` (`29` of `40`) and `blueprint`
  `+0.023808`/`+0.011032` (`22` of `40`). This is EXP-137's failure made mechanical by the card's own
  per-board and per-client bars, and caught by them.
- **The refused cells do carry information.** Across `2,400` refused cells (`20` a board) the shipped
  read is right about `1,308` and the constrained decision about `1,536` - a `54.5%` -> `64.0%` hit
  rate, `+10.9`/`+5.0`/`+12.6` points by client, with `924` cells flipped. The direction of the effect
  is stable on that population; what is not stable is its board-level size.
- **But the gain is the constraint's, not the refusal's.** The same column-surface fit applied to
  *every* cell reads `0.504390`, `+0.048752` over `base` (`2.4x` the third state's gain) with a median
  board gain nearly four times larger and the same `86` of `120` boards improved, and it holds at the
  exact frame too (`0.556205`, `+0.033717`). The attribution bar is missed by `0.008650` past its
  slack, so the card cannot credit the refusal with it. A rule that never needs a refusal gains more
  than the rule that is only a refusal.
- **The most literal reading wins the diagnostic.** "Unknown is not empty" taken as *occupied* reads
  `0.485281` (`+0.029643` pooled, median `+0.038784`), better than carrying the unknown and deciding
  it by structure. The read under-predicts occupancy at this frame, so refusing to empty a cell helps
  for the trivial reason, not the structural one.
- **Not frame-stable.** At the exact frame the third state gains `+0.006872`, a tenth of its shipped
  gain, while `drop` *gains* there (`0.522488` -> `0.560542`) and is the best simple policy at that
  frame. That `0.560542` independently reproduces EXP-134's recorded exact-frame abstention
  (`0.5225` -> `0.5605`) - a corroboration of a number this card did not set out to check.
- **Named boards** (`base` -> `third`, refused hit `before` -> `after`): weakest `blueprint/705027`
  `0.500` -> `0.222` (`15` -> `12` of `20`, `9` flips), `fourtris/703020` `0.333` -> `0.100`,
  `blueprint/705000` `0.239` -> `0.034`, `blueprint/705034` `0.333` -> `0.194`, `fourtris/703026`
  `0.571` -> `0.440`; strongest `blueprint/705023` `0.154` -> `0.333` (`13` -> `19`),
  `blueprint/705033` `0.133` -> `0.276`, `fourwide/704003` `0.395` -> `0.506`,
  `blueprint/705028` `0.469` -> `0.571`, `fourwide/704017` `0.378` -> `0.477`. Where the shipped read
  was already good the surface can cost five cells; where it was near zero the surface recovers six.
- **Answered by EXP-139, not overwritten.** The card's next object was whether a learned read-out can
  reach this projection. It cannot at EXP-139's declared fit budget: the refit of the checkpoint's own
  `Linear(64, 1)` head reads `0.403824` pooled against `0.504390`, and its control shows the loss is
  cross-client transfer (`0.716810` on its `180` fit boards, `0.295807` held out), so the projection
  stays a teacher and this number stays an instrument.
- **The prior's validity is measured, not assumed.** `71` of the `120` boards carry a hole (`1,314`
  cells, `5.475%`, `49` boards exactly column-monotone), so the constraint is a strong prior and not
  a guarantee - and that is the reason the deterministic projection can never ship as it stands
  (AGENTS rule 3): it is a teacher, and the next object is a learned read-out that has to earn it.
- **The ceiling is untouched.** `0.504390` is `0.358247` below `0.862637` and below EXP-135's
  corrected-frame label-chosen bound `0.555290` (a different arm and frame, stated as such), so no
  downstream spending on this read reaches the ceiling: the route there still has to be a better read.
## EXP-139 - can a learned read-out bank the surface projection's gain, or is it the teacher's alone?

Status: **pre-registered before its gated run**, 2026-12-06. Instrument
`scripts/exp139_surface_distillation.py`; the bars and the gate constants are written into its `BAR`
and committed with this card, so the run applies them mechanically and no bar can move after a result
is seen.

- Question: EXP-138's deterministic projection onto the boards' surface family reads `0.504390` pooled
  F1 (`+0.048752` over the shipped `0.455638`) and cannot ship, because the prior is false on `71` of
  `120` boards. Is that number information a *learned* read-out can extract, or is it only obtainable
  by applying the exact constraint?
- Mechanism: the checkpoint's per-cell features are frozen and its published occupancy head is one
  `Linear(64, 1)`. This card refits exactly that module - a frozen-read refit, no `src/` change, no
  new flag - against the projection's own decisions, so the surface family enters **at fit time only**.
  Inference is the refit's `logit > 0`: no surface rule, no per-board adjustment, no threshold.
- Information: the structural information is the teacher's decisions on the fit boards; the student
  never sees a constraint at inference and never sees a held-out board at fit time.
- Generalization: fitted on the three training clients only, decided on the three held-out clients
  the whole programme uses. Training-fit F1 is reported as a diagnostic and decides nothing (AGENTS).
- Population: the same `120` held-out boards at seeds `700000+client_index*1000+index`, own frame and
  exact frame; fit boards at seeds `600000+client_index*1000+index`, `60` per training client
  (`180` boards, `36,000` cells).
- Admission: the gate arm must reproduce, on the untouched shipped path, `0.4556379977` pooled
  at the shipped frame and `0.5224876681` at the exact frame at `1e-12`, and EXP-138's projection must
  reproduce `0.5043896321070235` and `0.5562048133108844` at `1e-12`; any miss and the run is refused
  before a verdict is read, because it would mean the arms differ in something besides the read-out.
- Kill: five numeric bars (`0.020`, `0.020`, `0.000` with a `0.50` client share, `0.020`, `0.020`). The
  student **clears** only if (i) its pooled F1 beats the projection's `0.504390` by at least `0.020` on
  the shipped frame - the teacher can never ship, so a match is a tie and the projection stays the
  better comparison; (ii) the median per-board gain over the projection is at least `0.020`, so a
  bimodal mix cannot carry a pooled pass; (iii) every client's median board gain is at least `0.000`
  and no client supplies more than `0.50` of the pooled gain; (iv) the gain over the projection at the
  exact frame is at least `0.020`, the student's only cross-frame test and outside its fit frame; and
  (v) the structural-target fit is not more than `0.020` behind the plain truth-target refit, so a
  gain from the refit alone cannot be credited to the surface family. Any bar missed is a **refusal**
  with the numbers reported; no bar is repaired after the run.
- Declared control, not a bar: `student_truth`, the same refit against the corpus truth, which is what
  separates "the surface family helped" from "any refit at this budget helps".
- Refused by construction: the exact-constraint arm is the comparison, never the win; no frame
  ordering is claimed (EXP-136); the `0.862637` ceiling is not a route here.
- Cheapest instrument: one hook on the existing head module, `720` held-out read passes plus `180` fit
  passes, `25` Newton steps per fit on a `64`-column design.
- Cost: about `900` read passes; declared `2048` MiB, `1800` s, `900` work items under
  `runs/exp139-surface-distillation-r1-job.json`.
- Disk: one report under `2` MiB.
### EXP-139 - result

Status: **read; the learned read-out is refused on five of the card's five bars, and in the opposite
direction.** Receipt `runs/exp139-surface-distillation-r1-job.json` (`passed`, exit `0`, `269.489` s,
clean at `2009f0d`); report `docs/exp139-surface-distillation.json`. The bars and the gate constants
were written into `BAR` and committed with this card at `e8bac27`, before the run, and none moved.

**All four gates held exactly.** On the untouched shipped path the run reproduces `0.455638` at the
shipped frame and `0.522488` at the exact frame at `1e-12`, and EXP-138's projection reproduces
`0.504390` and `0.556205` at `1e-12`, so the arms differ only in the read-out - which is what makes
the comparison below a statement about the read-out rather than about the harness.

| bar (shipped frame unless stated) | needed | measured | |
|---|---|---|---|
| pooled F1 over the projection's `0.504390` | `>= +0.020` | `-0.100565` | **fail** |
| median per-board gain over the projection | `>= +0.020` | `-0.097569` (`24` of `120` improved) | **fail** |
| every client's median board gain | `>= 0.000` | `-0.100934` (`fourtris` `-0.095595`, `fourwide` `-0.096424`) | **fail** |
| one client's share of the pooled gain | `<= 0.50` | `1.0` (no client gains) | **fail** |
| gain over the projection at the exact frame | `>= +0.020` | `-0.059130` | **fail** |
| structural targets against the plain refit | `>= -0.020` | `+0.108018` | pass |

**Pooled, by arm** (`own` / `truth`): `base` `0.455638` / `0.522488`; `projection` `0.504390` /
`0.556205`; `student` `0.403824` / `0.497075`; `student_truth` `0.295807` / `0.295783`.

- **The claim is refused, and not narrowly.** The learned read-out is `0.100565` *below* the teacher it
  was fitted to imitate, `0.051814` below the shipped head it replaced, with a median board gain of
  `-0.097569` and `24` of `120` boards improved. All three clients move the same way (`-0.040594`,
  `-0.087048`, `-0.088973` pooled; medians `0.440476` -> `0.448916` -> `0.332721`, `0.349613` ->
  `0.404819` -> `0.270292`, `0.503012` -> `0.565256` -> `0.377392` for base, projection, student), and
  the exact-frame test does not rescue it (`0.497075` against `0.556205`).
- **Why: the teacher's decisions are not linearly representable from the frozen features.** On its own
  fit population (`180` boards, `36,000` cells, `64` features, `lambda = 1e-3`, converged in `11`
  Newton steps) the student imitates the projection at only `0.687196` F1, and `0.585679` against the
  corpus truth - while the plain refit imitates truth at `0.716810`. The projection is a function of a
  whole column's logits; a per-cell linear head is a function of one cell. A read-out that cannot fit
  its teacher on the data it was fitted on cannot be said to have failed by generalizing.
- **Amended by EXP-140, not overwritten.** This one-budget reading of the control is superseded by the
  ladder: at `540` and `1,260` boards the structural-target refit reads `0.470887` and `0.468747` while
  the truth-target control stays flat at `0.295807` -> `0.295636` -> `0.295636`, so the transfer gain
  needs the structural targets *and* the boards, and what this budget measured was the boards' absence.
- **The control is the sharper fact: the refit does not transfer across clients.** The plain
  truth-target refit reaches `0.716810` on the training clients and reads `0.295807` on the held-out
  ones - `0.159831` *below* the checkpoint's own head - so at this budget the refit's loss is dominated
  by cross-client transfer, not by the targets. This is AGENTS' error-transfer rule measured for a head
  refit: a fit on three clients transfers its own population's calibration, not its signal.
- **The one bar that passes says the surface family is not the problem.** The structural-target student
  is `+0.108018` ahead of the plain refit, so the teacher's decisions do carry something the truth
  targets do not - but both are below the shipped head, so the card cannot credit the surface family
  with a gain it does not produce. That is the honest reading of a pass on bar (v): it isolates *what
  the refit lost*, not what the student won.
- **Named boards** (`base` / `projection` / `student`): best `703031` `0.492`/`0.349`/`0.624`,
  `703038` `0.598`/`0.641`/`0.833`, `704015` `0.468`/`0.438`/`0.570`, `705022` `0.560`/`0.577`/`0.709`;
  worst `705027` `0.500`/`0.533`/`0.000`, `703027` `0.531`/`0.564`/`0.133`, `703016`
  `0.475`/`0.459`/`0.035`, `705028` `0.469`/`0.635`/`0.227`. The refit does not fail uniformly: it
  beats both references on four boards and collapses to zero on others, which is the signature of a
  read-out whose calibration does not match the client, not of one that is merely weaker.
- **What this closes.** The `+0.048752` is not downstream-recoverable by the read-out form the
  checkpoint ships, at the fit budget this card declared: the projection stays a teacher, and the route
  to `0.862637` remains a better read rather than better spending on this read's output. The limit the
  card states rather than hides: the fit population is `180` boards against the checkpoint's own
  training corpus, so a larger refit is *not* refused by this measurement - it is the next question,
  and pre-registering it is the only way to tell a representation bound from a budget one.
## EXP-140 - is the refit's failure a representation bound or a fit-budget bound?

Status: **pre-registered before its gated run**, 2026-12-06. Instrument `scripts/exp140_fit_ladder.py`;
the ladder, both claims' bars and the gate constants are written into its `BAR` and committed with this
card, so the run applies them mechanically and no bar can move after a result is seen.

- Question: EXP-139's refitted read-out read `0.403824` pooled on the held-out clients, `0.100565`
  below the teacher it imitated, while imitating that teacher at only `0.687196` on its own `180` fit
  boards. Is that a **representation** bound - a per-cell linear head cannot carry a whole-column
  constraint, so imitation stays flat however much data it sees - or a **fit-budget** bound - imitation
  rises with more boards while cross-client transfer stays broken?
- Mechanism: none is added. This card changes exactly one thing against EXP-139: the number of fit
  boards. Same frozen checkpoint, same refit of its published `Linear(64, 1)` head, same fit-time-only
  surface family through the teacher's targets, same `lambda = 1e-3` and `25` Newton steps, and the same
  inference at every rung: `logit > 0`, no surface rule, no threshold, no per-board adjustment. A bigger
  refit is not licence to add one.
- Information: the only new information is more training-client boards; the held-out clients are never
  seen at fit time and the teacher's targets are the same function at every rung.
- Generalization: fitted on the three training clients, decided on the three held-out clients.
- Population: ladder `60` / `180` / `420` boards per training client (`180` / `540` / `1,260` in total,
  each rung a prefix of the next), the low rung being EXP-139's budget; the held-out decision population
  is the same `120` boards at seeds `700000+client_index*1000+index`. **Ceiling named, not saturated:**
  the fit corpus supports `1,000` boards per training client before the held-out seed block (indices
  `0..999`, so `3,000` in total); this card's ladder tops at `1,260` (`42%` of that ceiling) because the
  declared wall cap prices it, and the report states the share rather than implying the corpus is
  exhausted.
- Admission: on the untouched shipped path the run must reproduce `0.455638` pooled at the shipped
  frame, `0.522488` at the exact frame, EXP-138's projection `0.504390` and `0.556205`, and the
  projection's board median `0.455229`, all at `1e-12` (`1e-6` for the median); any miss and the run is
  refused before a claim is read, because it would mean the arms differ in something besides the
  read-out and the fit population.
- Kill: nine numeric bars in two claims that are reported separately (`0.000`, `0.020`, `0.000` for
  imitation; `0.020` slack under `0.504390`, the `0.455638` ceiling, and `0.020` at each median and at
  the exact frame for transfer). **Claim 1 - scaling lifts imitation - is confirmed** only if, on the
  constant low-rung population (the first `60` boards per training client, so the yardstick cannot
  change with the budget): imitation is non-decreasing at both ladder steps (`>= 0.000`), rises by at
  least `0.020` from bottom to top, and rises on every training client (`>= 0.000`). **Claim 2 - scaling
  does not rescue transfer - is confirmed** only if at every rung the held-out pooled F1 is at least
  `0.020` below the projection's `0.504390` **and** below the shipped baseline `0.455638`, and at the top
  rung the board median is at least `0.020` below the projection's `0.455229`, every client's median is
  at least `0.020` below that client's projection median, and the exact-frame pooled F1 is at least
  `0.020` below `0.556205`. Either claim missed is a **plain refusal**; no bar is re-cut after the run,
  and a miss is never reported as a near-miss.
- Declared control, not a bar: the plain truth-target refit on the same ladder, so the quantised reading
  - refit losing its clients against refit losing its targets - is separated at every budget instead of
  only at `180` boards. Full-population imitation is likewise reported as a diagnostic beside the
  constant-population figure the bar uses.
- Refused by construction: no frame ordering is claimed (EXP-136); the deterministic projection stays a
  comparison and a teacher, never a shipped rule (its prior is false on `71` of `120` boards); the
  `0.862637` ceiling is not a route, and no credit is given to a form that cannot be deployed without
  the exact constraint.
- Cheapest instrument: one hook on the existing head module, `1,260` fit reads at the deepest rung, then
  `14` read passes per held-out board (two published, six student, six control).
- Cost: about `2,940` read passes; declared `2048` MiB, `2400` s, `3000` work items under
  `runs/exp140-fit-ladder-r1-job.json`.
- Disk: one report under `3` MiB.
**Amended by EXP-141 (V-365/V-366), 2026-12-06 - corrected in place, not overwritten.** The result above
was measured with a feature capture that reshaped a `20 x 10` board on a `13`-wide stride and with a refit
installed without un-standardising its weights, so its `student` `0.403824` and `student_truth` `0.295807`
are not the fitted read-out's numbers. Re-run with the harness repaired and this card's bars untouched
(`runs/exp139-corrected-r2-job.json`, `passed`, exit `0`, `263.207` s at `0eb4df8`), the same card reads
`0.481143` pooled against the projection's `0.504390` (`-0.023246`, bar `+0.020`), board median
`-0.013631`, `34` of `120` boards improved, client median gains `+0.015382` on `fourtris`, `-0.078368` on
`fourwide` and `-0.026705` on `blueprint`, exact frame `-0.009963` and the attribution gap `-0.053270`:
still `refused`, on the same five bars, for a much smaller margin than recorded. Its control reads `0.534414` held out - above the shipped `0.455638` and the projection - so the
one-budget conclusion "the refit loses its clients, not its targets" is **inverted**: it is the
structural targets that lose here. The `0.687196`/`0.716810` imitation figures in the paragraph above are
likewise superseded, being computed on the same scrambled slice; the corrected imitation of the projection
is `0.940773`.

### EXP-140 - result

Status: **read; both claims are refused, and the pattern is neither of the two the card was written to
discriminate.** Receipt `runs/exp140-fit-ladder-r1-job.json` (`passed`, exit `0`, `892.954` s, clean at
`d0cfb50`); report `docs/exp140-fit-ladder.json`. The ladder, both claims' bars and the gate constants
were committed with this card before the run, and none moved.

**All five gates held exactly**: `0.455638` and `0.522488` on the untouched shipped path, EXP-138's
`0.504390` and `0.556205` on its projection, and the projection's board median `0.455229`, all at
`1e-12` (`1e-6` for the median). The arms differ only in the read-out and the number of fit boards.

| fit boards (per client / total) | imitation (constant population) | control imitation | held-out pooled | control pooled | board median | truth-frame pooled |
|---|---|---|---|---|---|---|
| `60` / `180` | `0.685569` | `0.716433` | `0.403824` | `0.295807` | `0.304741` | `0.497075` |
| `180` / `540` | `0.684346` | `0.711798` | `0.470887` | `0.295636` | `0.401550` | `0.519988` |
| `420` / `1,260` | `0.685966` | `0.709655` | `0.468747` | `0.295636` | `0.401550` | `0.520154` |

Comparison points from the same run: the projection reads `0.504390` pooled, median `0.455229`, exact
frame `0.556205`; the shipped head `0.455638`, median `0.398020`, exact frame `0.522488`.

**Claim 1 - "scaling the fit population lifts imitation of the projection" - is refused.** On the
constant `180`-board population the curve is `0.685569` -> `0.684346` -> `0.685966`: the first step is
`-0.001223` (not monotone), the total rise over a 7x ladder is `+0.000397` against a `0.020` floor, and
no client rises on its own (`+0.002102`, `+0.000774`, `-0.001685`). The full-population diagnostic
agrees (`0.687196` -> `0.688096` -> `0.692106`, `+0.004910`). A per-cell linear head's imitation of a
whole-column constraint is capped at about `0.685` by its **form**, not by its data: seven times the
boards move it by four ten-thousandths.

**Claim 2 - "scaling the fit population does not rescue cross-client transfer" - is refused too**, and
this is the outcome the card did not predict. Two of its five components fail: the held-out pooled F1
*clears the shipped baseline* at both larger rungs (`0.470887` and `0.468747` against `0.455638`), and
the top rung *beats the projection's median on two of three clients* (`fourtris` `0.532999` against
`0.448916`, `blueprint` `0.584074` against `0.565256`). Three components hold: every rung is at least
`0.020` below the projection pooled, the board median is `0.401550` against `0.455229` (`-0.053679`),
and the exact frame is `0.520154` against `0.556205` (`-0.036051`). So scaling *did* move transfer -
`+0.067063` pooled from the low rung - it simply did not carry it to the teacher: `0.035643` short
pooled, `0.053679` short at the board median, and `0.065472` short on `fourwide`.

- **Neither claim is softened, and neither result is a gain.** The refit's advantage over the shipped
  head is `+0.015249` at `540` boards and `+0.013109` at `1,260` - both below this programme's `0.020`
  floor, so "the refit beats the shipped read" is not a claimable statement either. The projection's
  `+0.048752` remains unbanked: the best refit is still `0.035643` pooled below the teacher it was
  fitted to imitate and `0.358247` below the `0.862637` ceiling.
- **What the ladder actually separates.** Imitation is flat while transfer rises, so the two are not
  the same quantity: the fraction of its achievable imitation that survives the client change goes
  `0.589` -> `0.688` -> `0.683` (`held-out pooled / imitation`). Extra boards do not teach the head the
  constraint - the representation bound is real and is stated affirmatively - they stabilise how much of
  the little it learned transfers, and that saturates by `540` boards.
- **The control corrects EXP-139's reading.** The truth-target refit is flat at every budget
  (`0.295807` -> `0.295636` -> `0.295636`), so more data does nothing for it at all: the transfer gain
  belongs to the *structural targets plus data*, not to the refit as such. EXP-139 read the failure at
  one budget as "the refit loses its clients, not its targets"; at `540` and `1,260` boards the targets
  are exactly what let the boards turn into transfer, and that reading is corrected in place.
- **Ceiling named, not saturated.** The fit corpus supports `1,000` boards per training client
  (`3,000` in total) before the held-out seed block; this ladder tops at `420` per client, `42%` of
  that, because the declared `2,400` s wall prices it. The saturation at `540` boards makes the
  remaining `58%` unpromising for *this* form, and that is a statement about the form, not a refusal to
  measure further.
- **Not changed.** No `src/` change, no flag, no threshold, no per-board adjustment, no surface rule at
  inference at any rung; the projection stays a comparison and a teacher, its prior still false on `71`
  of `120` boards; no frame ordering is claimed, and the `166` captures remain **no** for occupancy.
**Amended by EXP-141 (V-365/V-366), 2026-12-06 - corrected in place, not overwritten.** The refit arms above
were measured through the same two defects EXP-139 carried, so the ascent `0.403824` -> `0.470887` ->
`0.468747` and the flat control `0.295807` -> `0.295636` -> `0.295636` are not the fitted read-out's
numbers, and the "imitation capped at about `0.685`" reading - this card's central finding - was the
scrambled capture rather than the head's form. Re-run with the harness repaired and every bar untouched
(`runs/exp140-corrected-r2-job.json`, `passed`, exit `0`, `874.939` s at `0eb4df8`), the ladder reads
imitation `0.941045`/`0.939651`/`0.938870` (still not monotone, still `+0.020` short of a rise, so claim 1
is refused on the corrected curve too), held-out pooled F1 `0.481143`/`0.486124`/`0.484572` - above the
shipped `0.455638`, below the projection `0.504390`, so claim 2 is refused in the same direction - and the
control `0.534414`/`0.540030`/`0.534687`. That control is the corrected record's headline: a deployable
cell-truth refit at `540` boards reads `0.540030`, `+0.084392` over the shipped head and `+0.035640` over
the projection, which is a claimable gain that this card did not have. The exact-frame student reads
`0.546242`/`0.534769`/`0.529039`. The transfer-efficiency quantisation (`0.589` -> `0.688` -> `0.683`) is
replaced by `0.5113` -> `0.5173` -> `0.5161`, so the ladder still saturates at `540` boards.

**Amended by EXP-142, 2026-12-06.** The "best deployable refit in this record ... a *control*, not a claim"
line above is now a claim: EXP-142 ran the same arm against pre-registered bars and met the shipped-head
one (`0.540030` against a `0.475638` bar, board median `0.616516`, every client's median up by more than
`0.020`) while refusing the projection's on `fourwide` (`0.401248` against `0.424819`). Its gain reverses
at the exact frame, `0.470291` against `0.522488`. See `docs/exp142-truth-refit.json`.

## EXP-141 - does the column's context lift the 0.685 imitation cap, and does a lift move transfer?

Status: **pre-registered before its gated run**, 2026-12-06. Instrument `scripts/exp141_column_context.py`;
the view, both claims, every bar and the gate constants are written into it and committed with this card,
so the run applies them mechanically and nothing can move after a result is seen.

- Question: EXP-140 measured imitation flat at `0.685569`/`0.684346`/`0.685966` across a `7x` fit
  ladder and read the cap as the per-cell linear head's form. Does giving that same read-out its column's
  context lift the cap, and if it does, does the lift move cross-client transfer on the same `120`
  held-out boards?
- Mechanism: one thing changes - what the read-out may see per cell. The cell arm is EXP-140's own refit
  of the published `Linear(64, 1)`, unchanged and reproduced exactly (below). The column arm keeps those
  cell weights and adds a **learned per-column offset** `g . m(c) + g0`, where `m(c)` is the mean over
  the 20 rows of the cell's own column's `64` frozen features, taken from the same single forward pass on
  that board's own pixels at its own frame; `g` is fitted against the same teacher on the same boards by
  the same penalised Newton fit. **Why the offset is the whole class:** a linear read-out shares the
  column block's weights across every cell of a column, so a column feature can only enter as a
  per-column additive term - every head of this kind is "per-cell linear read plus a learned per-column
  offset", and a flattened column would enrich only the offset's function, not its kind. Holding the cell
  weights makes the arms differ *only* in the view; a joint refit that also lets them move is extra
  freedom of the same class and is **not** run here, so a refusal this card returns is a refusal of the
  offset given the cell-only fit.
- Deployability: `m(c)` is an average of the same board's frozen trunk features, computable at inference
  from one board's own pixels, and the offset is a fixed linear map. Nothing is derived from the
  projection, the exact constraint or any per-board adjustment - the question the card would have to ask
  about a non-deployable feature has no case here, and a refusal this run returns refuses a *deployable*
  view. Inference stays `logit > 0`, no threshold, no surface rule.
- Information: the only new information is the column's own average feature; truth and the teacher enter
  exactly as in EXP-139 and EXP-140.
- Generalization: fitted on the three training clients (`180` boards each, EXP-140's saturation rung),
  decided on the three held-out clients, nothing applied outside its fit population.
- Population: fit boards at seeds `600000+client_index*1000+index`, `index < 180`; imitation measured on
  the constant low-rung population (the first `60` boards per training client, so only the view changes);
  decision population the same `120` held-out boards at `700000+client_index*1000+index`, at the own
  frame and the exact frame.
- Admission: the shipped path must reproduce, with the shipped head untouched, `0.455638` pooled at the
  shipped frame, `0.522488` at the exact frame, and EXP-138's projection `0.504390`/`0.556205`, all at
  `1e-12`; and the cell arm must reproduce EXP-140's `0.684346` imitation, `0.470887` held-out and
  `0.295636` control at `1e-6`, proving the two views differ only in what the head can see and that the
  cell weights are that run's own. Any miss refuses the run before a claim is read.
- Kill: nine numeric bars in two separately reported claims (`0.020` and `0.020` for the cap; `0.475638`,
  `0.418020`, the three client thresholds `0.460476`/`0.369613`/`0.523012`, `0.542488` and `0.020` for
  transfer).
  **Claim 1 - the cap lifts - is met** only if, on the constant population, the column view's imitation
  of the teacher is at least `0.020` above the cell-only `0.684346` (`>= 0.704346`) **and** each training
  client's own imitation rises by at least `0.020`.
  **Claim 2 - the lift moves transfer - is met** only if the column view's held-out pooled F1 clears the
  shipped baseline by the same floor (`>= 0.475638`), its board median clears `0.418020` (the shipped
  median `0.398020` plus `0.020`), each held-out client's median clears the shipped client median plus
  `0.020` (`0.460476`/`0.369613`/`0.523012`, EXP-139's committed per-client medians), the exact-frame
  pooled F1 clears `0.542488`, **and** the column view is not more than `0.020` behind the cell-only view
  on held-out pooled F1, so a transfer that belongs to the refit cannot be credited to the view.
  Either claim missed is a **plain refusal** with its numbers reported; no bar is re-cut, and a lift that
  does not move transfer is stated as the representation answer rather than as a near-miss.
- Declared control, not a bar: the truth-target refit under both views, so target-loss and client-loss
  stay separated at this read-out.
- Refused by construction: no frame-ordering claim (EXP-136); the deterministic projection stays a
  comparison and a teacher, never a shipped rule and never a win; `0.862637` is not a route.
- Plumbed before the run: a tiny-budget smoke (`runs/_smoke141.py`, report written under `runs/`, bars
  untouched) caught two defects the gate arm would otherwise have found too late - a `128`-wide head
  cannot be installed into the published `64`-wide module, and a joint `[x, m(c)]` refit at the card's
  `1e-3` penalty fits an unstable optimum - which is why the read-out is evaluated on the captured
  features and the column view is the offset. Both fixes are in the committed instrument; no bar moved.
- Cost: `540` fit reads and `240` held-out reads, declared `2048` MiB, `2400` s, `1800` work items under
  `runs/exp141-column-context-r1-job.json`.
- Disk: one report under `2` MiB.

**Correction, EXP-141 (V-365/V-366), amended in place and not overwritten.** The first gated execution
(`runs/exp141-column-context-r1-job.json`, `passed`, `259.549` s at `448c8e3`) **failed its own admission
gate**: its cell-only arm could not reproduce EXP-140's `0.684346`/`0.470887`/`0.295636`. The cause was
in the shared harness, not in this card: the feature capture sliced a `20 x 10` board on a `13`-wide
stride, and the refit was installed with its standardised weights unchanged (now `0.481` and `0.996`
correlation against the head's own logits, and `tests/test_feature_capture.py` /
`tests/test_install_scaling.py` pin both). Under this card's own rule that execution is **void** and no
claim from it is read, although it printed `lifts` for claim 1. EXP-139 and EXP-140 were then re-run with
their bars untouched (`runs/exp139-corrected-r2-job.json`, `runs/exp140-corrected-r2-job.json`), and this
card's reference constants are corrected to that ladder's `540`-board rung - `0.939651` imitation,
`0.486124` held-out, `0.540030` control - which moves the imitation bar from `0.704346` to `0.959651`
and the cell-reproduction gate to those three numbers. The rules are the ones committed above; the
constant is stricter than the one it replaces, and the imported numbers are the corrected prior rather
than this card's own result.


### EXP-141 - result

Result (2026-12-06): **run, both claims refused.** `runs/exp141-column-context-r2-job.json` (`passed`, exit
`0`, `255.393` s, clean at `00d1b69`); report `docs/exp141-column-context.json`. All five gates held at
their committed tolerances - the untouched path reproduced `0.455638`, `0.522488`, EXP-138's projection
`0.504390`/`0.556205` at `1e-12`, and the cell view reproduced the corrected EXP-140 rung exactly
(`0.939651` imitation, `0.486124` held out, `0.540030` control at `1e-6`), so the two arms differ only in
what the head can see.

- **Claim 1 is refused.** On the constant low-rung population the column's context reads `0.939651` ->
  `0.953757`, a rise of `0.014107` against the `0.020` floor, and per client `+0.009807`/`+0.015374`/
  `+0.017139`: a learned per-column offset does add to the read-out - every client positive - but not
  materially at this programme's floor, so the pre-registered claim is not met.
- **Claim 2 is refused, and the offset is worse than the read-out it was added to.** Held-out pooled F1
  `0.439268` against a bar of `0.475638` and the shipped `0.455638`; board median `0.303030` against
  `0.418020`; client medians `0.426768`/`0.205601`/`0.503679` against `0.460476`/`0.369613`/`0.523012`
  (`fourtris`, `fourwide`, `blueprint`); the exact-frame bar is the one it clears (`0.603366` against
  `0.542488`) and the attribution bar it fails, at `-0.046856` against the cell-only view's `0.486124`.
  A view that lifts imitation by `0.014` and loses `0.047` of held-out F1 is refused on both counts.
- **The control separates the two losses at this read-out.** The column view's truth-target refit reads
  `0.497994` against the cell view's `0.540030`, so the offset costs the *client* transfer and not the
  *targets* - the reverse of the pattern EXP-139 recorded with the defective arms.
- **What this closes and leaves.** The surface family is not reachable by adding the column's mean to this
  read-out: the offset is the whole linear class's column form, and it does not travel. The best
  deployable refit in this record is still the cell-only truth-target fit at `0.540030`, which is a
  *control*, not a claim about the surface projection, and the projection's `0.504390` is still not banked
  by a learned read-out against it. Nothing was added at inference: no threshold, no surface rule, no
  per-board adjustment; the prior stays false on `71` of `120` boards and `0.862637` untouched.
- **Open question:** the offset is one basis for the column's function. Whether a *nonlinear* per-column
  offset - the same deployable information, a richer column function - lifts imitation beyond `0.014` and
  whether any such lift survives the client change is untested; so is the joint refit that lets the cell
  weights move with the offset, which this card declared out of scope for stability.
## EXP-142 - is the truth-target refit a shipping candidate, or was `0.540030` a ladder artefact?

Status: **pre-registered before its gated run**, 2026-12-06. Instrument `scripts/exp142_truth_refit.py`;
the arm, both claims, every bar and the gate constants are written into it and committed with this card,
so the run applies them mechanically and nothing can move after a result is seen.

- Question: the corrected record's best deployable read is a *control* - a cell-only refit of the
  checkpoint's own `Linear(64, 1)` occupancy head against corpus truth, `0.540030` pooled on the `120`
  held-out boards, `+0.084392` over the shipped `0.455638` and `+0.035640` over EXP-138's projection
  `0.504390`. It has never faced a bar written before its measurement. Does it hold up as a shipping
  candidate?
- Mechanism: none is added. One thing changes against EXP-141's corrected run - the truth-target arm
  becomes **claim-bearing** instead of a bystander control. Same frozen checkpoint, same cell view
  (`x(r, c)`, the published head's `64`-dim input at that cell, from one forward pass on that board's own
  pixels at its own frame), same `540` fit boards (`180` per training client, EXP-140's saturation rung),
  same penalised Newton fit on the standardised design, same un-standardising install (V-365), same plain
  `logit > 0`. No column offset is run: EXP-141 refused it and that stays the record.
- Information: the targets are the corpus truth of the three training clients, which is generator
  supervision and not a human label; nothing is derived from the projection, the exact constraint or any
  per-board adjustment. The structural refit (targets = the projection's decisions) runs in the same pass
  so target-loss and head-imitation stay separated.
- Generalization: fitted on the three training clients, decided on the three held-out clients at seeds
  `700000+client_index*1000+index`; nothing is applied outside its fit population.
- Population: fit boards at `600000+client_index*1000+index`, `index < 180`; the decision population is
  the same `120` boards every prior card used, at the own frame and the exact frame.
- Admission: the untouched shipped path must reproduce `0.455638` pooled at the shipped frame, `0.522488`
  at the exact frame, and EXP-138's projection `0.504390`/`0.556205`, all at `1e-12`; the truth refit must
  reproduce the corrected `0.540030` and the structural refit the corrected `0.486124`, each at `1e-6`. A
  miss is a **void run**, not a finding. The fit's own standardisation and the install are the ones
  `tests/test_install_scaling.py` and `tests/test_feature_capture.py` pin.
- Kill: two claims, judged separately and never averaged, each with three components (`0.020` is this
  programme's claim floor, and both baselines are prior record).
  **Claim 1 - the refit beats the shipped head - is met** only if held-out pooled F1 is `>= 0.475638`
  (`0.455638 + 0.020`), its board median is `>= 0.418020` (`0.398020 + 0.020`), and every client's median
  clears its shipped median by `0.020` (`0.460476`/`0.369613`/`0.523012` for `fourtris`/`fourwide`/
  `blueprint`).
  **Claim 2 - the refit beats the deterministic projection - is met** only if held-out pooled F1 is
  `>= 0.524390` (`0.504390 + 0.020`), its board median is `>= 0.475229` (`0.455229 + 0.020`), and every
  client's median clears the projection's by `0.020` (`0.468916`/`0.424819`/`0.585256`).
  Either claim missed is a **plain refusal** with its numbers reported; no bar is re-cut, no component is
  dropped, and the two margins are never pooled into one average.
- Frames: both are reported, with per-client and per-board medians, and the sign and rough magnitude of
  the own-versus-exact difference is stated. The exact frame is **not** a bar here, because both claims as
  written are about held-out pooled F1 at the shipped frame - a frame regression is a limitation on the
  result, not a quiet extra kill.
- Refused by construction: no frame ordering (EXP-136); the projection stays a comparison and a teacher,
  never a shipped rule and never a win; `0.862637` is not a route; no threshold, no surface rule, no
  per-board adjustment at inference; nothing undeployable is credited - if a form only wins with a non-
  deployable input, that is the finding and a refusal.
- Cheapest instrument: one hook on the published head module, `540` fit reads and `240` decision reads,
  no install into the module on the decision path (the fitted map is evaluated on the captured features,
  which `test_feature_capture` proves is the same forward pass).
- Cost: about `780` read passes; declared `2048` MiB, `2400` s, `900` work items under
  `runs/exp142-truth-refit-r1-job.json`.
- Disk: one report under `2` MiB.


### EXP-142 - result

Result (2026-12-06): **run, claim 1 met and claim 2 refused.** `runs/exp142-truth-refit-r1-job.json`
(`passed`, exit `0`, `258.064` s, clean at `69a1e56`); report `docs/exp142-truth-refit.json`. All six gates
held: the untouched path reproduced `0.455638`, `0.522488`, EXP-138's projection `0.504390`/`0.556205` at
`1e-12`, and both refits reproduced their prior figures at `1e-6` (`0.540030` truth, `0.486124`
structural), so the arms are the corrected instrument and nothing was re-fitted into a friendlier form.

- **Claim 1 is met: the truth-target refit beats the shipped head by more than the floor.** Held-out
  pooled F1 `0.540030` against the `0.475638` bar (`+0.084392` over the shipped `0.455638`); board median
  `0.616516` against `0.418020` (`+0.218496`); every client's median clears its shipped median by more than
  `0.020` - `fourtris` `0.708277` against `0.440476` (`+0.267801`), `fourwide` `0.401248` against
  `0.349613` (`+0.051635`), `blueprint` `0.687293` against `0.503012` (`+0.184281`). This is the first
  deployable read in this record to clear the programme's `0.020` floor against the shipped head, and it is
  the shipped head refitted - same `Linear(64, 1)`, same features, plain `logit > 0`, targets the training
  clients' corpus truth.
- **Claim 2 is refused: it does not clear the projection on every client.** Pooled `0.540030` clears the
  `0.524390` bar (`+0.035640` over `0.504390`) and the board median `0.616516` clears `0.475229`, but
  `fourwide`'s median reads `0.401248` against a bar of `0.424819` - `0.003571` *below* the projection's
  own `0.404819`, where the bar asks for `0.020` above it. Two of three components clear, the claim needs
  all three, and it is refused; the projection stays a teacher and `0.862637` untouched.
- **The frames separate the two arms, and the separation is reported, not barred.** At the exact frame the
  truth refit reads `0.470291` against the shipped `0.522488` and the projection `0.556205` - the sign of
  its gain reverses, `-0.052197` - while the structural refit reads `0.534769` there and `0.486124` at the
  shipped frame. The two arms therefore trade places across frames: whatever the truth refit learns is
  frame-specific, and whatever the structural refit learns is not. No frame ordering is claimed (EXP-136);
  both frames' per-client medians are in the report, and the reversal is a stated limitation on claim 1
  rather than a quiet extra kill.
- **Separation of target-loss and imitation, at this read-out.** Structural `0.486124` against truth
  `0.540030` pooled: fitting the *answer* is worth `+0.053906` over fitting the projection's decisions, and
  at the exact frame the order is reversed (`0.534769` against `0.470291`). Neither arm's gain is
  attributable to a form that cannot ship: both are the published head, one linear map on one board's own
  pixels.
- **What this does not yet license.** Under the repository's standing rule a direction-changing claim needs
  a three-seed paired block; this is one deterministic block of `120` boards over three clients, so the
  card's claim is met while the *programme-level* adoption of the truth refit is not yet banked.
- **Next:** the three-seed paired block that would bank it, with the cross-frame reversal and the
  `fourwide` shortfall named as the two things it must answer.
**Amended by EXP-143, 2026-12-06 - confirmed, not overturned.** The three-draw block above this line's
subject settles both facts this card left open and leaves the claim standing. Claim 1 is **confirmed**: in
all three paired fit draws the refit clears the shipped head on pooled F1 (`0.540030`/`0.534399`/`0.532207`
against `0.475638`), the board median (`0.616516`/`0.604826`/`0.614144` against `0.418020`) and every
client's median, with a seed spread of `0.007824` against an effect of `+0.076569`..`+0.084392`. The
"stated limitation" on the exact frame is upgraded to a measured fact: the refit loses
`0.052197`/`0.066722`/`0.066712` to the shipped head there in the three draws, so it is not a one-block
accident. Claim 2's refusal is also stable - `fourwide` reads `0.401248`/`0.404830`/`0.390751` against a
`0.424819` bar in the three draws. Report `docs/exp143-seed-block.json`.

## EXP-143 - does the truth refit's gain survive three paired fit draws, at both frames?

Status: **pre-registered before its gated run**, 2026-12-06. Instrument `scripts/exp143_seed_block.py`; the
seed definition, the aggregation rule, both frames, all three claims and every bar are written into it and
committed with this card, so the run applies them mechanically and nothing can move after a result is seen.

- Question: EXP-142 measured one deterministic block in which the truth-target refit cleared the shipped
  head on pooled F1 (`0.540030` against `0.455638`), the board median and every client's median, but its
  gain reversed at the exact frame (`0.470291` against the shipped `0.522488`) and `fourwide` missed the
  projection's median bar by `0.003571` (`0.401248` against `0.424819`). Does the shipped-frame gain
  survive a three-seed paired block, and is the `fourwide` miss a stable fact rather than a one-block
  accident?
- Mechanism: none is added. One thing changes against EXP-142 - the block varies **three paired fit draws**
  and reports both frames. The instrument is otherwise byte-identical: the published `Linear(64, 1)`
  occupancy head, cell view only (`x(r, c)` from the same frozen forward pass on a board's own pixels),
  standardised fit with the V-365 un-standardising install, plain `logit > 0`, no threshold, no per-board
  adjustment, no column offset, `540` fit boards. The truth refit and the structural refit are both carried,
  so target-loss and head-imitation stay separated.
- **Seed definition (what varies, and what does not):** the seed varies the **fit-data draw only** -
  training boards at seeds `600000 + 20000*s + client_index*1000 + index` for `s` in `{0, 1, 2}`,
  `index < 180`, i.e. three disjoint `540`-board draws from the training clients. `s = 0` is EXP-142's own
  block. The fitter is deterministic (penalised Newton from zero on a standardised design, no random
  initialisation, fixed iteration cap and tolerance), so the seed does not vary an initialisation or an
  ordering. **The `120` held-out boards are identical in every seed** (`700000 + client_index*1000 +
  index`), which is what makes this a paired block.
- Information: targets are the corpus truth of the three training clients; nothing is derived from the
  projection, the exact constraint or any per-board adjustment, and inference is one linear map on one
  board's own pixels.
- Population: fitted on the three training clients, decided on the three held-out clients; nothing is
  applied outside its fit population.
- **Aggregation rule:** a claim is met only if **all three seeds** clear **every** component (pooled F1, the
  board median and each client's median) at **every** frame the claim names. The worst seed decides. No
  mean is taken across seeds or across frames, and one component short anywhere is a refusal of that claim.
- Admission: the untouched shipped path must reproduce `0.455638` pooled at the shipped frame
  and `0.522488` at the exact frame, and EXP-138's projection `0.504390`/`0.556205`, all at `1e-12` on the
  same `120` boards; seed `0` must additionally reproduce EXP-142's truth refit `0.540030` and structural
  refit `0.486124` at `1e-6`. A miss is a **void run**, not a finding - and because the held-out boards do
  not depend on the seed, no legitimate seed can fail the base or projection gate; a failure there is a
  card defect to repair before running, never a bar to relax.
- Kill: three claims, judged separately, each `0.020` above a committed prior figure, all thresholds from
  the record and none from this run.
  **(a) Shipped frame, against the shipped head** - met only if every seed is `>= 0.475638` pooled, `>=
  0.418020` at the board median and `>=` each shipped client median plus `0.020` (`0.460476`/`0.369613`/
  `0.523012`). **This claim is what EXP-142's claim 1 rests on: one seed missing one component refuses (a)
  and overturns it.**
  **(b) Exact frame, against the shipped head** - met only if every seed is `>= 0.542488` pooled
  (`0.522488 + 0.020`), `>= 0.597352` at the board median (the committed exact-frame median `0.577352` plus
  `0.020`) and `>=` each shipped exact-frame client median plus `0.020` (`0.696475`/`0.081072`/`0.690913`).
  **(c) Both frames, against the deterministic projection** - met only if every seed clears the projection
  at the shipped frame (`>= 0.524390` pooled, `>= 0.475229` board median, every client `>=`
  `0.468916`/`0.424819`/`0.585256`) **and** at the exact frame (`>= 0.576205` pooled, `>= 0.625153` board
  median, every client `>=` `0.703709`/`0.158119`/`0.691282`). This is where `fourwide` failed.
- Reporting: per seed and pooled, the board median, every client's median, both frames, and the paired
  seed-to-seed spread of the pooled figures, so a reader can see whether the effect or the spread is wider.
  No frame is chosen after the fact and no bar is averaged with another.
- Refused by construction: no frame ordering (EXP-136); the projection stays a comparison and a teacher,
  never a shipped rule and never a win; `0.862637` is not a route; nothing undeployable is credited.
- Cheapest instrument: one hook on the published head module; `3 x 540` fit reads and `3 x 240` decision
  reads, with the `120` held-out images rendered once and read per seed.
- Cost: about `2,340` read passes; declared `2048` MiB, `2400` s, `2,700` work items under
  `runs/exp143-seed-block-r1-job.json`.
- Disk: one report under `2` MiB.
- **Label correction (V-367):** `Population:` and `Admission:`
  replaced the `Generalization:` and `Admission (per seed):` labels after the suite's card contract caught
  them; no criterion, threshold or arm changed, and this came after the run's receipt, so it is recorded
  here rather than folded into the pre-registration.


### EXP-143 - result

Result (2026-12-06): **run, (a) met across all three draws, (b) and (c) refused in all three.**
`runs/exp143-seed-block-r1-job.json` (`passed`, exit `0`, `752.650` s, clean at `31025c6`); report
`docs/exp143-seed-block.json`. Every gate held in every seed - the untouched path reproduced `0.455638` and
`0.522488`, EXP-138's projection `0.504390`/`0.556205` at `1e-12`, and seed `0` reproduced EXP-142's truth
refit `0.540030` and structural refit `0.486124` at `1e-6` - so the three draws are the same instrument and
the block is paired on the same `120` boards.

- **(a) The shipped-frame gain survives: met on all three draws.** Pooled `0.540030` / `0.534399` /
  `0.532207` against a `0.475638` bar; board medians `0.616516` / `0.604826` / `0.614144` against
  `0.418020`; every client's median clears the bar the card set (its shipped median plus `0.020`) in every
  draw - `fourtris` `0.708277`/`0.702022`/`0.701795` against `0.460476` (shipped `0.440476`), `fourwide`
  `0.401248`/`0.404830`/`0.390751` against `0.369613` (shipped `0.349613`), `blueprint`
  `0.687293`/`0.692121`/`0.691608` against `0.523012` (shipped `0.503012`). The seed-to-seed spread of the pooled figure is `0.007824` against an effect of
  `+0.076569`..`+0.084392` over the shipped head, so the effect is roughly ten times the noise. EXP-142's
  claim 1 stands, and the truth-target refit is the record's first banked deployable gain over the shipped
  read.
- **(b) The exact-frame gain does not survive: refused in all three draws.** Pooled `0.470291` /
  `0.455766` / `0.455776` against a `0.542488` bar; board medians `0.537815` / `0.533333` / `0.534637`
  against `0.597352`; client medians short too (`fourwide` `0.223801`/`0.143945`/`0.159397` against
  `0.081072` is the one that clears, the rest do not). The refit reads *below* the shipped head at the
  exact frame by `0.052197`/`0.066722`/`0.066712`: the reversal EXP-142 saw in one block is a stable fact
  of the arm, not a draw.
- **(c) The projection is not beaten at both frames: refused in all three.** At the shipped frame pooled
  (`0.540030`/`0.534399`/`0.532207` against `0.524390`) and the board median clear, but `fourwide`'s
  median is `0.401248`/`0.404830`/`0.390751` against a `0.424819` bar - `0.003571`/`0.000011`/`0.014068`
  short in the three draws, so the miss is stable and, in one draw, is a hair under the projection's own
  `0.404819`. At the exact frame nothing clears (`0.456`-class pooled against `0.576205`). The projection
  stays a teacher and `0.504390` stays unbanked by this read-out.
- **Which form holds both frames: none tested does.** The truth refit wins the shipped frame
  (`0.540`-class) and loses the exact one (`0.456`-class); the structural refit does the reverse in kind -
  `0.486124`/`0.489243`/`0.486919` shipped and `0.534769`/`0.528317`/`0.524052` exact, above the shipped
  head at the exact frame by `0.012281`/`0.005829`/`0.001564` and below the `0.020` floor there. The frame
  disagreement is now a measured, three-draw fact rather than a limitation note, and no frame ordering is
  claimed (EXP-136).
- **What is banked and what is not.** Banked: a cell-only refit of the published head against training-
  population truth clears the shipped head's `0.020` bar at the shipped frame on pooled F1, the board median
  and every client's median, in all three paired draws, with the effect about ten times the seed spread.
  Not banked: any exact-frame advantage, any margin over the deterministic projection, and any claim that
  the arm is frame-robust.
- **Next:** the two facts this block leaves are the frame split and `fourwide`. The informative question is
  whether a single deployable read-out can hold the shipped-frame gain *and* not lose the exact frame -
  which needs a card that names the frame it ships at and a mechanism for the loss, not another draw.
