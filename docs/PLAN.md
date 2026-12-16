# Plan: what the programme is doing, and what decides each step

Status: **binding, 2026-11-19.** This is the work plan. It governs *sequencing* - which question is
worked next, what decides it and what would stop it. [DIRECTION.md](DIRECTION.md) governs
direction, [CORE_GOALS.md](CORE_GOALS.md) states the gates, and [COMPUTE.md](COMPUTE.md) states the
hard limits and what each kind of change costs; this page does not restate any of them.

Where this page and an older "current priority" sentence disagree about what is being worked, this
page is current. Where it disagreed about *direction*, DIRECTION would win - none of the steps
below changes the direction. A step is finished when its exit condition is measured; a claim that a
step is done without that measurement is not a plan, it is a wish.

**Owner direction (2026-12-16): the top priority is accuracy on real screenshots.**
Real screenshots are almost always clean, perfect-quality images with no rotation.
Clean, unrotated accuracy comes first, and core accuracy covers the locked board
(including floating cells and garbage), the queue, the hold, the active piece and
the ghost. Real screenshots may be used for testing, and an agent that can view an
image may read the expected output directly from the screenshot. Addendum one
hundred and fifty-four of [DIRECTION.md](DIRECTION.md) states the amendment.

## 1. The question the programme is settling

**Can a learned reader recover exact image-supported state on held-out generator clients at the
release gate, and if not, what measured bound stops it?**

That splits in two, and the split matters because the halves fail differently:

| Sub-question | A failure looks like | What decides it |
|---|---|---|
| **Information** - do the pixels determine the state on readable boards? | A bound above the usability bar; no reader can reach it | The registration information ceiling, measured below |
| **Generalization** - can a model learn it across clients it has never seen? | Fit passes, held-out client fails | A pre-registered reader trial on a corpus that is big enough to carry the claim |

## 2. The steps

Each step is one question. Do not start a step's spend before its predecessor's exit number exists.

| Step | Question | Exit condition | Where the work goes |
|---|---|---|---|
| **0. Measuring stick** | Can any claim-bearing number be reproduced and bounded? | Every claim-bearing receipt names its head and its device/thread basis; the deciding measurements exist | Mostly complete: the policy and gate audit (V-221, V-222) plus the ceiling below |
| **1. Data** | Is the corpus big and varied enough to carry a generalization claim? | `corpus_audit` reports `corpus-valid` on a scale-up with continuous appearance axes and a board/archetype/resolution holdout | Step 1 partial goals 1a-1c |
| **2. Reader trial** | Can one fair, pre-registered reader learn it? | The gate triad reported on the training mix and the held-out client split, plus a coverage/abstention curve | **The read-side half is measured and it is a null on appearance:** EXP-019 to EXP-026 are `not-learned`/`no-transfer`, and EXP-029 shows the deficit is the lattice (`0.656766` -> `0.898894` when the target lattice is granted). Exit is now Step 2b |
| **2b. Canonicalizer** | Can any mechanism recover the lattice to the deterministic instrument's `0.329` mean or better on held-out clients? | EXP-029 fixes the payoff: the same weights at a granted lattice read `0.898894`, all three clients above `0.70`. | **Confirmed 2026-11-21 (EXP-031):** the stage's `+0.190937` survived a wrong-convention control that read `0.521607` at `9.404520` cells, with the `0.051191` residual to the oracle as its target. **Unlanded 2026-11-21 (EXP-032/033/034):** three students return `student-fails`, because the teacher is `2.612290` cells wrong on the training mix and up to `10.921` on a single client (V-249, now enforced by `teacher_mix_verdict`). **Structured decoding measured and null (EXP-035):** the stage stays the standing read at `0.847703` and `0` exact boards appear in every arm, so the residual is per-cell label error; the coverage product is then measured and null too (EXP-036, shortfall `0.02`, best eligible F1 `0.847703`), so the standing read is unchanged and the next hypothesis was a mix-validated per-client basis correction, which EXP-037 then refused on the decomposition (`0.386758` between-client share, `61.3%` within-client). EXP-038 applied the per-board refinement the measurement pointed at - a ridge fitted on the training mix, scored on the same held-out protocol - and it is refused too (margin `0.362814`, predicted `3.993308` cells against a `1.685133` measured mean); no cross-board function of basis, scale or client features may be proposed again, EXP-039 then refused the per-board self-consistency selection (`81` candidates, `0.847703 ->
  0.663732`, margin `0.203971`) by moving reachable boards about four times their `0.492981`-cell mean
  offset, so **the lattice line is closed on measurement** and the next card addresses the reader's
  occupancy head with the `0.063`-cell read as its floor. **Measured and saturated (EXP-040):** the
  existing one-head readout admits at most `0.862637` F1 even with a label-chosen threshold (`0.05`
  per-cell error, margin `0.005066` under `0.867703`); `109` occupied cells still rank below `41` empty
  ones, so the next object is a rebuilt head with `component_capacity > 0` at the measured `1,024`-step /
  `2,254.717` s price, and it must beat `0.862637`, not `0.847703`. **Measured and refused
  (EXP-041):** the capacity arm read `0.639409` at `0.211667` per-cell error (`-0.223228`), its
  label-chosen bound `0.744388` also under the bar, so the lever is refused in its own space;
  `component_capacity` is not a wider occupancy head (V-082) and cannot train on `v4m` at the
  published capture size (V-261), so the next object is a v4-native capture path plus a declared
  trunk-width lever, not another capacity arm. **The path exists and the lever is refused in its own
  space (EXP-042):** `--native-capture` at `512` let a `256`-step `v4m` fit train and score entirely
  in v4; it read `0.663170` (`0.192667` per-cell error, bound `0.808950`, `-0.199467`) with all five
  gates green, so the v3-to-v4b confound was worth `+0.023761` and the binding term is the head and
  the schedule. The next object is a declared trunk-width lever |
| **3. Real honesty** | What does it do on the captures it was never trained on? | Unsupervised adaptation measured by reconstruction/cycle consistency; plausibility review at its declared bar | Step 3 partial goals 3a-3b |
| **4. Answer** | What is the release verdict? | The gate reported as written, or the coverage/abstention product plus the measured wall | Step 4a-4b |

### 2.1 What each step's partial goals are

- **0a** registration information ceiling - **done**, see section 3.
- **0b** a replicate block: three independent draws with intervals, so no published registration
  number is a single draw again - **done**: [REGISTRATION_REPLICATE.md](REGISTRATION_REPLICATE.md)
  rereads the committed per-case bytes of both published corner-error numbers, refuses to report
  unless each reproduces within `1e-6` cells, and reports three independent `32`-case draws with
  seeded case-bootstrap intervals and per-draw client composition. A `32`-case decision moves
  EXP-001's `3.032` by up to `0.60` cells, while both full-population intervals and every draw's
  lower bound stay above the `0.25`-cell bar: the number is draw-sensitive, the failing verdict is
  not. [DECIDING_DRAW_REPLICATE.md](DECIDING_DRAW_REPLICATE.md) adds the M-series half: all `24`
  published means and p95s of `EXP-005`-`EXP-013` are reproduced from committed per-case arrays on
  the same `32`-of-`301` stride draw and given three board-resampled draws and intervals, and `3`
  of them cross their own bar. The `32`-of-`301` *selection* is still one deterministic draw: the
  other `269` cases carry no committed measurement, so that replicate is a predeclared widening of
  the deciding population (about `19` minutes of bounded CPU) and is named as the remaining limit,
  not implied away.
- **0c** receipts that name their own head - **done**: the ceiling receipt carries its `tree.head`,
  the runner now writes `git_head` and `git_dirty` into every job receipt, and a state-document gate
  citation is refused unless the receipt it names agrees with it.
- **1a** the held-out-client design - **declared and enumerated** in
  [HOLDOUT_DESIGN.md](HOLDOUT_DESIGN.md): board and archetype holdouts are held and pinned by
  `tests/test_holdout_design.py`, while the resolution axis is declared and **unheld** on the
  committed pool (training spans `10`-`32` px), so 1b must supply an admitted client outside that
  band before a resolution-transfer claim exists. The policy is opt-in (`holdout-v1`); the v3
  default is unchanged, so no existing receipt moves.
- **1b** corpus v4: continuous photometric axes, at least `20,000` training cases and `20`
  appearance families, still procedural, still `corpus-valid`. The screenshot-first **small
  baseline** is implemented and gated separately in [CORPUS_V4_DESIGN.md](CORPUS_V4_DESIGN.md):
  `20` clients, `10` UI families, a fixed `500`-case evaluation slice, a green `1,728`-case
  audit, and a renderer-derived per-dimension effect report. It is the measuring stick, not the
  `20,000`-case training scale-up; that scale-up remains deferred and is not claimed by the
  baseline gate.
- **1b (admitted population)** - the scale-up itself, declared additively as `space="v4b"` in
  [CORPUS_V4_DESIGN.md](CORPUS_V4_DESIGN.md) section 11: `20,736` training cases, `20`
  training-drawable configurations, the declared continuous appearance axes, and a resolution
  holdout that is held (`4 of 4` development bands wholly outside training's `11.82`-`23.15` px).
  `scripts/v4_declaration.py` reads the arithmetic
  (`docs/corpus-v4b-declaration.json`); EXP-015 in
  [EXPERIMENT_CARDS.md](EXPERIMENT_CARDS.md) is the bounded gate, and its exit is Step 1's exit
  number. **1b's exit is measured (2026-11-20): `pass`** - the gate returned `corpus-valid` with
  `0` defects at clean head `6acd763` (`runs/corpus-v4b-audit-r3-job.json`, `561.562` s, `1,728`
  cases), the baseline control returned `corpus-valid` with `0` defects at the same commit, and the
  resolution axis measures `held`. Nothing is trained on it yet; Step 2 is the next admitted run.
  **1b's fit-population half is measured and closed (2026-12-09):** EXP-156 scaled the banked truth refit's
  fit population six-fold on a nested ladder (`540`/`1,620`/`3,240` boards, the record's `0.540030`
  reproduced first) and the curve reads `0.532202`/`0.532285`/`0.529895` - flat, then down - so
  `scale_up_compounds` is refused on every component and the axis joins EXP-116's decoder ladder as a wall
  on two mechanisms (DIRECTION addendum eighty-three). The remaining 1b object is the `v4b` corpus itself:
  its `20,736` cases and `20` configurations are a different *kind* of population, not a bigger one.
  **1b's corpus-kind half is measured and closed too (2026-12-09):** EXP-157 fitted the same head on `6,912`
  of those cases (`2,304` training groups at all `3` views, nested `540`/`2,160`/`6,912`) and read
  `0.547452`/`0.558326`/`0.564779` against the record's `0.540030` - monotone and above it, and still
  `-0.025251` short of the card's `0.050` bar, with `fourwide` `+0.166060` and the other two clients
  `-0.049321`/`-0.028379`. The determination is `statistical-artifact` on the run's own `MDE 0.059250`, so
  the corpus kind reallocates the read and does not, on this population, claim it (DIRECTION addendum
  eighty-four). Step 1b has no unmeasured lever left; the next card is the mixture of the two populations.
  **1b's mixture is measured too (2026-12-09):** EXP-158 fitted one head on `540` same-kind boards plus
  `0`/`2,160`/`6,912` corpus cases (`540`/`2,700`/`7,452` fitted boards), decided on a widened `240`-board
  population that resolves `0.041909`, and read `0.573464`/`0.573090` against the reproduced same-kind refit's
  `0.535136` there. `fourwide` gains `+0.213002` and clears its bar, `fourtris` and `blueprint` fall `0.053662`
  and `0.049198` and miss their `0.020` holds, so `union_holds_both` and `union_is_orderly` are both refused; the
  pooled `+0.037955` sits inside the arm's own `0.039942`, and the two largest client moves are separable while
  `blueprint`'s is not (DIRECTION addendum eighty-five). The corpus is `92.8%` of the design, which names the
  next card: a declared weight on the same-kind cells, at a bar above `0.039942`.
  **1b's weighting is measured and refused (2026-12-09):** EXP-159 moved only the balance - one head, the same
  `1,490,400` cells, weight `w in {4, 16, 64}` on the same-kind block with `w = 1` as a bit-identical control -
  on a `360`-board population that resolves `0.032613`. The trade walks exactly as priced (`fourtris`
  `0.653125` -> `0.700769`, `blueprint` `0.647854` -> `0.697051`, `fourwide` `0.543293` -> `0.358082`), but the
  best rung reads pooled `0.578066` against a `0.583645` bar, `blueprint` misses its hold by `0.000760`, no rung
  meets all four components, and no pooled rung's paired mean clears the arm's `0.026196` except `w = 64`'s
  `-0.027046` (DIRECTION addendum eighty-six). The bar, not the lever, is binding: the next card **re-prices it**
  on a `720`-board population at `w = 16`, where the same spread resolves `~0.019`, and names EXP-159's `0.050`.
  **1b's re-priced bar is measured too (2026-12-09):** EXP-160 doubled the deciding population to `720` boards
  (`0.023062` at EXP-159's spread) and re-priced the pooled bar to `+0.030`, naming the `0.050` it replaces. All
  six gates held, and the pooled component clears at every rung: `0.581149` (`+0.044777`, `w=8`), `0.579549`
  (`w=16`), `0.576536` (`w=32`) against the same-kind refit's `0.536372`. The compound is still refused, by one
  client at each rung (`blueprint` by `0.008985` at `w=8`; `blueprint` and `fourwide` at `w=16`; `fourwide` by
  `0.022589` at `w=32`), and the curve is monotone downward. The board unit shows why: paired means are
  `+0.011702`/`-0.002977`/`-0.014783`/`-0.023833` against a `0.020734` resolution, so the pooled gain is carried by
  the largest boards, not the average one (DIRECTION addendum eighty-seven). The undecidable part is now the client
  unit: the next card widens to `1,440` boards at `w = 8` and prices each client bar above its `~0.038`.
- **1c** the corpus gate run as routine work rather than a milestone surprise - **routine and
  self-checking**: every gate run writes `docs/corpus-drift-pin.json`, and
  `tests/test_corpus_drift.py` recomputes its three parts on every checkout - the digests of the
  generation and audit sources, the committed artifact's bytes, and a `72`-case probe of real
  pixels and labels (`8` s). A stale audit therefore fails the suite naming the file that moved
  and the command that re-issues it. The full `864`-case gate stays the milestone receipt; making
  it a per-commit toll would contradict [COMPUTE.md](COMPUTE.md) section 4.
- **2a** predict-then-refine architecture: four-corner parameterization, L1 on coordinates, a few
  trained refinement steps, replacing the per-image optimizer as the primary path.
- **2b** the gate triad - F1 at the declared `0.0` crossing, the best swept value and the
  label-free per-board figure - on both populations at once. **Pre-registered 2026-11-20 as
  EXP-018** ([EXPERIMENT_CARDS.md](EXPERIMENT_CARDS.md)), with 2c's curve in the same card and one
  arm, one control and no selection; no EXP-018 receipt exists yet, so Step 2's exit is still
  unmeasured and nothing downstream of it is admitted.
- **2c** a coverage/abstention curve, so "wrong" and "not determined" stay separate.
- **3a** unsupervised adaptation on the unlabelled captures, measured by reconstruction and cycle
  consistency only.
- **3b** the plausibility review at its declared sample and bar.
- **4a/4b** the release measurement, or the coverage product and the measured wall.

Steps 1 and 2 are **not** blocked on the owner: their partial goals are ordinary work under the
existing cards and gates. The owner decisions - corpus-v4 admission, the `0 -> 2.5`-cell pricing
curve and the three-seed GPU re-baseline - are approved, with D2/D3 explicitly non-blocking, and
are collected with their asks, consequences and pre-registered cards in
[OWNER_DECISIONS.md](OWNER_DECISIONS.md); this page states the sequencing, that page states the
decision. The forward compute decision is recorded there and in the v4 effect report: corpus
generation is CPU-only and GPU-independent, CUDA is the training-throughput device, and EXP-017
is optional basis evidence. The ceiling below prices the first half of the second question and is
why the plan can say what it says.

**Current step, after the repricing and the certified read.** Step 2 is closed on appearance and the
structural read-out route is closed (EXP-077); the one admissible next card is the per-column
stack-profile *target*, priced at one fit, its gate and one declared catalogue allowance - not at a
`60`-artifact re-issue, which the executable contract never required
([REISSUE_REPRICING.md](REISSUE_REPRICING.md)). **Measured 2026-11-27:** the certified instrument read
was re-executed at `694cd7a` - `0` errors over `2,986` cells, `28` of `28` exact boards at the granted
frame, and `2` errors / `27` exact at a label-free recovered frame, which is the frame boundary in
executable form ([EXP080_CERTIFIED_INSTRUMENT_READ.md](EXP080_CERTIFIED_INSTRUMENT_READ.md)). The
synthetic line therefore closes on a receipt, and the next information-bearing step is the owner's
capture decision.

**Measured 2026-11-27, and the step moves (EXP-083):** the pixel channel is not the wall. A per-cell
read of the raster at the granted frame reads `301` of `446` held-out census boards exactly (`67.5%`)
at `0.3845%` per-cell error and `10` of `15` on the deciding boards, against a record whose best image
read was `0` exact boards; the committed thirty statistics read `0.0249` and `34` of `446` on the same
split. Two corrections follow from the same pass. First, `0.54%` was a **read-out** limit rather than
an information ceiling, and exactness is not a `(1-e)^200` tail (`67.5%` measured against `46.3%`
predicted). Second, and decisively, the commit's own statistic was never the problem: EXP-086 held the
thirty statistics fixed and changed only the estimator (`5.6x` less per-cell error, `34` -> `312` of `446`
exact), and EXP-087 added width (`334`); EXP-088's ladder ended at width `1024`, where three declared seeds
(EXP-089) read **`356`-`380` of `446` exact (`79.8%`-`85.2%`, mean `371`) at `0.1984%`-`0.2724%` per-cell
error, with `14` of `15` deciding boards at `0.1333%` at every seed**
([EXP086_ATTRIBUTION.md](EXP086_ATTRIBUTION.md), [EXP087_UNION_WIDTH.md](EXP087_UNION_WIDTH.md),
[EXP088_CAPACITY.md](EXP088_CAPACITY.md), [EXP089_SEEDS.md](EXP089_SEEDS.md)). The read is now `2.6x` (mean
seed) to `3.1x` (worst seed) the `0.0871%` support requirement rather than `6.2x` above it, so **the current
step is the frame, priced as `d_95`, not another feature**:
EXP-084 returned `void` (V-312, its control contradicted its own interpolation) and EXP-085 measured
**`d_95 = 0.064` cells** with verdict `unreached`, because at a perfect frame the `67.5%` read of that
pass is still short of `95%`. The deterministic stage's own median displacement is `0.159682` and its
mean `1.954`, so the frame's problem is a tail plus a last eighth of a cell, and it is now the only large
term left ([EXP083_PIXEL_CHANNEL.md](EXP083_PIXEL_CHANNEL.md),
[EXP085_FRAME_REQUIREMENT.md](EXP085_FRAME_REQUIREMENT.md)). EXP-089 has since measured that seed spread (`24` boards, `seed-fragile`), so `380` is not cited as the
read's number and the ladder's `512` dip is read as noise rather than as a non-monotonicity. EXP-075's wall on the learned weights, the certified
granted-frame read and the granted-frame dependency are unchanged, and no product claim is made. EXP-090
then decomposed the frame on the same `446` boards (`coupled`, control exact to `1e-6`): truth origin with
the stage basis reads `98` of `446` (`0.2397` of the `267`-board gap) and truth basis with the stage origin
`88` (`0.2022`), so the next frame card must estimate both per board and decide a grid, and `0.064` cells
is arithmetically a `~0.64%` pitch requirement rather than a translation target
([EXP090_FRAME_DECOMPOSITION.md](EXP090_FRAME_DECOMPOSITION.md)). EXP-095 then built that joint estimate as
one feed-forward affine map and refused it (`joint-refused`, control exact, `0` of `446` at `16.458035`
cells against the stage's `34`/`1.954009`, with `95` of `1,535` fit targets outside a bound that had
excluded `541` in EXP-092), so the frame is open with no admitted mechanism: the map's continuous form is
spent and a discrete grid decision is what remains
([EXP095_FRAME_REGRESSION.md](EXP095_FRAME_REGRESSION.md)). EXP-096 then measured and refused that discrete
form (`grid-refused`: the `64`-class selector `34` of `446` at
`2.538938` cells, its exact set identical to the stage's), with the
alphabets eliminated as the explanation - under a truth-chosen class they read
`34`, `67`, `49`, `195` of `446`, up to
`195` at the full population alphabet ([EXP096_GRID_FRAME.md](EXP096_GRID_FRAME.md)).
No form of a per-board frame estimate is admitted. Output-ranked selection is measured and refused at
every reach: the margin at eight rows, `64` and all `1536` (EXP-097 `55`, EXP-098 `55`, EXP-099 `3`), and
the predicted row's content against a training-split prior (EXP-100 `0` of `446`, `34` boards below the stage, the argmin being the prior's `0.5`-binarisation
at fill `0.069821`)
([EXP099_ROWSET_MARGIN.md](EXP099_ROWSET_MARGIN.md), [EXP100_PRIOR_CONTENT.md](EXP100_PRIOR_CONTENT.md)).
EXP-101 measured the last form the record had left - each candidate's predicted row against the board's own
pixels at that candidate's own cells - and it is **`pixel-refused`**: `2` of `446` at
`8.840716` cells (`-32` against the stage, `2` near,
`0` far), with chosen agreement `10.153415` against the stage's
`6.202085` ([EXP101_CELL_AGREEMENT.md](EXP101_CELL_AGREEMENT.md)). Reach is stable at `283`
of `446` boards with the nearest row at `195` and `38` far, so every arm
ranked since EXP-096 agrees: the information is in the set and every ranking destroys it. Ranking the
alphabet is closed. EXP-102 then measured the step the EXP-101 record priced - the read's own output rule - and voided itself
when `2` census truths proved to sit outside the support invariant; EXP-102b
re-registered it on the `444` boards a decode can represent and read **`read-partial`**: `315`
exact against `300` (`+15`), per-cell error `0.003502` against `0.003851`, `15`
recovered and `0` broken, with the decode proven exact on every reachable board
([EXP102_SUPPORT_DECODE.md](EXP102_SUPPORT_DECODE.md)). Constrained decoding is therefore a live but partial
read-side lever rather than a solution: it takes a `0.224` share of the distance to the committed
`0.000871` requirement. EXP-103/EXP-103b then measured the step that record prices - the read's population - fitting the same reader
on `1,535` procedural training-split boards instead of `192` with the committed decoder in
place, and the record carries the result as **`read103b-unadmitted`**
([EXP103_ADJUDICATION.md](EXP103_ADJUDICATION.md)): the enlarged fit read `398` of `444`
at `0.000968` against the committed decode's `0.003502`
(`+83`), but the authorizing mandate required the stage control `34/446`, the card made that an
admission, and the arm read `42`. The stage arm is the scored read, so it is read-dependent and
no refit can satisfy that mandate - that finding stands, and it is why the control is a frozen-read refit. The
ruling prices the two sizes (`1,650.48` s at `1,024` groups, `3,066.06` s at `2,048`) and states the size rule
([RULING_REQUEST_STAGE_CONTROL.md](RULING_REQUEST_STAGE_CONTROL.md)). **2026-11-29:** the owner approved the control request and the product frame
([OWNER_ACTION_SHEET.md](OWNER_ACTION_SHEET.md), which carries the recorded prices), and confirmed that the
size is a card parameter under the decision rights in [AGENTS.md](../AGENTS.md) - so the enlargement proceeds
under a pre-registered card with its own ceiling, and the frame approval admits a card against the stage
frame, not a product claim. **Measured 2026-11-30 (EXP-111, card `774c489`):** the enlargement is decided and **not admitted**. At `1,024` fit groups the read is `404` of `444` at `0.000833333` with clustered interval `[0.000564330, 0.001131243]` over `200` census states, which covers the `0.000870657` requirement rather than lying below it (`exp111-indeterminate`, [EXP111_ADMISSION.md](EXP111_ADMISSION.md)); the frozen-read control reproduced `34/446` stage and `301/446` granted. `read103b-unadmitted` remains unadmitted as a pass, and the enlargement no longer waits on a size: the size was the card's. **EXP-112** then measured the term EXP-111 named as binding. Scored from the same on-disk model with no refit, over the whole held-out pool (`1,728` states, `5,184` rows), the point is `0.000953568`, the clustered interval `[0.000849379, 0.001061330]` covers the requirement again, the half-width falls to `0.000106` (`0.3745x` EXP-111's), and the read is **`exp112-unresolved`**: separating the `0.000083` gap would need `2,824` states and only `1,728` exist ([docs/EXP112_VARIANCE.md](docs/EXP112_VARIANCE.md)). **EXP-113** closed the record's one unexecuted claim: the exact decoder's frontier is bounded, the `1,348` excluded rows carry no labelled cell and are undecodable with that reason, all `5,184` rows are classified with zero unexplained, and the interval re-runs unchanged ([docs/EXP113_BOUNDARY.md](docs/EXP113_BOUNDARY.md)). **EXP-115** then showed the states route is bound by the corpus, not the arithmetic: the declared non-training block is `2,304` states and even all of them still cover the requirement (`[0.000865123, 0.001046037]`), so `n* = 2,699`-`2,824` is `395`-`520` states out of reach - **`exp115-corpus-cannot-decide`** ([docs/EXP115_CEILING.md](docs/EXP115_CEILING.md)). **EXP-116 then closed the states route by arithmetic instead of by purchase:** the rule reads the interval's upper bound, so admission at `n` needs `point <= 0.000870657 - half_width(n)` - `0.000764682` at `1,728`, `0.000816370` at `6,737`, converging to `0.000870657` - and with the point at `0.000953568` that is a read `19.8084%` better at development's `1,728` states and `18.1810%` at the declared `2,304` (`8.6948%` at any corpus), which no corpus size supplies. `admits_at` is empty at every size, the added states would have to read `0.000622`-`0.000842` to bring the combined point to the bar, and the measured interval at `n* = 2,699` still covers by `1.5e-6`, so `n*` is a lower bound on the deciding size rather than that size - **`exp116-corpus-cannot-admit`** ([docs/EXP116_ADMISSION_REACH.md](docs/EXP116_ADMISSION_REACH.md)). **EXP-117 gave that gap its units and its address:** on `762,400` scored cells the requirement admits `663` wrong cells, so the `727` wrong leave a gap of **`64` cells** (`8.8%`), and the errors are local - floor rows `0`-`4` hold `446` (`61.3%`), middle columns `3`-`7` hold `593` (`81.6%`), column `4` alone `196` (`27.0%`) - with `405` of `3,812` boards carrying the residual at `1.795` cells each and `97.66%` of errors in the lowest `|margin|` quartile, so they are near-ties rather than confident misreads - **`exp117-residual-local`** ([docs/EXP117_CELL_RESIDUAL.md](docs/EXP117_CELL_RESIDUAL.md)). **EXP-118** then conditioned the same errors on their truth class and found the `64`-cell address is not the floor's density but the read's: under the population's two measured class rates the floor keeps an excess of `184.42` cells (`2.882x` the gap) and column `4` alone `126.22` (`1.972x`), with the floor's class rates equal (`0.002340` on both), no row reaching the gap (`52.02` at the largest) and `184` of column `4`'s `196` errors on **empty** cells - **`exp118-residual-read`** ([docs/EXP118_TRUTH_CONDITIONED.md](docs/EXP118_TRUTH_CONDITIONED.md)). **EXP-119** then asked whether that address is one client's own and, dividing each client's calibration out, found the phantom preference in **both** carrying clients (`4.3555` `[4.0267, 4.6963]` and `3.6994` `[2.4835, 4.7994]`, both above `1`, on identical column support `3`-`6`) while their ratio `1.1774` `[0.9016, 1.7659]` spans the declared `[0.6667, 1.5000]` band - **`exp119-cannot-separate`**, with `mobile_dark_v4`'s column-`4` phantom count needing `27` instead of `15` under a labelled `1/sqrt(n)` model ([docs/EXP119_PHANTOM_SHARED.md](docs/EXP119_PHANTOM_SHARED.md)).

**Measured 2026-11-30, and the frame's cheap form is now closed (EXP-106).** The one mechanism no frame arm had
tried - fitting the read-out inside the measured band instead of estimating the lattice - is measured and
refused: `frame-robust-inert`, with the control reproducing `34` stage / `301` granted exactly, the band-trained
read at `32` of `444` at the stage frame against `34`, and the granted read falling `300 -> 230` (`0.003851 ->
0.010878`). The curve says why, and it settles what the frame term is: the band flattens the error from a
quarter cell outward (up to `12` exact boards at `-0.25v` where the control has `0`) but the stage frame's error
is a tail - `194` boards beyond `0.25` cells with `0` exact in either arm and a `p95` of `7.95` - so a sub-cell
invariance cannot reach it. Re-derived from the same report's rows, the tail is one client: `console_tv_v4` sits
at a `1.454949`-cell median with `15` of `145` boards near, against `0.089890` and `0.124082` on the other two.
That splits the next frame object in two and neither is a read lever: the stage's own tail on that client, or a
frame-conditioned read that reports which candidate it is reading. No wider band is admissible (it would
mislabel cells above half a cell), and no further invariance card is admitted.
([EXP106_FRAME_ROBUST.md](EXP106_FRAME_ROBUST.md))

**Measured 2026-11-30, and the tail client's frame is a scale (EXP-107).** The card took EXP-106's residue to
the client that carries it, with the control reproducing `34`/`446` stage and `301`/`446` granted and
`0`/`10`/`24` and `106`/`44`/`150` per client exactly. The control's own granted column answers the question
before any mechanism does: the tail client reads `106` of `145` boards exactly at the truth at `0.003172` per
cell, so its occupancy is in the granted inputs and **the tail is not an information deficit**; the client whose
read is weak is `mobile_dark_v4` (`44` of `149` granted) while `mobile_light_v4` reads `150` of `150`.
The declared mechanism is refused: the reach instrument reaches `0` of `145` tail boards under `13`
single-axis placements at `0.5`/`2`/`8` cells, and the `645`-parameter selector reads `0` of `145` at `0.259517`
against the stage's `0.228310` while regressing both control clients (`10 -> 8`, `24 -> 22`). The cause probe
measures why: on the tail client the stage's basis is scaled wrong and not rotated - pitch error median
`1.8645%`, `p95` `52.00%`, rotation `0.0` degrees, `27` of `146` boards inside the `0.6%` band - and a `1.86%`
pitch error shears `0.373` cells across `20` rows, which no origin shift can remove. Where the basis is right
the ladder works (`20` of `mobile_light_v4`'s `24` reached boards are in-band). The refusal is scoped to the
translation family this card declared: its ladder carried no diagonal and no pitch change, so the next object
is a basis-spanning candidate set, which is a new card rather than a re-run of this one.
([EXP107_TAIL_CLIENT.md](EXP107_TAIL_CLIENT.md))

**Measured 2026-11-30, and the pitch term is real while exactness is capacity-bound (EXP-108).** The basis-spanning
family - four pitch pairs at the measured reciprocals crossed with nine origins at `0.6` cells, `36` placements -
reproduced the control exactly on both denominators (`34`/`444` stage and `300`/`444` granted on the
representable census; `34`/`446` and `301`/`446` over all rows; per client `0`/`10`/`24` and
`106`/`44`/`150`) and then refused: **`basis-inert`**, reach `2` of `145` on the tail client against a `14` bar, and the
selector **regresses `mobile_dark_v4` `10 -> 2`**. The pass is not empty. The scale is the right term - at the
stage's own origin it lifts `mobile_light_v4` `24 -> 43` and `mobile_dark_v4` `10 -> 15` and halves the tail
client's error (`0.228310 -> 0.164897`) - and the two tail boards it recovers are its near ones (`0.116`,
`0.125` cells). What stops it is resolution: the falloff instrument reads `106`/`76`/`5`/`0`/`0` exact at
`0`/`0.03`/`0.06`/`0.12`/`0.25` cells, so a family must place a candidate within about a twentieth of a cell
while the admitted rung is `0.6`; a `0.15`-cell grid is `484` placements, `21,400` s, and still five times too
coarse. The residual is a **capacity bound on discrete families**, the clients want opposite axes (so the
selector's `10 -> 2` is structural), and the remaining honest route is a per-client product claim or a continuous
estimator, the latter closed by EXP-095/EXP-038.
([EXP108_BASIS_SPAN.md](EXP108_BASIS_SPAN.md))

**Measured 2026-11-30, and the census accounting is now tested (EXP-108b, V-324).** EXP-108's report quoted a
`301` granted numerator beside a `444` census, which reads as `301/444` - a figure no instrument can produce.
The census is `446` rows = `444` representable + `2` unsupported truths, and one of those truths is
granted-exact, so the control is `34`/`444` stage and `300`/`444` granted (`34`/`446`, `301`/`446`), with
per-client rows `146`/`150`/`150` and representable `145`/`149`/`150`. EXP-108's card was not edited; the pass
was re-issued as **EXP-108b**, which keeps the verdict (`basis-inert`: reach `2` of `145`, `mobile_dark_v4`
`10 -> 2`) inside the same `3,900` s / `3,072` MiB declaration at `974.873` s measured, and whose instrument now
fails its admission unless both denominators and all four per-client sums close.
([EXP108B_POPULATION.md](EXP108B_POPULATION.md))
**Measured 2026-11-30, and the selection route is closed (EXP-109, V-325).** The family's `2`/`2`/`44` exact and
`6`/`6`/`77` decoded are the **client-free** selector's counts, not an oracle's, and `mobile_dark_v4`'s `10 -> 6`
there is a *loss*. A selector restricted to inference-observable geometry - image size and aspect, cell pitch and
anisotropy, board extent and position, cell area, plus the candidate's parameters - **trades two clients away**:
`mobile_dark_v4` `10 -> 2` and `mobile_light_v4` `24 -> 3`, recovering `5` exact of `444` (`0`/`2`/`3`) against
the committed `34`, worse than the committed read on all three clients' error. It learns the split its inputs can
express (console vs mobile: `1.554` aspect against `0.551`) and not the one that decides - the two mobile clients
overlap in every covariate and want opposite axes (`v-only` `15` for dark, `both-axes` `43` for light). Only the
label-chosen per-client rule holds every client at or above its committed count (`2`/`15`/`43` exact), and it
needs the client. Verdict **`selection-trades`**, control `34`/`444` and `300`/`444` reproduced inside a `2,700` s
/ `3,072` MiB declaration at `1,775.391` s measured, with arm `S` replicating EXP-108b to the board (`2`/`2`/`44`).
Keypoint *spread* and per-record colour statistics were **not** among the covariates tested.
**Re-issued as `EXP-109b` (`b4d2da2`).** EXP-109's card was written in a syntax the record's contract rejects and a card is not edited after its run, so the design was re-issued unchanged and re-run: `runs/exp109b-job-r1.json` (`passed`, `1,793.017` s, `2,884,296,704` B, clean at `b4d2da2`) reproduces the first pass on all `446` board rows, and its card is the governing one (V-326).
**Measured 2026-11-30, and the covariate set separates the clients while the rule still does not transfer
(EXP-110b, V-328).** `26` record-observable covariates - the eleven geometry ones plus keypoint spread and the
record's colour - read `0`/`8`/`8` exact (`16` of `444`) against the committed `0`/`10`/`24`, so
`mobile_dark_v4` `10 -> 8` and `mobile_light_v4` `24 -> 8`. The table the instrument prints is the finding:
`hue_sin` separates the mobile pair by `20.778` pooled sd (`0.1570` vs `-0.4912`), `hue_cos` `4.830`, `blue`
`2.493`, `saturation` `1.644`, while no geometry covariate reaches `0.865` - and the two clients want opposite
axes. `G5` fits its `30` boards better than geometry did (`0.633` against `0.500` training accuracy) and still
displaces `121` of light's `150` boards to radius `0.6`. Separability is not a rule: the rule needs per-client
labels, i.e. the client. Verdict **`covariate-trades`**, control `34`/`444` and `300`/`444` reproduced with `S`
`2`/`2`/`44` and `G4` `0`/`2`/`3`, inside a `3,300` s / `3,840` MiB declaration at `2,393.641` s paid.
([EXP110_COVARIATES.md](EXP110_COVARIATES.md))
([EXP109_SELECTION.md](EXP109_SELECTION.md))

These are the ruling's prices, not a suite result: the record's spend gate is
`runs/exp104-suite-r8-job.json` at `7d19cbb`, with `runs/exp104-suite-r9-job.json` at `83b1d5d`
covering the commits between that run and this text.

**Current step, 2026-12-03 - the release surface, priced where a caller can pull.** Step 2 is closed on
appearance, the ordered route is decided and the owner refused the real captures, so the release deliverable is
the readable read ([READ_TOOL.md](READ_TOOL.md)). Its one latency lever is now measured rather than declared:
`--threads 4` read the same `25` renders `2.34x` faster per image than the default of `1`, interleaved over two
rounds and recorded with its receipt ([DIRECTION.md](DIRECTION.md) addendum seventy-one, READ_TOOL sections 2
and 7, V-351). The default stays `1` under [COMPUTE.md](COMPUTE.md) section 2 so every published figure keeps
its basis. The next object on this surface is therefore not another latency arm: it is what a caller cannot do
with the document as it stands, since the read is uncalibrated on every population this project may measure
and no field it writes is a claim. The research route is unchanged and blocked on the owner: the only measured
target that admits is column `4`'s per-client form (EXP-119, EXP-125), a refit.

**Current step, 2026-12-04 - the read wall is declared, and the deliverable is the read tool.** EXP-125
states the wall in the gate's currency: the best granted-lattice read is `0.000833333` against the
`0.000780200` admission point at the declared `2,304`-state corpus, its interval covers the requirement,
the frame needs `0.064041` cells while the stage's median displacement is `0.159682`, and every frame
mechanism the record built is refused. EXP-127 then measured the review channel at `+0.016135` F1 for
`96` reviewed cells, below the `0.020` floor. So no accuracy card on this read family is admitted
without the owner's per-client column-`4` refit; otherwise the deliverable is the readable read, and the
accuracy half of Steps 3-4 is closed rather than deferred ([DIRECTION.md](DIRECTION.md) addendum
seventy-nine). The fork between funding that refit and closing on the read is recorded there as the
owner's choice: the read is the owner's 2026-12-02 deliverable, and no refit starts without their word.

**Current step, 2026-12-09 - the labels-free line closes, and the read's two open terms are the plan.**
EXP-153 composed the line's last two terms and the composition is `same-information`: the contiguous-column
constraint on EXP-147's own soft map reads `0.545244`/`0.544633`/`0.550816` against bars
`0.546658`/`0.543095`/`0.551066`, clearing the `0.020` floor in one seed of three while all three client
medians hold, so the surface prior adds less than the programme's own floor to a map that already carries the
orientation. With the partition (EXP-150), the capacity (EXP-151) and entropy (EXP-152) already excluded, the
route is retired in [DIRECTION.md](DIRECTION.md) section 4 and no further labels-free card is admitted;
`0.540030` remains the standing deployable read and nothing in the line ever shipped. The read's two remaining
terms were then re-derived from EXP-143/144/145 and both close as transfer on one client, not as information: the
exact-frame arm misses its `0.542488` bar by `0.006238`/`0.004231` inside its own `0.010447` range with that client
at `0.0`, and the projection margin sits `0.218038` under that client's own-row bound at the shipping frame
(`0.642857` median against the `0.424819` bar), so its `0.003571` shortfall is the cross-client fit. Neither moves
a gate and every mechanism that moves transfer is spent, so **no read card on either is admitted** (DIRECTION
addendum eighty); the admitted lever for a transfer gap is the fit population, which step 1b's scale-up changes
and the fork is taken: it is a card decision, not a signature (addendum eighty-two).

**Current step, 2026-12-13 (u) - the cardinality premise is false on the corpus, so it is refused as a general parser rule.**
EXP-173 closed tetromino cardinality on a measured loss, but that rule also assumed what Tetris does not promise: a board is a whole
number of four-cell pieces. The owner's objection is measured, not argued. A census of the sampler's own truth on EXP-173's `120` boards
(`docs/exp174-garbage-premise.json`, `9.272` s, no image and no read) finds `91` of `147` true connected groups are **not** multiples of
four - `29` hold garbage (`583` garbage cells on `23` boards) and `62` are pieces broken by a line clear - and `68` of the `120` boards
hold one. Applied to a perfect read, the rule deletes `2` true cells on `1` board; it spares the rest only because `90` of the `91` groups
touch the floor row or the active piece, where `2,019` true cells sit. A floating-garbage map has no floor row to touch, so the rule would
cut a correct stack there. The durable result is the standing clause this pass adds to [AGENTS.md](../AGENTS.md) clause 8: a board
assumption is a property of the population, never of the game, and every rule, validator, decoder or corpus declaration resting on board
structure names the populations it must hold on - a plain stack, a garbage mode and a floating-garbage custom mode - or it is refused
whatever it scores on a plain corpus (DIRECTION addendum one hundred and three).

**Current step, 2026-12-13 (t) - tetromino cardinality is closed; no board-level rule reaches the floor.**
EXP-173 measured the multiplicity error first (`410` error cells inside groups that hold correct cells against `41` in
groups of nothing but errors) and then applied the strongest rule that measurement admits - drop every connected group
whose size is not a multiple of four - for **`-0.008825`** pooled (`fourtris` `+0.000412`, `blueprint` `+0.004367`,
`fourwide` `-0.020022`). With closure `-0.0200` and the no-neighbour guard `+0.005053` (a client below zero), the whole
post-rule family is measured and refused. Nothing measured is reachable without a learned box read or a corpus amendment
declaring slot geometry - both card decisions under [AGENTS.md](../AGENTS.md) *Decision rights*, not owner decisions
(corrected 2026-12-13, DIRECTION addendum one hundred and four); this step opens neither (DIRECTION addendum one hundred
and two, `docs/exp173-cardinality.json`).

**Current step, 2026-12-13 (s) - the board read has no structural error to remove either.**
EXP-172 removed every cell whose four face neighbours are settled and empty - `309` of `24,000`, `1.3%` - and carried
the pooled per-cell F1 from `0.455638` to `0.460691` (`+0.005053`, `fourtris` `+0.013284`, `blueprint` `+0.015186`,
`fourwide` `-0.003674`); a floor-connectivity closure, measured on `12` boards first, cost `-0.0200`. Both claims are
refused, and the reason is the finding: the read's error is ordinary misclassification, not impossible structure, so no
validator over the document can reach the `+0.020` floor. Five walls - regions, outlines, periodicity, `align_hold`'s
box and logical structure - are one wall: the frame does not deliver a clean cell. The only two routes are the priced
ones, a learned box read or a corpus amendment declaring slot geometry (DIRECTION addendum one hundred and one,
`docs/exp172-no-neighbour.json`).

**Current step, 2026-12-13 (r) - the silhouette hold read is a granted-box result; at the shipped frame the box binds.**
EXP-171 read the declared hold term at `align_hold`'s own box on EXP-154's `120` boards with all five gates green, the
document's `0.4556379977009091` proving the shipped path untouched. The read names `7`/`13`/`3` of `40` - pooled `23` of
`120` (`0.191667`) - against `240` of `240` at the granted box, and `+0.041667` pooled over the shipped hold term's
`18` of `120`: not worse, not enough. The frame, not the read, is the binding term at the path the tool uses, so there is
no owner decision worth writing for a shipped path until a box read reaches the slot; panel detection stays closed with
its two options priced (DIRECTION addendum one hundred, `docs/exp171-shipped-hold.json`).

**Current step, 2026-12-13 (q) - the silhouette hold term is one code change from the shipped path, and the change is
the owner's.** The seam is open: `runtime.decode_partial` admits panels because the packaged artifact's
`panel-reader/manifest.json` says `component_read: "admitted"`, so naming the hold by silhouette inside
`panelread.read_panels`, on the box `align_hold` already finds, needs no new label and no truth-policy change. It is not
taken, because it changes what the shipped tool reports and the number claimed for it, which the decision-rights section
reserves to the owner. The read is also measured at the **granted** box, not at the path's own learned box, so the next
object is the measurement that decision needs: EXP-171 on EXP-154's `120` boards, priced and unrun (DIRECTION addendum
ninety-nine).

**Current step, 2026-12-13 (p) - the hold reads the same way, and both state terms now hold every held-out client.**
EXP-169 left the hold slot as the next cheap card, and EXP-170 ran it with the queue's own instrument plus one declared
rule. The renderer was checked first: `_draw_hold` draws `_mini_icon` at rotation `0` in the same `4*icon` by `2*icon`
crop, one slot, with the text `EMPTY` when nothing is held. All nine gates held, the incumbent among them (it reproduces
EXP-164's `240`/`0`/`158` at its own `0.1` penalty), and the silhouette reads `240` of `240` on every held-out client
with empty recall `61` of `61`, `53` of `53` and `55` of `55`: a paired gain of `0.000000`/`+1.000000`/`+0.341667` and
**`+0.447222`** pooled, against the card's `+0.20` bar and the block's `0.031` resolution (`hold-reads`). The empty slot
is decided by declared ink coverage (`0.10`), not by a threshold read off results. Both state terms now have a mechanism
that names every held-out client; nothing ships, because the frame is still granted and panel detection stays closed
(DIRECTION addendum ninety-eight, `docs/exp170-hold-silhouette.json`).

**Current step, 2026-12-13 (o) - the queue term gets a mechanism that reads all three held-out clients.** Panel detection
closed as a wall, so the granted box stays the frame and the read inside it is the object. EXP-165's grey-level read of
the queue is blind on `fourwide` (`0.0`, its palette separates pieces by `0.64` levels) and partial on `blueprint`
(`0.609375`). The record names the icon's silhouette as the object behind it, and the pilot measured it before any card:
`72` of `72` slots on six clients. EXP-169 then ran the block with all eight gates green - `2,880` of `2,880` held-out
slots at `1.000000`, `240` of `240` joint boards a client, and the incumbent on the same crops reproducing EXP-165's
`1,200`/`585`/`0` to the last digit - so the paired gain is `+0.380208` pooled against the `+0.020` floor with no client
worse (`silhouette-reads`). The read fits nothing: the renderer draws every preview at rotation `0` on a declared
`4`-by-`2` grid, so the seven templates are the declared pieces. The frame is still granted, so nothing ships and the
next cheap card is the hold slot under the same declaration (DIRECTION addendum ninety-seven,
`docs/exp169-silhouette-slots.json`).

**Current step, 2026-12-13 (n) - panel detection closes as a wall, on three measured causes.** The next object after the
state terms was panel detection, the step that would make the granted box predicted. Three independent read-outs were
registered and run against it and all three are refused with every admission gate green. The fill (EXP-166) is `[2, 0,
3, 0.5]` px inside the slot. The outline (EXP-167) is present and does not close, on a diagnostic that names selection and
closure. The panel's own periodicity (EXP-168) recovers the granted stride within `1` px on all six clients - measured in
the pilot, before the card existed - and still recovers `0` of `720` held-out queue slots at IoU `0.90`, because the
tiling's extent is the frequent colour's connected component, which is the panel and its margins, and the column search
drops `5`-`37` of `60` boards. The object is a wall: at these renders the granted slot rectangle is not the boundary of
any single colour region. What would move it is a learned box read or a corpus amendment that declares slot geometry as
supervision; neither is priced or admitted here (DIRECTION addendum ninety-six, `docs/exp168-period-slots.json`).

**Current step, 2026-12-11 (m) - the queue panel is the last state term, and it closes like the hold.** EXP-165 read
the granted queue panel with seven admission gates green. `fourtris` reads `1,200` of `1,200` slots (`1.000000`) and
`240` of `240` boards joint-exact; `blueprint` reads `585` of `960` (`0.609375`) and `17` of `240` joint (`0.070833`);
`fourwide` reads `0` of `720` and `0` of `240`, the palette limit EXP-136 and EXP-164 measured in a third place. Both
claims are refused (`queue-fails`), and the census is tighter than the hold's: the ink rule calls **every** `blueprint`
slot `unknown` (known fraction `0.0`) and `628` of `fourwide`'s `720`. Occupancy, hold and queue are now all measured at
a granted box, so the next object is panel detection - the step that makes the box predicted - and behind it a
silhouette-declared icon truth (DIRECTION addendum ninety-two, `docs/exp165-queue-panel.json`).

**Current step, 2026-12-11 (l) - the hold term is readable on one held-out client and hidden on two.** EXP-164
scored the release gate's hold component for the first time, against the world's own held piece at the granted panel
box, with six admission gates green. `fourtris` reads `240` of `240` boards exact and `61` of `61` empty boards;
`blueprint` reads `158` of `240` (`0.658333`, pieces `103` of `185`, every empty board right); `fourwide` reads `0` of
`240` with no structure in its confusions, which is the `0.64`-grey-level content limit EXP-136 measured in a second
place. Both claims are refused and the determination is `icon-fails`. The census names the binding limit: the corpus
marks the held piece `unknown` on `185` of `240` `blueprint` boards and `152` of `240` `fourwide` ones, so `all_three`
exact is unreachable by label on `2` of `3` held-out clients. The queue panel is unread and a silhouette-declared icon
truth is an amendment no run has been read under (DIRECTION addendum ninety-one, `docs/exp164-panel-icon.json`).

**Current step, 2026-12-11 (k) - the per-client weight is closed too, and the axis has two mechanisms.**
EXP-163 measured each training client's optimum on the declared ladder and applied the nearest-client rule blind to
the three held-out clients, with all nine gates green (EXP-162's rows reproduce their medians at `1e-9` and the
rebuilt heads reproduce the recorded `train_f1`). All three training optima are `w = 32` - the ladder rises
monotonically on that population and two of the three top-rung gaps (`0.007207`, `0.009097`) sit under the card's
`0.018860` - so the rule hands `w = 32` to every held-out client: `blueprint` `+0.007806`, `fourtris` `+0.018544`,
`fourwide` `-0.074419` against their own `w = 8` medians. Both blind claims are refused, the determination is
`rule-uniform`, and `fourwide`'s label-chosen rung (`w = 1` at `0.507065`) is `0.181483` above the pick. With
EXP-162's closed window this is the axis's second independent mechanism, so the per-client object closes as a wall at
this design and no card is admitted next on it (DIRECTION addendum ninety, `docs/exp163-per-client-weight.json`).

**Current step, 2026-12-10 (j) - the single global weight's window is closed, and the per-client weight is next.**
EXP-162 read the two unread rungs at the same `1,440` boards with all eight gates green, and selected nothing:
`w = 16` reads pooled `0.576232`, `blueprint` `0.695652` and `fourtris` `0.705214` (all clear) against `fourwide`
`0.346410`, which moves `-0.034253` against its `+0.020` direction check; `w = 32` reads `0.573490`, `0.697461` and
`0.709677` against `0.325581` (`-0.055081`). From `w = 8` upward the pooled read and `fourwide` fall monotonically
while `fourtris` rises, and `fourwide`'s paired mean changes sign between `w = 8` (`+0.021999`) and `w = 16`
(`-0.029536`), so the windows do not overlap, the determination is `weight-window-closed`, and the second claim is
refused too. The pooled board mean is negative at both new rungs (`-0.020729`, `-0.029243`) while the cell-pooled
F1 clears, so the pooled gain stays a large-board effect. The next card predicts a per-client weight from the
training clients' optima and applies it blind to a held-out client, with its own seven answers, resolution
arithmetic and gate (DIRECTION addendum eighty-nine, `docs/exp162-weight-ladder.json`).

**Current step, 2026-12-09 (i) - the client unit is decided, and it is opposed.** EXP-161 read the union at `w = 8`
on `1,440` boards (`480` per held-out client) where the same-kind clients resolve `0.012946`/`0.013044`. All seven
gates held. The pooled read is `0.578746` against the reproduced same-kind refit `0.537537` (`+0.041209` over the
`+0.030` bar), `blueprint` holds, and the compound is refused by `0.005965` on `fourtris` and `0.000663` on
`fourwide`'s direction check. The paired means are separable on both sides (`-0.017205`/`-0.026993`/`+0.021999`),
and at `w = 1` on the same boards they are `-0.032723`/`-0.051112`/`+0.116053`, so the two goals are opposed at both
ends of the spent curve and no weight read here holds all three clients. The pooled board mean is `-0.007400`
against `0.014678`, so the cell-pooled gain is still carried by the largest boards. The next card reads the two rungs
the curve has not been read at this population - `w = 16` and `w = 32` - with the same four components, `w = 16` the
smaller declared rung: it either produces the first union read that holds all three clients or closes the
single-global-weight axis as a measured wall (DIRECTION addendum eighty-eight, `docs/exp161-client-unit.json`).

**Current step, 2026-12-09 (h) - the re-priced bar is cleared at the pool, and the client unit is next.** EXP-160
doubled the deciding population to `720` boards (`0.023062`), re-priced the pooled bar to `+0.030`, and cleared it at
every rung: `0.581149`/`0.579549`/`0.576536` at `w = 8/16/32` against the same-kind refit's `0.536372`. No rung meets
all four components - `blueprint` misses by `0.008985` at `w=8`, `fourwide` and `blueprint` at `w=16`, `fourwide`
by `0.022589` at `w=32` - so no weight is selected and order is refused (the curve falls). The board-unit means
(`+0.011702`/`-0.002977`/`-0.014783`/`-0.023833` at `w = 1/8/16/32`, mde `0.020734`) say the pooled gain is carried
by the largest boards. The next card widens to `1,440` boards (`480` per client) at `w = 8`, where each client
resolves `~0.038`, and prices the client bars above it: the client unit, not the pooled one, is what is undecided.

**Current step, 2026-12-09 (g) - the weight is closed, and the bar is the binding term.** EXP-159 fitted the union
at `w in {4, 16, 64}` on the same-kind cells (`w = 1` reproduced EXP-158's rung to the last digit) and read
`0.575183`/`0.578066`/`0.570359` against the same-kind refit's `0.533645` on `360` boards, with `fourtris` recovering
`0.673333`/`0.690590`/`0.700769` and `fourwide` decaying `0.484549`/`0.404659`/`0.358082`. No rung meets all four
components - the best is `0.005579` short of the pooled bar and `blueprint` misses its hold by `0.000760` - so the
selection rule returns no weight, and only `w = 64`'s `-0.027046` (mde `0.026196`) is separable from noise. The next
card **re-prices the bar** on a `720`-board population at `w = 16` (same spread resolves `~0.019`) and names
EXP-159's `0.050` as the one it replaces. No bar, gate, frame or claim moves in this pass.

**Current step, 2026-12-09 (f) - the mixture is closed, and the mixture's weight is next.** EXP-158 fitted one head
on both populations (`540` same-kind boards plus `2,160`/`6,912` corpus cases) and read `0.573464`/`0.573090`
against the reproduced same-kind refit's `0.535136` on the widened `240`-board population. `fourwide` `+0.213002`
clears its bar; `fourtris` `-0.053662` and `blueprint` `-0.049198` miss their `0.020` holds; the pooled `+0.037955`
is inside the arm's `0.039942`. Both claims are refused, and the per-client test separates `fourwide` and `fourtris`
while `blueprint` stays inside its own noise. The corpus is `92.8%` of the fitted design, so the next card is a
**declared weight on the same-kind cells** - same populations, same head, same `240` boards, one pre-registered
weight ladder, and a bar above `0.039942`. No bar, gate, frame or claim moves.

**Current step, 2026-12-09 (e) - the fit population is closed in both forms, and the mixture is next.** EXP-157
fitted the published head on `6,912` cases of the declared `v4b` corpus, reproducing the record's `0.540030` and the
deployed `0.455638` first, and read `0.547452`/`0.558326`/`0.564779` - monotone and above the record but `0.025251`
short of the registered `0.050` bar, refused on the board median and two client medians. Its determination is
`statistical-artifact` on the run's own `MDE 0.059250`, and its client split is the information: `fourwide`
`+0.166060` against `fourtris` `-0.049321` and `blueprint` `-0.028379`. Size is a wall (EXP-156) and kind is a
refused reallocation (EXP-157), so the next card is the **mixture**: one map on both populations, holding the two
same-kind client medians and the corpus's `fourwide` gain, with its bar above the `0.0593` its own population
resolves or a widened decision population. No bar, gate, frame or claim moves.

**Current step, 2026-12-09 (d) - the fit population's size is closed, and the corpus kind is next.** EXP-156
fitted the truth-refit head on `540`/`1,620`/`3,240` boards with EXP-143's own block as its admission gate and read
`0.532202`/`0.532285`/`0.529895` against a `0.590030` bar: refused on pooled F1, the board median and every client
median, non-monotone, and not a fit-budget artifact (all three fits converged in `10` Newton steps). With EXP-116's
decoder ladder measuring the same shape, the fit population's size is a measured wall at two read-outs, so the only
1b object left is the declared `v4b` corpus - a different population kind, with `20` configurations and a held
resolution band - and it is the next card under decision rights. No bar, gate, frame or claim moves, and the
deployed read stays `0.455638`.

**Current step, 2026-12-09 (c) - decision rights: a research decision is taken, not requested.** The owner has
asked that authorization already given not be sought again, so AGENTS.md now states one reserved list -
product claims and release text, real captures, push and publishing, and the list itself - and places every
research parameter below it in the card: thresholds and bars, populations, corpus declarations, architectures,
frames, refusal policy. Pre-registration still binds, so this changes who signs and never whether a bar may
move after its own run. The live pages were cleared in the same pass: the scale-up is a card, not a deferred
ask, and `tests/test_decision_rights.py` fails any live page that tells a reader to wait for a signature. Two
instruments came with it: `tools/power_check.py`, which states the smallest effect a deciding population can
resolve before a card declares a bar, and the stop rule that a defect in a class which already carries a
standing instrument halts the next pass. No bar, threshold, frame or gate moves in this step.

**Current step, 2026-12-09 (b) - the fork is taken, and the release surface is being scored.** The fork addendum
seventy-nine left is closed on the readable read (DIRECTION addendum eighty-one), not by deferring it again. The
per-client column-`4` refit is not funded because EXP-037/038's rule makes it a fit on the client it decides: it
would buy one per-client number with that client's own labels and could not be a held-out-client claim, which is
the only claim the gate reads, so it moves no gate. Every other lever on the same question is spent, and the one
admitted lever - the fit population - is step 1b's scale-up, which is now a card decision rather than a deferred
ask (addendum eighty-two). The readable read is the
deliverable, and its own document had never been scored, so **EXP-154** now scores it on the `120` held-out boards
the read-side cards fix, for the wheel's packaged artifact and for the record's own frozen `m20` head, with
refusals counted as failures and the queue, hold and `all_three` terms reported as measured numbers instead of
"unmeasured". No bar, threshold, frame or gate moves in this step.

## 3. The deciding measurement, and what it says

The information half of section 1 is now measured on the population EXP-001 and EXP-013 draw from:
`301` deciding cases, three independent draws of `32`, on the CPU at one declared thread.

- Instrument: `scripts/registration_ceiling.py`. It grants the reader the true board - the most
  optimistic reader possible - and asks how far the lattice can move before the canonical raster
  differs from the truth raster by more than 8-bit quantization (`1/255` mean absolute RGB over the
  board interior, the declared floor). Half the smallest distinguishable displacement is the
  achievable corner accuracy; displacements inside it produce indistinguishable pixels.
- Receipt: [registration-ceiling-r1.json](registration-ceiling-r1.json), measured at head
  `7b3e252`, sources digested in the receipt, `device: cpu`, `threads: 1`.
- **Result: pooled median `0.004555` cell, 95% bootstrap interval `[0.0042419, 0.0049591]`, p95
  `0.016296`.** The three draws agree: medians `0.004425`, `0.004524`, `0.004936`.
- **Reading: the pivot condition does not trigger.** The plan's bar was `0.25` cell - the usability
  bar declared in EXP-001's card, not a new threshold - and the ceiling sits two orders of
  magnitude below it. **Steps 1 and 2 proceed as designed**, and the coverage/abstention product is
  not promoted to the primary path.

Two honest limits of that number, stated so it is not over-read:

1. It is an **upper bound**, not an achievement. Granting the true board means it prices geometry
   only; a reader must infer the board too, and section 2's `2a` is where that cost is paid.
2. It says **the pixels can carry the lattice**, not that the corpus can teach a reader to find it.
   Scale and variety remain Step 1's question; the ceiling removes "the image is too coarse" as the
   explanation for a registration failure.

## 4. What stops

- New read-side arms on the old corpus. The `0` of `28` exact-board result across sixteen arms is a
  data statement; another arm on `288` cases answers nothing.
- Candidate re-ranking as a road to registration. EXP-013's own verdict is `control-invalid`, and
  the instrument prefers the committed answer in most cases.
- More policy, contract and documentation work. The policy is coherent; effort there is motion.
- A structured decoder, a coverage product or another appearance arm built at the **predicted**
  lattice. EXP-029 measures `0.242` F1 in the lattice and `0.006` in appearance; work ordered the
  other way scores a `0.657`-ceiling read and cannot resolve the channel it claims to test.
- Treating a full suite run as the unit of diligence. The unit is a receipt at a declared head
  ([COMPUTE.md](COMPUTE.md) section 4 says which change needs which gate).
- Invariance training as a route past the frame (EXP-106: `frame-robust-inert`, `32` of `444` against the
  control's `34`, with the far regime untouched at `0` exact in any arm), and any band wider than half a cell.
- A translation ladder as a route past the tail client's frame (EXP-107: `tail-inert`, reach `0` of `145`, the
  selector regressing both controls), or any claim that this client's occupancy is an information deficit:
  `106` of its `145` boards read exactly at the granted lattice.
- A larger discrete candidate family as a route past the tail client (EXP-108: `basis-inert`, reach `2` of `145`,
  the selector regressing `mobile_dark_v4` `10 -> 2`), and any client-conditioned selection that does not
  declare where the client identity comes from at inference: the exactness radius is `0.03`-`0.06` cells and
  the affine `0.15`-cell grid is `484` placements at `21,400` s.
- A product number claimed from an admitted frame. [FRAME_ADMISSIBILITY.md](FRAME_ADMISSIBILITY.md)
  records that the deterministic stage frame was admitted as a product inference component on 2026-11-29 at
  `1.695097` cells ([OWNER_ACTION_SHEET.md](OWNER_ACTION_SHEET.md)); its read is `0.756720` at `11.7667%`
  and its abstention instrument is `coverage-null` (EXP-036), so a product number still needs a
  pre-registered coverage card. The granted frame is an instrument by its own definition (EXP-069) and a
  learned canonicalizer is refused (EXP-001b); reads at the granted frame are capability claims and are
  never reported as product numbers.
- A per-client product claim built on the label-chosen pitch pair. `P` (`2`/`15`/`43`) is chosen on the
  `444` scored rows - `+2`/`+5`/`+19` over the identity pair and `1`/`5`/`10` over the second-best - and the
  three scored clients are the whole development pool, which shares no spec and no board block with
  training, so identity at inference would still leave the rule without a labelled source
  ([addendum fifty-nine](DIRECTION.md); `tests/test_client_route.py` recomputes the table).

- A read that admits without buying anything. Admission is a rule over an interval: at the declared
  `2,304`-state non-training corpus the point must be at most `0.000780200` (`0.8961x` the
  requirement), and the best measured granted-lattice read (`0.000833333`, `404` of `444`) is
  `1.0681x` it while the census read is `1.2222x`; no corpus size to `6,737` admits and the fit
  curve peaks at `1,024`. The frame requirement is `0.064041` cells against the stage's `0.159682`
  median. The wall is stated in [EXP125_READ_WALL.md](EXP125_READ_WALL.md); the only measured target
  that admits is the column-`4` residual repair (`0.000696485`), which is a per-client fit and the
  owner's.
- A third card on the exact-frame gap or on `fourwide`'s projection margin. Both are re-derived from
  EXP-143/144/145 as transfer on one client and neither moves a gate: the projection margin sits `0.218038`
  under that client's own-row bound at the shipping frame, and the exact-frame arm misses its bar by
  `0.006238`/`0.004231` inside its own `0.010447` range (DIRECTION addendum eighty). Every mechanism that
  moves transfer is spent; the lever is the fit population.
- A release claim from the per-client column-`4` refit. The two local repairs that admit (EXP-125 section 6)
  are oracle repairs: the cells come from the label and the correction is fitted on the cells and the client
  it recovers, so EXP-037/038's rule makes it a per-client fit and never a held-out-client claim. The fork is
  taken the other way - the synthetic line closes on the readable read (DIRECTION addendum eighty-one).

## 5. How progress is counted

Five numbers, not arm counts: questions closed with a committed measurement; share of
claim-bearing runs on a declared fast basis; corpus cases and appearance families; days from
question to decisive instrument; and the milestone gate's cost.

## 6. What would change the plan

- **If a later ceiling measurement puts the interval's lower bound above the usability bar**, this
  page's section 3 reading flips to the pivot: the honest product becomes the coverage/abstention
  report and Steps 1-2 are reframed. The rule for that reading is stated in the receipt's `verdict`
  block, so the flip is arithmetic, not opinion.
- **If held-out-client generalization fails at the scale Step 1 admits**, the release gate is out of
  reach for this architecture family and Step 4b is the deliverable, with the denominator that
  killed it.
- **If a canonicalizer reaches the instrument's accuracy on held-out clients**, the same paired read
  is repeated at *its* lattice: EXP-029's `0.899` reproducing there exits Step 2 and admits Steps 3-4.
  If it falls away, the read at a correct lattice is the wall and [EXACTNESS_ARITHMETIC](EXACTNESS_ARITHMETIC.md)
  says what it must reach (`<= 0.17%` per-cell for `20/28` exact, `<= 0.026%` for the release gate).
- **If `corpus_audit` stops reporting `corpus-valid`**, every model number upstream is void until it
  is fixed; the gate is a precondition, not a report.

## 7. Relationship to the other documents

- **Amends** [DIRECTION.md](DIRECTION.md) section 9: the phase table there remains the long-run
  framing; this page says which phase is being worked and what decides it.
- **Supersedes** [DECISION_AUDIT.md](DECISION_AUDIT.md) section 4 as the *ordering* of the named
  next instruments. That list's pricing and its reasoning stay as the record; this page is the
  current order and adds the ceiling that was cheapest.
- **Leaves unchanged**: [CORE_GOALS.md](CORE_GOALS.md) gates, [COMPUTE.md](COMPUTE.md) limits and
  change tiers, [SPACE_PLAN.md](SPACE_PLAN.md), [EXPERIMENT_CARDS.md](EXPERIMENT_CARDS.md) and every
  [BUG_LOG.md](BUG_LOG.md) entry. Those pages are the policy, the register and the record; this one
  is the sequence.

**Next step (n), 2026-12-11 - panel detection, refused at admission on its pilot.** EXP-165's closing line names the
step that turns a granted box into a predicted one. A frame-only read-out - the queue slots as a column of equal-width
fills at one even stride, the hold slot as the fill of that width at the queue's top - recovered the granted slot boxes
at IoU `0.90` on two of the six clients and missed on four, because each slot's fill sits inside its own outline and
is mixed per palette, so its component is not the slot rectangle. No card was registered, no receipt written and no
figure claimed (DIRECTION addendum ninety-three). The next card detects the slot's **border** line pair instead.

**Step (n), 2026-12-11 - panel detection measured: `slots-fails`, with one held-out client recovered.** EXP-166 ran the
frame-only read of the slot boxes EXP-164 and EXP-165 were granted. `blueprint` is recovered (`0.983333` of queue slots,
`0.983333` of hold slots, `0.966667` of empty-hold slots, mean IoU `0.944931`), `fourwide` is detected short (mean IoU
`0.722733`, fill inset `[2, 0, 3, 0.5]` pixels) and `fourtris` returns no column on `44` of `60` boards; content counts
never agree; the control scores `0` everywhere. No claim is met, so the granted box stays a ceiling on two of three
held-out clients (DIRECTION addendum ninety-four, report `docs/exp166-panel-detection.json`). The next card reads the
slot's **outline** line pair.

**Step (o), 2026-12-11 - the outline read is measured and refused: `outline-fails`.** EXP-167 read the slot boxes from the
frame's thin line pairs instead of the fill: `blueprint` `0.108333` of `240` queue slots, `fourwide` `0` of `180`,
`fourtris` no stack on `60` of `60` boards (`0` of `300` slots), all four claims refused, control `0.0`. The granted
slot's top edge measures a median step of `5.0`-`28.667` grey levels, so the line is present and the read is the part that
fails; the nearest correct boxes reach IoU `0.947734`, so selection and closure are the binding error. The next card reads
the panel column's **periodicity** at the slot stride (DIRECTION addendum ninety-five, report
`docs/exp167-outline-slots.json`).


**Current step, 2026-12-13 (v) - the panel box is a domain defect and a mechanism defect, both now measured.** EXP-171
left the hold read at `7`/`13`/`3` boards a held-out client at the box the shipped search returns. EXP-175 took that box
apart: the truth is outside the scanned domain on **`120` of `120`** held-out boards, on the x range and on the icon size
at once, and the search's box has IoU `0.0` with the truth on every board; a whole-frame scan over the same trained
classifier then recovers `2` of `120` boxes and names `-0.016667` pooled against the shipped hold term, because the
classifier resamples every crop and is scale-blind and identity-blind. So no window, tolerance or re-weighting reaches
the panel, and the step that follows is a **learned box read** with global context - a card decision under
[AGENTS.md](../AGENTS.md) *Decision rights*, priced in DIRECTION addendum one hundred and four section 5, with the truth
already in `meta["layout"]` and no new corpus needed. `src/` is untouched and no gate, threshold or claim moves
(V-393, `docs/exp175-panel-box.json`).

**Current step, 2026-12-13 (vi) - the box object is closed on three mechanisms; the next term is a detector's score.**
EXP-176 fitted a convolutional read of the whole prepared frame (`learned-box-fails`: hold panel `40` of `40` on
`blueprint`, `0` of `40` on `fourtris` and `0` of `40` on `fourwide`, `0` of `30` on both held-out layout clients,
`+0.050000` pooled) and EXP-178 gave the shipped ranking a domain in cells of the read's own lattice
(`units-necessary-not-sufficient`: the truth is inside the candidate set on **`120` of `120`** boards, is the search's
first choice on `0` of `120`, and sits at a median rank of **`9,560` of `10,350`**, while the oracle read names `40` of
`40` a client at the declared slot). EXP-177's disclosed pilot gives the reason: the classifier answers the true slot at
`0.99` and a background crop at `1.0`, so it cannot order slots at all. The step that follows is a **slot detector with
its own target** - a score trained to separate an icon slot from its panel background and its neighbours - on
board-relative geometry at the read's own lattice, with EXP-176's and EXP-178's blocks, bars and gates reused unchanged
(DIRECTION addendum one hundred and five). No re-weighting of the packaged classifier is admitted. `src/` is untouched
and no gate, threshold or claim moves (`docs/exp176-panel-box.json`, `docs/exp178-cell-domain.json`).

**Current step, 2026-12-13 (vii) - the detector is measured and refused; the next term is the slot's role, not its box.**
EXP-179/EXP-180 built the score addendum one hundred and five priced: `14,081` parameters over a `16` by `32` grey crop,
the domain in EXP-178's cells, target "a declared slot", threshold `0.5`, greedy suppression, identity by structure, named
by EXP-170's read. Every claim is refused (`detector-fails`, six gates green): hold top1 `0.750`/`0.050`/`0.850` on
`fourtris`/`fourwide`/`blueprint`, queue `7` of `240` slots pooled, hold naming pooled `0.450` against the shipped
`0.150000`, and the two never-fitted layouts `0` of `24` on the hold box while accepting `0.370` of their slots. The box
is no longer the binding term; the **target's single positive class** is, because it makes the score role-blind - a hold
slot and a queue slot are the same label, so identity rests entirely on a structure rule that needs a clean hold column.
The next card reuses this domain, crop, search and read with the target split into hold / first queue / later queue, and
reuses EXP-176's and EXP-178's populations, bars and gates unchanged (DIRECTION addendum one hundred and six). No box
model and no re-weighting of the packaged classifier is admitted. `src/` is untouched, `0.455638` stays deployed and
`0.540030` banked (`docs/exp180-slot-detector.json`).

**Current step, 2026-12-13 (viii) - the role split is measured and refused; threshold and grid are the next terms.**
EXP-181 kept EXP-179's domain, crop, refinement, suppression, naming and block and split the target into
`background`/`hold`/`first_queue`/`later_queue`. All five claims are refused (`role-fails`, seven gates green): hold box
`0.536` on the fitted layouts against EXP-180's `0.839`, `0.200` `fourtris`, `0.000` `fourwide`, `0` of `24` on the two
never-fitted layouts; queue `0.031`/`0.020`/`0.000`/`0.028`/`0.208`; first queue `0.000` on six of seven fitted layouts;
pooled naming `0.0833` against the shipped `0.150000`. The cheap diagnostic localises the loss: the score prefers `hold`
at the declared slot on `50` of `56` fitted boards and on `23` of `24` never-fitted ones, but accepts the box on `30` of
`56` and `0` of `24`, because a four-way softmax is read against EXP-179's two-way `0.5` accept bar; and it prefers
`first_queue` on `0` of `240` boards anywhere, so that class is starved by its `218` crops against `800`. The next card
reads the accept threshold and the candidate grid with this diagnostic, on the same block, and does not split the target
again (DIRECTION addendum one hundred and seven, `docs/exp181-role-slots.json`).

**Current step, 2026-12-13 (ix) - threshold and grid are spent; the crop's side prior is the next term.** EXP-182
re-reads EXP-181's fitted head with no refit (the cache is checked against EXP-181's counts and loss as a gate) at seven
accept thresholds and two grids, calibrating on the seven fitted layouts only. All five claims are refused
(`threshold-fails`, six gates green): the fitted-layout hold share is `0.536` at **every** threshold from `0.20` to
`0.50` and `fourtris` `0.200`, while `fourwide`, `minimal_light_v4` and `custom_tile_v4` stay `0.000` at every value; the
dense grid is worse (`0.482`); queue `0.062` fitted and first queue `0.018`; pooled naming `0.0833`. The card's cheapest
instrument names what is left: the strongest `hold` box is on the declared slot on `27` of `56` fitted boards but on
`0` of `24` never-fitted ones, where it sits a median `22.7` cells horizontally away at a mean probability of `0.95`, so
the head carries the fit population's **side of the board** rather than the crop's role. The next card declares that side
as an input the score can read; no accept-rule or grid card is admitted again on this head (DIRECTION addendum one
hundred and eight, `docs/exp182-accept-calibration.json`).

**Current step, 2026-12-14 (x) - the side is spent as a feature; the box's extent is the next term.** EXP-183 gave the
four-outcome head the candidate's own side as one extra input (`Linear(33, 4)`, `14,184` parameters) on EXP-181's crop,
domain, refinement, suppression, label scheme, populations and seeds, with EXP-182's measurement unchanged, and reads
**`side-fails`**: seven gates green, not void, none of the five claims met. It worked where the renderer is the fit's -
fitted hold `0.536 -> 0.679`, queue `0.062 -> 0.179`, first queue `0.018 -> 0.232`, naming `0.375 -> 0.607`, `fourtris`
hold `0.200 -> 0.450` with its median horizontal offset `22.7 -> 0.10` cells and `fourwide` `0.11` - and not where it is
not: the pooled median offset over the two never-fitted layouts is `24.09` cells, not smaller than `22.7`, with
`minimal_light_v4` `27.72` and `custom_tile_v4` `22.89` cells to the left of the slot at probability `0.999`-`1.000` and
`0` of `24` boards reaching IoU `0.5`. Pooled naming `0.3833` stays below `0.455638`, so nothing wires in. The named
obstacles are two: `fourwide`'s hold slot, where the box is on the slot (median `dx` `0.11`) and its **extent** is wrong
at IoU `0.16`-`0.31`, and the two layouts' panel **left of the playfield**, a renderer-appearance term. The next card is a
**scale search** on the accepted box, priced against `fourwide`'s measured extent error; no threshold, grid or side card
is admitted again (DIRECTION addendum one hundred and nine, `docs/exp183-side-channel.json`).

**Current step, 2026-12-14 (xi) - a dimension the head never learned cannot be searched afterwards.** EXP-184 priced
EXP-183's extent obstacle with a probe (the accepted `fourwide` box keeps the slot's aspect and is short by a median
linear `2.00`) and then swept a scale set on the same head with no refit: **`scale-fails`**, seven gates green, none of
the five claims met. Fitted hold `0.679 -> 0.464`, `fourtris` hold `0.450 -> 0.200`, pooled naming
`0.3833 -> 0.1833`, accept rate up (`1.80 -> 2.71`), `fourwide` at IoU `0.5` on `0` of `20` boards at every threshold
(`docs/exp184-scale-search.json`). The next card puts the extent into the **fit** itself - boxes at several scale factors
with the slot's own size as the label - because a post-hoc search over an unlearned dimension is measurably worse than
leaving it fixed (DIRECTION addendum one hundred and ten).

**Current step, 2026-12-14 (xii) - the pool's window is the obstacle, and the next card is a domain card.** EXP-185 read
the unmodified head on all `164` boards and measured the candidate pool rather than searching it: best IoU with the true
hold slot `0.734` on the fitted layouts, `0.678` on the held-out real-match clients, and **`0.000` on
`minimal_light_v4` and `custom_tile_v4`** (`0` of `24` boards), where the confident box lands on a declared queue slot on
`18` of `24` boards `22.9`-`27.7` cells away. Verdict **`pool-ceiling`**, the arm **none**, pooled offset `24.09` cells
against `22.7`, pooled naming `0.3833` against `0.455638`, every claim refused (`docs/exp185-pool-diagnostic.json`). The
next card is a **domain** card: declare the hold panel's window from the playfield's rectangle and the layouts' declared
panel offsets so the panel is inside the pool, then re-ask the score unchanged (DIRECTION addendum one hundred and
eleven).

**Current step, 2026-12-14 (xiii) - the panel is in the pool, the score does not pick it, and the geometry family is
closed.** EXP-186 declared the candidate window from the playfield and the frame (columns `0` to the frame edge, rows `-5`
to the frame bottom, step and icon ladder unchanged) and read the same `164` boards: the two never-fitted layouts' best
pool IoU rose from `0.000` to `0.658` and `0.819` (met on `24` of `24`), and their hold share stayed **`0.000`** with the
true slot at a median rank of `504.5` and `2392`. The fitted layouts regressed `0.679 -> 0.518`, pooled naming fell to
`0.3667` against `0.455638`, the pooled offset rose to `25.38` cells against `22.7`, and the determination is
**`window-fails`**. The card's kill rule fired: this candidate-crop geometry family is exhausted, and the next card reads
the panel band as a whole instead of scoring single crop candidates (DIRECTION addendum one hundred and twelve).

**Current step, 2026-12-14 (xiv) - the panel's column is determined and its row is not, so the rectangle family closes.**
EXP-187 predicted the hold panel from the playfield rectangle, the pitch and the declared panel offsets fitted on the seven
fitted layouts, and read the same `164` boards. The column lands within `0.12`, `0.14` and `0.71` cells on the fitted
layouts, the held-out real-match clients and the two never-fitted layouts, against `22.7` cells for the deployed read; the
row lands within `0.05` cells on the fitted layouts and `1.99`-`4.67` elsewhere against a panel `1.17` cells tall. The
predicted rectangle's IoU share is `0.000` on all four bar clients; its naming agreement is `0.167`-`0.300` there and
`0.339` on the fitted layouts against the deployed path's `0.446`, pooled `0.200` against the deployed pooled score
`0.455638`, and the determination is **`rectangle-fails`** by the card's rule. The card's kill clause fired: this panel-localization family
is closed, and the next binding obstacle is the panel's row, an `11`-cell spread with a `0.6`-cell tolerance that the frame
and the lattice do not carry (DIRECTION addendum one hundred and thirteen).

