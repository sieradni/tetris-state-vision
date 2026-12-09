# Session handoff - 2026-11-28 (for a fresh session)

**Purpose.** Everything a new session needs to start on ideas rather than archaeology: what is proven,
what is closed, what the arithmetic says can and cannot reach the gate, and the ranked moves that are
still admissible. Every number here is already committed; nothing on this page is a new claim.
Read [PLAN.md](PLAN.md), [DIRECTION.md](DIRECTION.md) and [FRAME_ADMISSIBILITY.md](FRAME_ADMISSIBILITY.md)
before opening a card - this page does not override them.

## 1. The goal, and the gap that matters

Goal 6 of [CORE_GOALS.md](CORE_GOALS.md): **95% exact complete state on the readable real population**,
abstentions counted as failures, certified on the 328 held-out synthetic cases with plausibility on the
166 captures. One wrong cell out of 200 kills a board.

Since EXP-083 the gap is measured on both axes instead of inferred, and it is a **product of two terms**:

- **The read, at a perfect frame**: `79.8%`-`85.2%` of held-out boards exact (`356`-`380` of `446`, mean
  `371`) at `0.1984%`-`0.2724%` per-cell error across three declared seeds, using the committed thirty
  statistics through a `1024`-unit read-out. That is `15.2` points short of the gate at the worst seed
  with the frame error set to zero, and `356` is the bound to quote
  ([EXP089_SEEDS.md](EXP089_SEEDS.md)). EXP-083's richer statistic reads `301` of `446` at `0.3845%` and
  is superseded as the best read.
- **The frame**: `95%` of the boards that read can reach are exact only within **`0.064` cells** of the
  truth lattice, and the deterministic stage supplies a median of `0.160` with a mean of `1.954`
  ([EXP085_FRAME_REQUIREMENT.md](EXP085_FRAME_REQUIREMENT.md)). Decomposed at EXP-090 (`coupled`, control
  to `1e-6`): a perfect origin recovers `98` of the `267`-board gap (`0.2397`), a perfect basis `88`
  (`0.2022`), and because a pitch ratio `r` costs `10r` cells, `0.064` is a `~0.64%` **pitch** requirement
  the near population only just meets
  ([EXP090_FRAME_DECOMPOSITION.md](EXP090_FRAME_DECOMPOSITION.md)).

Two premises the record used to rest on are now corrected by measurement rather than by argument:
`0.54%` is a **read-out** limit, not an information ceiling (the measured `67.5%` beats the `46.3%` that
`(1 - e) ** 200` predicts at this error); and the `0.25`-cell frame bar the record has used since EXP-001
is not the gate's bar - at `0.25` cells this read is exact on `35.2%` of boards, not `95%`.

## 2. Repo state

- Head: the commit that carries this page, and the live gate below names it. Tree clean, nothing pushed (branch far ahead of `origin/main`).
- Full suite **`3214` tests `OK`** (`319.116` s test clock, `323.98` s job) at `0147ccc`,
  `git_dirty: false`, now historical: EXP-099's, EXP-100's and EXP-101's instruments landed after it. The live gate is
  the full suite at `1435814`, **`3,362` tests `OK`** (`811.920` s test clock, `818.729` s job,
  `940,724,224` B peak under a `2,048` MiB / `2,400` s declaration), `git_dirty: false`, receipt
  `runs/client-route-suite-r2-job.json` - `runs/exp110b-suite-r3-job.json` (`3,351` at `395fc1b`) is
  superseded history because this pass added `tests/test_client_route.py`, and
  `runs/client-route-suite-r1-job.json` is a stopped attempt (status `running`, no numbers: the shell's
  command cap killed its supervisor, which is named here and never counted) -
  `runs/exp108b-suite-r1-job.json` (`3,311` at `8fe3b7c`, green), `runs/exp109b-suite-r1-job.json`
  (`3,330` at `7a0e91e` and `40b8868`, `failed` on the gate check because `scripts/exp109_selection.py` landed after the receipt
  it cited) are superseded history: an instrument landed after each.
  `runs/exp108-suite-r1-job.json` (`3,306` at `b63aa9e`), `runs/exp107-suite-r1-job.json` (`3,286` at
  `2320e03`) and `runs/exp106-suite-r1-job.json` (`3,265` at `9d50c33`) are superseded history: an instrument
  landed after each, as `scripts/exp106_frame_robust.py` superseded `runs/exp104-suite-r39-job.json` (`3,248`
  at `44e54b9`). `runs/exp104-suite-r8-job.json` and
  `runs/exp104-suite-r9-job.json` (`3219` tests at `7d19cbb` and `83b1d5d`, tracked so the pairing is checkable
  from a clone) are the earlier gates; `runs/exp104-suite-r5`, `r6` and `r4` are superseded history, and
  `runs/exp104-suite-r3` is historical because it predates the gate numbers. Every earlier suite receipt is historical, because
  EXP-083's to EXP-097's instruments are code and code invalidates a cited receipt; EXP-095's first attempt
  at `1ef85cb` (`failed`) is retained as V-316, as is EXP-097's first suite attempt r1 (`runs/exp097-suite-r1-job.json`,
  `failed` in `0.372` s on a `discover -t .` argument, no numbers).
- `runs/` is ignored by design except the seven EXP-082 evidence files (`runs/exact-decode-job-r14.json`, `runs/exact-decode-job-r16.json`, `runs/exp082-audit-job-r3.json`, `runs/exp082-suite-r16-job.json`, `runs/exact-decode/read-r14.json`, `runs/exact-decode/certified-r3.json`, `runs/exp082-audit/audit-r3.json`) and the two spend-gate receipts the ruling-request record relies on (`runs/exp104-suite-r8-job.json`, `runs/exp104-suite-r9-job.json`), and the three EXP-104 scored receipts with their stage log (`runs/exp104-score-r1-job.json`, `runs/exp104-score-r2-job.json`, `runs/exp104-score-r3-job.json`, `runs/exp104-score-r3.log`), which are the record `scripts/launch_budget.py` prices a declaration against; everything else is cited by path + sha256 from committed docs. [EXP082_EXACT_DECODE.md](EXP082_EXACT_DECODE.md)
- Runner: `.venv/Scripts/python.exe scripts/run_bounded.py --memory-mib N --wall-seconds W --work-items K --receipt runs/<name>-job.json -- ".venv\\Scripts\\python.exe" <cmd>`.
  Pricing is not a flag: the declaration is priced at admission against the record its argv matches
  (`launch_budget.discover`), and a mismatch refuses with status `underpriced` and exit `126` before
  the job object exists. A command with no record starts with `launch-budget-unpriced` in its receipt,
  and `--unpriced REASON` is the only bypass, recorded as `launch-budget-bypassed`.

## 3. The number table (all committed)

| what | value | where |
|---|---|---|
| per-cell, deterministic ink read (arm A) | `0.856333`, `0/15` exact boards | `docs/PERCELL95_RESULT.md` |
| per-cell, learned reader (arm B) | `0.882667`, `0/15` | same |
| **pixel channel, granted frame, `446`-board census** | **`301`/`446` exact (`67.5%`), `0.003845` per-cell, `89,200` cells** | `docs/EXP083_PIXEL_CHANNEL.md` |
| same, `15` deciding boards | `10`/`15` exact, `0.004667` | same |
| committed `A30` / `A158` / `A158N` census exact | `34` / `60` / `301` of `446` | same |
| **`A30` through a `1024`-unit read-out, three seeds** | **`356`-`380` of `446` exact (`79.8%`-`85.2%`), `0.001984`-`0.002724`, `seed-fragile`** | `docs/EXP089_SEEDS.md` |
| same, `15` deciding boards | `14`/`15` at `0.001333`, identical counts at every seed | same |
| width ladder, one draw each | `64`/`256`/`512` = `312`/`334`/`321`; `1024` = `356`-`380` across seeds, so the `512` dip is inside seed noise | `docs/EXP088_CAPACITY.md` |
| **frame requirement** | **`d_95 = 0.064041` cells** (median `0.0`; `64`/`301` exact only at `t = 1`) | `docs/EXP085_FRAME_REQUIREMENT.md` |
| deterministic stage displacement, same boards | mean `1.954009`, median `0.159682`, `p95` `7.950348`, max `19.810`; `34`/`446` exact | same |
| queue / hold | board `0/15`, queue `0/12`, hold `0/15`; certified hold `1/25` | `docs/fullparse-read-r1.json` |
| certified instrument read (deterministic, granted frame) | `0` errors / `2,986` cells, `28/28` exact | `docs/EXP080_CERTIFIED_INSTRUMENT_READ.md` |
| same instrument, recovered frame | `2` errors, `27/28` exact at `1.911` cells, `accepted: false` | same |
| **frame decomposition** | perfect origin `98`/`446` (`0.2397` of gap), perfect basis `88`/`446` (`0.2022`), `coupled` | `docs/EXP090_FRAME_DECOMPOSITION.md` |
| frame regimes | `251` boards within `0.25` cells, `abs(pitch_u)` p50 `0.65%`, none `>5%`; `195` beyond, median offset `1.09345` cells, `50.8%` pitch `>5%`, `145` exact at truth | same |
| **joint frame map, refused** | `0`/`446` exact at `16.458035` cells (`0.229518` per-cell) against the stage's `34`/`1.954009`; only `95` of `1,535` fit targets outside the widened bound | `docs/EXP095_FRAME_REGRESSION.md` |
| **discrete grid frame, grid-refused** | selector `34`/`446` at `2.538938` cells (exact set identical to the stage); oracle ceiling `195`/`446` at `K=1535` | `docs/EXP096_GRID_FRAME.md` |
| **confidence signal, margin-partial** | `55`/`446` at `1.977482` cells (+21 over the stage, all near); `69` boards had an exact candidate, `1` of `195` far | `docs/EXP097_MARGIN_SELECT.md` |
| **confidence over `64` classes, margin-refused** | `55`/`446` at `2.313404` cells (`+21` over the stage, no change over EXP-097); set ceiling `69`, `1` far | `docs/EXP098_ALPHABET_MARGIN.md` |
| **confidence over `1536` rows, margin-refused** | `3`/`446` at `7.635197` cells (`-31` against the stage); ceiling `283`, `38` far, nearest row `195` | `docs/EXP099_ROWSET_MARGIN.md` |
| **content decision over `1536` rows, content-refused** | `0`/`446` at `24.333734` cells (`34` boards below the stage); the argmin is the prior's `0.5`-binarisation, fill `0.069821` | `docs/EXP100_PRIOR_CONTENT.md` |
| **prediction vs observation over `1536` rows, pixel-refused** | `2`/`446` at `8.840716` cells (`-32` against the stage); chosen agreement `10.153415` against the stage's `6.202085` | `docs/EXP101_CELL_AGREEMENT.md` |
| **exact support decode on the reachable census, read-partial** | `315`/`444` at error `0.003502` against the thresholded read's `0.003851` (`+15`); `15` recovered, `0` broken; ceiling `444` of `446` | `docs/EXP102_SUPPORT_DECODE.md` |
| **enlarged fit with the exact decode, read103b-unadmitted** | `398`/`444` at error `0.000968` against the committed decode's `0.003502` (`+83`); fit `1,535` boards vs `192` | `docs/EXP103_ENLARGED_FIT.md` |
| **enlarged read at `1,024` groups, `exp111-indeterminate`** | `404`/`444` at error `0.000833333`, clustered interval `[0.000564330, 0.001131243]` over `200` states - covers the `0.000870657` requirement, so not admitted; frozen-read control `34`/`446` stage, `301`/`446` granted | `docs/EXP111_ADMISSION.md` |
| **census accounting** | `446` rows = `444` representable + `2` unsupported truths, one of them granted-exact: control `34`/`444` stage, **`300`/`444` granted** (`34`/`446`, `301`/`446`); per client rows `146`/`150`/`150`, representable `145`/`149`/`150` | `docs/EXP108B_POPULATION.md` |
| **full covariate set, closed** | `covariate-trades`: `G5` (26 covariates incl. grid-line spread and R/G/B/luma/saturation/hue) `0`/`8`/`8` exact of `444` against stage `0`/`10`/`24`, so dark `10 -> 8` and light `24 -> 8`; `hue_sin` separates the mobile pair by `20.778` pooled sd yet they want opposite axes, and `G5` fits its 30 boards at `0.633` training accuracy | `docs/EXP110_COVARIATES.md` |
| **per-client rule, oracle** | `P` `2`/`15`/`43` is chosen on the `444` scored rows - `+2`/`+5`/`+19` over identity and `1`/`5`/`10` over the second-best pair - and the three scored clients are the whole development pool, so the rule cannot be fitted for the clients it scores | `docs/DIRECTION.md` addendum 59 |
| **selection from geometry, closed** | `selection-trades`: `G` `0`/`2`/`3` exact of `444` against stage `0`/`10`/`24`, so dark `10 -> 2` and light `24 -> 3`; `S` replicates EXP-108b (`2`/`2`/`44`, decoded `6`/`6`/`77`); label-chosen `P` holds `2`/`15`/`43`. Governing pass `EXP-109b` at `b4d2da2` (`1,793.017` s, `2,884,296,704` B, clean), which reproduces the first pass on all `446` rows | `docs/EXP109_SELECTION.md` |
| **basis-spanning family, refused** | `basis-inert`: reach `2` of `145` at `36` placements; selector `2` of `145` but **`mobile_dark_v4` `10 -> 2`**, so the no-regression clause refuses; `mobile_light_v4` `24 -> 43` under `both-axes` at the stage origin | `docs/EXP108_BASIS_SPAN.md` |
| **exactness radius** | `106`/`76`/`5`/`0`/`0` exact at `0`/`0.03`/`0.06`/`0.12`/`0.25` cells (tail client); `150`/`144`/`28`/`0`/`0` on `mobile_light_v4` | same |
| **tail client, refused** | `tail-inert`: reach `0` of `145` under `13` single-axis placements; selector `0` of `145` at `0.259517` against the stage's `0.228310`, and `10 -> 8` / `24 -> 22` on the control clients | `docs/EXP107_TAIL_CLIENT.md` |
| **tail client's cause** | pitch error median **`1.8645%`** (`p95` `52.00%`), rotation `0.0` deg, `27` of `146` inside the `0.6%` band; `106` of `145` read exactly at the truth | same |
| **frame-robust read, refused** | `frame-robust-inert`: stage `32`/`444` at `0.128682` against the control's `34` at `0.126599`; granted `230` at `0.010878` against `300` at `0.003851`; curve flat beyond `0.25` cells, `0` far boards exact in any arm | `docs/EXP106_FRAME_ROBUST.md` |
| **stage frame by held-out client** | median `console_tv_v4` **`1.454949`** (`15`/`145` near) vs `mobile_dark_v4` `0.089890` (`131`/`149`) and `mobile_light_v4` `0.124082` (`104`/`150`) | same |
| frame cost | `0.2176` s/board (`88%` = `detect_box`) | `runs/frame_cost/timing.json` |
| runtime wall | `2.300%` union per-cell error, `26.417x` the gate's support requirement | `docs/EXP075_WALL_RECEIPT.md` |

**Read these together:** the frame is not uniformly bad - `mobile_dark_v4` sits at `0.089714` and
`mobile_light_v4` at `0.124082` median while `console_tv_v4` is at `1.453517` and contributes almost all
of the mean. The frame's problem is a **tail plus a last eighth of a cell**, not a global accuracy
programme.

## 4. Closed lines - do not spend here again

- Registration search: EXP-010/011/012/013 (`basin-escape` reads, control-invalid re-ranking).
- Lattice/canonicalizer *students*: EXP-031 to EXP-039; the deterministic stage is the standing frame and
  `detect_box` dominates its cost. (What is *not* closed is repricing the stage against `0.064` cells -
  see move A.)
- Occupancy-head capacity and the `3x3` statistic line: EXP-040/046/047/048, EXP-078, EXP-079. **Closed by
  measurement at EXP-083**: a richer statistic with a non-linear read-out reads `301` of `446` where the
  committed thirty statistics read `34`, so capacity and the linear read-out were both real limits - do
  not re-argue that the pixels are the limit, and do not re-run a linear read of a richer statistic
  (`A158` was `0.032276`, *worse* than `A30`'s `0.024865`). The capacity axis is closed at EXP-089 as
  well: three seeds at width `1024` read `356`-`380` of `446`, so no width or seed figure outside that
  range may be cited.
- Exact decoder: EXP-082 (`98`/`446` certified at `0.0871%` support). The DP is not the binding term.
- Queue/hold read-out taps and the column read-out tap: EXP-077 (`0.744620` vs `0.756720`), refused.
- Single-factor frame repair: EXP-090 (`coupled`; a perfect origin is `0.2397` of the gap and a perfect
  basis `0.2022`, with `10` and `19` of the `195` far boards). Only a joint per-board estimate that can
  change grid remains admissible.
- The joint per-board frame map: EXP-095 (`joint-refused`, control exact, `0` of `446` at `16.458035`
  cells against the stage's `34`/`1.954009`, `0` of `251` near boards exact, and only `95` of `1,535` fit
  targets outside the bound it widened). A continuous pooled map from the `192` px canvas is refused, so
  another clip, seed or step count on it is closed.
- The discrete grid frame: EXP-096 (`grid-refused`, control exact, the `64`-class selector `34` of `446`
  at `2.538938` cells with the stage's exact set board for board). The
  alphabet was not the limit - under a truth-chosen class the declared sizes read
  `34`, `67`, `49`, `195` of `446` up to the full
  `1536`-class population alphabet - so a bigger alphabet or a longer schedule on this
  selector is closed, and the open object is the decision signal.
- The confidence signal: EXP-097 (`margin-partial`, control exact, `55` of `446`, `+21` over the
  stage, all of it near: `55` near and `0` far). It ranks -
  mean margin `11.498178` on exact candidates against `8.749408` on wrong ones - but the
  eight-candidate set carries an exact lattice for only `1` of the `195` far
  boards, so reach, not the statistic, is the bound; the priced next step is the same statistic over the
  full `64`-class alphabet (`~2649` s, no fit).
- The whole alphabet: EXP-098 (`margin-refused`, `55` of `446`, `+21` over the stage and no change over
  EXP-097, `55` near / `0` far). It measured the `64`-class ceiling directly at **`69` of `446`** boards,
  with `1` far board carrying an exact class - the medoids cannot reach the far population.
- Every training lattice: EXP-099 (`margin-refused`, `3` of `446`, `-31` against the stage). Reading
  all `1536` rows measured this alphabet's ceiling at **`283` of `446`** boards
  (`38` of `195` far) with the nearest-row arm at `195`, so coverage is
  real; the margin choice then collapses to `3` at
  `7.635197` cells, never choosing identity and landing more than `2`
  cells off on `0.969` of boards, because an off-board lattice predicts an empty grid with very
  large logits.
- The content decision: EXP-100 (`content-refused`, `0` of `446`, `34` against the stage,
  `0` near / `0` far). Scoring each candidate's predicted
  occupancy against one training-split prior uses no `|logit|` and is the mirror of EXP-099's failure: a
  thresholded prediction is binary, so the mean-absolute optimum against a prior of mean `0.146823` is
  its `0.5`-binarisation, fill `0.069821` against the boards' `0.207960`, and the criterion
  selects emptiness by construction. Reach re-measured exactly at `283` of `446`
  (`38` far) with the nearest row at `195`.
- The pixel-agreement decision: EXP-101 (`pixel-refused`, `2` of `446`, `-32` against
  the stage, `2` near / `0` far). Judging each candidate's
  predicted row against the board's own pixels at that candidate's cells is the first signal that reads
  evidence the candidate's output does not contain: chosen agreement `10.153415` against the stage's
  own `6.202085`. It still does not move the stage - `1.000` candidates tie at best on an
  average board (max `1`) and it prefers denser predictions than the truth (`0.224462`
  against `0.207960`) - so ranking the alphabet is closed at every arm tried since EXP-096.
- The read's output rule: EXP-102 voided itself (`2` census truths
  outside the support invariant), EXP-102b re-registered on the `444` reachable boards and read
  `read-partial` - `315` against the thresholded `300` (`+15`), error `0.003502` against
  `0.003851`, `15` recovered and `0` broken, with the decode proven exact on every reachable
  board. It is the first read-side lever that moves the read; it takes a `0.224` share of the distance
  to the committed requirement.
- The fit population: EXP-103b measured `398` at `0.000968` against the
  committed decode's `315` at `0.003502` (`+83`) on
  `1,535` training-split boards, but the record carries it as **`read103b-unadmitted`**: the
  mandate required the stage control `34/446`, the arm read `42`, and the replacement control was
  chosen after the number was known ([EXP103_ADJUDICATION.md](EXP103_ADJUDICATION.md)). The stage arm is the
  scored read and is read-dependent; no future card may use it as a control. The enlargement is a card parameter
  under the decision rights ([RULING_REQUEST_STAGE_CONTROL.md](RULING_REQUEST_STAGE_CONTROL.md)), and EXP-111
  decided it: `404` of `444` at `0.000833333`, clustered interval `[0.000564330, 0.001131243]` over `200`
  states, **not admitted** ([EXP111_ADMISSION.md](EXP111_ADMISSION.md)).
- **A discrete basis-spanning family: EXP-108** (`basis-inert`, reach `2` of `145`, selector regressing
  `mobile_dark_v4` `10 -> 2`). The scale is the right term - `mobile_light_v4` `24 -> 43`, `mobile_dark_v4`
  `10 -> 15`, tail error `0.228310 -> 0.164897` at the stage origin - but exactness is a threshold at
  `0.03`-`0.06` cells and the admitted rung is `0.6`, so the bound is candidate count, not axis choice. No
  larger discrete family; the clients want opposite axes, so an unconditioned selector is structurally unsafe.
- **A translation ladder at the tail client: EXP-107** (`tail-inert`, reach `0` of `145`, control exact). The
  client's board is determinable (`106` of `145` exact at the granted lattice) and its stage error is a **pitch**
  error (median `1.8645%`, rotation `0.0` degrees, `27` of `146` inside the `0.6%` band), so no origin shift can
  align it: the `27` in-band boards and the `15` boards within half a cell all reach `0`. Do not re-open the
  information question for this client, and do not run another translation ladder. A basis-spanning candidate
  set (pitch crossed with a two-dimensional origin) is the open object and is a new card.
- **Frame robustness at the read's input: EXP-106** (`frame-robust-inert`, control exact on `446` boards).
  Training the read-out inside the measured band (`0.35` cell, `0.6%` pitch) flattens the error curve beyond
  a quarter cell and still reads `32` of `444` at the stage frame against the control's `34`, at `2.8x` the
  granted error. The endpoint's error is a whole-cell tail (`p95` `7.95` cells, `194` far boards, `0` exact in
  any arm), not the fraction of a cell a sub-cell band can reach. Do not re-run invariance training at this
  population, and do not widen the band: above half a cell it samples a neighbour's cell under this cell's label.
  The refusal is scoped to the committed `192`-board read; a card at the enlarged `6,138`-board read would be new
  work with `4x` the feature cost, and its cause would still not be the read.
- **A per-client product claim: addendum fifty-nine.** The only arm that holds every client (`P`, `2`/`15`/`43`) picks its pitch pair on the same `444` scored rows it is counted against, and the three scored clients are the whole development pool, which shares no spec and no board block with training, so identity at inference would still leave the rule without a labelled source. It is an oracle, not a transferable gain; `tests/test_client_route.py` recomputes the table from the committed report.
- Re-issue requirement: retired (`docs/REISSUE_REPRICING.md`); one reasoned allowance entry, no
  artifact rewriting, no hand-edited digests.

## 5. What is genuinely open

| # | Move | Cost | Why it is the best next idea |
|---|---|---|---|
| A | **Joint per-board frame estimate, with a grid decision** - EXP-090 refuses translation-only and basis-only repair (`98`/`88` of `446`, `0.2397`/`0.2022` of the gap) and finds a wrong-grid regime on `50.8%` of the `195` boards beyond `0.25` cells; the ceiling is the granted `301`, and `145` of those `195` are readable. Price it against `d_95 = 0.064` and answer EXP-013/EXP-039's refused candidate-selection ancestors. | ~1 pass, CPU | The largest term, now with a measured mechanism instead of a tail metaphor: a joint estimate plus a discrete grid choice, which no earlier arm tested. **Built and refused at EXP-095** (`0` of `446` at `16.458035` cells, with `95` of `1,535` fit targets outside the widened bound), so what remains of A is a discrete grid decision, not another pooled map. |
| B | **Read from `83%` to `95%` at a perfect frame** - needs a `2.6x`-`3.1x` reduction to the `0.0871%` support requirement, which the exact decoder already tolerates (EXP-082). Two levers remain: constrained decoding, and a larger fit population (`38,400` cells is what limits a `1024`-unit net). The attribution question is closed - EXP-086 to EXP-089 show the read-out and capacity were the limits, the statistic was not, and width is now seed-bound. | ~1 pass | The only read-side lever whose predicted effect is not bounded away from the gate. |
| C | **Queue/hold crop-and-classify** - deterministic read of the queue strip and hold panel (palette/template match) against committed labels. | ~1 day, no fit | Queue is `0` and hold is `0.04`; the learned head reads the active piece. Panel geometry is fixed and labels exist. |
| D | **Owner decisions** - the `166` captures (`0/166` admissible; no labels exist, permission not compute) have no answer; the product frame was admitted `2026-11-29` (the stage, at `1.695097` cells), and its number is still a measured null. The enlargement is **not** an owner decision: settled `2026-11-29`, its size is a card parameter, and `EXP-111` takes it at `1,024` groups. | owner | The captures block Step 3a, and the frame admits a card rather than a product claim. |

Recommended sequence: **the enlargement is decided, and it is not admitted.** Settled `2026-11-29`, the census
construction is approved, the frozen-read control needs no approval because it is stricter, and the **size is a
card parameter** ([RULING_REQUEST_STAGE_CONTROL.md](RULING_REQUEST_STAGE_CONTROL.md)); `EXP-111` took it at
`1,024` groups and read `404` of `444` at `0.000833333`, clustered interval
`[0.000564330, 0.001131243]` over `200` census states. That interval covers the `0.000870657` requirement, so
by the card's rule the read is **`exp111-indeterminate`** - not admitted, and not a miss: the point is under
the requirement and the interval is too wide to exclude it
([EXP111_ADMISSION.md](EXP111_ADMISSION.md)). EXP-103b's own pass stays `read103b-unadmitted` as a pass, since
its replacement control was chosen after its number was known; the stage arm remains read-dependent, which is
why the control is a frozen-read refit (`~184` s per run) and not the stage arm. The next instrument is
variance - more census states at a pre-registered cluster count - not a larger fit population. **EXP-112**
ran exactly that and reads `exp112-unresolved`: on all `1,728` held-out states the point is `0.000953568`,
the interval `[0.000849379, 0.001061330]` still covers the requirement, the half-width is `0.000106`
(`0.3745x` EXP-111's), and `2,824` states would be needed to separate the gap against the `1,728` that exist
([EXP112_VARIANCE.md](EXP112_VARIANCE.md)). The same pass shows the first `200` states were easier than the
pool by about `0.00012` per cell, so a subset census of this split overstates the read. **EXP-113** settled the
`1,348` rows EXP-112 excluded, by execution rather than by argument: those rows carry no labelled cell at all
(the census is bimodal, `1,348` at `0` and `3,836` at `200`), the committed decoder's frontier is bounded
(`34,507` profiles, terminated on `12/12` real boards) and the memory fault was the backtrack trace; every one of
the `5,184` rows is now classified with zero unexplained, and the interval re-runs unchanged
([EXP113_BOUNDARY.md](EXP113_BOUNDARY.md)). **EXP-115** priced the route that was left open: the declared
non-training corpus is `2,304` states, resampling all of them still covers the requirement
(`[0.000865123, 0.001046037]`, by `5.5e-6`), and `n*` is `2,699`-`2,824`, so the states route is `395`-`520`
states short of what any allocation inside the declared block can buy - `exp115-corpus-cannot-decide`
([EXP115_CEILING.md](EXP115_CEILING.md)). **EXP-116** then closed that route by arithmetic rather than by
purchase: the rule reads the interval's **upper** bound, so admission at `n` requires
`point <= 0.000870657 - half_width(n)` - `0.000764682` at `1,728`, `0.000816370` at `6,737` - which with the point
at `0.000953568` is a read `19.8084%` better at development's `1,728` states and `18.1810%` at the declared `2,304` (`8.6948%` at any corpus). `admits_at` is empty at
every size, the states a larger corpus adds would have to read `0.000622`-`0.000842` for the combined point to
reach the bar, and the measured interval at `2,699` still covers by `1.5e-6`, so `n*` is a lower bound on the
deciding size - `exp116-corpus-cannot-admit` ([EXP116_ADMISSION_REACH.md](EXP116_ADMISSION_REACH.md)). **EXP-117** then turned that gap into cells and found them local: the requirement admits `663` of the `727` wrong cells (`762,400` cells over `3,812` boards), so **`64` cells** - `8.8%` of the errors - separate the read from the point, and the census puts them in the floor rows `0`-`4` (`446`, `61.3%`), the middle columns `3`-`7` (`593`, `81.6%`) and column `4` alone (`196`, `27.0%`), on `405` of `3,812` boards at `1.795` cells each, with `97.66%` in the lowest `|margin|` quartile - `exp117-residual-local` ([EXP117_CELL_RESIDUAL.md](EXP117_CELL_RESIDUAL.md)). **EXP-118** then conditioned the same errors on their truth class and found the `64`-cell address is not the floor's density but the read's: under the population's two measured class rates the floor keeps an excess of `184.42` cells (`2.882x` the gap) and column `4` alone `126.22` (`1.972x`), with the floor's class rates equal (`0.002340` on both), no row reaching the gap (`52.02` at the largest) and `184` of column `4`'s `196` errors on **empty** cells - **`exp118-residual-read`** ([docs/EXP118_TRUTH_CONDITIONED.md](docs/EXP118_TRUTH_CONDITIONED.md)). **EXP-119** then asked whether that address is one client's own and, dividing each client's calibration out, found the phantom preference in **both** carrying clients (`4.3555` `[4.0267, 4.6963]` and `3.6994` `[2.4835, 4.7994]`, both above `1`, on identical column support `3`-`6`) while their ratio `1.1774` `[0.9016, 1.7659]` spans the declared `[0.6667, 1.5000]` band - **`exp119-cannot-separate`**, with `mobile_dark_v4`'s column-`4` phantom count needing `27` instead of `15` under a labelled `1/sqrt(n)` model ([docs/EXP119_PHANTOM_SHARED.md](docs/EXP119_PHANTOM_SHARED.md)). The frame ruling was approved the same day, which admits a card
against the stage frame and no product number, and the `166` captures (`0/166` admissible) still have no answer.

These are the ruling's prices, not a suite result: the record's spend gate is
`runs/exp104-suite-r8-job.json` at `7d19cbb`, with `runs/exp104-suite-r9-job.json` at `83b1d5d`
covering the commits between that run and this text.

## 6. Invariants a new session must not break

1. **Rule before numbers.** A card's rule commits first; any clarification is an appended scope note
   committed *before* the first value, with the `ordering` block proving it.
2. **No invented boards, no retraining without a card, no thresholds moved after seeing a number.** A
   card whose control fires is `void`, not "adjusted" - EXP-084 is the worked example (V-312).
3. **The M3 pixel-gated `targets_for` path is never a scoring route** - registration cells are a
   verification pin only. Scoring reads `component_tensors` on the state.
4. **Held-out numbers must reproduce byte-identically** under their documented command
   (`sha256 ae42ef2087cdd01f...` for `runs/fullparse/read-r6.json`).
5. **Gate-receipt contract:** any code change invalidates a cited suite receipt (`code changed after
   runs/... ran`); repoint the citations in `docs/CONTINUATION_STATE.md` *after* the new suite passes,
   then run the suite again if the repointing touched code.
6. `runs/` is ignored except the evidence the record cites from a clone: the seven EXP-082 evidence files, the two EXP-104 suite receipts, and the three EXP-104 scored receipts with the stage log the launch budget is priced from; everything else stays local, cited by path + sha256.
7. Nothing is pushed without the owner.

## 7. Known debt (fix opportunistically)

- `docs/CONTINUATION_STATE.md` is 7,300+ lines; it is the log, not the brief. This page is the brief.
- `docs/EXP084_FRAME_REQUIREMENT.md` is a void record kept for the BUG_LOG entry; its `d_95` is withdrawn.
- Some older sections of `docs/FULLPARSE_RESULT.md` and of individual EXP cards quote superseded
  "unscored" text; the card `docs/fullparse-read-r1.json` is authoritative where they disagree.
- `docs/NEXT_STEPS_ANALYSIS.md` (2026-11-25) predates EXP-083 and still argues from the `0.54%` premise;
  read it for the arithmetic, not for the conclusion.
