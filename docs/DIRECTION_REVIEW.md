# Direction review: what can actually reach the gate

Status: **binding decision, 2026-11-17.** This resolves the question DIRECTION.md deferred: which
of the remaining directions is worth attacking, which is not, and whether the strict goal is
reachable at all. [DIRECTION.md](DIRECTION.md) continues to govern admissibility; where this
document ranks candidates it supersedes DIRECTION section 9's unranked list. The four headline
numbers are re-derived from committed bytes in [REVIEW_NUMBERS.md](REVIEW_NUMBERS.md), with the
exact command, artifact and output. Two figures in the previous draft were corrected there: the
development denominator (2/9, not 2/18) and the 0.480776 attribution (M22's fixed-lattice
training read, not the predicted-lattice same-cell read).

## 0. Decision

1. **The current approach cannot meet the goal as it stands, and the reason is measured, not
   rhetorical.** The learned reader has produced **0 of 7 non-empty development boards** exactly
   right (**2/9 in total, both empty**; the 18-image canonical set is a different population, see
   [REVIEW_NUMBERS.md](REVIEW_NUMBERS.md) section 3.1). On the same 2,986 matched cells, a fixed
   logistic read at the true lattice reaches **0.974763 F1** at the gate's fixed `0.0` crossing,
   while the same read at the model's predicted lattice collapses to **0.037152 F1**; the learned
   head at its own lattice is **0.439024**. The scope records **0.999195 AUC** for the true-lattice
   read, but its per-cell inputs are not committed, so the F1 comparison, not the AUC, is the
   load-bearing number. The stored mean lattice displacement is **2.479843 cells** (per-board rows
   not committed; REVIEW_NUMBERS section 3.4). The pixels contain the answer where the grid is; the learned reader
   does not extract it. The previous draft's 0.480776 was M22's training-population stencil arm
   (whose local stencil reads the fixed lattice, never the decoded one), not this same-cell
   predicted-lattice read, and is not used here.
2. **But the current architecture has never been trained on a valid corpus.** Until `3feddef`
   the sampler drew one skin and physically impossible boards; every "the model cannot" result
   was confounded. The review therefore orders **one** fair, pre-registered trial of the dense
   reader on corpus v3 before it is retired. That trial has numeric kill criteria below.
3. **Near-perfect is plausible on held-out synthetic clients and unmeasurable on real clients.**
   The synthetic side is a closed generator with exact labels, and the corpus gate is now green
   (0 floating cells, ghost 1.000, 7-bag 1.000, 0 alias violations over 864 cases). The real
   side is 166 unlabelled captures with uncertain answers and a policy that forbids cell
   annotation. A 95% exact real-population claim therefore **cannot be certified by this
   program**, no matter how good the model becomes; the honest release object is a
   coverage-scoped reader with a synthetic held-out guarantee and a real-domain review record.
   This is not a softening: the 95% real gate is withdrawn as unprovable, not lowered.
4. **Pursue learned canonicalization (B) as the primary direction, use render-and-compare (C) as
   the refiner and abstention instrument, and test-time adaptation (D) only after B survives its
   kill criteria.** Abandon (A) as a research direction after its single fair trial, and abandon
   scalar post-transforms entirely. The first real attack is B's corner probe (EXP-001); its
   mechanism 1 failed on 2026-11-17, so the next step is the pre-registered second mechanism, not
   EXP-002.

## 1. The goal as measurable conditions

The goal is *image-supported complete state*: locked occupancy, piece type where the palette
determines it, board geometry, active piece, ghost, visible queue prefix, hold, and `unknown`
where the image does not determine an answer. "Exact" means the whole state for a board, not a
per-cell average.

**Populations.**

| id | population | size | role |
|---|---|---|---|
| P0 | corpus v3 training split, 12 client configs | 288 cases | diagnostic only; never a verdict |
| P1 | held-out **development** clients (3 configs); the 5 review configs are audit-only and unadmitted | **328 affine cases** (288 development + 40 audit-held-out) | decides every model claim; 326 fully corner-visible, 2 cropped custom-skin coverage failures ([CORNER_AUDIT.md](CORNER_AUDIT.md)) |
| P2 | owner's real captures, unlabelled | **166 images** | plausibility review and unsupervised adaptation only |
| P3 | real readable population with cell labels | **0** | does not exist; no annotation is permitted |

The 328 are enumerated from the committed sampler, not from a client count: 288 development +
40 audit-held-out cases, all from the 3 development clients (`heldout_handheld_1bit`,
`heldout_custom_same`, `heldout_mobile_dark`). The 5 review configs are audit-only,
`admitted=False`, and not held out; they cannot carry a model claim. The read-only corner
preflight in [CORNER_AUDIT.md](CORNER_AUDIT.md) finds 326/328 cases with all four corners in
frame; the two cropped custom-skin cases are coverage failures, not silent exclusions. This
narrows the synthetic generalization claim to 3 held-out development clients.

**Conditions on P1 (measurable now).**

- **G1 exactness.** ≥95% of P1 boards with a non-empty stack are exactly correct, abstentions
  counted as failures. Per-cell occupancy F1 ≥0.95 at the model's own lattice, and ≥0.95 type
  accuracy restricted to cells the client's identifiability audit calls determined.
- **G2 geometry.** Mean corner/edge error ≤0.10 cell; 95th percentile ≤0.25 cell. The old
  raster instrument reached 0.329 cells mean on its population, so this is a real tightening,
  not a formality.
- **G3 uncertainty.** On occluded or cropped cells, `unknown` recall ≥0.95 with `unknown`
  precision ≥0.90; expected calibration error ≤0.05 on cell occupancy. Two hidden states that
  render identically must produce identical uncertainty (the standing paired-raster contract).
- **G4 components.** Active/ghost presence and pose exact; queue is the visible prefix only,
  never a hidden length; hold `observed/empty/absent/unknown` exact.

**Conditions on P2 (measurable, but not accuracy).**

- **R1 plausibility.** ≥99 of 100 reviewed boards are judged physically possible by the owner
  ("could this board occur"), with the review sheet and the board hashes retained.
- **R2 consistency.** Unsupervised reconstruction/cycle residual on real captures must separate
  the reviewed-plausible set from deliberately corrupted states with AUC ≥0.90.
- **R3 coverage honesty.** Every real prediction that the model cannot support is `unknown` or
  `needs_review`; no silent fill.

**What is not measurable.** There is no P3 and there will be none: human time is plausibility
review only. G1–G4 can be certified on P1. R1–R3 can be recorded on P2. **A 95% exact claim on
real clients cannot be certified by this program.** Any future document that asserts one is
asserting an unmeasured number.

## 2. What the repository measures now

| measurement | value | source |
|---|---|---|
| corpus gate | `corpus-valid`, 0 defects, 864 cases, 0 floating cells, 29,120 occupied cells | `docs/corpus-v3-audit.json`, `runs/corpus-audit-v3-r6.json` |
| ghost = hard drop | 817/817 = 1.000 | same |
| 7-bag prefix | 864/864 = 1.000 | same |
| alias-label violations | 0 | same |
| held-out client cases | **328 affine cases from 3 development clients** (288 development + 40 audit-held-out); 326 fully corner-visible | `docs/corner-audit-v3.json`, [CORNER_AUDIT.md](CORNER_AUDIT.md) |
| learned exact development boards | **0/7 non-empty; 2/9 total, both empty** | `docs/evidence/conditional-pixel-interleaved-r1/{scope,result,intervention}.json`; re-derived in REVIEW_NUMBERS section 3.1 |
| learned head at its own lattice, same 2,986 cells | **0.439024** F1 at `0.0` (207/522/7) | `docs/evidence/m27-three-factor-r3/scope.json`; re-derived from counts |
| fixed read at true lattice, same cells | **0.974763** F1 (309/16/0); **0.999195** AUC stored, not recomputable | `docs/evidence/m48-geometry-read-r2/scope.json`, `m27-three-factor-r3/scope.json`; REVIEW_NUMBERS section 3.3 |
| fixed read at predicted lattice, same cells | **0.037152** F1 (6/8/303); **0.442341** AUC stored | `docs/evidence/m48-geometry-read-r2/scope.json`; re-derived from counts |
| M22 training stencil arm (local stencil at fixed lattice) | **0.480776** F1 aggregate, 0/28 exact; no per-cell counts committed | `docs/evidence/m22-stencil-r1/scope.json`, `docs/M22_STENCIL_READ.md`; not the same-cell predicted-lattice read |
| predicted lattice displacement | **2.479843 cells** stored aggregate; per-board rows not committed | `docs/evidence/m48-lattice-displacement/scope.json`; REVIEW_NUMBERS section 3.4 |
| real captures | 166 | `data/real-pilot-drafts/manifest.jsonl` (167 lines including the header) |
| full test suite | recorded in the final commit message and run receipt | the discovered suite, run at this commit |

The same-cell F1 triple is the whole argument: **0.974763 at the true lattice, 0.439024 for the
learned head at its own lattice, 0.037152 for the same fixed read at the predicted lattice.** The
bottleneck is the read and the registration, not the information. The 0.999195 AUC is consistent
across three committed scopes but is stored-only; the F1 triple is recomputed.

## 3. Candidates

Each candidate is judged on a generalization argument, not on a delta on 28 training boards.
Every kill criterion is stated before its experiment runs and is numeric.

### Candidate A — dense feed-forward read on corpus v3, more appearance randomization

**Mechanism.** The existing `TetrisStateNet` reads 512-pixel captures into per-cell occupancy,
type, visibility, active/ghost and queue/hold heads. The only change is the corpus: played
boards, 20 clients, monochrome, occlusion, effects, held-out configs. Domain randomization
(Tobin et al., *Domain Randomization for Transferring Deep Neural Networks from Simulation to the
Real World*, IROS 2017) is the generalization argument: vary appearance enough and the network
must key on structure.

**What must be true.** The 20-client zoo covers the real variation; the 512-pixel read has enough
spatial resolution after capture; a single convolutional trunk can learn registration and cell
identity without an explicit canonical frame.

**Why it may fail.** Domain randomization transfers when the test distribution is inside the
randomized support. It says nothing about a client whose palette, scale or perspective is outside
the support, and it does not fix a two-cell registration error. The measured geometry failure is
in this architecture, not in the old corpus.

**Pre-registered kill.** On P1, with two seeds and at least 4x the old 1,024-update budget:
exact non-empty board rate **< 0.70**, or cell F1 at the model's own lattice **< 0.90**, or mean
geometry error **> 0.25 cell**. Any one kills A as a *research*
direction; it may remain a baseline.

**Cheapest distinguishing experiment.** One training run, two seeds, 4,096 updates, evaluate on
P1. Cost: ≤6 GiB RAM, ≤4 h wall, ≤1.0 GiB retained (three snapshots, no optimizer state). If A
passes, B is still attacked because A's pass would not explain *why* it generalizes.

### Candidate B — canonicalize, then read the known topology (primary)

**Mechanism.** Predict the well's four corners, warp to a fixed 10x20 canonical raster, then read
each cell with a query that carries its board coordinate. A second refinement stage re-renders
the current state estimate and regresses a residual quad from the photometric difference.
Supervision is synthetic corner ground truth plus photometric and warp-back cycle consistency; no
edge threshold, wall-run rule or per-client inset constant is in the path.

**Literature and what it contributes.** Spatial Transformer Networks (Jaderberg et al., NeurIPS
2015) make the warp differentiable; deep homography estimation (DeTone et al., CVPR Workshops
2016) shows a network can regress a planar transform from pixels; DeepIM (Li et al., ECCV 2018)
and MegaPose (Labbé et al., CoRL 2022) show iterative render-and-compare refinement generalizes to
novel objects; Mask2Former (Cheng et al., CVPR 2022) and DETR (Carion et al., ECCV 2020) supply
the query-based decoder and set matching for active/ghost. The imported idea is not "a bigger
CNN"; it is *separating where the grid is from what each cell contains*, which is exactly the
factor the measurements say is broken.

**What must be true.** Every client draws a well whose corners are visually definable; synthetic
corner labels transfer to unseen skins; after warping, cell appearance is simple enough for a
per-cell query; the refinement residual is informative when the initial quad is wrong.

The P1 preflight supports the first premise for 326/328 cases; the two cropped custom-skin cases
are coverage failures ([CORNER_AUDIT.md](CORNER_AUDIT.md)). It does not establish that a corner
is salient under every effect; that is what EXP-001 tests.

**Why it can generalize where A cannot.** The corner is a geometric property of the client's own
well, not a palette constant. A style the corner head has never seen changes colours and effects,
not the fact that four edges bound a 10x20 grid. The refinement stage corrects a coarse prediction
using the image in front of it, so an out-of-support client degrades in accuracy rather than
shifting the frame by two cells.

**Pre-registered kill.** Two mechanisms, in order: direct quad regression, then render-and-compare
refinement. Kill if mean corner error on P1 **> 0.25 cell** after both, or if the cell reader at
*synthetic ground-truth corners* has F1 **< 0.90** (that isolates the reader from geometry), or if
the exact non-empty board rate at ground-truth corners is **< 0.70**. The intermediate band 0.10–0.25 is
"iterate one more mechanism", not a pass.

**Mechanism 1 result (2026-11-17).** Direct quad regression was run on both seeds and **failed**:
mean corner error **2.672281** and **3.391933** cells, p95 **6.573999** and **7.573947**, on the
audited 326 cases. Every held-out client misses the mean bar on both seeds (the 1-bit handheld is
worst at 5.2740/6.7049 mean; the custom-skin client is closest at 0.7606/0.8171). This is the
mechanism-1 fail, not the final B kill: the render-and-compare mechanism is required before B can
be retired, and **EXP-002 has not been started**. Receipt
[exp001-corner-probe.json](exp001-corner-probe.json), narrative
[EXP001_CORNER_PROBE.md](EXP001_CORNER_PROBE.md).

**Cheapest distinguishing experiment.** EXP-001: corner head only, trained on the 12 training
clients, tested on the 3 held-out development clients (the 5 review configs are audit-only and
unadmitted). The corner metric scores the 326 fully visible cases; the 2 cropped custom-skin
cases are coverage failures. One run, ≤0.6 GiB retained, ≤2 h. It answers the binding question —
can a learned network find the well on a client it has never seen — without training a reader.

**Mechanism 2, pre-registered (2026-11-17).** EXP-001b in [EXPERIMENT_CARDS.md](EXPERIMENT_CARDS.md)
is the canonical-frame residual refinement: after the coarse quad, the capture is warped by that
quad's own cell frame (margin 6 cells, 8 px/cell), a second copy of the pilot stem reads the
canonical raster, and a zero-initialized head predicts a corner residual in cell units that is
composed as a homography and re-warped four times. It reuses EXP-001's exact 326-case population
and effective-cell scale, and carries the same bars — mean `<= 0.25` cell and p95 `<= 0.40` cell on
the same two seeds — with `refine-moves-without-clearing` and `refine-fails` defined numerically in
the card. The mechanism is the one mechanism 1 lacked: its output is a correction expressed in the
board's own frame, so a fixed image-space location (mechanism 1's measured failure) cannot be the
solution.

**Mechanism 2 result (2026-11-17).** It ran on both seeds and **failed**: final mean **`2.055838`**
and **`2.609540`** cells, p95 **`6.348762`** and **`7.430264`**, pooled `2.332689` / `6.685279`
against the `0.25` / `0.40` bars. It is not inert - the pooled mean improves `0.161` cells over its
own coarse stage and training-sample error roughly halves - but the correction does not transfer to
the unseen clients, and both seeds leave their minimum before the declared fourth iteration. Both of
B's mechanisms therefore miss the same bar, which is DIRECTION section 5's two-independent-
mechanism condition: **B is retired**, EXP-002 stays unstarted, and the program falls to EXP-003 and
the coverage product. Receipt [exp001b-render-compare.json](exp001b-render-compare.json); narrative
[EXP001B_RENDER_COMPARE.md](EXP001B_RENDER_COMPARE.md).

### Candidate C — analysis-by-synthesis as the reader

**Mechanism.** Treat state estimation as inference: render candidate states through a learned
re-renderer conditioned on a style code, and choose/refine the state that explains the pixels.
The classical argument is analysis by synthesis (Yuille & Kersten, *Vision as Bayesian inference:
analysis by synthesis?*, Trends in Cognitive Sciences 2006); differentiable rendering (Kato et
al., *Differentiable Rendering: A Survey*, 2020) and neural scene representation (Eslami et al.,
*Neural scene representation and rendering*, Science 2018) make it trainable; MegaPose shows the
render-and-compare loop transferring to unseen objects.

**What must be true.** The learned renderer generalizes to unseen clients; the state-to-pixel map
is discriminative enough that wrong states render differently; the optimization landscape around
the true state is navigable in a few steps; the residual separates "wrong state" from "unknown
region".

**Why it is not the primary reader.** It is expensive, non-convex, and its failure mode is
confident nonsense: a renderer that has not seen a skin can explain a wrong board. Its natural
role is the refiner for B and the abstention signal for R2. As a *primary* reader it would also
make the release latency claim much harder.

**Pre-registered kill.** Oracle-start recovery: from the true state perturbed by ±1 cell and one
wrong piece, the render-and-compare loop must recover **≥95% of cells** on 32 held-out cases, and
the residual must rank the true state above a wrong state with **AUC ≥0.90**. Kill if recovery is
**< 90%** or ranking AUC **< 0.90**; the band 90–95% is one more mechanism. Latency kill: >2 s per
capture on the declared CPU.

**Cheapest distinguishing experiment.** EXP-003: use the existing procedural v3 renderer first
(no learned renderer), perturb the true state, and measure recovery and residual ranking on 32
held-out cases. No training, ≤0.2 GiB. If the exact renderer cannot identify state under client
variation, a learned one will not either.

**EXP-003 result (2026-11-17, mechanism 1 of C, pass).** The exact renderer **does** identify the
discrete state on clients it was never tuned for: on the 32-case stride draw over P1's 301 visible
non-empty cases, `42/42` perturbation sites were restored by blind residual-guided search
(`32/32` cases, `0` untouched), the true state's residual ranked below the perturbed state's in
`32/32` cases (AUC `1.000`), whole-board agreement moved `0.9934375` -> `1.0000000`, and the loop
cost `0.857` s mean per capture (`1.421` s p95, `59` renders) at `375,201,792` B peak commit. The
gap is the load-bearing number: a one-cell change moves the residual `60.2%` on
`heldout_mobile_dark` but only `2.8%` and `5.3%` on the two clients that alias every piece, where
the signal is a few per cent of the renderer's own noise floor and ranks correctly only because
both hypotheses share one seed. The geometry was the generator's own lattice, so this says nothing
about registration - the failure that retired B - and the retype half of the perturbation exists
only for the 10 cases whose palette names a type. Receipt
[exp003-oracle-recovery.json](exp003-oracle-recovery.json); narrative
[EXP003_ORACLE_RECOVERY.md](EXP003_ORACLE_RECOVERY.md).

**EXP-005 result (2026-11-17, C's second instrument, mixed).** The obvious follow-up - can that
residual find the board? - has two answers. The residual **does** identify the geometry: from the
declared `2.5`-cell corner perturbation the true quad's residual is `0.016661` against `0.087291`
and ranks below it in **32/32** cases (AUC `1.000`), a factor of five and the largest separation any
instrument in this programme has measured. But the declared blind descent, with `324.5` warps and
`0.960` s per capture, ends `2.364` cells mean and `5.141` p95 with `0/32` cases inside `0.25`: it
accepts appearance improvements that are not steps toward the truth, and its p95 is worse than the
start's. Reading `geometry-identifies-search-stalls`. Registration is therefore still unsolved, and
the measured cause is the optimizer and the objective's landscape, not missing information - so the
next instrument is a stiffer search over a low-dimensional geometry family, not a learned renderer.
Receipt [exp005-quad-refine.json](exp005-quad-refine.json); narrative
[EXP005_QUAD_REFINE.md](EXP005_QUAD_REFINE.md).

**EXP-006 result (2026-11-18, C's third instrument, per-client miss).** The stiffer search EXP-005
asked for - a five-parameter affine rectangle (centre, rotation, pixels per cell in `u` and in `v`)
instead of eight free corners - ran on the same 32-case draw with nine declared seeds and a declared
`16 -> 8 -> 4 -> 1` pyramid. It beats the corner walk on every statistic: mean `2.364` -> **`0.735`**
cells, p95 `5.141` -> `2.797`, cases inside `0.25` `0/32` -> **`18/32`** (`16/32` inside `0.10`),
`30/32` improving on the `2.508` start, no case finishing on a declared box wall, the truth in the
family `32/32` and the geometry-blind control clean (`0/32`, `5.923` cells mean). It still misses the
bar, and the pooled mean hides why: `heldout_mobile_dark` is effectively exact (`0.011`, `10/10`
inside), `heldout_custom_same` reaches `8/10`, and `heldout_handheld_1bit` fails `0/12` (`0.905`-`3.49`
cells out) while the objective improves on the start by a factor of two. A post-hoc diagnostic (no
verdict) measures the `1-bit` client's residual at the *correct* geometry at `0.020441`, `14.5x`
`mobile_dark`'s `0.001412`, so a `0.1`-cell step is worth `0.78` of that client's own
independent-template mismatch where it is worth `8.9` on mobile. Reading `family-stalls`; the measured
wall is the aliased client's template appearance, not the family's width and not missing geometry
information. EXP-002 stays unstarted, no learned renderer is commissioned, and the next declared
question is that template mismatch, re-read on this draw with these bars. Receipt
[exp006-family-search.json](exp006-family-search.json); narrative
[EXP006_FAMILY_SEARCH.md](EXP006_FAMILY_SEARCH.md).

**EXP-007 result (2026-11-18, the mismatch explanation excluded).** The instrument EXP-006 named was
run: the same family, seeds, pyramid, box, template and start on the same draw, compared under one
declared softening pass (`1/8` cell on both sides) and a per-channel gain/bias fit (gain clamped
`0.5`-`2.0`), both geometry-blind. The card pre-registered two predictors and both are unmet. The
compensation does remove part of the floor - the 1-bit residual at the correct geometry falls
`0.020441` -> `0.009156` (`-55%`; mobile `-40%`, custom-skin `-64%`; pooled `0.016662` -> `0.006802`)
- but the pre-registered ratio is `10.72` against the `<= 4.8` target, and the 1-bit search does not
move: `0/12` inside `0.25` against the predicted `>= 8`, mean `1.974` against `1.750`, finals
`0.708`-`3.521`. The pooled reading is `compensation-stalls` (mean `0.769` cell, p95 `3.688`, `19/32`
inside `0.25`), the control is clean (`0/32`), and the compensated objective separates the truth
from the start *better* than the plain one (`0.096` against `0.191`) while the client still fails -
so the wall is not the objective's global separation and not the independently drawn template. One
per-client win is kept: the custom-skin client goes `0.242` -> `0.073` mean with `8/10` -> `9/10`
inside the bar, which is what a photometric compensation should buy. Cost binds and is reported
separately (`6.968` s mean latency against `5.0` s, `561.1` s wall, `444` MiB against `1.5` GiB).
The surviving measured difference for the aliased client is the objective's roughness between basins,
and the next admissible instrument is a declared roughness/barrier reading plus a blur-continuation
on the same draw. Receipt [exp007-template-mismatch.json](exp007-template-mismatch.json); narrative
[EXP007_TEMPLATE_MISMATCH.md](EXP007_TEMPLATE_MISMATCH.md).

**EXP-008 result (2026-11-18, the roughness explanation excluded).** The instrument EXP-007 named was
run in two parts: a search-free path reading (`41` declared samples from the start's implied
parameters to the truth's) and a blur-continuation search on the same family, seeds, sieve, pyramid,
box and start, with the softening declared per level (`1.0, 0.5, 0.25, 0.125` cell) and its finest
level exactly EXP-007's fixed sigma, so the terminal objective is unchanged. Both pre-registered
predictors are unmet. The aliased client's path to the truth is **monotone**: mean barrier `1.0032`
(bar `1.05`), interior minima `2.42` (bar `3`), truth the path minimum `12/12` (bar: at most half),
against mobile's `0` minima and `1.000` - so the straight line to the answer is not rough on the
client that fails, and roughness is retired as the explanation before a search is blamed for it. The
continuation still leaves that client `0/12` inside `0.25`, its mean improving `1.974` -> `1.281`,
while it genuinely helps elsewhere: pooled mean `0.769` -> `0.507`, p95 `3.688` -> `1.576`,
`custom_same` `0.073` -> `0.060` (`9/10`) and mobile `10/10`. The reading is
`continuation-stalls` (mean `0.507` cell, p95 `1.576`, `19/32` inside `0.25`, control clean `0/32`).
Cost is reported separately and does **not** bind on this run - `3.460` s mean latency against the
`5.0` s bar, `264.8` s wall, `445` MiB against `1.5` GiB, `1,140` warps per case - which is cheaper
than EXP-006's `5.201` s, so no cheaper comparison is proposed. Post-hoc and outside the verdict,
all `32/32` cases end at a worse objective value than the truth's (`1-bit` `5.13x`) and the `1-bit`
answers are a consistent displacement (`1.03`-`1.36` cells, corner spread `0.65`), so the next
admissible instrument is a declared sub-cell profile of the terminal objective around the *found*
answer and around the truth on this draw. Receipt [exp008-blur-continuation.json](exp008-blur-continuation.json);
narrative [EXP008_BLUR_CONTINUATION.md](EXP008_BLUR_CONTINUATION.md).

**EXP-013 result (2026-11-19, no gate claim is publishable, and a blind re-ranking already reaches the bar).** EXP-012's `stalls` reading demanded information rather than starts, so the card fixed the candidate set to the quads EXP-012 publishes and changed only what the selection rule sees: the terminal raster at `0.125` cell gated by a declared soft raster at `0.75` cell that must pick the same geometry within `0.25` cell, with the committed answer as the fallback. The first receipt's controls ran the gate *with* that fallback and priced the committed answers instead of the rule (V-213), so it was superseded by one corrective run that prices every control on the rule's own winner with the fallback disabled. **The reading is `control-invalid` again, now for a substantive reason: the blind control reaches `0.25` in `4/32` cases against the declared allowance of `3`**, and the fallback's own publication would only have counted `5/32`, so the four are blind *selections* - three the blind raster ranking the committed answer first on `heldout_mobile_dark` (`0.003`, `0.005`, `0.012` cell) and one it choosing `consensus_answer` at `0.135` cell on `heldout_custom_same`. A constant template therefore clears this campaign's bar on this population by re-ranking a set that contains the answers, and the instrument's `20/32` cannot be separated from template-plus-answer. Nothing else moved: accepted `0.502` against the baseline's `0.507`, p95 `1.567` against `1.576`, `20/32` against `19`, per client `0.027` / `0.049` / `1.276`; the contract checks those cells against the superseded receipt field by field. The gate is empty - the terminal raster prefers the committed answer over every published landing in `27/32` cases, and where the rasters disagree (`8/32`, all on the aliased client) the soft winner is nearer the truth in exactly `4/8`, one case short of the `inverts` clause, which is why the mechanism label is the post-hoc `raster-agreement-ambiguous` (V-214) and the reading stays the card's own row. Cost `0.718` s mean (`0.858` max), `35` evaluations per case, `142.7` s wall, `382,353,408` B peak. Receipt [exp013-raster-agreement.json](exp013-raster-agreement.json), superseded receipt [exp013-raster-agreement-r1-control-invalid.json](exp013-raster-agreement-r1-control-invalid.json), narrative [EXP013_RASTER_AGREEMENT.md](EXP013_RASTER_AGREEMENT.md). The next instrument is a control that excludes the committed answer - or a per-client blind selection rate - over the same candidate set at the same cost; raising the allowance of `3` is a threshold change and needs the user's decision.

**EXP-012 result (2026-11-19, the search side is closed at this budget).** Both escape cards' `stalls`
branches named a multi-start or coarse global sweep over the family, and EXP-011's post-hoc reading
demanded a selection rule that is not the objective value, so the card pre-registered one: five starts
(the committed answer's centre plus `+/-2.0` cell on each axis), EXP-006's family, loss, optimizer and
box unchanged, and a choice made by the **largest geometric cluster** with the lowest residual, paired
against the same sweep's lowest-residual landing at identical precision. The reading is
`search-consensus-stalls` with explanation `selection-rule-not-exercised`: the consensus answer's
pooled mean is `0.625` cell against the `0.25` bar and *worse than the committed answers' `0.507`*, p95
`2.248`, `19/32` inside the bar against `29`, and it is worse on all three clients (`0.027` -> `0.110`,
`0.060` -> `0.139`, `1.281` -> `1.460`), while the blind control is clean (`0/32`) and the baseline is
faithful (`4.9e-11` cell). The card's own P0 predicted this before the run, because EXP-006's *full*
search costs `5.201` s for `0.735` pooled: at `5.0` s the coarse stage that finds basins is what leaves
the narrow fine one. The rule itself is real but small - at equal precision consensus scores `0.929`
against value's `1.135` pooled while choosing a *higher* residual, exactly the refusal EXP-011 asked
for - yet it wins in `10/32` cases and goes `1/5` on the aliased client, so popularity is not a truth
signal where it matters. Cost `4.716` s mean (`7.221` max, reported, not averaged away), `762`
evaluations, `448,593,920` B peak. Receipt
[exp012-basin-consensus.json](exp012-basin-consensus.json); narrative
[EXP012_BASIN_CONSENSUS.md](EXP012_BASIN_CONSENSUS.md). The next admissible instrument added
**information** - an acceptance rule over the candidate quads this receipt publishes. **Superseded by EXP-013 (above):** it ran at `0.665` s per case
with no new search, landed `control-invalid` on a mis-defined control, and its diagnostics show the
gate changes almost nothing, so the information is not in the raster pair either.

**EXP-011 result (2026-11-18, the wider ring is a regression and the escape budget is closed).** The
card predeclared EXP-010's branch - the same committed answers, the same eight directions at `2.0`
and `2.5` cell, the same ladder, line and control - and fixed all four outcomes before measuring. The
reading is `basin-escape2-stalls` with explanation `ridge-not-crossed`: pooled escaped mean **`0.580`**
cell against the `0.25` bar and *worse than the answers' own* `0.507`, p95 `1.590` against `0.40`,
`20/32` inside the bar against the required `29`, `1/32` inside `0.10` where EXP-010 had `18/32`. All
three clients get worse (`0.027` -> `0.125`, `0.060` -> `0.142`, `1.281` -> `1.325`), the aliased
client has `0/12` cases at the bar and `1/12` past its crest against the predicted `8/12` and `8/12`,
and the fidelity clause still holds at `4.9e-11` cell with a clean blind control (`0/32`). The
declared `stalls` branch therefore applies literally: ridge crossing is **not** a cheap escape-side
fix, so the next admissible instrument changes the **search** - a multi-start or a coarse global
sweep over the family already declared - rather than the escape budget. One post-hoc reading is worth
keeping for that instrument: `9/12` aliased cases lowered the objective while only `2/12` moved
nearer the truth and the mean distance to truth rose (`1.254` -> `1.290`), so outside EXP-009's
`+/-1.5`-cell profile the loss prefers points that are wrong; a sweep must not simply descend. The
overshoot rule did not fire (it required fewer than `6/12` improving and observed `9/12`), so nothing
was re-scored. Cost `1.775` s mean against `5.0` s. Receipt
[exp011-stronger-escape.json](exp011-stronger-escape.json); narrative
[EXP011_STRONGER_ESCAPE.md](EXP011_STRONGER_ESCAPE.md). The escape of record stays EXP-010's narrow
ring.

**EXP-010 result (2026-11-18, basin selection measured, one escape family short of the bar).** The
cheap follow-up ran with no search at all: EXP-008's committed answers re-read from its receipt, a
`41`-point line from each answer to the truth, one declared escape (eight directions at `0.75` and
`1.5` cell, then a bounded descent on the halving ladder) and a blind control. The reading is
`basin-escape-stalls` with explanation `ridge-blocked`. **The shortcut is faithful:** the re-derived
answers reproduce EXP-008's per-case corners to `4.9e-11` cell and its per-client means exactly, so
the profile-only route reads the search-run picture. **The ridge is real:** `11/12` aliased cases
show a barrier ratio above `1.05` (mean `2.274`) with `1.20`-cell boundary separation, while the
solved clients' barriers are undefined because their answers already sit on the truth. **The escape
is uniformly partial:** `12/12` aliased answers lower the objective and `12/12` move nearer the
truth, cutting the client's mean `1.281` -> **`0.421`** and its p95 `1.633` -> `1.301`, but only
`5/12` reach `0.25` against the pre-registered `8/12`, so the pooled reading misses its bar (`0.183`
mean is inside `0.25`, p95 `0.697` against `0.40`, `25/32` inside against `29`). Control `0/32`,
latency `1.951` s against `5.0` s, `182.0` s wall, `360` MiB against `1.5` GiB - **`6.7x` cheaper
per case than EXP-009**, which is the only reason this instrument is worth repeating. The card's
declared branch applies: the ridge is real and this escape family cannot cross it, so the next
instrument is a stronger escape over the same committed answers (ring at `2.0`-`2.5` cell, same seed
count, about the same cost), not a new objective, renderer or learned registration head. The reading
is translation-only and a 1-D proxy for separation, so it bounds the claim to "a ridge of about
`1.2` cell separates answer from truth here". Receipt
[exp010-basin-escape.json](exp010-basin-escape.json); narrative
[EXP010_BASIN_ESCAPE.md](EXP010_BASIN_ESCAPE.md).

**EXP-009 result (2026-11-18, the displaced-minimum explanation excluded).** The instrument EXP-008
named was run with its own search re-used unchanged on the same draw, plus two declared sub-cell
translation profiles of the terminal objective (`13x13` over `+/-1.5` cell at `0.25` around the
truth, `9x9` over `+/-0.5` cell at `0.125` around the answer, four ternary steps per axis, `286`
evaluations per case). The reading is `objective-profile-stalls` (mean `0.507` cell, p95 `1.576`,
`19/32` inside `0.25`, control clean `0/32`, `1-bit` `1.281`/`0/12`), and the explanation is
`descent-lost`. **P1 missed in its strongest form:** the truth profile's minimiser is exactly `(0, 0)`
with a dip of exactly `0.0` in `32/32` cases on all three clients, so the objective's minimum *is* the
truth and the answers' `1.09`-`1.34`-cell displacement is not mirrored by the loss - a displaced
terminal-objective minimum is excluded rather than merely unmeasured. **P2 met:** the answers are
local minima of that same objective in `12/12` aliased and `32/32` pooled cases (answer dip below
`0.05` of the case's gap; mean fraction `0.0062`). The instrument's limit is stated and respected: it
holds rotation and scale fixed, so it excludes displaced *translation* only - and the mobile client,
which fits inside `0.027` cell with every box free, is what makes the answers' error a translation
question. Cost is reported separately and **binds** on this run: `12.988` s mean latency against the
`5.0` s bar, of which the profile is `3.3` s and the search `9.662` s - `2.8x` EXP-008's `3.460` s on
identical code and the same `1,140` warps, so the host's commit load is part of the number - `844.9` s
wall, `445` MiB against `1.5` GiB. The cheaper comparison is therefore the next step: a basin-escape
reading over the answers already committed in EXP-008's receipt, profiling only (`3.3` s per case),
with no search re-run and no new render draw. Receipt
[exp009-objective-profile.json](exp009-objective-profile.json); narrative
[EXP009_OBJECTIVE_PROFILE.md](EXP009_OBJECTIVE_PROFILE.md).

### Candidate D — test-time adaptation on the 166 unlabelled captures

**Mechanism.** Adapt a synthetic-trained reader at test time with entropy minimization (Wang et
al., *TENT: Fully Test-Time Adaptation by Entropy Minimization*, ICLR 2021), self-supervised
test-time training (Sun et al., *Test-Time Training with Self-Supervision for Generalization under
Distribution Shifts*, ICML 2020), or temporal prediction consistency (Lotter et al., *Deep
Predictive Coding Networks for Video Prediction and Unsupervised Learning*, ICLR 2017). The
simulator supplies the dynamics: consecutive frames of a game obey lock/clear rules.

**What must be true.** The real captures carry enough signal to adapt without labels; adaptation
does not collapse to a degenerate confident solution; the frames are temporally related enough for
a consistency loss; gains survive on held-out synthetic clients (no catastrophic forgetting).

**Why it is not a reader by itself.** It cannot create information the frozen features do not
contain, and with no real labels its benefit cannot be measured on real data. It is a transfer
layer, and its kill criterion must therefore be a *negative-transfer* test.

**Pre-registered kill.** After 100 TENT-style steps on the 166 captures from the best synthetic
checkpoint: held-out synthetic exact-board rate falls by **> 0.02**, or the pre-registered
unsupervised consistency metric improves by **< 0.02**, or calibration ECE worsens by **> 0.02**.
Any one kills D for this corpus.

**Cheapest distinguishing experiment.** One adaptation run (≤30 min, ≤0.3 GiB) evaluated on P1
before and after; no real accuracy is claimed. Run it only after B or C produces a checkpoint
worth adapting.

## 4. Comparison

| | A dense reader | B canonicalize + read | C render-and-compare | D test-time adaptation |
|---|---|---|---|---|
| information added | appearance coverage only | geometry factored out; per-cell sampling | pixel-level verification of a discrete state | unlabelled real-domain statistics |
| generalization argument | weak: inside the randomized support only | **strong: corners are a client invariant** | medium: renderer must generalize to the client | weak alone, useful as a transfer layer |
| measured support | 0/7 non-empty exact; 0.439024 same-cell learned head | **retired**: mechanism 1 `2.672281`/`3.391933` mean cells, mechanism 2 `2.055838`/`2.609540` | **oracle-start pass**: `42/42` sites, AUC `1.000`, `0.857` s per capture, no training; family search `0.735` mean cells, `18/32` inside `0.25`, `mobile_dark` `10/10` but `1-bit` `0/12`; matched-appearance `0.769` mean, `19/32` inside, `1-bit` still `0/12` with the mismatch excluded; blur-continuation `0.507` mean, `19/32` inside, `1-bit` `1.281`/`0/12` with the path to the truth monotone (`1.0032` barrier); terminal-objective profile `0.507`/`19/32` with the objective's minimum exactly the truth `32/32` and the answers local minima `32/32`, so the search stops in a basin of a sound loss; basin-escape over those committed answers `0.183`/`25/32` at `1.95` s per case with a `2.27` barrier ratio in `11/12` aliased cases and `12/12` escapes improving, so basin selection is the cause while one escape family still misses the bar | none yet |
| cost | medium | medium | high at inference | low |
| first kill signal | held-out exact boards | corner error on P1 | oracle-start recovery | synthetic forgetting |
| verdict | one fair trial, then baseline | **retired, do not start EXP-002** | **pursue as refiner/abstention**: state instrument passed; geometry identified (`5.2x`); the five-parameter family beats eight corners but misses on the aliased client (`0/12`), whose template-mismatch explanation is now excluded, and whose path-roughness explanation is excluded too (`0/12` at `1.281` mean under a declared blur-continuation whose path to the truth is monotone), and whose displaced-objective-minimum explanation is excluded by EXP-009: the terminal objective's minimum is the truth in `32/32` cases while the answers are local minima of it in `32/32` (`descent-lost`), so what remains is the search's basin selection | defer until a reader exists |

## 5. Verdict

- **B is retired; do not start EXP-002.** Both of B's mechanisms missed the `0.25`/`0.40`-cell bars:
  direct quad regression at `2.672281`/`3.391933` mean and canonical-frame residual refinement at
  `2.055838`/`2.609540`. That is the two-independent-mechanism condition of DIRECTION section 5, so
  learned canonicalization is retired for this program and EXP-002 (cell reader at ground-truth
  corners) stays unstarted. The measured cause is a read-transfer failure, not missing information:
  refinement roughly halves the error on training samples and the deterministic raster instrument
  reaches `0.329` cells on a different population. The next admissible work is EXP-003's cheap
  renderer instrument and, if that fails, the coverage product with its declared abstention.
- **C's geometry instrument is the next bottleneck.** EXP-005 measured the residual separating a
  `2.5`-cell misregistration in `32/32` cases (`0.016661` vs `0.087291`) while the declared descent
  ends `2.364` cells out, so registration is now an optimizer problem with a known-good objective,
  and a stiffer search over a low-dimensional geometry family is the cheapest decisive next step.
- **That stiffer search is now measured, and it fails per client, not generally.** EXP-006's
  five-parameter family reaches `0.735` cells mean with `18/32` cases inside `0.25` - `10/10` on
  `mobile_dark`, `0/12` on `handheld_1bit` - and the `1-bit` client's residual at the correct
  geometry is `14.5x` the mobile client's, so the wall is that client's independent-template
  appearance mismatch. The next admissible instrument is aimed there (a multi-scale or smoothed
  residual, or an independent redraw per hypothesis) and re-reads the same draw with the same bars.
  Do not commission a learned renderer on the strength of these instruments; none of them
  generalizes beyond the renderer's own draw or its own appearance.
- **The aliased client's failure is not its template mismatch.** EXP-007 removed the independently
  drawn template as a cause: a declared softening pass plus a per-channel photometric fit halves
  that client's truth residual (`0.020441` -> `0.009156`) and doubles the truth/start contrast
  (`0.096` against `0.191`), yet the search still lands `0.7`-`3.5` cells out with `0/12` inside the
  bar and a mean slightly worse (`1.974` against `1.750`). Both pre-registered predictors are unmet,
  so the mismatch is excluded and the surviving measured difference is the objective's roughness
  between basins - 1-bit pixel flips make cell membership discrete at the step scale. The
  compensation stays as a per-client appearance component (`custom_same` `0.242` -> `0.073`), and
  the next admissible instrument is a declared roughness/barrier reading plus a blur-continuation
  on the same draw, not another search schedule.
- **Path roughness is not the wall either, and the objective's own minimum is the next question.**
  EXP-008 mustered the continuation EXP-007 named and both predictors failed: on the client that
  fails, the straight line from the start to the truth descends everywhere (mean barrier `1.0032`,
  minima `2.42`, truth the path minimum `12/12`), while the blur-continued objective still leaves
  `0/12` cases inside the bar (`1.281` mean against `1.750` and `1.974`). The continuation is kept as
  the family search's descent schedule - pooled `0.769` -> `0.507` mean, p95 `3.688` -> `1.576`, no
  client worse, `3.460` s per case and so cheaper than EXP-006's `5.201` s - but it changes no
  verdict. With the family's width, the template mismatch, the objective's global separation and now
  path roughness all excluded by measurement, the next admissible instrument is a declared sub-cell
  profile of the terminal objective around the *found* answer and around the truth on this draw: it
  separates "the descent is lost" from "this objective's minimum is not at the truth", which is the
  last explanation standing before the objective itself is the wall. It is named here and not
  started; registration stays unsolved, EXP-002 stays unstarted and no learned renderer is
  commissioned.
- **The objective is sound and the descent is what fails, so the next instrument is search-side.**
  EXP-009 profiled the terminal objective around the truth and around the found answer on the same
  draw and the answer is unambiguous: its minimum is exactly the truth in `32/32` cases (dip `0.0`,
  every client), while the answers are local minima of it in `32/32` (`12/12` aliased), so a
  displaced objective cannot explain the `4.24x`-`6.37x` residual excess the aliased answers end at.
  With the family's width, the template mismatch, the global separation, path roughness and now a
  displaced minimum all excluded by measurement, the surviving cause is the search's basin
  selection. The next admissible instrument is a **basin-escape reading over the answers already
  committed** in EXP-008's receipt - profiling only at `3.3` s per case instead of `13.0` s, no
  search re-run and no new render draw - and this card's own cost is the reason to reuse those
  answers rather than re-search: `12.988` s mean latency against the `5.0` s bar, with the profile
  `3.3` s of it and the search `2.8x` EXP-008's on identical code. It is named here and not started;
  registration stays unsolved, EXP-002 stays unstarted and no learned renderer is commissioned.
- **Basin selection is now the measured cause, and the remaining work is escape strength.**
  EXP-010 ran that cheap instrument and the answer is specific: the shortcut reproduces EXP-008's
  corners to `4.9e-11` cell, a ridge separates the answer from the truth in `11/12` aliased cases
  (barrier ratio `2.274`, separation `1.20` cell), and one declared escape lowers the objective in
  `12/12` while moving the client's mean `1.281` -> `0.421` - at `1.95` s per case, `6.7x` cheaper
  than re-searching. Only `5/12` escapes reach `0.25`, so the pooled bar is still missed (`25/32`
  against `29`, p95 `0.697` against `0.40`) and the card reads `basin-escape-stalls` with
  `ridge-blocked`. The next admissible instrument is a **stronger escape over the same committed
  answers** - a wider ring at the same seed count, so about the same cost - and a check of whether
  its far side is reachable at all; not a new objective, not a learned renderer, and not EXP-002.
  **Superseded by EXP-011 (below):** that ring was run and is a regression (`0.580` pooled,
  `0/12` aliased cases at the bar, every client worse), so the escape budget is closed at both ends
  and the next admission was search-side. **That branch is now closed too (EXP-012, above):** the
  multi-start sweep with consensus selection scores `0.625` pooled against `0.507` for doing nothing,
  so at the `5.0` s ceiling the search cannot beat the committed answers and the next admission adds
  information (raster agreement) instead of starts. Registration stays unsolved and EXP-002 stays
  unstarted.
- **C's cheap instrument passed, so pursue C as a component, not as the reader.** EXP-003 restored
  `42/42` perturbed sites with AUC `1.000` at `0.857` s per capture from an oracle start, so the
  exact renderer can rank and recover discrete state on unseen clients and C becomes the refiner and
  the abstention signal. What it did not test is the failure that retired B: registration. The next
  admissible instrument is therefore geometry refinement from a *perturbed* quad under the same
  residual, and a second mechanism that redraws the renderer independently per hypothesis, because
  the one-cell signal is only `2.8`-`5.3%` of the noise floor on the aliased clients under a shared
  draw. No learned re-renderer is commissioned until both exist.
- **Run A exactly once**, with the kill above, as the fair baseline the old corpus never allowed.
  A result that misses the kill ends A as a research direction; further scalar levers are refused
  by DIRECTION section 3, and more client configs are coverage, not accuracy.
- **Defer D** until a checkpoint survives P1. Its only admissible claim is negative-transfer and
  consistency, never real accuracy.
- **Abandon**: every occupancy post-transform family, hand-written colour statistics, thresholds,
  anchors and `occupancy_*` flags as product mechanisms. They cannot add information and the
  record already shows the M22 training-population family (local stencil at the fixed lattice)
  bounded at 0.40–0.48 F1 on its 5,600-cell population (aggregate-only).
- **The honest end state.** If B and C fail their kill criteria after two mechanisms each, the
  program ships a **coverage-scoped reader**: exact state where the generator-audited image
  determines it, `unknown`/`needs_review` elsewhere, with a synthetic held-out guarantee and a
  real plausibility record. It does not claim the 95% real gate, because that gate cannot be
  measured without labels this project will not commission.

## 6. Pre-registered experiment cards

The cards, with admission fields, cost and disk budgets, are in
[EXPERIMENT_CARDS.md](EXPERIMENT_CARDS.md). They are part of the admission contract: a run without
a card is refused, and `tests/test_workflow_contract.py` fails if a card is missing a field or a
numeric kill.

## 7. Measurement log

The four headline figures are re-derived from committed bytes in
[REVIEW_NUMBERS.md](REVIEW_NUMBERS.md). That note records the exact command

```
$ .venv/Scripts/python.exe scripts/review_numbers.py
```

the committed artifact path and SHA-256 for each figure, the actual output, the two corrections,
and the kill-criteria audit. The load-bearing lines are:

```
recomputed development: 2/9 exact; 0/7 non-empty exact
M27 learned head at its own lattice, same 2986 cells: ... F1@0 0.439024390244
M48 target lattice: ... F1@0 0.974763406940
M48 predicted lattice: ... F1@0 0.037151702786
```

The 0.999195 AUC and the 2.479843-cell displacement are stored aggregates whose per-cell or
per-board inputs are not committed; REVIEW_NUMBERS sections 3.3 and 3.4 name the missing input and
why neither is load-bearing. The corpus-gate numbers in section 2 are unchanged from the committed
audit summary and were not re-run in this pass. The full-suite result and the space measurement
are recorded in [SPACE_PLAN.md](SPACE_PLAN.md) and in the commit message.
