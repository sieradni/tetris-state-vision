# Direction review: what can actually reach the gate

Status: **binding decision, 2026-11-17.** This resolves the question DIRECTION.md deferred: which
of the remaining directions is worth attacking, which is not, and whether the strict goal is
reachable at all. [DIRECTION.md](DIRECTION.md) continues to govern admissibility; where this
document ranks candidates it supersedes DIRECTION section 9's unranked list. The measured numbers
below are re-derived in section 7 from committed receipts and from commands run in this pass.

## 0. Decision

1. **The current approach cannot meet the goal as it stands, and the reason is measured, not
   rhetorical.** The learned reader has produced **0 of 7 non-empty development boards** exactly
   right (2/18 in total, both empty), and the best measured read on its occupancy tensor is
   **0.480776** F1 at the gate's fixed `0.0`
   crossing (M22, a post-transform of that tensor), with a predicted lattice **2.48 cells** from
   the true one. On the same 2,986 cells, a fixed logistic read at the true lattice
   reaches **0.999195** AUC. The pixels contain the answer; the learned reader does not extract
   it. More tuning of the same occupancy tensor cannot close a geometry error of two cells.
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
   scalar post-transforms entirely. The first real attack is B's corner probe (EXP-001).

## 1. The goal as measurable conditions

The goal is *image-supported complete state*: locked occupancy, piece type where the palette
determines it, board geometry, active piece, ghost, visible queue prefix, hold, and `unknown`
where the image does not determine an answer. "Exact" means the whole state for a board, not a
per-cell average.

**Populations.**

| id | population | size | role |
|---|---|---|---|
| P0 | corpus v3 training split, 12 client configs | 288 cases | diagnostic only; never a verdict |
| P1 | held-out client configs (3 development + 5 review), audit sampler | **328 cases** | decides every model claim |
| P2 | owner's real captures, unlabelled | **166 images** | plausibility review and unsupervised adaptation only |
| P3 | real readable population with cell labels | **0** | does not exist; no annotation is permitted |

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
| held-out client cases | 328 | same |
| learned exact development boards | **0/7 non-empty** (2/18 total, both empty) | `docs/evidence/conditional-pixel-interleaved-r1/scope.json`, `totals.development.locked_populations.nonempty.exact_boards = 0` |
| learned F1 at the gate's `0.0` | **0.480776** | `docs/evidence/m22-stencil-r1/scope.json` |
| fixed logistic read at true lattice | **0.999195** AUC | `docs/evidence/m27-three-factor-r3/scope.json` |
| predicted lattice displacement | **2.48 cells** | `docs/M48_GEOMETRY_READ.md`, DIRECTION section 1 |
| real captures | 166 | `data/real-pilot-drafts/manifest.jsonl` (167 lines including the header) |
| full test suite | recorded in the commit message | `runs/full-suite-r2.log` |

The two numbers side by side are the whole argument: **0.9992 AUC is reachable at the true
lattice on the same cells where the learned system is at 0.4808 F1 and two cells off.** The
bottleneck is the read and the registration, not the information.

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

**Cheapest distinguishing experiment.** EXP-001: corner head only, trained on the 12 training
clients, tested on the 8 held-out configs. One run, ≤0.6 GiB retained, ≤2 h. It answers the
binding question — can a learned network find the well on a client it has never seen — without
training a reader.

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
| measured support | 0/7 non-empty exact, 0.48 F1 on the old corpus | none yet; this is the unoccupied cell | none yet | none yet |
| cost | medium | medium | high at inference | low |
| first kill signal | held-out exact boards | corner error on P1 | oracle-start recovery | synthetic forgetting |
| verdict | one fair trial, then baseline | **pursue as primary** | pursue as refiner/abstention | defer until B/C |

## 5. Verdict

- **Pursue B.** The first attack is EXP-001 (corner probe), then EXP-002 (cell reader at
  ground-truth corners). If both pass their success bands, the full reader is built; if either
  hits its kill, B is retired after a second mechanism, per DIRECTION section 5.
- **Pursue C as a component, not as the reader.** EXP-003 is cheap and decides whether the
  renderer can rank states at all. If it passes, C becomes B's refinement and the abstention
  signal; if it fails, no learned renderer is commissioned.
- **Run A exactly once**, with the kill above, as the fair baseline the old corpus never allowed.
  A result that misses the kill ends A as a research direction; further scalar levers are refused
  by DIRECTION section 3, and more client configs are coverage, not accuracy.
- **Defer D** until a checkpoint survives P1. Its only admissible claim is negative-transfer and
  consistency, never real accuracy.
- **Abandon**: every occupancy post-transform family, hand-written colour statistics, thresholds,
  anchors and `occupancy_*` flags as product mechanisms. They cannot add information and the
  record already shows the family bounded at 0.40–0.48 F1.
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

## 7. Measurement log (commands run in this pass)

```
$ .venv/Scripts/python.exe -c "import json; s=json.load(open('docs/corpus-v3-audit.json')); ..."
verdict: corpus-valid | defects: []
floating: 0 | unsupported components: 0 | occupied cells: 29120
ghost: 1.0 (817/817) | 7-bag: 1.0 (864/864)
alias-label violations: 0
held-out cases: 328

$ grep -n "0.999195" docs/evidence/m27-three-factor-r3/scope.json
123:      "auc": 0.9991954719152604,

$ grep -n "0.480776" docs/evidence/m22-stencil-r1/scope.json
284:      "f1_at_zero": 0.480776,

$ python - <<'PY'  # exact-board walk over docs/evidence/*/scope.json
conditional-pixel-interleaved-r1 /totals/development/locked_populations/nonempty {'exact_boards': 0}

$ wc -l data/real-pilot-drafts/manifest.jsonl
167   # one header line + 166 captures

$ grep -n "2.48" docs/DIRECTION.md
48:| **1. Registration below ~0.1 cell** | ... the model's own predicted lattice is `2.48` cells out ...
```

The full-suite result and the space measurement are recorded in
[SPACE_PLAN.md](SPACE_PLAN.md) and in the commit message; both were produced by commands in this
pass.
