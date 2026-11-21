# Model design v2: reading a known grid by inverse graphics

Status: **design and staged plan, 2026-11-17.** Nothing here is measured yet except where a
receipt is cited. It is admitted under [DIRECTION.md](DIRECTION.md) §2 and is the only ranked
model direction. The legacy network, its checkpoint and every historical result stay frozen;
this is a second declared identity, not a rewrite of the record.

## 1. Why the present design plateaus (measured)

The current `TetrisStateNet` is an 8.0M-parameter encoder-decoder at `dimension` 192 with six
blocks, a 512-pixel input, and an occupancy read that is one head among several. Its behaviour is
now well mapped:

- **One tensor, many transforms.** `ModelConfig` carries 35 lever flags, every one of which is a
  deterministic post-transform of the same occupancy logits (centring, standardising, envelopes,
  Otsu, skyline, stencils, sums). The family moved between `0.40` and `0.48` F1 at `0.0`, with the
  record-best at `0.480776` (M22) and the best geometry-moving arm at `0.439535` (M40). A
  transform cannot add information; that ceiling is structural.
- **The read is starved, not the trunk.** The winner's own ranking is `0.954529` AUC on 2,986
  cells while the same thirty statistics through a converged logistic read reach `0.999195`
  ([M27](M27_THREE_FACTOR.md), [M30](M30_OPERATING_POINT.md)). The information is at the
  sampling point; the learned read does not extract it at a 64-step budget.
- **Geometry is a box regression with no appearance model.** The predicted lattice is `2.48`
  cells out ([M48](M48_GEOMETRY_READ.md)); the frame extent it learned is `3.33x` the board's
  width ([M49](M49_REGISTRATION_READ.md)). The raster side needed five hand-built stages to reach
  `0.33` cells ([M55](M55_COLUMN_CONSENSUS.md)) — which is evidence that geometry is the binding
  term, and that a *learned* canonicalizer is the unoccupied cell in the design matrix.
- **The corpus cannot support a generalization claim.** 56.25% of training boards have floating
  material, the ghost is never the hard drop, and the sampler draws one skin, one palette and no
  occlusion (`runs/corpus-audit-r2.json`, [SYNTHETIC_CORPUS.md](SYNTHETIC_CORPUS.md)).

Conclusion: the plateau is a *design* plateau, not a property of the task. The redesign below
removes the three causes: unknown geometry, a scalar read on a shared latent, and a corpus
without a world model.

## 2. Design principles

1. **The game is inverse graphics on a known topology.** The board is exactly 10x20 cells with a
   fixed adjacency. The model should output a *rendered scene description*, and be trained by
   making the description explain the pixels.
2. **Coordinates, not pixels.** Every cell-level quantity is indexed in board coordinates. Image
   coordinates appear only in the canonicalizer and the renderer.
3. **Appearance is a latent, not a constant.** A style code carries skin, palette, effects and
   client identity. No colour constant is ever compared in code.
4. **Unknown is a prediction.** Visibility and identifiability are heads, not post-hoc masks.
5. **Structure is learned from reachable boards.** The generator can produce valid and invalid
   boards at will, so the prior over stack shapes is a trained energy, not a hand-written rule.
6. **The teacher is internal.** A converged per-cell logistic read is a teacher for the learned
   head. It is not shipped and it is not the product.

## 3. Architecture

All shapes below are for the `reader-v2` identity; the numbers are a starting point to be priced
before a predeclaration, not constants of nature.

### 3.1 Input and canonicalization

```
image (H x W x 3), validity mask (H x W)
  -> encoder stem (stride 2, widths 32/64)
  -> quad head: 4 corner logits (8 numbers) in image coordinates
  -> differentiable warp (grid_sample) to canonical well: 320 x 640 px (10 x 20 cells at 32 px)
  -> style encoder: global 64-d code from the full capture (skin, palette, effects, client)
```

The quad is predicted once and then **refined by render-and-compare**: warp, re-render the current
state estimate, and regress a residual quad from the photometric residual. Two refinement
iterations, as in DeepIM/MegaPose-style refiners. Supervision is synthetic corner ground truth
plus photometric consistency plus a warp-back cycle loss. No edge threshold, no wall-run heuristic,
no per-client inset constant.

*Why this generalizes:* the corners are defined by the well's own geometry, which every client
draws; the refiner corrects a coarse prediction using the image it is looking at, so a style the
encoder has not seen degrades gracefully instead of shifting the frame.

### 3.2 Backbone and cell decoder

```
canonical image (3 x 320 x 640) + mask
  -> conv pyramid: strides 4, 8, 16 with widths 64, 128, 192
  -> 200 cell queries (row-major, board coordinates) + 20 row queries + 10 column queries
  -> 6 cross-attention blocks (Mask2Former-style), D = 192, 6 heads
  -> per-cell outputs
```

Each cell query carries a sinusoidal embedding of its `(column, row)` in board units and a learned
cell-type embedding. Cross-attention reads the pyramid at the corresponding canonical location via
a deformable/sampling attention, so the cell sees its own raster without any hand-sampled
statistics. Row and column queries exchange information across the grid, which gives row-aligned
and column-aligned consistency for free — the thing M15/M17 tried to impose by hand.

Outputs per cell:

| head | classes | note |
|---|---|---|
| occupancy | 2 | locked material only; active/ghost are separate heads |
| type | 9 | 7 pieces + garbage + `unknown` |
| visibility | 3 | visible / occluded / cropped-out |
| uncertainty | 1 | evidential or temperature-scaled; calibrated post hoc |

`unknown` is a *class*, not a mask applied afterwards. A cell whose visibility is occluded is
supervised as `unknown` for occupancy and type, which is exactly the standing visibility contract:
two hidden states that render identically produce the same canonical pixels, the same features,
the same logits and therefore the same uncertainty.

### 3.3 Piece, queue and hold heads

- **Active and ghost** are two set queries over the canonical features: presence
  (`observed`/`absent`/`unknown`), type (8 + garbage), rotation (4), column and row offsets,
  matched to targets with Hungarian assignment (DETR-style). The ghost is additionally tied to the
  active piece by the generator: its cells must be the hard drop of the active pose. That tie is a
  *training target*, not a decoding rule, so the model learns it rather than having it imposed.
- **Queue** is up to seven slot queries plus a start pointer and an `observed/unknown` status per
  slot. Supervision is monotone over visible slots, never over hidden ones. The head has no
  parameter that can emit a length beyond the visible span.
- **Hold** is one query with `observed`/`empty`/`absent`/`unknown`.

### 3.4 Neural re-renderer (the analysis-by-synthesis engine)

```
state (occupancy 10x20, type 10x20, active/ghost, style code 64-d)
  -> cell embedding 10 x 20 x 96, upsampled to 320 x 640 feature map
  -> U-Net decoder with FiLM(style) at three scales
  -> RGB + alpha at 320 x 640
```

Trained only on synthetic pairs `(state, style, image)`, which the generator supplies exactly. At
inference on a real capture the renderer is conditioned on the *estimated* state and the encoded
style; the loss

```
L_photo = || render(estimated state, style) - canonicalized capture ||_1  (masked)
```

is differentiable with respect to the state logits, so the state can be refined by a few gradient
steps at test time — the classic render-and-compare loop, with a learned renderer instead of a
graphics engine.

Two consequences matter:

- **It closes the loop that has been missing.** Every previous lever asked "is the read better?"
  without ever asking "does the predicted state explain the image?". A state that is wrong in a
  way the renderer can see is now penalised directly.
- **It gives a real-domain signal with no labels.** The 166 real captures have no answers, but
  they have pixels. Minimising reconstruction error on them adapts the style encoder and the
  renderer to real clients, and the residual is a per-image abstention signal.

### 3.5 Learned validity prior

A small transformer/conv net scores a 10x20 occupancy grid with a reachability logit. Training
data: valid boards from the play simulator (positives) and three negative families — randomly
flipped cells, floating components, and gravity-violating boards — with a declared mix. The prior
enters decoding as `argmax_y [ logits(y) + lambda * E(y) ]`, with `lambda` declared and swept
only on the training split.

This replaces eight hand-written structural rules with one learned function trained on data we can
generate without limit. It is also the only honest way to use the physics: the current corpus says
"authored boards may float", so the model has never had a reason to learn support.

## 4. Losses, in one place

| term | target | weight |
|---|---|---|
| occupancy CE | locked cells, masked where not visible/identifiable | 1.0 |
| type CE | observed piece types; `unknown` where the palette is ambiguous | 0.5 |
| visibility CE | occluded / cropped / visible from the renderer masks | 0.25 |
| active/ghost set loss | Hungarian-matched type, pose, presence | 0.5 |
| queue/hold CE | visible slots only, monotone | 0.5 |
| teacher KL | converged per-cell read's logits at the same lattice (optional arm) | 0.25 |
| photometric | re-render vs canonical capture | 0.5 |
| cycle | warp-back consistency of the canonicalization | 0.1 |
| validity BCE | reachable vs invalid boards | 0.1 |
| calibration | post-hoc temperature + conformal; no training weight | - |

The teacher term is the bridge to everything already measured: it is the only way to ask "can a
learned head express what a converged linear read expresses at the same sampling point?" without
confounding the answer with a 64-step budget.

## 5. Why each piece should generalize

| mechanism | invariance it buys | how it is tested |
|---|---|---|
| canonicalization by synthesis | to skin, palette, scale, aspect, mild perspective | held-out client generators; corner error in cells |
| board-coordinate queries | to image resolution and crop | same generator at 256/512/768 px |
| style code | to unseen skins and effects | hold out two client archetypes entirely |
| visibility head | to occlusion and overlapping UI | paired-raster equivalence tests, extended to type |
| validity prior | to stack distributions not seen (cheese, garbage, T-spins) | hold out one stack archetype |
| re-renderer | to real capture statistics | unlabeled real captures; reconstruction and plausibility |

## 6. Staged plan, with kill criteria

Each stage is a separate predeclaration. A stage is not admitted until the previous stage's
population exists (P1's held-out split), and no stage may be re-read for a better number.

| stage | what is measured | target | kill criterion (after two mechanisms) |
|---|---|---|---|
| **S1 canonicalizer** | corner error in cells on held-out clients | `<= 0.10` mean, `<= 0.25` worst | error stays `> 0.30`: learned registration is not reachable at this budget; fall back to the M55 instrument as a declared geometry stage and say so. **EXP-029 prices the stage and makes this fallback the ranked next mechanism: the reader's own lattice is `2.99` cells on the deciding boards and granting the target lattice moves the held-out read `0.656766` -> `0.898894`.** |
| **S2 cell read** | F1 at `0.0`, exact boards, and the per-cell error that exactness needs, on held-out generators | F1 `>= 0.95` **and** per-cell error `<= 0.17%`, which is what `20/28` exact requires ([EXACTNESS_ARITHMETIC](EXACTNESS_ARITHMETIC.md): `F1 0.95` alone yields about `0.6/28`) | F1 `< 0.80` with a correct canonical lattice: the read, not the geometry, is the wall; try the teacher-KL arm before declaring it. At EXP-029's granted lattice the read is `0.898894` with a `4.27%` per-cell error, so the single F1 floor is met and the exactness floor is not. |
| **S3 validity prior** | exact boards, with and without the prior | `20/28` exact with no F1 loss: at a feasible per-cell error constrained decoding is the only mechanism that can reach the gate, so the prior is the mechanism, not a garnish | no gain: the structural rules were not the missing term; drop the prior from decoding and keep it as a diagnostic. |
| **S4 real transfer** | photometric residual, plausibility review, invariance | `>= 99%` plausible on 100 reviewed boards | residual does not beat the corpus mean: the domain gap is appearance, not geometry; invest in the client zoo before more model work. |
| **S5 full state** | complete image-supported state, exact | release gate | report coverage; do not tune the gate. |

Budget: the reader is ~12M parameters (fp32 ~48 MB) plus a ~15M-parameter renderer (~60 MB), both
well inside the existing ceilings. Training is the cost: 5k-20k images at batch 8 needs the
existing CUDA environment, with a measured accelerator-memory pilot and its own declared limit;
the CPU path stays available for contract tests only.

## 7. What happens to the existing code

- `ModelConfig` and its 35 flags are frozen as `legacy-m3`; they keep their identity so every
  existing receipt still reproduces. No new flag is added to it.
- The 30-statistic per-cell read (`pixel_ceiling.py`) becomes the **teacher** and the measurement
  instrument. It is not shipped.
- `column_consensus.py` / `floor_consensus.py` / `lattice_fit.py` become the **reference
  geometry** used to score S1, not a stage in the product.
- `TetrisStateNet` stays importable and testable. `reader-v2` is a new module with its own
  `ModelConfig`-equivalent, its own checkpoint identity and its own tests.
- The schema, observer, evaluator and exact-state metric are unchanged. Nothing in `state.py` or
  `observe.py` needs to move for the redesign; that is a sign the schema work was right.

## 8. Literature this borrows from, and what it does not

| work | what we take | what we do not |
|---|---|---|
| MegaPose (Labbé et al., PMLR 205, 2023) and DeepIM (Li et al., ECCV 2018) | render-and-compare refinement: predict coarse pose, render, regress residual | object CAD models; we learn the renderer from the generator |
| Gen6D (Liu et al., ECCV 2022), FoundPose (2024) | template/feature matching generalizes to unseen instances | retrieval over templates; our topology is fixed, so queries are cheaper |
| Mask2Former (Cheng et al., CVPR 2022), Perceiver IO (Jaegle et al., ICLR 2022) | learned queries over a feature pyramid; per-query outputs | segmentation masks; our queries are cells, which is a stronger prior |
| DETR (Carion et al., ECCV 2020) | set prediction with Hungarian matching for active/ghost | transformer-only detection; we keep a conv pyramid |
| Domain randomization (Tobin et al., IROS 2017) | appearance randomization as the transfer mechanism | random textures alone; our axes are client-structured |
| Sim2SG (Prakash et al., ICCV 2021) | real-to-sim loop: match the generator to unlabeled real statistics | scene-graph inference; we use a style encoder and a domain classifier |
| evidential deep learning (Sensoy et al., NeurIPS 2018), conformal prediction (Angelopoulos & Bates, 2021) | calibrated per-cell uncertainty and coverage guarantees | treating uncertainty as a substitute for accuracy |
| document dewarping (DocUNet, Ma et al., CVPR 2018) | rectification as a first-class learned stage | pixel-to-pixel dewarping; a 4-corner homography is enough for a well |

The novelty for this project is not any single block. It is the combination: a **known 10x20
topology** as the query set, a **learned renderer** as the analysis-by-synthesis engine, a
**validity prior trained on generated negations**, and **identifiability as a predicted class**.
None of the twenty-four closed arms could express any of those.

## 9. Open risks, stated now

1. **The renderer may be too weak** to represent real client effects (bloom, CRT, particles). If
   S4 shows the residual is appearance rather than state, the answer is more corpus, not more
   model.
2. **Canonicalization may fail on non-rectangular or heavily decorated wells.** The fallback is a
   declared geometry stage using the M55 instrument; that is a product decision under
   DIRECTION §3, not a silent drift.
3. **The validity prior can be gamed** by the read (predicting an invalid board that the prior
   likes). It is therefore scored separately, and the exact-board count is reported with and
   without it.
4. **GPU availability is not guaranteed.** Every stage must have a CPU-sized contract test and a
   measured pilot; a stage that only runs on an unavailable accelerator is not a plan.
