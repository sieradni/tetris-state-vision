# The synthetic corpus is the research artifact

Status: **binding corpus policy from 2026-11-17.** This document replaces the authored-sampler
assumption. It is admitted under [DIRECTION.md](DIRECTION.md); the model that consumes it is
[MODEL_DESIGN.md](MODEL_DESIGN.md). No human cell annotation exists or will be commissioned.
Synthetic supervision is the supervision, and the corpus is therefore held to the same evidential
standard as a model.

## 1. What the current corpus actually is (measured)

`scripts/corpus_audit.py --groups 192` on the exact streaming sampler
(`runs/corpus-audit-r2.json`, 576 cases, receipt `runs/corpus-audit-r2-job.json`):

| property | measured | what it means |
|---|---|---|
| boards with an unsupported locked component | **324 / 576 = 0.5625** | more than half of training boards contain material a real game cannot leave floating |
| floating occupied cells | **831 / 11,376 = 0.0730** | 7.3% of all occupied cells are impossible |
| ghost equals the active piece's hard drop | **0 / 342 = 0.000** | the ghost is authored at a fixed row (`sample_scene` uses row `10`), so the model is trained on a relationship the game does not have |
| queue is a 7-bag prefix | **213 / 576 = 0.370** | 63% of preview queues are sequences no guideline client can produce |
| piece skin / background / palette shift | **1 / 1 / 1** | one appearance family for every training case |
| monochrome / crop / blur / cell occlusion | **never** | the model has never seen a monochrome board, a cropped capture, a blur or an occluded cell |
| queue flow | **vertical only** | horizontal and wrapped layouts are declared in `layout.py` and never sampled by training |
| cell size / canvas | 12-24 px / 480-737 px | a single scale band |

This is the strongest single explanation of the plateau. A model trained on one skin, one palette,
one queue flow and impossible boards cannot be used to argue that a *representation* is limiting:
it has never been asked to generalize. The observer is not at fault — reporting exactly what an
impossible board shows is correct label integrity. The **sampler** is at fault for authoring
worlds that cannot occur.

## 2. Two contracts that must not be confused

| contract | owner | rule |
|---|---|---|
| **label integrity** | `observe.py` | report exactly what the pixels support, even for an authored, impossible board; unknown is not empty |
| **world validity** | the sampler | emit only states a real game can reach, with the queue, hold, ghost and stack that a real play sequence would produce |

The current code enforces the first and says so in a comment ("authored boards may float"). That
was the right call for label integrity and the wrong call for training data. Corpus v3 enforces
both.

## 3. Corpus v3: a play simulator, not an authored sampler

### 3.1 State generation

- **7-bag queue**, with the bag boundary visible, and hold applied by the real hold rule (swap,
  cannot hold twice).
- **Gravity and locks**: pieces fall, lock on support, and clear lines with the client's declared
  rule (guideline clear, or a declared variant).
- **Stack archetypes** as first-class targets: empty, single well, 4-wide well, cheese, garbage
  with holes, T-spin setup, overhang, parity stack, combo stack, perfect-clear setup.
- **Ghost = hard drop of the active piece**, always, by construction. The generator never authors
  a ghost independently.
- **Reachability by construction**: every board is the result of a played sequence, so support is
  guaranteed and no floating material can be emitted.
- **Difficulty ladder**: the sampler is parameterised by stack height, hole count, overhang count,
  and the number of visible rows; a curriculum moves along those axes.

A separate `reachability` check may still reject a state whose generating policy is ambiguous; the
audit's `corpus-valid` verdict is the gate.

### 3.2 The client zoo

A client archetype fixes a *visual grammar*: palette model, skin, board decoration, panel layout,
effects, distractor set. Archetypes are the split unit (see §5), so the zoo must be wide enough
that holding two out still leaves a meaningful training set.

| archetype | grammar | what it stresses |
|---|---|---|
| guideline web / desktop (Jstris, TETR.IO, Tetris.com-like) | flat or bevel minos, distinct per-piece colours, dark board, optional grid, right-hand queue, left hold | the clean case; must be near-perfect |
| official console (Tetris 99 / PPT / Tetris Effect-like) | 3D-ish blocks, glow, gradients, animated backgrounds, particles | appearance and effects |
| monochrome handheld (NES / Game Boy-like) | one bit or four shades, grid lines, no colour identity, chunk borders | **identifiability**: type is often undetermined |
| mobile portrait | small board, HUD, touch buttons, rounded corners, ads, variable DPR | scale, crop, distractors, occlusion |
| custom-skin clients | arbitrary textures, image tiles, same-colour piece pairs, inverted palettes | the "weird or user-made" case; the model must not rely on colour |
| spectator / streaming overlay | webcam, chat, scoreboard, stream effects, re-encoded video | occlusion, compression, distractors |
| accessibility / high contrast | colourblind palettes, outline-only, inverted, large grid | invariance to palette |
| modified / non-standard | transparent board, no border, non-standard row height, non-guideline rotation | geometry and layout |

### 3.3 Coverage matrix (minimums, declared before generation)

A corpus version is not valid until every axis below is exercised at least at its minimum, and the
audit reports the achieved cardinality.

| axis | minimum | range |
|---|---|---|
| palette family | 8 | per-piece distinct, hue-rotated, 2-colour, monochrome 4-shade, 1-bit, inverted, same-colour pair, garbage-distinct |
| piece skin | 6 | flat, bevel, outline, glossy gradient, noise/texture tile, image tile |
| board decoration | 4 | grid on/off x border on/off, inner shadow, rounded corners, transparency 0-100% |
| cell geometry | 4 bands | 6-10, 10-16, 16-28, 28-64 px |
| capture scale | 4 | effective cell px from 240p to 4K; DPR 1-3 |
| aspect / perspective | 3 / 3 | cell aspect 0.85-1.15; perspective 0-8 deg; rotation +/-2 deg |
| effects (<= 4 per capture) | 8 | bloom, scanlines, CRT curvature, chromatic aberration, motion blur, particles, screen shake, vignette |
| distractors (<= 5 per capture) | 9 | score, timer, combo text, garbage meter, chat, cursor, tutorial arrow, ad, webcam |
| occlusion | 5 | piece over cells, banner, cursor, panel overlap, cropped edge |
| queue layout | 3 x 4 | vertical / horizontal / wrapped x left / right / top / bottom |
| queue visibility | 4 | 0-7 slots, cropped, occluded middle, unknown start |
| stack archetype | 10 | see §3.1 |
| capture artifact | 4 | JPEG 30-95, chroma subsampling, resample kernel, screenshot scaling |

### 3.4 Identifiability labels (new, and non-negotiable)

The current observer marks a cell `unknown` when it is occluded or when the palette cannot type it
under a global switch (`monochrome` or a palette shift that is not `% 8`). Corpus v3 must do this
per cell and per component, with a stated rule:

> **Type is determined iff every piece tiling consistent with the palette and the visible
> component assigns the same piece type to that cell.** Otherwise the cell's type is `unknown`;
> occupancy may still be determined.

This is checkable by enumeration on small components and by a declared approximation on large
ones. It generalizes the standing visibility contract from "hidden state" to "unidentifiable
type", and it is the only way the release gate can be met under monochrome or custom skins without
lying about accuracy. The paired-raster equivalence test is extended accordingly: two boards that
render to identical pixels must carry identical type labels.

## 4. Generation and storage (space)

- **Procedural, streaming, stateless.** A case is `(generator_version, seed, group, view)`; the
  corpus stores seeds, generator source hashes and manifests, never rendered images. The 63 GiB in
  `runs/` is the cautionary example, and DIRECTION §6 forbids repeating it.
- **Deterministic.** `scene = f(seed, group, view)` with a versioned generator; changing the
  generator changes the version and invalidates nothing silently.
- **Bounded review artifacts.** One montage of at most 64 images per milestone, for the owner's
  plausibility review. Nothing else is persisted.

## 5. Splits that can actually support a generalization claim

The current splits divide *scenes* (`split_group` hashes a group id) while every split shares one
appearance and one layout family. That cannot measure transfer. Corpus v3 splits by **generator
config**:

- **train clients**: six archetypes, all axes represented;
- **development clients**: one archetype, used for selection;
- **test clients**: one archetype plus one held-out axis (for example monochrome-only, or
  perspective-only), never used for any decision;
- **real captures**: never a training or selection population; used for unsupervised adaptation
  and plausibility review only.

A model number is reported twice: on the training mix and on the held-out clients. A claim that
does not survive the second is a training-fit diagnostic.

## 6. Validation instruments

| instrument | what it enforces | status |
|---|---|---|
| `scripts/corpus_audit.py` | world validity and coverage cardinality | implemented; `corpus-invalid` on the current sampler |
| `tests/test_corpus_validity.py` | support, hard drop and 7-bag instruments | 11 tests passing |
| paired-raster equivalence | identical pixels from different hidden states give the same image-supported uncertainty | existing; must be extended to type and visibility |
| identifiability audit | per-cell type determined/unknown under a palette | new, required by §3.4 |
| domain classifier | held-out AUC of synthetic vs the 166 real captures, reported as a diagnostic | new, diagnostic only |
| plausibility review | owner says "possible / not possible" for 100 sampled boards | human input; no cell labels |

The domain classifier is not a gate. It is a cheap way to see whether the zoo has moved toward
the real captures, and it is the signal Sim2SG-style real-to-sim loops optimise. With 166 images
its AUC is noisy, so it is reported with an interval and never used to select a model.

## 7. Curriculum and hard-negative mining

1. **Clean → degraded**: clean guideline captures first, effects and distractors later.
2. **Density ladder**: empty, sparse, mid, dense, near-top-out.
3. **Identifiability ladder**: distinct palettes first; monochrome and same-colour pairs after the
   read is stable, because they change the *label*, not just the image.
4. **Hard negatives from the model**: boards the current model gets wrong are re-sampled with more
   of that archetype, within the declared mix. This is mining, not tuning: the labels are
   regenerated, not adjusted.
5. **Occlusion curriculum**: none, then single-cell, then panel/banner, then full-layer overlap.

## 8. Definition of done for corpus v3

`scripts/corpus_audit.py` reports `corpus-valid`, and:

- 0 boards with an unsupported component;
- ghost rate `1.000`;
- 7-bag rate `1.000`;
- every coverage axis at or above its §3.3 minimum;
- the identifiability audit reports a non-zero `unknown` rate under monochrome and zero under
  distinct palettes;
- the paired-raster tests pass for occupancy, type and visibility;
- the held-out client split is fixed and recorded in the manifest.

Until then, model numbers are training-fit diagnostics and cannot decide a direction.
