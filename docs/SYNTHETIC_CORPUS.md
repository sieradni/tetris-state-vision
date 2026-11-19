# The synthetic corpus is the research artifact

Status: **binding corpus policy from 2026-11-17; corpus v3 implemented.** This document replaces
the authored-sampler assumption. It is admitted under [DIRECTION.md](DIRECTION.md); the model that
consumes it is [MODEL_DESIGN.md](MODEL_DESIGN.md). No human cell annotation exists or will be
commissioned. Synthetic supervision is the supervision, and the corpus is therefore held to the
same evidential standard as a model.

Corpus v3 lives in `src/tetris_vision/play.py` (play simulator), `src/tetris_vision/clients.py`
(the zoo and palette identifiability), `src/tetris_vision/render_v3.py` (rendering and labels) and
`scripts/m2_stream_v3.py` (the streaming sampler the trainer consumes). §8 records what the gate
measured.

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

**What exists, and what is simplified.** The simulator implements the mechanics above and was
measured at 840/840 valid boards. Declared simplifications, all of which change *which* stacks are
reachable, never whether a stack is physically valid:

- the spawn row is the top visible row (not a hidden row above the board);
- rotation is a pure four-state rotation without a full SRS kick table;
- after a line clear, the standard row shift runs, and then **only components that lost their
  support** are dropped. This is a declared gravity variant: it removes the lone hovering cell a
  split piece can leave, without erasing holes or garbage in ordinary stacks;
- garbage holes may be wider than one cell; the T-spin archetype builds a three-wide bottom gap
  with a one-wide roof over it, so the T must be rotated in (three-corner test);
- the emitted queue always starts at a bag boundary, because the recording stops at one. A real
  preview may start mid-bag; the sampler does not reorder pieces to fake a boundary.

The T-spin and combo mechanics are detected, not authored: 58 T-spins and 1,213 combo clears
across the 840-case simulator sweep.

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

Implemented clients (`src/tetris_vision/clients.py`): `web_clean`, `web_bevel`, `console_glow`,
`handheld_mono4`, `mobile_portrait`, `custom_tile`, `overlay_stream`, `accessibility_hc`,
`modified_transparent`, `handheld_dmg`, `arena_bright`, `retro_crt` in training;
`heldout_handheld_1bit`, `heldout_custom_same`, `heldout_mobile_dark` held out for development;
and `review_lowres_8px`, `review_perspective_4/6/8`, `review_occluded` for audit only. Full
fidelity: board, active, ghost, queue, hold, HUD, effects and compression are all drawn from the
same latent world. Simplified: skins are procedural (flat, bevel, outline, glossy, noise tile,
stripe tile) rather than sampled bitmap assets; CRT curvature and screen shake are not emitted;
perspective is a declared projective warp used only in review cases, where the state declines to
claim an affine lattice.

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

- **train clients**: twelve configs, all axes represented, never used for scoring the holdout;
- **development clients**: three held-out configs (`heldout_handheld_1bit`,
  `heldout_custom_same`, `heldout_mobile_dark`) that the training split never draws; the sampler
  keeps their own layout rather than re-rolling it, so development is a new generator config;
- **audit clients**: review-only configs (8 px cells, 4/6/8 degree perspective, heavy occlusion)
  that the trainer never consumes; these are where labels legitimately decline to claim geometry;
- **real captures**: never a training or selection population; used for unsupervised adaptation
  and plausibility review only.

Board-, archetype- and resolution-level holdouts are declared in
[HOLDOUT_DESIGN.md](HOLDOUT_DESIGN.md) as the opt-in `holdout-v1` split policy. v3 itself holds
out clients only; the resolution axis is measured there as unavailable on the committed pool, and
section 5 of that page says what would close it.

A model number is reported twice: on the training mix and on the held-out clients. A claim that
does not survive the second is a training-fit diagnostic.

## 6. Validation instruments

| instrument | what it enforces | status |
|---|---|---|
| `scripts/corpus_audit.py` | world validity, coverage cardinality and alias-label integrity | implemented for v3; verdict in §8 |
| corpus drift pin | `docs/corpus-drift-pin.json` plus `tests/test_corpus_drift.py`: generation/audit source digests, the committed artifact's bytes, and a `72`-case pixel/label probe, recomputed on every checkout | implemented 2026-11-19; written by any gate run with `--pin` |
| `tests/test_corpus_validity.py` | support, hard drop and 7-bag instruments | 11 tests passing |
| `tests/test_corpus_v3.py` | simulator, zoo, identifiability, determinism, training path | 19 tests passing |
| paired-raster equivalence | identical pixels from different hidden states give the same image-supported uncertainty | occupancy inherited from the earlier definition; **type closed 2026-11-17** by `tests/test_paired_raster_type.py` - an alias-pair swap renders byte-identically and carries identical labels, a distinct-ink swap changes both pixels and labels as its control, and the admitted zoo's occluders cannot hide a cell's occupancy at all |
| identifiability audit | per-cell type determined/unknown under a palette | implemented as `ink_aliases` + per-client `identifiability`; audit checks every label |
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

## 8. Corpus v3 gate: measured

`scripts/corpus_audit.py --groups 96 --corpus v3` sampled the real streaming sampler
(`runs/corpus-audit-v3-r7.json`, receipt `runs/corpus-audit-v3-r7-job.json`; 96 groups x 3 views x
3 splits = **864 cases**, 29,120 occupied cells) and reported **`corpus-valid` with zero defects**.
The committed summary is `docs/corpus-v3-audit.json`. The r7 run re-measures the same population
after the V-198 counter split: every world-validity number below is unchanged from r6, and only the
identifiability totals moved (the type-covered cells are no longer counted as occupancy-unknown).
The summary is kept current by `docs/corpus-drift-pin.json`: `tests/test_corpus_drift.py`
recomputes the generation and audit source digests, the committed artifact's bytes and a
`72`-case probe on every checkout, so a generator change cannot leave this artifact silently
describing an older corpus.

| gate | measured |
|---|---|
| boards with an unsupported component | **0 / 864** |
| floating occupied cells | **0 / 29,120** |
| ghost equals the active piece's hard drop | **817 / 817 = 1.000** |
| queue is a 7-bag prefix | **864 / 864 = 1.000** |
| cells with a known type | 12,382 |
| cells type-unknown because their ink is shared | 11,602 |
| cells type-unknown because an occluder covers the fill | 221 |
| cells with unknown occupancy (a fully covered fill, or a perspective board) | 9,063 |
| alias-label violations (a claimed type whose ink is shared) | **0** |
| held-out client cases | 328 |

Coverage, achieved / minimum: clients 20/8, palette families 8/8, piece skins 6/6, board
decoration 12/4, cell bands 4/4, capture scale 4/4, aspect 5/3, perspective 4/3, rotation 3/3,
effects 8/8, distractors 10/9, occlusion 5/5, queue layouts 12/12, queue visibility 6/4, stack
archetypes 14/10, capture artifacts 20/4.

The gate's named axes are now counted per case in `named_axes`, not inherited from another
axis: monochrome 202, crop 186, blur 589, cell occlusion 162 cases with 1,276 occluded cells
(221 occupied cells whose type becomes unknown), non-vertical queue 576, perspective 45,
rotation 147, JPEG compression 497, noise 349, and effects 706 across eight effect kinds
(aberration, bloom, glow, grain, motion blur, particles, scanlines, vignette). Every one of
those counts is a defect if it is zero; none is.

Three honest limits, none of them a lowered minimum:

- **The 28-64 px effective-cell band needs the 960 capture profile.** At the published 512 side a
  20-row board cannot exceed `512 / (20 + margins) ~ 25 px`; the audit samples both sides and
  reports `capture_scale_by_side`. At 512 the band is 10-16 / 16-28 / 6-10.
- **6-10 px cells are review-only.** The target contract refuses cells below 10 px after capture
  (`readable_scale`), so an 8 px case is emitted, labelled and counted, but the supervised path
  masks all 200 cells. It exists to prove the abstention boundary, not to train on.
- **Perspective is review-only.** The labelled target contract is one affine `Lattice`; a
  projective capture would put cell labels on the wrong pixels. Review cases carry a projective
  warp and a state with `board=None`, so no geometry is claimed.

Training path evidence: `runs/corpus-v3-profile-r3` (two-step square admission, 512 x 512) and
`runs/corpus-v3-smoke-r4` (the real entrypoint: `--corpus v3`, steps on
`web_clean` and `web_bevel`, geometry/occupancy/semantic/visibility/registration/layers/pose terms
all present, checkpoint round-trip exact).

Closed from the earlier definition (2026-11-17): the paired-raster equivalence test now covers type
through the palette's ink aliases, and pins what the visibility axis can reach in v3 - an admitted
occluder hides part of a cell's fill and never a cell's occupancy (V-198 records the counter that
mislabelled those two, which is a reporting defect and not a labelling one). The 166 real captures
are still only a plausibility and domain-gap population, not a benchmark, and model numbers remain
training-fit diagnostics until they are reported on the held-out clients as well.
