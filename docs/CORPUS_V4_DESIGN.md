# Corpus v4: screenshots first, effects second

Status: **implemented and gated, 2026-11-20.** This page declares what corpus v4 is for and what
it contains. It does not change the v3 corpus, any receipt, or any gate. v4 is a separate,
additive path: `clients_v4.py`, `render_v4.py` and `m2_stream_v4.py`; the v3 sampler and every v3
receipt stay byte-identical. The measured gate is recorded in section 8: `1,728` cases,
`corpus-valid`, `0` defects, under the declared bounded job. A separate 500-case visual audit
adds the per-image usability contract (text, panel geometry, piece/ghost contrast, floating-piece
separation). Renderer-declared capture effects are also measured per dimension in
`docs/corpus-v4-render-effects.md`; they remain a secondary layer, but no declared filter or
transform is left silently unexercised.

## 1. What the v3 contact sheets actually show

The review instrument `scripts/preview_corpus.py` renders real v3 captures for all 20 clients
(`runs/corpus-preview-v3-r1`, 30 cases, review only). The finding is structural, not cosmetic:

- **One skeleton for every client.** A tall board, a `HOLD` box top-left, a `NEXT` box on one
  side, and tiny default-font `SCORE`/`LEVEL` text. Palette, background, skin and post-effects
  vary; the screenshot grammar does not.
- **The HUD can overlap the board.** `_hud` clamps its x to the canvas width, so a narrow canvas
  draws `SCORE`/`LEVEL` over playfield cells. The text is not an occluder in the label model, so
  this is an undeclared overlay, not just an aesthetic defect.
- **Pieces are flat rectangles.** Bevel and gloss are a few polygons; the ghost is a flat alpha
  fill; the active piece is a white outline. There is no contact shadow, bezel depth, top
  highlight, or separate lifted-piece treatment.
- **The UI is not a client UI.** No score/level/lines panel, no player panel, no touch controls,
  no TV frame, no webcam/chat, no logo bar. Those are the elements that make screenshots look
  like different clients.
- **Occupancy is not balanced.** The preview happened to draw empty and sparse boards first; the
  archetype cycle does not guarantee a useful mix of stack heights.
- **The secondary effects are already there.** Bloom, aberration, scanlines, vignette, grain,
  blur, noise, JPEG, rotation, crop and perspective exist. They are not the missing ingredient,
  but the declared filters are now measured rather than assumed: the baseline exercises all five
  filters, all capture transforms and all three resample directions.

## 2. What the clients actually look like

The realistic range is not "20 palettes". It is a small number of **structural UI families**,
each with variants:

| Family | Board and chrome | What is on screen |
|---|---|---|
| **Guideline web** | Centered 10x20 well, metal or plastic bezel, 16:9 page | Logo, hold left, five-next right, score/level/lines, combo banner, controls hint |
| **Minimal web** | Thin border, dark page, no decoration | Hold, next, small stats, often a timer/PPS panel |
| **Modern desktop** | Rounded/glass panels, subtle glow | Hold, next, score/level/lines, gauge/attack bar, player names, skins |
| **Mobile portrait** | Board fills the width, top status bar, bottom touch pad | Compact hold/next, score/level, left/right/rotate/soft-drop/hard-drop/hold buttons, ad banner |
| **Console / TV** | Thick bezel, 16:9 frame, large living-room type | Next queue top or side, hold, large score, player icons, garbage/KO meter |
| **Handheld** | Small 4-shade screen, thick plastic shell, dot-matrix | Score top, one next piece, no hold (or a small hold), no effects |
| **Arcade / CRT** | Curved bezel, side art, scanlines | Chunky score panel, next column, coin/credit text |
| **Stream overlay** | Game UI plus camera/chat | Webcam, chat, donation/alert boxes, all declared chrome outside the playable well |
| **Accessibility** | High contrast, large type, no effects | Large stats, big hold/next, distinct palette |
| **Custom / modified** | Transparent or tiled panels, unusual palette | Glass hold/next, non-standard board frame, cropped capture |

The dataset needs these **structures**, not a hand-authored config for every real product. v4
therefore models a family as a layout preset plus style parameters, and varies the client inside
the family.

## 3. What makes a good dataset

1. **Structure before pixels.** The primary axes are UI layout, board frame, piece style, ghost
   style, font scale, queue/hold presence, touch/console/stream chrome. Palette and effects are
   secondary.
2. **Label integrity is non-negotiable.** UI lives outside the board unless it is declared as an
   overlay; any overlay's cell coverage is computed and turns type or occupancy into `unknown`.
   Aliased inks and perspective captures remain unknown by construction.
3. **Balanced difficulty.** Occupancy spans empty, sparse, medium and dense stacks; archetypes
   span flat, tower, well, four-wide, parity, cheese, garbage, combo, overhang, T-spin and messy.
   Active piece and ghost are present for every playable case; queue length is 3-5 except where
   a client genuinely shows one next piece.
4. **Hold out structure, not just colour.** Development and audit clients must be unseen *UI
   families*, not palette swaps of training clients. That is the generalization question the
   release population asks.
5. **Procedural, reproducible, small enough to inspect.** A case is a seed plus a deterministic
   pipeline. No images are materialised for training. The review slice is a few hundred cases,
   not a 20k monolith; scale is a parameter, quality is the gate.
6. **A fixed evaluation slice.** The same client set, seeds and case identities every time, so a
   new method is measured against a stable denominator. Training can grow; the measuring stick
   does not.

## 4. The v4 client set

Twenty clients, ten structural families, split by **unseen layout**:

| Split | Clients | Layouts |
|---|---|---|
| Training (14) | `web_clean_v4`, `web_glass_v4`, `web_flat_v4`, `minimal_dark_v4`, `minimal_light_v4`, `handheld_dmg_v4`, `handheld_pocket_v4`, `arcade_neon_v4`, `arcade_cga_v4`, `access_hc_v4`, `access_large_v4`, `custom_glass_v4`, `custom_tile_v4`, `battle_v4` | web, minimal, handheld, arcade, accessibility, custom, battle |
| Development (3, held out) | `mobile_dark_v4`, `mobile_light_v4`, `console_tv_v4` | mobile, console/TV |
| Audit (3, held out) | `stream_dark_v4`, `stream_neon_v4`, `console_green_v4` | stream, console/handheld |

Training therefore never sees a touch pad, a TV frame or a stream overlay. Development asks
whether the reader survives a phone and a console; audit asks whether it survives a stream layout
and a mono console. The holdout is structural, not a palette swap.

## 5. Rendering spec

**Board.** A well with an inner shadow, wall highlights, a grid (lines, dots or none), an optional
danger line, a top spawn fade, and one of four frames: thin, beveled, TV, or plastic handheld.
The board rect is the lattice; labels are computed from the same rect.

**Locked pieces.** Seven styles: `flat`, `bevel`, `glossy`, `pixel`, `outline`, `tile` and
`sticker`. Every style draws a base fill, a top/left light edge, a bottom/right dark edge and a
1 px separation; rounded cells are supported. Garbage has its own hatch.

**Ghost and active.** Ghost styles: `alpha`, `outline`, `dotted`, `shadow`, `none`. Ghosts adapt
their edge to the actual well tint (dark edge on a light well, light edge on a dark well); the
alpha interior stays translucent, the dotted variant has a cell edge, and the shadow variant keeps
a contrasting outline. The active piece is lifted with a dark drop shadow, a dark outer halo, a
bright inner ring, and a fill shifted away from the well rather than blindly toward white. These
are separate draw passes, so a ghost under the active piece remains readable.

**UI.** Panels are flat, rounded, glass or pixel. Hold is a labelled slot with an empty dash; next
is 1-5 labelled slots. Stats are right-aligned rows (`SCORE`, `LEVEL`, `LINES`, `TIME`, `COMBO`)
at readable sizes, never over the board. Mobile has a touch pad; console has player and garbage
panels; stream has webcam/chat/ad boxes; accessibility uses larger type and no effects. A logo bar
is optional.

**Effects.** Bloom, aberration, scanlines, vignette and grain are applied **after** labels, as a
final capture layer; so are blur, noise, JPEG, rotation, crop and the final capture resample.
Rotation transforms the lattice; crop transforms the lattice; perspective has no affine board, so
every cell is unknown geometry. The declared filter gates and transform fields are read from
`render_v4` by `src/tetris_vision/render_effects_v4.py`. These are deliberately secondary: none
of them can make a generic layout look like a real client.

## 6. Composition and the measuring stick

- **Per-case world.** `play.simulate` with the chosen archetype; active and hard-drop ghost always
  present; queue 3-5 (1 for handheld); hold present except where the client has none.
- **Archetype weights.** Empty 4%, sparse 8%, flat/dense 38%, tower/well/four-wide/parity 25%,
  cheese/garbage/combo/overhang/T-spin/messy 25%. Weights are applied by the sampler, not by
  editing boards.
- **Resolution.** Native canvas rendered at 480-1280 px, then resized to a declared capture side
  (`512` for most training clients, `640` for arcade, `960` for mobile/console/stream, `384` for
  the smallest handheld). Cell bands stay in `10`-`30` px; `handheld_pocket_v4` is the declared
  smallest client at `12.8` px effective.
- **Evaluation slice.** 20 clients x 25 cases = 500 cases, fixed seed `20261119`, one fixed
  group/view list per client, no model selection. This is the small baseline new work is measured
  against; it is not a training population.
- **Training stream.** Procedural and on demand. The first v4 gate audits the declared full
  scale of 1,728 cases (192 groups x 3 views x 3 splits), not a materialised 20k corpus. A
  72-case smoke covered all 20 clients and every declared axis before the full gate; the
  1,728-case audit is the measuring baseline, not a per-case census.
- **Client matrix.** `src/tetris_vision/client_matrix_v4.py` derives the required screenshot
  components from each client and the renderer's own layout: board, active piece, active
  shadow, floating piece, ghost (and ghost shadow), hold, next, stats, logo, garbage meter,
  players, touch controls/buttons, webcam, chat, ad banner, labels, frame, grid and occlusion.
  The matrix is not sampler-owned. It distinguishes layout reservations from draw gates: a
  console reserves a hold rectangle, but `hold` is only required when `client.hold` draws it.
  `occlusion` is absent by design on every released client; camera/chat/alert chrome is outside
  the playable well.
- **Coverage gate.** `corpus_audit_v4.py` accumulates the rendered component evidence per
  client while it streams the full corpus. It fails if a client has no case or if any component
  its renderer declares never appears. The same pass feeds `EffectCoverage`, which fails if any
  renderer-declared effect filter, capture transform, resample direction, piece style or ghost
  style loses all exercising cases. `scripts/client_coverage_v4.py` joins that evidence to the
  matrix and writes `docs/corpus-v4-client-coverage.json` / `.md`; `scripts/render_effects_report_v4.py`
  writes the per-dimension report with counts, sampled values and explicit out-of-scope reasons.
  The reports are covered only when every matrix client has cases, every declared component has
  evidence, every declared render effect is exercised or explicitly out of scope, and every sheet
  exists.
- **Committed screenshots.** `docs/corpus-v4-review/` holds one contact sheet per client
  (20 sheets), grouped by split and generated from four native corpus cases with the committed
  sampler. Each sheet makes the board, locked pieces, active floating piece, active shadow and
  declared ghost reviewable without running code; the coverage report links the sheet to the
  measured client row.
- **Visual usability gate.** A separate streamed pass over the fixed 500-case evaluation slice
  checks every fixed case at the final capture: minimum text size, text outside the board,
  declared panels/touch controls outside the board, locked/active/ghost contrast against the
  actual board fill, and floating-piece separation where it touches the stack. The pass must be
  `visual-valid` with zero defects.

## 7. Acceptance criteria

v4 is not used until all of these are measured:

1. `scripts/corpus_audit_v4.py` reports `corpus-valid` with `0` defects at the declared
   `1,728` cases, and the holdout leak check is empty.
2. Every client renders; native-resolution frames for all 20 clients across five states
   (`active_mid`, `hold_occupied`, `queue_full`, `ghost_hard_drop`, `late_dense`) are reviewed
   and each family is visually distinct. The committed client-coverage report has no uncovered
   client or declared component, and its per-client screenshot paths all exist.
3. `scripts/visual_audit_v4.py` reports `visual-valid` with `0` defects on the fixed
   `500`-case evaluation slice.
4. `tests/test_render_v4.py` and `tests/test_visual_v4.py` pin: no undeclared UI or text over
   cells; coverage turns type/occupancy unknown; aliased and perspective labels stay unknown;
   deterministic pixels; active/ghost/queue state agrees with the rendered world; text survives
   the final resize; panels and touch controls stay outside the board; contrast and active
   separation pass.
5. `tests/test_clients_v4.py` pins the 14/3/3 split, unique names, palette identifiability, the
   smallest-cell client, queue/hold rules and layout-family ownership.
6. The v3 pin still verifies, or is re-issued with identical facts if a shared source moved.
7. `EffectCoverage` reports no missing renderer-declared dimension, and
   `docs/corpus-v4-render-effects.md` records every dimension's case count, sampled values and
   every out-of-scope reason; the audit and its tests fail if a declared filter, transform or
   style loses coverage.

## 8. Measured gates (2026-11-20)

- **Full-scale corpus gate.** `192` groups x `3` views x `3` splits = `1,728` cases, seed
  `20261119`, under `holdout-v1`; the report is `runs/corpus-v4-audit-r19.json`, the committed
  summary is `docs/corpus-v4-audit.json`, and the receipt is
  `docs/corpus-v4-audit-receipt.json` (`passed`, `corpus-valid`, clean head `8ea6d4f`, `526.687` s,
  `133,332,992` B peak job commit). The run was bounded and checked all `1,728` cases.
- **Corpus result.** `corpus-valid`, `0` defects, `1,728` cases. World validity: `0` unsupported
  components, `0` floating cells, ghost hard-drop rate `1.0`, queue 7-bag-prefix rate `1.0`;
  all eleven required checks are true, including client/component and render-effect coverage.
  The first full-scale attempt (`runs/corpus-v4-audit-r3.json`)
  exposed one floating garbage cell in a cheese board at group `120`. The v4 sampler now
  re-plays any world that fails `support_stats` with a declared derived seed and records
  `world_seed` / `world_attempt`; `play.py` stays byte-identical to v3 because its drift pin
  covers the generation source. The exact case is in `test_m2_stream_v4`, and the clean
  full-scale run is r9. See BUG_LOG V-224.
- **Coverage.** `20` clients, `10` UI families, `7` piece styles, `5` ghost styles, `5` frames,
  `4` panel styles, `3` fonts, `5` backgrounds, `4` capture sides, `3` effective-cell bands,
  `14` archetypes, and both decisions (`accepted` / `needs_review`). The holdout leak list is
  empty; the model-free alias check is clean. The per-client matrix check adds
  `client_component_coverage: true`; all `20` clients have cases and every renderer-declared
  component appears: `1,728` board/active/active-shadow/next/stats/labels, `1,722` floating
  cases, `1,536` ghosts, `1,453` holds and all lower-count components through the `384`-case
  touch/webcam/chat/ad set.
- **Render-effect coverage.** `docs/corpus-v4-render-effects.json` / `.md` records `24`
  renderer-declared dimensions (five capture filters, seven capture transforms/resample
  dimensions, seven piece styles and five ghost styles) with their exact case counts and sampled
  values. All 24 are covered: bloom `466`, aberration `1`, scanlines `274`, vignette `1`, grain
  `425`, crop `1`, perspective `192`, blur `233`, noise `41`, JPEG `82`, rotation `274`, resample
  `1,728` (downsample/identity/upsample), and every piece/ghost style. Four named secondary
  dimensions are explicitly out of scope with reasons: piece jitter/wobble, active-shadow
  offset/blur variation, floating-piece offset, and occlusion. The three sparse variants reuse
  existing cases and add no clients or cases.
- **Client coverage report.** `docs/corpus-v4-client-coverage.json` / `.md` records the full
  matrix: `20/20` clients, all `4` capture classes (`384`: 1 client/41 cases; `512`: 11/453;
  `640`: 2/82; `960`: 6/1,152), every declared component, and zero uncovered clients or
  components. `occlusion` is reported as absent by design, not silently passed. The report is
  `covered`, effect coverage is `true`, and all `20` linked screenshot sheets exist.
- **Visual gate.** `scripts/visual_audit_v4.py` runs the fixed `500`-case evaluation slice and
  reports `visual-valid`, `0` defects (`runs/corpus-v4-visual-r12.json`, committed summary
  `docs/corpus-v4-visual.json`, receipt `docs/corpus-v4-visual-receipt.json`, clean head
  `1b59d4f`, `500` work items, `132.915` s, `112,066,560` B peak). Minimum measured text
  `10.0` px, locked/active contrast `2.085`, ghost contrast `7.081`; every text/panel/touch
  rectangle stayed outside the playable board. The three sparse effect variants are inside the
  fixed slice and pass.
- **Native review.** `scripts/review_v4_native.py` rendered all `20` clients x `5` declared
  states (`active_mid`, `hold_occupied`, `queue_full`, `ghost_hard_drop`, `late_dense`) at native
  capture size. The final frames are `runs/v4-native-review-r10/` (review-only, not committed);
  every frame passes the same pixel checks. The active piece is placed at row 10 above its ghost
  rather than falling back to the top on tall stacks, and the ghost state is visible instead of
  hidden under the active piece.
- **Review artifact.** `docs/corpus-v4-review/` contains the committed per-client contact
  sheets (four native corpus cases each, 20 sheets) plus `effect-variants.png`, which shows the
  three sparse overrides on their existing cases. They show web, minimal, handheld, arcade,
  accessibility, custom, battle, mobile, TV and stream families as distinct layouts, with the
  board, locked stack, active floating piece, active shadow and declared ghost visible. `runs/`
  remains review-only and is not committed.
- **Scale honesty.** The audit streams cases and never retains rendered images; the bounded r19
  run peaks at `133,332,992` B. The fixed evaluation slice remains `500` cases (`20` clients x
  `25`) in section 6.
- **Tests.** The full suite is `OK`: `2,543` tests at clean head `b49e92b`, `409.264` s child,
  `768,475,136` B peak (`docs/full-suite-v4-receipt.json`), including the v4 effect,
  client-coverage, corpus and visual tests and the unchanged v3 drift pin with its `72`-case
  probe. The full corpus run also re-checks world support at every case, not only the regression
  case.

## 9. Forward compute and generation decision (adopted, 2026-11-20)

- **Corpus generation is CPU-only and deterministic.** The renderer is a Pillow pipeline and the
  sampler consumes seeds and worlds; no corpus case imports CUDA or checks for a GPU. Corpus
  generation, the audit, the visual gate and the screenshot instrument therefore cannot be
  blocked by GPU availability.
- **The experiment parameters are fixed with the baseline.** Seed `20261119`, `192` groups per
  split, views `0/1/2`, training/development/audit split, capture classes `384/512/640/960`, the
  renderer-derived effect values, and three sparse variants that reuse existing cases. The
  measured report prints each value beside its per-dimension count.
- **CUDA is the forward training-throughput device.** Same-device comparison remains the claim
  basis until EXP-017 supplies a measured offset; EXP-017 is optional evidence and not a corpus
  gate. The `0 -> 2.5` pricing curve (EXP-016) is likewise approved and non-blocking. The corpus
  is not waiting on either experiment.

## 10. What is deliberately deferred

- Exact replication of any commercial client's assets, logos or typography.
- Real screenshots as training labels. They remain unsupervised/review only.
- The `20,000`-case scale-up as a *training* population: section 11 declares and measures the
  population and EXP-015 is its gate; no model trains on it until Step 1's exit is green.
- Effects beyond the declared secondary set. If a client family needs a new effect to look right,
  that is a layout decision, not a new axis.

## 11. The admitted population: `space="v4b"` (2026-11-20)

Section 6's `1,728`-case gate measures the **measuring stick**, and section 10 recorded the
`20,000`-case scale-up as deferred. The owner approved D1 on 2026-11-19
([OWNER_DECISIONS.md](OWNER_DECISIONS.md) section 2), which admits corpus v4 as the EXP-015
population. The committed v4 pool could not express that population: `sample_case_v4` capped the
group space at `4,096` (`3,072` training groups = `9,216` cases), every appearance axis was a
written per-client constant, `14` configurations were training-drawable, and no admitted client
sat outside the training cell band.

The admitted population is **additive**: a new `space="v4b"` argument, a new client pool and a
new group-space module. Nothing in section 6 moves. `space="v4"` remains the default, every
committed baseline client keeps its pixels, and `holdout.py` is untouched because
`docs/corpus-drift-pin.json` names it in `sources`.

### 11.1 The declaration (computed, not asserted)

`src/tetris_vision/holdout_v4.py` declares the space; `scripts/v4_declaration.py` prints the
arithmetic with no render and no model, and writes `docs/corpus-v4b-declaration.json`.

| Quantity | Value | Where it comes from |
|---|---|---|
| Group space | `9,216` groups x `3` views | `holdout_v4.GROUP_SPACE` |
| Blocks (training / development / audit) | `0..6911` / `6912..8639` / `8640..9215` | `holdout_v4.BOARD_BLOCKS` |
| Proportions | `0.75` / `0.1875` / `0.0625` | `holdout-v1`'s board proportions, extended |
| Training cases | **`20,736`** (`6,912 x 3`) | the gate's `>= 20,000` criterion |
| Training-drawable configurations | **`20`** (`14` family names) | `TRAIN_CLIENTS_V4B` |
| Training cell band | `11.82`-`23.15` px | each client's declared geometry |
| Development cell bands | `30.0`, `28.0`, `24.44`, `3.2` px | `mobile_dark`, `mobile_light`, `console_tv`, `console_tiny` |
| Resolution axis | **`held`**: `4 of 4` development bands wholly outside training's | `holdout_v4.resolution_axis` |

The six added training configurations (`web_grid_v4`, `web_sticker_v4`, `minimal_pixel_v4`,
`handheld_light_v4`, `arcade_tile_v4`, `access_mono_v4`) each realize a distinct appearance family
on a layout training already owns, so no mobile, console or stream layout enters training and the
structural holdout of section 4 is unchanged. `console_tiny_v4` is the declared
resolution-holdout development client; it is deliberately outside the `500`-case visual gate,
which is a baseline-slice instrument and is not redefined here.

### 11.2 The continuous axes

Drawn per case from `(seed, group, view)` by `m2_stream_v4._appearance_draw`, so a case is still a
seed plus a deterministic pipeline and nothing is materialised:

| Axis | Range | Notes |
|---|---|---|
| Gamma | `0.86`-`1.16` | applied as the final capture layer, after labels |
| Contrast | `0.86`-`1.14` | same layer |
| Palette jitter | `+/- 7%` per piece channel, independent per ink | resolved inks, drawn not post-processed |
| Blur | `0`-`0.6` px, `25%` of cases | the expensive axis, kept sparse |
| Noise | `0`-`0.05` | per-pixel |
| Capture side | `360`-`1024` px | the continuous effective-cell scale |
| Crop fraction | `0`-`0.06` of width, `50%` of cases | right-margin crop, label-aware |

Every default is neutral, so a client that sets none of them renders exactly as before. Two
consequences are instruments rather than side effects:

- **A jittered ink that collides becomes `unknown`.** `palette_v4` honours the resolved inks, so
  `ink_aliases_v4`, the renderer's identifiability block and the labels are all computed from the
  colours actually drawn. The audit cross-checks the record's block against the resolved palette
  and fails the gate on any disagreement.
- **A crop that removes a declared panel degrades it.** A removed next panel makes the queue
  `cropped` with all slots `unknown` and forces `needs_review`; a removed hold panel becomes
  `unknown`; removed stats/logo/player/touch chrome are dropped from component coverage instead of
  being counted as appearing. `render_effects_v4` now derives `gamma`, `contrast` and
  `crop_fraction` as declared transform dimensions; a baseline gate reports them
  `population-scoped` with a reason rather than as unexercised.

### 11.3 What this does not claim

No model is trained, no accuracy moves, and Step 2 stays barred until EXP-015's exit number
exists. A green gate says the population is valid and varied, not that a reader trained on it will
transfer. The `500`-case evaluation slice, the `20` committed client sheets and the section 6
gate describe the baseline space and are unchanged.

### 11.4 The gate, measured (2026-11-20)

`docs/corpus-v4b-audit.json` is the admitted population's gate: `1,728` cases, `corpus-valid`, `0`
defects, all twelve checks true, `561.562` s and `111` MiB peak at clean head `6acd763`
(`runs/corpus-v4b-audit-r3-job.json`; provenance copy `docs/corpus-v4b-audit-receipt.json`). Its
control is the baseline gate re-run at head `e90c9ad` (`runs/corpus-v4-audit-r21-job.json`, `192.046`
s, `corpus-valid`, `0` defects; its summary stays in `runs/` because it names its own report).

The baseline is **not** byte-identical to `docs/corpus-v4-audit.json`, and the difference is the
whole of the additivity claim rather than a gap in it:

- `accepted_cases` `1,418 -> 1,417`, `component_coverage.hold` `1,453 -> 1,452` and
  `component_coverage.stats` `1,728 -> 1,727`. The baseline's single `crop` case cuts the hold and
  stats panels off the right edge, and the section 11.2 rule now degrades both to `unknown`
  (V-225). The case still renders the same pixels; its labels stop claiming panels it does not
  show.
- `transform.gamma`, `transform.contrast` and `transform.crop_fraction` appear as
  `population-scoped` rows with a reason instead of `absent`: the baseline's clients all set them
  neutrally, so that space neither gains nor claims coverage of the admitted space's axes (V-227).
- `world_validity` is identical (`59,676` occupied cells, `1,507` ghosts, `1,728` queues), as are
  every committed v3 case, the v3 drift pin and every baseline v4 case, which
  `tests/test_corpus_drift.py` and the control receipt both verify.

One dimension of the admitted space needs a declared case to exist at all: no client in either pool
emits `aberration`, and only an edge crop generates the boolean `crop`. Both are carried by the
admitted space's own slot-keyed variant table (`scripts/m2_stream_v4.py` `EFFECT_VARIANTS_V4B`); the
baseline's names it kept (V-226).
