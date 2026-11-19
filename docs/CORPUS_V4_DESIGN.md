# Corpus v4: screenshots first, effects second

Status: **implemented and gated, 2026-11-19.** This page declares what corpus v4 is for and what
it contains. It does not change the v3 corpus, any receipt, or any gate. v4 is a separate,
additive path: `clients_v4.py`, `render_v4.py` and `m2_stream_v4.py`; the v3 sampler and every v3
receipt stay byte-identical. The measured gate is recorded in section 8: `432` cases,
`corpus-valid`, `0` defects, `98.0` s, `113,569,792` B peak commit.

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
- **The secondary effects are already there.** Blur, noise, JPEG, perspective, rotation, crop,
  scanlines, grain and bloom exist. They are not the missing ingredient.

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
| **Stream overlay** | Game UI plus camera/chat | Webcam, chat, donation/alert boxes; overlays can overlap the board |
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

**Ghost and active.** Ghost styles: `alpha`, `outline`, `dotted`, `shadow`, `none`. The active
piece is lifted: a dark drop shadow offset down/right, a brighter fill, and a 1-2 px light outline
or soft glow. They are separate draw passes, so a ghost under the active piece remains readable.

**UI.** Panels are flat, rounded, glass or pixel. Hold is a labelled slot with an empty dash; next
is 1-5 labelled slots. Stats are right-aligned rows (`SCORE`, `LEVEL`, `LINES`, `TIME`, `COMBO`)
at readable sizes, never over the board. Mobile has a touch pad; console has player and garbage
panels; stream has webcam/chat/ad boxes; accessibility uses larger type and no effects. A logo bar
is optional.

**Effects.** Scanlines, bloom, vignette, grain, blur, noise, JPEG, rotation, crop and perspective
are applied **after** labels, as a final capture layer. Rotation transforms the lattice; crop
transforms the lattice; perspective has no affine board, so every cell is unknown geometry.
These are deliberately secondary: none of them can make a generic layout look like a real client.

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
- **Training stream.** Procedural and on demand. The first v4 gate audits a 432-case sample
  (48 groups x 3 views x 3 splits), not a materialised 20k corpus. A 72-case smoke was already
  `corpus-valid` and covered all 20 clients and every declared axis; the 432-case gate is the
  declared small baseline, not a per-case census.

## 7. Acceptance criteria

v4 is not used until all of these are measured:

1. `scripts/corpus_audit_v4.py` reports `corpus-valid` with `0` defects on the `432`-case
   sample, and the holdout leak check is empty.
2. Every client renders; the contact sheet is reviewed and each family is visually distinct.
3. `tests/test_render_v4.py` pins: no undeclared UI over cells; coverage turns type/occupancy
   unknown; aliased and perspective labels stay unknown; deterministic pixels; active/ghost/queue
   state agrees with the rendered world.
4. `tests/test_clients_v4.py` pins the 14/3/3 split, unique names, palette identifiability, the
   smallest-cell client, queue/hold rules and layout-family ownership.
5. The v3 pin still verifies, or is re-issued with identical facts if a shared source moved.

## 8. Measured gate (2026-11-19)

- **Gate sample.** `48` groups x `3` views x `3` splits = `432` cases, seed `20261119`, under
  `holdout-v1`; the full report is `runs/corpus-v4-audit-r2.json`, the committed summary is
  `docs/corpus-v4-audit.json`, and the bounded receipt is
  `runs/corpus-v4-audit-r2-job.json`.
- **Result.** `corpus-valid`, `0` defects, `432` cases, `98.036` s child, `113,569,792` B peak
  job commit, `1,024` MiB / `300` s declared. World validity: `0` unsupported components, `0`
  floating cells, ghost hard-drop rate `1.0`, queue 7-bag-prefix rate `1.0`.
- **Coverage.** `20` clients, `10` UI families, `7` piece styles, `5` ghost styles, `5` frames,
  `4` panel styles, `3` fonts, `5` backgrounds, `4` capture sides, `3` effective-cell bands,
  `14` archetypes, and both decisions (`accepted` / `needs_review`). The holdout leak list is
  empty; the model-free alias check is clean.
- **Review artifact.** `runs/corpus-preview-v4-r1` renders 40 cases (two per client) through the
  committed sampler; `runs/` is review-only and not committed. The contact sheets show web,
  minimal, handheld, arcade, accessibility, custom, battle, mobile, TV and stream families as
  distinct layouts.
- **Scale honesty.** A `1,728`-case attempt was made first; it exceeded the `1 GiB` job cap
  because the audit retained every rendered image. The audit now streams cases and the `432`-case
  gate is the declared baseline. The fixed evaluation slice remains `500` cases (`20` clients x
  `25`) in section 6.
- **Tests.** `24` v4 tests pass (`test_clients_v4`, `test_render_v4`, `test_m2_stream_v4`); the v3
  drift pin is unchanged.

## 9. What is deliberately deferred

- Exact replication of any commercial client's assets, logos or typography.
- Real screenshots as training labels. They remain unsupervised/review only.
- The `20,000`-case scale-up. The generator can produce it; the quality gate comes first.
- Effects beyond the declared secondary set. If a client family needs a new effect to look right,
  that is a layout decision, not a new axis.
