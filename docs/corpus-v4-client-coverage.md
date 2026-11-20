# Corpus v4 client coverage

Verdict: **covered**

Source audit: `docs/corpus-v4-audit.json` (sha256 `fe45fe7af4f3fd98…`, verdict `corpus-valid`, 1728 cases)

1728 corpus cases measured against 20 clients and 21 UI components.

A client is covered only when it has rendered cases and every component declared by its renderer layout appears in at least one of those cases. Screenshot sheets are in `docs/corpus-v4-review/`.

## Clients

| client | split | UI | capture | cell | cases | components exercised | missing | sheet |
|---|---|---|---|---|---|---|---|---|
| `web_clean_v4` | training | side | 512 | 24 | 41 | board, active_piece, active_shadow, floating_piece, ghost, hold, next, stats, logo, labels, frame, grid | - | `docs/corpus-v4-review/training-web_clean_v4.png` |
| `web_glass_v4` | training | side | 512 | 22 | 41 | board, active_piece, active_shadow, floating_piece, ghost, hold, next, stats, logo, labels, frame, grid | - | `docs/corpus-v4-review/training-web_glass_v4.png` |
| `web_flat_v4` | training | side | 512 | 22 | 41 | board, active_piece, active_shadow, floating_piece, ghost, ghost_shadow, hold, next, stats, labels, frame | - | `docs/corpus-v4-review/training-web_flat_v4.png` |
| `minimal_dark_v4` | training | minimal | 512 | 22 | 41 | board, active_piece, active_shadow, floating_piece, ghost, ghost_shadow, hold, next, stats, labels, grid | - | `docs/corpus-v4-review/training-minimal_dark_v4.png` |
| `minimal_light_v4` | training | minimal | 512 | 22 | 41 | board, active_piece, active_shadow, floating_piece, ghost, hold, next, stats, labels, frame | - | `docs/corpus-v4-review/training-minimal_light_v4.png` |
| `handheld_dmg_v4` | training | handheld | 512 | 16 | 42 | board, active_piece, active_shadow, floating_piece, ghost, next, stats, labels, frame | - | `docs/corpus-v4-review/training-handheld_dmg_v4.png` |
| `handheld_pocket_v4` | training | handheld | 384 | 16 | 41 | board, active_piece, active_shadow, floating_piece, ghost, next, stats, labels, frame | - | `docs/corpus-v4-review/training-handheld_pocket_v4.png` |
| `arcade_neon_v4` | training | arcade | 640 | 28 | 41 | board, active_piece, active_shadow, floating_piece, ghost, hold, next, stats, garbage_meter, labels, frame, grid | - | `docs/corpus-v4-review/training-arcade_neon_v4.png` |
| `arcade_cga_v4` | training | arcade | 640 | 28 | 41 | board, active_piece, active_shadow, floating_piece, ghost, ghost_shadow, hold, next, stats, garbage_meter, labels, frame, grid | - | `docs/corpus-v4-review/training-arcade_cga_v4.png` |
| `access_hc_v4` | training | accessibility | 512 | 28 | 41 | board, active_piece, active_shadow, floating_piece, ghost, hold, next, stats, labels, frame | - | `docs/corpus-v4-review/training-access_hc_v4.png` |
| `access_large_v4` | training | accessibility | 512 | 30 | 42 | board, active_piece, active_shadow, floating_piece, ghost, hold, next, stats, labels, frame, grid | - | `docs/corpus-v4-review/training-access_large_v4.png` |
| `custom_glass_v4` | training | custom | 512 | 22 | 41 | board, active_piece, active_shadow, floating_piece, ghost, hold, next, stats, logo, labels | - | `docs/corpus-v4-review/training-custom_glass_v4.png` |
| `custom_tile_v4` | training | custom | 512 | 20 | 41 | board, active_piece, active_shadow, floating_piece, ghost, hold, next, stats, labels, frame, grid | - | `docs/corpus-v4-review/training-custom_tile_v4.png` |
| `battle_v4` | training | battle | 512 | 22 | 41 | board, active_piece, active_shadow, floating_piece, ghost, hold, next, stats, garbage_meter, players, labels, frame, grid | - | `docs/corpus-v4-review/training-battle_v4.png` |
| `mobile_dark_v4` | development | mobile | 960 | 30 | 192 | board, active_piece, active_shadow, floating_piece, ghost, hold, next, stats, touch_controls, buttons, ad_banner, labels, frame, grid | - | `docs/corpus-v4-review/development-mobile_dark_v4.png` |
| `mobile_light_v4` | development | mobile | 960 | 28 | 192 | board, active_piece, active_shadow, floating_piece, ghost, hold, next, stats, touch_controls, buttons, labels, frame, grid | - | `docs/corpus-v4-review/development-mobile_light_v4.png` |
| `console_tv_v4` | development | console | 960 | 28 | 192 | board, active_piece, active_shadow, floating_piece, ghost, hold, next, stats, garbage_meter, players, labels, frame, grid | - | `docs/corpus-v4-review/development-console_tv_v4.png` |
| `stream_dark_v4` | audit | stream | 960 | 30 | 192 | board, active_piece, active_shadow, floating_piece, ghost, hold, next, stats, webcam, chat, labels, frame, grid | - | `docs/corpus-v4-review/audit-stream_dark_v4.png` |
| `stream_neon_v4` | audit | stream | 960 | 30 | 192 | board, active_piece, active_shadow, floating_piece, ghost, hold, next, stats, webcam, chat, ad_banner, labels, frame, grid | - | `docs/corpus-v4-review/audit-stream_neon_v4.png` |
| `console_green_v4` | audit | console | 960 | 26 | 192 | board, active_piece, active_shadow, floating_piece, next, stats, garbage_meter, players, labels, frame | - | `docs/corpus-v4-review/audit-console_green_v4.png` |

## Component coverage

| component | clients declaring | clients observed | cases | status |
|---|---|---|---|---|
| `board` | 20 | 20 | 1728 | covered |
| `active_piece` | 20 | 20 | 1728 | covered |
| `active_shadow` | 20 | 20 | 1728 | covered |
| `floating_piece` | 20 | 20 | 1722 | covered |
| `ghost` | 19 | 19 | 1536 | covered |
| `ghost_shadow` | 3 | 3 | 123 | covered |
| `hold` | 17 | 17 | 1453 | covered |
| `next` | 20 | 20 | 1728 | covered |
| `stats` | 20 | 20 | 1728 | covered |
| `logo` | 3 | 3 | 123 | covered |
| `garbage_meter` | 5 | 5 | 507 | covered |
| `players` | 3 | 3 | 425 | covered |
| `touch_controls` | 2 | 2 | 384 | covered |
| `buttons` | 2 | 2 | 384 | covered |
| `webcam` | 2 | 2 | 384 | covered |
| `chat` | 2 | 2 | 384 | covered |
| `ad_banner` | 2 | 2 | 384 | covered |
| `labels` | 20 | 20 | 1728 | covered |
| `frame` | 18 | 18 | 1646 | covered |
| `grid` | 13 | 13 | 1289 | covered |
| `occlusion` | 0 | 0 | 0 | absent by design |

## Render-effect coverage

| dimension | kind | cases | values | status |
|---|---|---|---|---|
| `effect.bloom` | capture-filter | 466 | bloom | covered |
| `effect.aberration` | capture-filter | 1 | aberration | covered |
| `effect.scanlines` | capture-filter | 274 | scanlines | covered |
| `effect.vignette` | capture-filter | 1 | vignette | covered |
| `effect.grain` | capture-filter | 425 | grain | covered |
| `transform.crop` | capture-transform | 1 | true | covered |
| `transform.perspective` | capture-transform | 192 | 0.015 | covered |
| `transform.blur` | capture-transform | 233 | 0.3, 0.35 | covered |
| `transform.noise` | capture-transform | 41 | 0.02 | covered |
| `transform.jpeg` | capture-transform | 82 | 86, 90 | covered |
| `transform.rotate` | capture-transform | 274 | -0.5, 0.3, 0.7 | covered |
| `transform.resample` | capture-transform | 1728 | downsample, identity, upsample | covered |
| `piece.flat` | piece-style | 123 | flat | covered |
| `piece.bevel` | piece-style | 549 | bevel | covered |
| `piece.glossy` | piece-style | 658 | glossy | covered |
| `piece.pixel` | piece-style | 275 | pixel | covered |
| `piece.outline` | piece-style | 41 | outline | covered |
| `piece.tile` | piece-style | 41 | tile | covered |
| `piece.sticker` | piece-style | 41 | sticker | covered |
| `ghost.alpha` | ghost-style | 865 | alpha | covered |
| `ghost.outline` | ghost-style | 507 | outline | covered |
| `ghost.dotted` | ghost-style | 41 | dotted | covered |
| `ghost.shadow` | ghost-style | 123 | shadow | covered |
| `ghost.none` | ghost-style | 192 | none | covered |

| out of scope | reason |
|---|---|
| `fixed.piece_jitter` | No ClientV4 jitter/wobble field and no jitter/wobble draw gate exists in render_v4. Pieces are drawn at the exact lattice cell boxes; there is no released parameter to vary. |
| `fixed.active_shadow_offset_blur` | The active shadow is a fixed draw pass: offset max(2, cell // 8) px on each axis plus fixed halo/ring widths, with no blur parameter. The active_shadow component is still exercised in every rendered case. |
| `fixed.floating_piece_offset` | Floating/active cells use their world column and row directly; the renderer declares no per-case offset. Floating-piece separation is measured by the visual gate and the floating_piece component, not by an offset axis. |
| `fixed.occlusion` | No released client declares layout.overlays; stream camera/chat/ad chrome is placed outside the playable well. Occlusion is absent by design rather than an unexercised renderer dimension. |

## Viewport classes

| capture | clients | cases | UI families | status |
|---|---|---|---|---|
| 384 | 1 | 41 | handheld | covered |
| 512 | 11 | 453 | accessibility, battle, custom, handheld, minimal, side | covered |
| 640 | 2 | 82 | arcade | covered |
| 960 | 6 | 1152 | console, mobile, stream | covered |

## Notes

- Occlusion: No released client declares a board overlay; stream camera/chat/alert chrome is outside the playable well. Occlusion is therefore absent by design rather than an unexercised matrix requirement.
- Shadow: active_shadow is the halo/shadow drawn behind every active mino; ghost_shadow is the separate shadow-style ghost.
- Effects: Render-effect dimensions are derived from render_v4's effect gates and capture-transform fields by src/tetris_vision/render_effects_v4.py; out-of-scope rows carry their reason.
- Effect coverage: covered (24 dimensions, 4 out of scope)
- Uncovered clients: none
- Uncovered components: none
- Uncovered effects: none
- Missing screenshot sheets: none

