# Corpus v4 client coverage

Verdict: **covered**

Source audit: `docs/corpus-v4-audit.json` (sha256 `3f9040704d509026…`, verdict `corpus-valid`, 1728 cases)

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
- Uncovered clients: none
- Uncovered components: none
- Missing screenshot sheets: none

