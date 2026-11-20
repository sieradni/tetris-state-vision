# Corpus v4 render-effect coverage

Verdict: **covered**

Source audit: `docs/corpus-v4-audit.json` (sha256 `fe45fe7af4f3fd98…`, verdict `corpus-valid`, 1728 cases).

1728 cases measured against 24 renderer-declared dimensions. Dimensions are derived from the renderer's own draw gates and capture-transform fields by `src/tetris_vision/render_effects_v4.py`; this table is the measured result.

## Dimensions

| dimension | kind | cases | values | clients | status |
|---|---|---|---|---|---|
| `effect.bloom` | capture-filter | 466 | bloom | arcade_neon_v4, console_tv_v4, stream_neon_v4, web_glass_v4 | covered |
| `effect.aberration` | capture-filter | 1 | aberration | custom_glass_v4 | covered |
| `effect.scanlines` | capture-filter | 274 | scanlines | arcade_cga_v4, arcade_neon_v4, console_tv_v4 | covered |
| `effect.vignette` | capture-filter | 1 | vignette | minimal_light_v4 | covered |
| `effect.grain` | capture-filter | 425 | grain | arcade_cga_v4, stream_dark_v4, stream_neon_v4 | covered |
| `transform.crop` | capture-transform | 1 | true | minimal_light_v4 | covered |
| `transform.perspective` | capture-transform | 192 | 0.015 | console_green_v4 | covered |
| `transform.blur` | capture-transform | 233 | 0.3, 0.35 | stream_neon_v4, web_glass_v4 | covered |
| `transform.noise` | capture-transform | 41 | 0.02 | custom_tile_v4 | covered |
| `transform.jpeg` | capture-transform | 82 | 86, 90 | custom_tile_v4, minimal_dark_v4 | covered |
| `transform.rotate` | capture-transform | 274 | -0.5, 0.3, 0.7 | custom_tile_v4, stream_neon_v4, web_glass_v4 | covered |
| `transform.resample` | capture-transform | 1728 | downsample, identity, upsample | access_hc_v4, access_large_v4, arcade_cga_v4, arcade_neon_v4, battle_v4, console_green_v4, console_tv_v4, custom_glass_v4, custom_tile_v4, handheld_dmg_v4, handheld_pocket_v4, minimal_dark_v4, minimal_light_v4, mobile_dark_v4, mobile_light_v4, stream_dark_v4, stream_neon_v4, web_clean_v4, web_flat_v4, web_glass_v4 | covered |
| `piece.flat` | piece-style | 123 | flat | access_hc_v4, minimal_dark_v4, web_flat_v4 | covered |
| `piece.bevel` | piece-style | 549 | bevel | access_large_v4, arcade_cga_v4, battle_v4, mobile_light_v4, stream_dark_v4, web_clean_v4 | covered |
| `piece.glossy` | piece-style | 658 | glossy | arcade_neon_v4, console_tv_v4, mobile_dark_v4, stream_neon_v4, web_glass_v4 | covered |
| `piece.pixel` | piece-style | 275 | pixel | console_green_v4, handheld_dmg_v4, handheld_pocket_v4 | covered |
| `piece.outline` | piece-style | 41 | outline | minimal_light_v4 | covered |
| `piece.tile` | piece-style | 41 | tile | custom_tile_v4 | covered |
| `piece.sticker` | piece-style | 41 | sticker | custom_glass_v4 | covered |
| `ghost.alpha` | ghost-style | 865 | alpha | access_large_v4, arcade_neon_v4, battle_v4, console_tv_v4, custom_glass_v4, handheld_dmg_v4, handheld_pocket_v4, mobile_dark_v4, stream_dark_v4, web_clean_v4 | covered |
| `ghost.outline` | ghost-style | 507 | outline | access_hc_v4, minimal_light_v4, mobile_light_v4, stream_neon_v4, web_glass_v4 | covered |
| `ghost.dotted` | ghost-style | 41 | dotted | custom_tile_v4 | covered |
| `ghost.shadow` | ghost-style | 123 | shadow | arcade_cga_v4, minimal_dark_v4, web_flat_v4 | covered |
| `ghost.none` | ghost-style | 192 | none | console_green_v4 | covered |

## Out of scope

| dimension | kind | reason |
|---|---|---|
| `fixed.piece_jitter` | fixed-renderer | No ClientV4 jitter/wobble field and no jitter/wobble draw gate exists in render_v4. Pieces are drawn at the exact lattice cell boxes; there is no released parameter to vary. |
| `fixed.active_shadow_offset_blur` | fixed-renderer | The active shadow is a fixed draw pass: offset max(2, cell // 8) px on each axis plus fixed halo/ring widths, with no blur parameter. The active_shadow component is still exercised in every rendered case. |
| `fixed.floating_piece_offset` | fixed-renderer | Floating/active cells use their world column and row directly; the renderer declares no per-case offset. Floating-piece separation is measured by the visual gate and the floating_piece component, not by an offset axis. |
| `fixed.occlusion` | absent-by-design | No released client declares layout.overlays; stream camera/chat/ad chrome is placed outside the playable well. Occlusion is absent by design rather than an unexercised renderer dimension. |

## Forward compute decision

**adopted**: Corpus generation and every corpus gate are CPU-only and deterministic. GPU availability is not an input to the corpus and cannot block it. CUDA is adopted as the forward training-throughput device; claim comparisons remain same-device until the authorized EXP-017 re-baseline lands, which is evidence work, not a corpus gate.

- GPU required for corpus generation: `false`
- Corpus device: `cpu`
- Forward training device: `cuda`
- EXP-017 is a corpus blocker: `false`

## Generation parameters

| parameter | value |
|---|---|
| seed | `20261119` |
| groups per split | `192` |
| views | `[0, 1, 2]` |
| splits | `['training', 'development', 'audit']` |
| cases | `1728` |
| evaluation cases per client | `25` |
| capture classes | `[384, 512, 640, 960]` |

The three sparse parameter variants reuse existing cases (they do not add cases or clients):

| split | group | view | client | overrides |
|---|---|---|---|---|
| training | 3 | 0 | `custom_glass_v4` | `{'effects': ['aberration']}` |
| training | 10 | 0 | `minimal_light_v4` | `{'effects': ['vignette']}` |
| training | 1 | 1 | `minimal_light_v4` | `{'crop': True}` |

## Observed transform values

| dimension | values |
|---|---|
| `effect.aberration` | aberration |
| `effect.bloom` | bloom |
| `effect.grain` | grain |
| `effect.scanlines` | scanlines |
| `effect.vignette` | vignette |
| `transform.blur` | 0.3, 0.35 |
| `transform.crop` | true |
| `transform.jpeg` | 86, 90 |
| `transform.noise` | 0.02 |
| `transform.perspective` | 0.015 |
| `transform.resample` | downsample, identity, upsample |
| `transform.rotate` | -0.5, 0.3, 0.7 |

## Defects

0 defects.

- none

