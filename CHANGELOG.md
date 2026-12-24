# Changelog

All notable changes to this project are recorded here. Versions follow the policy in
[docs/RELEASES.md](docs/RELEASES.md): the package version, `api.API_VERSION` and the
document schemas move independently, and a release is cut only after the wheel is
built and verified.

Every read is a review request. Nothing in this changelog is an accuracy claim, and a
release does not promise a complete screenshot parser.

## [Unreleased]

## [0.5.12] - 2026-12-23

### Added

- A second reader for games that look unlike the ones the parser was built on. It uses no colour
  and is asked only when the first read is doubtful. On screenshots of `28` open-source games that
  nobody tuned on, `8` read exactly, against `2` in `0.5.11`. On a first set of such games `12` of
  `27` held screenshots read exactly, against `0`, and `31` of the `43` used in development, against
  `1`. Most unfamiliar games still get at least one field wrong, and the confidence check cannot be
  relied on there, so review the read.
- `scripts/read_snapshot.py record --games` scores the new fixtures `open-games-r1` and
  `open-games-r2`.

### Changed

- A clean read takes about a third of the time: `3.3` times faster at the median on `24` real
  screenshots and one thread. The speed change by itself moved no output on `3,185` reads.
- Boards that look different from the development games read better: light or tinted
  playfields, blocks drawn with a gap, dotted or tinted ghosts, white previews, and
  previews in a row above the board. On three synthetic clients that were never looked at,
  exact fields rose from `63` to `172` of `182`. On real frames of familiar games the change is
  small: `1,173` to `1,200` of `1,309` held variants before the second reader was added, which
  lost none of them ([docs/REAL_SCREENSHOT_CONDITIONS.md](docs/REAL_SCREENSHOT_CONDITIONS.md)).
- A cell partly under a flat cover is judged on its visible part.
- Slate and pale tinted blocks on a dark playfield are read as blocks, and the lighter
  squares of a checkered playfield as empty.
- A falling piece cut off by the top of the board is named from its darker ghost.
- Boards with cells that are not square are read when the frame shows their top.
- A letter of the HOLD title is no longer read in place of a dim held piece.
- A game window on a detailed wallpaper, or lying over other windows, is found by its edges
  and read alone. Real frames held back from development, placed on six drawn desktops, read
  exactly `645` times of `714`, against `396` before this change. These are drawn desktops,
  not real desktop captures.
- A number or an outlined word floating over the stack no longer turns the blocks under it
  empty. With one drawn over held screenshots, `216` of `232` read exactly under a number,
  against `131`, and `100` of `116` under a word, against `53`.
- A faint glow on a dark playfield is no longer read as blocks, and a very dark landing
  marker on black is read.

### Fixed

- A striped or tiled picture beside the board could stop the read with "queue capacity
  exceeded".
- A landing marker drawn in grey among grey blocks is reported as the ghost and no longer as
  four locked blocks.

No API or schema change: `api 1.0`, document schema `1.4`, state schema `1.1`. The real-screenshot
scorecard reads `138/154` with two corrected labels, `137/154` with the labels used before
(`137/154` in `0.5.11`).

## [0.5.11] - 2026-12-23

### Changed

- Screenshots taken under different conditions read more reliably. On `119` real frames
  held back from development, each changed in eleven ways that leave the board the same
  (size, window margins, crop, JPEG, brightness, colour order), whole-frame exact reads
  rose from `1,081/1,309` to `1,173/1,309`. The gain is in two places: a game window on
  a plain desktop, and brighter or darker captures. Resizing, JPEG and cropping are
  about unchanged, and a window on a detailed wallpaper is not improved
  ([docs/REAL_SCREENSHOT_CONDITIONS.md](docs/REAL_SCREENSHOT_CONDITIONS.md)).
- A small playfield can sit anywhere in the frame when the usual search finds nothing.
- Large timer digits, coloured captions and flat covers over the board are less often
  read as garbage.

### Fixed

- 4K and 8K screenshots are read. The input limit was 8 million pixels, which refused a
  3840 x 2160 capture; it is now 34 million. Larger frames are read on a reduced copy and
  the board position is reported in the original image's pixels.

The `154`-frame real-screenshot scorecard is unchanged at `137/154`. No API or schema
change: `api 1.0`, document schema `1.4`, state schema `1.1`.

## [0.5.10] - 2026-12-22

### Changed

- Improved the clean structural read on real screenshots and varied video frames:
  short playfields are admitted by the lattice search only with a near-complete
  frame border and a frame-centred playfield, the side-panel reader separates
  merged preview columns, chooses the hold card by area in its band, filters
  previews by column cluster and drops small extra icons near the main queue,
  flat dark saturated UI bars are rejected while gray held bars and outlined small
  holds stay pieces, the queue trimming keeps the main preview run and drops
  detached preview boxes, and the active/ghost pass treats dim-coloured ghosts
  and flat background patches as separate from the active piece while counting
  bright partially clipped visible cells. On the frozen fixtures the clean read
  reads `137/154` whole-frame exact (`124/154` baseline, thirteen gains, zero
  exact regressions), clean-PNG `47/49` (hold `48/49`), video-match `61/61`,
  event/diagram `4/4` and varied `25/40` (hold `34/40`), with board F1 `0.9595`,
  ghost exact `146/154`, and the four guard fixtures at `107/151`, `27/32`,
  `22/36` and `30/30` exact with zero exact regressions
  ([docs/REAL_SCREENSHOT_SCORECARD_R5.md](docs/REAL_SCREENSHOT_SCORECARD_R5.md)).
  Every read remains a review request. No API or schema change: `api 1.0`, document
  schema `1.4`, state schema `1.1`.

## [0.5.9] - 2026-12-21

### Changed

- Improved the clean structural read on real event/scenery screenshots and frameless
  solver board diagrams: a bare 10x20 diagram is recovered from its full cell-line
  support, snow-capped and frosted garbage/previews stay occupied, active and ghost
  cells read at their visible landing cells, and a separated weak inner floor line
  bridges thick bottom frames without climbing a full-cell grid line. On the frozen
  fixtures the new `event-r2` set reads `3/3` exact and the new `diagram-r1` card
  reads `1/1` exact (board, queue, hold, active and ghost all `1.0000`), with
  corpus `166/166`, robustness-r1 `30/30`, independent `9/9`, video-match-r1/r2/r3
  and independent-r3 exact; calibration-r2 improves to `107/151` and piece-types-r1
  to `1,427/1,431` typed cells (`26/30` typed-exact, `1` wrong, `3` unknown) in
  [docs/REAL_CLEAN_EVENT_R2.md](docs/REAL_CLEAN_EVENT_R2.md). Every read remains a
  review request. No API or schema change: `api 1.0`, document schema `1.4`, state
  schema `1.1`.

## [0.5.8] - 2026-12-21

### Changed

- Improved the clean structural read on real TETR.IO screenshots: short-height side-crop
  playfields are found with a guarded `0.55` height gate, dim gray hold pieces are read,
  queue and hold are assigned by side with dark-panel small-cell assembly, blurred
  non-square I previews are kept only when their cell centres are solid, bottom-frame
  compression ringing climbs to the inner floor, pale bright ghosts are accepted, and
  hollow gray UI glyphs stay out of garbage while textured garbage stays occupied. The
  panel reader also reads tall queue strips below the board bottom and neutral outlined
  previews on dark panels. On the
  frozen fixtures the clean read now scores calibration-r2 `104/151` exact (`147/151`
  hold), holdout-r1 `27/32`, holdout-r2 `22/36` and the new 9-frame `video-match-r3` set
  `9/9` exact with board F1, queue, hold, active and ghost all `1.0000`
  ([docs/REAL_CLEAN_GAPS_R1.md](docs/REAL_CLEAN_GAPS_R1.md),
  [docs/REAL_CLEAN_VIDEO_MATCH_R3.md](docs/REAL_CLEAN_VIDEO_MATCH_R3.md)); the 166-frame
  corpus, video-match-r1/r2, robustness-r1 and the other frozen fixtures stay exact with
  zero frame regressions. Every read remains a review request. No API or schema change:
  `api 1.0`, document schema `1.4`, state schema `1.1`.

## [0.5.7] - 2026-12-20

### Added

- Locked board cells now carry a piece type (`I`, `O`, `T`, `S`, `Z`, `J`, `L`) read from the
  frame's own queue/hold/active palette, with missing panel types named by a fitted palette
  prior and tinted or ambiguous cells left `semantic=None`; opaque garbage cells are `G`.
  Measured on a new frozen 30-frame agent-labelled real-screenshot fixture (`1,421/1,431`
  typed cells correct, `0` wrong assertions, `783/783` garbage cells correct, `24/30`
  typed-exact frames; dev `99.14%`, test `99.51%`) in
  [docs/REAL_CLEAN_PIECE_TYPES.md](docs/REAL_CLEAN_PIECE_TYPES.md); the 166-frame corpus
  cross-check stays `166/166` exact and every read remains a review request. No API or
  schema change: `api 1.0`, document schema `1.4`, state schema `1.1`.

## [0.5.6] - 2026-12-20

### Changed

- Improved the clean structural read on TETR.IO replay/video screenshots: border snapping
  with a square-pitch guard keeps double frame lines aligned to cells, dark playfield
  scenery and pale bright panel backgrounds stay out of locked cells and minos,
  translucent neutral ghosts and tinted active pieces are read at their landing and
  visible cells, pale cream background does not become a coloured mino, and hold/queue
  panel preview reading handles small and merged icons. Measured on the frozen 20-frame
  agent-read video-match fixture (`0/20` baseline to `20/20` exact after the fixes) in
  [docs/REAL_CLEAN_VIDEO_MATCH.md](docs/REAL_CLEAN_VIDEO_MATCH.md); every read remains a
  review request. No API or schema change: `api 1.0`, document schema `1.4`, state schema
  `1.1`.

## [0.5.5] - 2026-12-18

### Added

- Calibrated clean-read confidence in every read document: the `confidence` block
  (`clean-confidence-r5`) reports `in_envelope`, `uncertain` or `refused`, the explicit
  envelope gate reasons and the measured frame features. A read without a clean lattice,
  or with a failed envelope gate, is `refused`; `in_envelope` is not an accuracy
  guarantee. Measurements and limits are in
  [docs/REAL_CLEAN_HOLDOUT_R2.md](docs/REAL_CLEAN_HOLDOUT_R2.md).
- Clean-read coverage for rotated (about +/-8.5-11.5 degrees), downscaled, compressed,
  blurred, perspective-skewed and partially occluded screenshots, and for clipped active
  pieces reported with their visible cells (one to four cells) while overlay-hidden
  cells stay in the footprint.

### Changed

- Improved clean-read lattice scoring, queue panel selection, active shape selection,
  ghost hints and panel preview reading, measured on the calibration-r2 fixture, blind
  holdout-r1 and holdout-r2 and the frozen fixtures
  ([docs/REAL_CLEAN_HOLDOUT_R2.md](docs/REAL_CLEAN_HOLDOUT_R2.md),
  [docs/REAL_CLEAN_ROBUSTNESS_R1.md](docs/REAL_CLEAN_ROBUSTNESS_R1.md)).
- No API or schema change: `api 1.0`, document schema `1.4`, state schema `1.1`.

## [0.5.4] - 2026-12-17

### Added

- Structural clean read for clean, unrotated real screenshots. The read path finds the
  board frame, then reads the locked board (including floating cells and garbage), queue,
  hold, active piece and ghost with image-generic rules, and falls back to the packaged
  learned model when no clean frame or queue panel is found. Measurements and limits are in
  [docs/REAL_CLEAN_ACCURACY.md](docs/REAL_CLEAN_ACCURACY.md),
  [docs/REAL_CLEAN_INDEPENDENT.md](docs/REAL_CLEAN_INDEPENDENT.md) and
  [docs/REAL_CLEAN_INDEPENDENT_R2.md](docs/REAL_CLEAN_INDEPENDENT_R2.md). Every read is
  still a review request, and this release makes no accuracy claim.
- Clean-read coverage for bright GOAL panels, outlined and small preview cells, dark
  backgrounds and rock textures, translucent and dark ghost styles, tall UI screenshots
  with a lower playfield, and active pieces tinted by a translucent banner.

### Changed

- Improved clean-read frame detection, panel piece selection and cell classification,
  measured on the 166-frame fixture and on held-out and blind independent screenshots
  (see the reports above).
- No API or schema change: `api 1.0`, document schema `1.4`, state schema `1.1`.

### Research record

- EXP-227 (2026-12-16): the 3-seed report records that a one-sixteenth diagonal-offset jitter mixture (`[0.75, 1.0]` cells) on the EXP-224 wider-context reader clears the `0.975000` learned-frame bar (`0.982489`/`0.982260`/`0.983599` against baseline `0.956647`/`0.946244`/`0.969402`) and the `0.980000` truth-frame bar (`0.984379`/`0.989986`/`0.990104` against `0.958018`/`0.960227`/`0.970327`) in every seed, beats its matched control (`+0.929179`/`+0.925553`/`+0.940712`), and clears every client median, mild gate and geometry variant, but refuses claim `2` in seed `1` on the diagonal `(1.0, 1.0)` stress condition (`0.643923` against `0.669556`, `-0.025633`, `0.005633` beyond the `-0.020000` margin); truth false positives are `128`/`73`/`72` against `317`/`229`/`244`; no kill fires, all nine gates pass at clean `d278782`, and attribution is `sparse-diagonal-mixture-lifts-but-ood-short`.
- EXP-226 (2026-12-16): the 3-seed report records that a one-eighth diagonal-offset jitter mixture (`[0.75, 1.0]` cells) on the EXP-224 wider-context reader clears claim `2` in every seed (diagonal stress `0.656997`/`0.658488`/`0.662905` against baseline `0.663170`/`0.669556`/`0.654781`, differences `-0.006173`/`-0.011068`/`+0.008124`) and lifts truth-frame pooled F1 to `0.989408`/`0.986594`/`0.978251` against `0.958018`/`0.960227`/`0.970327`, while the `0.975000` clean bar is still refused in seeds `1` and `2` by `0.001861` and `0.000234` (`0.975663`/`0.973139`/`0.974766` against baseline `0.956647`/`0.946244`/`0.969402`); control is `0.046855`/`0.058922`/`0.045360`, claims `2`, `3` and `4` are met, no kill fires, all nine gates pass at clean `506ed4b`, and attribution is `light-diagonal-mixture-subfloor-or-mixed`.
- EXP-225 (2026-12-16): the 3-seed report records that a three-component diagonal-offset jitter mixture on the EXP-224 wider-context reader closes the diagonal `(1.0, 1.0)` stress shortfall in every seed (`0.664091`/`0.667300`/`0.666940` against baseline `0.663170`/`0.669556`/`0.654781`, differences `+0.000920`/`-0.002255`/`+0.012160`) and clears the sweep and geometry variants, but falls below the `0.975000` clean bar in every seed (`0.966795`/`0.972627`/`0.956418` against baseline `0.956647`/`0.946244`/`0.969402`) and refuses claim `2` in seed `2` on the `fourtris` median (`0.973913` against `1.000000`, `-0.026087`); truth-frame pooled F1 is `0.977976`/`0.983454`/`0.966061` against `0.958018`/`0.960227`/`0.970327`, control `0.054257`/`0.060165`/`0.046494`, claims `3` and `4` are met, no kill fires (seed `1` clears the truth bar), all nine gates pass at clean `675b05e`, and attribution is `diagonal-mixture-subfloor-or-mixed`.
- EXP-224 (2026-12-16): the 3-seed report records that a residual wider-context whole-board reader lifts learned-frame pooled F1 to `0.980776`/`0.982154`/`0.986272` against the reproduced EXP-214 baseline `0.956647`/`0.946244`/`0.969402` and truth-frame pooled F1 to `0.976079`/`0.991856`/`0.991514` against `0.958018`/`0.960227`/`0.970327` (control `0.056693`/`0.057779`/`0.042956`); all nine gates pass at clean `47ddff8`, claims `1`, `3` and `4` are met, claim `2` is refused only in seed `1` on `offset_xy_1.0` (`0.645638` against `0.669556`, `-0.023918`), no kill fires, and attribution is `wider-context-lifts-but-ood-short`.
- EXP-223 (2026-12-16): the 3-seed report records that a learned vertical detector trained on the ten fitted clients fits those layouts (`0.714286`/`0.589286`/`0.625000` IoU share, `0.048047`/`0.131088`/`0.207745` cells) and reaches no held-out board (`0.000000` share on all `84` decision boards, held-out real-match median error `2.651376`/`2.331783`/`2.287521` cells, held-out layout `3.676548`/`4.045755`/`4.949842`, pooled `2.659734`/`2.347647`/`2.607835` against `0.60`); all nine gates pass at clean `b2e196c` (receipt `runs/exp223-learned-panel-row-job.json`, `1,937.272` s, peak `2,192,986,112` B under `5,632` MiB), both claims are refused, the kill fires in every seed, and the learned-detector cue on the fitted-layout split closes.
- EXP-222 (2026-12-16): the 3-seed report records that label-free test-time rotation canonicalisation by reader confidence keeps clean pooled F1 (`0.962183`/`0.941997`/`0.970224` against baseline `0.956647`/`0.946244`/`0.969402`) but degrades rotated boards (`client_rotate_+5` `0.567876`/`0.552090`/`0.608498` against `0.722689`/`0.727723`/`0.731937`), refuses the rotation-gap and geometry claims, meets the clean, control and clean-frame-error claims, and fires the kill in every seed; report `docs/exp222-canonical-clean-head.json`.
- EXP-221 (2026-12-16): the 3-seed report records that a 12-epoch clean-warm-started rotation fine-tune still loses clean and aspect precision (candidate clean pooled `0.896860`/`0.901535`/`0.863155` against baseline `0.956647`/`0.946244`/`0.969402`, aspect losses up to `-0.118100`), refuses the rotation-gap, clean, geometry and clean-frame claims, meets the control claim (`+0.894263`/`+0.899735`/`+0.802912`), and fires no kill; report `docs/exp221-warm-start-rotation.json`.
- EXP-220 (2026-12-16): the 3-seed report records that confidence-based selection between the exact clean and rotated specialist arms fires the kill in every seed (seed 0 `client_rotate_+5` `0.763559` below `0.800000`; seeds 1 and 2 candidate minus control `-0.063864` and `0.008321` below `0.020`), refuses all five claims, and shows reader confidence is not comparable across arms (`8.818120`/`8.988641`/`8.766994` against `8.044048`/`8.536444`/`8.520316`) while the truth oracle selector reaches `0.968241`/`0.969428`/`0.969992`; report `docs/exp220-confidence-dual.json`.
- EXP-219 (2026-12-16): the 3-seed report records that the teacher-anchored rotation-augmented frame head keeps the rotation gain (`client_rotate_+5` candidate `0.921977`/`0.951395`/`0.914020` against baseline `0.722689`/`0.727723`/`0.731937`), control and clean-frame-error claims, refuses the clean-population claim (`0.896088`/`0.916854`/`0.896939` against baseline `0.956647`/`0.946244`/`0.969402`) and the geometry-variant claim (aspect differences `-0.087628`/`-0.071305`, `-0.065654`/`-0.011322`, `-0.106106`/`-0.103714`), and does not fire the kill; report `docs/exp219-teacher-anchored-rotation.json`.
- EXP-218 (2026-12-16): the 3-seed report records that the gated dual-head candidate gate under-routes large rotations (0%/53.333%/1.667% routed at `client_rotate_-5`, 25%/53.333%/0% at `+5`, clean 0%), fires the kill on `rotate_plus5_below` in seeds 0 and 2 (`0.722898`/`0.706661` below `0.800000`), refuses rotation-gap and geometry-variant claims while meeting the clean, control and frame-error claims; report `docs/exp218-gated-dual.json`.
- EXP-217 (2026-12-16): the 3-seed report records that the separate orientation head fires the kill in every seed (`client_rotate_+5` candidate `0.683160`/`0.703572`/`0.678954` against baseline `0.722689`/`0.727723`/`0.731937` and below `0.800000`), refuses rotation-gap, clean-population and geometry-variant claims, and shows under-corrected large rotations (`-4.421175`/`-3.743403`/`-4.122912` degrees predicted against `-5`) plus a `fit`-scaled correction warp; report `docs/exp217-orientation-frame.json`.
- EXP-216 (2026-12-16): the 3-seed report records that mixture frame augmentation (`0.5` unrotated, `0.5` rotated in `[-8, 8]` degrees) keeps the rotated localisation gap closed (`client_rotate_+5` candidate `0.925717`/`0.940752`/`0.919052` against baseline `0.722689`/`0.727723`/`0.731937`) while the clean-population claim (`0.885189`/`0.904880`/`0.896139` against baseline `0.956647`/`0.946244`/`0.969402`), geometry-variant claim and clean-frame-error claim are refused; report `docs/exp216-mixture-frame.json`.
- EXP-215 (2026-12-15): the repaired 3-seed report records that rotation augmentation of the frame head closes the rotated localisation gap (`client_rotate_+5` candidate pooled `0.910922`/`0.930153`/`0.957892` against baseline `0.722689`/`0.727723`/`0.731937`) while the clean-population claim (`0.915730`/`0.914941`/`0.921413` against baseline `0.956647`/`0.946244`/`0.969402`) and the geometry-variant claim are refused; defect V-428 records that attempt 1 scored every variant arm in the baseline frame, and its evidence is retained under `runs/exp215-rotation-frame-attempt1*`.

## [0.5.3] - 2026-12-13

### Added

- A GitHub release is an update channel. `update`, `update --check` and
  `update --feed <url> --save` install an `http(s)` feed by naming the newest wheel's own
  URL - `https://github.com/<owner>/<repo>/releases/latest/download/<wheel>` - instead of
  handing the folder to `--find-links`, because a release page serves files by name and
  lists no folder. Nothing else about the command changes, no TLS certificate has to be
  installed for a public repository, and a folder or `file://` feed still uses
  `--find-links`. A wheel installed by URL keeps the `[train]` dependency the environment
  already has, and is never given one it lacks.
- `scripts/github_release.py`: attaches `feed.json` and every wheel it lists to a release
  with `gh release create`, after checking each wheel's size and digest against
  `feed.json`. Without `--publish` it only prints the plan, and `--publish` refuses to run
  without the owner's release notes.

### Changed

- An install older than `0.5.3` reads a feed with `--find-links`, which a release page
  cannot answer, so it must install `0.5.3` once by URL before `update` works from
  Releases. [docs/RELEASES.md](docs/RELEASES.md) section 9 states it.

## [0.5.2] - 2026-12-13

### Added

- `tetris-vision update`: the tool finds and applies a newer release from the wheel feed
  itself. `--feed` takes a folder, a `file://` URL or an `http(s)://` URL; `--check` reports
  what is offered and changes nothing; `--save` remembers the feed in the per-user
  configuration (`%APPDATA%/tetris-vision/config.json` on Windows,
  `$XDG_CONFIG_HOME/tetris-vision/config.json` elsewhere, or `TETRIS_VISION_CONFIG`), and
  `TETRIS_VISION_FEED` can supply one for a single run. Applying a release runs that
  environment's own installer (`uv` when it is on the path, otherwise `pip` from the running
  interpreter) against the feed, asks a fresh interpreter what is installed now, and refuses
  to report success unless the version it asked for is the version that answers. The user's
  images, read documents and the configuration file are not touched, and the newest wheel is
  chosen by version rather than by position in the feed. `tetris_vision.update` is the same
  code the command line calls, so a program can check a feed without a subprocess.
- `tetris_vision.panelread`: a learned panel read - one small classifier that names a single icon
  crop, and a layout measured by that same classifier over the generator's declared flows, icon sizes
  and origins. A candidate lattice is accepted only when every slot answers a piece and every box
  between two neighbours answers none, so one icon per slot with a gap between is what is chosen, and
  the ranking uses the weakest slot's margin over the gaps rather than a peak.
  The card is fitted on the crops the search cuts - half-icon shifts, gaps, the panel's outline, the
  side region, the black frame - beside the true slots of three appearance families.
  `src/tetris_vision/example-checkpoint/panel-reader` is the admitted artifact
  (`component_read: admitted`, capacity `16`), so the shipped read now names the queue and the hold
  from the image: the constructed scene (queue `T I Z O S J L T I S O Z L J T`, 15 slots, hold `Z`)
  decodes every slot and the hold exactly in all three visible families (`3/3`,
  [docs/panel-proof-r4.json](docs/panel-proof-r4.json)), and the fifteen held-out rows are `14/15`
  queues and `6/15` holds ([docs/panel-read-r26.json](docs/panel-read-r26.json)). No accuracy is
  claimed on any real population ([docs/QUEUE_HOLD_READ.md](docs/QUEUE_HOLD_READ.md) section 5).
  The lattice's own test now covers the strip's end as well as the gaps between neighbours, and the
  fit teaches the two boxes past the last icon, so a strip is not read as one slot too long.
  The per-slot measurement artifact ([docs/panel-proof-r5.json](docs/panel-proof-r5.json)) lists
  exactly the fifteen constructed queue slots and the hold, each with the expected piece and the
  decoded piece from `ImageParser` -> `decode_partial` -> `decode_components`; the strip's extent
  is a separate record labelled non-slot, because an earlier copy carried an `end` row that
  repeated the last piece and asserted nothing.
  `tetris_vision.render.Scene` draws a queue of up to 16 pieces (it was 10), which is a generator
  limit and not a read change.
- The queue and the hold carry every slot state in the document: `observed`,
  `untyped` (a piece is there, the read will not name it), `empty`, `absent`, `cropped`
  and `unknown`. Only `observed` carries a piece, so a guess can never be read as an
  observation. `abstentions` gains `queue_untyped_slots` and `review` lists it.
- `tetris_vision.runtime.decode_components`: the model's queue/hold head becomes a `Queue`
  and an `Icon`, with a declared `0.9` confidence bar below which a slot is `untyped`.
  An artifact with no head reports the panels `unknown`, never empty
  ([docs/QUEUE_HOLD_READ.md](docs/QUEUE_HOLD_READ.md)).
- `scripts/verify_panels.py`: generate, read, compare the queue and hold slot by slot
  against the scene, and draw the document.
- `tetris-vision draw` and `api.draw`: a read document, or its `state` block, becomes a
  schematic PNG for a person. Unknown cells are drawn as dots, hidden cells with a line,
  the falling piece with a white outline and the landing position dashed, so a refusal
  stays visible. Pillow only: no `train` extra and no checkpoint.
- [docs/IMPROVEMENT_ANALYSIS.md](docs/IMPROVEMENT_ANALYSIS.md): where the core loop is
  still weak - host platforms, the undecoded queue and hold, per-cell confidence - and
  the recommended order to close the gaps.

### Fixed

- `tetris_vision.tool` imported `ctypes.wintypes` at module import, which is a Windows-only
  module, so `api.read` and `tetris-vision read` failed to import on macOS and Linux. The
  import now sits inside the Windows-only memory counter.

## [0.5.1] - 2026-12-12

### Added

- A local wheel feed: `scripts/release.py feed` writes `dist/feed/` (wheels, a PEP 503
  `simple/` tree and `feed.json` with every digest) from the wheels in `dist/`. Install and
  upgrade use `uv pip install [--upgrade] --find-links <feed> "tetris-state-vision[train]"`.
  `scripts/verify_feed.py` proves both commands in one clean environment: install the
  current wheel, upgrade the same environment to the next one, and use the installed tool
  for a CLI read and the console export/validate round trip.

## [0.5.0] - 2026-12-12

### Added

- `tetris_vision.api`: the supported Python surface (`read`, `read_many`, `load`,
  `version_info`, `EXIT_CODES`, `ReadError`). It imports without the `train` extra,
  so a base install can check versions before it installs torch. `API_VERSION` is
  `1.0`.
- `tetris_vision.contract`: the tool name, `API_VERSION` and `DOCUMENT_SCHEMA` as a
  torch-free module.
- `tetris-vision version`: prints the tool, API, document and state versions as one
  JSON object, for update checks and compatibility pins.
- `scripts/release.py`: `check` (version, changelog and documentation agreement),
  `bump` (move the version in every file that carries it) and `manifest` (sha256 and
  sizes for built artifacts).
- [docs/RELEASES.md](docs/RELEASES.md): the version policy, the update path and the
  release steps.
- `examples/integration/`: one runnable program that reads a board through the public
  API and shows what a caller may use.

## [0.4.0] - 2026-12-02

### Added

- `tetris-vision read`: one image or a batch, one checkpoint load, one JSON document
  with `needs_review` or `unsupported`, every refused slot named in `review`, and ten
  registered outcome reasons with their own exit codes.
- A packaged synthetic example checkpoint (`--checkpoint example`) so a clean install
  reads without an external artifact. It is a deterministic fit of the shipped
  generator, not a capture.
- Review console (`tools/viewer`) for a person's recorded corrections, and
  `tetris-vision generate` / `evaluate` / `validate`.
- Document schema `1.4`, state schema `1.1`.
