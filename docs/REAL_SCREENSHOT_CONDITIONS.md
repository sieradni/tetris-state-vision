# Real screenshots under changed conditions (EXP-241)

Status: **2026-12-23**, release `0.5.11`. Does the clean read still work when the same
screenshot is resized, cropped, compressed, brightened or captured with desktop around it?

`scripts/metamorphic_real.py` takes `218` distinct real screenshots with agent-read labels and
applies eleven changes that leave the board state the same. The frames are split by a hash of
their id: `99` could be looked at during development, and `119` were only scored. The figures
below are the `119` held frames. "Exact" means board, queue, hold, active piece and ghost are
all right.

| change | `0.5.10` parser | `0.5.11` parser | frames |
|---|---|---|---|
| `channels-gbr` | `116` | `116` | `119` |
| `gamma-0.80` | `61` | `93` | `119` |
| `gamma-1.25` | `84` | `94` | `119` |
| `jpeg-85` | `110` | `112` | `119` |
| `scale-0.40` | `91` | `91` | `119` |
| `scale-0.60` | `102` | `103` | `119` |
| `scale-0.80` | `109` | `110` | `119` |
| `scale-1.30` | `111` | `112` | `119` |
| `trim-1pct` | `110` | `110` | `119` |
| `window-dark-left` | `86` | `116` | `119` |
| `window-light-right` | `101` | `116` | `119` |
| **all eleven** | **`1081`** | **`1173`** | **`1309`** |
| unchanged image | `116` | `116` | `119` |

## What changed in the parser

- **Window margins.** A window on a flat desktop is cropped to its own edges before the read,
  when at least two sides show a straight window edge.
- **Board search.** When the usual search finds nothing, a second search accepts a playfield as
  small as `20%` of the frame height in any position, if it has grid lines or a complete border.
- **Brightness.** Background timer digits, tinted captions and seamless covers are told apart
  from garbage by where they sit relative to the cell grid, not by brightness alone.
- **Large frames.** The input ceiling moved from `8` to `34` million pixels, so 4K and 8K
  captures are read, on a copy reduced to `2,560` pixels on the long side. A small unreceipted
  check on `10` development frames enlarged to 4K read `9/10` exact filling the frame and `9/10`
  inside a `3840x2160` desktop; `0.5.10` refuses all of them. No native 4K capture was available.

## What is still weak

- A window on a detailed wallpaper: `76/119` before, `74/119` after (a diagnostic, not one of
  the eleven registered changes).
- Dark or bright captures still fail about one time in five.
- At `40%` size, `91/119`.
- The confidence gate admitted `486` of the `1,309` changed images, and `47` of those were not
  exact. An admitted read still needs review.

The held frames come from the same clients as the development frames, so this measures robustness
to image conditions. It is not an accuracy figure for new screenshots or unseen clients.

## Since `0.5.11` (EXP-244, not released)

The same `119` held frames read `1,182/1,309` under the eleven changes, against `1,173`. The
unchanged images stay at `116/119` and no change reads fewer frames than before; `gamma-1.25`
moved most, from `94` to `99`. Four of the held frames were opened to repair a defect, and on the
other `115` the count went from `1,134` to `1,142` of `1,265`. A read takes about a quarter of the
time it did.

To see whether the rules are tied to the games they were written on, `scripts/clean_read_zoo.py`
draws clean synthetic clients. Three of them were never looked at. On those, `0.5.11` read `63` of
`182` fields and no whole frame; the current parser reads `135` fields and `16` of `42` whole
frames. One of the three still has no board right. This is a test of generality on synthetic
pictures, not an accuracy figure for real games.

A second pass, EXP-245, reads `1,187/1,309` of the same held variants and `139/154` of the unchanged
scorecard frames, with unchanged held frames still at `116/119`. It adds blocks of any tint on a dark
field, pieces cut by the top border, cells that are not square, and dim held pieces.

A third pass, EXP-247, is about the game's window on a desktop. On the registered wallpaper it reads
`110/119`, against `74`. On six more drawn desktops (a colour gradient, a photo-like landscape, other
windows with text, the landscape resized as a whole, stripes, and a mosaic of tiles) it reads
`645/714` against `396`; stripes and mosaic were never used in development and read `110/119` and
`107/119`. The registered changes read `1,196/1,309`. Unchanged held frames (`116/119`) and the
scorecard (`139/154`) are level. The desktops are drawn, not captured.

A fourth pass, EXP-248, draws things over the board itself. With a white or black counter over the
stack `217/232` held screenshots read exactly, against `131`; with small sparks `111/116`, level; with a
coloured word `55/116`, against `53`. The registered changes read `1,198/1,309`. A fifth pass, EXP-249,
takes the outlined coloured word to `100/116`, a word without an outline reads `94/116` (`93` before),
the counters `216/232` and the registered changes `1,200/1,309`. The
counters are drawn; the two real video frames with a game's own outlined counter are still misread.

## Games the parser was not built on (EXP-250 to EXP-258)

Everything above uses screenshots of a few games. Three draws of README screenshots of other
open-source Tetris games were read from the images by eye before any parser run: `open-games-r1`
(`70`), `open-games-r2` (`28`) and `open-games-r3` (`180`, one per game). The last is split by the name of the game: `84` for development and `96` only scored. Exact means every field the picture shows is right.

| parser | `r3` held, of `96` | `r1` held, of `27` | development, of `155` |
|---|---|---|---|
| `0.5.11` | `7` | `0` | |
| EXP-256 | `47` | `12` | `82` |
| EXP-258 (`0.5.12`) | `56` | `15` | `110` |

**`56/96` is the figure for a game that nobody tuned on**: a little over half of unknown games are
read wholly right. The board alone is right in `73` of `96`, the falling piece in `68`, the queue
in `76`. These games were scored twice, by a refused candidate (`54`) and by this one, and none was
opened. The step from EXP-256 to EXP-258, `9` games, is within what `96` pictures can show by chance
(`10` was the bar), so only the step from `0.5.11` is claimed. The held games of `r1` were
scored nine times and two of them were opened, so read `15/27` with that in mind.

These are README screenshots, chosen by their authors, of upright `10 x 20` games. Games with other
board sizes were left out.

The confidence check does not help on such games: of the `96` it trusted `4` reads, and `2` of them were wrong.

The gain comes from a second reader that uses no colour. It is asked when the first read shows no
ghost, no queue or few previews, no board, a ghost that does not fit, locked cells that look empty or
empty cells that look like blocks. It reads upright `10 x 20` boards only.

**Corrected labels.** In `35` pictures, copies of `10` screenshots, a label counted a grey landing mark
as locked blocks or left a faint one out. `data/real-clean-benchmark/label-corrections-r1.json` lists
them and the scorers apply it; `--as-labelled` scores the fixtures as first written. All figures above
this section use the old labels. Under the corrected ones EXP-249 reads `1,156/1,309` held changed
images and `112/119` unchanged ones; EXP-256 reads `1,199` and `116`, and `138/154` of the scorecard
against `137`. For the table of the release, `0.5.11` was scored again under the corrected labels:
`1,132/1,309` changed images against `1,206` in `0.5.12`, `317/714` on six drawn desktops against `655`.

**Sources.** Each picture names its repository, commit, address and licence in
`open-games-r1-expected.json`, `open-games-r2-expected.json` or `open-games-r3-expected.json`; all come from repositories with an open licence and remain under it.

## Evidence

Card and result: EXP-241 in [EXPERIMENT_CARDS.md](EXPERIMENT_CARDS.md). Reports and receipts:
`docs/evidence/exp241/` (`held-baseline.json` at clean `5c2e39e`; `held-candidate.json`,
`report.json` and `guard-summary.json` at clean `ae7eb33`). For EXP-244: `docs/evidence/exp244/`. For EXP-245: `docs/evidence/exp245/`.
For EXP-247: `docs/evidence/exp247/` (`exp246/` is the refused candidate before it).
For EXP-248: `docs/evidence/exp248/`. For EXP-249: `docs/evidence/exp249/`.
For EXP-256: `docs/evidence/exp256/` (`exp250/` to `exp255/` are the candidates before it).
For EXP-258: `docs/evidence/exp258/` (`exp257/` is the refused candidate before it).
Reproduce the EXP-241 figures:

```powershell
.venv/Scripts/python.exe scripts/run_bounded.py --memory-mib 4096 --wall-seconds 5400 --work-items 2616 --threads 1 --receipt runs/conditions-job.json -- "C:/Users/micha/Code/tetris-state-vision/.venv/Scripts/python.exe" -X utf8 scripts/metamorphic_real.py --split held --workers 5 --report runs/conditions.json
```
