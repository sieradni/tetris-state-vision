# EXP-066 - the ghost shadow: the fourth mechanism is refused, and the bound turns out to be a corpus bound

Status: **falsified at its precondition**. The new statistic is real, is measured, and is not a
reparameterisation of the thirty per-cell features - but the evidence it reads is never drawn in
this population. All `35` anchored active cells sit on ink with no ghost cell below them, so the
reduced-alpha hard-drop ghost is hidden under the opaque piece in every case the mechanism would
have to decide. The read is unchanged at fixed `3` / exact `26`.

## 1. What was tested, and why it is new evidence

The three refused mechanisms read the cell's own patch: its spread (EXP-063, r9), its ink mass
(EXP-064, r11) and the thirty committed statistics around it (EXP-065, r14). This card reads the
*column below* the cell, where the corpus draws the active piece's hard-drop ghost at
`ghost_alpha 110` of `255` as a tint of the piece's own colour. That is a different object from
every per-cell statistic in the population: the patch mean and the three patch standard deviations
of one cell cannot express "there is a reduced-alpha copy of my colour twelve rows below me".

`scripts/regime_ghost_shadow.py` declares eight label-free column statistics per cell at the
granted frame - `own_ink`, `shadow_peak` (largest `ink * hue_match` below), `shadow_gap`,
`shadow_mass`, `faint_ratio` (peak ink over own ink), `paper_gap` (rows under the committed empty
bound immediately below), `ink_offset` and `under_ink` - and the admission predicate. No new
constant is introduced: the only bound is EXP-064's committed `0.15`, used to say what paper is.
`scripts/regime_ghost_audit.py` fits the committed head family (one linear `3`-class softmax,
uniform weights, leave-one-ancestry-group out) on `ghost` (the eight statistics, primary) and
`ghost_ink` (the eight plus the two committed ink readings).

The card also registered that the *precondition* is part of the object: a piece that rests on its
landing position has its ghost under itself, and no statistic can read a tint that was never
drawn. The run therefore counts how many anchored active cells have a ghost cell below them in
their own column and paper under them.

## 2. Gates

Receipt `runs/regime-ghost-r16-job.json` (`passed`, exit `0`, `19.955` s, peak `565,530,624` B,
`28` items, one thread, head `40fb869`, `git_dirty: false`), report `runs/regime-ghost-r16.json`.
Every earlier number is green before this arm's verdict: `28/28` committed feature hashes, fixed
logit difference `4.98282851424392e-07`, the operative read `309/16/0`, the stage mean `0.329292`
cells, fixed stage `32` / `24`, strict `7` / `25`, true `16` / `19`, the committed 4-class head at
`28`/`25`/`17`, `8`/`23`/`21`, `11`/`19`/`15`, and the EXP-065 layer controls exactly -
`ink_only` `5` admitted / fixed `2` / exact `27`, `layer_only` `4` / `4` / `25`,
`layer_and_ink` `3` / `3` / `26`, `board_both` head `11` / `22`.

One receipt precedes it and is retained: `runs/regime-ghost-r15-job.json` (`failed`, exit `1`,
`16.958` s, head `69913a9`, `git_dirty: false`). The ghost block read the granted lattice from
`targets`, which an earlier block in the same harness rebinds to the list of threshold targets, so
the first column profile raised `TypeError`; no report was written (V-300). The card was amended
to point at r16 before any study receipt existed.

## 3. The supply count is the result

`0` of `35` anchored active cells have a ghost cell strictly below them in their own column, `0`
have paper immediately below (`paper_gap 0.0` throughout), and `0` have both. Every anchored active
cell sits directly on ink, so its board's ghost cell for that column is occupied by the stack: the
tint is drawn under an opaque piece, or not drawn at all.

The disputed cells show the same absence, from both sides:

| cell | truth | `paper_gap` | `shadow_gap` | `faint_ratio` | `under_ink` | head class |
|---|---|---|---|---|---|---|
| `-v1` `42` | locked | `0.0` | `0.6` | `1.121672` | `8.195405` | `active` |
| `-v1` `52` | locked | `0.0` | `0.55` | `1.287195` | `0.842433` | `active` |
| `v35` `172` | active | `0.0` | `0.05` | `0.987615` | `12.645021` | `active` |
| `v35` `182` | active | `0.0` | `0.05` | `0.946931` | `11.973961` | `active` |
| `v35` `192` | active | `0.0` | `0.0` | `0.0` | `0.0` | `active` |

`-v1`'s pair has no paper under it and its only column evidence is full-strength ink `11`-`12`
rows below (`faint_ratio` above `1`, i.e. stack, not a reduced-alpha ghost). `v35`'s three cells
are contiguous piece cells whose row below is the next cell of the piece (`faint_ratio` `0.95`-
`0.99`), and the bottom one has nothing below at all. There is no ghost in any of the five.

## 4. The arm's decision

The primary `ghost` head reads all five disputed cells `active` and admits none of the `19`
differing cells: fixed `3 -> 3`, exact `26 -> 26`, `1` FP / `2` FN, per-board delta `{}`, group
`{-v0 0, -v1 2, -v2 0, v35 1}`, `no_regress: true`, `accepted: false`, `kill: true`.

The head's whole-population read is weak and says the same thing: `ghost` is `27` locked errors /
`10` exact with locked recall `0.964401` and active recall `0.6`; `ghost_ink` is `13` / `19` with
`0.980583` and `0.8`. Without a rendered ghost, the eight statistics reduce to "how much ink is
below me", which is the stack.

The controls separate the ingredients:

| arm | admitted | fixed errors | exact | v35 |
|---|---|---|---|---|
| `ghost_only` (no ink test) | `5` | `8` | `22` | `1` |
| `ghost_and_ink` (the declared rule) | `0` | `3` | `26` | `1` |

The sensitivity arm `ghost_ink` admits `1` cell - `-v1` `42`, which it calls `locked` where the
primary calls it `active` - and reads fixed `2` / exact `26` with `-v1` at `1` and v35 at `1`, no
regression. It is not the registered rule, it does not clear the pair, and the receipt cannot
attribute its single admission between the ghost statistics and the two ink readings it also
carries; it is reported as a sensitivity, not as a gain.

## 5. Prediction miss, stated

Registered: fixed `2`, `-v1` `0`, `-v0` `0`, `-v2` `0`, `v35` `2`, exact `27`,
`no_regress: false` - the shape in which the head calls all five `locked` and admits them, as the
ink rule did. Measured: fixed `3`, `-v1` `2`, `-v0` `0`, `-v2` `0`, `v35` `1`, exact `26`,
`no_regress: true`, `0` admitted. The registered risk - that the far stack in `-v1`'s column would
be read as evidence of active and the pair refused - is what happened; the primary shape did not.
`prediction.misses` names `["fixed_errors", "v1", "v35", "exact"]`.

## 6. Separability, on the new statistics

Over the `19` differing cells (`5` gain, `14` loss) the best single-threshold accuracy of each new
statistic is:

| statistic | gain range | loss range | best accuracy |
|---|---|---|---|
| `faint_ratio` | `0.0` - `1.768952` | `0.0` - `1.103187` | `0.894737` |
| `shadow_gap` | `0.0` - `0.6` | `0.0` - `0.15` | `0.842105` |
| `ink_offset` | `0.0` - `0.6` | `0.0` - `0.15` | `0.842105` |
| `paper_gap` | `0.0` - `0.6` | `0.0` - `0.0` | `0.789474` |
| `own_ink` | `0.0` - `9.404787` | `4.952303` - `12.80359` | `0.736842` |
| `shadow_peak` | `0.0` - `9.955302` | `0.0` - `12.645004` | `0.736842` |
| `shadow_mass` | `0.0` - `0.932126` | `0.0` - `1.23093` | `0.736842` |
| `under_ink` | `0.0` - `8.195405` | `0.0` - `12.645021` | `0.736842` |

No statistic separates the classes, and the best value `0.894737` is exactly the ceiling the thirty
per-cell statistics already had (`strict_ink`, `strict_logit`). `paper_gap` has no range overlap at
all and still only reaches `0.789474`, because its only positive gain is `v35` `33`, an *empty*
cell whose refusal is a gain for a different reason.

## 7. What a fourth mechanism actually rules out

The claim after EXP-065 was that the two classes are "separated by the label, not by these thirty
local statistics at these cells". EXP-066 sharpens it in one direction and narrows it in another:

- **Rules out:** any per-cell function of the visible local raster on this population, including a
  statistic that looks outside the cell's own patch. The one channel that could carry an active
  cell's layer - its hard-drop ghost - is not rendered where it would have to be read, and the
  statistic that looks for it finds stack.
- **Does not rule out:** a capture in which the ghost *is* visible. In this population the active
  piece is drawn resting on the stack (`0` of `35` anchored active cells have a ghost cell below
  them and `0` have paper below), so the mechanism was never given its evidence. That is a
  property of the corpus capture, not of the reader.
- **Does not move:** the best single-threshold separation on the disputed cells is still
  `0.894737`, the fixed read is still `3/2,986 = 0.1005%` (`1.15x` the `0.0871%` structural
  requirement), the head is still `8/2,986 = 0.2679%` and diagnostic only, and nothing is promoted.

So the residual line is closed on four mechanisms, and the bound it supports is a corpus bound:
at this capture policy the three cells cannot be decided from the pixels, because the only
layer-specific pixel evidence is occluded by construction.

## 8. The next object

Two objects, in order, and neither is a re-run of this card.

1. **A capture policy that renders the ghost.** The mechanism is untestable until the active piece
   is drawn above its landing position in enough boards. That is a generator axis, so it needs the
   seven answers, its own card and a `corpus_audit` gate before it can produce a number; the count
   this receipt supplies is the bar it must move (`0` of `35` today).
2. **The converged-fit capacity ladder.** EXP-053 measured the `240`/`1,024` baseline as an unstable
   fit rather than a capacity point, so the model-side ladder still has to be re-derived from a
   converged fit. That is a training question and is priced separately.

No lattice, head, weighting or appearance arm is reopened here.

## 9. Limits

- The statistic reads one column at the granted frame; a shape-aware or two-dimensional shadow
  model is not tested, and the population would not supply its evidence either (`0` of `35`).
- One linear head family on eight column statistics; no seed spread.
- The head is fitted on the same `28` boards it is scored on, leave-one-group out; the population
  is the training mix, so every number is a diagnostic.
- The ghost *state* is read only to count supply; no feature sees it.
- The granted frame is the board's own lattice, so the admission arm is an instrument and a
  teacher, never a shipped reader.
- r15 is retained as the failed attempt; its only difference from r16 is the lattice lookup.

## 10. Reproduce

    python scripts/regime_ghost_audit.py --output runs/regime-ghost-r16.json
    python scripts/run_bounded.py --memory-mib 1200 --wall-seconds 900 --work-items 28 \
      --threads 1 --receipt runs/regime-ghost-r16-job.json -- \
      ".venv\Scripts\python.exe" scripts/regime_ghost_audit.py \
      --output runs/regime-ghost-r16.json

Module digests in the r16 receipt: `scripts/regime_ghost_shadow.py`
`92f077ff679d2d4bf68c05e4254a537e5fe156d8a084a5e1a1df2deb927c8a50`, `scripts/regime_ghost_audit.py`
`1b158bfaa705a9c495c7d81ef431ca4582dd4581fbcd5077a895369b70f20c98`, with the reused
`scripts/regime_layer_head.py`, `scripts/regime_cell_admission.py`,
`scripts/regime_threshold.py`, `scripts/regime_tie_threshold.py`, `scripts/box_search.py`,
`scripts/floor_snap.py`, `scripts/stage_basis_audit.py`, `scripts/joint_layer_read.py`,
`scripts/pixel_ceiling.py`, `scripts/column_consensus.py`, `scripts/m48_geometry_read.py`
and `scripts/pixel_query_deciding_read.py` at the digests the receipt records. Weight identity
`c0b5b783fc117078ddb5e26246b31c1feaabf633512c87b945df9219e334ab49`.

## Errata (2026-11-27): the column was read upward

EXP-067 (V-301) found that this instrument's `below` was the rows *above* the cell: the board
lattice is bottom-first (`v` points up the image), so `range(row+1, ...)` walks up the board and
the supply test `ghost_row > line` counts ghosts above. The corpus spawns the active piece at the
top with its hard-drop ghost at the landing below it, so the "never rendered" conclusion of
sections 1 and 5 is wrong for this population: r18 measures a ghost below `19` of the `35`
anchored active cells. The r16 numbers are retained unedited as the mirrored-profile measurement
(a statistic of the column above each cell); no decision, gate or count in this page changes, and
the direction-corrected result is in [EXP067_GHOST_DIRECTION.md](EXP067_GHOST_DIRECTION.md).
