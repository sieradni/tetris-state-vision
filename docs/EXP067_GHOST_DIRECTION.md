# EXP-067 - the ghost shadow read toward the floor: the first mechanism that moves the fixed count

Status: **refused, and not killed by its own criterion.** Correcting EXP-066's direction puts the
ghost below `19` of the `35` anchored active cells instead of `0`, and the corrected head admits
one of the two `-v1` cells: the fixed read moves `3 -> 2` with no board regressing. Exactness does
not move (`26 -> 26`), `-v1` stays at `1`, and neither disputed board draws a ghost at all. This
is the first "promising but walled" result in the admission line, and the first correction of a
committed instrument that changes a measured count.

## 1. What was wrong

`src/tetris_vision/state.py` defines the board lattice bottom-first: the origin is the bottom-left
boundary and `v` points toward upper rows. On every training capture `v = (0, -16)`, so
`cell_centre(..., row+1)` moves one cell *up* the image. `scripts/regime_ghost_shadow.py` scanned
`list(range(row+1, len(means)))` and `scripts/regime_ghost_audit.py` counted a ghost with
`ghost_row > line`; both walk up the board, while the module's docstring, its feature names
(`under_ink`, `paper_gap`, `shadow_peak`) and the EXP-066 card all say below.

The corpus makes the mistake invisible from the numbers alone. The simulator spawns the active
piece at the top of the well (`active` rows `16`-`17` on `training-20261029-v0`) and draws its
hard-drop ghost at the landing (`ghost` rows `10`-`11`), so the ghost is always below the piece,
with the stack beneath it. Reading upward therefore found the piece's own body: `under_ink`
equalled the neighbouring active cell's `own_ink`, `paper_gap` was `0.0`, and the supply test
reported `0` of `35`. The probe that established this is a three-line inspection of the replayed
state, not a receipt; the correction and its re-run are the receipt.

## 2. Gates

Receipt `runs/regime-ghost-r18-job.json` (`passed`, exit `0`, `62.635` s, peak `564,977,664` B,
`28` items, one thread, head `07eca0b`, `git_dirty: false`), report
`runs/regime-ghost-r18.json`. Every earlier number is green before the arm's verdict: `28/28`
feature hashes, the fixed logit difference `4.98282851424392e-07`, the operative read `309/16/0`,
stage mean `0.329292`, fixed stage `32` / `24`, strict `7` / `25`, true `16` / `19`, the committed
4-class head at `28`/`25`/`17`, `8`/`23`/`21` and `11`/`19`/`15`, and the EXP-065 layer controls
exactly - `ink_only` `5` admitted / fixed `2` / exact `27`, `layer_only` `4` / `4` / `25`,
`layer_and_ink` `3` / `3` / `26`, `board_both` head `11` / `22`.

`runs/regime-ghost-r17-job.json` is a retained instrument failure (`failed`, exit `1`, `62.442` s,
peak `565,620,736` B, head `751b929`, `git_dirty: false`): the new ghost-board recall split read
`row["class"]` off the fixed population, which carries only `locked`/`active` flags, and raised
`KeyError` at report assembly with no report written (V-302). The deciding run is r18; the split
reads `active_flags`.

## 3. Supply

| count | r16 (mirrored) | r18 (corrected) |
|---|---|---|
| anchored active cells | `35` | `35` |
| ghost strictly below in own column | `0` | `19` |
| paper immediately below | `0` | `0` |
| boards that draw a ghost | not reported | `11` of `28` |

The `19` are exactly the anchored active cells on the `11` boards whose client draws a ghost
(`active_cells_on_ghost_boards` is also `19`), and the fall distances are real: `20261029-v2`
target `169` has ghost cells `5` and `6` rows below it in its column. Two of the `17`
ghost-free boards are the disputed ones. `paper_gap` is `0` for every active cell because the
committed `0.15` empty bound admits no grid-lined empty row: empty cells of this population have
`own_ink` up to `0.376`, so the bound is a *patch* bound that does not transfer to a row profile.
`paper_gap` and the offset it feeds are therefore near-degenerate at that bound and the eight
statistics are effectively six; that is a measurement fact for the next card, not a defect - the
bound was declared before the run.

## 4. The arm

| arm | admitted | fixed | FP | FN | exact | delta |
|---|---|---|---|---|---|---|
| `ghost` (primary) | `1` | `2` | `1` | `1` | `26` | `{-v1: -1}` |
| `ghost_only` control | `2` | `3` | `2` | `1` | `25` | - |
| `ghost_and_ink` control | `1` | `2` | `1` | `1` | `26` | - |

The admitted cell is `-v1` `42`, whose below profile is stack (`shadow_peak 0.961427`,
`faint_ratio 0.102401`, `under_ink 0.963058`); the head reads `locked` there and the granted read
is taken. The board still carries its other error, so exactness stays at `26`. `-v1` `52` is not
admitted: the head calls it `active` even though its below profile is stack
(`under_ink 9.404787`, `faint_ratio 1.147568`), so the wall is a decision error on one cell, not a
missing cue.

The card's kill - fixed not strictly below `3`, any board rising, exact below `26` - **does not
fire**: fixed `2`, no board rises, exact `26`. Acceptance also fails, on `-v1` at `1` rather than
`0`, so the arm is refused but survives its own falsification criterion. That is a new outcome for
this line and the reason the next card is the combined statistic rather than a fifth mechanism.

## 5. What the correction buys

- **It moves the count.** The mirrored profile admitted `0` and left `3` / `26`. The corrected
  profile admits `1` and moves `3 -> 2`. The mechanism is no longer information-starved: `19` of
  `35` cells have the cue.
- **The cue is not what moves it.** The head's active recall rises to `0.857143` from `0.6`, but
  it is `0.842105` on the `19` cells of ghost-bearing boards and `0.875` on the `16` cells of
  ghost-free boards. Boards that draw no ghost are read no worse, and the two disputed boards are
  ghost-free, so the admission of `42` comes from the stack-below signature, not from the tint.
- **Separability falls.** The best single-threshold accuracy over the `19` differing cells is
  `0.842105` (`shadow_gap`, `ink_offset`, `faint_ratio`), below the mirrored `0.894737`; `paper_gap`
  has zero range overlap and still reaches only `0.789474`; `under_ink` is `0.736842`.
- **The corpus bound survives, in a sharper form.** It is not that this population hides the
  ghost; it draws one on `11` of `28` boards. It is that the boards whose residual cells decide the
  read are among the `17` that draw none. A capture policy card still has an object - the
  ghost-style axis of the deciding clients - and now a measured count to move: `11` of `28`.

## 6. The sensitivity that is not promoted

`ghost_ink` (the eight statistics plus the two committed ink readings) admits `2` and reads fixed
`1` / exact `27`, with `-v1` `0` and v35 `1`. On the fixed count that would be the best measured
read of the campaign (`1/2,986 = 0.0335%` against r4's `0.1005%`), and it would clear the
acceptance rule the primary just missed. It is not promoted here for three reasons stated before
the run: it was registered as a sensitivity; it carries two ink features whose contribution the
receipt cannot separate from the ghost statistics; and the report records only `-v1`/v35 for it,
not its per-board regression block. The combined configuration therefore gets its own card with
the same gates, a declared prediction and a per-board acceptance rule, rather than a promotion
from a sensitivity.

## 7. Reproduce

    python scripts/regime_ghost_audit.py --output runs/regime-ghost-r18.json
    python scripts/run_bounded.py --memory-mib 1200 --wall-seconds 900 --work-items 28 \
      --threads 1 --receipt runs/regime-ghost-r18-job.json -- \
      ".venv\Scripts\python.exe" scripts/regime_ghost_audit.py \
      --output runs/regime-ghost-r18.json

Module digests in the r18 receipt: `scripts/regime_ghost_shadow.py`
`2b5b235346bbdecb5c2acc7faa838e8c3b8224422fb366784be85b3e7f27fe02`, `scripts/regime_ghost_audit.py`
`dccd26a66517d18030ff11252e423e80aecba128c4070ee3e2c4d7a9a6099b78`, with the reused modules at
the digests the receipt records. r16 is retained as the mirrored-profile measurement and is not
re-scored; r17 is the retained instrument failure (V-302).
