# EXP-069 - the mirrored frame admission: the fixed read is `0` / `2,986`

Status: **accepted.** The one remaining fixed error was the exact mirror of the accepted gate's
case: a stage patch that looks *filled* on a cell whose granted patch is paper. The mirrored
admission - EXP-064's two ink bounds with their roles swapped - admits that cell, and the combined
read is `0` errors over `2,986` cells with `28/28` exact boards and no board regressing. The
prediction registered before the run was exact, with no misses.

## 1. The residual, measured now

`runs/regime-ghost-r19.json` leaves one fixed error: `training-20261035-v2`, target `33`
(column `3`, row `3`), a false positive. This campaign re-read the board from the replay rather
than from the earlier record, and the readings are unambiguous:

- The board has exactly **one** locked cell, at `(5, 3)`. Its only other occupied cells are the
  active piece, a vertical piece in column `2` at rows `16`-`19`; the client draws no ghost.
- At the granted lattice the cell `(3, 3)` centre is `[156.328125, 414.698457]` and its patch
  mean is `[10.0, 15.0, 24.0]` - the board's paper, exactly, with per-channel standard deviation
  `0.0`.
- At the stage lattice the same cell's centre is `[188.625, 415.308333]`, which in the granted
  board's own cell coordinates is `(5.454, 3.463)` - inside the board's single locked cell. Its
  patch mean is `[129.68, 112.04, 40.50]`, that cell's ink.
- The two lattices differ by `+1.907372` cells in x: the detected frame spans `x = 130.0 .. 296.0`
  with `11` column lines and spacing `16.6`, while the granted board's origin is
  `[98.46875, 472.504909]` with `u = 16.53125`.

So the residual was not a corpus ambiguity or an indexing error. Target `33` is column `3`, row
`3` in both the report and the replayed board; its patch is unclamped, `96.3` px from the image
edge, and its stage and granted logits (`9.232493`, `-14.764869`) follow the two patch means. The
stage frame reads the board's only locked cell and assigns it to an empty cell two columns to its
left, because the detected well is displaced by about two cells.

## 2. Why the accepted gate could not see it

The EXP-063/064/068 admission requires the *strict* (stage) patch to be background
(`ink <= 0.15`) and the *granted* patch to be filled (`ink >= 0.35`). It is a false-negative
repair by construction: a cell whose stage patch is genuinely filled can never be admitted,
however wrong the frame is. This cell is the false-positive mirror - stage ink `20.195469`,
granted ink `0.0` - so no amount of head or ghost evidence inside that predicate could reach it.

## 3. Gates

Receipt `runs/regime-ghost-r20-job.json` (`passed`, exit `0`, `54.983` s, peak `565,223,424` B,
`28` items, one thread, head `251985a`, `git_dirty: false`), report
`runs/regime-ghost-r20.json`. Every earlier number reproduces: `28/28` feature hashes, fixed logit
difference `4.98282851424392e-07`, `309/16/0`, stage mean `0.329292`, fixed stage `32`/`24`,
strict `7`/`25`, true `16`/`19`, the 4-class head at `28`/`25`/`17`, `8`/`23`/`21`,
`11`/`19`/`15`, the `ink_only` `5`/`2`/`27`, `layer_only` `4`/`4`/`25`, `layer_and_ink`
`3`/`3`/`26` and `board_both` `11`/`22` controls, the EXP-068 combined read (`1`/`27`, asserted
in the harness before the mirror block runs), the ghost-only arm (`3` admitted, `1`/`27`), the
ghost supply (`19` of `35` on `11` of `28` boards, `with_paper_below 0`) and the ghost-board
split (`0.631579` with a ghost, `0.9375` without).

## 4. The arm

| read | admitted | errors | FP / FN | exact | delta | no regress |
|---|---|---|---|---|---|---|
| r4 tie baseline | - | `3` | `1` / `2` | `26` | - | - |
| mirror alone | `3` | `2` | `0` / `2` | `27` | `{v35: -1}` | `true` |
| EXP-068 combined | `2` | `1` | `1` / `0` | `27` | `{v1: -2}` | `true` |
| **combined + mirror** | `5` | **`0`** | `0` / `0` | **`28`** | `{v1: -2, v35: -1}` | `true` |

The mirrored predicate admits exactly the three `-v35` cells where the stage read says locked and
the granted read says empty - `33`, `170`, `190` - with stage ink `20.195469` / `18.940218` /
`18.948121` and granted ink `0.0` at all three, and no overlap with the ghost admission. `170`
and `190` were already below the `1.5` tie threshold, so admitting them is a no-op; `33` flips to
empty. The two arms' cell sets are disjoint (`2` combined, `3` mirrored), so the combined
admission is `5` cells; an earlier draft of this table printed `4` and is corrected here.
Mirror-alone therefore takes the r4 read `3 -> 2` (`0` false positives, the `-v1` pair
still false negatives); combined with the accepted ghost-and-ink arm it takes fixed `1 -> 0`,
exact `27 -> 28`, and the registered prediction - `mirror_admitted 3`, fixed `0`, exact `28`,
`no_regress true` - is exact.

## 5. What `0 / 2,986` means, and what it does not

It means the fixed locked-cell read is exact on the deciding population **when the granted frame
is available as a per-cell instrument**. That is the same condition every arm in this line has
carried since EXP-063: the admission decides *which* cell to re-read at the granted frame, but the
granted frame itself is an oracle input. The stage frame alone is unchanged at `7` strict errors
(`3` after the tie threshold), and the head is unchanged at `8`/`23`/`21`.

It does not mean:

- that the pipeline registers itself - the residual cell is exactly the demonstration that it does
  not: the board's only locked cell is read as an empty cell because the detected well is `1.91`
  cells to the right, and at the stage frame that cell's patch *is* a locked cell's patch;
- that a release claim follows - the population is the training mix, and DIRECTION section 3 keeps
  deterministic read-outs as teachers and instruments, which this is;
- that held-out clients transfer - no client outside the training mix is measured here.

The board property that makes the stage-frame error irreducible is now stated with this
campaign's readings: `training-20261035-v2` carries a single locked cell, and the stage basis
places it under the empty cell `(3, 3)`, so the pixels sampled are a genuine locked cell's and no
function of them can distinguish the frame error from occupancy. That replaces EXP-060's
"unplaceable in x" assertion with a cell-level alias, and it names the responsible term:
condition 1, registration, not the read.

## 6. Reproduce

    python scripts/regime_ghost_audit.py --output runs/regime-ghost-r20.json
    python scripts/run_bounded.py --memory-mib 1200 --wall-seconds 900 --work-items 28 \
      --threads 1 --receipt runs/regime-ghost-r20-job.json -- \
      ".venv\Scripts\python.exe" scripts/regime_ghost_audit.py \
      --output runs/regime-ghost-r20.json

The mirrored arm is `INK_EMPTY`/`INK_FILLED` in `scripts/regime_ghost_audit.py`'s EXP-069 block,
with `strict_ink >= 0.35` and `granted_ink <= 0.15`; the feature module is unchanged. r19's
report remains the combined-arm measurement, r18's the ghost-only one, and r16's the
mirrored-profile one.
