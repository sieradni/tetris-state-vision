# EXP-061 / EXP-062 - candidate coverage: the true frame emitted, and why it is refused

Receipts: `runs/regime-origin-r5-job.json` (`passed`, exit `0`, `43.227` s, peak
`428,806,144` B, head `522d862`, `git_dirty: false`) and
`runs/regime-origin-r6-job.json` (`passed`, exit `0`, `42.66` s, peak
`427,888,640` B, head `6706780`, `git_dirty: false`); reports
`runs/regime-origin-r5.json` and `runs/regime-origin-r6.json`. Instrument
`scripts/regime_origin_audit.py`; module `scripts/regime_origin_emission.py`.
Baseline r4 `runs/regime-audit-r4.json` (fixed `3` / `26/28`, head `8` / `23` / `21`).

r5 is retained and is **not** closing evidence: its numeric fields agree with its
tables but its one-line summary garbled the emission exact count. EXP-062 names it
and re-runs the same instrument with the corrected summary and three declared
diagnostics; r6 reproduces r5's primary read exactly (`73` / `16`).

## 1. The scoring convention, from code

`scripts/box_search.py` defines

```
score = wall + grid + (1.0-uniformity) + STACK_WEIGHT*stack        # STACK_WEIGHT = 0.5
```

and `detect_box` takes `scored.sort(key=lambda entry: -entry[0])`, i.e. **descending,
higher wins**. Every term is additive and only `1-uniformity` is a complement; no term
is subtracted. `cell_uniformity` reported in the artifact is already that complement
(`1.0-uniformity`), and `stack_containment` enters at weight `0.5`.

The audit's `margin` is defined `winner - true`, so a **negative** margin means the
true frame wins. Re-derived under that convention:

| board | winner | true | margin | relative | verdict |
|---|---|---|---|---|---|
| `20261030-v1` | `1.297856` | `1.375646` | `-0.077790` | `-0.059937` | true frame wins |
| `20261035-v2` | `1.388407` | `1.393477` | `-0.005070` | `-0.003652` | true frame wins |
| `20261030-v0` | `1.232222` | `1.518865` | `-0.286643` | `-0.232623` | true frame wins |
| `20261030-v2` | `1.211172` | `1.497434` | `-0.286262` | `-0.236351` | true frame wins, already winner |

So r4's substantive claim was right: the objective does prefer the true frame on both
objects. What was wrong in r4 was the *label*: `near_tie` was computed as
`relative <= 0.10`, which admits **any** margin in truth's favour, however large -
`21/28` boards and margins down to `-0.518873` were reported as near-ties. Under the
declared absolute band `|relative| <= 0.10` the corrected counts are
**`9` near-ties and `2` flips** (`-v1`, `20261035-v2`), with `correctable_boards`
still empty. r4's narrative is corrected accordingly; the r5/r6 receipt carries the
fixed rule.

## 2. The emission arm

`scripts/regime_origin_emission.py` emits all `49` frames of the declared origin grid
(`-1.0, -0.5, -0.25, 0, 0.25, 0.5, 1.0` cells on both axes, identical for every
board), keeps the granted `u`/`v`, scores each with `score_box`, and the instrument
selects `max(detector, emitted)` per board, re-reads the fixed head there and refits
the far tie-break. The granted lattice makes this an instrument and a teacher, never a
shipped reader.

| reading | fixed errors | exact | FP / FN | no regression |
|---|---|---|---|---|
| r4 baseline | `3` | `26/28` | `1` / `2` | - |
| grid arm (r5, r6) | `73` | `16/28` | `38` / `35` | false |
| grid arm at r4 thresholds | `72` | `17/28` | `38` / `34` | false |
| zero-offset only | `5` | `24/28` | `5` / `0` | false |

The `73` is **not** a threshold artefact: at the r4 thresholds it is still `72`, so one
error is threshold refit and seventy-two are the lattice shift itself. `8` of the `21`
selected boards take an argmax on the grid edge (`|dx|` or `|dy|` `= 1`), where the
objective is still rising, and `20261037-v1`/`-v2` collapse to `25` errors each.

## 3. The zero-offset reading: the pair clears, and that is the kill

Selecting only the granted frame (offset `(0,0)`) when it outscores the detector is the
mechanism in its cleanest form:

| board | r4 | zero-offset | delta |
|---|---|---|---|
| `20261030-v0` | `0` | `2` | `+2` |
| `20261030-v1` | `2` | **`0`** | `-2` |
| `20261030-v2` | `0` | `0` | `0` |
| `20261035-v2` | `1` | `1` | `0` |
| `20261026-v2` | `0` | `1` | `+1` |
| `20261034-v1` | `0` | `1` | `+1` |

The two `20261030-v1` locked false negatives at `42/52` **clear completely**: at the
granted frame `42`/`52` read `+2.918732`/`+7.369772` and the board's fixed errors fall
to `0`, its best possible read. The candidate-coverage diagnosis is therefore correct
about the cause of the pair.

It is nevertheless **not an admissible repair**. `20261030-v0` shares the `-v1`
lattice and the same two active cells at `161/162` (`+0.311084`/`+0.883272`); it has no
locked pair to win back, so the identical selection costs it `+2`. The objective also
prefers the granted frame on `20261026-v2` and `20261034-v1`, `+1` each. Net: fixed
`3 -> 5`, exact `26 -> 24`, three boards regress. No label-free rule distinguishes the
board where the selection pays from the boards where it costs, because the selection
quantity (`score_box`) is not label-aligned: it prefers the true frame on `-v0` by
`+0.286643` where the fixed read is *worse*.

## 4. Prediction, and the miss

Registered before r5: zero-offset `3` with `-v1` `2` and `20261035-v2` `3`; the
r4-threshold reading below `73` but above `3`; more than half of the selected boards on
the grid edge; verdict **falsified**.

Measured: zero-offset `5`, `-v1` **`0`**, `20261035-v2` **`1`**, grid arm `73`,
r4-threshold `72`, `8/21` on the edge. The verdict was right and three of the four
numeric predictions were wrong - `-v1` cleared further than predicted, and
`20261035-v2` did not regress because the `1.5` threshold suppresses two of its three
true-basis active cells. Recorded as a miss, not as support.

## 5. Discriminators against the rival explanations

- **candidate coverage vs pitch/scale.** The emission keeps the granted `u`/`v` and
  moves only the origin; the `-v1` pair clears at the granted origin without any pitch
  change, and the detected spacing is already within `0.2` px of true. Pitch is not
  binding.
- **aperture vs stroke.** Both objects are `no_grid`/`no_border` with true-frame
  `grid_alignment` `0.086`/`0.064`; the emission never reads an ink edge, and its
  failure mode is corner offsets destroying interior features, not stroke width.
- **ink appearance.** `-v0` and `-v1` share appearance and lattice and read `0 -> 2` vs
  `2 -> 0` under the same selection; the difference is the label set, not the ink.
- **fold refit.** The folds are unchanged and trained on the true-basis features; the
  head reading is untouched (`8` / `23` / `21` at strict), so no refit moves these
  boards.
- **edge / clamp.** All fourteen error patches remain unclamped and `96+` px from the
  raster edge.

The implicated assumption is confirmed and then bounded: the withheld frame is real
and it fixes the pair, but a frame-level objective cannot choose *when* to use it.
The next object is therefore not another emission grid but a per-cell or per-region
criterion for the granted frame - and that is exactly the class of hand-designed rule
the repository refuses as an inference path, so it may enter only as a teacher or as a
declared head, not as a reader-side switch.
