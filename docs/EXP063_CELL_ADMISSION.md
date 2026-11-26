# EXP-063 / EXP-064 - per-cell frame admission from local evidence

Status: **falsified**, with a measured near-miss. The granted frame is the cause of the
`20261030-v1` locked pair, and a per-cell local rule does clear it (fixed `3 -> 2`,
exact `26 -> 27`, `-v1` at `0`), but no admissible rule clears it with zero board
regressions: the same rule admits three `20261035-v2` *active* cells at that board's
true frame and moves it `1 -> 2`. The fixed read stays r4's `3/2,986 = 0.1005%`.

## 1. The question, and why it is narrower than r6

r6 closed frame-level selection: the granted frame clears `-v1`'s pair and costs `-v0`
`0 -> 2` plus `+1` on two boards, and `score_box` prefers the granted frame on `-v0`
where the read is worse, so no frame-level switch can choose. The residual question:
can a *cell* be admitted at the granted frame from local evidence the reader already
holds - its patch statistics, its two-frame score components and the committed
geometry - with no board id, no fitted value and no read of the locked or error lists?

The mechanism under test is misregistration. `-v1`'s strict frame is `4.885190` cells
off in y (`-v0`'s is `0.063179`), so its `42/52` cells should present background at
the strict frame and a filled block at the granted frame. A rule keyed on that
signature is admissible; a rule keyed on anything else is not.

## 2. First rule (EXP-063): patch spread - falsified at r9, 0 of 19 cells

Rule: admit the granted read iff the strict patch is background (interior std
`<= 0.25` board grey std) and the granted patch is filled (`>= 0.50`).

r9 (`runs/regime-admission-r9-job.json` `passed`, exit `0`, `13.461` s, peak
`417,693,696` B, head `4510151`, `git_dirty: false`) admitted **`0` of `19`** differing
cells and reproduced r4 exactly: fixed `3`, exact `26`, per-board deltas `{}`, group
`{-v0 0, -v1 2, -v2 0, 20261035-v2 1}`. The miss is structural, not a threshold
question: a solidly filled patch is as *flat* as background, so the interior std is
`0.0` on the `-v1` gain cells **and** on the `-v0` loss cells. Spread measures texture;
occupancy has to be read from the patch mean.

Two receipts before r9 failed inside the instrument and are retained rather than
deleted: `runs/regime-admission-r7-job.json` (head `9c2fdc2`, exit `1`, NameError on
`registration_summary`) and `runs/regime-admission-r8-job.json` (head `de1f8eb`, exit
`1`, NameError on `oracle`). Cutting the r6 emission block also removed the
registration objects its verdict still read; the decision logic never changed, and the
two failures are recorded as V-298.

## 3. Second rule (EXP-064): ink mass against the board's paper

Same module, `scripts/regime_cell_admission.py`. `paper` is the board's median block
colour over its 200 cells; `ink` is the distance of a patch's mean sRGB colour from
that paper, in units of the board's grey std. Rule, committed before the run: admit
the granted read iff `strict ink <= 0.15` and `granted ink >= 0.35`.

r10 (`runs/regime-admission-r11-job.json` `passed`, exit `0`, `14.116` s, peak
`418,439,168` B, `28` items, one thread, head `49101cf`, `git_dirty: false`) admits
`5` of `19`:

| cell | class | strict ink | granted ink | granted logit | admitted |
|---|---|---|---|---|---|
| `-v1` `42` | locked (gain) | `0.0` | `17.370013` | `+2.918732` | yes |
| `-v1` `52` | locked (gain) | `0.0` | `14.904214` | `+7.369772` | yes |
| `20261035-v2` `172` | active (loss) | `0.0` | `18.938047` | `+0.4405` | yes |
| `20261035-v2` `182` | active (loss) | `0.0` | `18.96656` | `+3.981924` | yes |
| `20261035-v2` `192` | active (loss) | `0.0` | `18.948585` | `+1.013546` | yes |

The intended pair clears: `20261030-v1` reads `0` fixed errors (`2 -> 0`, its best
possible read), and the read improves to fixed `3 -> 2`, exact `26 -> 27`, FP `1 -> 2`,
FN `2 -> 0`. `20261030-v0` is correctly left alone (its `161/162` strict ink is
`11.320658` / `11.308904`, far above the empty bound), as are `-v1`'s own `161/162`
(`1.651559`) and `-v2`'s pair, so the group reads `{-v0 0, -v1 0, -v2 0, v35 2}`.

But `20261035-v2` regresses `1 -> 2` through cell `182`: the rule admits its `172/182/
192` because that board's strict frame also sees paper and its granted (true) frame
sees ink. Those are real active cells, so the granted occupancy read is *correct* and
only the locked label differs - a distinction the patch does not carry. Per-board
delta is exactly `{-v1: -2, 20261035-v2: +1}`, summing to the `-1` change in the fixed
total.

The run is re-issued as r11 (`runs/regime-admission-r11-job.json` `passed`, exit `0`,
`13.802` s, peak `418,177,024` B, head `5b01659`) so the receipt itself carries the
registered prediction beside its measurement (`prediction.misses` =
`["fixed_errors", "v35", "no_regress"]`); every admission number, per-board table and
separability row is identical to r10's.

Verdict against the pre-registered criteria: fixed `< 3` met (`2`), `-v1` at `0` met,
exact `>= 26` met (`27`), head `<= 8` met (`8`, `23/28`, joint `21/28`), **no board
regresses failed** (v35 `+1`). The mechanism is therefore **refused as a repair**:
`accepted: false`, `kill: true`.

## 4. Prediction miss, stated

Registered: fixed `3 -> 1`, `-v1` `0`, `-v0` `0`, `-v2` `0`, v35 `1` (unaffected),
exact `27`, no regression. Measured: fixed `3 -> 2`, `-v1` `0`, `-v0` `0`, `-v2` `0`,
**v35 `2`**, exact `27`, no regression false. Two of the five per-board predictions and
the fixed count were wrong; the r11 receipt states this block and names the three
misses in `prediction.misses`; the pair prediction and the `-v0`/`-v2` predictions held.

## 5. Separability: why no local rule can finish this

The receipt carries the per-class feature ranges over all `19` differing cells (`5`
gain, `14` loss - class by whether the granted raw read matches the locked flag):

| feature | gain range | loss range | best single-threshold accuracy |
|---|---|---|---|
| `strict_ink` | `0.0` - `20.195469` | `0.0` - `16.580435` | `0.894737` |
| `granted_ink` | `0.0` - `17.370013` | `6.920902` - `18.96656` | `0.736842` |
| `strict_logit` | `-10.619449` - `9.232493` | `-37.220334` - `-0.147284` | `0.894737` |
| `granted_logit` | `-14.764869` - `7.369772` | `0.311084` - `5.701565` | `0.789474` |
| `strict_share` (std) | `0.0` - `0.08489` | `0.0` - `0.822848` | `0.736842` |
| `granted_share` (std) | `0.0` - `0.0` | `0.0` - `0.075521` | `0.736842` |
| `board_scale` | `14.837954` - `16.201769` | `14.82655` - `30.933651` | `0.736842` |

No feature separates the classes: the best is `0.894737`, and the band overlap is
`10.449111` ink units on `granted_ink` and `16.580435` on `strict_ink`. The
discriminating cells are worse than the table suggests: the five admitted cells all
have `strict_ink` exactly `0.0`, and their granted ink (`14.904214` - `18.96656`) and
granted logits (`+0.4405` - `+7.369772`) interleave across the two classes. The
`-v0` pair is not even in the admitted set, so its ink never has to separate: its
strict patches sit on a block (`11.3`), which is the whole reason the rule spares it.

One post-hoc observation, reported and **not** used: among the five admitted cells a
threshold at granted ink `18.0` would separate the two gains (`14.904214`, `17.370013`)
from the three losses (`18.938047`, `18.948585`, `18.96656`). It is a gap fitted after
the fact on five cells, it has no mechanism behind it, and the rule was pre-registered
without it. It does not rescue the criterion and is not applied.

## 6. Discriminators against the other faces

- **candidate coverage vs pitch/scale.** `-v1`'s strict frame is `4.885190` cells off
  against `-v0`'s `0.063179`, with pitch ratios `0.982247` / `1.012907` (`-v1`) and
  `0.975869` / `0.995018` (`-v0`): the pair is an origin offset inside a correctly
  scaled lattice, and the rule fires exactly on the cell whose strict patch is paper.
  A scale error would move the ink mass, not zero it.
- **aperture vs stroke.** Every admitted cell has `granted_interior_std` `0.0` - the
  patch sits inside one block face, so the read is not straddling a stroke.
- **ink appearance.** The admitted classes share the appearance statistic: `strict_ink`
  `0.0` on all five, granted ink `14.904214` - `18.96656`, overlapping. The `-v0`/`-v2`
  pair shares its ink and still reads `walls`, as r4 established.
- **fold refit.** No fold object was touched in this pass; `-v2`'s group reading is
  unchanged at `0` and the three-error tail keeps its shape.
- **edge/clamp.** The one regression is cell `182`, an interior cell, and the
  board's other admitted cell `33` at the strict frame is interior too; the swap
  `33 -> 182` is an occupancy-identity change, not a border effect.

## 7. What the measurement settles

The residual two locked false negatives at the fixed read **are** registration-caused
and **are** correctable per cell by local evidence: the ink rule reads that board at
`0` and the fixed total at `2`. What is not available is a local criterion that admits
those two locked cells and refuses the three active cells at the same true frame,
because the raster does not distinguish locked from active there - both are flat,
fully saturated block faces, and the classes are separated only by the label. Under the
admitted rule the pair cannot be cleared with zero regressions, so the coverage line is
**closed**: the fixed read stays r4's `3/2,986 = 0.1005%` (`1.15x` the `0.0871%`
gate), the head stays `8/2,986 = 0.2679%` (`3.08x`) and **diagnostic only**, and no
head, weighting or capacity arm moved.

## 8. Reproduce

    python scripts/regime_admission_audit.py --output runs/regime-admission-r11.json
    python scripts/run_bounded.py --memory-mib 1200 --wall-seconds 900 --work-items 28 \
      --threads 1 --receipt runs/regime-admission-r11-job.json -- \
      .venv/Scripts/python.exe scripts/regime_admission_audit.py \
      --output runs/regime-admission-r11.json

Module digests in the r11 receipt: `scripts/regime_cell_admission.py`
`988b9a5d223c809c96aaa44b487ef96026fb14c26e476e3ccdb38c83445f67e4`,
`scripts/regime_admission_audit.py`
`800f8ee69ce9f92c68143948c914603d036c8e2143a797a910dccd3a23e9c4c3`.
