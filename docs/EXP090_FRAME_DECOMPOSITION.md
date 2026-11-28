# EXP-090 — the frame is coupled: a perfect origin recovers `0.24` of the gap, a perfect basis `0.20`, and the tail is a wrong-grid regime

**Verdict `coupled`, control reproduced exactly.** On the `446`-board census the read is exact on `34`
boards at the deterministic stage's lattice and on `301` at the truth. Substituting the truth **origin**
with the stage's basis recovers `98` boards (`0.2397` of the `267`-board gap); substituting the truth
**basis** with the stage's origin recovers `88` (`0.2022`). Neither reaches the pre-registered `0.50`
floor, so the frame's error is not a translation to be fixed under a fixed grid, and it is not a pitch to
be fixed from a fixed origin. Both factors must move together.

The decomposition also says *what kind* of joint fix is needed, and that is the sharper result. The
stage's error is bimodal: `251` of `446` boards sit within `0.25` cells with a median `|u|` pitch error of
`0.00647` and **none** above `5%`; `195` boards sit beyond `0.25` cells with a median origin offset of
`1.09` cells and **`50.8%`** carrying a pitch error above `5%`, up to `99%`. `145` of those `195` far
boards are exact at the truth lattice, so the tail is readable and the frame is what loses it.

Run at clean head `a1ed31b`; card `EXP-090` at `9c503a1`; receipt `runs/exp090-job-r1.json` (`passed`,
exit `0`, `265.8` s, `0.99` GiB peak job commit, `git_dirty: false`); report
`runs/exp090/report-r1.json` (`sha256 8ad4025f…`), committed here as
[exp090-frame-decomposition-r1.json](exp090-frame-decomposition-r1.json).

## 1. The control

The pass refits EXP-083's `A158N` read on the same `192`-board training split (`38,400` cells,
prevalence `0.146823`) and reproduces EXP-085's three published numbers to `1e-6`: granted `301` of
`446`, stage `34` of `446`, stage displacement mean `1.954009`, median `0.159682`, `p95` `7.950348`. The
six arms are therefore the same instrument at the same scale, and the `267`-board gap is the one EXP-085
measured.

## 2. The decomposition

| arm | lattice | exact / `446` | share of the `267` gap | per-cell error | mean displacement (cells) |
|---|---|---|---|---|---|
| `stage` | stage origin, stage `u`, `v` | `34` | `0.000` | `0.126491` | `1.954009` |
| `origin_x` | truth `origin.x` only | `52` | `0.067` | `0.089395` | `1.580730` |
| `origin_y` | truth `origin.y` only | `56` | `0.082` | `0.115706` | `1.695194` |
| `origin` | truth origin, stage basis | `98` | `0.240` | `0.065303` | `1.248101` |
| `basis` | stage origin, truth basis | `88` | `0.202` | `0.090493` | `1.658825` |
| `granted` | truth | `301` | `1.000` | `0.003845` | `0.000000` |

Per client, exact boards in the same order:

| client | `stage` | `origin` | `basis` | `granted` |
|---|---|---|---|---|
| `console_tv_v4` (146) | `0` | `7` | `1` | `107` |
| `mobile_dark_v4` (150) | `10` | `26` | `9` | `44` |
| `mobile_light_v4` (150) | `24` | `65` | `78` | `150` |

Three things in that table are not visible from the displacement summary.

**The two origin coordinates interact.** Repairing `x` alone gives `52`, `y` alone `56`, and both
together `98` - `24` boards more than their sum (`40`). A per-board translation estimate cannot be built
as two independent one-dimensional searches.

**The mean displacement is a misleading currency.** The `origin` arm cuts mean displacement by `36%`
(`1.954` -> `1.248`) and buys `64` boards; the `basis` arm cuts it by `15%` and buys `54`. Neither cut
is proportionally worth what it looks like, because the read is exact only inside a sub-`0.1`-cell band
(EXP-085's `d_95 = 0.064`): a `36%` cut still leaves every board far outside it.

**`mobile_light_v4` is the one client whose error is mostly pitch.** Its readable boards (`150` of `150`
at the truth) go from `24` exact to `78` under a perfect basis with the stage origin, and to `65` under a
perfect origin with the stage basis. `console_tv_v4` goes `0` -> `7` -> `1`: at `1.45` cells of median
displacement, no single-factor substitution helps it at all.

## 3. The two regimes, and the arithmetic that makes `0.064` a pitch requirement

Recomputed from the committed per-board rows (command in section 6), splitting at the record's old
`0.25`-cell bar:

| population | boards | median `abs(pitch_u)` | p95 `abs(pitch_u)` | median origin offset | share with either pitch error `> 5%` |
|---|---|---|---|---|---|
| within `0.25` cells | `251` | `0.00647` | `0.01933` | `0.04963` | `0.000` |
| beyond `0.25` cells | `195` | `0.02041` | `0.50744` | `1.09345` | `0.508` |

Per client, the share of boards with `abs(pitch) > 5%`: `console_tv_v4` `31.5%` on `u` and `30.8%` on
`v` (maxima `0.79` and `0.99`), `mobile_light_v4` `18.7%` / `29.3%`, `mobile_dark_v4` `5.3%` / `6.0%`.
There is almost nothing between the regimes: the near population has **no** board above `5%`, and half
the far population is above it. A pitch ratio of `0.79` is the stage reading a grid roughly `1.8x` the
board's own pitch - a wrong hypothesis, not a precision error.

The arithmetic that follows is elementary and it reframes EXP-085's reading. A uniform pitch ratio error
`r` displaces row `b` (cell centres at `b = 0.5 ... 19.5`, mean `10`) by `r * b` cells, so its mean
displacement is `10 r`. A mean displacement budget of `0.064` cells is therefore a pitch accuracy of
**`0.64%`**, and the near population's median `|u|` error (`0.65%`) is *at* that budget while its p95
(`1.93%`) is three times outside it. The far population's `2%` median is `0.2` cells of drift over the
board and its `>5%` half is `0.5` cells or worse.

So the frame's requirement is not "a tail plus a last eighth of a cell". It is **a per-board pitch
calibration to about half a percent, on every board**, with a wrong-grid detection regime on roughly a
third of `console_tv_v4` and a fifth of `mobile_light_v4` on top. The near population is not the part
already solved; it is the part already at the edge of the requirement.

## 4. What this settles, and what it refuses

- **A per-board translation estimator is refused before it is built.** Its ceiling is the `origin` arm:
  `98` of `446` (`0.24` of the gap), and on the far population only `10` of `195`. Its expected yield
  cannot reach the gate.
- **A per-board basis estimator from the stage origin is refused by the same measurement**: `88` of
  `446`, `19` of the `195` far boards. The two failures are not independent - a wrong pitch also corrupts
  the stage's `y` origin, because `floor_snap` moves the origin by `20 x pitch`.
- **The only mechanism this measurement admits estimates origin and pitch jointly, per board** - and the
  wrong-grid regime says a continuous refinement is not enough on its own: on those boards the joint fit
  must be able to move to a *different* grid, which is candidate selection rather than regression.
- **The ceiling is unchanged and now attributable.** A perfect joint frame is the granted lattice, and
  the read there is `301` of `446`. A frame mechanism can recover at most the `267`-board gap, and the
  tail's `145` readable boards are the part a wrong-grid selector would have to win.

This is the decomposition the "error corrections do not transfer" clause requires. No cross-board
regression of the basis error may be proposed on this feature set until a card answers the two regime
findings above.

## 5. What this does not claim

Not a frame result: every arm is measured with the truth's vectors as an oracle, exactly as EXP-083 and
EXP-085 use the granted lattice, and [FRAME_ADMISSIBILITY.md](FRAME_ADMISSIBILITY.md)'s verdict - no
admissible product frame exists - is untouched. Not a product number and not a runtime result. Not that
the two regimes are separable in practice: the split is descriptive, made at the old `0.25`-cell bar, and
the `50.8%` figure is a count of boards, not a classifier's accuracy. Not that the wrong-grid boards are
recoverable by selection - only that their pitch is wrong by `5%`-`99%`, which is what a selector would
have to distinguish. The population is `446` of the `1,728` development groups' boards, `v4b` synthetic
clients only; the `166` captures are unread.

## 6. Rerun, and the recompute command

```
.venv/Scripts/python.exe scripts/run_bounded.py --memory-mib 3072 --wall-seconds 3600 --work-items 4000 \
  --receipt runs/exp090-job-r1.json -- ".venv\Scripts\python.exe" scripts/exp090_frame_decomposition.py \
  --output runs/exp090/report-r1.json --card-commit 9c503a1
```

The regime table is derived from the committed per-board rows, not stored as an aggregate:

```
python - <<'PY'
import json, numpy as np
rows = json.load(open("docs/exp090-frame-decomposition-r1.json"))["boards"]
for label, sel in (("near", [r for r in rows if r["stage_displacement"] <= 0.25]),
                   ("far", [r for r in rows if r["stage_displacement"] > 0.25])):
    pu = [abs(r["pitch_ratio_u"]) for r in sel]
    pv = [abs(r["pitch_ratio_v"]) for r in sel]
    off = [max(abs(r["origin_offset_u_cells"]), abs(r["origin_offset_v_cells"])) for r in sel]
    print(label, len(sel), round(float(np.median(pu)), 5), round(float(np.percentile(pu, 95)), 5),
          round(float(np.median(off)), 5),
          round(sum(1 for a, b in zip(pu, pv) if max(a, b) > 0.05) / len(sel), 3))
PY
```
