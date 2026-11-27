# EXP-085 — the frame requirement: `d_95 = 0.064` cells, and geometry alone cannot reach the gate

**Verdict `unreached`, on a clean control.** The pixel read's exactness curve against frame error is now
measured on `446` held-out boards: **`95%` of the boards the read can reach become exact only within
`0.064` cells** of the truth lattice, and no displacement at all reaches the release bar, because at a
**perfect** frame the read is exact on `301` of `446` boards (`67.5%`) rather than `95%`. Geometry is
therefore necessary and not sufficient, and both remaining terms are now priced instead of assumed.

Run at clean head `273ff0a`; card `EXP-085` at `273ff0a`; receipt `runs/exp085-job-r1.json` (`passed`,
exit `0`, `335.2` s, `3` GiB declared, `4,000` work items, `git_dirty: false`); report
`runs/exp085/report-r1.json` (`sha256 ae9293e8…`), committed here as
[exp085-frame-requirement-r1.json](exp085-frame-requirement-r1.json).

## 1. The control, first

The pass refits `EXP-083`'s `A158N` read on the same `192`-board training split (`38,400` cells,
prevalence `0.146823`) and interpolates **origin, `u` and `v`** from the deterministic stage's estimate to
the truth in `8` steps, so `t = 1` *is* the granted lattice by construction. At `t = 1` it reads **`301`
of `446`** - exactly `EXP-083`'s own census number - so the reproduction that `EXP-084` could not pass
(V-312) passes here, and the curve below is the same instrument at the same scale.

## 2. The curve

| mean displacement (cells) | exact boards | exact rate | mean per-cell error |
|---|---|---|---|
| `1.954` (the stage) | `34` / `446` | `0.0762` | `0.12649` |
| `1.710` | `45` / `446` | `0.1009` | `0.11033` |
| `1.466` | `55` / `446` | `0.1233` | `0.10044` |
| `1.221` | `68` / `446` | `0.1525` | `0.09031` |
| `0.977` | `85` / `446` | `0.1906` | `0.07632` |
| `0.733` | `109` / `446` | `0.2444` | `0.06407` |
| `0.489` | `133` / `446` | `0.2982` | `0.04881` |
| `0.244` | `157` / `446` | **`0.3520`** | `0.03268` |
| `0.000` (the truth) | `301` / `446` | **`0.6749`** | `0.00384` |

Two features of that curve matter more than any single row. It is **convex**: half a cell of error buys
`9.8` points of exactness and a quarter cell buys `35.2`, so the payoff is concentrated in the last
eighth of a cell. And the last step - `0.244` to `0.000` - is worth `32.3` points on its own, which is
why the bar's `0.25` cells is not a useful target: at `0.25` cells this read still fails `65%` of boards.

## 3. `d_95`

For each of the `301` boards that are exact at the truth, the first step (coming from the stage side) at
which it is exact, in cells of mean cell-centre displacement:

- `d_95 = 0.064041` cells - `95%` of the reachable boards need the frame at least this good;
- median `0.0` - the median reachable board is exact only at the granted frame itself;
- `64` of the `301` never become exact before `t = 1`, i.e. their budget is the whole path.

So the requirement the release gate implies is **sub-`0.1`-cell geometry**, an order of magnitude
tighter than the `0.25`-cell bar the record has used since EXP-001, and `2.5x` tighter than the deterministic
stage's own median.

## 4. What the stage supplies

On the same `446` boards the deterministic stage's displacement is **mean `1.954`, median `0.159682`,
`p95` `7.950348`, max `19.810`**, and it is exact on `34` of `446`.

| client | stage median (cells) | exact at truth | exact at stage |
|---|---|---|---|
| `console_tv_v4` | `1.453517` | `107` / `146` | `0` / `146` |
| `mobile_dark_v4` | `0.089714` | `44` / `150` | `10` / `150` |
| `mobile_light_v4` | `0.124082` | `150` / `150` | `24` / `150` |

The shape is the one `EXP-084`'s void diagnostics hinted at, now on a clean metric: the stage is **not
uniformly bad**. Two of the three clients sit within `0.09`-`0.12` cells at the median - close to, and
still outside, the `0.064` the gate needs - and one client is `1.45` cells out and contributes almost the
whole failure. The mean is carried by a tail (`p95` `7.95`, max `19.8`) rather than by the population.
That makes the frame's remaining problem **tail repair plus a last eighth of a cell**, not a global
`10x` accuracy programme.

## 5. What this settles

- **Geometry alone cannot reach the gate.** At zero displacement the read is `67.5%` exact. `unreached`
  is the correct branch, and it is measured at the ceiling of the frame axis rather than at its floor.
- **The two remaining terms are now both priced.** Frame: `0.064` cells for `95%` of reachable boards,
  against `0.160` median from the stage. Read: `67.5%` exact at a perfect frame, against the `95%` bar -
  `4.4x` above the record's `0.0871%` support requirement, and needing roughly a third of its current
  per-cell error before the constraint can bridge the rest.
- **The `0.25`-cell bar is not the gate's bar.** On this population it buys `35.2%` exactness. Any card
  that scores a frame against `0.25` and calls it admissible is scoring against a number that this
  measurement shows is not the release threshold.

## 6. What this does not claim

It is not a product number: the endpoint of the curve is the label-derived granted frame, and
[FRAME_ADMISSIBILITY.md](FRAME_ADMISSIBILITY.md)'s verdict - no admissible product frame exists - is
untouched. The population is `v4b` synthetic development clients; the `166` captures are unread and the
real-domain question is still the owner's. The interpolation is a straight line in `(origin, u, v)`, which
is a declared family of paths and not every way a frame can be wrong; rotation and per-corner shear are
not in it. And the census is `200` of the `1,728` development groups: `446` boards is a large deciding
population for this programme, not a full split.

## 7. Rerun

```
.venv/Scripts/python.exe scripts/run_bounded.py --memory-mib 3072 --wall-seconds 3600 --work-items 4000 \
  --receipt runs/exp085-job-r1.json -- ".venv\Scripts\python.exe" scripts/exp085_frame_requirement.py \
  --output runs/exp085/report-r1.json
```

`EXP-084` (`runs/exp084/report-r1.json`, `sha256 5e9e6670…`) is the void predecessor: its card's control
contradicted its own interpolation (V-312), and nothing from it is cited here except its diagnostic, which
is labelled as such in [EXP084_FRAME_REQUIREMENT.md](EXP084_FRAME_REQUIREMENT.md).
