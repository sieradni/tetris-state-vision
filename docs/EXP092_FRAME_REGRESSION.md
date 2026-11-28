# EXP-092 — the affine map reads `0` of `446`, and its clip makes the refusal non-deciding

**Verdict `joint-refused`, control reproduced exactly — and the card is not the deciding evidence.**
The six-parameter map read **`0` of `446`** exact boards at `5.598` cells of mean displacement, against the
deterministic stage's `34` and `1.954` and the granted lattice's `301` and `0.000`. On the `251` boards the
stage already reads within `0.25` cells the map read `0`, so it gave up what the prior had. Its own fit
population moved from `4.203262` to `4.077893` cells in `3,000` steps: the regression did not learn the
frame at this budget.

Run at clean head `fc0dc42` (after scope note 1); card `EXP-092` at `50acb50`; receipt
`runs/exp092-job-r2.json` (`passed`, exit `0`, `3,357.9` s, `1.42` GiB peak job commit, `git_dirty: false`);
report `runs/exp092/report-r2.json`. An earlier attempt (`runs/exp092-job-r1.json`, `failed`, `498.2` s)
stopped on a capture `detect_box` refuses; scope note 1 declared that input condition before any value.

## 1. The measurement

| arm | exact / `446` | per-cell error | mean displacement (cells) |
|---|---|---|---|
| stage (control) | `34` | `0.126491` | `1.954009` |
| **joint** | **`0`** | `0.216917` | `5.597819` |
| granted (control) | `301` | `0.003845` | `0.000000` |

Per client, exact boards `stage` -> `joint`: `console_tv_v4` `0` -> `0` of `146`, `mobile_dark_v4`
`10` -> `0` of `150`, `mobile_light_v4` `24` -> `0` of `150`. The training-mix diagnostic is the same
shape: stage `4`, joint `0`, granted `139` of `192`; fit displacement `3.733781` -> `4.127197`.

## 2. Why the refusal is not the deciding evidence

The card declared the safety bound `X` in `[0.7, 1.5]` — pitch ratios `[-0.3, 0.5]` — and called it
"non-binding on all but one measured target". It was binding: **`541` of `1,535` fit targets** and
**`75` of `446` census targets** fall outside it, against a measured census range of `-0.995` to `0.787`
(EXP-090's own per-board rows). A third of the fit population could not be represented by any output, so
the loss was dominated by unreachable targets and the map was trained to a compromise. V-314 records the
defect.

One part of the failure is nevertheless independent of the bound: on the `251` near boards, where **`0`**
targets fall outside it, the map still read `0` while the stage read `34`. The bound can explain the far
boards; it cannot explain losing the near ones.

## 3. What this does and does not decide

It does **not** decide the mechanism: a map whose answer space excludes a third of its supervision has not
been fairly tested. It does decide that this configuration's fit is weak — a `3%` reduction in its own
population's displacement, and predicted lattices `2.9` cells worse than the input prior on the census —
which is why `EXP-093` changes *only* the bound: `X` in `[0, 3]` and shift `+/- 30` cells, covering every
measured target, with population, resolution, architecture, seed, steps and bars unchanged.

## 4. What this does not claim

Not that the frame is unlearnable; not a product or real-capture result; not that a wider bound will grant
— `EXP-093`'s card predicts it will not. No owner decision is made or implied: the `166` captures and the
product-frame ruling are untouched.
