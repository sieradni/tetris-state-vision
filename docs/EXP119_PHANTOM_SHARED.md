# EXP-119: column `4`'s phantom uplift is in both carrying clients - the 50% band is not separated

**Status: `exp119-cannot-separate`.** EXP-118 left one thing unsaid about the `64`-cell address: `console_tv_v4`
carries `+143.00` excess and `console_tv_v4 x column 4` alone `146.36`, while `mobile_dark_v4`'s best column is `7`
and `mobile_light_v4` reads nothing. This pass asked whether column `4`'s phantom excess is one lattice feature
shared by the two error-carrying clients, each at its own scale, or each client's own calibration - and the measured
answer is that **both carrying clients put about four times more of their phantom errors in column `4` than their own
empty-cell rate predicts** (`4.3555` and `3.6994`), while the pre-registered `50%` band on their ratio is **not**
separated: `1.1774`, interval `[0.9016, 1.7659]`, against the band `[0.6667, 1.5000]`. So neither "one feature at
one scale" nor "two calibrations" is established, and the report names the count that would separate them.

Card: [EXPERIMENT_CARDS.md](EXPERIMENT_CARDS.md) `## EXP-119`, committed `8683f57` before any measurement.
Instrument: `scripts/exp119_phantom_shared.py`, committed `3ec5467` before any number was reported, fixed at
`ddfb540` (V-337) and at `43c4a00` (V-338). Receipt: `runs/exp119-phantom-job-r1.json` (`passed`, exit `0`,
`103.147` s, peak `267,657,216` B under the declared `1,536` MiB, `git_dirty: false` at `43c4a00`, launch
`launch-budget-bypassed` with a written reason). Report:
[exp119-phantom-shared-r1.json](exp119-phantom-shared-r1.json) (`18,180` B, `sha256 c0324244…`).

## Control first, to the digit

| | recorded | reproduced |
|---|---|---|
| point | `0.0009535676810073452` | identical |
| interval | `[0.0008493788449372147, 0.0010613297305997126]` | identical |
| boards / clusters / exact | `3,812` / `1,728` / `3,407` | identical |
| known / wrong | `762,400` / `727` | identical |
| column `4` | `196` observed, `12` / `184` classes | identical |
| column `4` excess | `126.21810146006041` | identical (`126.22`) |
| column `4` empty excess | `141.16801104186044` | identical |
| floor excess / observed | `184.41621728311105` / `446` | identical |
| client excesses | `143.003` / `102.263` / `-245.267` | identical |

All `17` control checks passed before the question was read; the instrument refuses to report otherwise.

## The observable, and why it can come out either way

For each carrying client `c`, `rho_c = (FP_c,col4 / N_empty,c,col4) / (FP_c / N_empty,c)` - column `4`'s empty-cell
error rate over the client's own empty-cell error rate. It divides out each client's own calibration, so both clients
are measured on the same quantity, and it is counted, not fitted.

| client | phantom cells | at column `4` | empty cells at column `4` | `rho_c` (`95%`, cluster bootstrap) |
|---|---|---|---|---|
| `console_tv_v4` | `374` | `169` | `20,336` | `4.3555` `[4.0267, 4.6963]` |
| `mobile_dark_v4` | `39` | `15` | `21,282` | `3.6994` `[2.4835, 4.7994]` |
| `mobile_light_v4` | `0` | `0` | `21,048` | not defined: it reads nothing |

`10,000` state-cluster resamples, seed `20261202`. **Both uplifts are strictly above `1`** - a signature that could
have failed, and did not: a per-client answer needed exactly one carrying client above `1` with the other's upper edge
`<= 1`, or their ratio outside the band. The ratio is `1.1774` `[0.9016, 1.7659]`, which **overlaps the band's upper
edge**, so neither pre-registered branch fires and the verdict is `exp119-cannot-separate`.

## The phantom profile by column

| client | `0` | `1` | `2` | `3` | `4` | `5` | `6` | `7` | `8` | `9` |
|---|---|---|---|---|---|---|---|---|---|---|
| `console_tv_v4` | `0` | `0` | `0` | `84` | `169` | `98` | `23` | `0` | `0` | `0` |
| `mobile_dark_v4` | `0` | `0` | `0` | `13` | `15` | `10` | `1` | `0` | `0` | `0` |
| `mobile_light_v4` | `0` | `0` | `0` | `0` | `0` | `0` | `0` | `0` | `0` | `0` |

The support is *identical* in both carrying clients - phantom pieces appear only in columns `3`-`6`, never in `0`-`2` or
`7`-`9` - and the shares are close (`22.5`/`45.2`/`26.2`/`6.1%` against `33.3`/`38.5`/`25.6`/`2.6%`). That is a
descriptive coincidence and **not** the verdict; the raw rates are not shared: applying `console_tv_v4`'s rate profile
to `mobile_dark_v4`'s empty cells predicts `176.86` phantom cells at column `4` against `15` observed
(`-161.86` residual, `351.97` absolute), and the reverse direction `+154.67` at column `4` (`336.66` absolute). So the
clients' *rates* are per-client while their *normalised column preference* is similar, which is exactly why the
uplift had to divide each client's own calibration out.

## What would separate them, named exactly

The binding condition is the ratio fitting inside the band: its half-width (`0.432146`) must fall to the gap between
the ratio and the nearer edge (`0.322641`). Under the declared `1/sqrt(n)` model - calibrated on this pass's own
measured interval, labelled a model and never a measurement - the width is carried by `mobile_dark_v4`, whose `39`
phantom cells are ten times fewer than `console_tv_v4`'s `374`. That client's phantom count at column `4` would have
to reach **`27`** instead of `15`, a `1.794x` multiple of the counts that carry the width. Nothing in this pass
produces them, and no lean is recorded.

## What this does and does not license

**Licenses:** the column-`4` phantom preference is **not one client's own** - both error-carrying clients show it far
above their own empty-cell rate (`4.03`-`4.70` and `2.48`-`4.80` at `95%`), so a shared lattice feature stays a live
object and a change to column `4`'s cell-position features is worth pricing. It also shows the *magnitude* is not
settled: the two uplifts may differ by up to `76%` or not at all, and the light client cannot be tested, because it
reads nothing.

**Does not license:** neither a shared feature at one scale nor per-client calibrations. Under EXP-038's rule the
decision cannot rest on a pooled term here: the pooled rate is what this pass conditioned out, and the remaining
comparison is per-client, so any term a later card rests on must be fitted on the client it decides.

**Against the requirement:** nothing in this pass moves an oracle bound. Column `4`'s bounds stand exactly as EXP-118
left them - `0.000696485` for its complete repair, `0.000768405` for its excess, the floor's `0.000711679` - all below
`0.000870657`, and none of them a lever. The route stays `exp118-residual-read`'s: the read is the cause, the address
is an interior column and not the floor slab, and the question that stays open is whether the column-`4` phantom
preference can be lifted by a change that is fitted on the client it decides.

**Does not change:** the requirement, the decision rule, `exp111-indeterminate`, `exp112-unresolved`,
`exp115-corpus-cannot-decide`, `exp116-corpus-cannot-admit`, `exp117-residual-local`, `exp118-residual-read` and
`read103b-unadmitted`; every threshold and frozen scope. No `GROUP_SPACE` or `BOARD_BLOCKS` change, no generator
block, no refit, no rule chosen from this data.

**Complete state:** queue, hold and `all_three` are **not measured**; the board figure is not substituted for them.

## Deviations, recorded

**V-337 - a shadowed module name, refused before any number.** The first launch died after the control at `2.265` s and
before writing a report: the leave-one-client-out block assigned a local named `residual`, shadowing the imported module
of the same name, so `residual.recon` resolved to a local. The failed receipt is retained as
`runs/exp119-phantom-job-r0-shadowed-name.json`; the fix is `ddfb540`, committed before any number was reported; both
launches carried `launch-budget-bypassed` with a written reason on argv.

**V-338 - the separating measurement named the wrong condition.** The re-issue passed its `17` control checks and the
verdict, but its model line computed the count at which `mobile_dark_v4`'s *own* uplift would be resolved above `1` -
a condition that already held - so it reported `3` against the measured `15`. The model was corrected to the binding
condition (the ratio fitting inside the band), the pass was re-issued, and both the `passed` receipt
`runs/exp119-phantom-job.json` and its report `runs/exp119/report.json` are retained as history. The corrected pass is
`runs/exp119-phantom-job-r1.json`, cited above. Neither receipt is deleted and neither is counted as closing
evidence.

## Read this next

Whether `mobile_dark_v4`'s `27` - or any change fitted on the client it decides - can lift column `4`'s phantom
preference, and whether `mobile_light_v4` reads nothing because its calibration has no phantom arm at all. Both are
card questions, and neither may be chosen from this data.
