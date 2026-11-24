# EXP-041 — the capacity lever at the priced budget: refused, and what it refuses

Status: **closed on measurement.** Card pre-registered at `1cacbd6`, amended at `3a99db0` before any
study receipt (V-261), fit from clean head `c08665b`, read at `014b05e`. The pre-registered body is
deliberately **not edited after its run**; the verdict is recorded in a `### Result` section appended
to the card (as EXP-028's is), here, and in the aggregate.

## Verdict

`refused`. The fitted head reads `0.639409` F1 at the `0.0` crossing (`0.211667` per-cell error, `0`
exact boards) against a replacement bar of `0.862637` and a claim bar of `0.867703`. The distance is
`-0.223228` to the head it would replace and `-0.228294` to a claim. Its label-chosen bound is
`0.744388` — also below the replacement bar — so no threshold rescues the arm and the shortfall is the
model.

## What was spent, and what it was scored on

A `1,024`-step continuation of the curated M3 start `runs/m3-percell-balance-r1` (checkpoint
`735db1e3f78e`) at the published M3 objective, capacity `64`, in the lever's own `v3` space, seeded
`20261026`. Fit `2,286.741` s against the priced `2,254.717` s. Scored on the same `15` held-out boards
EXP-040 read, through a read that re-scores `runs/exp026-fit` to `0.847703` on the same pass (the
`reference` gate, green). Nothing was fitted on the scored boards: fit population `36`, scored `15`.

| arm | F1 | per-cell error | exact boards |
| --- | --- | --- | --- |
| identity (0.0 crossing) | `0.639409` | `0.211667` | `0` |
| best threshold (bound, never a read) | `0.744388` | `0.117667` | `0` |

## Why it fell short, measured

The errors run through every confidence band rather than concentrating at the crossing:

- `|logit|` in `[0, 0.5)`: 209 cells, 117 errors, `0.559809` rate
- `|logit|` in `[0.5, 1)`: 324 cells, 111 errors, `0.342593` rate
- `|logit|` in `[1, 2)`: 500 cells, 111 errors, `0.222` rate
- `|logit| >= 2`: 1,967 cells, 296 errors, `0.150483` rate

That last band is the decisive one: the arm is confidently wrong on `15.0%` of high-confidence cells,
where the M2 head errs on `2.1%`. A displaced crossing would put its errors at the cut and leave the
extremes clean; this profile is a model that does not represent the scored population — the declared
cross-space cost of training in `v3` and scoring in `v4b`, not a calibration problem.

## What it refuses

- **The capacity lever as a replacement path.** In its own space at sixteen times the budget its twelve
  priors were refused at, it is still `0.223228` short, and its oracle bound is short too.
- **A like-for-like test until a v4-native path exists.** The lever cannot train on `v4m` at the
  published capture size at all (V-261), so no capacity card can claim a replacement test against the
  M2 trunk without that path first.
- **A threshold story.** The best cut is below the bar, so no crossing card follows from this arm.
- **EXP-040's "next object" as a wider occupancy head.** The tree cannot widen it:
  `component_capacity` bounds component slots, is parameter-identical across `10..64` (V-082), and
  leaves `Linear(dim, 1)` untouched. EXP-040 priced an object the architecture cannot express; this
  card measured the closest one and refused it.

## What comes next

The recorded next object is **a v4-native capture path for the capacity lever** (or a v4 render at or
below `512` with full validity) plus its own corpus gate, then **a declared trunk-width lever**, which
capacity cannot express (V-082). Neither is admissible as another capacity arm on `v3`.

## Limitations

- The arm trains in `v3` and is scored in `v4b`; the cross-space confound is part of the result and
  cannot be separated from the lever by this design.
- `0.211667` per-cell error is far from the `0.026%` exactness needs under `(1-e)^200`; no exactness
  inference is drawable.
- The bound is label-chosen and reported for mechanism only; it is never a read.
- The profile's job receipt under the canonical name (`runs/exp041-profile-job.json`) is the passed
  `r5` run; the refused `r1` receipt is preserved at
  `runs/attempts/exp041-profile-refused-r1-job.json`.

## Receipts

| artifact | path | head | status |
| --- | --- | --- | --- |
| card | `docs/EXPERIMENT_CARDS.md` | `1cacbd6` | pre-registered, amended at `3a99db0` |
| admission (refused) | `runs/attempts/exp041-profile-refused-r1-job.json` | `1cacbd6` | failed, V-261 |
| admission | `runs/exp041-profile-r5-job.json` | `3eb2328` | passed, 112.532 s |
| fit (refused, command) | `runs/attempts/exp041-fit-refused-r1` | `3eb2328` | omitted the declared start |
| fit | `runs/exp041-fit-r3-job.json` | `c08665b` | passed, 2,286.741 s |
| read (gate defect) | `runs/exp041-read-r2-job.json` | `ef954a2` | capacity gate read the wrong source |
| read | `runs/exp041-read-r3-job.json` | `014b05e` | passed, 59.340 s |
| aggregate | `docs/evidence/exp041-capacity/result.json` | `014b05e` | copies the read verbatim |
