# EXP-042 — the capacity lever studied in the space it scores

**Question.** With capture, training and scoring all in v4, does a component-capacity fit at the pilot
budget replace the occupancy read at `0.862637` or claim at `0.867703`?

**Answer: refused.** The head reads `0.663170` F1 at the `0.0` crossing (`0.192667` per-cell error,
`0` exact boards), `-0.199467` to the replacement bar and `-0.204533` to the claim bar. Its
label-chosen bound is `0.808950`. The card predicted `refused` in `0.55-0.80`; `0.663170` sits inside
it, so the prediction held.

## Why this run exists

EXP-041 could not study the lever where it scored: `component_capacity > 0` requires a prepared raster
that is fully opaque and was not resized, and every v4 corpus case at the published capture size
violated one or both (V-261). Its v3 arm read `0.639409` with a `0.211667` cell error, so the
v3-to-v4b transfer confound and the lever were entangled and neither could be priced.

`--native-capture` removes the entanglement: a v4 client whose `capture` exceeds the side is redrawn
with `cell` and `capture` scaled together, shrinking `cell` one step at a time until the render fits
at or below `512`. `prepare_image` then does no resize and the raster is the drawn raster, so the two
conditions hold. Each case records the redraw (`mode`, `source_capture`, `source_cell`, `cell`,
`attempts`, `image_size`) under `record["native_capture"]`, and the fit's `recovery_contract` carries
the policy so the read can check it.

## The run

| Stage | Command shape | Receipt | Time |
| --- | --- | --- | --- |
| Admission profile | 2 steps, `--profile-square`, `--native-capture`, `v4m` | `runs/exp042-profile-r2-job.json` (`passed`) | `170.307` s |
| Fit | 256 steps, capacity 64, seed `20261026`, `v4m` | `runs/exp042-fit-r3-job.json` (`passed`) | `471.206` s |
| Read | `--trial EXP-042`, 15 held-out `v4b` boards | `runs/exp042-read-r3-job.json` (`passed`) | `21.766` s |

The fit drew at most `262,144` input pixels (exactly `512 x 512`), the checkpoint is
`8988686a9282…`, and the read re-scored `runs/exp026-fit` to `0.847703` on the same pass as the
reference gate. All five gates pass: `population` (15 of 15), `reference`, `capacity`
(`capacity 64, steps 256, seed 20261026, corpus v4m`), `bound` (`0.808950` against the instrument
ceiling `0.918894`) and `native` (`True/True, side 512, max input pixels 262144 <= 262144`).

## What it settles

1. **V-261 is closed by a run, not a stub.** Capture, training and scoring all happened in v4.
2. **The confound was real and small.** The v3 arm read `0.639409`; the v4-native arm reads
   `0.663170`, `+0.023761`. The space was worth about `0.024` F1, not the `0.223228` gap.
3. **The binding term is the head and the schedule.** The confidence profile is `0.407407` error below
   `0.5`, `0.246445` at `0.5-1`, `0.354582` at `1-2` and `0.150301` at `>= 2`, against the M2 head's
   `2.1%` in the most confident band: this head is under-trained at `256` steps, and its label-chosen
   bound (`0.808950`) is below the bar as well, so no threshold can rescue it.
4. **`component_capacity` still cannot express a width lever (V-082).** The lever the checkpoint
   exposes is the occupancy head's width; capacity is not it.

## Next object

A declared trunk-width lever, with the native capture policy kept as the standing v4 recipe: a head
with more capacity is the only remaining term that the evidence points at, and it must be
pre-registered and scored against `0.862637` on the same fifteen boards. The binder is
`docs/evidence/exp042-v4native/result.json`; the card is EXP-042 in `docs/EXPERIMENT_CARDS.md`.
