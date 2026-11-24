# EXP-043 — the declared trunk-width lever, against `0.862637` in the v4-native space

**Question.** At a matched fresh start in the v4-native space, does a wider decision path (`240`) reach
the occupancy head's best possible read, `0.862637`, on the same fifteen held-out boards where `192`
did not?

**Answer: rejected.** The lever reads `0.683138` F1 at the `0.0` crossing (`0.171` per-cell error), the
control `0.663170` (`0.192667`): a paired delta of **`+0.019968`**, which is `-0.179499` short of the
replacement bar and `-0.184565` short of the claim bar. The bound is `0.713351`. Both arms are
`refused`; the lever is rejected by the pre-registered rule. The declared prediction held
(`refused`, lever in `0.63–0.72`, delta in `0.000–0.020`).

## What ran

| Arm | Variable | Fit | Read | Identity |
| --- | --- | --- | --- | --- |
| control | `--trunk-dimension 192` | `470.020` s, 256 steps, `512²` input | `0.663170` | `TetrisStateNet-M3` |
| lever | `--trunk-dimension 240` | `553.849` s, 256 steps, `512²` input | `0.683138` | `TetrisStateNet-M3-W48x96x192x256-D240` |

Both arms: `v4m` + `--native-capture` at side `512`, capacity `64`, fresh seeded start, seed
`20261026`, 256 steps, `1,500` s internal wall, `4,096` MiB ceiling. Admission profiles `63.391` s
(`192`) and `70.950` s (`240`). Every gate on both reads passes — `population`, `reference`,
`bound`, `native` and the new `width` gate, which checks the knob, the config dimension and the
derived architecture name.

The control reproduces EXP-042's read to the digit (`0.663170`, `0.192667`, bound `0.808950`), so the
instrument and the population are the same ones that refused the capacity lever.

## What it settles

1. **Width does move the read, but not nearly enough.** `+0.019968` F1, positive on `11` of `15`
   boards, takes the lever from `0.663170` to `0.683138` — still `0.179499` below the head it would
   have to replace. Note the size: the programme refuses to claim a delta below `0.020` F1, and this
   one lands **below** that floor, so it is not a claimable improvement either.
2. **V-082's separation is confirmed in the v4-native space.** `component_capacity` could not express
   this lever; the width knob does, and the identity is derived from the verified config.
3. **The refusal is not a space or provenance artefact.** Both arms trained and scored in v4 through
   the native path, both gates green, and the control is a check on the instrument.

## Next object, as the declared branch names it

Because the delta is positive but sub-bar, the declared branch prices a **longer v4-native schedule at
both widths** (1,024 steps, two arms, ~6,400 s) to test whether the widths separate once the budget
stops being the binding term. That is a new pre-registered card; EXP-043 is not re-run to look for a
better seed, and no third width is admitted.

Receipts: profiles `runs/exp043-base-profile-job.json`, `runs/exp043-d240-profile-job.json`; fits
`runs/exp043-base-fit-job.json`, `runs/exp043-d240-fit-job.json`; reads
`runs/exp043-read-base-job.json`, `runs/exp043-read-d240-job.json`; aggregate
`docs/evidence/exp043-trunkwidth/result.json`.
