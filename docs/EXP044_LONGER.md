# EXP-044 — the longer schedule at both trunk widths, against `0.862637`

**Question.** EXP-043 rejected the trunk-width lever at 256 steps: `240` read `0.683138` against the
`192` control's `0.663170`, a paired `+0.019968` that sits *below* the programme's own `0.020` claim
floor. Was that a budget artefact? At a 1,024-step schedule in the v4-native space, do the same two
widths separate by more than the floor, and does either reach the replacement head's best possible
read, `0.862637`, on the same fifteen held-out boards?

**Answer: refused — and the width signal is real.** The lever reads `0.756720` F1 at the `0.0`
crossing (`0.117667` per-cell error) against the control's `0.631462` (`0.221`): a paired delta of
**`+0.125258`**, positive on **13 of 15** boards. That clears the `0.020` floor six times over, so
the width lever is no longer inert at this budget — but the lever is still `-0.105917` short of
`0.862637` and `-0.110983` short of the claim bar, and the pre-registered rule rejects any read that
misses the bar. The bound is `0.792880` (lever) and `0.817494` (control); the bound is never a read.

## What ran

| Arm | Variable | Fit | Read | Identity |
| --- | --- | --- | --- | --- |
| control | `--trunk-dimension 192` | `1,699.586` s, 1,024 steps, `512²` input | `0.631462` | `TetrisStateNet-M3` |
| lever | `--trunk-dimension 240` | `1,899.184` s, 1,024 steps, `512²` input | `0.756720` | `TetrisStateNet-M3-W48x96x192x256-D240` |

Both arms: `v4m` + `--native-capture` at side `512`, capacity `64`, fresh seeded start, seed
`20261026`, `1,024` steps, `2,800` s internal wall (`3,200` s runner), `4,096` MiB ceiling.
Admission profiles `64.365` s (`192`) and `71.033` s (`240`), of `420`; reads `23.323` s and
`61.851` s, of `900`. Every gate on both reads passes — `population`, `reference`, `bound`, `native`
and `width`.

## What it settles

1. **The 256-step null was a budget artefact.** The same pair, same seed, same population: at 256
   steps the delta was `+0.019968`; at 1,024 steps it is `+0.125258`. The lever gained `+0.073582`
   while the control **lost** `-0.031708`. Width is not an inert axis; it is budget-gated, and the
   256-step pilot could not have seen it.
2. **Longer training is not uniformly better.** The `192` arm reads *worse* at 1,024 steps
   (`0.631462`) than at 256 (`0.663170`), and its per-cell error rises `0.192667 -> 0.221`. The
   schedule helps only the arm that has the capacity to use it. Any future card that predicts
   "more steps, same direction" for both arms has to carry this counter-example: the control
   regressed.
3. **The declared prediction is half right and half wrong, and both halves are recorded.** The
   verdict (`refused`), the lever's range (`0.756720` inside `0.70-0.78`) and the positive-board
   count (13 of 15, predicted at least 9) held. The control's range (`0.68-0.76`) missed low at
   `0.631462`, and the delta's range (`+0.005` to `+0.040`) missed high at `+0.125258`. The
   aggregate records the miss as `prediction_held: false` with its clauses, not as a held
   prediction.
4. **The refusal is about the bar, not about width.** The lever is `0.105917` below the head it
   would have to replace, with `3.53` cells of residual per-cell error (fifteen boards at 30 known
   cells: `0.117667`). The `0.020` claim floor is not the binding constraint any more; the lattice
   term is.
5. **The record's own rule was applied without tuning.** No third width, no seed change, no re-run.
   The lever is rejected because the declared rule says a read below `0.862637` is a rejection,
   however large its paired improvement.

## Next object, as the declared branch names it

The declared branch for a signal above the floor and a read below the bar is a head that can use the
width; DIRECTION section 4 ranks the canonicalizer first (its term is `0.242` F1, its bar the
deterministic instrument's `0.329` cells). The next card is the **canonicalizer, scored at this
measured `240`/1,024 baseline** on the same fifteen boards, not another width and not another seed.

## Disk, recorded against the card's declared budget

The card priced `<= 0.8` GiB for the two arms on three snapshots; `--checkpoint-every 128` retained
eight snapshots per fit, so the fits hold `815` MiB (`192`) and `1.1` GiB (`240`) and the admission
profiles another `256` MiB and `335` MiB. That is a real miss of the declared disk line (V-270),
recorded rather than trimmed: no run evidence was deleted, and the cost model is corrected for future
cards - a snapshot count is a property of the checkpoint cadence, not of the arm count.

Receipts: profiles `runs/exp044-base-profile-job.json`, `runs/exp044-d240-profile-job.json`; fits
`runs/exp044-base-fit-job.json`, `runs/exp044-d240-fit-job.json`; reads
`runs/exp044-read-base-job.json`, `runs/exp044-read-d240-job.json`; aggregate
`docs/evidence/exp044-trunkwidth-longer/result.json`. Pre-registration commit `08e7e72`.
