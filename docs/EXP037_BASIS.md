# EXP-037: the per-client basis correction is the wrong shape

**Verdict: `basis-per-board`.** V-249's closed entry named the mix-validated per-client basis
correction as the next hypothesis. The committed teacher table
(`docs/evidence/teacher-mix-v4.json`) carries a scalar `cells` and `cases` per client, not a basis
transform, so the correction cannot be *applied* from the existing artifacts. The card does not assert
otherwise: it measures the decomposition the hypothesis rests on, on the same fifteen held-out boards,
and reports the identity read as its score.

| client | mean offset (cells) | within-client spread (cells) | cases |
|---|---|---|---|
| `console_tv_v4` | `0.609213` | `0.948525` | 5 |
| `mobile_dark_v4` | `0.230778` | `0.404581` | 5 |
| `mobile_light_v4` | `3.846658` | `4.803253` | 5 |

- **Between-client share:** `0.386758` of `196.778985` squared cells, against the card's declared `0.50`.
- **Identity cell:** the stage condition re-scored here reads `0.847703` at the `0.0` crossing, and the
  decomposition's per-board magnitude equals the scorer's displacement exactly (geometry gate).
- **Why it fell short:** one client *does* carry a per-client offset (`mobile_light_v4`, `3.846658`
  cells), but its per-board spread is larger still (`4.803253` cells). Across the population `61.3%` of
  the squared basis error is **within** a client, so a per-client constant - however it were
  validated - would leave most of the error untouched. The hypothesis was about the right quantity and
  the wrong resolution.
- **Margin against `0.847703`:** `0.000000` by construction - the correction is not applicable, so the
  score cell is the standing read. The measured result is the decomposition, not a new number.
- **Next hypothesis, named:** a **per-board basis refinement** (the demoted canonicalizer) with
  `4.803253` cells of within-client spread as its measured target. That is the quantity the data
  leaves, and it is per board by measurement rather than by preference.

**Receipts.** `runs/exp037-read-r3-job.json` `passed`, exit `0`, clean head `5983693`,
`git_dirty: false`; the two refused attempts are kept (V-255). Aggregate:
[docs/evidence/exp037-basis/result.json](evidence/exp037-basis/result.json).
