# EXP-006 - low-dimensional family registration search

Status: **`family-stalls`, 2026-11-18.** Receipt
[exp006-family-search.json](exp006-family-search.json), card
[EXPERIMENT_CARDS.md](EXPERIMENT_CARDS.md#exp-006---low-dimensional-family-registration-search),
instrument `src/tetris_vision/family_search.py`, harness `scripts/exp006_family_search.py`,
contracts `tests/test_family_search.py` and `tests/test_exp006_receipt.py`.

## The question

EXP-005 left registration in an uncomfortable position: the residual separated the true quad from
the declared `2.5`-cell perturbation by a factor of `5.2` on `32/32` held-out cases (`0.016661`
against `0.087291`), yet its declared eight-parameter corner walk ended `2.364` cells out with
`0/32` cases inside `0.25`. Two readings fit that result - the objective's landscape is too rugged
for local descent, or eight free corners can trade appearance against geometry without ever reaching
the truth. EXP-006 separates them by making the search *narrower than the geometry it is looking
for*: every admitted client renders an affine board, so the answer is a rotated, anisotropically
scaled rectangle - five numbers, not eight.

## What the instrument does

On the same stride draw EXP-003 and EXP-005 scored (32 of P1's 301 visible non-empty cases,
`index(i) = round(i * 300 / 31)`, imported from EXP-003's builder so case identity cannot drift):

- **State and template.** The generator's own board (oracle state, so only geometry varies),
  rendered once with EXP-003's declared independent re-render seed and sampled onto the true
  lattice's canonical frame. That raster is the fixed appearance template for every warp.
- **Family.** `centre (2) + rotation (1) + pixels per cell along the lattice's u and v (2)` = five
  parameters. The receipt checks per case that the truth's own five numbers rebuild its quad to
  `1e-6` px, so "the truth is in the family" is measured: `32/32` cases.
- **Objective.** EXP-003's residual, mean absolute RGB difference over the board interior, through
  the differentiable canonical warp - not a squared loss (the pre-run amendment measured L2 settling
  on a *lower* loss at the wrong geometry).
- **Search.** Nine declared seeds (rotation `-8`, `0`, `+8` degrees crossed with edge factors
  `0.7`, `1.0`, `1.4` of the coarse estimate's implied edges), each sieved `40` steps at `16`
  canonical px per sampled point, the best two continuing down a `16 -> 8 -> 4 -> 1` pyramid at
  declared per-level rates (`2.0`, `0.6`, `0.2`, `0.05` px per step, `40/60/60/60` steps). The box
  is tied to the start (`+/-4` cells of centre, `+/-20` degrees, each axis within a factor of two),
  and every binding of a box is recorded per case.
- **Controls, reported beside the reading and never as it.** The geometry-blind negative control is
  the same search against a constant raster at the template's mean colour; the card reads
  `control-invalid` if that control recovers a quad inside `0.25` cells on more than `3` of `32`
  cases.
- **Readings.** `family-recovers` needs mean `<= 0.10` cell, p95 `<= 0.25`, at least `29/32` cases
  inside `0.25`, the control clean and mean latency `<= 5.0` s; `family-partial` is the accuracy band
  without the cost ceiling or with the pass band missed; everything else is `family-stalls`.

Seven of the drawn cases (indices `0, 1, 2, 8, 9, 16, 17`) were used as the preflight that fixed
the schedule, so those seven are not out-of-sample for the schedule's *design*. The card's pre-run
amendment records that and the four measured changes it made; no change was made after a receipt
existed.

## Result

| Client | Cases | Mean corner error | p95 | Cases inside `0.25` | Mean latency |
|---|---|---|---|---|---|
| `heldout_mobile_dark` | 10 | **0.011** | 0.023 | **10/10** | 5.238 s |
| `heldout_custom_same` | 10 | 0.242 | 1.037 | 8/10 | 5.883 s |
| `heldout_handheld_1bit` | 12 | 1.750 | 4.140 | **0/12** | 4.601 s |
| **pooled** | **32** | **0.735** | **2.797** | **18/32** | **5.201 s** |

- **The family search beats the eight-parameter walk on every statistic, and still misses the
  bar.** Mean `2.364` -> `0.735` cells, p95 `5.141` -> `2.797`, cases inside `0.25` `0/32` -> `18/32`,
  and `16/32` cases inside `0.10`; `30/32` cases improve on the declared `2.508` start (`2.551`
  p95). Max is `4.788`. No case finished on a declared box wall (`0` centre, `0` rotation, `0`
  scale bindings), so the result is interior search behaviour, not a clamped answer.
- **The result is a per-client split, and that is the finding.** `heldout_mobile_dark` is effectively
  exact - `0.011` cells mean, all ten cases inside `0.25`; `heldout_custom_same` reaches `8/10`;
  every `heldout_handheld_1bit` case fails, ending `0.905`-`3.49` cells out. A single pooled mean
  hides both halves.
- **The objective prefers a worse geometry on the failing client.** Pooled residuals are
  `0.016662` at the truth, `0.087291` at the start, `0.042017` at the search's answer and `0.127135`
  under the blind template: the search improves on the start by a factor of two and still lands on a
  geometry the objective itself scores worse than the truth. The information is present and the
  search is choosing a different basin, not failing to see one.
- **The negative control holds.** With a geometry-blind template the same search leaves `0/32` cases
  inside `0.25` (`5.923` cells mean), so the reading is not an artifact of the search always
  returning something near the start.
- **Cost.** The job ran `443.1` s wall (`438.5` s recorded in the receipt) at `448,278,528` B peak
  job commit (`428` MiB) against a `1.5` GiB ceiling, `1,140` warps per case every time. Latency is
  `5.201` s mean (`5.809` median, `6.454` p95, `10.072` max) against the `5.0` s bar: the bar is
  exceeded even though the accuracy band is missed, and the receipt reports both separately
  (`cost_bound: false`) so neither can be read as the other.
- **Determinism.** An earlier run stopped by the host going offline (`runs/exp006-r3.log`) had
  completed 24 cases; all 24 reproduce the committed receipt's per-case means to three decimals.
  The committed receipt is the fourth launch; the second is preserved as
  `runs/exp006-family-search-superseded-r2.json` after a defect in the supervisor's elapsed field
  (V-201) was fixed, and the third is the partial log above.

## The per-client split, diagnosed after the fact

A post-hoc diagnostic (no verdict, not an instrument in the card) measures the residual at the truth
and at `0.1`, `0.25`, `0.5` and `1.0` cell displacements of the same quad, per client
(`runs/exp006-diag-curvature.py` -> `runs/exp006-curvature.json`, 32 cases, `114.3` s, job
`runs/exp006-diag-curvature-job.json`):

| Client | Residual at truth | Gain at `0.1` cell | Truth floor vs `mobile_dark` | `0.1`-cell gain / floor |
|---|---|---|---|---|
| `heldout_mobile_dark` | `0.001412` | `0.012500` | 1.0x | **8.9x** |
| `heldout_custom_same` | `0.027376` | `0.007332` | 19.4x | 0.27x |
| `heldout_handheld_1bit` | `0.020441` | `0.015841` | **14.5x** | 0.78x |

- **The residual is not flat at the truth on any client.** A `0.1`-cell displacement moves the
  `1-bit` client's residual by `0.0158`, the largest absolute response of the three, so EXP-006's
  failures on that client are not a sub-cell localisation limit at the truth.
- **What differs is the floor.** The `1-bit` client's residual at the *correct* geometry is `14.5`
  times the mobile client's, because an independently drawn 1-bit render does not match the capture
  element for element. A `0.1`-cell step is therefore worth less than one unit of that client's own
  appearance mismatch, while on `mobile_dark` it is worth nine. The search stops improving when its
  steps and the render mismatch are the same size - and the `1-bit` finals, `0.9`-`3.5` cells out,
  say it was captured by a different basin well before it got that far.
- **What the diagnostic does not measure.** Barrier heights between basins, or the size of the
  residual in a wrong basin. It measures sensitivity, so it names the client whose objective is
  noisiest in absolute terms; it does not by itself prove the `1-bit` search would have converged
  with a tighter box or a different schedule.

## What this means

1. **Registration is not solved.** `18/32` cases inside `0.25`, mean `0.735` cells: the pre-
   registered bar is missed on the accuracy band, and the cost ceiling is missed too.
2. **The family is the right width and the wrong objective for the aliased client.** Five parameters
   beat eight free corners decisively (`2.364` -> `0.735` mean, `0/32` -> `18/32` inside the bar) and
   `mobile_dark` is solved to `0.011` cells, but `handheld_1bit` never reaches the bar. Narrowing the
   family further would not fix the client whose residual floor is `14.5` times the resolving
   client's.
3. **This is a per-client wall, not a general one.** Twice a search now fails on the same client
   family: EXP-005's corner walk failed everywhere, EXP-006's family search fails only where the
   appearance mismatch dominates. Stated as a wall it is a wall on *aliased/1-bit appearance under
   an independently drawn template* - the mechanism's information bound is the template mismatch,
   measured at `0.0204` residual on `1-bit` against `0.0014` on `mobile_dark`.
4. **EXP-002 stays unstarted and no learned renderer is commissioned.** Nothing here argues for one:
   the renderer's own residual still separates the truth by a factor of five, and its failure is
   per-client and measurable.
5. **The next instrument is named, not started.** The cheapest decisive follow-up is to attack the
   template mismatch that dominates the `1-bit` floor - a declared multi-scale or smoothed residual,
   or an independent redraw per hypothesis, which EXP-003 already flagged as a precondition for any
   claim that rests on the aliased clients - and to re-read this same 32-case draw with the same
   bars, so the two mechanisms are comparable. It is not commissioned here.

## Reproduction

```
$ .venv/Scripts/python.exe scripts/run_bounded.py --memory-mib 1536 --wall-seconds 1500 \
    --work-items 32 --receipt runs/exp006-r4-job.json -- bash -c \
    '.venv/Scripts/python.exe scripts/exp006_family_search.py \
       --receipt docs/exp006-family-search.json --cases 32'
```

The receipt carries the population and draw indices, the declaration (family, objective, template,
seeds, sieve, levels, box, bars, control), the per-case start and final and control corner errors,
the per-case residuals, parameters, seed winner, sieve ranking, fine-level trace and box bindings,
the wall and commit bound, and the SHA-256 of `render_v3.py`, `render_compare.py`,
`family_search.py`, `refine.py`, the harness and the EXP-003 builder it reuses.
`tests/test_exp006_receipt.py` re-derives every published summary from the per-case rows, re-decides
the reading from the declared bars (not from the verdict), re-checks the control and asserts the
receipt's bounded-job duration is a positive number below its own wall cap.
