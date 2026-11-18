# EXP-008 - objective roughness and blur-continuation on the aliased client

Status: **`continuation-stalls`, 2026-11-18.** Receipt
[exp008-blur-continuation.json](exp008-blur-continuation.json), card
[EXPERIMENT_CARDS.md](EXPERIMENT_CARDS.md#exp-008---objective-roughness-and-blur-continuation-on-the-aliased-client),
instrument `src/tetris_vision/blur_continuation.py`, harness `scripts/exp008_blur_continuation.py`,
contracts `tests/test_blur_continuation.py` and `tests/test_exp008_receipt.py`.

## The question

EXP-007 compensated the independently drawn template, halved the aliased client's residual at the
correct geometry (`0.020441` -> `0.009156`) and doubled the objective's truth/start contrast
(`0.096` against the plain `0.191`) - and the search still finished `0.7`-`3.5` cells out. The
explanation it left standing, and the one this card pre-registers before any measurement, is the
objective's **roughness between basins**: on a 1-bit client a cell's pixels flip discretely as
membership changes, so the residual a descent sees need not be smooth at the scale of the steps it
takes, and a descent can be captured short of a minimum that exists.

Two things are measured here and kept apart: a **search-free path reading** (does the objective rise
between the start and the truth on this client at all?) and the **continuation search** (does
optimising a blurred objective and sharpening it as the descent proceeds move the board?).

## What the instrument does

EXP-006's family, nine declared seeds, `16 -> 8 -> 4 -> 1` pyramid with its declared per-level rates,
box, oracle state, EXP-003 re-render seed and start are unchanged, as is EXP-007's photometric fit
(per-channel gain clamped to `[0.5, 2.0]`, bias free, least squares over the board interior). What
changes is the softening: instead of one fixed sigma in canonical pixels it is a **declared schedule
per pyramid level**, in cell units - `1.0, 0.5, 0.25, 0.125` at levels `16, 8, 4, 1`. The finest
level's `0.125` cell is exactly EXP-007's fixed `1.0` canonical pixel, so the **terminal objective is
the one EXP-007 optimised**; the difference between the two experiments is the coarse landscape the
descent starts in, not the loss it ends on. A contract asserts both.

The path reading is defined through the truth's parameters, so it is an **instrument reading**: it
measures the objective and says nothing about whether a search could localise the board. For each
case, `41` declared samples (`k/40`, `k = 0..40`) along the straight line in the five parameters from
the start's implied parameters to the truth's are scored with EXP-003's residual, and three numbers
are published: interior local minima (`r[i] < r[i±1] - 1e-9`), the barrier
`(max r - r[truth]) / (r[start] - r[truth])` (`1.0` for a monotone descent, `null` when the start is
not above the truth, with the flag and both counts published), and whether the truth is the path's
minimum within `1%` of that gap. No search, seed or predictor reads them.

## Result

| Client | Cases | Mean corner error | p95 | Cases inside `0.25` | Path minima | Path barrier | Truth is path minimum | Matched floor at truth | EXP-006 / EXP-007 mean |
|---|---|---|---|---|---|---|---|---|---|
| `heldout_mobile_dark` | 10 | 0.027 | 0.081 | **10/10** | 0.0 | 1.000 | 10/10 | `0.000854` | 0.011 / 0.020 |
| `heldout_custom_same` | 10 | 0.060 | 0.200 | 9/10 | 0.1 | 1.002 | 10/10 | `0.009925` | 0.242 / 0.073 |
| `heldout_handheld_1bit` | 12 | **1.281** | 1.633 | **0/12** | 2.42 | **1.003** | **12/12** | `0.009156` | 1.750 / 1.974 |
| **pooled** | **32** | **0.507** | **1.576** | **19/32** | 0.94 | 1.001 | **32/32** | `0.006802` | 0.735 / 0.769 |

- **The card does not pass: `continuation-stalls`.** Mean `0.507` cells against the `0.25` fail bar,
  p95 `1.576` against `0.40`, `19/32` cases inside `0.25` against the required `29` (`17/32` inside
  `0.10`), max `1.709`. All `32/32` cases improve on the declared `2.508`/`2.551` start, the truth is
  in the family `32/32`, no case finishes on a declared box wall (`0` centre, `0` rotation, `0`
  scale), gains stay at `0.987`-`0.990`, and the geometry-blind control is clean (`0/32` inside
  `0.25`, `5.244` cells mean).
- **P1 is not met: the aliased client's start-to-truth path is nearly monotone.** Its mean interior
  minima are `2.42` (bar `3`), its mean barrier is **`1.0032`** (bar `1.05`) - a three-thousandth of
  the start-to-truth gap, i.e. the path rises by `0.3%` above its own start, not over a ridge - and
  the truth is the path's minimum in **`12/12`** cases (bar: at most half). Mobile's reading is
  `0` minima and barrier `1.000` `10/10`, which is what a smooth client should look like. So the
  **straight path to the truth is not rough on the client that fails**: whatever traps it is not a
  barrier between the start and the answer.
- **P2 is not met: the continuation does not move the client.** `0/12` cases inside `0.25`
  (predicted `>= 8`), mean `1.281` against EXP-006's `1.750` and EXP-007's `1.974` - a real `27%`
  improvement, and still nowhere near the bar, with every case `1.03`-`1.36` cells out.
- **It does improve the other clients and the pooled statistics.** `custom_same` `0.073` -> `0.060`
  (`9/10` inside, p95 `0.200`), mobile `0.020` -> `0.027` (`10/10`), pooled mean `0.769` -> `0.507`
  and p95 `3.688` -> `1.576`. The coarse-to-fine objective is a better-conditioned descent on the
  clients that already work; it is not a fix for the one that does not.
- **Cost is reported separately, and on this run it does not bind.** `1,140` warps per case every
  time, latency mean `3.460` s (`3.410` median, `3.654` p95, `4.310` max) against the `5.0` s bar,
  job `264.8` s wall and `466,403,328` B peak commit (`445` MiB against the `1.5` GiB ceiling).
  `cost_bound: false` because the accuracy band is missed, not because the clock is. The card's
  declared expectation was that this instrument would cost *more* per step than EXP-006's; on the
  measured run it costs less (`3.460` s against EXP-006's `5.201` s and EXP-007's `6.968` s), so no
  cheaper comparison is proposed and no bar is re-scored.

## What this means

1. **The roughness explanation is not the explanation, and saying so is the result.** The card's
   predictors were built to be refutable and both failed: the path to the truth is monotone to three
   thousandths on the client that fails, and the smoothed objective still leaves it outside the bar.
   The decision branch the card named in advance applies verbatim - `continuation-stalls` with P1
   unmet **retires the roughness reading before a search is blamed for it**.
2. **The trap is off the straight line.** Two measured facts narrow it: the path from the start to
   the truth descends everywhere (P1), and all `32/32` cases finish with a *worse* objective value
   than the truth's own - `1-bit` final matched residual `0.0470` against the truth's `0.00916`
   (`5.13x`), mobile `2.51x`, custom-skin `1.25x`. So the objective does contain a better point than
   wherever the descent stops; the descent simply does not reach it, while leaving the start-to-truth
   line. The `1-bit` answers are also *consistent* - per-case means `1.03`-`1.36` cells with a
   within-case corner spread of `0.65` - a displaced answer rather than a scattered one. (Both are
   post-hoc: labelled, outside the verdict, and they are descriptions of the receipt, not a new
   instrument.)
3. **Continuation is a real but per-client improvement.** It lowers the pooled mean `34%`, p95
   `57%` and the `1-bit` mean `27%` with no client made worse, at `3.46` s per case, and it is
   cheaper than either predecessor. That is worth keeping as the descent schedule of the family
   search; it changes no verdict.
4. **Registration stays unsolved, EXP-002 stays unstarted, and no learned renderer is
   commissioned.** Three mechanisms have now failed on this client - EXP-005's corner walk
   everywhere, EXP-006's family search there, EXP-007's compensated comparison and this
   continuation - and two candidate causes are excluded by measurement (the family's width, the
   template mismatch) and one by this card (path roughness).
5. **The next declared question is the terminal objective's own minimum, not the search's path.**
   The measurement that separates "the descent is lost" from "this objective's minimum is not at the
   truth" is a declared sub-cell profile of the terminal objective around the *found* answer and
   around the truth on the same draw - a step-scale reading like this card's path reading, with the
   same discipline: stated before the run, refutable, and outside the verdict. It is named here and
   not started; no learned renderer and no EXP-002 work follows from it.

## Defects fixed in this pass

- **V-204** - the receipt's per-client blocks published the roughness *lists* but not their means,
  so the two pre-registered predictors could not be recomputed from the receipt alone. The contract
  caught it before commit; `_summarize` now publishes `minima_mean`, `barrier_cases`, `barrier_mean`
  and `truth_minimum_fraction`, and the declared run was re-executed under the same card, draw, seeds
  and schedule. The two runs' per-case geometry, residuals, gains, parameters and path readings are
  identical in `32/32` cases, so the fix published fields and changed no measurement.
- **V-205** - a contract compared the unrounded latency median against its six-decimal publication,
  so a correct rounding failed; the contract now compares at the precision the receipt publishes.

## Reproduction

```
$ .venv/Scripts/python.exe scripts/run_bounded.py --memory-mib 1536 --wall-seconds 1500 \
    --work-items 32 --receipt runs/exp008-r2-job.json -- bash -c \
    '.venv/Scripts/python.exe scripts/exp008_blur_continuation.py \
       --receipt docs/exp008-blur-continuation.json --cases 32'
```

The receipt carries the population and draw indices, the declaration (family, objective, the
per-level sigma schedule, photometric fit, path sampling and its two declared tolerances, template
rule, seeds, sieve, levels, box, bars, control and both predictors), the per-case start/final/control
corner errors, the `41`-sample path trace with its minima, barrier and truth-minimum flag, the plain
and matched residuals at the truth, at the start and at the answer, the fitted gain and bias, the
per-case parameters, seed winner, sieve ranking and box bindings, the pooled and per-client summaries
including the roughness statistics, the wall and commit bound, and the SHA-256 of `render_v3.py`,
`render_compare.py`, `family_search.py`, `appearance_match.py`, `blur_continuation.py`, `refine.py`,
the harness and the EXP-003 builder it reuses. `tests/test_exp008_receipt.py` re-derives every
published summary from the per-case rows, re-decides both predictors from their own declared numbers,
re-decides the reading from EXP-006's bars, re-checks the control, asserts the terminal sigma is
EXP-007's, and asserts the declared schedule is EXP-006's so the four experiments stay comparable.
