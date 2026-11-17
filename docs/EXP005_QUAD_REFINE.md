# EXP-005 - render-and-compare geometry refinement from a perturbed quad

Status: **`geometry-identifies-search-stalls`, 2026-11-17.** Receipt
[exp005-quad-refine.json](exp005-quad-refine.json), card
[EXPERIMENT_CARDS.md](EXPERIMENT_CARDS.md#exp-005---render-and-compare-geometry-refinement-from-a-perturbed-quad),
instrument `src/tetris_vision/quad_refine.py`, harness `scripts/exp005_quad_refine.py`, contracts
`tests/test_quad_refine.py` and `tests/test_exp005_receipt.py`.

## The question

EXP-003 showed that the exact renderer's residual ranks and recovers a discrete state on clients it
was never tuned for - with the geometry given. Registration is what retired Candidate B (`3.032`
and `2.333` pooled mean corner cells). This card asks the question that connects the two: **with
the state given, does the residual find where the board is?**

## What the instrument does

Per case, on the same 32-case draw EXP-003 scored, the state is the generator's own board (oracle
state, so only geometry varies) rendered once with EXP-003's declared independent re-render seed and
sampled onto the true lattice's canonical frame; that raster is the fixed appearance template. The
capture is then sampled with a *candidate* frame and scored by EXP-003's residual (mean absolute RGB
difference over the board interior).

Two things are measured, and the pre-run amendment keeps them separate:

1. **The information question, with no search at all.** The residual of the true quad against the
   residual of the declared `2.5`-cell perturbation, ranked per case.
2. **The optimizer question.** A declared blind search - a `5x5` uniform-translation grid, then a
   coarse-to-fine ladder of per-corner steps (`2.0` down to `0.03125` cells, at most three sweeps
   per rung, best improving move accepted) - and the corner error it leaves.

The separation was added before any receipt existed, because the pre-run probe (`runs/exp005-dbg.py`,
four cases) measured the truth as the objective's clear minimum (`0.0265` against `0.0719` at the
start on `heldout_custom_same`) while the descent ended `0.4`-`7.2` cells out. Publishing that as a
registration verdict would have measured the optimizer and called it a wall.

## Result

| Client | Cases | Mean corner error | p95 | Mean latency |
|---|---|---|---|---|
| `heldout_custom_same` | 10 | 2.328 | 5.400 | 1.121 s |
| `heldout_mobile_dark` | 10 | **1.597** | 3.905 | 0.944 s |
| `heldout_handheld_1bit` | 12 | 3.033 | 5.245 | 0.838 s |
| **pooled** | **32** | **2.364** | **5.141** | **0.960 s** |

- **The residual identifies the geometry: AUC `1.000` (32/32).** The true quad's residual is
  `0.0167` mean against `0.0873` at the declared `2.5`-cell perturbation - a factor of `5.2`, far
  larger than the one-cell *state* signal EXP-003 had to resolve (`2.8`-`5.3%` of the noise floor on
  the aliased clients). Geometry is the easy variable, not the hard one.
- **The declared descent does not exploit it: mean `2.364` cells, p95 `5.141`, max `7.226`.** The
  start is `2.508` mean, so the search leaves the population essentially where it started and its
  p95 is *worse* than the start's (`5.141` vs `2.551`): `0` of 32 cases reach the `0.25`-cell bar,
  `21` improve at all, and every case lowers its residual (`0.0873` -> `0.0766` pooled) while
  wandering away from the truth at some corners. Reading: `descent-stalls`.
- **Cost.** `69.6` s wall, `368,558,080` B peak job commit, `324.5` warps mean per capture
  (`362` max), `16.9` accepted moves mean, `0.960` s mean latency (`1.278` s p95) inside the `2.0` s
  bar.

## What this means

The registered reading is the interesting mixed one, and it is worth stating precisely:

1. **The information is there.** A `2.5`-cell misregistration is separated by a factor of five in
   the residual on every case, in every client, with no training and one render per case. Whatever
   else is true, "the renderer cannot see where the board is" is false.
2. **This residual is not a usable objective for local descent.** The landscape between `2.5` cells
   and the truth is rugged: the residual is dominated by *appearance* agreement (panel, background
   bleed, effects), which changes discontinuously as the quad moves across cell boundaries, so a
   greedy coordinate walk accepts many small improvements that are not steps toward the truth. The
   measured cause is optimizer and landscape, not missing information - a different wall from the
   one that retired B, and one that a stiffer search (a similarity-family grid, or a smoothed
   multi-scale objective) could attack.
3. **Registration is not solved.** EXP-002 still needs corners at `0.1` cell, and the certified
   registration instrument remains the deterministic raster at `0.329` cells on its own population.
   C earns the refiner and abstention role from EXP-003, not this one.
4. **The honest next step is an optimizer, not a renderer.** Because the ranking gap is large, the
   cheapest decisive follow-up is a stiffer search over a low-dimensional geometry family
   (translation, scale, rotation) before any per-corner refinement - and only then a learned
   renderer, which this result does not argue for or against.

## Reproduction

```
$ .venv/Scripts/python.exe scripts/run_bounded.py --memory-mib 1536 --wall-seconds 1800 \
    --work-items 32 --receipt runs/exp005-r1-job.json -- bash -c \
    '.venv/Scripts/python.exe scripts/exp005_quad_refine.py \
       --receipt docs/exp005-quad-refine.json --cases 32'
```

The receipt carries the population and draw indices, the declaration (template rule, objective,
translation grid, ladder, sweep cap, epsilon, the two readings), the per-case start and final corner
errors, the per-case ranking, the residual trace and the accepted moves, the wall and commit, and
the SHA-256 of `render_v3.py`, `render_compare.py`, `quad_refine.py`, `refine.py`, the harness and
the EXP-003 builder it reuses. `tests/test_exp005_receipt.py` re-derives every published summary
from the per-case rows and re-checks both readings against the numeric rule.
