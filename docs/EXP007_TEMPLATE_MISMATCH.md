# EXP-007 - matched-appearance family search on the aliased client

Status: **`compensation-stalls`, 2026-11-18.** Receipt
[exp007-template-mismatch.json](exp007-template-mismatch.json), card
[EXPERIMENT_CARDS.md](EXPERIMENT_CARDS.md#exp-007---matched-appearance-family-search-on-the-aliased-client),
instrument `src/tetris_vision/appearance_match.py`, harness `scripts/exp007_template_mismatch.py`,
contracts `tests/test_appearance_match.py` and `tests/test_exp007_receipt.py`.

## The question

EXP-006 solved `heldout_mobile_dark` to `0.011` cells, reached `8/10` on `heldout_custom_same`, and
failed every one of the twelve `heldout_handheld_1bit` cases, which ended `0.9`-`3.5` cells out. Its
post-hoc diagnostic measured that client's residual at the **correct** geometry at `0.020441`,
`14.5x` the mobile client's `0.001412`, and a `0.1`-cell step was worth `0.78` of that floor there
against `8.9` on mobile. The explanation EXP-006 named, and this card pre-registers before any
measurement, is that the floor is the *independently drawn template*: a 1-bit client's rendering
pattern is drawn per seed, so an independently re-rendered template need not match the capture
element for element, while the mobile client's smooth shading is nearly draw-independent.

The card's two pre-registered predictors were stated before the run, and neither was met.

## What the instrument does

EXP-006's instrument is unchanged - the same five-parameter family (centre, rotation, pixels per
cell in `u` and in `v`), the same nine declared seeds, the same `16 -> 8 -> 4 -> 1` pyramid with its
declared per-level rates, the same `+/-4`-cell / `+/-20`-degree / factor-two box, the same
EXP-003 re-render seed, oracle state and 32-case draw. What changes is how the two rasters are
compared, and it changes **without reading the truth**:

1. **Softening.** One separable Gaussian pass on both the sampled capture and the template,
   `sigma = 1.0` canonical pixel = `1/8` cell, in canonical-pixel units at every level (`sigma /
   decimation` samples). A cell edge is eight canonical pixels, so the pass attenuates the client's
   own pixel-scale rendering pattern and leaves the edge standing; a test asserts both.
2. **Photometric fit.** At every step the sampled hypothesis is mapped onto the template by a
   per-channel affine fit (`a*x + b`, gain clamped to `[0.5, 2.0]`, bias free) by least squares over
   the board interior, and the loss is the mean absolute difference of the fitted sample. This
   absorbs tone and contrast, and nothing about geometry; a test asserts a pure gain/bias mismatch
   is fitted away and that the clamp keeps the loss from collapsing to a constant.

The sigma and the gain clamp are declared once for every case and every client. The template fixed
for a whole search, so its softening is computed once per pyramid level - identical arithmetic, and
the preflight recorded before the scored run says so. The geometry-blind control is the same
compensated search against a constant raster at the template's mean colour.

## Result

| Client | Cases | Mean corner error | p95 | Cases inside `0.25` | Matched floor at truth | EXP-006 mean |
|---|---|---|---|---|---|---|
| `heldout_mobile_dark` | 10 | 0.020 | 0.075 | **10/10** | `0.000854` | 0.011 |
| `heldout_custom_same` | 10 | 0.073 | 0.234 | 9/10 | `0.009925` | 0.242 |
| `heldout_handheld_1bit` | 12 | **1.974** | 4.363 | **0/12** | `0.009156` | 1.750 |
| **pooled** | **32** | **0.769** | **3.688** | **19/32** | `0.006802` | **0.735** |

- **The card does not pass: `compensation-stalls`.** Mean `0.769` cells against the `0.25` fail bar,
  p95 `3.688` against `0.40`, `19/32` cases inside `0.25` against the required `29` (`18/32` inside
  `0.10`), and `28/32` cases improving on the declared `2.508`/`2.551` start. Max is `5.921`. The
  geometry-blind control is clean (`0/32` inside `0.25`, `5.326` cells mean), the truth is in the
  family `32/32`, and no case finished on a declared box wall (`0` centre, `0` rotation, `0` scale).
- **P1 is not met: the compensated floor is still `10.7x` the resolving client's.** The compensation
  does remove a real part of the floor - `0.020441` -> `0.009156` on the 1-bit client (`-55%`),
  `0.027376` -> `0.009925` on the custom-skin client (`-64%`) and `0.001412` -> `0.000854` on
  mobile (`-40%`), so the pooled floor falls `0.016662` -> `0.006802`. But the *ratio* the card
  pre-registered is `10.72`, against a target of `<= 4.8`, because the resolving client's floor
  falls as well. The independently drawn template is **part** of the 1-bit floor, not the part that
  makes it large.
- **P2 is not met: the 1-bit search does not move.** `0/12` cases inside `0.25` (predicted `>= 8`),
  mean `1.974` against EXP-006's `1.750` - slightly *worse*, with finals `0.708`-`3.521`. Removing
  half of the floor left the search exactly where it was.
- **The compensated objective actually separates the truth from the start better than the plain one
  and still fails the client.** Matched truth/start contrast is `0.096` against the plain
  objective's `0.191` on the same cases - twice the relative separation - and the 1-bit search still
  misses by `2` cells. The failure is not the objective's global separation; it is the local
  landscape the descent traverses.
- **Where compensation did help: the custom-skin client.** `0.242` -> `0.073` mean (`3.3x` better),
  p95 `1.037` -> `0.234`, `8/10` -> `9/10` inside the bar, with a `-64%` floor. That is the client
  whose mismatch is photometric (gain/bias and mild aliasing) rather than pixel-discrete, which is
  what the declared compensation targets.
- **Mobile stayed solved, slightly less exactly:** `0.011` -> `0.020` mean, still `10/10` inside
  `0.25`, p95 `0.075`. Case-wise against EXP-006, `17/32` cases improve and `15` do not.
- **Cost is reported separately and it binds.** `1,140` warps per case every time, latency `6.968` s
  mean (`6.066` median, `11.175` p95, `13.804` max) against the `5.0` s bar, job `561.1` s wall and
  `465,670,144` B peak commit (`444` MiB against the `1.5` GiB ceiling). `cost_bound: false`
  because the accuracy band is missed as well; the latency excess is a `2.8x` per-step cost over
  EXP-006's comparison and is a fact about this instrument, not a bar to move.

## What this means

1. **The template mismatch is not the explanation of the 1-bit search failure, and the campaign can
   say so with a measured instrument rather than a named intention.** The card's own predictors were
   designed to be refutable: the floor was predicted to fall to within a third of the resolving
   client's and the search to move eight of twelve cases. The floor fell by half in absolute terms
   and the ratio stayed at `10.7x`; the search did not move. `compensation-stalls` with both
   predictors unmet is the complete negative result, not a failed attempt to reach a number.
2. **The floor is not the barrier.** With the floor halved and the truth/start contrast doubled, the
   1-bit descent still lands `0.7`-`3.5` cells out, and its answer scores `3.2x` the truth's own
   matched residual (EXP-006: `2.5x`). Together with EXP-006's diagnostic - which measured a clear,
   monotone residual response to a `0.1`-cell step on that client - the surviving explanation is the
   *roughness* of the objective between basins: 1-bit quantisation makes pixel membership flip
   discretely, so the residual a descent sees is not a smooth function of the five parameters at the
   scale of the steps it takes, whatever its value at the truth.
3. **Two mechanisms have now failed on this client and one has been excluded.** EXP-005's corner
   walk failed everywhere; EXP-006's family search failed only here; EXP-007 removed the
   independently drawn template as the cause. Registration stays unsolved, EXP-002 stays unstarted,
   and no learned renderer is commissioned.
4. **The compensation is still worth keeping as a component.** It cut the custom-skin client's error
   `3.3x` and its floor `64%` without touching the other clients' correctness, at `2.8x` the
   comparison cost. That is a measured, per-client improvement in the read of an appearance-mismatched
   client - not a registration claim.
5. **The next declared question is now the objective's roughness, and it must be measured before it
   is attacked.** The cheap decisive instrument is a roughness/barrier reading on the same draw: the
   residual's response to sub-cell steps *within* a basin versus across a cell boundary, and whether
   a declared blur-continuation (optimising on a progressively sharper loss rather than one fixed
   sigma) crosses the boundary that a fixed sigma does not. That is named here and not started.

## Reproduction

```
$ .venv/Scripts/python.exe scripts/run_bounded.py --memory-mib 1536 --wall-seconds 1500 \
    --work-items 32 --receipt runs/exp007-r1-job.json -- bash -c \
    '.venv/Scripts/python.exe scripts/exp007_template_mismatch.py \
       --receipt docs/exp007-template-mismatch.json --cases 32'
```

The receipt carries the population and draw indices, the declaration (family, objective, sigma, gain
clamp, template rule, seeds, sieve, levels, box, bars, control and both predictors), the per-case
start/final/control corner errors, the plain and matched residuals at the truth and at the start and
at the answer, the fitted gain and bias, the per-case parameters, seed winner, sieve ranking and box
bindings, the wall and commit bound, and the SHA-256 of `render_v3.py`, `render_compare.py`,
`family_search.py`, `appearance_match.py`, `refine.py`, the harness and the EXP-003 builder it
reuses. `tests/test_exp007_receipt.py` re-derives every published summary from the per-case rows,
re-decides the reading from the declared bars, re-decides both predictors from their own declared
numbers, re-checks the control, and asserts that the declared schedule is exactly EXP-006's so the
two experiments stay comparable.
