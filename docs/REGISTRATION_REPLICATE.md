# The published registration numbers are no longer single draws

Status: **derived read-only from committed receipts. It changes no verdict, no threshold and no
arm, and it adds no training.** It completes [PLAN.md](PLAN.md) partial goal `0b`: a replicate
block, three independent draws with intervals, so no published registration number is a single
draw again.

Every figure below is read from
`docs/evidence/registration-replicate-r1/result.json` and is re-derived from the committed
per-case bytes by `tests/test_registration_replicate.py`. A hand edit to this table fails the
suite. The evidence run is `runs/registration-replicate-r5-job.json` (`passed`, `git_dirty:
false`, head `bbc2575`, `0.702` s, `43,769,856` B peak). Earlier passes are preserved unedited:
`r1` lacked client composition, `r2` digested raw line endings, and `r3`/`r4` were refused before
measuring - a forward-slash child path and a dirty tree, both by the runner's own guards.

## What the block measures

The two committed corner-error numbers are means over one fixed scored population:

| number | artifact | figure |
|---|---|---|
| EXP-001, learned corner probe | `docs/exp001-corner-probe.json` | `aggregate.corner_mean` |
| EXP-001b, residual refinement, final iteration | `docs/exp001b-render-compare.json` | `aggregate.4.corner_mean` |

Both cover the same `326` scored P1 cases (`2,608` corners, seeds `20261026` and `20261027`). The
block recomputes each per-case error from the committed predicted and target corners, then:

- **reproduces** the published figure from those bytes and refuses to report if it cannot. The
  stored corners are rounded to eight decimals in pixels, so the recomputation lands within
  `1e-8` cells rather than exactly on the seed receipt's value; the declared tolerance is `1e-6`
  cells and the observed differences are `5.7e-10` and `9.5e-9`.
- **draws** three independent samples of `32` cases without replacement, seeded
  `20261026 + 104729 * index` - the same draw seed, stride and size `scripts/registration_ceiling.py`
  already declares - and reports each draw's per-client composition.
- **intervals** each mean with a seeded `2,000`-resample case bootstrap, `2.5`-`97.5` percentiles,
  on the draw, on the full population, and on the `96` pooled drawn cases.

## The figures

| number | published | full population | draw 0 | draw 1 | draw 2 |
|---|---|---|---|---|---|
| EXP-001 | 3.032107 | 3.032107 [2.763174, 3.296224] | 3.631908 [2.807124, 4.460819] | 2.551889 [1.715777, 3.390427] | 2.649108 [1.886152, 3.491884] |
| EXP-001b | 2.332689 | 2.332689 [2.111228, 2.557458] | 2.774630 [2.063007, 3.496645] | 2.103553 [1.424015, 2.812899] | 2.120921 [1.476519, 2.808458] |

| number | pooled `96` drawn cases |
|---|---|
| EXP-001 | 2.944301 [2.495582, 3.444788] |
| EXP-001b | 2.333035 [1.946765, 2.753516] |

| draw | clients (`heldout_custom_same`, `heldout_handheld_1bit`, `heldout_mobile_dark`) | largest share |
|---|---|---|
| 0 | 7, 15, 10 | 0.469 |
| 1 | 14, 9, 9 | 0.438 |
| 2 | 14, 8, 10 | 0.438 |

## What it says

1. **The number is draw-sensitive; the verdict is not.** A `32`-case decision moves EXP-001's
   published `3.032` by up to `0.60` cells - `2.4` times the `0.25`-cell usability bar - and
   EXP-001b's `2.333` by up to `0.44`. Yet the full-population interval `[2.763174, 3.296224]`
   lies entirely above the bar, and every draw's lower bound does too (smallest `1.424`, EXP-001b
   draw 1). No draw
   could have declared a pass, so the failing reading survives the replicate; what does not
   survive is the number as a point claim on a `32`-case population.
2. **The draw that overshot is the client-skewed one.** Draw 0 took `15` of its `32` cases from
   `heldout_handheld_1bit`, the client whose seed means are the largest (`5.27` and `6.70` cells),
   and produced the highest mean in both blocks; draws 1 and 2 took `8`-`9` from that client and
   landed `0.98`-`1.08` cells lower on EXP-001 and `0.65`-`0.67` on EXP-001b. This is the mechanism
   decision-audit row `14` names ("`12` of
   the `32` are one client"), now measured rather than asserted.
3. **The pooled estimate is close to the census.** The `96` drawn cases reproduce each published
   mean within `0.09` cells (EXP-001) and `0.0003` (EXP-001b), as independent draws should; the
   block shows no systematic bias, only sampling width.

## What it does not change

- The published figures stay as published. Nothing here re-scores a case, retrains a model or
  moves a threshold.
- The ceiling's own three draws (`docs/PLAN.md` section 3) are unchanged; this block covers the
  numbers the ceiling was never applied to.
- The M-series' deciding population (`32` of `301` cases, `draw_indices`) is **not** resampled
  here. Those are occupancy deltas, not corner-error means, and their replicate/power treatment is
  the one `docs/M3_MINIMUM_DETECTABLE_EFFECT.md` already carries. Row `14` therefore stays open
  for those numbers and is annotated as partially answered.

## How to re-derive it

```
.venv/Scripts/python.exe scripts/run_bounded.py --memory-mib 1024 --wall-seconds 300 \
  --work-items 2 --threads 1 --receipt runs/registration-replicate-r5-job.json -- \
  ".venv\Scripts\python.exe" scripts/registration_replicate.py \
  --output docs/evidence/registration-replicate-r1/result.json
```

The instrument reads two committed JSON files, imports no generator and no model, and finishes in
`0.24` s of child time (`0.702` s supervised). `tests/test_registration_replicate.py` recomputes
the whole artifact on every suite run, so moving a source or editing a figure without re-issuing
the evidence fails by name.
