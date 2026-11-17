# Corner preflight: P1 is 328 affine cases from 3 development clients

Status: **read-only population audit, 2026-11-17.** This is not a model arm and no training run.
It fixes the population and corner coverage EXP-001 is allowed to claim. No weights, corner error,
or model choice were inspected, so it cannot select a model. The EXP-001 card was amended before
its run, not after one.

## Why this preflight exists

The draft direction review described P1 as **328 cases from 3 development + 5 review configs**.
Enumerating the committed sampler shows that is wrong in a way that matters:

- the 328 are **288 development + 40 audit-held-out** cases;
- all 328 come from the **3 development clients** (`heldout_handheld_1bit`,
  `heldout_custom_same`, `heldout_mobile_dark`);
- the 5 review configs are **audit-only**, `admitted=False`, and not held out. They are not
  model-claim cases.

A corner head also cannot be scored on a case whose target corner lies outside the crop. EXP-001
would have spent a training budget on a population that was partly misdescribed and partly
unscoreable. This audit measures both before that budget is spent.

## Command

```bash
.venv/Scripts/python.exe scripts/run_bounded.py \
  --memory-mib 1024 --wall-seconds 1800 --work-items 400 \
  --receipt runs/corner-audit-v3-r2-job.json -- \
  '.venv\Scripts\python.exe' scripts/corner_audit.py \
  --groups 96 --output runs/corner-audit-v3-r2.json
```

The job receipt is `runs/corner-audit-v3-r2-job.json`; the full 328-row report is
`runs/corner-audit-v3-r2.json` (SHA-256
`63711ea1cfb15456490934974afba6fcdaa67c5e81730a49d2f172d90f694c8a`). The committed summary is
[docs/corner-audit-v3.json](corner-audit-v3.json). The audit ran in 29.491 s with a 54,149,120-byte
peak job commit and retained no weights.

## Result

| measurement | value |
|---|---|
| P1 cases | **328** = 288 development + 40 audit-held-out |
| held-out clients | **3** development clients; 110 / 109 / 109 cases |
| audit-split cases skipped (non-held-out clients) | 248 |
| affine lattices | 328 / 328 |
| all four corners in frame | **326 / 328 = 0.993902** |
| cases with any occluder | 109 (mobile cursor only) |
| corner-occluder overlaps | **0**; 0 unmeasured |
| effective cell size | min 10.0, median 12.0, max 18.0 px |
| pixel size of a 0.25-cell error | min 2.5, median 3.0, max 4.5 px |
| minimum corner margin | min -0.083 cell, median 0.417 cell |
| verdict | `corner-population-valid` (the 95% coverage rule passes) |

The two failures are both cropped `heldout_custom_same` development cases:

- `development-30261065-v1-heldout_custom_same`
- `development-30261080-v1-heldout_custom_same`

They share the same client/view geometry. The crop is `[0, 0, 191, 517]` and the bottom-right
corner is at `x = 191.398860`, so that corner is **1.398860 px = 0.083089 cell outside the
image**. The other three corners are inside. This is a crop-edge defect in the corpus, not a
model failure.

The 109 occluder cases are the mobile client's cursor. Its renderer rectangle is fixed at
mid-left (`left + 6.4 cell`, `top + 13.2 cell`, 10 x 14 px); no corner lies inside it. The audit
leaves any other occluder family unmeasured rather than guessing; there were none in P1.

## Decision

1. **EXP-001 is admitted on the 326 fully visible cases.** The 2 cropped cases are reported as
   **coverage failures**, never silently dropped. The coverage rule passes at 99.39%, above the
   95% bar. The corner metric itself is undefined for a target outside the image.
2. **The 2 coverage failures are not free for the exact-state gate.** G1 is evaluated on the full
   P1 non-empty denominator; if either cropped case is non-empty it counts as an exact failure.
   The scored-subset exact rate must therefore be met with enough margin to absorb them. The
   EXP-002 card now says this explicitly.
3. **The synthetic generalization claim is on 3 held-out development clients, not 8.** The 5
   review configs are audit-only and unadmitted. They were never valid model-claim cases; a
   future, broader claim needs new admitted held-out clients, not a redefinition of the existing
   review set.
4. **Do not change the renderer in this pass.** Widening the crop by a pixel or two would remove
   the two failures, but it would change corpus-v3 bytes and the generator source identity, and
   would silently invalidate the frozen run evidence that names this corpus. Record the crop edge
   as a corpus-v4 candidate. Until then, the two cases are coverage failures and the audit's
   coverage number is the honest one.
5. **Do not spend the next milestone on M56.** M55's hand-designed column instrument reached
   **0.329300** mean consensus-vs-target displacement on its 28 training boards, 2/28 over 0.25;
   it is not a held-out result. M56 would be another hand frame fit. It is a reference/fallback
   instrument, not the product path; the learned corner probe is the first test of the actual
   claim.

## Where this leaves the program

- **Corpus v3 is valid.** The committed gate reports `corpus-valid`, 0 defects over 864 cases,
  0 floating cells, ghost 1.000, 7-bag 1.000, 0 alias-label violations. The audit did not find a
  new corpus failure; it found a crop edge and a population description error.
- **The bottleneck is still geometry, not read capacity.** On the same 2,986 matched cells, the
  fixed read at the true lattice reaches **0.974763 F1**, the same read at the predicted lattice
  falls to **0.037152**, and the learned head at its own lattice is **0.439024**. The learned
  reader has **0/7 non-empty development boards** exactly right. The pixels contain the answer
  where the grid is; the model does not find the grid.
- **The direction remains B primary.** EXP-001 tests the premise B depends on: can a learned
  network find the well on a client it has never seen? A pass starts EXP-002 (reader at
  ground-truth corners); a kill after a second mechanism retires B. A's one fair trial, C's
  refiner role, and D's deferral are unchanged in [DIRECTION_REVIEW.md](DIRECTION_REVIEW.md).
- **The real-domain gate is still unmeasurable.** There is no labelled real population and no
  annotation is permitted. The honest release object remains a coverage-scoped reader with a
  synthetic held-out guarantee and a real plausibility record.

## Next steps, in order

1. **Implement EXP-001's corner probe** on the 326-case scored population: four corner targets
   from the generator, a quad output on the existing stem, photometric and warp-back cycle terms,
   no hand-written corner rule. Keep the 2 coverage failures in the report.
2. **Run EXP-001 with two seeds** at the card's cost (`<= 6 GiB` peak, `<= 2 h`, `<= 0.6 GiB`
   retained). Report mean and 95th-percentile corner error in cells, per client, with the
   coverage failures listed separately.
3. **Apply the card's kill:** mean corner error `> 0.25` cell after direct regression and
   render-and-compare refinement retires B; the 0.10-0.25 band buys exactly one more mechanism,
   not a pass. Do not tune a hand threshold to rescue a failed corner head.
4. **If EXP-001 passes, run EXP-002** on the same population. If EXP-002 passes, the stack is
   ready for the full reader; if it fails, the reader is the problem, not the canonicalizer, and
   EXP-003 becomes the next diagnostic. If both fail, ship the coverage product and stop claiming
   the 95% real gate.
5. **For a later corpus version, add held-out clients and fix the crop edge.** A wider crop should
   preserve the lattice's projected extent plus a margin; a stronger generalization claim needs
   new admitted held-out clients. Neither is a post-hoc change to P1. M55's `0.329300` / 2-of-28
   result is a reference instrument on 28 training boards, not a held-out geometry result.

## Limits

- The audit checks frame bounds and the known cursor rectangle. It does not measure whether a
  corner is salient under blur, low contrast, scanlines, or occlusion by an unmodelled overlay.
  EXP-001 is the test of that; a frame-valid corner is not yet a learnable corner.
- The audit does not measure whether the two cropped cases are non-empty. They are coverage
  failures either way, and the exact gate must not swap denominators to hide them.
- The population is 3 held-out development clients. That is the available held-out set; it is
  enough for a first learned-geometry probe, not for a broad 8-client claim.
- No human cell annotation, no real labels, and no real-domain accuracy claim were used or
  produced.

## Reproduction checks

```bash
.venv/Scripts/python.exe -m unittest tests.test_corner_audit tests.test_workflow_contract -v
```

The small test asserts the 10x20 corner convention, the 3-development-client population, the
absence of review clients, and the coverage/occluder invariants. The full 328-case run is the
bounded command above, not part of the unit test.
