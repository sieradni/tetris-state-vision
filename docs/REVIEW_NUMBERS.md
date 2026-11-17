# Review numbers: what the committed bytes actually reproduce

Status: **binding evidence note, 2026-11-17.** Cited by
[DIRECTION_REVIEW.md](DIRECTION_REVIEW.md). This note exists because the previous draft of the
review copied four headline figures from older M22/M48/DIRECTION records instead of re-deriving
them. Two of the four did not survive re-derivation. No training, model forward, threshold fit or
label policy was run to produce this note; it reads committed JSON only.

## 1. The four claims, as stated and as found

| # | claim in the previous draft | what the committed bytes give | status |
|---|---|---|---|
| 1 | learned exact development boards **0/7 non-empty, 2/18 total** | **0/7 non-empty, 2/9 total** (both exact boards are empty) | **CORRECTED**: the denominator was the canonical 18-image set, but the cited artifact records 9 images |
| 2 | **0.480776** F1 on the predicted lattice at `0.0`, on the same cells as the AUC | M22's 0.480776 is the **stencil arm on the 5,600-cell training population** (its local stencil reads the fixed lattice, never the decoded one); the same-cell predicted-lattice read is **0.037152**, and the same-cell learned head is **0.439024** | **CORRECTED**: the draft attached a fixed-lattice stencil arm on a different population to the same-cell AUC |
| 3 | **0.999195** AUC for a fixed read at the true lattice | the value is stored in three committed scopes and is exactly consistent; the same-cell F1 is **0.974763** and re-derives from committed counts; the per-cell scores and labels are **not committed** | **STORED, NOT RECOMPUTABLE** |
| 4 | predicted lattice **2.48 cells** from the true lattice | stored mean **2.479843** over 28 boards; the per-board rows are **not committed** | **STORED, NOT RECOMPUTABLE** |

The verdict does not need the two stored-only figures. It stands on the recomputed same-cell
triple in row 2 and the recomputed exact-board failure in row 1.

## 2. Command run in this pass

```
$ .venv/Scripts/python.exe scripts/review_numbers.py
review-number recomputation (read-only, committed artifacts)
repository: C:\Users\micha\Code\tetris-state-vision

[1] the development exact-board rate
artifact A: docs/evidence/conditional-pixel-interleaved-r1/result.json
  sha256: 2203df1ad32c60d8e5d01fd8a69757f6f8ce3e876883f3607293ed2f5fde40a5
artifact B: docs/evidence/conditional-pixel-interleaved-r1/intervention.json
  sha256: 83d140c5bcef1cc2553cde59619dc65a885a69ef600888981f8c109db5a6a9ba
artifact C: docs/evidence/conditional-pixel-interleaved-r1/scope.json
  sha256: 1fa39a3ed0cffcee819f6a59a7366cce96943f6a6a503ffdff75766c5b535fa9
recomputed training: 28/32 exact; 14/16 non-empty exact
recomputed development: 2/9 exact; 0/7 non-empty exact
committed totals agree: training 28/32, development 2/9, non-empty 0/7
status: RECOMPUTED

[2] the 0.480776 claim and the same-cell predicted-lattice read
artifact: docs/evidence/m22-stencil-r1/scope.json
  sha256: 0c3e726b2e87ddbb6e48fb3ce1b6f33a50eb9be7cd571549be985284a8a12178
stored M22 stencil: F1@0 0.480776, AUC 0.917020
M22 population: split=training, images=36, boards=28, known_cells=5600
M22 per-cell counts or prediction grids committed: False
M22 lattice: the M22 predeclaration reads the fixed lattice, never the decoded one
status: STORED AGGREGATE, NOT RECOMPUTABLE
reason: the committed M22 scope stores the arm's F1/AUC but not its per-cell counts or
        prediction grids; it is the 5,600-cell training population, not the 2,986 matched cells.
M27 learned head at its own lattice, same 2986 cells: TP/FP/FN 207/522/7 -> F1@0 0.439024390244; AUC stored 0.933138123559
M48 target lattice: TP/FP/FN 309/16/0 -> F1@0 0.974763406940; AUC stored 0.999195471915; cells 2986
M48 predicted lattice: TP/FP/FN 6/8/303 -> F1@0 0.037151702786; AUC stored 0.442340542050; cells 2986
status: F1 RECOMPUTED from committed counts; AUC stored, see [3]

[3] the 0.999195 AUC at the true lattice
artifacts:
  docs/evidence/m27-three-factor-r3/scope.json
   sha256: b7bd8ac6bbc5b0b735727e2fe322d967d56574ec1cbd26df9aa60747b019a3d2
  docs/evidence/m48-geometry-read-r2/scope.json
   sha256: a00f34f7ec682b43e9063e8b22341d6328b409ef0733828f4b2965ceee5ce14a
  docs/evidence/m28-pixel-query-deciding-r3/scope.json
   sha256: 40722864f193b70d0ed7d89377b8b40aadfeae29fb15c28fdfa9c9ff64a89b39
stored m27 pixel_matched: 0.999195471915
stored m28-r3 pixel: 0.999195471915
stored m48 target lattice: 0.999195471915
status: STORED, NOT RECOMPUTABLE
reason: no committed file contains the per-cell scores and reference labels of the
        2,986-cell read.  docs/evidence/m3-occupancy-pixel-ceiling-r1/scope.json stores 28x200 pixel_logits but no
        reference labels;  docs/evidence/conditional-pixel-interleaved-r1/result.json has labels for a different model and
        population. The committed scopes therefore support the aggregate, not its re-derivation.

[4] the predicted-lattice displacement
artifact: docs/evidence/m48-lattice-displacement/scope.json
  sha256: 07b146fa9dc4ca81c0eda66bea4dee72d57e1c7227ed1816c3077d2f5057101a
stored mean_magnitude: 2.479843 cells over 28 boards
per-board displacements in the committed scope: no (aggregate fields only)
status: STORED, NOT RECOMPUTABLE
reason: the per-board rows behind the mean are not committed; only the aggregate
        fields and the instrument's source digest are. The predicted-lattice F1
        collapse in [2] is the independently recomputable geometry evidence.

all re-derived values match the committed aggregates; stored-only figures are labelled.
```

The script is stdlib-only, reads no uncommitted file, and exits non-zero if a re-derived value
disagrees with the aggregate it is meant to support. It is the reproduction command for this
note.

## 3. Findings

### 3.1 Development exact boards: 2/9, not 2/18

`result.json` records 41 cases with `split` (`32 training`, `9 development`),
`sample_id`, and per-case `diagnostics.locked`. `intervention.json` records the same 41 cases in
the same order with the raw `target.occupied` grid and `original_prediction.occupancy_logits`.
The script predicts `logits > 0.0` on every known cell, compares it with `target.occupied`,
checks the per-case result against the committed `exact_board` flag and TP/FP/FN counts, and
aggregates by split. It reproduces the committed totals exactly:

- training: **28/32** exact, including **14/16** non-empty;
- development: **2/9** exact, including **0/7** non-empty.

The previous draft's **2/18** is not supported by the cited artifact. The likely cause is
visible in [CORE_GOALS.md](CORE_GOALS.md): the canonical development set is **six ancestries and
18 images**, and an older **9-image row is a saved subset completed by an ordinary replay**
(V-036). The draft took the numerator (2 exact) from the 9-image artifact and the denominator
(18) from the canonical population. That is the V-036 denominator mismatch in a new place.

**Consequence.** The headline failure, **0 of 7 non-empty development boards**, is unchanged. The
total changes from 2/18 to 2/9; both exact boards are empty in either denominator. No verdict
depends on the total. The corrected statement is the artifact's own population, not the
canonical 18-image population. A future 18-image claim needs per-case predictions for that
population, which this run does not have.

### 3.2 0.480776 is not the predicted-lattice, same-cell read

The committed M22 scope stores `arms.stencil.f1_at_zero = 0.480776` on
`population = {split: training, images: 36, boards: 28, known_cells: 5600}`. The M22
predeclaration ([M22_STENCIL_READ.md](M22_STENCIL_READ.md)) is explicit: the stencil divides
"the capture" into fixed boxes and reads "the fixed lattice, never the decoded one". The arm also
produced **0/28 exact boards**. The scope stores the aggregate F1 and AUC, but **not** the
per-cell counts or prediction grids, so the number cannot be re-derived from committed bytes.

The previous draft put this number on "the predicted lattice" and next to the 0.999195 AUC "on
the same 2,986 cells". The attribution is wrong on two counts:

- the arm's local stencil is **fixed-lattice**, by its own predeclaration, and the arm also
  carries the published lattice-sampled read; it is not a same-cell predicted-lattice
  measurement;
- the population is **5,600 training cells over 28 boards**, not the 2,986 matched deciding
  cells.

The same-cell readings are different numbers:

| same 2,986 matched cells | counts TP/FP/FN | F1 at `0.0` | AUC (stored) |
|---|---|---|---|
| learned head at its own predicted lattice (`model_matched_as_is`) | 207 / 522 / 7 | **0.439024** | 0.933138 |
| fixed logistic read at the **predicted** lattice | 6 / 8 / 303 | **0.037152** | 0.442341 |
| fixed logistic read at the **true** lattice | 309 / 16 / 0 | **0.974763** | 0.999195 |

The learned head is better than the fixed read at the predicted lattice, as expected for a head
trained at its own lattice; it is still **0.535739 F1 below** the same read at the true lattice,
and far below the 0.95 gate. The 0.480776 arm is a training-population composition whose local stencil is
fixed-lattice; it is not a same-cell predicted-lattice measurement and cannot be used as the
"best read on the model's occupancy tensor" in this comparison.

**Consequence.** The evidence that the learned tensor carries usable signal at its **predicted**
lattice is weaker than the previous draft implied: 0.439024, not 0.480776, on the same cells. The
geometry argument is stronger, not softer. The one fair trial of A remains warranted, but its
baseline is the 0.439024 same-cell head, not a fixed-lattice 0.480776.

### 3.3 0.999195 AUC: consistent, stored, not recomputable

The value `0.9991954719152604` appears in
`m27-three-factor-r3/scope.json` (`reads.pixel_matched.auc`),
`m28-pixel-query-deciding-r3/scope.json` (`reads.pixel.auc`), and
`m48-geometry-read-r2/scope.json` (`measured.target_lattice.auc`). Those are three committed
scopes, but they are not three independent measurements: M48 explicitly reconstructs M27's
read-out from its committed estimator and accepts it only when it reproduces the committed
logits to `4.98282851424392e-07`; M28 references the same committed read. The agreement is
provenance, not replication.

The AUC cannot be re-derived from committed bytes. The reference labels and per-cell scores for
the 2,986 matched cells are not in any committed file:

- `m3-occupancy-pixel-ceiling-r1/scope.json` stores 28 cases of 200 `pixel_logits` but no
  reference-label grid;
- `conditional-pixel-interleaved-r1/result.json` has per-cell labels for a different model and
  a 41-image population, not for this read;
- the source receipt named by M28 (`runs/m3-occpix-ceiling-r1-r2/result.json`) is git-ignored
  and, in any case, its `cases` carry logits and an occupied count but no label grid.

The adjacent F1 **is** recomputable and is 0.974763 from 309/16/0. The verdict uses that F1, not
the AUC. The AUC is corroborating and is labelled as stored.

### 3.4 2.479843-cell displacement: stored, not recomputable

`m48-lattice-displacement/scope.json` stores aggregate fields (`mean_magnitude`,
`median_magnitude`, `p90_magnitude`, `mean_columns`, `mean_rows`, `std_columns`, `std_rows`) over
28 boards. It does not store the per-board displacements, and `runs/m48-lattice-displacement`
has no `result.json` (only the job and profile receipts). The mean cannot be re-derived from the
committed rows because there are no rows.

The exact value is therefore a stored diagnostic, attributed to the M48 displacement scope, not
re-measured in this pass. The **recomputable** geometry evidence is the same-cell F1 collapse
from 0.974763 at the true lattice to 0.037152 at the predicted lattice. That collapse does not
depend on the 2.48 scalar; the scalar corroborates it.

## 4. Verdict and kill criteria after the correction

The verdict is **unchanged**: pursue learned canonicalization (B) as primary, keep
render-and-compare (C) as the refiner/abstention instrument, run the dense reader (A) exactly
once as a fair baseline, defer test-time adaptation (D), and abandon scalar post-transforms and
hand-designed rules as product mechanisms.

The re-derivation is stronger than the previous draft, not weaker:

1. On the **same 2,986 cells**, the fixed logistic read scores **0.974763** F1 at the true
   lattice and **0.037152** at the predicted lattice. The information is in the pixels where the
   grid is; the sampled geometry is what destroys it. Both F1s re-derive from committed counts.
2. The learned head at its own lattice scores **0.439024** on those cells. Training at its own
   displaced lattice recovers some signal, but leaves a **0.535739** F1 gap to the true-lattice
   read and a much larger gap to the 0.95 gate.
3. The development reader is **0/7 non-empty** exact (2/9 total, both empty). The total
   denominator correction does not change the non-empty failure.

**Candidate ordering.** B remains first because it attacks the factor the same-cell triple
isolates: where the grid is. C remains a refiner because it can verify a state against pixels
once the geometry is approximately right. A remains a single fair trial because the corpus-v3
corpus is new, but its same-cell baseline is now 0.439024, not 0.480776. D remains deferred
because it cannot create the missing geometry signal.

**Kill-criteria audit.** No threshold was moved, and no criterion changes sides because of the
correction:

| candidate | pre-registered kill | effect of the correction |
|---|---|---|
| A dense reader | exact non-empty `< 0.70`, cell F1 `< 0.90`, mean geometry `> 0.25` | baseline is lower (0.439024 same-cell head, 0.037152 fixed read) and the stored displacement is 2.48; the trial is still the first test on corpus v3, and the kill is evaluated on the trial, not on the old baseline. No threshold change. |
| B canonicalization | corner error `> 0.25` after two mechanisms, GT-corner F1 `< 0.90`, exact `< 0.70` | stronger case for B, because the same-cell fixed read collapses when the lattice moves; no measured corner result exists yet, so no kill is decided. |
| C render-and-compare | recovery `< 90%`, ranking AUC `< 0.90`, `> 2 s` | none; no C run was made. |
| D adaptation | exact-rate drop `> 0.02`, consistency gain `< 0.02`, ECE `> 0.02` | none; D is deferred. |

The only apparent "wrong side" is A's geometry kill: the stored 2.48-cell displacement is already
above the 0.25-cell kill. That number belongs to the old committed model, not to A's corpus-v3
trial; the kill is a condition on the trial's measured geometry. The review does not use the old
2.48 to declare A dead before its one fair run.

**What was not softened.** The 0.480776 figure is no longer used to support the verdict; the
same-cell 0.439024 is lower. The 2/18 total is corrected to 2/9, which raises the total exact
fraction but leaves the non-empty failure at 0/7. The AUC and the 2.48 scalar are labelled
stored-only and are not load-bearing. None of these edits changes a candidate ordering or a
numeric kill.

## 5. Limits

- No model was trained or forwarded; no threshold was fitted or moved.
- The AUC 0.999195 and the 2.479843-cell displacement are **stored aggregates**, not
  independently recomputed here. The reasons are in sections 3.3 and 3.4.
- The 166 real captures were not reviewed in this pass, and no real-client accuracy is claimed.
- The 18-image canonical development set is a different population from the 9-image saved row
  this note reproduces; no 18-image exact-board claim is made.
