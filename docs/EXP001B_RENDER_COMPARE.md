# EXP-001b: canonical-frame residual refinement fails the bar, and the mechanism is not inert

Status: **FAIL (`refine-fails`), 2026-11-17.** Candidate B's second mechanism, pre-registered in
[EXPERIMENT_CARDS.md](EXPERIMENT_CARDS.md) before any run. Two seeds, 4,096 updates each, batch 1,
AdamW(`lr=1e-3`, `weight_decay=.01`), trained from scratch on the 288 synthetic training cases from
12 training clients, scored on the **326** P1 cases whose four corners are inside the capture. The
**2** cropped `heldout_custom_same` cases are reported coverage failures, not exclusions. Per-case
targets and per-iteration corners are in the committed receipt
[exp001b-render-compare.json](exp001b-render-compare.json); every figure below re-derives from it
with `tests/test_exp001b_receipt.py`.

## The mechanism

Mechanism 1 (EXP-001) regressed the quad from a single pooled board token and missed by
`2.672`/`3.392` cells mean. Mechanism 2 asks for the same corners differently: the coarse quad is
turned into a cell frame, the capture is warped by that frame onto a fixed canonical raster (the
10x20 board plus a `6`-cell margin at `8` pixels per cell, `176x256`), a second copy of the pilot
stem reads the raster, and a **zero-initialized** head predicts four corner positions **in cell
units of the current frame**. The correction is composed as a homography and re-warped, four times.
The head's output is therefore a correction relative to the current estimate, not an absolute
location: the image-space prior that mechanism 1 converged to cannot be the solution, and the warp
has already removed client scale and aspect. Code: `src/tetris_vision/refine.py`; geometry contracts
in `tests/test_refine_geometry.py` (the warp samples the coordinate it claims, a 4-point homography
maps its corners exactly, the residual lands on the corner it describes, the reach is bounded per
axis, and a zero residual reproduces the coarse quad to `<1e-6` normalized).

## Result

The pre-registered bar is mean `<= 0.25` cell and p95 `<= 0.40` cell on **both** seeds. Both seeds
miss it by an order of magnitude, and both read `refine-fails`.

| seed | coarse (iteration 0) | best iteration | reported final (iteration 4) | reading |
|---|---:|---:|---:|---|
| 20261026 | `2.099342` / `5.829087` | `1.986690` / `6.063636` (it. 2) | **`2.055838` / `6.348762`** | `refine-fails` |
| 20261027 | `2.888847` / `7.487978` | `2.591082` / `6.986611` (it. 3) | **`2.609540` / `7.430264`** | `refine-fails` |
| pooled (652 cases, 2,608 corner values) | `2.494094` / `6.755718` | `2.300585` / `6.528734` (it. 3) | **`2.332689` / `6.685279`** | - |
| bar | `<= 0.25` | - | `<= 0.40` (p95) | - |

The full iteration curve, pooled over both seeds (mean / p95 in effective cells):

| iteration | 0 (coarse) | 1 | 2 | 3 | 4 |
|---|---:|---:|---:|---:|---:|
| mean | `2.494094` | `2.353013` | `2.301454` | `2.300585` | `2.332689` |
| p95 | `6.755718` | `6.508064` | `6.568628` | `6.528734` | `6.685279` |

Per held-out client at the reported final iteration (cases in parentheses):

| client | seed 20261026 | seed 20261027 |
|---|---:|---:|
| `heldout_custom_same` (107) | `0.5172` / `0.9747` | `0.9156` / `1.9609` |
| `heldout_handheld_1bit` (110) | **`4.3303` / `6.5508`** | **`5.3479` / `8.4102`** |
| `heldout_mobile_dark` (109) | `1.2709` / `5.3390` | `1.5088` / `4.9775` |

The audit-held-out split (40 cases) does not rescue it: seed 1 `1.3299`, seed 2 `2.4664` mean.
No subset meets the bar.

## What this establishes

- **The mechanism is not inert, and that is measured rather than assumed.** Pooled mean falls
  `2.494094` -> `2.332689` (best iteration `2.300585`), and on training samples the refiner halves
  the corner error inside 4,096 updates (for example step 3,328 on seed 2: `1.076` -> `0.524`
  cells). So the canonical-frame read does compute a useful correction on the data it was trained
  on.
- **It does not transfer to a client it has never seen, and that is the failure.** Two of the three
  held-out clients improve and one dominates the pooled figure: the 1-bit handheld sits at
  `4.33`/`5.35` cells mean, i.e. more than twice the pooled mean on its own. The canonical crop
  normalizes *geometry*; it does not make an unseen skin's well border readable with an unbiased
  offset.
- **The declared step count is not contractive.** Both seeds leave their minimum before the fourth
  iteration (seed 1's minimum is iteration 2, seed 2's is iteration 3, and seed 1's p95 rises at
  every single step). Four steps were declared in advance and four were reported; the mechanism
  over-corrects rather than converging.
- **Both of B's mechanisms fail the same numeric bar.** Direct quad regression `2.672`/`3.392`
  (mean, EXP-001) and canonical-frame refinement `2.056`/`2.610` both sit two orders of magnitude
  above `0.25`. Under DIRECTION section 5 that is the two-independent-mechanism condition, so
  **Candidate B's learned-canonicalization direction is retired**, EXP-002 stays unstarted, and the
  program falls to its declared next instruments (EXP-003) and the coverage product.

## What this does not establish

- It does not measure occupancy, type, the reader, or any real capture. No cell head was trained and
  no P2 image was scored.
- It does not establish that *no* learned canonicalizer can work. It establishes that this
  mechanism, with this budget, supervision and client population, does not: the cause is a
  measured read-transfer failure on `4,096`-update CPU training over 12 training clients, not a
  proof about the function class.
- It does not retire the deterministic raster instrument. M55's block-consensus geometry reaches
  `0.329` cells mean on 28 training boards - a different population and statistic - so the
  *information* is present in the pixels; what fails is the learned read.
- The cross-experiment comparison below is post-hoc and no claim rests on it.

## Mechanism 1 against mechanism 2 (post-hoc, same cases and scale)

Both receipts score the identical 326 case ids, targets and effective-cell scales, which
`tests/test_exp001b_receipt.py` asserts case by case. Mechanism 2's coarse stage is not mechanism 1
(it is trained under the composite five-term objective), so this is an arm comparison on the same
population, not a controlled lever.

| | mean (cells) | p95 (cells) |
|---|---:|---:|
| mechanism 1, seed 20261026 | `2.672281` | `6.573999` |
| mechanism 2, seed 20261026 | `2.055838` | `6.348762` |
| mechanism 1, seed 20261027 | `3.391933` | `7.573947` |
| mechanism 2, seed 20261027 | `2.609540` | `7.430264` |

## Reference points, not like-for-like

These describe the registration problem; none is a corner-error measurement on P1.

| reference | value | what it measures | why it is not a corner comparison |
|---|---:|---|---|
| fixed read, true lattice | **0.974763 F1** | occupancy F1 at a fixed `0.0` on 2,986 cells / 28 boards | classification, not corner distance |
| fixed read, predicted lattice | **0.037152 F1** | same cells and read, predicted lattice | same metric, different localization |
| M55 hand geometry | **0.329300 cells** mean; 2/28 boards over `0.25` | consensus-vs-target displacement, 28 training boards | different population, statistic and method |

## Reproduction

- Probe: `scripts/exp001b_render_compare.py` SHA-256
  `a5309d538cdc7d1c9c8adf3946c5e10870c11d4569c8e240d39142952072bbfc`; mechanism
  `src/tetris_vision/refine.py` SHA-256
  `592bf463463a6af9186c00f03b4e06c4e75cbfac9a63ddc48df2083a9cd9f36f`; supervisor SHA-256
  `f5478185d8c5340cfd9efc670a2c78e39c10d66c1173a873935c2d0c02ee3642`; job ceiling
  `1,610,612,736 B` per seed. Corpus identity at run time: `play.py`
  `8dee56c906b857da15f1333f04a307c09fcc489d5ebc92142c62dae5e83ef29a`, `clients.py`
  `9600bda00c1fc5a1fc414163bfe4fa22f2603a5dcff9f20b9f5021fb29f3d387`, `render_v3.py`
  `8a2607b6d3a0ae009c8bf65ded5d7c6b01634641d67f5e5a226406fbd5226d33`, `m2_stream_v3.py`
  `d2aa12f73862fe5af1b1c20116b2de06aaa24895475bbf1ef8368e23027bda55`.
- Seed 1: `runs/exp001b-refine-s1/result.json`, job receipt `runs/exp001b-refine-s1-job.json`,
  `2,908.365` s, peak job commit `1,357,107,200 B`, final weights
  `0e41113cb357e9de...`.
- Seed 2: `runs/exp001b-refine-s2/result.json`, job receipt `runs/exp001b-refine-s2-job.json`,
  `1,736.865` s, peak job commit `1,393,983,488 B`, final weights `566666f6c9692ac6...`.
- Aggregate: `scripts/exp001b_aggregate.py` SHA-256
  `6e77db3099a04e5302f3cdd7fde5404353f0e4eddf50a125ff3019ba6432b111`, which re-derives every
  per-iteration summary and both seeds' readings from the case rows before writing the receipt.
- Retained: `8,336,593 B` (seed 1) and `8,337,052 B` (seed 2), `16,673,645 B` together, including
  the two weight snapshots per seed, against the card's `0.3 GiB` budget. No optimizer state.
- Tests: `tests/test_exp001b_receipt.py` (receipt arithmetic, population identity with EXP-001, the
  reading rule), `tests/test_refine_geometry.py` (mechanism contracts), `tests/test_exp001_probe.py`.

**Verdict:** `refine-fails` on both seeds; `exp002_unblocked=false`; `candidate_b_retired=true`.
