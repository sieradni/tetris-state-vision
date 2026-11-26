# The arithmetic of exactness, and what it does to the gate targets

Status: **binding on how a per-cell read is reported from 2026-11-21.** This note exists because
the programme's deciding metric (`exact complete state`, CORE_GOALS goal 6) is a **per-board tail
event** and the programme's working metric has been a **per-cell average**. The two are related by
an exponent, and the exponent is large enough to make several published targets unreachable by
construction. Every figure below is recomputed from a committed receipt by the command named
beside it.

## 1. The relation

A board is exact when **every** labelled cell is right. For a per-cell error rate `e` and `n`
labelled cells per board, and treating cells as independent (the optimistic case - the design effect
of `1.19`-`2.87` on per-cell error, [M3_WIDENED_DECIDING_POPULATION](M3_WIDENED_DECIDING_POPULATION.md),
makes the real rate worse):

```
P(board exact) = (1 - e) ** n
```

On the reader population `n = 200` and `e = (false_positive + false_negative) / known_cells`.
Inverting, the per-cell error a target needs:

| target | boards exact | per-cell error needed | F1 ballpark |
|---|---|---|---|
| the release gate (CORE_GOALS goal 6) | `95%` | `0.026%` | `~0.9993` |
| MODEL_DESIGN S2 exactness | `20/28` (`71%`) | `0.17%` | `~0.991` |
| MODEL_DESIGN S2 F1 floor | - | `1.9%` | `0.95` -> `~2%` boards, i.e. `0.6/28` |

**MODEL_DESIGN section 6's S2 row is internally inconsistent**: "F1 `>= 0.95` and `>= 20/28`
exact" are `1.5` orders of magnitude apart in per-cell error. The pair implies `F1 ~ 0.995`; the
stated F1 is a soft floor that cannot coexist with the stated exactness. The row is corrected in
that document to state the implied `0.995`, and S3's "+3 exact boards" is retargeted because a
`+3`-board gain is not what a validity prior is for at these error rates.

## 2. What the record's own numbers do under this relation

| read | source | per-cell error | predicted exact boards | observed |
|---|---|---|---|---|
| fixed read at the true lattice (`0.974763` F1, 16 FP, 0 FN of 2,986) | `docs/evidence/m48-geometry-read-r2/scope.json` | `0.54%` | `0.34` per board (`34%`) | n/a (not a board population) |
| v4 reader, own lattice | `runs/exp029-read.json` | `13.87%` | `9e-13` | `0/15` |
| v4 reader, granted lattice | `runs/exp029-read.json` | `4.27%` | `1.6e-4` | `0/15` |
| v4 reader, mix, own lattice | `runs/exp029-read.json` | `5.22%` | `2.1e-5` | `0/36` |

Reproduce: `.venv/Scripts/python.exe -c "import json;d=json.load(open('runs/exp029-read.json'));print(d['arithmetic'])"`.

Three consequences that bind future reporting:

1. **`0/15` exact is not a separate finding.** At a `14%` per-cell error it is arithmetic; reporting
   it as evidence about the reader's structure is a category error. Reports state `e` beside the
   exact count.
2. **No threshold, level, abstention floor or post-transform can move exactness** while `e` is
   above a few tenths of a per cent. [M24](M24_EXACTNESS_BARRIER.md) already showed the general
   form: searching every reachable level left `0/28` boards exact and the best board with one wrong
   cell, because the barrier is *ordering*, not a level. EXP-029's `0/15` at a `4.27%` error is the
   same statement one population later.
3. **The coverage/abstention fallback is not available at these error rates.** Abstention rescues
   concentrated error - a few undetermined regions - not diffuse error. EXP-022's committed coverage
   curve is the measurement: exactness `0.0` at every declared floor down to `0.0667` coverage. A
   coverage product needs an `e` small enough that a clean subset exists; at `14%` there is none.
   [DIRECTION](DIRECTION.md) section 0.6 treats coverage as the honest fallback; it is a fallback
   only after the cell read improves, which is the same condition as the gate.

## 3. What this forces

The gate cannot be reached by making a per-cell classifier better in isolation. Two routes remain,
and they are not exclusive:

- **Constraint the output.** A board is not 200 independent bits: every column is a contiguous run
  from the floor, pieces are fixed tetrominoes, queues are 7-bag. A decoder that commits to a
  *state* under those constraints converts a per-cell error into a per-board one without requiring
  `0.03%` per-cell accuracy. MODEL_DESIGN's learned validity prior (S3) is the admitted form of
  this; the closed post-transform family (M15, M24) is not, because a post-transform of an existing
  logit tensor cannot add the constraint's information.
- **Re-scope the output.** Column heights, or a coarse state, are determined far more robustly by
  the image than per-cell occupancy, and a solver adapter may need exactly that. This is a goal
  change for the owner, not a mechanism, and it is recorded in [PLAN](PLAN.md) as the honest middle
  rather than discovered late.

Neither route is admitted until the canonicalizer stage is measured: EXP-029 shows that `0.242` of
the held-out F1 is registration, so a structured decoder built at the predicted lattice would be
scoring a `0.657`-ceiling read. Order: lattice, then structure.

## 4. The relation is measured, and the constant is only half the price (2026-11-25)

Section 1's `(1-e)^n` was an assumption until EXP-049 measured it. On the `15` held-out boards, a
declared Gaussian-margin reader whose per-cell error is exactly `e`, decoded at its own crossing,
reproduces the product at **every** grid point to within `0.001` (`0.337778` measured against
`0.338603` predicted at `e = 0.0054`), and the `95%` crossing lands at `0.000244949` - the analytic
`0.026%` to two significant figures. The relation stands.

What does not stand is the constant as a *target*. The corpus's own support invariant (every occupied
component touches the floor), applied as a maximum-likelihood decoder over the same margins, moves the
crossing to `0.000870657` (clustered interval `[0.000721040, 0.001087281]`), a `3.55x` relaxation
reproduced as `3.81x` on an overconfident margin arm. So the release gate needs `<= 0.087%` per-cell
error with the strongest structure the corpus guarantees, not `0.026%`; and the best per-cell read
anyone has measured is `0.54%` (M48 at the true lattice), `6.2x` above that. Section 3's "constrain the
output" route is therefore real but small in this currency: structure multiplies exact boards (`2.2x`
at `0.54%`, `211x` at `4.27%`) while moving the *requirement* by only `3.55x`, because the gate lives
where one wrong cell kills a board and the floor rule cannot see a wrong cell that does not float.

A card that quotes `0.026%` as its target is quoting the no-structure law; the price with a decoder is
the curve in `docs/EXP049_EXACTNESS_PRICE.md`, and it must be re-measured for any stronger constraint
before that constraint is trusted.

## 5. The arithmetic is now checked against real readers (2026-11-25)

Section 1's product was a prediction about synthetic margins. EXP-052 read six committed checkpoints
blind on the `15` held-out boards and compared: the standing reader's `0.063` per-cell error at the
stage lattice yields `(1-0.063)^200 = 2.2e-6` per board, and it produces `0` of `15` exact boards; the
`240`/`1,024` checkpoint at `0.117667` yields `1.4e-11` and also produces `0`. Every checkpoint, at
every lattice, is `0` of `15`. The law is not merely consistent with the readers, it is why the gate
is where it is: at a real reader's error rate, exactness is arithmetically zero long before it is
statistically measurable.

The requirement that follows is `0.000871` per-cell error with the corpus's own support invariant
(EXP-049, section 4), and the audits' contribution is the *shape* of the distance: the incumbent's
errors are `91.3%` clustered and `100%` invisible to the floor rule (EXP-052), so the arithmetic of
"constrain the output" is only as good as the constraint's coverage of the error, not its strength.
Section 3's table should therefore be read as a statement about the *no-structure* reader; a table
entry for a real reader has to name its decoder and its lattice as well.


## 6. The `0.54%` ceiling is a layer-separation artefact, and the `6.2x` sentence is withdrawn (2026-11-26)

Section 4 said "the best per-cell read anyone has measured is `0.54%` (M48 at the true lattice),
`6.2x` above" the `0.000871` requirement, and section 5 built the gate's distance on it. That
sentence is now measured to be about the wrong quantity. All `16` of M48's false positives are
**active-piece cells** drawn over empty locked cells; the read has no layer model, so it calls the
active piece's ink locked occupancy. With the active footprint accounted for, the same read has
**`0` errors on the `2,986` scored cells** and `28/28` scored boards exact (`runs/m48-fp-layers-r8.json`,
receipt `runs/m48-fp-layers-r8-job.json` at clean head `7bfcd1c`, `scripts/m48_fp_layers.py`; `35` active and `28` ghost cells
are in the scored population, the read misreads `16` of the `35` active and `0` of the `28` ghost).

What this does and does not change:

- **Withdrawn:** `0.54%` as an *information* ceiling, and the inference that a learned reader which
  perfectly imitated the best fixed statistic would still be `6.2x` short. The fixed read's error on
  cells not occupied by the active piece is zero on this population at the true lattice.
- **Unchanged:** the exactness law, the `0.000871` requirement with the support decoder, and the
  observation that no *deployable* read has been scored in this currency. This measurement is at the
  **true** lattice, on `28` v3 training-mix boards, over the committed anchored subset (`2,986` of
  `5,600` cells), with a hand statistic; it is not a deployable-lattice result, not a complete-state
  result and not a real-image result.
- **The binding term is now the layer separation plus the deployable lattice**, not the per-cell
  information. The component oracle is an upper bound: it assumes the active piece is identified
  perfectly. The next measurement is a learned *joint* active/locked read at the stage lattice,
  scored by the active head's precision/recall and the locked error it induces. A post-hoc mask is
  not an admissible mechanism, because AGENTS forbids deleting a guessed active footprint from
  locked predictions.

## 7. The joint active/locked head at the stage lattice: 25 locked errors, active precision 0.247 (2026-11-26)

Section 6 named the learned joint active/locked read as the next measurement. It now exists on the
same fixed population and is measured (`runs/joint-layer-read-r6.json`, receipt
`runs/joint-layer-read-r6-job.json` at clean head `f74be42`, `git_dirty: false`, `passed`, exit `0`,
`15.617` s, peak `410,755,072` B). The head is one linear `30 -> 3` softmax over empty/locked/active
with inverse-frequency class weights, fitted leave-one-ancestry-group-out over the `12` groups; the
`30` pixel statistics, the `28` v3 boards, the `2,986`-cell anchored subset and the `309/16/0` replay
gate are the committed ones. It is a genuinely joint head: locked and active are the argmax of one
distribution, and no locked prediction is deleted by a guessed active footprint.

The numbers, against the fixed statistic and against the fixed statistic forced onto the same stage
lattice:

| read | active precision | active recall | locked errors | locked-exact | joint-exact |
|---|---|---|---|---|---|
| joint head, stage lattice | `0.247` (`22/89`) | `0.629` (`22/35`) | `25` (`2` FP, `23` FN) | `23/28` | `15/28` |
| fixed read, true lattice | - | - | `16` (`16` FP, `0` FN) | `19/28` | - |
| fixed read, stage control | - | - | `32` (`5` FP, `27` FN) | `24/28` | - |
| component oracle | - | - | `0` | `28/28` | - |

The head predicts `89` active cells for `35` true active cells: `22` are right, `67` are false (`60`
on empty, `7` on truly locked cells). The `7` active-on-locked cells are `7` of the `23` locked false
negatives; the other `16` are locked cells read empty. The false-on-empty cells are not local to the
active piece: `57` of `60` are at Chebyshev distance `3` or more (median `6`), so the loss is not a
one-cell footprint bleed. The head's `25` locked errors are `0.008372` per cell (`0.8372%`) on the
`2,986` cells; the fixed read's `16` are `0.005358` (`0.5358%`), the stage control's `32` are
`0.010717` (`1.0717%`). The head's active output has no fixed counterpart: the fixed statistic cannot
express active at all.

The exactness arithmetic is the reason the exact-board counts do not follow the per-cell rate. At
`0.008372` per cell over the anchored subset's mean `106.6` scored cells per board, the independent-
cell law `(1-e)^n` predicts `0.408` (`11.4/28`) exact boards; the head keeps `23/28`, because its `25`
errors sit on five boards. The stage control's `32` errors predict `0.318` (`8.9/28`) and it keeps
`24/28`; the fixed read's `16` predict `0.564` (`15.8/28`) and it keeps `19/28`. Exactness is a
clustering statistic here, not a smooth function of the per-cell rate; the head's rate is `9.6x` the
`0.000871` requirement, so the gate is still unmet.

Verdict, stated plainly: the joint head **loses** the specified `16`-error baseline (`25` vs `16`);
it beats the raw exact-board baseline (`23/28` vs `19/28`) but is below the `28/28` component oracle;
it beats the same-lattice fixed control on cell errors (`25` vs `32`) but not on exact boards (`23`
vs `24`). It is not a deployable-lattice result, not a complete-state result and not a real-image
result; the scope is this population, this lattice, this anchored subset, this head.

## 8. The granted-lattice joint head halves the fixed read's error, and the stage lattice still misses the gate (2026-11-26)

Section 7's head is re-read at the fixed population's own true-lattice pairing, in an eight-arm grid
(`runs/joint-layer-read-r8.json`, receipt `runs/joint-layer-read-r8-job.json` at clean head
`174104f`, `git_dirty: false`, `passed`, exit `0`, `49.103` s, peak `411,205,632` B; EXP-056). The
same `30 -> 3` softmax with uniform weights, leave-one-ancestry-group-out, reads **`8` locked
errors** at the true lattice - `22/28` locked-exact, `22/28` joint-exact, active precision `0.966` /
recall `0.800` - against the fixed read's `16` and `19/28`. It is the first read on this population
to beat the `16`-error baseline, and it is a **diagnostic with granted geometry**: the basis is the
board's, not one the inference path found.

The per-cell prices are `8/2,986 = 0.2679%` (`3.08x` the `0.0871%` requirement), the fixed read's
`16/2,986 = 0.5358%` (`6.15x`), section 7's head's `25/2,986 = 0.8372%` (`9.62x`) and the primary
stage arm's `28/2,986 = 0.9377%` (`10.77x`). At the mean `106.6` scored cells a board, the
independent-cell law predicts `21.0/28` exact boards for the `8`-error read and it keeps `22/28`; for
the stage primary it predicts `10.3/28` and the arm keeps `25/28`, because its errors cluster on one
board. The law is unchanged and is not a target: exactness remains a tail event, and the granted
head is still `3.08x` above the gate.

What this fixes in the arithmetic: section 6's "the binding term is the layer separation plus the
deployable lattice" now has its split measured - the layer separation is worth `16 -> 8` when the
lattice is granted, and the stage lattice costs `25`-`32` errors across the four stage arms. The
`0.000871` requirement, the support decoder's `3.55x`, and the `0.026%`-retirement all stand. No deployable read has been scored in this currency; the true-lattice arm cannot be shipped.

## 9. The strict floor snap cuts the stage fixed read to 7 errors and 25/28 exact; the remaining 7 are the fixed statistic's own (2026-11-26)

The stage-basis audit (`runs/stage-basis-audit-r3.json`, receipt
`runs/stage-basis-audit-r3-job.json`, clean head `cc75358`, EXP-057/058) corrects the one-pixel floor
gap on `training-20261031-v0` and re-reads the same `2,986` cells and `12` groups. The strict fixed
read is **`7` errors (`5` FP / `2` FN)**, `25/28` exact; the declared `4`-class uniform head is
`8` errors, `23/28` exact and `21/28` joint. The stage basis was `32` (`5`/`27`) / `24/28` and `28` /
`25/28` / `17/28`; the first candidate (`floor_snap`, `>=`) is `10` (`8`/`2`) / `22/28` and `11` /
`20/28` / `18/28`.

The per-cell prices: the requirement is `0.000871` (`0.0871%`). The strict fixed read is
`7/2,986 = 0.002344` (`0.2344%`), **`2.69x`** the requirement; the head is `8/2,986 = 0.002679`
(`0.2679%`), **`3.08x`**; the first candidate is `10/2,986 = 0.003349` (`0.3349%`, `3.85x`); the
stage is `32/2,986 = 0.010717` (`1.0717%`, `12.30x`); the true-basis fixed read is `16/2,986 =
0.005358` (`0.5358%`, `6.15x`); the true-basis head is `11/2,986 = 0.003684` (`0.3684%`, `4.23x`).
The strict fixed read is below the true-basis fixed read because the snapped basis is a shifted
sampling, not the true basis; the true read remains the fixed statistic's own board-level limit, and
the strict number is not a claim that the detected basis is better than the board's.

Exactness is still a tail statistic. At the anchored subset's mean `106.6` scored cells a board,
the strict rate `e = 0.002344` predicts `(1-e)^106.6 = 0.7786`, or `21.8/28` independent-cell exact
boards; the strict read keeps `25/28`, because its `7` errors sit on three boards
(`20261030-v1` `2`, `-v2` `2`, `20261035-v2` `3`) and `25` boards carry none. The head's
`e = 0.002679` predicts `21.0/28`; it keeps `23/28` exact and `21/28` joint. The stage control's
`0.010717` predicts `8.9/28` and it keeps `24/28`. The independent-cell law is not a target; the
clustering is the measured fact.

The remaining `7` are not the stage basis's: `training-20261030-v1` (`2`), `-v2` (`2`) and
`training-20261035-v2` (`3`) read the same counts at the true basis. They are `23` px boards with
anisotropic fitted pitch (`20261030-v1` `0.982247`/`1.012907`, `20261030-v2` `0.975869`/`0.994282`,
`20261035-v2` `1.013233`/`0.998014`). The `20261030-v1` stage offset is `(+0.937068, +4.885190)`
cells, so its `2` is not a sub-row story; the fixed statistic errs there at the true basis. The next
object is that cell-size/pitch regime, not another threshold or head. The gate is still unmet at
`2.69x`; no exactness or complete-state claim moves.

## 10. The 23 px threshold calibration cuts the strict fixed read from 7 to 5; the residual five are the false grid, two active cells and one stage-basis empty (2026-11-26)

EXP-059 (`runs/regime-audit-r3.json`, receipt `runs/regime-audit-r3-job.json`, clean head
`e94e7ef`, `passed`, exit `0`, `42.039` s, peak `417,775,616` B; module
`scripts/regime_threshold.py`) measures the four `23` px boards cell by cell. The pre-registered
leave-one-board-out threshold (`0.45`/`0.30`/`0.45`) reads **`5` errors (`3` FP / `2` FN)**, `25/28`
exact; the declared `4`-class uniform head is unchanged at `8` errors, `23/28` exact and `21/28`
joint. The stage was `32` / `24/28` and `28` / `25/28` / `17/28`; the strict was `7` (`5`/`2`) /
`25/28`.

The per-cell prices: the requirement is `0.000871` (`0.0871%`). The calibrated fixed read is
`5/2,986 = 0.001674` (`0.1674%`), **`1.92x`** the requirement; the head is `8/2,986 = 0.002679`
(`0.2679%`), **`3.08x`**; the stage is `32/2,986 = 0.010717` (`1.0717%`, `12.30x`); the true-basis
fixed read is `16/2,986 = 0.005358` (`0.5358%`, `6.15x`); the prior strict read was `7/2,986 =
0.002344` (`0.2344%`, `2.69x`). The calibration moves the fixed read below the strict baseline but
not to the gate; the head's price is unchanged.

Exactness is still a tail statistic. At the anchored subset's mean `106.6` scored cells a board,
the calibrated rate `e = 0.001674` predicts `(1-e)^106.6 = 0.8364`, or `23.4/28` independent-cell
exact boards; the read keeps `25/28`, because its five errors sit on three boards
(`20261030-v1` `2`, `-v2` `2`, `20261035-v2` `1`) and `25` boards carry none. The head's
`e = 0.002679` predicts `21.0/28`; it keeps `23/28` exact and `21/28` joint. The independent-cell law
is not a target; the clustering is the measured fact.

The five residual are the two `20261030-v1` locked FNs on the false grid (stage `-10.619449`, true
`+2.918732`/`+7.369772`), the two `20261030-v2` active cells (`+0.393559`/`+0.407509` above the
selected `0.30`) and the `20261035-v2` `33` empty stage FP at `9.232493`; the threshold removes v35
`170`/`190`. The target-local oracles are `2` (v1), `0` (v2 at `0.45`) and `0` (v35 at `9.25`); the
all-board `0.45` oracle is `3` / `26/28` and is label-selected, not the pre-registered candidate.

**Correction.** Section 9's "the same counts at the true basis" is not exact. The true-basis group
counts are `-v0 2`, `-v1 2`, `-v2 2`, `20261035-v2 3` (nine), all active cells; only the two `-v2`
cells coincide with the strict seven. The true basis catches the `-v1` FNs and adds the `-v1`
`161/162` active FPs; the fixed true read is `16` / `19/28`, and the granted-basis head resolves
eight of the nine active FPs. The granted head remains diagnostic; no deployable read changes, and
no exactness or complete-state claim moves.

## 11. The far tie-break, and why the tail is now `3`

At `e = 0.001005` the independent-cell law predicts `(1-e)^106.6 = 0.8988`, or
`25.2/28` exact boards; the read keeps `26/28` because its three errors sit on two
boards (`20261030-v1` `2`, `20261035-v2` `1`). The head keeps `23/28` exact and
`21/28` joint at `e = 0.002679`. The far tie-break removed the two `20261030-v2`
active cells; the `20261030-v1` false-grid pair and the `20261035-v2` `33` empty
remain, and neither is a threshold question: their true-basis frames score
`1.375646` and `1.393477` against winners `1.297856` and `1.388407` but are absent
from the detector's candidate set, with `correctable_boards` empty over all `28`
boards. The target-local oracles are `2` (v1), `0` (v2 at `0.45`) and `0` (v35 at
`9.25`); the admitted general rule selects `1.5` on all three and needs no oracle.
No exactness or complete-state claim moves; the granted head remains diagnostic.

## 12. Candidate coverage clears the `-v1` pair and still raises the tail

At the granted frame `20261030-v1` reads `0` fixed errors (its `42/52` locked cells
become `+2.918732`/`+7.369772` and its `161/162` active cells fall under the `1.5`
threshold). The emission arm nevertheless reads fixed `5` / `24/28` exact, because the
same selection costs `20261030-v0` `0 -> 2` on the identical `161/162` cells and
`+1` each on `20261026-v2` and `20261034-v1`, and the full grid arm reads `73` /
`16/28` with `72` surviving at the r4 thresholds. `e = 0.001674` is unchanged; the
three-error tail remains the measured shape, and no exactness claim moves. The head
stays `8` / `23/28` / `21/28`, diagnostic only.

## 13. Per-cell admission clears the pair and still raises the tail

The ink rule of EXP-064 reaches the granted frame where the pair's strict patches are
paper: `20261030-v1` reads `0` fixed errors and the total `3 -> 2`. That is the first
read at or below the r4 `3`, and it is refused because `20261035-v2` moves `1 -> 2`:
its `172/182/192` are active cells at the granted (true) frame, admitted by the same
evidence, and cell `182` clears the `1.5` threshold at `+3.981924`. Exact boards rise
`26 -> 27` while the tail moves from `{v1 2, v35 1}` to `{v1 0, v35 2}`. No single
feature separates the gain and loss cells (best `0.894737`), and both classes present
`strict_ink 0.0`, so the distinction is the label, not the ink. `e` stays at the fixed
read's `0.001005`; the head stays `8` / `23/28` / `21/28`, diagnostic only, and no
exactness claim moves.
