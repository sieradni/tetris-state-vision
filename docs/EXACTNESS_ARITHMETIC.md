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
