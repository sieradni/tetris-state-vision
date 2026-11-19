# Every published M-series registration number now carries an interval

Status: **derived read-only from committed receipts. It changes no verdict, no threshold and no
arm, and it adds no training.** It is the M-series half of [PLAN.md](PLAN.md) partial goal `0b`:
three independent draws with intervals, so no published registration number is a single draw
again.

The evidence run is `runs/deciding-draw-replicate-r1-job.json` (`passed`, `git_dirty: false`,
head `a81c55e`, `3.025` s, `45,969,408` B peak). Every figure below is read from
`docs/evidence/deciding-draw-replicate-r1/result.json` and re-derived from the committed per-case
bytes by `tests/test_deciding_draw_replicate.py`; a hand edit fails the suite.

## What the audit says, and what this block can answer

Decision-audit row `14`: *"Every registration number is decided on 32 cases from 301 … one
deterministic draw, no replicate, no interval."* The draw is `index(i) = round(i * 300 / 31)` over
P1's `301` visible non-empty cases.

The nine artifacts that decide on that draw (`EXP-005` to `EXP-013`) commit per-case corner errors
for the `32` cases they scored. They commit nothing for the other `269`. So the block can do two
of the three things row `14` asks for and must name the third:

- **Reproduce.** Every published mean and p95 is recomputed from the committed per-case arrays
  and must agree within `1e-6` cells; the largest observed difference is `4.0e-15` cells across
  all `24` figures.
- **Interval.** Each figure carries a seeded board-level bootstrap interval and three independent
  draws of the measured boards, with client, archetype and split composition per draw.
- **Not measurable read-only.** A draw of `32` *from the 301* cannot be computed from committed
  bytes, because the `269` undrawn cases were never measured. The selection variance of the
  stride draw therefore remains unmeasured, and this document says so instead of implying
  otherwise.

## The figures

| experiment | figure | published | 95% interval | bar | interval crosses |
|---|---|---|---|---|---|
| EXP-005 | `corner_mean_cells` | 2.363637 | [2.068217, 2.660671] | 0.25 | no |
| EXP-005 | `corner_p95_cells` | 5.141009 | [4.375472, 5.432425] | 0.40 | no |
| EXP-006 | `corner_mean_cells` | 0.735245 | [0.428269, 1.068559] | 0.25 | no |
| EXP-006 | `corner_p95_cells` | 2.796924 | [2.020737, 4.145410] | 0.40 | no |
| EXP-007 | `corner_mean_cells` | 0.769186 | [0.406951, 1.177767] | 0.25 | no |
| EXP-007 | `corner_p95_cells` | 3.687743 | [1.574932, 4.436476] | 0.40 | no |
| EXP-008 | `corner_mean_cells` | 0.507453 | [0.300450, 0.732972] | 0.25 | no |
| EXP-008 | `corner_p95_cells` | 1.575991 | [1.501926, 1.623536] | 0.40 | no |
| EXP-009 | `corner_mean_cells` | 0.507453 | [0.300450, 0.732972] | 0.25 | no |
| EXP-009 | `corner_p95_cells` | 1.575991 | [1.501926, 1.623536] | 0.40 | no |
| EXP-010 | `escape_mean_cells` | 0.183084 | [0.102426, 0.275426] | 0.25 | **yes** |
| EXP-010 | `escape_p95_cells` | 0.697317 | [0.337091, 1.302304] | 0.40 | **yes** |
| EXP-011 | `escape_mean_cells` | 0.580266 | [0.388431, 0.796263] | 0.25 | no |
| EXP-011 | `escape_p95_cells` | 1.589652 | [1.529088, 1.694273] | 0.40 | no |
| EXP-012 | `consensus_mean_cells` | 0.625287 | [0.400853, 0.870833] | 0.25 | no |
| EXP-012 | `consensus_p95_cells` | 2.248187 | [1.560056, 2.443159] | 0.40 | no |
| EXP-013 | `accepted_mean_cells` | 0.502252 | [0.298840, 0.724920] | 0.25 | no |
| EXP-013 | `accepted_p95_cells` | 1.566794 | [1.501926, 1.623536] | 0.40 | no |
| EXP-013 | `baseline_mean_cells` | 0.507453 | [0.300450, 0.732972] | 0.25 | no |
| EXP-013 | `baseline_p95_cells` | 1.575991 | [1.501926, 1.623536] | 0.40 | no |
| EXP-013 | `accept_all_mean_cells` | 0.529693 | [0.313136, 0.766444] | 0.25 | no |
| EXP-013 | `accept_all_p95_cells` | 1.626804 | [1.520122, 2.050016] | 0.40 | no |
| EXP-013 | `soft_only_mean_cells` | 0.478605 | [0.282113, 0.690676] | 0.25 | no |
| EXP-013 | `aliased_accepted_mean_cells` | 1.276009 | [1.220599, 1.314732] | 1.28 | **yes** |

## What it finds

1. **Twenty-one intervals lie entirely above their own bar.** The failing reading of the M-series
   on this draw is not an artefact of the measured cases: the most favourable edge of each
   interval still misses the `0.25`-cell mean bar and the `0.40`-cell p95 bar.
2. **Three published decisions are bar-fragile at the measured draw's own uncertainty.**
   - `EXP-010 escape_mean_cells` `0.183084`, interval `[0.102426, 0.275426]` against the `0.25`
     bar. The claim that the escape lands under the bar is not resolved: one of the three draws
     (`0.279704`) crosses it.
   - `EXP-010 escape_p95_cells` `0.697317`, interval `[0.337091, 1.302304]` against `0.40`;
     two of the three draws cross.
   - `EXP-013 aliased_accepted_mean_cells` `1.276009`, interval `[1.220599, 1.314732]` against
     the pre-registered `1.28` tolerance. **All three draws cross it** (`1.293203`, `1.242961`,
     `1.294661`). The published `P3` aliased condition passes by `0.004` cell and does not
     survive its own sampling error.
3. **The duplicates agree.** `EXP-008`, `EXP-009` and `EXP-013`'s baseline all publish the same
   `0.507453` / `1.575991` from the same per-case array and receive identical intervals - a
   consistency check on the table, not three independent readings.

The block does not re-decide any of those verdicts. It reports that two of them rest on margins
smaller than the interval their own deciding cases carry; changing a verdict is not this
instrument's job, and row `14` is annotated rather than rewritten.

## What it does not measure, and what that costs

The `32`-of-`301` selection is still one deterministic stride, and its selection variance is not
in this block. Measuring it needs per-case evidence for the `269` undrawn cases. The deciding
chain is three stages - `EXP-008`'s answer, `EXP-012`'s candidates, `EXP-013`'s score - and
`EXP-013` measured `32` cases in `137.0` s, so the missing cases are roughly `19` minutes of
bounded CPU (three `32`-case draws would be about `7` minutes). That is a new measurement of a
population that was never scored, not a reread of committed bytes: it widens the deciding
population, which the repository's own precedent
([M3_WIDENED_DECIDING_POPULATION.md](M3_WIDENED_DECIDING_POPULATION.md), predeclared at
`111aa9e`) treats as an instrument change that must be predeclared before admission, with a card
under [EXPERIMENT_CARDS.md](EXPERIMENT_CARDS.md) rule 4. It is not run here.

## How to re-derive it

```
.venv/Scripts/python.exe scripts/run_bounded.py --memory-mib 1024 --wall-seconds 300 \
  --work-items 24 --threads 1 --receipt runs/deciding-draw-replicate-r1-job.json -- \
  ".venv\Scripts\python.exe" scripts/deciding_draw_replicate.py \
  --output docs/evidence/deciding-draw-replicate-r1/result.json
```

The instrument reads nine committed JSON artifacts, imports no generator and no model, and
finishes in `2.56` s of child time (`3.025` s supervised). The case identities are pinned:
the sha256 of the newline-joined `sample_id` list is
`bfdea263a0f11f10cfeeecdf87056514d3d0b3f66032ed744c9d38c0984d0fd1`, and every artifact in the
block lists the same `32` ids and the same `draw_indices`. The published composition is `12`
`heldout_handheld_1bit`, `10` `heldout_custom_same`, `10` `heldout_mobile_dark` - the `12`-of-`32`
client concentration row `14` names.
