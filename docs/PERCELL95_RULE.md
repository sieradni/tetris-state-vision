# The per-cell 95% gate, pre-registered (2026-11-27)

**Status.** **Rule text, committed before any accuracy number exists under it.** No run has been
executed under this rule at the time of this commit; the file states what will be measured, on which
cells, by which commands, and against which threshold. Committed at the head named in
`git log -- docs/PERCELL95_RULE.md`.

This is a *measurement* rule, not a change to the shipping gate. The release gate stays
`95%` exact boards on the readable population (CORE_GOALS requirement 6) and
[FRAME_ADMISSIBILITY.md](FRAME_ADMISSIBILITY.md) still records that no admissible product frame exists.
Adopting a per-cell `95%` claim instead of the exact-board gate is the owner's decision and is **not**
taken here.

## 1. Why a second metric at all

`95%` exact boards forces `0.026%` per-cell error, because `(1-e)^200 >= 0.95` has the solution
`e <= 0.000256` (EXACTNESS_ARITHMETIC section 1). `95%` **per-cell** accuracy is a different claim
with a different distance: the deterministic read is at `6.3%` per-cell error on the held-out split
(`0.847703` F1, PLAN 2b) and the learned baseline at `0.756720` at the stage lattice (EXP-044), so
the first is `1.3` points from `95%` and the second is far. This rule measures that gap directly
instead of inferring it from F1.

## 2. Population

- **Split:** the `15` held-out development boards of the deciding population as enumerated by
  `reader_trial_read.heldout_population(trial="EXP-045")` - the same rows EXP-045/EXP-077 scored,
  `15` boards over the held-out client split, no exclusions.
- **Cells:** every labelled cell of those boards - `3,000` cells (`15 x 200`), of which `580` are
  occupied. Empty boards and unreadable boards are not excluded and not counted separately: they are
  part of the `3,000`.
- **Frame:** the deterministic stage's lattice, computed per board by the committed stage
  (`box_search.detect_box` then `column_consensus.anchor_lattice`, with `floor_snap`) and transformed
  into the prepared capture's units exactly as EXP-030/EXP-045 do. Truth geometry is **not** granted
  to either arm; that is the certified-read instrument and it is a different claim.

## 3. Readability

The population is already the read-admissible development split (`reader_trial_read.read_population_
rule`): a client enters only when its effective cell band is at or above the reader's own label floor.
"No readability filter beyond that" is the whole rule - no per-board abstention, no confidence floor,
no exclusion of boards a read finds hard. This matters: any abstention would change the denominator
and the rule measures accuracy over *all* labelled cells.

## 4. Metric

**Primary: per-cell accuracy** over the `3,000` labelled cells,

```
accuracy = (TP + TN) / 3,000          error = 1 - accuracy
```

with the positive class `locked` and the negative class `not locked` (`empty`, `active`, `ghost` all
count as not-locked). A read that marks the active piece as locked therefore scores those cells as
false positives - the `16`-FP class M48 decomposed - and that is intended: the metric asks whether the
image determines the *locked* state without being told which cells belong to another component.

**Secondary: exact boards** - a board is exact iff all `200` of its labelled cells are correct. Reported
as `n/15` beside the accuracy, never instead of it.

**Ordering:** the gate is the accuracy; the exact-board count is reported and cannot open or close
anything on its own.

## 5. Arms

| arm | what it is | why it is admissible |
| --- | --- | --- |
| **A. deterministic component read** | the committed fixed read at the stage lattice: per-cell ink against the board's own paper colour, locked iff `ink >= 0.35` (EXP-064's committed filled bound, `INK_FILLED_SHARE`), no fitted parameter, no threshold search. Active and ghost cells are predicted by that same rule and count as errors when read locked. | deterministic read-outs are instruments; this one is used to *measure*, not to ship. |
| **B. learned control** | the standing `240`-wide, `1,024`-step v4-native checkpoint read at the **same** stage lattice, its occupancy logits at the declared `0.0` crossing, nothing tuned. | the control the record already stands on (EXP-044/EXP-045). |

Both arms use the same prepared pixels, the same stage lattice, the same `3,000` labels and no
per-arm population or threshold.

## 6. Pass/fail

- **Pass:** arm A `accuracy >= 0.950000` over the `3,000` cells.
- **Fail:** arm A below that; the shortfall is reported as `0.95 - accuracy` in percentage points.
- Arm B is a control and does not pass or fail the rule; its gap is reported beside A's.
- Any gate that fails structurally - population not `15` boards / `3,000` cells, arms not sharing a
  lattice, a board's labels not summing to `200` - voids the run rather than passing it.

## 7. Commands to run (not yet run)

```
.venv/Scripts/python.exe scripts/run_bounded.py --memory-mib 2048 --wall-seconds 1800 \
  --work-items 15 --receipt runs/exp081-percell95-job.json -- \
  ".venv\\Scripts\\python.exe" scripts/percell95_read.py --output runs/exp081-percell95.json
```

**Blocker, stated before the run:** no instrument currently scores the *deterministic* ink read on the
held-out split. `regime_ghost_audit.py` scores it on the `28`-board mix, and the `reader_*` scripts
score the *learned* head on the `15` held-out boards; the two have never been joined. The missing piece
is a held-out case loader (from `reader_trial_read.heldout_population` to prepared images and prepared
per-cell features) feeding the committed ink primitive. Until that exists, `percell95_read.py` does not
exist and this rule is unrun - by design, the rule precedes the number.

## 8. What this does not license

No change to the shipping gate, no product claim, no threshold tuning after seeing a number, no
per-board abstention, no exclusion of active cells from the denominator, and no second scoring
population. If the rule is later amended, the amendment is a new file with the old one kept.

## Execution note (2026-11-27, appended after the fact)

This rule was executed as written, without amendment: `scripts/percell95_read.py` scores both arms,
and the results are in [PERCELL95_RESULT.md](PERCELL95_RESULT.md) - arm A `0.856333`, arm B `0.882667`,
both below `0.950000`, exact boards `0` / `15` for each. The rule text above is unchanged.
