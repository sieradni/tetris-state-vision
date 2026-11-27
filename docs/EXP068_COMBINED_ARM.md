# EXP-068 - the combined arm is accepted: the fixed read is `1` / `2,986`

Status: **accepted.** The eight column statistics plus the two committed ink readings, registered
as a primary arm after EXP-067, admit both `-v1` residual cells: the fixed locked-cell read moves
`3 -> 1` with no board regressing and exactness `26 -> 27`. The registered prediction was exact.
The ghost term is not what carries the gain - the head reads active cells *better* on the boards
that draw no ghost - so this is an ink-and-stack reading admitted as a combination, and the
corpus question about the ghost axis is untouched.

## 1. Why this card exists

EXP-067 corrected the ghost column's direction and the ghost-only arm moved the read `3 -> 2` but
stopped on `-v1` `52`. Its registered sensitivity - the same eight statistics concatenated with
`strict_ink` and `granted_ink` - admitted `2` and read fixed `1` with `-v1` `0`. The record does
not promote a sensitivity from a report: the configuration could have been an artefact of the
summary, and it has no per-board block there. EXP-068 therefore re-registers exactly that matrix
as the primary arm, with the same head family (one linear 3-class softmax, uniform weights,
leave-one-ancestry-group-out folds), the same admission predicate (strict patch background,
granted patch filled, head reads `locked`), its own numeric kill and its own per-board acceptance,
and the ghost-only arm computed beside it as a control.

## 2. Gates

Receipt `runs/regime-ghost-r19-job.json` (`passed`, exit `0`, `68.375` s, peak `564,633,600` B,
`28` items, one thread, head `40d84a7`, `git_dirty: false`), report
`runs/regime-ghost-r19.json`. Every gate reproduces before the verdict: `28/28` feature hashes,
fixed logit difference `4.98282851424392e-07`, the operative read `309/16/0`, stage mean
`0.329292`, fixed stage `32`/`24`, strict `7`/`25`, true `16`/`19`, the 4-class head at
`28`/`25`/`17`, `8`/`23`/`21`, `11`/`19`/`15`, and the `ink_only` `5`/`2`/`27`, `layer_only`
`4`/`4`/`25`, `layer_and_ink` `3`/`3`/`26`, `board_both` `11`/`22` controls, exactly.

## 3. The read

| | r4 baseline | r18 ghost-only | r19 combined |
|---|---|---|---|
| admitted | - | `1` | `2` |
| fixed errors | `3` | `2` | `1` |
| false positive / negative | `1` / `2` | `1` / `1` | `1` / `0` |
| exact boards | `26` | `26` | `27` |
| per-board delta | - | `{-v1: -1}` | `{-v1: -2}` |
| no regression | - | `true` | `true` |

Both admitted cells are on `training-20261030-v1` (`42` and `52`), so that board becomes exact and
the only fixed error left is v35's. The two cells are the locked pair the campaign has carried
since r4: the fixed read calls them active at the stage frame, the granted read calls them locked,
and the combined head's granted-frame class is `locked` with the strict patch background and the
granted patch filled.

`1/2,986 = 0.0335%` is below the `0.0871%` requirement and a third of r4's `0.1005%`, and
`27/28` boards are exact. This is the deciding population's read - the training mix - so it is a
diagnostic and not a release claim; the head is still `8/2,986` and untouched.

## 4. Attribution, and what the ghost did not do

The combined head's active recall is `0.771429` overall (`27` of `35`), but it is `0.631579` on
the `19` active cells of ghost-bearing boards and `0.9375` on the `16` cells of ghost-free boards. The two
admitted cells sit on a ghost-free board. The supply is unchanged from EXP-067 (`19` of `35` have
a ghost below, `11` of `28` boards draw one, `with_paper_below` is `0` at the committed `0.15`
bound). So the correction to the ghost direction made the ghost statistic honest and it is
reported, but the read's gain comes from the two ink readings plus the stack-below profile, not
from the tint.

That is a limitation stated before the run, and it has a concrete consequence: the ghost channel
is now measured, direction-corrected, and *not* load-bearing. A capture policy that puts a ghost
under more active cells is still an open corpus axis, but it is not on the path to this read any
more.

## 5. Controls and the wall that remains

- `ghost_only` - the combined head's class without the ink gate - admits `3` and also reads
  `1` / `27`, so the ink gate is not doing the separation on its own; the combined head's
  classification is.
- `ghost_and_ink` admits `2` and reads `1` / `27`; it is the same predicate as the primary here,
  which is why the two agree.
- The remaining error is `training-20261035-v2`'s single fixed false positive. v35 is the board
  whose three active cells sit at the floor with no ghost and whose `x` offset was measured
  unplaceable in EXP-060; nothing in this card touches it.
- The four admitted-cell families measured before this campaign are unchanged in the record:
  spread `0/19`, ink `5/19` (refused), layer head `3/19` (refused), ghost `1/19` (walled). This
  card admits `2/19` and clears the acceptance rule; it is the first admitted arm of the line.

## 6. What this does and does not license

It licenses a new standing fixed read on the deciding population: `1/2,986`, `27/28` exact, with
the r4, r11, r14 and r18 receipts retained as baselines. It does not license a release claim, a
held-out claim, or a claim about the ghost: the population is the training mix, the arm uses the
granted frame (an instrument and a teacher, DIRECTION section 3), and the transfer question for a
second skin or a different client is untouched. The combined arm is a deterministic read-out, not
a learned reader, and DIRECTION section 3 keeps it out of the shipped path except as a teacher.

## 7. Reproduce

    python scripts/regime_ghost_audit.py --output runs/regime-ghost-r19.json
    python scripts/run_bounded.py --memory-mib 1200 --wall-seconds 900 --work-items 28 \
      --threads 1 --receipt runs/regime-ghost-r19-job.json -- \
      ".venv\Scripts\python.exe" scripts/regime_ghost_audit.py \
      --output runs/regime-ghost-r19.json

The primary arm is `GHOST_PRIMARY_ARM = "ghost_ink"` in `scripts/regime_ghost_audit.py`; the
ghost-only matrix is computed and reported beside it, and the feature module
(`scripts/regime_ghost_shadow.py`) is unchanged from EXP-067. r18's report remains the
ghost-only-primary measurement and r16 the mirrored-profile one.
