# EXP-070 - the accepted ceiling is stratum-uniform on the ghost axis

The accepted fixed locked-cell read stands at `0` errors over `2,986` cells and `28/28` exact
boards (EXP-069, r20). EXP-070 asks the only question that aggregate cannot answer: is that zero
uniform across the client's ghost axis, or is it carried by one side while the other is thin,
mis-stratified or hiding a residual?

## The rule

No mechanism is added. The accepted read is evaluated unchanged - EXP-068's combined ghost-and-ink
admission on the granted-frame per-cell instrument, plus EXP-069's mirrored admission, reusing
EXP-064's committed ink bounds - and its errors, false positives, false negatives and exact boards
are reported separately for the boards whose renderer draws a ghost and the boards whose renderer
draws none. The stratum is the renderer's own state (`state.ghost.status == "observed"`), and the
run refuses if any board's stratum disagrees with the ghost its client actually draws. No board id,
appearance name, offset, constant or threshold enters the split.

## Result

| stratum | boards | anchored cells | locked | active | anchored ghost cells | fixed errors | FP / FN | exact | r4 errors | admitted |
|---|---|---|---|---|---|---|---|---|---|---|
| ghost-bearing | `11` | `1,199` | `194` | `19` | `28` | `0` | `0` / `0` | `11/11` | `0` | `0` |
| ghost-free | `17` | `1,787` | `115` | `16` | `0` | `0` | `0` / `0` | `17/17` | `3` | `5` (`2` combined, `3` mirrored) |
| aggregate | `28` | `2,986` | `309` | `35` | `28` | `0` | `0` / `0` | `28/28` | `3` | `5` |

Receipt `runs/regime-ghost-r22-job.json` (`passed`, exit `0`, `55.684` s wall, peak
`565,825,536` B, head `9f06c41`, `git_dirty: false`, `28` items, one thread), report
`runs/regime-ghost-r22.json`. `accepted: true`, `kill: false`, `underpowered: []`, registered
prediction with zero misses.

## Where the work sits

The five admitted cells are `20261030-v1`'s pair (`42`, `52`, by the combined arm) and
`20261035-v2`'s `33` with the no-op `170`/`190` (by the mirror). Both boards are ghost-free, and
the three r4 errors are the same two boards. So the entire gain `3 -> 0` happens inside the
ghost-free stratum, and the ghost-bearing stratum is exact before the admitting arms run as well
as after, with **zero** admissions. That is a stronger statement than "both strata are clean": the
ghost channel carries none of the ceiling, and no ghost-bearing board either needed or was harmed
by the combined head or the mirror.

## Power, not robustness

The registered criterion is `>= 3` boards and `>= 20` locked cells per stratum. Measured: `11`
boards / `194` locked for the ghost-bearing side and `17` boards / `115` locked for the ghost-free
side, so both certify and neither is reported as underpowered. The honest caveat is narrower: the
*repair* - the five admissions - rests on two boards, both ghost-free, so it is certified as part
of a clean stratum, not across the ghost axis. A zero on a stratum can be inherited (as the ghost
stratum's is); a repair cannot be inherited.

## Ruling out the residual-hiding hypothesis

Three ways an aggregate zero could lie, each checked with measurements from this run:

1. **Arithmetic.** A stratum error cannot be cancelled by a correct cell, and the aggregate is
   `0` FP and `0` FN. The run recomputes per-cell predictions from the same threshold map the
   accepted read uses, checks each stratum's FP/FN against its own per-board error sum, and
   refuses if the strata do not add up to the accepted block.
2. **Mis-stratification.** A board assigned to the wrong side would move its cells and errors. The
   cross-check is the drawn ghost itself: `28` anchored ghost cells over the `11` ghost-bearing
   boards and `0` over the `17` ghost-free boards, with a refusal on any disagreement.
3. **Indexing or permutation.** The only index in the new block is the per-cell zip of
   `board_indices[sample]` with `combined_logits[sample]`, the same alignment the accepted read
   uses; the per-cell FP/FN totals equal the accepted block, so no permutation error survives.
   The stratification adds no coordinate or direction term, so the V-301 direction defect has no
   analogue here; V-303 was a name-shadowing failure and is closed as such.

## Instrument failure

`runs/regime-ghost-r21-job.json` is retained: `failed`, exit `1`, `7.487` s, head `bc9cf19`,
`UnboundLocalError` (V-303). The stratum block's local count was named `errors`, which made the
imported `errors()` helper a local for the whole function scope and broke the fixed-read block at
the top of the run. Renamed to `stratum_errors`; no stratum definition, gate, prediction, feature
or read changed, and r22 reproduces r20 number for number.

## What this changes

The ghost axis is spent as a fixed-read axis. It is not the source of any error on this
population, its stratum is exact without the admitting arms, and its boards never enter an
admission. The next objects are therefore not more ghost features: they are a registration
mechanism scored against this `0/2,986` granted-frame ceiling, or the converged-fit capacity
ladder (EXP-053). The ghost-style capture axis stays a corpus question with its measured count.

## Limits

The population is the training mix and the admission is a uniform per-cell instrument, not a
per-board evidence test. The read consumes the granted frame as a teacher under section 3, and
`0/2,986` is not a release, held-out or transfer claim. The stratum split is one appearance axis
on `28` boards; a corpus with locked cells under a drawn ghost would make the ghost-bearing
stratum a test rather than a control, and nothing here licenses that prediction.
