# EXP-071 - the dense origin generator is refused, and the objective's maximum is displaced

EXP-070 certified the accepted read at `0` errors / `28/28` exact boards and closed the ghost axis.
The read's remaining dependency is not the head but the frame: the admitted instrument consumes the
granted lattice as a per-cell teacher, and real captures never carry one. EXP-060 had already
measured that the committed objective scores the true frame *above* the frame the detector emits
on both residual boards (`1.375646` vs `1.297856` on `-v1`, `1.393477` vs `1.388407` on `-v35`)
and named the candidate generator's origin coverage as the untested assumption. EXP-071 emitted
that missing candidate: a declared origin sweep of the detector's own box, scored by the unchanged
`box_search.score_box`, with the recovered frame taking the granted frame's role in the accepted
read. It is refused.

## What ran

Receipt `runs/regime-ghost-r28-job.json` (`passed`, exit `0`, `371.352` s, peak `569,733,120` B,
head `303a997`, `git_dirty: false`, `28` items, one thread), report `runs/regime-ghost-r28.json`.
The sweep is coarse `dx in {-2.0..2.0}`, `dy in {-6.0..6.0}` at `0.5`-cell steps (`225`
candidates) then fine `+-0.4` at `0.1` (`81`), per board, with the committed tie rule; the
wrong-convention control repeats the coarse sweep with `u` and `v` swapped (EXP-031's control).
The base box reproduces the detector's own recorded score on all `28` boards (gated in-run), so
the sweep is anchored to the emitted candidate, not to a reconstruction of it.

## The result

| | stage | recovered | control (swapped) |
|---|---|---|---|
| mean cell displacement | `0.329292` | `1.911356` | `1.216648` |
| boards within `0.25` cells | `26` | `12` | - |
| `20261030-v1` | `5.085774` | `4.202139` | - |
| `20261035-v2` | `1.974197` | `2.231336` | - |

- **The arm is refused by its own registered checks**, five of six failing. The admitted read with
  the recovered frame in the granted role leaves `2` errors / `27` exact - both false negatives on
  `-v1`, whose frame the sweep moved `1.107` cells in x and `3.863` in y. The bare read at the
  recovered frames is `189` errors (`90` FP / `99` FN), against `7` at the strict frame and `16` at
  the granted frame.
- **The control runs backwards.** The swapped-basis sweep recovers the granted lattice *better*
  (`1.216648`) than the own-basis sweep (`1.911356`). A convention artefact would lift the
  own-basis arm only; here the own-basis arm is the worse one, which removes the last reading on
  which the sweep could be called a geometry signal.
- **The prediction missed in direction, not in degree.** The card predicted that a generator which
  emits the true frame would select it, on the strength of EXP-060's pairwise comparison. Six of
  seven registered terms missed.

## The measured cause

The objective's maximum is not the granted frame; it is displaced vertically. Mean `|dy|` of the
winning offset is `1.704` cells against mean `|dx|` `0.539`, and the winning move buys `0.082501`
objective points on average (`0.499739` at most). The clearest cases are boards the stage frame
already places correctly: `20261027-v1` at `0.054625` cells is moved to `5.234016`, and
`20261037-v1` at `0.083333` to `5.142038`, for gains of `0.0541` and `0.4997`. Only `3` of `28`
winners sit on the coarse grid boundary, so the failure is not a search-extent artefact: the
argmax is interior and systematically displaced.

The mechanism is visible in the objective's own terms. `score_box` rewards wall support, grid
alignment, cell uniformity and stack containment; a frame translated down by five cells keeps the
stack inside it, which raises `stack_containment` more than the competing terms lose. The
committed detector is safe from this because it *ranks a small candidate set* that its own
generators produced; turning the same score into an argmax over a dense grid asks it to do
something it was never calibrated for. "The true frame outscores the emitted candidate" is a
pairwise statement about one comparison; it is not an argmax statement, and EXP-060's lead was
read as one.

## What this closes, and what it does not

Three independent raster-only criteria have now been refused on this lattice line: the reader's
own confidence as a selection rule (EXP-039, `0.847703 -> 0.663732`), a cross-board regression of
the basis error (EXP-038), and the detector's objective as an argmax (this card, `0.329 ->
1.911`). With EXP-037's per-client constant and EXP-060's emitted-candidate kill, the lattice
line's admissible mechanisms are exhausted at this programme's resolution, and the cause is
measured rather than assumed: the criteria available do not peak at the granted frame.

That is a bound on the *criteria*, not on the pixels. Nothing here says the frame is unrecoverable
from the raster; it says that no criterion this programme may use - a deterministic objective, a
reader's confidence, a fitted regression - selects it. The two residual boards keep the offsets
EXP-060 measured (`+0.937068, +4.885190` and `+1.907372, -0.029976` cells), and the read keeps its
`0/2,986` because the admitted instrument is granted-frame, not because registration was solved.

## Limits

The population is the training mix and the instrument consumes the granted frame; this is a
teacher/instrument result under DIRECTION section 3, not a release or held-out claim. The sweep is
translation-only at the emitted pitch, so a scale term is outside it; but the failure is not a
pitch artefact (`-v35`'s pitch is within `0.2` px of true and the sweep still moved it `2.231`
cells away). The negative is about this objective on this population, and a future card that
proposes another raster-only criterion must state why its maximum would sit at the granted frame
rather than at a displaced one.
