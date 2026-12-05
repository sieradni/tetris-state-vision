# Contributor handoff - current state

Status: **2026-12-05**, at the commit that carries this page. This page is the entry point: the state, the gate,
the latest three checkpoints and what comes next. Every earlier checkpoint, unchanged, is in
[CHECKPOINT_LOG.md](CHECKPOINT_LOG.md).

## What the programme is now

**The read wall is declared (EXP-125).** At the declared `2,304`-state non-training corpus,
admission needs a per-cell point of at most `0.000780200`; the best measured granted-lattice fit is
`0.000833333` (`1.0681x` it) and its interval covers the requirement. The deterministic frame's
median displacement is `0.159682` against the `0.064041`-cell requirement, and every frame estimator
in the record is refused. No corpus size to `6,737` admits and the fit curve peaks at `1,024`. The
residual is `64` cells, `97.6616%` of them in the lowest-`|margin|` quartile and `196` in column `4`;
only per-client oracle repairs admit, which is a refit and the owner's
([EXP125_READ_WALL.md](EXP125_READ_WALL.md)).

**The review channel is measured and below its floor (EXP-126, EXP-127).** A reviewer's recorded
correction is the only human supervision (AGENTS rule 1), but the simulated frontier buys
`+0.016135` F1 at `96` reviewed cells against the `0.020` floor, with one seed at `-0.005637`; the
census of the console demo state directory (`scripts/review_labels.py --state-dir runs/viewer-demo`)
reads `1` record, `1` opted out, `0` admissible and `0` rows, and the default `runs/viewer` holds no
sessions at all. The channel is admissible and unused, and it
is not a route past the wall at this declaration
([REVIEW_FRONTIER_RESULT.md](REVIEW_FRONTIER_RESULT.md)).

**The wheel ships a read.** `tetris-vision read --checkpoint example` reads the packaged synthetic
fit (EXP-128), every refused slot is a review request, and the console records corrections beside
the read without rewriting it. queue, hold and `all_three` remain unmeasured; the `166` captures
remain the owner's **no**.

**The real population is measured, and its frame is repaired (EXP-129, EXP-130, EXP-131B).** The
owner's amendment makes a board box lattice supervision; `tools/classify/` recorded the group of
every capture and `scripts/bind_real_captures.py` bound `166/166` records to a box-derived lattice
with `200` null cells apiece, so the frame is measurable on real boards for the first time. The
shipped read sits `2.843` cells off (`p90` `4.962`) with a `-18.9%` `y` pitch error that is
one-signed in all six groups. The label-free square basis is refused (EXP-130 helps three groups
and costs `fourtris` `0.289` cells), and a four-number correction fitted on
`tetrio-singleplayer` and decided on the `51` held-out boards halves the held-out error from
`2.986` to `1.172` cells with no group harmed and a pre-flight ratio of `0.4379` (EXP-131B; its
predecessor EXP-131 was refused by a unit defect in its own pre-flight, V-360).

**The occupancy number exists, and it is the corpus that supplies it (EXP-132, EXP-133).** Six
clients declared from the owner's measured groups put the same frozen read at `0.371` per-cell F1
(`0.389` on the held-out clients) with `0` exact boards, against `0.756720` on the earlier synthetic
stage population - the population shift costs about `0.39` F1 and every exact board. The captures
themselves still measure only the frame and the refusals: on all `166` the read refuses **no cell at
all**, noted boards included, so the notes cannot yet supervise refusal and "unknown is not empty"
is unimplemented at this checkpoint.

## The latest three checkpoints

1. **2026-12-05 (thirty-two) - the real population is measured, and its frame is repaired.**
   `tools/classify/` and `scripts/bind_real_captures.py` bound `166/166` captures as lattice
   supervision; EXP-129 reads the frame at `2.843` cells, EXP-131B transfers a four-number
   correction to four unseen groups (`2.986` -> `1.172`), EXP-132's six real-match clients put the
   read at `0.371` F1 with no exact board, and EXP-133 finds `0` refused cells on every capture.
2. **2026-12-04 (thirty-one) - the channel is measured, and the floor is not met.** EXP-127's
   frontier is above; `runs/exp127-frontier-r8-job.json` (`passed`, `78.161` s, clean at `2606870`),
   byte-identical to `-r7` and `-r6`.
3. **2026-12-04 (thirty) - a reviewer's record is supervision, and the channel is priced.** The
   owner's amendment to AGENTS rule 1, `scripts/review_labels.py` binding a record to its read, and
   EXP-126's census (`passed`, `0.378` s, clean at `4712f29`; `exp126-insufficient-labels`).

## Next

- **Direction:** the frame repair has no home in the read. `decode_partial` reads the model's own
  `output["lattice"]` and offers no override, and EXP-132's own instrument test shows a resampling
  arm makes the read *worse*, so the next object is a read-side lattice input scored against the
  `2.843`-cell real frame and the `0.371` real-matched F1 - not another corpus arm. Refusal is the
  second gap and goes with it: no slot is ever refused, so an abstention/coverage object is the
  other half of the same card.
- **Defects:** a new defect goes to [BUG_LOG.md](BUG_LOG.md) with symptom, root cause, detection
  class, instrument and a named green run.
- **History:** [CHECKPOINT_LOG.md](CHECKPOINT_LOG.md).

**Gate receipt:** `runs/suite-checkpoint-r9-job.json` (this page's own run; the receipt records the
head it ran at and `git_dirty: false`, and no `src/` or `scripts/` change is committed after it).
Earlier receipts are history: `runs/suite-checkpoint-r4-job.json` passed at `da0683a` before this
pass and is superseded; `-r5` was refused at admission by the host guard (`memory_pressure`, exit
`125`); `-r6` and `-r7` were stopped by a runner restart and are retained as interrupted; `-r8`
failed on two documentation gates (the stale `r4` citation and the stale shipped head) and is
retained as the record of the repair.
