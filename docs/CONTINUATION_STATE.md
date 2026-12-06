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

**The frame repair has a home in the read (EXP-134).** `ImageParser.parse_image(..., lattice=...)`
hands a measured box to the sampling itself, so the read's largest measured error term is an input
rather than a pixel resample and EXP-132's refused instrument no longer exists in the path. At
EXP-132's six declared real-match clients the same frozen read reads `0.371085` per-cell F1 at its
own frame, `0.506048` at EXP-131B's four-number correction and `0.520356` at the renderer's exact
frame over `240` boards (`0.388668` / `0.488673` / `0.438463` on the `120` held-out-client boards),
the opposite correction reads `0.356968`, and every registered arm reads `0` exact boards. The
exact frame is *worse* than the corrected one on the held-out clients and collapses
`realmatch_fourwide` (`0.066866` against its own `0.318104`), so the read prefers the box its
training distribution had. The card's abstention half is refused: the shipped margin anti-ranks the
read's own errors (median per-board AUROC `0.142212`), so "unknown is not empty" still has no
instrument and needs a refusal head with its own signal.

**The occupancy number exists, and it is the corpus that supplies it (EXP-132, EXP-133).** Six
clients declared from the owner's measured groups put the same frozen read at `0.371` per-cell F1
(`0.389` on the held-out clients) with `0` exact boards, against `0.756720` on the earlier synthetic
stage population - the population shift costs about `0.39` F1 and every exact board. The captures
themselves still measure only the frame and the refusals: on all `166` the read refuses **no cell at
all**, noted boards included, so the notes cannot yet supervise refusal and "unknown is not empty"
is unimplemented at this checkpoint.

## The latest three checkpoints

1. **2026-12-05 (thirty-three) - the frame is a read input, and abstention has no signal.** A
   granted lattice reaches the frozen model's sampling (`runtime.granted_tensor`, `read_cells`,
   `cell_read`), the `own` arm reproduces EXP-132 to `0.0`, the transferred correction buys
   `+0.100004` on the held-out clients, the exact frame only `+0.049795` and the opposite one
   `-0.031701`, and the abstention half is refused on an inverted AUROC (`0.142212`).
2. **2026-12-05 (thirty-two) - the real population is measured, and its frame is repaired.**
   `tools/classify/` and `scripts/bind_real_captures.py` bound `166/166` captures as lattice
   supervision; EXP-129 reads the frame at `2.843` cells, EXP-131B transfers a four-number
   correction to four unseen groups (`2.986` -> `1.172`), EXP-132's six real-match clients put the
   read at `0.371` F1 with no exact board, and EXP-133 finds `0` refused cells on every capture.
3. **2026-12-04 (thirty-one) - the channel is measured, and the floor is not met.** EXP-127's
   frontier is above; `runs/exp127-frontier-r8-job.json` (`passed`, `78.161` s, clean at `2606870`),
   byte-identical to `-r7` and `-r6`.

## Next

- **Direction:** the frame is an input, so the object that can move the read is the **occupancy head
  at the corrected frame**, scored against its own measured ceiling `0.862637` (EXP-040) and the
  read it replaces (`0.371085` own frame, `0.506048` corrected, `0` exact boards, EXP-134); the
  release-gate arithmetic of [EXACTNESS_ARITHMETIC.md](EXACTNESS_ARITHMETIC.md) still prices a
  head that cannot reach `0.026%` per-cell error. Refusal is the second gap and it is now a
  measured refusal of this margin, not a hypothesis: a refusal head needs its own signal
  (`0.142212` AUROC is inverted), and the `166` captures cannot supervise it.
- **Do not** read RMS frame error as the objective: the exact frame is worse than the transferred
  correction on the held-out clients and collapses one of them. Any claim that a frame repair is
  monotone waits on the `fourwide` mechanism.
- **Defects:** a new defect goes to [BUG_LOG.md](BUG_LOG.md) with symptom, root cause, detection
  class, instrument and a named green run.
- **History:** [CHECKPOINT_LOG.md](CHECKPOINT_LOG.md).

**Gate receipt:** `runs/suite-checkpoint-r12-job.json` (this page's own run; the receipt records the
head it ran at and `git_dirty: false`, and no `src/` or `scripts/` change is committed after it).
Earlier receipts are history: `runs/suite-checkpoint-r11-job.json` failed on the leakage guard's
vocabulary alone (a new docstring used a guarded word inside the slice that test scans) and is
retained as the record of the repair; `runs/suite-checkpoint-r10-job.json` failed on two gates this pass
then repaired (the forward-signature contract, kept at pixels-and-validity by giving the granted
frame its own entry point, and the source catalogue a new script moves) and is retained as the
record of the repair; `runs/suite-checkpoint-r9-job.json` passed at `6df1b2a` before this pass
and is superseded; `-r5` was refused at admission by the host guard (`memory_pressure`, exit
`125`); `-r6` and `-r7` were stopped by a runner restart and are retained as interrupted; `-r8`
failed on two documentation gates (the stale `r4` citation and the stale shipped head) and is
retained as the record of the repair.
