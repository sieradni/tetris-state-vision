# Contributor handoff - current state

Status: **2026-12-04**, shipped head `3b64a37`. This page is the entry point: the state, the gate,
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

## The latest three checkpoints

1. **2026-12-04 (thirty-one) - the channel is measured, and the floor is not met.** EXP-127's
   frontier is above; `runs/exp127-frontier-r8-job.json` (`passed`, `78.161` s, clean at `2606870`),
   byte-identical to `-r7` and `-r6`.
2. **2026-12-04 (thirty) - a reviewer's record is supervision, and the channel is priced.** The
   owner's amendment to AGENTS rule 1, `scripts/review_labels.py` binding a record to its read, and
   EXP-126's census (`passed`, `0.378` s, clean at `4712f29`; `exp126-insufficient-labels`).
3. **2026-12-03 (twenty-nine) - the console starts with one command, and a launch keeps its cap.**
   `tools/viewer/server.py` starts with no flag; `scripts/launch_budget.py` prices each distinct
   argv token once, and the same launch fell from `8.6` s to `1.57` s.

## Next

- **Direction:** no accuracy card on this read family is admitted without the owner's per-client
  column-`4` refit; otherwise the deliverable is the readable read
  ([DIRECTION.md](DIRECTION.md) addendum seventy-nine, [PLAN.md](PLAN.md)). That fork is recorded as
  the owner's choice, not deferred: the readable read is the owner's 2026-12-02 deliverable, and the
  refit is unstarted until the owner funds it.
- **Defects:** a new defect goes to [BUG_LOG.md](BUG_LOG.md) with symptom, root cause, detection
  class, instrument and a named green run.
- **History:** [CHECKPOINT_LOG.md](CHECKPOINT_LOG.md).

**Gate receipt:** `runs/suite-checkpoint-r4-job.json` at `da0683a` (`passed`, exit `0`, `3,485` tests
`OK` with two skipped, `328.360` s test clock, peak job commit `950,562,816` B under the declared
`2,048` MiB, `git_dirty: false`). This receipt proves the **committed** head `da0683a` and nothing
later: no `src/` or `scripts/` change is committed after it. It does not prove this working tree,
which carries the uncommitted W1-W4 pass, `scripts/record_cluster_addendum.py` included.
(`runs/suite-checkpoint-r5-job.json` was refused at admission by the host guard, `memory_pressure`,
exit `125`, and is retained.)

**The working tree's own suite:** the uncommitted pass was run green on 2026-12-04 at `3b64a37` with
`git_dirty: true` - `runs/suite-space-handoff-r8-job.json` (`passed`, exit `0`, `3,488` tests `OK`,
`369.711` s wall, peak job commit `931,483,648` B under the declared `1,200` MiB) - after
`runs/suite-space-handoff-r1..r6-job.json` were stopped by host OS-commit pressure
(`memory_pressure`, exit `125`, no test failure seen) and `-r7` was refused for a relative child path
(V-030). A clean gate re-issues at the commit that lands the pass, and this citation moves to that
receipt then.
