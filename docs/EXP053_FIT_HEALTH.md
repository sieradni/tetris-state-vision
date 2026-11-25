# EXP-053 - the fit-health audit: the residual is the corpus's, and one baseline is not converged

**Question.** EXP-052 prices the readers; it cannot say whether a reader's per-cell error is the
budget's fault, the fit's, or the held-out corpus's. That distinction decides what the next card even
is: a decoding card if the fit is healthy, a fitting card if it is not. This audit measures it from
the runs' own committed artifacts.

**Instrument.** `scripts/exp053_fit_health.py`, receipt `runs/exp053-health-job.json` (`passed`,
exit `0`, `167.160` s, clean head `31056af`), report `runs/exp053-health.json`, card `EXP-053`
(replaces EXP-051, V-286). Two committed fits (`runs/exp026-fit`, the standing reader;
`runs/exp044-d240-fit`, the stage-lattice baseline), `36` training cases and `15` held-out boards
each, one own-lattice forward a board, plus the runs' committed `evaluations.jsonl` - a real
evaluation every `128` steps over `24` development images and the training branch. All seven gates
green.

## Mix versus held-out

| fit | mix per-cell (36 cases) | held-out per-cell (15 boards) | gap | price at the requirement |
|---|---|---|---|---|
| `incumbent-m2-192-1024` | `0.052222` | `0.138667` | `2.66x` | `159.3x` |
| `d240-1024` | `0.113333` | `0.162` | `1.43x` | `186.1x` |

## The trajectory, and the finding

| fit | development accuracy | peak | last | drop from peak | z of the last delta |
|---|---|---|---|---|---|
| `incumbent-m2-192-1024` | `0.841944 -> 0.862778` | `0.878611` @ `384` | `0.862778` | `-0.015833` | `+1.73` |
| `d240-1024` | `0.755556 -> 0.707778` | `0.823889` @ `512` | `0.707778` | `-0.116111` | `-14.64` |

The `240`/`1,024` checkpoint **gets worse over its budget**: development accuracy peaks at `0.8239`
at step `512` and falls `11.6` points to `0.7078` by step `1024`, at `14.6` standard errors. Its
training-population error (`11.33%`) is only `1.43x` below its held-out error (`16.2%`), so it does
not fit its own mix well either. That checkpoint is not a converged reader, and the `11.77%` stage
read attributed to it (EXP-049's grid point, reproduced by EXP-052) is a property of an unstable
fit, not of the architecture's capacity. Any capacity or width conclusion that rested on it has to be
re-derived from a converged run before it is quoted again.

The standing reader is the opposite: flat across its budget (`-1.6` points from a peak it reached at
step `384`, `1.7` standard errors on the last delta), mix error `2.66x` below its held-out error.
Verdicts: `corpus-limited` for the incumbent, `overfitting` for `d240-1024`.

## Calibration

Expected calibration error on the held-out logits is `0.0547` for the incumbent and `0.1333` for
`d240-1024`, against a held-out occupancy base rate of `0.1933`. The standing reader's probabilities
are within a factor the curve can live with; the baseline's are not. A nominal per-cell error from a
miscalibrated head does not sit where its crossing does, which is a second reason its `11.77%` is not
a quotable capacity number.

## What this decides

1. **The residual is not the fit for the standing reader.** Its curve is flat, its mix error is well
   below its held-out error, and its held-out error is the corpus's. More steps on that architecture
   will not reach `0.000871`; a decoder or a different reader is required.
2. **The programme's own baseline is disqualified as a capacity estimate.** `d240-1024` overfits its
   budget, so the width and capacity ladder that used it as its `240` point is measuring a
   regression, not a ceiling.
3. **The next card is a decoding card, and its bar is measured.** The incumbent's `91.3%`-clustered
   error (EXP-052) is what a learned validity prior has to catch; the fit side is not where the
   `6.2x` lives.

## Limits

- One forward a board, no stage read, no constraint; this audit prices the fit, not a decoder.
- The mix is the declared training population (`12` groups by `3` views), not the exact per-step draw
  sequence, so `mix error` evaluates the corpus rather than the steps themselves.
- The trajectory is the run's committed development probe (`24` images), a different population from
  the `15` held-out boards; the two are reported separately and never averaged.
- The standard error treats `images x 200` as the cell count - an upper bound, so a lower bound on the
  error, which is the honest direction for a significance claim.

Receipts: `runs/exp053-health.json`; aggregate `docs/evidence/exp053-fit-health/result.json`;
replaced instrument EXP-051 (`runs/exp051-health.json`, V-286).
