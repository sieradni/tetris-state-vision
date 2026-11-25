# EXP-055 - the learned validity prior: it is worth what the support rule is worth, and that is `3.4x`, not `6.2x`

**Instrument.** `scripts/exp055_validity_prior.py`, receipt `runs/exp055-prior-job.json` (`passed`,
exit `0`, clean head `4fceb43`, `214.167` s, peak `366.5` MiB, eleven of eleven gates), report
`runs/exp055-prior.json`. It **replaces EXP-054** (`runs/exp054-prior-job.json`, `failed`, exit `1`,
V-287) and reproduces that attempt's four crossings, its `lambda` and its three validation AUCs to
`1e-12`; the `reproduction_of_the_attempt` gate asserts it.

## The question, and the bar it was priced at

The exactness price list measured what state structure is worth inside decoding: the corpus's own
floor invariant moves the `95%` exact per-cell requirement from `0.000244949` to `0.000870657`, a
`3.55x` relaxation, and leaves the gap to the information ceiling's `0.0054` at `6.2x`
(EXP-049, `docs/evidence/exp049-exactness-price/result.json`). EXP-052 then measured that the gap is
not a weak decoder: on the standing reader the priced support decoder repairs **`0` of `416`** errors,
because `91.3%` of them are adjacent to another error and `234` sit on occupied cells - a rule that
only forbids floating components cannot see a supported cluster.

So the recorded next object was the one mechanism the record had priced but never run: a **learned
validity prior** over the board (MODEL_DESIGN S3), trained on played boards and generated
corruptions, entering decoding as `argmax_y [ sum(margins) + lambda*E(y) ]`. Its target was the
`6.2x` the ceiling needs; its floor was the `3.55x` the support rule already delivers.

## The measurement

Same `15` held-out boards, same declared Gaussian-margin reader, same paired draws on all four arms
(`identity`, `support`, `prior`, `shuffled_prior`), `24` draws per board per rate, `20` rates. The
prior is a `16/16/8` `3x3` convolution stack (`5,241` parameters) fitted for `900` steps at batch `64`
on `988` played boards and their declared negations, with `lambda` chosen on the `330`-board
validation split (`0.2` won the declared sweep at `0.0054`).

| arm | `95%` exact crossing | board-clustered interval | gain over identity |
|---|---|---|---|
| `identity` | `0.000262074` | `[0.000158740, 0.000404141]` | `1.000x` |
| `support` | `0.001260731` | `[0.001094287, 0.001611849]` | `4.811x` |
| `prior` | `0.000884007` | `[0.000612369, 0.001132873]` | `3.374x` |
| `shuffled_prior` (control) | `0.000262074` | `[0.000158740, 0.000404141]` | `1.000x` |

**Verdict: `prior-below-support`.** The prior buys `3.374x` over the identity crossing and `0.701x`
the support crossing measured on the same draws in the same run. It is `6.11x` short of the `0.0054`
the target needed and does not even clear the `3.55x` floor the hand-written rule set. At the
ceiling's own error (`0.0054`) the ordering is the same: `identity 0.369`, `prior 0.725`,
`support 0.792` exact boards. The untrained control is indistinguishable from identity, so everything
the trained arm has comes from the fit - and what it has is worth less than the rule it was meant to
beat.

Two readings have to be kept apart, and both say the same thing:

- **paired, within this run**: `0.000884 / 0.001261 = 0.701x`. This is the decisive number, because
  the arms share the draws, the boards and the reader.
- **against the record**: `0.000884 / 0.000870657 = 1.015x` - the prior is worth what support was
  already measured to be worth, and no more.

The second reading is available only because this run's support crossing (`0.001261`) sits `1.45x`
above EXP-049's (`0.000870657`). That is not a disagreement about the decoder: the run uses `24` of
the same standard draws instead of `120`, and the whole curve shifts up by about `1.5` points
consistently at every rate (e.g. support at `0.0005`: `0.986` here, `0.972` in EXP-049; at `0.002`:
`0.914` here, `0.891` there). The crossing is where that curve is flattest, so the shift is amplified
there. `reproduction` gates the two arms against declared tolerances
(`identity` in `[0.0002, 0.0003]`, `support` in `[0.0006, 0.0013]`) and both pass; the interval on
this run's support crossing does not contain EXP-049's, which is the honest statement of the
difference.

## Why it fell short, in the terms the audits left

The prior was trained to separate played boards from three corruption families, and it learns that
well: validation AUC `0.961106` (`flips`), `0.985066` (`floating`), `0.935393` (`cluster`). But a
score that separates *real* from *corrupted* is not a score that separates *correct* from *decoded*.
The support rule is exact at the one property both learn - floating components are not reachable -
and the prior's advantage could only come from the shapes support cannot name. Two things bound it:

1. **The errors do not look like the negatives.** EXP-052 measured the reader's errors as clusters on
   occupied cells. A cluster of occupancy errors inside a stack is, by construction, a *plausible*
   board; the prior's own hardest family is exactly the one that resembles it, and it scores `0.935`
   there against `0.985` on floating components.
2. **The decoder cannot cross the gap.** The hill climb flips one cell per sweep, at most `12`
   sweeps, and each move must improve the joint score: at `lambda = 0.2` a single flip has to pay for
   its own margin, and most of a wrong cluster's cells are confidently wrong. EXP-052 measured the
   incumbent's clusters at up to `43` cells, so a bounded single-cell climb is structurally unable to
   undo the error shapes the audits measured. That is a compute bound, and it is declared in the
   report's limits rather than discovered later.

Both mechanisms of the wall protocol are now measured on the same population and the same currency:
the support rule (`3.55x` on record, `4.81x` in this run) and the learned board prior (`3.37x`). Both
are far below the `6.2x` the release gate needs, and the second does not beat the first.

## What this decides, and what it does not

- **Decides**: a learned prior over *static board structure* is not the missing term for exactness at
  this error level. MODEL_DESIGN S3's own kill criterion fires: no gain over the structural rule, so
  the prior is dropped from the decoding path and kept as a diagnostic.
- **Does not decide**: the capacity side. EXP-053 measured that the `240`/`1,024` baseline is not
  converged (development accuracy falls `11.6` points from a step-`512` peak, `z = -14.64`), so the
  `240` point of the capacity ladder is not a capacity point and the ladder has to be re-derived from
  a converged fit. That is the recorded next object and it is a fitting question, not a decoding one.
- **Named fallback, not silently taken**: the release gate as written needs `0.087%` per-cell error
  with structure, and neither structure mechanism reaches it. The honest middle is the owner's
  re-scope (column heights or a coarse state, DIRECTION section 0.6 / PLAN's coverage product), which
  is a goal change and therefore not this card's to make.

## Limits

- The reader is the declared Gaussian-margin instrument, not a checkpoint. This prices what structure
  can buy, not what the incumbent's own logits would give.
- `24` draws per board per rate, not `120`: enough for the paired comparison, not for reproducing
  EXP-049's absolute crossing, and the report says so at the point where it matters.
- One trained prior, one architecture, one seed, one `lambda` band; no seed spread and no re-tune
  after the crossings were read.
- The prior's label is structural plausibility from played boards and three declared corruption
  families; reachability beyond support (piece order, 7-bag) is not in it.
- No arm here is a product path.

## Reproduce

```
.venv/Scripts/python.exe scripts/run_bounded.py --memory-mib 2048 --wall-seconds 1800 \
  --work-items 28800 --threads 1 --receipt runs/exp055-prior-job.json -- \
  ".venv/Scripts/python.exe" scripts/exp055_validity_prior.py \
  --output runs/exp055-prior.json --receipt runs/exp055-prior-job.json
.venv/Scripts/python.exe scripts/exp055_aggregate.py --check
```

Receipts: `runs/exp055-prior.json`; aggregate `docs/evidence/exp055-validity-prior/result.json`;
replaced instrument EXP-054 (`runs/exp054-prior.json`, `failed`, V-287).
**Receipt:** `runs/exp055-prior-job.json`; the closing suite is cited in the checkpoint.
