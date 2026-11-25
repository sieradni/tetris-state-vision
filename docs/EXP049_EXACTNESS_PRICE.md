# EXP-049 — the exactness price list: what per-cell error the release gate needs

**Verdict: `support-short`.** The release gate (95% of boards exact) needs a per-cell error of
**`0.0245%` with no structure** and **`0.0871%` with the strongest constraint the corpus itself
guarantees**, a relaxation of **`3.55x`**. The best per-cell read anyone has measured out of these
pixels is **`0.54%`** (M48 at the true lattice), which is **`6.2x`** above the structural
requirement; the incumbent reader at a granted lattice is `49x` above it; the current `240`/`1,024`
baseline is `135x` above it. All seven gates are green and the registered prediction held to its
clauses.

## What was measured

One instrument, no model, no forward pass, no training. The labels are the committed sampler's own
targets on the `15` held-out development boards of EXP-046's trial (`3` clients, `15` distinct pixel
digests, every board with known cells, `2,986` scored cells). A Gaussian margin is drawn per cell -
`N(+mu, s)` on occupied truth, `N(-mu, s)` on empty truth, `mu = s*Phi^-1(e)` - so the per-cell error
rate is exactly `e`; the same standard draws are scaled to every rate, which makes the sweep a paired
titration rather than `25` independent experiments. Three decoders read that same margin field:

| decoder | rule |
|---|---|
| `identity` | `margin > 0` - the reader's own `0.0` crossing |
| `support` | maximum likelihood under **every 4-connected component of occupied cells touches the floor** - the invariant `corpus_validity.support_stats` enforces and `corpus_audit` fails |
| `prefix` | EXP-035's per-column prefix decoder, the **wrong-constraint control** |

## The curve (width `1.0`)

| per-cell error | `identity` | `support` | product `(1-e)^n` |
|---|---|---|---|
| `0.0001` | `0.983` | `0.995` | `0.980` |
| `0.00025` | `0.953` | `0.986` | `0.951` |
| `0.0005` | `0.901` | `0.972` | `0.905` |
| `0.001` | `0.818` | `0.946` | `0.819` |
| `0.0026` | `0.587` | `0.866` | `0.594` |
| `0.0054` | `0.338` | `0.746` | `0.339` |
| `0.0075` | `0.222` | `0.667` | `0.222` |
| `0.01` | `0.130` | `0.586` | `0.134` |
| `0.02` | `0.012` | `0.348` | `0.018` |
| `0.0427` | `0.0006` | `0.117` | `0.00016` |
| `0.063` | `0.0` | `0.054` | `2e-6` |
| `0.117667` | `0.0` | `0.004` | `0.0` |

The first two columns are the measurement; the third is EXACTNESS_ARITHMETIC's independence
assumption. It reproduces the `identity` arm at **every** point to within `0.001`, so the product is
not an approximation here - it is the measured law of this population, and the arithmetic note's
`0.026%` is vindicated rather than replaced.

## The crossings

| arm | width `1.0` | clustered 95% interval | width `3.0` |
|---|---|---|---|
| `identity` | `0.000244949` | `[0.000211110, 0.000289752]` | `0.000272703` |
| `support` | `0.000870657` | `[0.000721040, 0.001087281]` | `0.001037888` |
| `prefix` | none | - | none |

`identity`'s crossing is the analytic `0.026%` to two significant figures. `support`'s is `3.55x`
higher (width `1.0`) and `3.81x` higher (width `3.0`), on independent margin shapes. The prefix
control never reaches `95%` at any rate, and at zero noise it reproduces only `1` of `15` boards -
every other board carries a covered hole, so a column prefix cannot represent it. That is the
measurement EXP-035 lacked: its `0` exact boards were a property of the decoder, not of structure.

## What this settles

1. **The release gate is a per-cell accuracy problem, and structure is a robustness gain.** The floor
   invariant is worth `2.2x` in exact boards at the information ceiling's error and `211x` at the
   incumbent's granted error - but in the currency the gate is written in it is worth only `3.55x`,
   because the gate lives at `<= 0.09%`, where a single wrong cell kills a board and a constraint that
   only sees floats has almost nothing to catch.
2. **No measured read is within one order of magnitude.** `0.0054 / 0.000871 = 6.2x` for the best read
   anyone has produced (a fixed statistic at the *true* lattice), `49x` for the best learned read at a
   granted lattice, `135x` for the current baseline. The gap the programme has been closing by
   hundredths of F1 is two orders of magnitude wide in the metric the goal is written in.
3. **The `0.026%` figure should not be used as a target.** It prices a reader with no decoder at all.
   The honest target is `0.087%` with the floor invariant, and it will move again for any stronger
   constraint - which is exactly why the curve, not a constant, is the deliverable.
4. **The floor constraint is exhausted at the gate.** It is the *weakest* true constraint (holes are
   legal, so a board only fails it by floating material). What remains is a constraint that uses the
   piece structure - a learned validity prior over reachable boards (MODEL_DESIGN S3) - and it must be
   priced by this same curve before it is trusted.

## Limits

Synthetic generators only; one population of `15` held-out boards; one raster per board; two declared
margin shapes; one constraint family and one wrong-constraint control. The margin model is the
instrument's assumption: a real reader's errors are not Gaussian in log-odds, and its errors cluster
spatially, which this model does not reproduce - so the measured crossing is a *ceiling* on what
structure can buy, not an estimate of a specific checkpoint's exactness. The decoders are measurement
instruments: no `support` or `prefix` decoder is a product path. And `15` boards cannot resolve a
`95%` rate directly (`14/15 = 93.3%` fails), which is why the crossing is interpolated from
`1,800` Monte Carlo samples a point and carries a board-clustered interval rather than being read off
a board count.

## Cost

`270,000` decodes in `61.566` s at `1,024` MiB and one thread; peak job commit `282.3` MiB; disk
`71` KiB (one report). No checkpoint, no fit, no snapshot.

## Receipts

- Card: `docs/EXPERIMENT_CARDS.md`, `## EXP-049` (registered at `80e7f5c`, grid addendum at `24205d1`)
- Instrument: `runs/exp049-price.json`, receipt `runs/exp049-price-r2-job.json` (clean head `24205d1`)
- Replaced instruments, retained: `runs/exp047-price.json` (V-282), `runs/exp048-price.json` (V-283),
  `runs/exp049-price-job.json` (the failed first admission, grid omission)
- Aggregate: `docs/evidence/exp049-exactness-price/result.json`

## Next object

The second mechanism of the wall protocol: **a learned validity prior over reachable boards**, priced
by this curve. Its bar is `support`'s crossing raised by at least `6.2x` - the gap to the information
ceiling - because anything less still needs a per-cell read better than any measured. If it cannot
move the crossing into the ceiling's reach, the release gate as written is information-limited on this
architecture family and the deliverable changes to the coverage product plus a re-scoped output, which
is DIRECTION section 1's declared fallback and not a new direction.
