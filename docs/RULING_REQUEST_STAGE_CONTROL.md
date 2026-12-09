# Ruling request - which control may authorize a fit-changing experiment, when the stage control is read-dependent

**Why this is a request and not an experiment.** EXP-103 was authorized on the condition that it reproduce the
stage control `34/446`. It read `42`, and
[the adjudication](EXP103_ADJUDICATION.md) shows why no refit can do better: the stage arm is the scored read
counted at the stage lattice, so it is a property of the reader, and every committed `34`
since EXP-083 was the same `192`-board read counted again. The enlarged fit measured `398` of
`444` at `0.000968` (`+83` against the committed decode's `315` at
`0.003502`) but under a control chosen after that number was known, so the record holds it as
`read103b-unadmitted`. **Settled 2026-11-29:** the control is the frozen-read refit (Option C, which needs no
approval because it is stricter) and the size is a **card parameter** under the decision rights in
[AGENTS.md](../AGENTS.md) - the card declares its own size and ceiling and no signature is sought for the
size. `EXP-111` is the first card to use the settlement, at `1,024` groups.

## Why this was put to the owner, and how it was settled

The first version of this page rested the ask on a general claim - only the owner can say which control authorizes
the next enlargement - which reads as though the ruler a verdict is judged against were the open question. That
overstates what is open: the technical half is already settled arithmetic. The stage arm is
`apply_mlp` at the stage lattice, so it conditions on the read - `34` at the committed `192` boards and `42` at
the enlarged `1,535` - and no choice of control can make a refit reproduce `34`.

The binding reason is the **scope of the authorization that commissioned EXP-103**. That authorization priced one
enlargement at `8.0x` - `512` of the training split's `6,912` groups - under the stage control. B.1 and B.2 are
`16x` and `32x`, so an agent that re-registered a better control at either size would be spending outside the
authorization it was given, whatever the control's merits. The control clause **was** the owner's because it was a term
of the owner's grant, not because the ruler was unknowable; the settlement of 2026-11-29 now makes it a card
parameter.

Two consequences follow, and they are stated here rather than left implied:

- **Option C needs no approval.** A frozen-read refit that must read `34` and `301` of `446` before the treatment
  is scored is a *stricter* control than the mandate, not a replacement for it, so it can be written into a card
  and pre-registered before any fit - which is exactly what EXP-103b did not do. It is an agent-side instrument.
- **Option C rescues nothing retroactively and lifts no mandate.** `read103b-unadmitted` stays as adjudicated:
  that pass chose its control after the measurement was known, and a better control added afterwards cannot make
  it pre-registered. Option C also does not lift the `8.0x` limit - a run above `512` groups still needs the
  size decision below.

**Settled 2026-11-29.** The owner answered that the authorization was already given, that resources do not
restrict how long or how large an experiment may be (`COMPUTE.md` section 4: "The limits exist so work can
run long"), and that the size is a card parameter - recorded as the decision rights in `AGENTS.md`. The
options below are therefore prices for a card, not choices awaiting a signature: the census construction is
approved, the frozen-read control needs no approval because it is stricter, and the card that supersedes
EXP-103b declares its own size and ceiling.

## How every price below is computed

One chain, and every figure in this document is a stage of it:

**groups -> board cap -> cells -> seconds -> declared ceiling -> cache footprint.**

These are the ruling's prices, not a suite result: the record's spend gate is
`runs/exp104-suite-r8-job.json` at `7d19cbb`, with `runs/exp104-suite-r9-job.json` at `83b1d5d`
covering the commits between that run and this text.

- **Board cap** = `3 x groups`: the fit builder takes at most three views per training group, so this is the most
  it may build. It is a *declared cap*, never a population.
- **Cells** = `board cap x 200`: `200` is the granted lattice's cell count (`channel.CELLS`).
- **Seconds** = `board cap x 0.1161` (features) + `board cap x 0.3447` (fit) + `234.9` (census pass
  and decode). All three rates are measured, and both per-board rates are published at the precision the price
  uses, so the multiplication reproduces the printed seconds exactly.
- **Declared ceiling** = the smallest `300`-second multiple at or above the total. It is a cap, and it is labelled
  as one everywhere it appears.
- **Cache** = `cells x 158 features x 8 bytes` (`float64`, the dtype the committed read cache uses) and
  `cells x 158 x 4` for `float32`.

Sources: features `0.1161` s/board (`runs/exp103b-probe-job.json`, `24` boards), fit `0.3447` s/board
(`runs/exp103b-score-r1-job.json`, `1,535` boards), census `234.9` s
(`runs/exp103-score-r2-job.json`).

**Declared cap and measured population are different numbers and are never printed as one.** At `512` groups the
cap was `1,536` boards (`307,200` cells) and the population
actually kept was `1,535` boards (`307,000` cells): one view of
the `1,536` had an incomplete granted lattice and was dropped, exactly as the committed builder drops such views.
Applied to the two candidate sizes, the same drop projects `3,070` boards
at `1,024` groups and `6,140` at `2,048`. Those projections are not prices:
every second and every byte below is computed on the **cap**, the larger number, so a population that comes in
under it cannot exceed the ceiling.

| groups | board cap | cells | seconds (features + fit + census) | declared ceiling | cache MiB (`float64` / `float32`) |
|---|---|---|---|---|---|
| `1,024` groups | `3,072` (cap) | `614,400` | `356.66` + `1058.92` + `234.9` = **`1650.48`** | `1800` | `740.6` / `370.3` |
| `2,048` groups | `6,144` (cap) | `1,228,800` | `713.32` + `2117.84` + `234.9` = **`3066.06`** | `3300` | `1481.2` / `740.6` |

`runs/_exp103_repair.py` recomputes this table and raises if any row's `board cap x 200` disagrees with its
cell count; `tests/test_ruling_arithmetic.py` enforces the same relation, and the rest of the chain, inside the
suite.

## Option A - keep the stage control as the mandate, and enlarge anyway

Not possible, and worth naming so it is not attempted: at `1,024` groups the enlarged reader would be fitted on at
most `3,072` boards (`614,400` cells), and the stage arm would report whatever
that reader makes of the stage lattice - some number other than `34`. **Cost: the experiment
is unrunnable as specified**, so its cost is zero and the enlargement question stays closed.

## Option B - authorize the census-construction control for read-changing arms

The control that cannot move: `446` census boards built, `444` reachable, `2` unsupported truths, asserted before
any arm is scored. Evidence it is a real control: it is the construction EXP-083 through EXP-102b used, it failed
nothing in the enlarged pass, and it is the only admitted quantity in the record that does not depend on which
reader is fitted. Its weakness, stated plainly: it does not test the read at all, so a silently mis-wired read
would still pass it.

- **B.1 - `1,024` groups** (`16x` the committed read's boards): board cap
  `3,072`, cells `614,400`, seconds `356.66` +
  `1058.92` + `234.9` = **`1650.48`**, declared ceiling
  **`1800` s**, cache **`740.6` MiB** (`float64`) or
  **`370.3` MiB** (`float32`). Asks whether the curve is still climbing past `8x`.
- **B.2 - `2,048` groups** (`32x`): board cap `6,144`, cells
  `1,228,800`, seconds `713.32` + `2117.84` + `234.9` =
  **`3066.06`**, declared ceiling **`3300` s**, cache
  **`1481.2` MiB** (`float64`) or **`740.6` MiB** (`float32`, which is what
  keeps it inside the retained-bytes profile the committed caches are sized to).

## Option C - name a frozen-read control that reproduces by construction

Refit the **committed** `192`-board read from `runs/exp094/cache/read.npz` inside every run and require its stage
arm to read `34` and its granted arm to read the committed `301` of `446` before the
enlarged read is scored. This reproduces by construction, it exercises the census build, the stage lattice, the
feature path and the counts pipeline, and it is independent of the treatment. It does not verify the enlarged
reader's own wiring - nothing can without a second fit - but it makes the protocol failure loud instead of silent.

- Cost: the committed read's refit is `70` s in EXP-102's own measurement and one extra census stage pass is
  `117.5` s, so the control adds about **`187` s** to a run, on top of the option it
  guards. It composes with either size in Option B.

**This option needs no approval.** It is stricter than the mandate rather than a substitute for it, so it can
be pre-registered inside the card of whichever enlargement is licensed. It cannot repair `read103b-unadmitted`
retroactively, and it does not lift the `8.0x` limit: a fit above `512` groups is a **card decision** that
declares its own size and ceiling under the decision rights (settled 2026-11-29), so no signature is sought for
the size.

## What each option costs the programme

- **Option A** closes the enlargement lever by specification: the measured `+83` stands unadmitted
  and the per-cell gap (`0.000968` against the required `0.000871`) has no licensed
  lever left.
- **Option B** licenses one more enlargement at a declared cap. The `512`-group measurement is the prior; the
  question it answers is whether per-cell error follows the board count down.
- **Option C** is the cheapest of the three and composes with B. It converts the failure mode that voided EXP-103
  into an automatic refusal. It also needs no approval of its own: the enlargement is licensed by
  the decision rights and its size is the card's to declare, and this control rides on either size.

No fit is launched under this request. The `166` captures (`0/166` admissible) and the product-frame ruling are
untouched, and nothing here changes the ruling those two await.
