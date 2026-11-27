# EXP-086 — the read-out was the ceiling: the committed thirty statistics read `312` of `446`

**Verdict `readout-carries`.** The card's expected outcome was `features-carry` with `A30N` between
`120` and `230` of `446`. The measured value is **`312` of `446`** (`0.699552`), **eleven boards better
than `A158N`'s `301`**, and the prediction is falsified in the strongest available direction: EXP-083's
gain was never the richer statistic. It was the non-linear read-out, and the committed thirty statistics
- unchanged, byte-for-byte, no new pixels - carry it.

Run at clean head `9ee70fd`; card `EXP-086` at `92e9458` with its instrument at `e8990b4`; receipt
`runs/exp086-job-r1.json` (`passed`, exit `0`, `206.8` s, `2.1` GiB peak job commit, `git_dirty: false`);
report `runs/exp086/report-r1.json` (`sha256 802472e6…`), committed here as
[exp086-attribution-r1.json](exp086-attribution-r1.json).

## 1. The result

| arm | statistic | census exact | census error | F1 |
|---|---|---|---|---|
| `A30` (EXP-083, committed logistic) | `30` | `34` / `446` (`0.0762`) | `0.024865` | `0.974763` |
| **`A30N` (this pass)** | **`30`** | **`312` / `446` (`0.699552`)** | **`0.004439`** | **`0.989430`** |
| `A158N` (EXP-083 winner) | `158` | `301` / `446` (`0.674888`) | `0.003845` | `0.990727` |

Control: `A158N` reproduced `301` of `446` exactly, against the `301` the card required.

On the standing `15` deciding boards both network arms read `10 / 15` (`A30N` error `0.005`,
`A158N` `0.004667`) - the same board count, so the census is carrying the distinction rather than the
deciding set.

## 2. What this says about the record's premise

`0.54%` was derived from thirty statistics through a **ridge-regularised logistic regression**. That
number has been used since M48 as "the information ceiling for any per-cell read of these pixels", and
twenty-odd arms have been reasoned about against it. With the statistic held identical and only the
estimator changed, per-cell error falls from `0.024865` to `0.004439` - **`5.6x`** - and the exact-board
count on held-out clients rises from `34` to `312` of `446` - **`9.2x`**.

So the premise was a **read-out artefact**, not an information bound. The pixels were always enough to
read most boards exactly; what they were not enough for was the *linear* read that the record used to
measure them. Every "the channel is exhausted" argument built on `0.54%` inherits that error, including
the one this programme used to justify rebuilding the reader as an inverse-graphics model.

## 3. The complementarity, which is the interesting part

Per client, the two arms invert:

| client | `A30N` exact | `A158N` exact |
|---|---|---|
| `console_tv_v4` | `63` / `146` | `107` / `146` |
| `mobile_dark_v4` | `100` / `150` | `44` / `150` |
| `mobile_light_v4` | `149` / `150` | `150` / `150` |

`A158N` wins `console_tv_v4` by `44` boards; `A30N` wins `mobile_dark_v4` by `56`. Each arm has a client
where the other is far behind, which is what complementary information looks like: the `3x3` interior
means and the boundary-step/neighbour features are not the same read of the cell, and the network given
`30` values uses them better than the network given `158` uses those plus the rest. A read over the union
(`188` values) is therefore expected to beat both, and is the natural next measurement.

Note also that `A158N` has the *lower* per-cell error while losing on exact boards. Exactness is not a
monotone function of mean error on these populations: a read that spreads a little error over many boards
loses more exact boards than a read that concentrates slightly more error on few. Any future card that
optimises per-cell error alone is optimising the wrong statistic for this gate.

## 4. What this does not claim

It does not say the gate is close. `312` of `446` is `30` points short of `95%`, and `0.004439` is still
`5.1x` the `0.0871%` support requirement. It does not touch EXP-085's frame requirement (`0.064` cells),
which is measured at the granted lattice and applies to every read here unchanged. And it does not
re-price the certified `0` of `2,986` runtime read, which binds different weights:
[FRAME_ADMISSIBILITY.md](FRAME_ADMISSIBILITY.md) still records no admissible product frame.

What has changed is where the next increment comes from. It is not more pixels, more labels or a new
corpus; it is the estimator and the read-out, both of which are cheap, and both of which the record
stopped varying after M48.
