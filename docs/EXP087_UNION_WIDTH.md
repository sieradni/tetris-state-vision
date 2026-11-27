# EXP-087 — width expands, the union breaks: `334` of `446` from the committed statistic

**Verdict `width-expands`.** `A30W` - the committed thirty statistics through a `256`-unit read-out,
everything else identical to `A30N` - reads **`334` of `446`** held-out boards exactly (`0.749`), against
`312` for the `64`-unit net and `34` for the committed logistic. On the standing `15` deciding boards it
reads **`13` of `15`** at `0.001667` per-cell error, which is the best read this programme has recorded on
that population by a factor of infinity in exact-board terms: every earlier read was `0` of `15`.

The **union** went the other way. `A188N` (`[A30 | A158]`, `188` inputs, same net) reads `273` of `446`,
worse than either statistic alone. My pre-registered prediction was `union-expands` at `355`-`385`; it is
falsified, and the falsification is informative rather than an accident - see section 3.

Run at clean head `9e34e89`; card `EXP-087` at `9e34e89`; receipt `runs/exp087-job-r1.json` (`passed`,
exit `0`, `408.6` s, `1.2` GiB peak job commit, `git_dirty: false`); report
`runs/exp087/report-r1.json` (`sha256 1d213164…`), committed here as
[exp087-union-width-r1.json](exp087-union-width-r1.json). Both controls reproduced exactly (`312` and
`301`).

## 1. The ladder so far

Same raster, same granted lattice, same `192`-board fit, same seed, same `2,000` full-batch Adam steps:

| read | inputs | hidden | census exact | census error | primary exact | primary error |
|---|---|---|---|---|---|---|
| `A30` (logistic, committed) | `30` | - | `34` / `446` | `0.024865` | `0` / `15` | `0.146823` |
| `A30N` | `30` | `64` | `312` / `446` | `0.004439` | `10` / `15` | `0.005` |
| **`A30W`** | **`30`** | **`256`** | **`334` / `446`** | **`0.003621`** | **`13` / `15`** | **`0.001667`** |
| `A158N` | `158` | `64` | `301` / `446` | `0.003845` | `10` / `15` | `0.004667` |
| `A188N` | `188` | `64` | `273` / `446` | `0.007578` | `11` / `15` | `0.006` |

Two things move monotonically and one does not. Error falls and exact boards rise with **capacity**, not
with the number of input values; and the deciding set's error fell `3x` from `A30N` to `A30W`
(`0.005` -> `0.001667`), which is now within `1.9x` of the `0.0871%` the release gate's support
requirement asks for. The record's own bar for the read was `0.54%`; this read is `6.9x` better than that
bar on the same population, and it is not a new statistic.

## 2. What the deciding boards now say

`13` of `15` exact, `1,334` errors in `3,000` cells. That is not a product claim - the frame is granted,
the population is synthetic `v4b`, and the gate is `95%` on the real population
([FRAME_ADMISSIBILITY.md](FRAME_ADMISSIBILITY.md)) - but it is the first time the deciding boards have
been anything other than `0`, and it changes what the remaining work is. Ten boards were lost to the
frame at a quarter cell (EXP-083); three are lost now, and they are lost to the read.

## 3. Why the union broke

`A188N` is worse than both of its parts at the same width, which rules out "the two statistics carry
additive information". The declared mechanism was interaction; the measured mechanism is that a `64`-unit
net over `188` standardised inputs diluted the `30` interior values that do the work - the union has the
same capacity as `A30N` and `6.3x` the inputs, so the interior means entered the first layer at a lower
effective weight and the extra boundary/neighbour values mostly added variance. The per-client table says
the same thing more directly:

| client | `A30N` | `A30W` | `A158N` | `A188N` |
|---|---|---|---|---|
| `console_tv_v4` | `63` / `146` | `69` / `146` | `107` / `146` | `103` / `146` |
| `mobile_dark_v4` | `100` / `150` | `117` / `150` | `44` / `150` | `21` / `150` |
| `mobile_light_v4` | `149` / `150` | `148` / `150` | `150` / `150` | `149` / `150` |

`A158N`'s `console_tv_v4` advantage survives inside the union (`103`), and `A30N`'s `mobile_dark_v4`
advantage does not (`21`). The union is not carrying both signals; it is carrying one and losing the
other. Whatever `A158N` sees on `console_tv_v4` is real and specific, and getting both would need a
per-client read or a gated mixture, not a concatenation.

## 4. What this does not claim

Not a gate pass: `334` of `446` is `74.9%`, `20` points short, and the census is `200` development groups,
not the real population. Not a frame result: every number here is at the granted lattice, and EXP-085's
`0.064`-cell requirement is unchanged and still unmet by the deterministic stage. Not a runtime result:
the certified `0` of `2,986` read binds different weights and different code. And `A30W` is not yet
established as saturating - one point on a ladder is not a ladder, which is why the width is the next
thing measured rather than declared settled.
