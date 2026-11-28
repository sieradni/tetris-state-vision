# EXP-101 — prediction against observation is refused, and with it every ranking of the alphabet

**Verdict `pixel-refused`, control reproduced exactly.** Choosing among all `1536` rows of EXP-096's
alphabet by the board's own pixels at each candidate's own cells - the mean per-cell evidence on the
candidate's predicted-occupied cells minus the same mean on its predicted-empty cells, with the reader's
logits used only through their sign at zero - read **`2` of `446`** exact boards at
`8.840716` cells, against the stage's `34` at `1.954009` and the granted lattice's
`301` at `0.000000`. It lands `32` boards below the stage and leaves the far population untouched: `2` of its exact boards are near and `0` far, against a set that carries `38` exact candidates in the far population alone.

The bars were fixed before the run from committed numbers only: EXP-096's truth-chosen `195`
gives `161` boards of headroom over the stage, so a carry needed `115`
(`34 + ceil(0.5 * 161)`), the oracle territory `155`
(`34 + ceil(0.75 * 161)`), the partial floor `70` - one above EXP-098's measured
`69`-board ceiling - and `34` near with `10` far. The run missed the oracle
territory and failed the carry conditions on
`total`, `near`, `far`. The declared prediction
(`pixel-partial`, `70 <= E <= 114`) missed.

Run at clean head `5312e1f`; card `EXP-101` at `cee7462`, carrying one pre-run correction recorded in it;
receipt `runs/exp101-score-r1-job.json` (`passed`, exit `0`, `3621.574` s against the
declared `5,400` s ceiling, `0.98` GiB peak job commit, `git_dirty: false`); report
`runs/exp101/report-r1.json`. No fit. Every admission was proven inside this receipt before a board was
scored: the stage and granted controls, the vectorised emitter against EXP-094's scalar reference
(`400` pairs, max |difference|
`0.000e+00`), the cached read-out against the committed
`apply_mlp` (`200` logits, max |difference|
`0.000e+00`), and the sampling's own translation equivalence
(`180` compared cells, share identical `1.000`,
median difference `0.000e+00`).

## 1. The measurement

| arm | exact / `446` | per-cell error | mean displacement (cells) |
|---|---|---|---|
| stage (control) | `34` | `0.126491` | `1.954009` |
| **prediction-versus-observation over `1536` rows** | **`2`** | `0.266435` | `8.840716` |
| nearest row (displacement) | `195` | `0.032388` | `0.364203` |
| granted (control) | `301` | `0.003845` | `0.000000` |

Near/far: the new arm `2` and `0` against the stage's
`34` and `0` and the granted lattice's
`156` and `145`. Per client, exact boards under the new arm:
`console_tv_v4` `0` of `146`, `mobile_dark_v4` `0` of `150`, `mobile_light_v4` `2` of `150`. Training-mix
diagnostic: the new arm `3` of `191`, stage `4`, granted `139`.

## 2. Reach, unchanged and re-measured

Reading all `1536` rows measures this set's ceiling again: **`283` of `446`**
boards have an exact candidate (`256` have two or more) and
`38` of `195` far boards carry one, with the nearest-row arm at `195` at
`0.364203` cells. The reach EXP-099 measured is exactly present - `283`, `38`, `195` - and this
decision converts `0.007` of it.

## 3. What the statistic does

The statistic is a separation, not a magnitude: it rewards a candidate whose predicted-occupied cells sit on
pixels unlike the board's typical pixel and whose predicted-empty cells do not. Its chosen agreement averages
`10.153415` against the stage's own `6.202085` - measured over the `443`
boards where the stage's prediction is non-degenerate, because on the other `3` its whole
prediction falls on one side and no separation exists (the report writes `-Infinity` there and this record
excludes those boards rather than averaging them) - so the statistic is reading the image, and it is not
choosing at random: `1.000` candidates tie at the best value on an average board (maximum
`1`) and it visits `159` distinct rows, its most frequent `64` times. The chosen
prediction's fill is `0.224462` against the boards' own `0.207960`, so the arm picks
predictions of nearly the right density rather than emptiness - the opposite bias to EXP-100 - and its
chosen lattice still sits `8.840716` cells off. **That is the measured reason it fails:** the
statistic is an aggregate over cells, not a per-cell correspondence, and a lattice displaced by several
cells still puts most of its occupied cells on ink when a fifth of the board is occupied, so the sum barely
moves under the displacements that decide exactness. Reading the pixels is necessary and not sufficient;
the statistic has to be localised to the cell to localise the lattice.

## 4. What this decides

`pixel-refused`: `2` of `446` (`-32` against the stage, `0` far),
against a reach of `283` boards and the `70`, `115`, `155` bars.

**What this closes.** Ranking candidate lattices is now measured against everything the record had left: the margin at eight rows, `64` and all `1536` (EXP-097 `55`, EXP-098 `55`, EXP-099 `3`), a training-split prior (EXP-100 `0`), and this record's prediction-versus-observation at each candidate's own cells. Every ranking tried since EXP-096 - its learned selector, the margin at three reaches, a training-split prior and this record - leaves the stage's `34` boards standing while the set carries `283` exact boards, the nearest row reading `195`, so the selection problem over this alphabet is closed: the information is in the set and every ranking destroys it. No further ranking variant is admitted. **The priced next step is therefore not another selector.** It is the read that feeds one: the read-side reduction to the support requirement, the only read-side lever whose effect is not bounded away from the gate (the `B` step [PLAN.md](PLAN.md) already prices, with EXP-082's verified decoder), and behind it the two owner decisions - the `166` captures (`0/166` admissible) and the product-frame ruling, which no experiment can settle.

## 5. Execution

One bounded scoring pass at `5312e1f`, `git_dirty: false`: reader refit `70.746` s,
`446` census and `191` training-mix boards at `1536` rows each - `685056`
and `293376` candidate reads with a per-cell grey sample at each candidate's own cells -
scored in `3618.972` s, `0.98` GiB peak job commit, one thread, CPU, no training, no
weights and no fitted parameter beyond the reader itself. The declared ceiling was `5,400` s and the run used
`3618.972` s, against the pricing probe's `runs/exp101-probe-job.json` projection of `3,326.7` s. A
three-board smoke (`runs/exp101-smoke-r2-job.json`, `passed`) exercised the same code first; its earlier
attempt (`runs/exp101-smoke-job.json`) failed the sampling check on a per-candidate normalisation, which the
card records as a pre-run correction, and neither smoke is evidence.
