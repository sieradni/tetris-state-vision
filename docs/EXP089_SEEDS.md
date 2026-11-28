# EXP-089 — three seeds at the top: the read is `356`–`380` of `446`, and the deciding boards are stable

**Verdict `seed-fragile`.** At width `1024`, the three declared seeds read **`380`**, **`378`** and
**`356`** of `446` held-out boards exactly (`0.852018`, `0.847534`, `0.798206`), at per-cell error
`0.001984`, `0.002074` and `0.002724`. The spread is `24` boards and the minimum is under the declared
`360` floor, so both halves of the `seed-stable` condition fail. `380` is the favourable draw of a
distribution centred at `371.3`, and no card may cite it as the read's number.

The control is green: seed `20261026` reproduces `380` of `446` with the counts EXP-088 recorded
cell-for-cell (`18,548` / `175` / `2` / `70,475`), so the instrument is deterministic per seed and the
spread is the seed axis, not run-to-run noise.

Run at clean head `00c8e11`; card `EXP-089` at `00c8e11`; receipt `runs/exp089-job-r1.json` (`passed`,
exit `0`, `1,938.5` s, `0.83` GiB peak job commit, `git_dirty: false`); report
`runs/exp089/report-r1.json`, committed here as [exp089-seeds-r1.json](exp089-seeds-r1.json).

## 1. The spread

| seed | census exact | census error | census F1 | census FP | census FN | deciding exact | deciding error |
|---|---|---|---|---|---|---|---|
| `20261026` (control) | `380` / `446` | `0.001984` | `0.995251` | `175` | `2` | `14` / `15` | `0.001333` |
| `20261027` | `378` / `446` | `0.002074` | `0.995038` | `183` | `2` | `14` / `15` | `0.001333` |
| `20261028` | `356` / `446` | `0.002724` | `0.993476` | `196` | **`47`** | `14` / `15` | `0.001333` |
| **mean** | **`371.3` / `446`** | **`0.002261`** | **`0.994588`** | `184.7` | `17` | **`14` / `15`** | **`0.001333`** |

Fit time per seed: `610.1` s, `594.7` s, `598.0` s — the same `192` training boards, `38,400` cells at
prevalence `0.146823`, the same `30` statistics, `2,000` full-batch Adam steps at lr `1e-3`. Only
`torch.manual_seed` differs.

The third seed is not a slightly worse version of the other two, it is a different failure mode: false
negatives go from `2` to `47` while false positives move by `21`. Everything that mattered in EXP-088 was
a false-positive story — boundary and anti-aliasing cells lighting up a neighbour — and this seed shows the
read can also lose occupied cells outright, which costs `24` boards. A single number could not have
reported that.

## 2. What is stable, and what is not

**Stable across all three seeds, identical to the cell count: the deciding boards.** `14` of `15` every
time, with `580` / `4` / `0` true/false positive/negative and `0.996564` F1 at `0.001333`. The `15`-board
population's error is carried by `4` cells that no seed moves, which is why this statistic has looked
monotone all along. It is reproducible and it is also a small, easy slice: it says the deciding boards are
seed-robust, not that the read is.

**Not stable: census exactness, and the per-client split is where the variance lives.**

| client | `20261026` | `20261027` | `20261028` | spread |
|---|---|---|---|---|
| `mobile_light_v4` | `148` / `150` | `149` / `150` | `148` / `150` | `1` |
| `mobile_dark_v4` | `129` / `150` | `130` / `150` | `116` / `150` | `14` |
| `console_tv_v4` | `103` / `146` | `99` / `146` | `92` / `146` | `11` |

`mobile_light_v4` is settled — `1` board of movement on `148` exact. The two weak clients are exactly the
two whose numbers move, and they are the ones every claim about the census is really about. The `24`-board
census spread is `14` boards of `mobile_dark_v4` and `11` of `console_tv_v4`, partially cancelling.

## 3. What this changes in the record

**EXP-088's verdict survives; its headline does not.** That card's rule was "`1024` at least `20` boards
above `512`'s `321`". The worst seed, `356`, is still `35` above it, so `ladder-continues` holds across the
whole seed axis. What fails is the number: the read is **`356`–`380` of `446`** (`79.8%`–`85.2%`, mean
`83.3%`), and the lower bound is the one to quote, because it is the only one three seeds agree the read
can reach.

**`512`'s regression was noise, and should be retracted as a reading.** EXP-088, DIRECTION addendum
thirty-eight and the entry points all report width `512` reading `321`, *below* `256`'s `334`, as evidence
of a non-monotone width axis. A `24`-board seed spread at these sample sizes means a `13`-board gap between
two single draws is not a measurement. The width axis is still noisy — that part was right — but it should
be read as flat-to-rising from `256` upward, with the top's advantage over `256` (`+22` at the worst seed)
inside the same noise. The declared reason for that expectation, "one point is not a curve, and one seed is
not a result", was correct and is now priced at `±12` boards.

**Against the release requirement.** Census error `0.001984`–`0.002724` is `2.28x`–`3.13x` the `0.0871%`
support requirement (mean `2.60x`); the deciding boards' `0.1333%` is `1.53x`. The gate is `95%` exact and
the worst seed is `79.8%`, `15.2` points short (`9.8` at the best draw). The direction of the margin is
unchanged and the magnitude is worse than the record now says.

## 4. What this does not claim

Not that another width has a smaller spread: the spread is measured at `1024` only, and the four points of
EXP-088's ladder remain one draw each. Not that the deciding boards generalise: `14` of `15` is stable
across seeds and still `15` boards. Not a gate pass, not a frame result — every number is at the granted
lattice and EXP-085's `0.064`-cell requirement is untouched. Not a runtime result: the certified `0` of
`2,986` read binds other weights. And no product claim: `FRAME_ADMISSIBILITY` still records no admissible
product frame.

The card's cost line estimated three fits at `1,350` s each against `1,935.2` s measured for the whole
pass; that is the one cost estimate in this line that ran high rather than low, and the card is not edited,
so it stands as recorded.

## 5. What is now refused

`380` as the read's number, in any document, at any confidence — the read is `356`–`380` and the floor is
`356`. Any further seed-axis work at width `1024` as a way of rescuing the headline: three seeds have
already bounded it, and the variance is in the two weak clients, not in the estimator's draw. And any
reading of the ladder as non-monotone.

The largest term is unchanged and it is not this one: the frame, priced at `d_95 = 0.064` cells against a
deterministic stage whose median is `0.160` and whose `p95` is `7.95`. The read is now `2.6x`–`3.1x` from
the support requirement rather than `2.28x`, which keeps constrained decoding — the one lever whose
predicted effect is not bounded away from the gate — as the card after the frame.
