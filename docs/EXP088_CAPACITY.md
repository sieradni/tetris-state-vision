# EXP-088 — the ladder continues: `380` of `446` and `14` of `15` at width `1024`

**Verdict `ladder-continues`.** The committed thirty statistics through a `1024`-unit read-out read
**`380` of `446`** held-out boards exactly (`0.852`), at `0.001984` per-cell error and `0.995251` F1, and
**`14` of `15`** standing deciding boards at **`0.001333`** per-cell error (`0.1333%`). Both controls
reproduced exactly (`312` at width `64`, `334` at width `256`).

The ladder is not monotone: width `512` reads `321`, *below* `256`'s `334`. That is the card's own
warning turning on itself - one point is not a curve, and neither is one seed.

Run at clean head `4d7bf45`; card `EXP-088` at `4d7bf45`; receipt `runs/exp088-job-r1.json` (`passed`,
exit `0`, `1,098.5` s, `0.99` GiB peak job commit, `git_dirty: false`); report
`runs/exp088/report-r1.json` (`sha256 f16233e6…`), committed here as
[exp088-capacity-r1.json](exp088-capacity-r1.json).

## 1. The curve

| width | census exact | census error | census F1 | primary exact | primary error |
|---|---|---|---|---|---|
| `64` | `312` / `446` | `0.004439` | `0.989430` | `10` / `15` | `0.005` |
| `256` | `334` / `446` | `0.003621` | `0.991368` | `13` / `15` | `0.001667` |
| `512` | `321` / `446` | `0.004518` | `0.989157` | `13` / `15` | `0.001667` |
| **`1024`** | **`380` / `446`** | **`0.001984`** | **`0.995251`** | **`14` / `15`** | **`0.001333`** |

The `512` regression is not explained by the declared mechanism - same data, same steps, same statistic,
twice the width of the arm below it. It is the clearest evidence in this pass that the width axis carries
seed-scale variance at these sample sizes, which is why the top point is a single seed and not yet a
result to build on.

Per client at `1024`: `console_tv_v4` `103` of `146`, `mobile_dark_v4` `129` of `150`,
`mobile_light_v4` `148` of `150`. The two weak clients from every earlier pass are exactly the two that
improve: `console_tv_v4` `69` -> `103`, `mobile_dark_v4` `117` -> `129`.

## 2. What this changes

Against the record's premises, on the population the claims are made on:

| | held-out census | deciding boards |
|---|---|---|
| the record's ceiling (`30` stats, logistic, M48) | `0.54%` error, exactness never measured | `0` of `15` exact |
| **this read** (`30` stats, `1024`-unit net) | **`0.1984%`, `380` of `446` exact** | **`0.1333%`, `14` of `15` exact** |

The release gate is `95%` exact. `85.2%` on `446` boards and `93.3%` on `15` boards are the first numbers
in this programme's history that are the same order as the gate rather than one or two orders below it,
and they come from the *committed thirty statistics*. No new pixels, no new labels, no new corpus, no new
feature: a wider read-out on the statistic the record had already measured and set aside.

`0.1333%` on the deciding boards is `1.53x` the `0.0871%` per-cell the release gate's support requirement
asks for; the census's `0.1984%` is `2.28x`. That is close enough that constrained decoding - which needs
exactness impossible at `4.27%` and marginal at `0.54%` - is now worth its own measurement rather than an
extrapolation.

## 3. What this does not claim

Not a gate pass: `85.2%` is `9.8` points short, the census is `200` of `1,728` development groups, and the
`15`-board population is small. Not seed-stable: `512`'s regression says the axis is noisy and this is one
seed at the top. Not a frame result: every number is at the granted lattice, and EXP-085's `0.064`-cell
requirement is unchanged and still unmet by the deterministic stage. Not a runtime result: the certified
`0` of `2,986` read binds other weights. And the cost line in the card was wrong by roughly `2.5x`
(`400` s for four fits against `1,095` s measured); the card is not edited, so the error stands as
recorded.
