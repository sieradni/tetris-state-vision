# EXP-096 — the discrete grid frame: the alphabet carries, the decision does not

**Verdict `grid-refused`, control reproduced exactly — and the wall is selection, not representation.**
The `64`-class selector read **`34` of `446`** exact boards at `2.538938`
cells of mean displacement, against the stage's `34` and `1.954009` and the granted lattice's `301` and
`0.000000`. Its exact set is the stage's, board for board: `34` exact on both, `0` on the
stage alone, `0` on the selector alone. It chose the identity class — "the stage's grid is
right" — on `420` of `446` boards (`249` of the `251` near, `171` of
the `195` far) and one other class on the remaining `26`.

Against that, the largest declared alphabet — `1536` classes, every training frame plus
identity — reads **`195` of `446`** under a truth-chosen class at
`0.364203` cells, `165` near and
`30` far, which is `0.60` of the `267`-board gap. The
form's representation is therefore worth a `grid-partial` result; the form as specified is refused because
its decision collapses onto the prior.

Run at clean head `566847f`; card `EXP-096` at `ca84295`; receipts `runs/exp096-alphabet-r1-job.json`,
`runs/exp096-fit-c1..c3-job.json` and `runs/exp096-score-r1-job.json` (`passed`, exit `0`,
`402.795` s, `1.28` GiB peak job commit, `git_dirty: false`); report
`runs/exp096/report-r1.json`. The vectorised emitter and metric the oracle arms use were checked against
EXP-094's scalar `predicted` and `displacement` before the census was scored: maximum difference
`0.000e+00`.

## 1. The measurement

| arm | exact / `446` | per-cell error | mean displacement (cells) |
|---|---|---|---|
| stage (control) | `34` | `0.126491` | `1.954009` |
| **selector** | `34` | `0.128621` | `2.538938` |
| granted (control) | `301` | `0.003845` | `0.000000` |
| oracle, `K = 16` | `34` | `0.093543` | `1.201688` |
| oracle, `K = 64` | `67` | `0.072545` | `0.794809` |
| oracle, `K = 256` | `49` | `0.055269` | `0.528335` |
| oracle, `K = 1535` | `195` | `0.032388` | `0.364203` |

Near/far, selector arm: `34` of `251` and
`0` of `195`, against the stage's `34`
and `0` and the granted lattice's `156` and
`145`. Per client, selector exact boards: `console_tv_v4` `0` of `146`, `mobile_dark_v4` `10` of `150`, `mobile_light_v4` `24` of `150`. The training-mix
diagnostic is the same shape: selector `4` of
`191`, stage `4`, granted
`139`, oracle at the full alphabet `50`.

## 2. The alphabet's ceiling, measured

For every declared size the oracle arm places each board on the lattice of the class *nearest its truth*
and reads the census there, so each row is the best any selector over that alphabet could do — an upper
bound, not an achieved number.

| `K` | classes | oracle exact / `446` | mean | median | within `0.25` cells | within `0.064` cells | selector agreement |
|---|---|---|---|---|---|---|---|
| `16` | `16` | `34` | `1.201688` | `0.159682` | `56.3%` | `18.8%` | `64.3%` |
| `64` | `64` | `67` | `0.794809` | `0.104144` | `59.0%` | `31.2%` | `24.9%` |
| `256` | `256` | `49` | `0.528335` | `0.116598` | `69.5%` | `28.0%` | `30.9%` |
| `1535` | `1536` | `195` | `0.364203` | `0.025294` | `83.4%` | `70.9%` | `0.0%` |

Two things stand out and both are recorded rather than smoothed. First, the ceiling keeps rising with the
alphabet: `195` exact boards and
`83.4%` of the census inside `0.25` cells at the largest size, so a
frame chosen from the training population's own lattices would carry most of the gap. Second, the ceiling is
**not monotone in `K`** — `67` at `K=64` against
`49` at `K=256` — because the oracle picks the class with the smallest mean
displacement while exactness is a tail event: a lattice can sit closer on average and still flip more
borderline cells. Mean displacement falls monotonically (`0.794809` ->
`0.528335`) across exactly the step where exactness does not, which is
EXACTNESS_ARITHMETIC's rule appearing inside one alphabet family.

`70.9%` of the census lands inside the `0.064`-cell requirement under the
full alphabet — the requirement is expressible, so no part of this refusal is an artefact of the alphabet
being coarse.

## 3. The decision

The selector is EXP-095's convolutional trunk over the `192 x 192` canvas plus the stage's eight scalars,
trained on `1535` cached boards for `1500` steps at `64` classes
(loss `4.112377` -> `1.924550`). Its accuracy on its own labels went
`0.345928` -> `0.465147` against a base rate of
`0.345928` — the base rate being the identity class's share of the fit population — so it
learned more than the prior and still chose the prior on the census: `420` of `446` boards.
On the census it agreed with the truth-chosen class of its own alphabet on `24.9%` of boards, and
its emitted frames left the exact set unchanged (`34` shared, `0` lost, `0`
gained).

That is the result: a discrete decision that has learned the class distribution is not a decision that
localises a board. The classifier's `0.465147` is above the `0.345928`
base rate and below anything that would move exactness, so a larger alphabet or a longer schedule would be
measuring the same thing again.

## 4. What this decides

The discrete form, as the card specified it — a finite alphabet of lattices chosen by a classifier — is
**refused**: `34` of `446` exact, no better than the stage it was given as a prior, on a control
reproduced exactly. What the same run measures beside the refusal is where the ceiling sits: with the
truth choosing the class, the training population's own `1536` lattices read
`195` of `446` (`0.60` of the gap, `30`
of the `145` readable far boards). Representation is not the binding term; the *signal that picks a
hypothesis* is. And that signal cannot be the read's own response — EXP-013 refused candidate re-ranking
and EXP-039 refused per-board self-consistency on exactly that ground — so the frame's next card cannot be
a bigger alphabet and cannot be read-scored selection either.

With EXP-095's refusal of the continuous map, the frame now has no admitted instrument and a measured
representation ceiling of `195` of `446`. The lever that is not bounded away from the
gate remains the read side: constrained decoding against the `0.0871%` support requirement, where the
census error is `2.6x`-`3.1x`.

## 5. Execution

Three bounded stages at `566847f`, all `git_dirty: false`: alphabet `1.103` s, fit
`1432.946` s in three `500`-step chunks (`407.474, 405.774, 696.078` s) at `0.77`-`1.29` s/step, score
`399.653` s; `1833.702` s in total, `1.28` GiB peak job commit, one thread, CPU. The
fit checkpoints its net, optimiser, batch generator and step counter, so a chunk boundary is invisible to
the trajectory, and the smoke run (`runs/exp096-smoke-r4-job.json`, a path check and not evidence) exercised
all three stages before the schedule was spent.

## 6. What this does not claim

Not that the frame is unrecoverable, and not that a discrete decision is impossible: this card's alphabet
and this card's selector are refused, and the ceiling it measured says the representation is worth more than
the decision delivered. Not a product or real-capture result; no product frame is admitted
(`docs/FRAME_ADMISSIBILITY.md` still records that none exists), and the granted lattice remains a
label-derived instrument. The `166` real captures (`0/166` admissible) and the product-frame ruling are the
owner's, and nothing here speaks to either.
