# EXP-097 — the reader's confidence ranks lattices on the near boards and cannot reach the far ones

**Verdict `margin-partial`, control reproduced exactly.** The confidence-chosen arm read **`55` of
`446`** exact boards at `1.977482` cells, against the stage's
`34` and `1.954009` and the granted
lattice's `301` and `0.000000`. That is a **`+21`-board** move — past
the card's `20`-board margin, though still `43` boards below EXP-090's origin arm (`98`) — but not a carry: the far
condition failed (`0` of the pre-registered `10`), and every board of the
gain is on the near population (`34` -> `55`, `+21`).

The candidate set explains the shape of that result. All `446` boards were read at eight declared
lattices, so the set's own ceiling is measurable: `69` boards have
at least one exact candidate (`+35` over the control), and the truth-nearest choice reads
`67`. Only **`1` of the `195` far
boards** have an exact candidate among the eight, so the far boards were not lost to the confidence
statistic alone — they were outside what this candidate set offered.

Run at clean head `6b0e81f`; card `EXP-097` at `9919ecf`; receipt `runs/exp097-score-r1-job.json`
(`passed`, exit `0`, `332.101` s, `1.24` GiB peak job commit,
`git_dirty: false`); report `runs/exp097/report-r1.json`. No fit: the cached population, the cached read
features and EXP-096's committed alphabet supply everything.

## 1. The measurement

| arm | exact / `446` | per-cell error | mean displacement (cells) |
|---|---|---|---|
| stage (control) | `34` | `0.126491` | `1.954009` |
| **confidence-chosen** | **`55`** | `0.142724` | `1.977482` |
| displacement-chosen (truth) | `67` | `0.093565` | `1.186210` |
| granted (control) | `301` | `0.003845` | `0.000000` |

Near/far for the confidence arm: `55` of `251` and
`0` of `195`, against the stage's `34` and
`0` and the granted lattice's `156` and
`145`. Per client, confidence-chosen exact boards: `console_tv_v4` `0` of `146`, `mobile_dark_v4` `9` of `150`, `mobile_light_v4` `46` of `150`. The training-mix
diagnostic: confidence `5` of `191`, stage
`4`, granted `139`.

## 2. What the candidate set offered, and what it did not

The eight candidates are the stage's lattice and the classes the training split assigns most boards to
(`[0, 3, 56, 36, 42, 15, 13, 1]`, counts `[531, 188, 64, 60, 56, 51, 46, 43]`). Reading all eight on every board
bounds the choice: `69` boards have an exact candidate,
`17` have two or more, and the truth-nearest choice reads
`67`. Only `1` far boards carry an exact candidate, so the far failure is first a reach failure: the seven prior classes are dominated by near and mid lattices and none of them lands on a far board's grid.

## 3. Whether confidence ranks

On the boards it could decide, it does rank, which is new in this record:

- the mean margin over exact candidates is `11.498178` against `8.749408` over wrong ones
  (`+2.748770`), so the statistic is not flat across right and wrong lattices;
- the confidence choice coincides with the exact choice on `0.123` of
  boards and with the truth-nearest candidate on `0.491`, and it
  converted `30` boards onto a non-identity candidate that reads exactly;
- it still selects the identity class on `136` of `446` boards, and `377`
  boards have no exact candidate at all, where no signal can help.

The near failure mode is therefore different from EXP-096's. There the classifier collapsed onto the prior
and reproduced the stage's exact set; here the same statistic moved `+21` near boards, which is
the first signal in the record to improve on the stage's own frames at all.

## 4. What this decides

Confidence is **not refused**: it clears the card's total margin (`55` against `54`), though it stays
`43` boards below EXP-090's origin arm (`98`), so the pre-registered rule returns `margin-partial`. It
does not carry, because a
carry required the far boards and the eight-candidate set contains an exact lattice for only
`1` of them.

What that leaves is precise and priced: the same statistic over a candidate set wide enough to contain the
far boards' grids. EXP-096's alphabet holds `64` classes, so the natural next
card is the confidence decision over all `64` of them — `446 x
66` reads at the measured `0.09` s/read, about `2649`
s of scoring and no fit, with EXP-096's `195`-of-`446` ceiling as the territory it must reach. That card is
not this one and is not pre-registered here.

## 5. Execution

One bounded scoring pass at `6b0e81f`, `git_dirty: false`: read refit `70.303` s, scoring
`329.428` s, `329.428` s in total, `1.24` GiB peak job commit, one thread, CPU, no
training and no weights written. The smoke run (`runs/exp097-smoke-job.json`, a path check and not evidence)
exercised the same code at three boards before the census was spent.

## 6. What this does not claim

Not that the far boards are unreachable by a decision signal — this card's candidate set did not contain
them, and the eight-lattice ceiling of `69` boards is reported so
that the next card is priced against a number rather than a hope. Not a product or real-capture result; no
product frame is admitted, and the granted lattice remains a label-derived instrument. The `166` real
captures (`0/166` admissible) and the product-frame ruling are the owner's, and nothing here speaks to
either.
