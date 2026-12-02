# EXP-125 — the read wall, stated in the gate's currency

**Verdict `exp125-read-wall-stated`.** At the declared `2,304`-state non-training corpus, admission needs a
per-cell point of at most `0.000780200`; the read the census is scored from is `0.000953568` (`1.2222x` that)
and the best measured fit at a granted lattice is `0.000833333` (`1.0681x` it) — so even granting the frame
and taking the best tier, the read is `6.81%` above what admission needs. No corpus size to `6,737` admits
(EXP-116), the fit-size curve peaks at `1,024` and the largest tier is worse (EXP-120), and the product-frame
requirement is `0.064041` cells against a deterministic stage whose median displacement is `0.159682`
(`2.4934x`). The record now has a wall in the gate's own currency at the read it actually scores; EXP-075's
`26.417x` binds the older `240`/`1,024` weights and is not that statement.

Run at clean head `30b1aa3`; card `EXP-125` and instrument `scripts/exp125_read_wall.py` committed together at
that head, before any number existed. Receipt `runs/exp125-job.json` (`passed`, exit `0`, `0.318` s, peak
`33,898,496` B under the declared `512` MiB, `git_dirty: false`, launch `launch-budget-bypassed` with a written
reason — the job reads eight committed reports and computes ratios). Report
[exp125-read-wall.json](exp125-read-wall.json) (`8,877` B, `sha256 c30f9756...`).

## 1. What the instrument is, and what it refuses

It fits, renders, decodes and bootstraps nothing. It reads eight committed reports — EXP-085, EXP-111,
EXP-112, EXP-115, EXP-116, EXP-117, EXP-118 and EXP-120 — asserts every figure it cites against the report that
carries it, and refuses on any mismatch. The control block is the whole admission: `exp111-indeterminate` with
its interval covering the requirement, `exp112-unresolved`, `exp115-corpus-cannot-decide` with its `2,304`-state
half-width, `exp116-corpus-cannot-admit` with `admits_at` empty, `exp120-enlargement-worse` with all eight of its
own checks true, EXP-117's `727`/`663`/`64` cells and its margin quartiles, and EXP-085's `d_95`, stage
displacement and `301` of `446`. The verdict rule was fixed in the card before the run: seven conditions, all
true, or `exp125-wall-refused` naming the clause that failed. It found none.

## 2. The two requirements, and the two arms of the second one

The gate is one number, `0.000870657` per-cell, and admission is a *rule* over an interval, so the point an
admitted read must reach depends on how many states the corpus can supply:

| requirement | point needed | share of `0.000870657` | improvement over the census read |
|---|---|---|---|
| at `1,728` states (development) | `0.000764682` | `0.8783` | `19.8084%` |
| at `2,304` states (development + audit) | `0.000780200` | `0.8961` | `18.1810%` |
| at `6,737` states (beyond the corpus) | `0.000816370` | `0.9376` | — |
| at any corpus size | `0.000870657` | `1.0000` | `8.6948%` |

Both arms are reported by name because "the declared corpus" is used for both in the record — see the naming
defect recorded as V-341. The `18.1810%` arm is the one the declared non-training corpus carries.

## 3. The read, in the same currency

| read | population and lattice | point | `/0.000870657` | `/0.000780200` |
|---|---|---|---|---|
| census (EXP-112) | `3,812` boards, `1,728` states, granted lattice | `0.000953568` | `1.0952x` | `1.2222x` |
| best fit, `1,024` groups (EXP-111) | `404` of `444` reachable boards, granted lattice | `0.000833333` | `0.9571x` | `1.0681x` |
| `512` groups (EXP-103b) | `398` of `444`, granted lattice | `0.000968` | `1.1118x` | `1.2407x` |
| `2,048` groups (EXP-104) | `396` of `444`, granted lattice | `0.001025` | `1.1773x` | `1.3138x` |

The interesting row is the second: **the best measured read already meets the requirement in point terms**
(`0.9571x`) — and it still cannot be admitted, because its interval `[0.000564330, 0.001131243]` covers
`0.000870657`. That is the whole shape of this wall: the requirement was nearly reached, admission was not.

## 4. Mechanism A — admission precision

The admission rule reads the **upper** bound. At the declared corpus the percentile interval's half-width is
`0.000090457`, so the point must sit `0.8961x` the requirement and `0.8182x` the measured census read. Nothing
in the record shrinks that width: the corpus cannot grow (`n* = 2,699.116`, a shortfall of `395.116` states
inside a `2,304`-state ceiling, and EXP-116 measured `admits_at` empty at every size to `6,737`), and the fit
axis is not a size lever — `0.000968` → `0.000833333` → `0.001025` peaks in the middle, with the largest tier
`1.23x` the `1,024` tier (EXP-120, `exp120-enlargement-worse`).

So this mechanism bounds *precision*, not the read: to admit, the census point must fall `18.1810%` at the
declared corpus (`19.8084%` at development alone, `8.6948%` at any corpus). No measured lever buys that, and
the two levers that could — a larger corpus, a weaker rule — are the owner's and were refused as post-hoc.

## 5. Mechanism B — frame geometry

Independently of the read's point, the gate's exactness implies sub-`0.1`-cell geometry: on the `446` censused
boards, `95%` of the boards the read can reach become exact only within `d_95 = 0.064041` cells of the truth
lattice (EXP-085). The deterministic stage supplies a median displacement of `0.159682` (`2.4934x` the
requirement), a mean of `1.954009` (`30.5118x`) and a p95 of `7.950348` (`124.1447x`), and at a **perfect**
frame the pixel read is exact on `301` of `446` (`0.674888`), `0.275112` short of the `0.95` gate.

Every frame estimator the record has built is refused: the joint affine map (EXP-095), the discrete grid
selector (EXP-096), output-ranked selection at every reach (EXP-097/098/099), prior content (EXP-100), cell
agreement (EXP-101), the band-trained robust read (EXP-106), the tail client's translation ladder (EXP-107),
the basis-spanning family (EXP-108) and the observable-covariate selectors (EXP-109/109b/110b). The exactness
radius is `0.03`-`0.06` cells, the admitted grids are `0.15` cells and coarser, and the `484`-placement
`0.15`-cell family is `21,400` s: a capacity bound on discrete families, measured.

## 6. The residual, and the target that would admit

The read is `727` wrong cells of `762,400`; admission allows `663`, so the gap is **`64` cells** (`8.8033%` of
the errors). `97.6616%` of them (`710` of `727`) sit in the lowest `|margin|` quartile, so no threshold rule can
separate them — the read is unsure exactly where it is wrong — and column `4` alone holds `196` of them.

With the declared half-width added back, both local oracle repairs still admit:

| oracle repair | point | `+` half-width `0.000090457` | admits at `2,304` |
|---|---|---|---|
| column `4` (EXP-117) | `0.000696485` | `0.000786942` | yes |
| column-`4`-empty (EXP-118) | `0.000768405` | `0.000858862` | yes |

That is the reopening condition, stated as arithmetic: **the wall is not an information wall.** The information
is local — one column's phantom excess on empty cells — and no measured mechanism reaches it. EXP-119 then
measured that the uplift is present in both carrying clients but could not separate "one lattice feature" from
"per-client calibration"; the direction's next card is the per-client fit, which EXP-038's rule requires be
fitted on the client it decides, and which is a refit — the owner's call, and outside the approved plan.

## 7. What this does not claim

- **Not a product number.** The granted lattice is label-derived; [FRAME_ADMISSIBILITY.md](FRAME_ADMISSIBILITY.md)
  still records that no admissible product frame exists, and mechanism B is that statement in the gate's
  currency.
- **Not a wall on reading in general.** It binds this read family, these populations, this corpus and this
  decision rule. A new information source, a new objective, a per-client fit or a sub-`0.1`-cell frame is a
  different card.
- **Not a replacement for EXP-075.** That wall (`2.300%` per-cell, `26.417x`) binds the `240`/`1,024` weights of
  the `0.847703` baseline and stands; it is simply not the bound of the read the census is scored from.
- **Synthetic only.** `v4b` development clients; no capture was read, copied or permissioned, and none of the
  `166` moved.
- **No complete state.** queue, hold and `all_three` are not measured; the board figure is not substituted.

## 8. Rerun

```
.venv/Scripts/python.exe -X utf8 scripts/run_bounded.py --memory-mib 512 --wall-seconds 300 --work-items 1 \
  --unpriced "recompute-only: eight committed JSON reports read, ratios computed; no render, fit, decode or bootstrap, so no priced resource is spent" \
  --receipt runs/exp125-job.json -- 'C:\Users\micha\Code\tetris-state-vision\.venv\Scripts\python.exe' \
  -X utf8 scripts/exp125_read_wall.py --output runs/exp125/read-wall.json
```

The instrument is deterministic on its inputs and reads only committed reports, so the rerun reproduces the
report to the digit or refuses at the first mismatched figure.
