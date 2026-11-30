# EXP-106 - the frame-robust read is inert at the stage frame, and the frame term is a tail

**Decision: `frame-robust-inert`.** The control reproduced exactly - `34` of `446` exact at the stage lattice and
`301` of `446` at the granted one, the committed read's own numbers - so the pass is `scored` and the refusal is
the mechanism, not the measurement. The read fitted on the declared frame band reads `32` of `444` exact at the
stage frame against the control's `34`: `-2` boards, per-cell error `0.128682` against `0.126599`, and a granted
read that falls from `300` of `444` at `0.003851` to `230` at `0.010878`. The band flattens the error curve and
pays `2.8x` at the perfect frame for it. Both the primary and the secondary bar (`73` boards) are missed by a
factor of two.

Receipts: `runs/exp106-job-r1.json` (`passed`, exit `0`, `1,968.645` s, wall `2,400` s, work `446`, memory
`3,072` MiB declared, `peak_job_commit_bytes 2,990,448,640`, `git_dirty: false` at head `6f0f142`), report
`runs/exp106/report-r1.json`, committed copy [exp106-frame-robust-r1.json](exp106-frame-robust-r1.json). Card
`EXP-106` at `3133941`, committed before any receipt existed; the instrument's three pre-scoring repairs are
`6f0f142` (V-319 to V-321) and change no declared term.

## 1. What ran

The committed recipe - `158` per-cell features through `channel.fit_mlp`, `2,000` full-batch Adam steps, seed
`20261026`, `64` training groups x `3` views = `192` boards - fitted twice: **C** at the granted lattice
(`38,400` cells) and **J** on five declared lattice draws per board, the identity plus the four corners of the
band (`192,000` cells, `295.497` s against the control's `65.435` s). The band is `0.35` cell of origin on each
axis and `0.6%` of pitch, both measured terms of the record (the near population's `0.25`-cell radius and its
`0.65%` median pitch, EXP-090), and both sub-cell, so a cell's label is never a neighbouring cell's label.

Inference is unchanged and takes one lattice: `200` logits from `158` features. Two further arms marginalise
that logit over the frame and its four `0.25`-cell neighbours (**C_M**, **J_M**), which costs no extra fit.

## 2. The endpoint

Census: `446` boards, `444` representable, `2` unsupported truths excluded, `0` replay failures on the scored
set, `89,200` labelled cells, the three held-out clients.

| arm | stage exact | stage error | granted exact | granted error | decoded exact (stage) | decoded wrong cells |
| --- | --- | --- | --- | --- | --- | --- |
| **C** control | **`34`** / `444` | `0.126599` | **`300`** / `444` | `0.003851` | `77` | `11,681` |
| **J** band-trained | **`32`** / `444` | `0.128682` | `230` / `444` | `0.010878` | `97` | `10,520` |
| **C_M** marginalised | `11` / `444` | `0.129212` | - | - | `97` | `10,941` |
| **J_M** band + marginalised | `23` / `444` | `0.129561` | - | - | `101` | `10,500` |

The card's ladder: `frame-robust-moves` needed `73` boards and `frame-robust-carries` needed `229`; J reached
`32`. Marginalisation is inert as the card predicted for it (`-23` and `-11` boards against the control), so the
secondary verdict is `marginalisation-inert`.

The paired board count says how close the two reads are: J has the lower error on `155` boards, C on `179`, and
`110` tie. This is not a read that failed to train; it is a read trained on a different distribution that is
slightly worse where the population actually is.

## 3. The curve, which is the informative part

| frame | C error | C exact | J error | J exact |
| --- | --- | --- | --- | --- |
| granted | `0.003851` | `300` | `0.010878` | `230` |
| stage | `0.126599` | `34` | `0.128682` | `32` |
| `+0.25u` | `0.129200` | `5` | `0.133637` | `7` |
| `-0.25u` | `0.145158` | `0` | `0.134448` | `5` |
| `+0.25v` | `0.149707` | `4` | `0.144245` | `6` |
| `-0.25v` | `0.140743` | `0` | `0.131689` | `12` |
| `+0.5u` | `0.164336` | `0` | `0.146971` | `2` |
| `+0.5v` | `0.168435` | `0` | `0.177140` | `1` |
| `+1.0u` | `0.196408` | `0` | `0.191385` | `0` |
| `+1.0v` | `0.158491` | `0` | `0.160191` | `0` |

The mechanism **works as declared and is worth nothing here**: from a quarter cell out, J is flatter than C on
most frames and carries `12` exact boards at `-0.25v` where C has none. What it cannot do is the only thing the
endpoint needs. The stage frame is mostly *inside* the band already - `250` of the `444` scored boards are within
`0.25` cells and `34` of them are already exact - so the near regime has almost nothing left to win, and the far
regime (`194` boards, `0` exact in either arm) is displaced by whole cells, which a sub-cell band cannot touch.

The registered explanation is the one EXP-089 and EXP-090 already priced: `d_95 = 0.064` cells is the
displacement within which the *granted-frame* read is exact on `95%` of reachable boards, and the stage supplies
a median of `0.160` with a `p95` of `7.95`. Training the read inside `0.35` cell attacks the part of the
distribution that is already nearly right.

## 4. Where the frame actually lives

Re-derived from the report's own per-board rows (all `444` scored boards):

| client | boards | median stage displacement | mean | p95 | within `0.25` | stage exact (C / J) |
| --- | --- | --- | --- | --- | --- | --- |
| `console_tv_v4` | `145` | **`1.454949`** | `3.5648` | `12.4599` | `15` | `0` / `0` |
| `mobile_dark_v4` | `149` | `0.089890` | `0.5758` | `5.9387` | `131` | `10` / `6` |
| `mobile_light_v4` | `150` | `0.124082` | `1.7857` | `7.4604` | `104` | `24` / `26` |

The frame is not a uniform term. On two of the three held-out clients the deterministic stage is already inside a
tenth of a cell at the median; on `console_tv_v4` it is `1.45` cells and only `15` of `145` boards are near. That
one client carries `0` exact boards for both arms and is where the `p95` of `7.95` comes from. This is the same
shape EXP-083 recorded (`console_tv_v4` `1.453517` median, `0` of `146` exact) and it is not a read-side term: no
read that is exact at `0.09` cells can be exact at `1.45`.

## 5. What this closes, and what it leaves

- **Closed: invariance training at the read's input, at this population.** The cheapest form of frame robustness
  - see the board under its own error distribution - is measured, works on its own terms, and cannot move the
  endpoint because the endpoint's error is a tail of whole-cell displacements, not a fraction of a cell. With
  EXP-095 to EXP-101 (every *estimation* form) refused, the frame line now has both a mechanism family refused at
  the read and a family refused at the estimator. The scope is the committed `192`-board read: the tail argument
  does not depend on the fit population (the far regime is `0` exact in either arm, and no sub-cell band reaches a
  whole-cell displacement), but the `2.8x` granted cost is measured at this population and a card at the enlarged
  `6,138`-board read would be a new one with `4x` the feature cost to justify.
- **Not a wall on the frame, because the cause is a client.** The `195`-board far regime and the
  `console_tv_v4` concentration are measured, and a deterministic stage that reads `1.45` cells on one client
  and `0.09` on another is a stage problem, not an information bound. The next object is the stage's own tail
  on that client, or a frame-conditioned read that reports which candidate it is reading - not a wider band,
  which would mislabel cells above half a cell by construction.
- **What it changes in the product arithmetic:** nothing numeric, but it narrows the claim. The product frame's
  measured quality is `0.09`-`0.12` cells median on two clients and `1.45` on the third. A coverage product
  scoped by *client* would have a real boundary; a board-level abstention instrument is still `coverage-null`
  (EXP-036) and is not resurrected here.

## 6. What it does not touch

The granted-frame read (`396` of `444` at `0.001025`, EXP-104) and `read103b-unadmitted`; the `26.417x` wall
(EXP-075, scoped to the `240`/`1,024` weights); the frame admission's measured nulls (`0.756720` at `11.7667%`,
abstention `coverage-null`); the certified `0`/`2,986` instrument read; the `166` captures (`0/166`); every
threshold, bar and card before this one. No product claim follows: `32` of `444` exact at the only frame a
product may use is not a number any adapter can be driven by.

## 7. Reproduce

```
.venv/Scripts/python.exe -X utf8 scripts/run_bounded.py --memory-mib 3072 --wall-seconds 2400 \
  --work-items 446 --receipt runs/exp106-job-r2.json -- \
  ".venv\Scripts\python.exe" -X utf8 scripts/exp106_frame_robust.py \
  --output runs/exp106/report-r2.json --card-commit 3133941
```

The smoke path (`--smoke`) runs the same code on `2` fit groups and `1` census group and is the card's cheapest
instrument; `runs/exp106-smoke-r6.json` (`passed`, `18.433` s) is its receipt. `tests/test_exp106_card.py` pins
the card's sections, the band, the bars and the label alignment.
