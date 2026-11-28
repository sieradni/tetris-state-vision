# EXP-102 — the first read-side lever that moves the read

**Verdict `read-partial`, and it begins with a void that is part of the record.** EXP-102 asked the read-side
question EXP-101's record priced: the same reader, the same pixels, the same granted lattice, but the per-cell
margins decoded by EXP-082's committed exact support dynamic program instead of thresholded at zero. Its first
pass measured the decode and then voided itself under its own pre-registered rule, because `2` of the `446`
census truths violate the support invariant - and a decoder that can only return supported boards can never
read those two exactly. EXP-102b re-registered the same mechanism on the `444` boards a decode can represent,
with its bars fixed before that run, and it is **`read-partial`**: on its `444` reachable boards the
decode reads **`315`** exactly against the thresholded read's `300` (`+15`), at
`0.003502` per-cell error against `0.003851`.

## 1. The void, and why it is a result rather than a failure

EXP-102's admission rule required every census truth to satisfy the invariant. Two do not - one
`mobile_dark_v4` and one `console_tv_v4` board - so the card's own kill rule returned `read-void`
(`runs/exp102-score-r2-job.json`, `passed`, `git_dirty: false` at `17c2d34`). The pass still measured the
decode on all `446`: `315` exact against the thresholded
`301`, `15` boards recovered and
`1` broken, wrong cells `343` ->
`313`, in `268.627` s. Those numbers are committed and are the inputs to
the re-entry; they carry no verdict of their own.

The population fact matters beyond this card: the corpus support invariant that EXP-082 fixed does not hold for
every board this census samples. `2` of `446` census
truths are unsupported, so any decode under that invariant - every arm of this family, present or future - has a
ceiling of `444` boards on this population, not `446`.

## 2. The measurement on the reachable population

| arm (of `444` reachable boards) | exact | per-cell error | near / far |
|---|---|---|---|
| stage control (on all `446`) | `34` | `0.126491` | `34` / `0` |
| thresholded granted (baseline) | `300` | `0.003851` | `156` / `144` |
| **exact support decode** | **`315`** | `0.003502` | `162` / `153` |

Per client, exact boards under the decode: `console_tv_v4` `116` of `145`, `mobile_dark_v4` `49` of `149`, `mobile_light_v4` `150` of `150`. The bounded training-mix
diagnostic (`18` boards, `6` groups): `12`
under the decode against `11` thresholded.

## 3. What the decode changed

The decode is the exact maximum of `sum(margin)` over the constraint set - not a descent - so every difference
is caused by the constraint: it changed cells on `40` of the `444` reachable boards,
recovered `15` to exact, broke `0`, and moved the wrong-cell total `342` ->
`311` (`0.770270` -> `0.700450` per board). It
recovers about one in ten of the boards the thresholded read loses, and the rest of its errors are cells the
invariant permits.

## 4. What this decides

`read-partial`: `315` of `444` against the `307`, `334` and
`367` bars and the committed `0.000871` requirement, a `0.224` share of the
distance from the thresholded baseline to it.

**What this means.** Six experiments ranked candidates and left the stage untouched; the first one that changes what the read *outputs* moves it, recovering `15` boards with `0` broken and cutting wrong cells `342` -> `311`. The constraint set is proven on all `444` reachable boards, so this is a property of the decode, not of the gate. **What it does not yet reach:** the `read-oracle` bar of `367` and the committed `0.000871` requirement; the decode removes one board in ten of the gap, which is a live lever, not a solution. **The priced next step** is the other half of direction B - a larger fit population, since the reader is fitted on `192` boards and `38,400` cells, which is what bounds a wider net - and it should be scored with this decode in place, since the two levers compose whereas the decoder alone cannot see cells the margins get wrong. Behind that stand the two owner decisions: the `166` captures (`0/166` admissible) and the product-frame ruling.

## 5. Admissions and execution

Both passes prove the same four things before a board is believed: the stage and thresholded-granted controls
reproduce on all `446` boards (`34` and `301`); the reachable
population and its baseline are exactly `444` and `300`; the decoder returns the truth on
**every** reachable board given `+12`/`-12` margins around it (`0` failures on
`444` boards); the vectorised emitter agrees with EXP-094's scalar reference on
`400` pairs and the cached read-out equals the committed `apply_mlp` on
`200` logits, both at `0.0`.

A first reachable attempt (`runs/exp102b-score-r1-job.json`, `passed`, `git_dirty: false`) is retained as a
failed admission rather than deleted: it counted the two unreachable boards' replay failures against the
reachable set, which the card's clause 3 does not, and voided itself; the counter was scoped to the scored
boards before this pass. Its measurement was `315` of `444`
at `0.003502`, identical to the numbers above - a bookkeeping failure, not a
measurement difference. A second reachable pass (`runs/exp102b-score-r2-job.json`) was then launched from a tree
still carrying that uncommitted fix; its receipt records `git_dirty: true`, so it is retained and cannot be the
cited receipt even though its measurement is the same again. The fix was committed at `fb5d437` and the pass
reported here ran clean.

EXP-102b ran at clean head `fb5d437`, `0.97` GiB peak, `265.779` s inside its declared `1,800` s ceiling
(its report's own clock, refit to report, reads `263.133` s), no fit and no alphabet; EXP-102's voided
pass ran at `17c2d34`, `0.97` GiB, `268.627` s inside the same ceiling
(`265.834` s on its report's clock). EXP-102's first attempt (`runs/exp102-score-r1-job.json`) is also retained: it was
killed in the full training-mix diagnostic after completing the census, which is why the card bounds that
diagnostic to `6` groups.
