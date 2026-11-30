# EXP-109 - selection from record geometry alone: the route closes, and the labels are the only thing that holds it

**Verdict: `selection-trades`.** A selector whose only inputs are record geometry - image size and aspect,
the stage's own cell pitch and anisotropy, the board's pixel extent and position, cell area - plus the
candidate's own parameters **loses two of the three clients**: `mobile_dark_v4` `10 -> 2` and
`mobile_light_v4` `24 -> 3`, recovering `5` exact boards of `444` against the committed stage's `34`. It does
not reproduce the per-client gains. Only the label-chosen rule holds every client at or above its committed
count, and that rule is an instrument, not a product: it needs the client.

Card `EXP-109b` at `b4d2da2`; instrument `scripts/exp109_selection.py`; contract `tests/test_exp109_card.py`;
governing receipt `runs/exp109b-job-r1.json` (`passed`, exit `0`, `1,793.017` s of a declared `2,700` s wall, peak
`2,884,296,704` B under `3,072` MiB, `git_dirty: false` at `b4d2da2`); report `runs/exp109b/report-r1.json`,
committed as [exp109b-selection-r1.json](exp109b-selection-r1.json).

**Re-issued, not edited (V-326).** The first card, `EXP-109` at `35a8445`, wrote its clauses as bold labels where
the record's cards use `- Field:` bullets, which `tests/test_workflow_contract.py` requires; a card is not edited
after its run, so the design was re-issued unchanged as `EXP-109b` and re-run, and `EXP-109`'s text is kept in
place, withdrawn. The first pass (`runs/exp109-job-r1.json`, `1,775.391` s, `2,912,329,728` B) is its replication:
**all `446` board rows agree on both arms' choices and counts**, as do the control block, the per-client table, the
sums and the verdict.

## The correction the premise needed

This mission was posed as "an oracle per-client selector recovers console `0 -> 6`, dark `10 -> 6`, light
`24 -> 77`". **Two things in that sentence are wrong, and the second is the one that mattered.**

1. **Those are not an oracle's numbers.** `6`/`6`/`77` are the **client-free** selector's *decoded* counts in
   EXP-108b (`s_decoded_exact`), which this pass re-measures identically. No client-identity selector was ever
   run in this record. The label-chosen instrument is a different figure: the family's best pitch pair at the
   stage origin per client, `2`/`15`/`43` exact.
2. **`10 -> 6` is not a recovery.** `mobile_dark_v4`'s committed stage count is `10`; a decoded `6` is a **loss
   of four boards**. Reading the decoded column as a rescue was the error - the no-regression clause is failed
   by the delivered selector, not by a hypothetical one. That is V-325, and the report that printed the column
   now says so beside it.

The arithmetic underneath is unchanged and closes: `446` rows = `444` representable + `2` unsupported truths,
control `34`/`444` stage and `300`/`444` granted, `34`/`446` and `301`/`446` over all rows, per-client rows
`146`/`150`/`150` and representable `145`/`149`/`150`, per-client stage `0`/`10`/`24` and granted
`106`/`44`/`150`. The two replay failures are the two unsupported truths and are EXP-108b's two.

## The census, per client

| client | boards | stage | granted | reach (family) | `S` exact | `S` decoded | `G` exact | `G` decoded | oracle `P` exact |
|---|---|---|---|---|---|---|---|---|---|
| `console_tv_v4` | `145` | `0` | `106` | `2` | `2` | `6` | `0` | `0` | `2` |
| `mobile_dark_v4` | `149` | `10` | `44` | `32` | `2` | `6` | **`2`** | `9` | `15` |
| `mobile_light_v4` | `150` | `24` | `150` | `75` | `44` | `77` | **`3`** | `14` | `43` |
| **sum** | **`444`** | **`34`** | **`300`** | **`109`** | **`48`** | **`89`** | **`5`** | **`23`** | **`60`** |

Every column sums to the total printed beneath it (`0+10+24 = 34`, `106+44+150 = 300`, `2+32+75 = 109`,
`2+2+44 = 48`, `6+6+77 = 89`, `0+2+3 = 5`, `0+9+14 = 23`, `2+15+43 = 60`), and the board column sums to the
`444` the control asserts.

Errors per client, stage / `S` / `G`: console `0.228310` / `0.221724` / `0.240138`; dark `0.066879` /
`0.100570` / `0.113054`; light `0.087600` / `0.089833` / `0.149967`. **The geometry arm is worse than the
committed read on all three clients**, not merely worse than the oracle.

## Why geometry cannot carry the choice

The arms are the same family, the same `30`-board selector population, the same `300` steps and the same
learning rate as EXP-108b; arm `S` here reproduces EXP-108b's selector **to the board** (`2`/`2`/`44` exact,
`6`/`6`/`77` decoded), so the only thing that changed is the input set. What geometry did with it:

- **It learned the split it could see.** The geometry arm put `141` of `145` console boards at radius `0.6`
  and only `4` at the stage origin, `81` of `149` dark boards and `113` of `150` light boards likewise. Console
  is trivially separable in these covariates (aspect `1.554` against `0.551` for both mobile clients) and it is
  the client whose stage count is `0`, so displacing it costs nothing and gains nothing.
- **It cannot see the split it needed.** The two mobile clients overlap in the same covariates: aspect
  `0.5510` vs `0.5512`, cell area `6.02` vs `5.65`, pitch `21.0`/`21.2` vs `17.6`/`18.3` px with a per-board
  standard deviation of `5`-`6` px. Their label-chosen preferences are **opposite** - `mobile_dark_v4` wants
  `v-only` (`15` exact against `7` for `both-axes`), `mobile_light_v4` wants `both-axes` (`43` against `26` for
  `v-only`). A scorer that cannot tell the two apart must average their preferences, and averaging them moves
  light off the rule that holds `24` of its boards.
- **The fit is degenerate, not underpowered.** The geometry arm's training loss (`2.076`) is *lower* than the
  feature arm's (`3.089`), and its census count is `5` against `48`. It fitted the partition its inputs can
  express (console vs mobile, displaced vs not) and not the choice the census scores.

So the answer to the question the mission poses is **no**: a selector restricted to these inference-observable
covariates does not preserve the oracle's per-client gains, and the no-regression clause cannot hold without
the client - `mobile_dark_v4` falls from `10` to `2` under both client-free arms, `S` and `G`. The gains are
real (`P` holds `2`/`15`/`43`, every client at or above its committed count) and they are bought entirely by
the client identity, which is not available at inference. **The selection route is closed as a rescue of this
family.**

## Scope - what this pass did not test

The covariates tested are the ones the card declared: image width and height, aspect, the stage's cell pitch
`|u|`/`|v|` and anisotropy, the board's pixel extent and position, and cell area. **Keypoint *spread* statistics
were not among them** - the variation in detected keypoint positions rather than their basis - and neither were
per-record colour or skin statistics. Those are record-observable and untested here; a selector that reads them
is the one variant that could falsify this closure. It is named as the next chunk, not claimed as a result, and
it would need its own card.

What this pass does not move: the family's reach (`2`/`32`/`75`) and its falloff (`106`/`76`/`5`/`0`/`0` at
`0`/`0.03`/`0.06`/`0.12`/`0.25` cells), the `2`-of-`145` tail recovery, the granted read (`396` of `444` at
`0.001025`), `read103b-unadmitted`, the `26.417x` wall, the frame admission's nulls and the `166` captures. No
product claim.

## Reproduce

```
.venv/Scripts/python.exe -X utf8 scripts/run_bounded.py --memory-mib 3072 --wall-seconds 2700 \
  --work-items 18000 --receipt runs/exp109-job-r1.json -- \
  '.venv\Scripts\python.exe' scripts/exp109_selection.py --card-commit=35a8445 \
  --declared-ceiling 2700 --output runs/exp109/report-r1.json
```

The control block fails admission before any arm is scored; the census population is the committed `446`, not
a sample of it; the tail client is `console_tv_v4` at `145` boards (V-322), with its gate `138`, move bar `14`
and carry bar `69` unchanged and unused by this verdict - the verdict is decided by regression, not by the tail.
