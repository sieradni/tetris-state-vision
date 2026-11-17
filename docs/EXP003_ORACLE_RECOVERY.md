# EXP-003 - procedural-renderer oracle-start recovery

Status: **pass, 2026-11-17.** Receipt [exp003-oracle-recovery.json](exp003-oracle-recovery.json),
card [EXPERIMENT_CARDS.md](EXPERIMENT_CARDS.md#exp-003---procedural-renderer-oracle-start-recovery),
instrument `src/tetris_vision/render_compare.py`, harness `scripts/exp003_oracle_recovery.py`,
contracts `tests/test_render_compare.py` and `tests/test_exp003_receipt.py`.

## The question

Candidate B (learned canonicalization) is retired: two independent mechanisms missed the
`0.25`-cell registration bar at `3.032` and `2.333` pooled mean cells
([EXP001B_RENDER_COMPARE.md](EXP001B_RENDER_COMPARE.md)). Before any learned re-renderer is
commissioned, EXP-003 asks the cheap question the card ranks first: with the **existing**
procedural corpus-v3 renderer and **no training**, does re-rendering a hypothesised board and
comparing it with the capture identify the discrete state under client variation, and does the
residual rank the true state above a wrong one?

`DIRECTION.md` section 5 asks for the cheap decisive instrument before the run. This is that
instrument: `0.2` GiB of report and no weights, `67` s of scoring.

## What the instrument does

For each held-out client case the truth is the generator's own state. The instrument

1. warps the capture and every hypothesis onto the board's own canonical cell frame - the same
   raster the refusal mechanism used (margin `6.0` cells, `8` px per cell, `176x256`, one
   homography, `grid_sample` with `align_corners=False`), so a client's scale, aspect and rotation
   are normalised away and each cell owns an `8x8` block;
2. re-renders a hypothesis through the **unchanged** `render_v3.render_case` at the case's own
   client, using the case's render seed offset by a declared constant and the smallest offset whose
   cell-size draw reproduces the capture's cell size. The geometry is therefore identical - the
   harness refuses a hypothesis whose lattice, canvas or layout differs from the record - and only
   the renderer's stochastic detail (panel bleed, mino texture, effects, occluder placement) is
   redrawn. Re-using the capture's own seed would reproduce its bytes and prove nothing;
3. scores the mean absolute RGB difference over the board interior, and hill-climbs the board
   blind: the `4` highest-residual cells are proposed each scan, all `8` cell values (`empty` plus
   the seven pieces) are tried at each, the best strictly improving single-cell move is accepted,
   and the loop runs the `2` scans the perturbation has sites for - at most `57` renders per
   capture, `59` including the two baselines.

Perturbation and scoring are the pre-run amendment's: one observable locked cell removed, plus one
retyped cell **only** where the client's ink names a single type, and recovery is scored over those
sites against the renderer's own image-supported labels, so an aliased client is never charged for
a type its pixels cannot name.

## Population

`EXP-001`'s enumerated P1 (development plus audit held-out cases), the `326` with all four board
corners inside the capture, then the `301` whose locked board is non-empty - `328` total, `2`
cropped coverage failures, `25` empty boards. The `32` cases are the declared stride draw
`index(i) = round(i * 300 / 31)` over that canonical order: `28` development and `4` audit, `10`
`heldout_custom_same`, `10` `heldout_mobile_dark`, `12` `heldout_handheld_1bit`, and every
archetype except `garbage` represented (`cheese` 4, `sparse` 5, `tower` 5, `overhang` 4, `parity` 4,
`well` 3, `flat` 2, `combo` 2, `dense` 1, `messy` 1, `tspin` 1).

`42` perturbation sites in total: `32` removals plus `10` retypes, because only
`heldout_mobile_dark`'s hue-rotated palette names one ink per piece; the one-bit and two-colour
clients alias every type, so per the amendment their cases carry the removal site alone. That is a
property of the population, not of the recovery: it is the same identifiability the corpus labels
report.

## Result

| Client | Cases | Sites | Recovered | Mean latency |
|---|---|---|---|---|
| `heldout_custom_same` | 10 | 10 | **10** | 1.258 s |
| `heldout_mobile_dark` | 10 | 20 | **20** | 0.740 s |
| `heldout_handheld_1bit` | 12 | 12 | **12** | 0.620 s |
| **pooled** | **32** | **42** | **42** | **0.857 s** |

- **Recovery.** `42/42` sites restored (`1.000` pooled), `32/32` cases fully recovered, `0` cases
  untouched. The perturbed start scores `0/42` by construction, and whole-board agreement moves
  from `0.9934375` to `1.0000000` - the honest figure for "how many cells were wrong", and the
  reason the card's original `90% of cells` bar was replaced before the run (see below).
- **Ranking.** The true state's residual is below the perturbed state's in **32/32** cases
  (AUC `1.000`). The residual gap is the interesting number: on `heldout_mobile_dark` the true
  state's residual is `0.00141` against the perturbed state's `0.00373` (a `60.2%` drop), but on
  the two aliased clients it is `0.02044` vs `0.02102` (`2.8%`) and `0.02738` vs `0.02888`
  (`5.3%`): the one-cell signal is a few per cent of the renderer's own noise floor, and it still
  orders correctly in every case because both hypotheses are drawn with the same seed, so the
  nuisance is shared and the difference is state.
- **Search behaviour.** Every accepted move (`42/42`) landed on a perturbation site - the loop
  never wandered - and `41/42` sites were already in the first scan's four-cell proposal, the
  remaining one entering after the first accepted move.
- **Latency.** Mean `0.857` s, median `0.724` s, p95 `1.421` s, max `1.456` s per capture at `59`
  renders each, against the card's `2.0` s mean bar, and `heldout_custom_same` is the slowest
  client at `1.258` s mean. The figure is host-sensitive: the pre-fix run of the same instrument
  measured `1.017` s mean and `1.691` s p95 on a loaded host, with one `3.014` s capture, so the
  margin is about a factor of two rather than an order of magnitude, and the committed receipt is
  the one to cite.
- **Cost.** `66.8` s wall (`69.0` s supervisor), `375,201,792` B peak job commit against a
  `1,610,612,736` B ceiling, `32` work items, receipt in `docs/`.

Reading: **`recover-passes`** - site recovery `>= 0.95`, ranking AUC `>= 0.90`, mean latency
`<= 2.0` s. Per its card, render-and-compare is admitted as the refiner and abstention instrument;
the coverage-product fallback is not triggered.

## What this does and does not show

It shows that the exact renderer **is discriminative at the discrete-state scale** on clients it
was never tuned for: a one-cell change of a 200-cell board is visible in the residual, rankable, and
recoverable by blind search in about a second, for a client whose skin, palette, blur, JPEG and
effects are all outside the training mix. That is the property a learned re-renderer would have to
inherit, and the reason C stays alive as a component after B's retirement.

It does **not** show any of the following, and none of these is implied by the pass:

1. **Nothing about finding the board.** The geometry is the generator's own lattice - oracle
   start. Registration is exactly what B failed at (`2.3` cells out), and this run does not move
   that number. The next instrument this result makes worth running is geometry refinement from a
   *perturbed* quad under the same residual, not a learned renderer.
2. **Local, not global, recovery.** The perturbation is `1`-`2` cells of `200`, so the search space
   is small; this measures local identifiability, not recovery from a wrong board. A five-cell or
   wrong-archetype start is a different experiment.
3. **The retype half is thin.** Ten cases (`heldout_mobile_dark`) carry it; the other `22` carry a
   removal alone, so pooled recovery is dominated by the easiest signal - a whole cell of ink
   appearing or disappearing.
4. **Shared nuisance draw.** Both hypotheses share one render seed, which is what makes a `2.8%`
   gap rankable. A deployment whose renderer cannot reproduce its own draw would add the floor's
   variance to both sides, and gaps this small could flip. That is the honest second mechanism to
   declare before any latency or accuracy claim rests on this instrument.
5. **No learned component, no accuracy claim.** This is a renderer-identification instrument on
   synthetic clients. It says nothing about real captures, and it is not a model result.

## Reproduction

```
$ .venv/Scripts/python.exe scripts/run_bounded.py --memory-mib 1536 --wall-seconds 1800 \
    --work-items 32 --receipt runs/exp003-r2-job.json -- bash -c \
    '.venv/Scripts/python.exe scripts/exp003_oracle_recovery.py \
       --receipt docs/exp003-oracle-recovery.json --cases 32'
```

The receipt was regenerated once, before commit, after the standing direction guard
(`tests/test_corpus_audit.py::DirectionGuardTests`) refused the instrument's `from .clients import`:
`render_compare` now declares its own piece order, with a contract test that it still matches the
generator's, and the run was repeated so the recorded source hashes are the committed ones. The
superseded receipt is preserved as `runs/exp003-oracle-recovery-superseded-r2.json` with the same
verdict (`42/42`, AUC `1.000`, `1.017` s mean) and a slower host.

The receipt records the population, the draw indices, the declaration (scans, proposals, value
space, tolerance, re-render rule, perturbation rule, scoring rule), the per-case sites, residuals,
scan proposals, accepted moves and latency, and the SHA-256 of `play.py`, `clients.py`,
`render_v3.py`, `m2_stream_v3.py`, `render_compare.py`, `refine.py` and the harness itself.
`tests/test_exp003_receipt.py` re-derives every published summary from the per-case rows,
recomputes the draw from the population size, refuses a site whose label was unobservable, and
re-checks the reading against the numeric rule.
