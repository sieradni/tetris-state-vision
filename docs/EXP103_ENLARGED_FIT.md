# EXP-103 - unadmitted: the enlarged fit measured, the stage control did not reproduce

**Status: `read103b-unadmitted`** as a pass. The enlargement's live status is EXP-111's
`exp111-indeterminate`: `404` of `444` at `0.000833333` with clustered interval
`[0.000564330, 0.001131243]`, not admitted ([EXP111_ADMISSION.md](EXP111_ADMISSION.md)).
The enlarged fit was measured on the committed census and it moves the read -
`398` of `444` exact boards at `0.000968` per-cell error against the committed
EXP-102b decode's `315` at `0.003502` (`+83`) - but the
authorizing mandate required the card to reproduce the stage control `34/446`, the card made that an admission,
and the arm read `42`. EXP-103 therefore closed `control-diverges` by its own rule, and the
re-registered pass that followed could not repair it: its control was chosen after the number was known.
[The adjudication](EXP103_ADJUDICATION.md) states the reasoning and recomputes both verdicts from the receipts.

## 1. What was measured

| arm (of `444` reachable boards) | exact | per-cell error | near / far |
|---|---|---|---|
| stage arm with this fit (read-dependent) | `42` | `0.124122` | `42` / `0` |
| thresholded granted, this fit | `381` | `0.001149` | `220` / `161` |
| exact decode, this fit | **`398`** | `0.000968` | `228` / `170` |
| committed EXP-102b decode, `192`-board fit | `315` | `0.003502` | `156` / `144` |

The board count is `31` above the `367`-board oracle count while
the per-cell error is above the committed `0.000871`: under its own card the arm is `carries`, never
`oracle`, and it is not adopted. The declared prediction bound `341 <= E <= 380` was missed on the high side by
`18` boards.

## 2. Why the verdict is not adopted

The mandate, the card's clause and the measurement are in
[EXP103_ADJUDICATION.md](EXP103_ADJUDICATION.md) sections 1-2. In one line: a control that moves with the
treatment is not a control, and a control chosen after the treatment is seen cannot license the treatment. The
finding - the stage arm is the scored read, so it is read-dependent - is established by arithmetic
(`42` with this fit against `34` with the committed one) and is itself the useful result.

## 3. Admissions that did hold

Proven inside `runs/exp103b/report-r1.json` before any census board was believed: protocol control
(`446` boards, `444` reachable, `2` unsupported truths); fit population exactly `1,535`
boards / `307,000` cells at the committed read's `158`-feature width, groups
`0..511`, disjoint from the census's first group `6912`; the decoder returning the truth on every reachable board
given `+12`/`-12` margins (`0` failures on `444`); the vectorised emitter agreeing with EXP-094's scalar
reference on `400` pairs and the granted read-out equalling the committed `apply_mlp` on `200` logits, both at
`0.0`.

## 4. Execution

`runs/exp103-score-r2-job.json` (`passed`, `git_dirty: false`, head `06d251d`, `766.898` s)
and `runs/exp103b-score-r1-job.json` (`passed`, `git_dirty: false`, head `536e8d3`,
`793.841` s) both ran inside a declared `1,500` s ceiling. Retained failures:
`runs/exp103-score-r1-job.json` (`failed`, fit admission refused `307,000` against a card that had written
`307,200`, no board scored), `runs/exp103-suite-r1-job.json` (`failed`, stale gate citation), and four dirty
smoke attempts superseded by `runs/exp103b-smoke-job.json` at `9a1e789`.

## 5. What this leaves

The enlargement question, with three named options and their counts and costs, in
[RULING_REQUEST_STAGE_CONTROL.md](RULING_REQUEST_STAGE_CONTROL.md). No fit was launched in this pass.
