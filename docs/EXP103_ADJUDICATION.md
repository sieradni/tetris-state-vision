# EXP-103 adjudication - the mandated stage control did not reproduce, and the re-registration could not repair it

**Decision: `read103b-carries` is not admissible.** EXP-103's arm is a refusal (`control-diverges`, as stored),
the record's honest close is the finding that the **stage control is read-dependent**, and the enlargement
question therefore goes to the owner as a
[ruling request](RULING_REQUEST_STAGE_CONTROL.md). No fit was launched on the strength of EXP-103b.

Everything below is recomputed by `runs/_exp103_adjudicate.py` from the run's own report and receipt JSON; the
generated artifact is [exp103-adjudication.json](exp103-adjudication.json). No number here is copied from a
prose summary.

## 1. Both stored verdicts, recomputed from their own numbers

| | EXP-103 | EXP-103b |
|---|---|---|
| receipt | `runs/exp103-score-r2-job.json` (`passed`, exit `0`, `git_dirty: false`, head `06d251d`) | `runs/exp103b-score-r1-job.json` (`passed`, exit `0`, `git_dirty: false`, head `536e8d3`) |
| census decode | `398` of `444` at `0.000968` | `398` of `444` at `0.000968` |
| stage arm | `42` | `42` |
| thresholded ceiling | `381` at `0.001149` | same fit |
| bars | `321` / `341` / `367`; error `< 0.003502` | same |
| stored verdict | `control-diverges` | `read103b-carries` |
| recomputed, card's own rule | `control-diverges` | `read103b-carries` (its own control) |
| recomputed, **mandated** rule | `control-diverges` | `control-diverges` |

Both ladders are re-derived from the committed requirement alone: `444 - floor(0.000871 x 444 x 200) = 367`
oracle boards, `341 = 315 + ceil(0.5 x 52)` carries,
`321 = 315 + ceil(0.10 x 52)` partials on the committed EXP-102b
decode of `315` at `0.003502`.

## 2. The clause the authorizing mission mandated

EXP-103 was authorized on the condition that its card "reproduce the stage control `34/446`". The card
(`EXP-103`, committed at a clean head before any fit) made that an admission: *"The stage control must reproduce
on all `446` census boards: `34` exact, else `control-diverges`"*. The arm read **`42`**, and its
own rule returned `control-diverges`. That is not a bookkeeping slip to be argued around: it is the clause the
authorization named.

EXP-103b then replaced that clause with the census construction (`446` boards, `444` reachable, `2` unsupported
truths) and scored the same measurement. Its reasoning is right - the stage arm is `apply_mlp(model, ...)` at the
stage lattice, so its exact count is a property of the read being scored, and every committed `34` since EXP-083
was the same `192`-board read counted again. But right reasoning applied to a pre-registered clause *after* the
quality of the measurement is known is a protocol change, not a passing test. A control that is chosen once the
treatment has been seen cannot distinguish the treatment from the control. So:

- **`read103b-carries` is downgraded to `read103b-unadmitted`.** The measurement is not withdrawn - it is a
  measured fact about the reader, reproducible from `runs/exp103b/report-r1.json` - but it is not a verdict the
  record may act on as if the mandate had been met.
- **EXP-103 stands as `control-diverges`**, exactly as its own card stored.
- **The finding stands on arithmetic, not preference:** with the committed `192`-board read the stage arm is
  `34`; with the `1,535`-board read it is `42`; the stage
  arm therefore conditions on the read. No future card may use a read-dependent arm as a control, and the
  mandate as written cannot be satisfied by any experiment that refits the reader.

## 3. What the record still measures, and what it does not

Measured and reproducible: the enlarged fit reads `398` of `444` exact census boards at
`0.000968` per-cell error, against the committed EXP-102b decode's `315` at
`0.003502` (`+83`), near/far `228`/`170`
against `156`/`144`, with its own thresholded read at `381` at
`0.001149`. Admissions proven in that receipt: emitter `400` pairs at `0.0`,
decode read-out `200` logits at `0.0`, replay `0` failures on `444`, fit population `1,535`
boards / `307,000` cells disjoint from the census.

Not measured, and not claimed: that this is a pre-registered result under the mandated control. The board count
(`398`) is above the `367` oracle count while the per-cell error
(`0.000968`) is above the committed `0.000871` - so even under its own card the
arm is `carries`, never `oracle`, and no sentence may read it as reaching the requirement. The declared
prediction bound `341 <= E <= 380` was **missed** on the high side by
`18` boards; what held was the verdict and the direction of the error.

## 4. Corrections made to the record

- `docs/EXP103_ENLARGED_FIT.md` no longer presents `read103b-carries` as the verdict; it states the measurement,
  the void, and this adjudication.
- `docs/DIRECTION.md` addendum fifty-one is corrected in place and addendum fifty-two records the adjudication.
- The eighteenth checkpoint is corrected and a nineteenth records the ruling request.
- `README.md`, `docs/PLAN.md` and `docs/SESSION_HANDOFF.md` state the unadmitted status wherever they stated a
  verdict.
- Two receipts cited by EXP-103b's card were `git_dirty: true` (`runs/exp103-probe-job.json`,
  `runs/exp103-smoke-r4-job.json`, both at `fff8ed3`). They are superseded by clean re-runs at `9a1e789`
  (`runs/exp103b-probe-job.json`, `runs/exp103b-smoke-job.json`), which are the receipts this adjudication cites.
- Every failed attempt remains visible: `runs/exp103-score-r1-job.json` (`failed`, fit-admission refusal),
  `runs/exp103-score-r2-job.json` (the voided pass), `runs/exp103-suite-r1-job.json` (`failed`, stale citation),
  and the four dirty smoke attempts.

## 5. What this decides, and what needs the owner

Direction B's population lever is measured but not licensed: the record may not enlarge again under the same
mandate until the control question is settled by the owner, because every enlargement refits the reader and so
every enlargement moves the stage arm. The
[ruling request](RULING_REQUEST_STAGE_CONTROL.md) names three options with their board and cell counts, their
evidence and their compute cost. No fit was launched in this pass; the `166` captures (`0/166` admissible) and
the product-frame ruling are untouched.

## 6. The prices, rebuilt as one chain

The first version of the ruling request priced the *projected* population (`3 x groups - 1` boards) and printed the
*declared cap* beside it, so each option read as a board count one larger than the cell count belonged to - the
same failure class as the `307,200`-cell figure EXP-103's own admission caught, one board wide instead of two
hundred cells wide. Every figure is now one derivable chain, recomputed from `exp103-adjudication.json` and the
measured rates (`0.1161` s/board features, `0.3447` s/board fit, `234.9` s census):

| groups | board cap | cells | seconds (features + fit + census) | declared ceiling | cache MiB (`float64` / `float32`) |
|---|---|---|---|---|---|
| `1,024` groups | `3,072` (cap) | `614,400` | `356.66` + `1058.92` + `234.9` = **`1650.48`** | `1800` | `740.6` / `370.3` |
| `2,048` groups | `6,144` (cap) | `1,228,800` | `713.32` + `2117.84` + `234.9` = **`3066.06`** | `3300` | `1481.2` / `740.6` |

The cap is `3 x groups` because the builder takes at most three views per group; the population it keeps is
measured at run time and was `1,535` boards (`307,000` cells) for
a `1,536`-board cap at `512` groups, one incomplete view dropped. Every price is computed
on the cap, which is the larger number. `runs/_exp103_repair.py` raises if any row's `board cap x 200`
disagrees with its cell count, and `tests/test_ruling_arithmetic.py` enforces the same relation inside the suite.

These are the ruling's prices, not a suite result: the record's spend gate is
`runs/exp104-suite-r8-job.json` at `7d19cbb`, with `runs/exp104-suite-r9-job.json` at `83b1d5d`
covering the commits between that run and this text.
