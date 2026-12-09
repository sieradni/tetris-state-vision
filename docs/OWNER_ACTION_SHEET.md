# Owner action sheet - the three questions waiting on a signature

**Status.** Docs-only, written 2026-11-29 against the committed record. This page consolidates the three owner
asks: each one's single question, its options with the prices already computed for them, the corrected reason it
is the owner's, what a yes buys and does not buy, and what stays blocked. **It records the answers the owner
gives and recommends none of the options** - no answer is invented, and every figure is quoted from a document
named beside it rather than computed on this page.

**Recorded answers.** **1** and **3** were approved on 2026-11-29; **2** was answered **no** on 2026-12-02. Ask 1 is closed rather
than pending: the owner confirmed the authorization was already given, that resources do not restrict run
length or size, and that the size is a card parameter - recorded as the decision rights in `AGENTS.md`. The
frame approval admits a card against the stage frame and buys no product claim: the abstention instrument is
still `coverage-null` until it is re-measured.

These are the ruling's prices, not a suite result: the record's spend gate is
`runs/exp104-suite-r8-job.json` at `7d19cbb`, with `runs/exp104-suite-r9-job.json` at `83b1d5d`
covering the commits between that run and this text.

| # | Question | Stated in full | Recorded answer | Still blocked |
|---|---|---|---|---|
| **1** | Which control, and at which size, may the next enlargement use? | [RULING_REQUEST_STAGE_CONTROL.md](RULING_REQUEST_STAGE_CONTROL.md) | approved 2026-11-29; size is a **card parameter** | nothing - the enlargement proceeds under a card |
| **2** | May the `166` captures support unsupervised adaptation only, after your review, and how may their pixels be reached? | [EXP076_BLOCKED.md](EXP076_BLOCKED.md) section 7 | **no**, 2026-12-02 | nothing is blocked: the real-capture path is **closed** (Step 3a, M3 real-image items 4-5, P4's real-capture half) |
| **3** | May a deterministic geometry stage ship as a product inference component, under the measured `1.695097` cells? | [FRAME_ADMISSIBILITY.md](FRAME_ADMISSIBILITY.md) section 7 | approved 2026-11-29: **yes** | a product number (coverage re-measurement); the coverage product |

Nothing else in the record is waiting on the owner. Section 4 lists the items that are settled, dormant or
lapsed and are **not** being re-asked.

## 1. The control and the size

### The single question

The next enlargement cannot satisfy the mandate as written, because the stage arm is the scored read: `34` of
`446` with the committed `192`-board read and `42` with the enlarged `1,535`-board one. **Which control may the
next enlargement be pre-registered under, and at which size - `1,024` groups (`16x` the committed read's boards)
or `2,048` groups (`32x`)?**

### The options, with their recorded prices

| option | what it authorizes | recorded price |
|---|---|---|
| **A** - keep the stage mandate | nothing that can run: every enlargement refits the reader and moves the stage arm | `0` s - the experiment is unrunnable as specified |
| **B.1** - census construction at `1,024` groups | one enlargement at `16x` | board cap `3,072`, `614,400` cells, `356.66` + `1058.92` + `234.9` = **`1650.48`** s, ceiling `1800` s, cache `740.6` MiB (`float64`) or `370.3` MiB (`float32`) |
| **B.2** - census construction at `2,048` groups | one enlargement at `32x` | board cap `6,144`, `1,228,800` cells, `713.32` + `2117.84` + `234.9` = **`3066.06`** s, ceiling `3300` s, cache `1481.2` MiB (`float64`) or `740.6` MiB (`float32`) |
| **C** - add the frozen-read control | composes with either size; refits the committed `192`-board read inside the run and requires it to read `34` and `301` of `446` before the treatment is scored | about **`187`** s per run (`70` s refit + `117.5` s census stage pass) |

The declared cap is not the population. At `512` groups the cap was `1,536` boards (`307,200` cells) and the
population kept was `1,535` (`307,000`); the same drop projects `3,070` boards at `1,024` groups and `6,140` at
`2,048`. Those projections are not prices: every second and byte above is computed on the cap, so a population
that comes in under it cannot exceed the ceiling.

### Why it is the owner's, stated correctly

Earlier text on this question rested the ask on a general claim - only the owner can say which control authorizes
the next enlargement - which reads as though the ruler a verdict is judged against were the open question. That
overstates what is open: the technical half is settled arithmetic. The stage arm is
`apply_mlp` at the stage lattice, so it conditions on the read - `34` at `192` boards, `42` at `1,535` - and no
choice of control can make a refit reproduce `34`.

The binding reason is the **scope of the authorization that commissioned EXP-103**. That authorization priced one
enlargement at `8.0x`: `512` of the training split's `6,912` groups, under the stage control. B.1 and B.2 are
`16x` and `32x`, so an agent that re-registered a better control at either size would be spending outside the
authorization it was given, whatever the control's merits. The control clause is the owner's because it is a
term of the owner's grant.

Option C is the exception, recorded so it is not mistaken for a third ask: a stricter control that can be
written into a card and pre-registered needs no approval. It cannot repair `read103b-unadmitted` retroactively,
and it does not lift the `8.0x` limit. That repair has since been made forward rather than backwards: EXP-111 ran
the enlargement on its own pre-registered card and found it not admitted (`exp111-indeterminate`,
[EXP111_ADMISSION.md](EXP111_ADMISSION.md)).

### What a yes buys

- B.1 or B.2: one pre-registerable enlargement at a declared cap, asking whether per-cell error follows the
  board count down past `8x`. The `512`-group measurement is the prior.
- C: the failure mode that voided EXP-103b becomes an automatic refusal instead of a silent pass.

### What it does not buy

- It does not admit EXP-103b. `read103b-unadmitted` stands: `398` of `444` at `0.000968` is above the `367`-board
  oracle count but above the committed `0.000871` per-cell requirement, and the `+83` is a measured fact, not a
  licensed result. The enlargement itself is now decided on its own card instead: EXP-111 at `1,024` groups read
  `404` of `444` at `0.000833333` with clustered interval `[0.000564330, 0.001131243]`, which covers the
  requirement, so it is **not admitted** (`exp111-indeterminate`).
- It does not move the `0.000871` requirement, the `34/446` history, or any threshold.
- It does not turn the projected population into a price.
- C does not make EXP-103b's pass pre-registered after the fact.

### What remains blocked

Nothing on this ask: the control is approved and the size is the card's to declare. What still stands is the
evidence: `read103b-unadmitted` stands as a pass, the first pre-registered enlargement card (EXP-111) has
produced its receipt, and that receipt decides the enlargement **not admitted**.

### Answer

```
control:  stage / census-construction / census-construction + frozen-read
size:     1,024 / 2,048 / no enlargement
```

**Recorded 2026-11-29: approved, and settled as a card decision.** The control is approved; the size is chosen
by the card under the decision rights in `AGENTS.md`, which sets its own ceiling and disk budget. One
consequence is already priced: the frozen-read control adds `~187` s on top of the option it guards, so at
`1,024` groups the card must restate the ceiling and at `2,048` groups it fits under `3300` s.

## 2. The `166` captures

### The single question

**May the `166` real drafts support unsupervised adaptation only - after your plausibility review, under an
adaptation-only grant - and how may their pixels be reached: copied into this workspace, read in place, or not
at all?**

### The state

| field | value |
|---|---|
| frames | `166` |
| `permission.training: true` | `0` |
| `permission.evaluation: true` | `0` |
| `review.status: draft` | `166` |
| `population: unclassified` | `166` |
| frames with an annotation | `0` |
| group fields resolved (`session`, `ancestry`, `skin_family`, `renderer_family`) | `0` |

The manifest's `image_root` is `C:\Users\micha\Code\tetrguide\data\raw_screenshots` - a neighbouring repository,
and `AGENTS.md` states that `tetrguide` is not a dependency of this project and that neither its data nor its
tree may be used as an experiment input from here.

### The options

| option | what it permits |
|---|---|
| copy the frames in, adaptation-only grant, after review | a card for Step 3a becomes pre-registerable here |
| authorize reads in place, adaptation-only grant, after review | the same, without copying the pixels |
| no | the real-domain question stays unmeasured |

### Why it is the owner's

Two independent reasons, either sufficient:

1. **The review and the permission fields are the owner's by rule.** `AGENTS.md` rule 2 limits human effort to
   "could this board occur in a real game" and nothing more, and states that the review record is not a benchmark.
   Setting the fields is the owner's provenance and plausibility review, not an agent action.
2. **The pixels are not here.** The frames live in `tetrguide`, which is not a dependency; copying them in, or
   authorizing reads in place, is a user decision independent of the review.

**The only grant on offer is adaptation-only.** `AGENTS.md` rule 1 confines real captures to unsupervised
adaptation and review - "do not introduce a human-labelled dataset, scrape a labelled corpus, or treat the 166
real captures as training labels" - and rule 2 makes the review record not a benchmark. `permission.training:
true` would require rewriting rule 1 first; this sheet does not ask for that, and no answer to this question
needs it.

### What a yes buys

- Step 3a - unsupervised adaptation on unlabelled captures, measured by reconstruction and cycle consistency
  only - becomes admissible.
- M3's real-image items 4-5 and P4's real-capture half acquire a population.

### What it does not buy

- No labelled benchmark, no cell annotation and no per-board correction: the review answers "could this board
  occur" and nothing else.
- No accuracy, calibration, coverage or release figure, and no product claim. `0/166` admissible changes through
  the review, not through a run.
- No training labels, under any answer that keeps rule 1.

### What the no closes

Step 3a, M3's items 4-5, P4's release measurement over real captures, and every real-domain sentence in the
record. They are closed by the owner's answer, not deferred: no card, no review and no run re-opens them, and
the tool ships against readable populations with abstentions counted ([READ_TOOL.md](READ_TOOL.md)).

### Answer

```
captures:  copy in / read in place / no
grant:     adaptation-only
```

**Recorded 2026-12-02: no.** The captures stay `0/166` admissible, every review stays `draft`, and the
refusal buys nothing: it is not a grant of adaptation, of reads in place or of a labelled benchmark. What it
closes is the path itself: Step 3a, M3's real-image items 4-5, P4's real-capture half and every
real-domain sentence in the record are closed rather than deferred, so no real-capture result and no `95%`
real-population number will be claimed, not even as a future object. The release deliverable is the
readable read ([READ_TOOL.md](READ_TOOL.md)), and the owner's physical custody of the frames is unchanged.

## 3. The product frame

### The single question

**May the deterministic stage run as a product inference component - and if so, under the measured `1.695097`
cells on the fifteen held-out boards?**

### The state

`DIRECTION` section 3 admits deterministic geometry only as a measurement *instrument* or a *teacher*, "labelled
as one", and requires a generalization argument for any hand-built stage that survives. The stage's cross-domain
figure is `1.695097` cells on the fifteen held-out boards, against `2.612290` on the training mix and up to
`13.144084` on one training client (`arcade_neon_v4`, V-249). `FRAME_ADMISSIBILITY.md` section 3 called this "not
refused; it is undecided" before the answer: the inference-path wording was what stood open, not the
measurement.

### The options

| option | what follows |
|---|---|
| yes - the stage frame may ship | the product read target becomes "the read at the stage frame plus whatever abstention survives a re-measurement"; a coverage card would be new and pre-registered, with its own admission and kill criteria |
| no - it may not | there is no admissible product frame; the honest deliverable is the wall plus the certified instrument read, reported as such |

### Why it is the owner's

It is a change to a direction rule - what may enter the inference path - not a measurement that could come out
either way. `DIRECTION` section 3 is the rule that decides it, and only its author can loosen it; the same
category as the `0.25`/`0.10` bars and the `5.0` s budget, which [DECISION_AUDIT.md](DECISION_AUDIT.md) section 3
keeps the owner's.

### What a yes buys

The one runtime frame the reader could be shipped under that is not label-derived, and the right to write a card
against it.

### What it does not buy

- Not a product. The abstention instrument is `coverage-null`: full coverage reproduces `0.847703`, dropping the
  flattest third lowers the read to `0.833898`, and the only point above the bar is one board at `0.925620` on
  `6.7%` coverage.
- Not the read to go with it. At the `240`/`1,024` baseline the stage-frame read is `0.756720` at `11.7667%`
  per-cell error, and any pointwise read-out of these weights is wrong on at least `2.300%` of cells even with
  the frame granted - `26.417x` the support requirement.
- Not the release gate, which needs `95%` exact on the readable population with abstentions counted as failures.

### What remains blocked

Any product-frame claim, the coverage product, and the frame P4's release measurement would be taken at. A "no"
does not close the programme: it fixes the deliverable as the wall plus the certified `0` / `2,986` read (`28` of
`28` exact boards with the granted frame).

### Answer

```
product frame:  yes (stage frame, under 1.695097 cells) / no
```

**Recorded 2026-11-29: yes.** The stage frame is admitted as a product inference component under the measured
`1.695097` cells on the fifteen held-out boards. What that licenses is a pre-registered card against the stage
frame, with coverage re-measured; it is not a product, accuracy or release claim, and `DIRECTION` section 3's
instrument-only wording is amended by the pass that writes that card.

## 4. What the owner is not being asked

**None of these needs anything from the owner.** They are settled, dormant or lapsed, and none is re-opened or
re-asked here.

| # | Item | Status | Why it is not an ask |
|---|---|---|---|
| 4 | D1 corpus v4 admission, D2 the `0 -> 2.5`-cell pricing curve, D3 the three-seed GPU re-baseline | answered 2026-11-19; D2/D3 made non-blocking | [OWNER_DECISIONS.md](OWNER_DECISIONS.md) section 8. The small-baseline v4 gate ran instead (`432` cases, `corpus-valid`, `0` defects, `98.0` s); the `20,000`-case EXP-015 scale-up is deferred, and any re-pricing of `0.25`/`0.10` would be a new decision, not a re-ask of this one |
| 5 | Sequencing S1 (plan order) or S2 (price-first) | directed: corpus first | [OWNER_DECISIONS.md](OWNER_DECISIONS.md) section 8, "Sequence" |
| 6 | The M3 operating-point precision/recall budget | lapsed - the condition never fired | [M3_OCCUPANCY_RANKING.md](M3_OCCUPANCY_RANKING.md): the budget was reserved to the owner only if the ranking came back informative, and the recorded sweep re-derives `uninformative` at AUC `0.7491` and best F1 `0.3470` |
| 7 | The `60`-artifact re-issue before a new head or target | agent-side, and not required | [REISSUE_REPRICING.md](REISSUE_REPRICING.md): the executable contract pins one live catalogue digest and the `60`-artifact pass was a pricing error |
| - | the `5.0` s budget, `0.25`/`0.10`, adopting the coverage product | dormant, not asked | [DECISION_AUDIT.md](DECISION_AUDIT.md) section 3 keeps them the owner's; nothing on this page opens them |

## 5. Verification of this page

- Every question, option, figure and path above was checked against the tree in this pass: the ruling's chain
  reproduces from `docs/exp103-adjudication.json` (`scripts/exp103_pricing_audit.py`), the capture counts and the
  `image_root` are quoted from [EXP076_BLOCKED.md](EXP076_BLOCKED.md) section 2, and the frame figures from
  [FRAME_ADMISSIBILITY.md](FRAME_ADMISSIBILITY.md) sections 3 and 5.
- The docs-only contracts are `tests.test_ruling_arithmetic`, `tests.test_plan_contract`,
  `tests.test_workflow_contract` and `tests.test_evidence_contract`; their result is recorded in the commit that
  adds this page, not in the page.
- This page describes asks and records only the answers the owner has given. It changes no threshold, price,
  receipt or card, and it records the owner's answer to ask 2.
