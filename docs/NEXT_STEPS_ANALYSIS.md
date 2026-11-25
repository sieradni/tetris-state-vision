# Where the programme is, and the instrument it is missing

Status: **analysis and proposal, 2026-11-25. Not binding, not a card.** This page adds no direction,
retires nothing and admits no run. Every arm it names still needs a card in
[EXPERIMENT_CARDS.md](EXPERIMENT_CARDS.md) with the seven answers of [DIRECTION.md](DIRECTION.md)
section 2 and an admission receipt before it launches. Its purpose is to answer one question the
record has never asked as a whole: **is the hill the programme is climbing attached to the summit it
is aiming at?**

Every figure below is a committed number repeated for the argument, not a new measurement. The
receipt that carries each one is named where it appears; nothing here is recomputed in this pass, so
this page makes no verification claim of its own.

## 1. The state, as a single table of ceilings

The programme's goal is a **tail event** - 95% of boards exact, ~200 labelled cells per board
(CORE_GOALS goal 6, EXACTNESS_ARITHMETIC section 1). The programme's working metric is a **per-cell
average** - occupied-cell F1 at a crossing. Four numbers have been measured that sit on that ladder:

| # | Object | F1 at `0.0` | per-cell error | exact boards implied (`(1-e)^200`) | receipt |
|---|---|---|---|---|---|
| 1 | information ceiling: 30 statistics, **true lattice** | `0.974763` | `0.54%` | `34%` | `docs/evidence/m48-geometry-read-r2/scope.json` |
| 2 | incumbent reader (`runs/exp026-fit`), **granted** lattice | `0.898894` | `4.27%` | `1.6e-4` | `runs/exp029-read.json` |
| 3 | incumbent reader, **deterministic stage** lattice | `0.847703` | `6.30%` | `2e-6` | `runs/exp035-read.json` identity gate |
| 4 | current baseline (`240`/`1,024` v4-native), stage lattice | `0.756720` | `11.77%` | `1e-11` | `runs/exp044-read-d240.json` |
| - | **the release gate** | `~0.9993` | `0.026%` | `95%` | CORE_GOALS goal 6 |

Three things follow arithmetically, and they are the whole of this memo.

**(a) The programme's own replacement bar is not a step toward the gate.** EXP-040 priced the
existing head's best possible readout at `0.862637` F1 with a label-chosen threshold, at `0.05`
per-cell error. In exact-board terms that is `0.0035%` exact - **four and a half orders of magnitude
below the gate**. Six arms (EXP-041 to EXP-046) were spent moving toward a bar that, even if met
exactly, leaves the release gate unreachable by construction. Nothing was wrong with those cards
individually; the bar they inherited was a per-cell proxy whose own ceiling does not touch the goal.

**(b) Even the information ceiling does not reach the gate.** The best *any* per-cell read has
measured out of these pixels is `0.54%` per-cell error (M48, the converged logistic read on thirty
colour statistics at the true lattice) - `20x` more error than the gate's `0.026%` needs. At `0.54%`
and independence, `34%` of boards are exact, and the design effect on per-cell error
(`1.19`-`2.87`, M3_WIDENED_DECIDING_POPULATION) makes the real figure worse. **A learned reader that
perfectly imitated the best fixed statistic would still fail the gate by a factor of three.** This
is stated in EXACTNESS_ARITHMETIC section 3 and has never been acted on: it means the reader is not
the only wall, and possibly not the binding one.

**(c) The one mechanism that changes the exponent was never validly tested.** Constraints convert a
per-cell average into a per-board tail only if the constraint set is *true*. EXP-035 used a column
prefix from the floor - and the simulator's own boards contain holes ("ordinary stacks and garbage
holes survive", `src/tetris_vision/play.py` line 117), so its decoder could not represent any board
with an overhang. The measurement is consistent with that reading and not with "structure is empty":
on the granted-lattice arm, which starts from the truth-plus-noise, the decoder made the read
**worse** (`4.2667% -> 4.4667%` per-cell) and gained no board. A decoder that perceives the truth
better than the inputs it is given is a false constraint, not a null mechanism. EXP-035 therefore
closes **skyline projection** (already closed as a hand transform, M15/M24) and leaves joint
constrained decoding - MODEL_DESIGN S3's learned validity prior - unmeasured.

## 2. The regression the cards did not draw

At the same stage lattice, on the same fifteen boards, scored by the same instrument:

| checkpoint | per-cell error | F1 |
|---|---|---|
| `runs/exp026-fit` (incumbent, v3-trained) | `6.30%` | `0.847703` |
| `runs/exp044` `240`/`1,024` (best of the v4-native family) | `11.77%` | `0.756720` |

and with the target lattice granted the same pair reads `0.898894` against `0.797222` (EXP-029 vs
EXP-045's oracle arm, `-0.115672`). The v4-native family is a `2.8x`-worse per-cell reader than the
checkpoint already in the repository, and it was used as the baseline for every card from EXP-043 to
EXP-046. EXP-041's reference gate re-scored
`runs/exp026-fit` in the same pass; that is the instrument that would have caught this, and no card
afterwards compared a fresh fit to the incumbent in the same observable pass. Corroborating
evidence that the regression is the training path and not noise: EXP-044's `192` control *fell*
`0.663170 -> 0.631462` when the schedule was lengthened, and EXP-041's capacity arm put `15.0%` of
cells at `|logit| >= 2` wrong where the incumbent head errs on `2.1%`. That is an optimisation
pathology, and every mechanism tested on top of it was tested on a handicapped reader.

This does not retract EXP-041 to EXP-046 - their paired deltas are what they are. It changes what
they mean: a head or capacity delta measured on a reader whose calibration is `2.8x` below the
repository's own best is **conditional on that handicap**, and a refusal there is not a refusal of
the mechanism in general.

## 3. The missing instrument

One number decides what the programme should do next and it costs no training:

> **At a per-cell error `e`, what fraction of boards is exact under a decoder that searches the
> legal state space, and what `e` does the release gate need?**

The constant `0.026%` in EXACTNESS_ARITHMETIC assumes `200` independent bits. A joint decoder does
not make bits independent; it replaces the product with the posterior mass of the truth under the
constraint set. That mass is a property of the state space (tetromino tiling, gravity/reachability,
ghost = hard drop, 7-bag) *and* of the reader's error structure - the incumbent's errors are not
independent draws, they bunch at the crossing (`104` of `189` at `|logit| < 1`, EXP-040) and they
cluster in space. Clustered error is exactly what a joint decoder can absorb, and it is the one
thing nobody has priced.

The instrument is a noise-injection curve, not a model: take the truth boards, corrupt them at
declared rates from `0.026%` to `6%` under two error models (independent, and the incumbent's own
measured clustering), decode each with (i) nothing, (ii) a **true** constraint decoder, (iii) the
column-prefix decoder as the wrong-constraint control, and report exact boards against `e`. Its
output is a price list: the per-cell accuracy at which the release gate becomes arithmetic again,
and whether the incumbent's *actual* errors are structurable at all. That single curve would have
prevented six arms, and it prices every future reader, decoder and loss.

## 4. Ranked next steps

Ordered by information per cost toward the stated goal, not by convenience.

**0a. Exactness price list (the missing instrument).** Truth boards, declared noise rates, three
decoder arms including the wrong-constraint control, exact boards against `e`; both error models;
the fifteen boards first, then the largest committed population. Decides: the decoder-aware per-cell
target, and whether the gate is reachable at all. Cost: one bounded CPU job, no fit, no snapshot -
`~1,000` renders at most, well inside COMPUTE.md section 2. Kill: if even a `0%`-noise control
cannot reproduce the truth exactly, the decoder is wrong and the instrument is re-issued.

**0b. Checkpoint audit (one read pass).** Every committed checkpoint - `exp026-fit`, `192`/`1,024`,
`240`/`256`, `240`/`1,024`, the capacity arm, the hidden-head arm - scored in **one** observable
pass at `{own, stage, granted}` with `{F1 at 0.0, swept, label-free per-board, per-cell error, exact
boards, reliability curve, spatial autocorrelation of errors}`. Decides: the standing reader's
identity on evidence, and supplies 0a's clustered-noise model. Cost: one read (`~1` min/checkpoint
at the measured `35` s). Kill: none - this is a measurement of record. **Consequence if it confirms
the regression: re-state the standing read as the incumbent and treat the v4-native recipe as a
defect to diagnose, not a baseline.**

**0c. Fit-health instrument.** Train-mix against held-out per-cell error, per-step loss and
calibration from the committed runs, to classify the v4-native pathology as underfit, miscalibrated
or corpus-driven before another `2,540` s fit is spent on it. Cheap instrument before the run, per
DIRECTION section 5.4. This is the one place where a defect, not a mechanism, is the likely answer.

**1. Joint constrained decoder (the second wall-protocol mechanism).** A learned energy over 10x20
boards with the piece/queue/ghost priors of MODEL_DESIGN S3 - a module with parameters and a
training signal, not a hand rule - decoded by MAP over the legal state space, scored on exact boards
with per-cell error beside it. Its admission is contingent on 0a saying the exponent can move; its
bar is measured exact-board rate at the best lattice, never F1. This is the mechanism EXP-035 is
mistaken for and does not contain.

**2. The per-cell objective (the only untried mechanism in the current family).** The measured
cause that survives every arm is *ordering at the margin*: `109` occupied cells rank below `41` empty
ones at the label-chosen bound (EXP-040), and calibration degrades with every added layer
(EXP-041, EXP-046). A ranking/focal objective on marginal cells is a change of objective, not of
shape - admissible as a mechanism, distinct from both the nonlinear head and the capacity object,
and it is the cheapest thing 0a might show is still needed.

**3. Population sizing before any release claim.** Fifteen boards cannot resolve `95%`: `14/15` is
`93.3%` and fails, so the only passing measurement is `15/15`, and a per-cell error of `0.026%`
needs `~4,000` boards before a single wrong cell is expected. The exact-board population and the
per-client identifiability audit have to be declared and enumerated from the sampler **before** the
gate is measured, or the answer is unresolvable whatever the model does. Procedural and cheap; the
arithmetic is EXACTNESS_ARITHMETIC's, applied to the denominator.

## 5. The fork, stated before the instruments run

Because 0a can return "the gate is not reachable", the decision rule is declared here rather than
after the number exists:

- If the price list shows a per-cell error **reachable by a measured or plausible learned read**
  (say `<= 1%`) at which a true-constraint decoder delivers `>= 95%` exact, the decoder is the
  ranked mechanism and the reader's target is that `e` - not `0.026%`, not `0.862637` F1.
- If the decoder lifts exactness by less than a factor that closes the gap at any `e` the pixels
  support (the information ceiling is `0.54%`), then **the release gate as written is
  information-limited**, and the honest deliverable is the declared coverage product plus a
  re-scoped output (column heights / coarse state), which EXACTNESS_ARITHMETIC section 3 already
  names as the owner's goal change. That is a finding about the goal, not a failure of the reader,
  and it is worth more than another arm.

Either branch is decided by one bounded job. Nothing currently in the queue is cheaper per bit.

## 6. What this changes in the record, if accepted

- **The deciding metric.** Every future read reports exact boards and per-cell error as the primary
  pair; F1 at `0.0` is a diagnostic. The `0.020` F1 floor stays for paired lever comparisons, but it
  no longer decides a direction on its own, because it cannot see an order of magnitude in the
  metric the goal is written in.
- **The comparison the cards owe.** Any fresh fit reports the incumbent's read in the same pass.
  EXP-041's reference gate is the existing instrument; it becomes mandatory rather than optional.
- **What EXP-035 settled.** Skyline projection, not constrained decoding. The addendum in
  DIRECTION section 4 that reads EXP-035 as closing structure should be read with that scope.
- **What is unchanged.** The direction, the retired families, the anti-hand-design rule (the decoder
  is a learned energy with parameters, and the constraint set is the schema's definition of a
  board), the visibility contract, and every standing receipt.

## 7. What this memo does not do

It does not re-open a retired family, propose a lattice or head shape, or claim a number it did not
cite. It does not admit a run, and it does not change direction; if 0a/0b are accepted as cards, the
entry-point documents change only when a result does.

## 8. Resolved 2026-11-25: the first instrument ran, and it moved the target

Section 4's `0a` was executed as EXP-047, re-issued as EXP-048 (V-283) and closed as EXP-049
(`docs/EXP049_EXACTNESS_PRICE.md`, aggregate `docs/evidence/exp049-exactness-price/result.json`, all
seven gates green). The answer, in the currency this memo argued for:

- the `95%` exact crossing is `0.000244949` with no structure and `0.000870657` with the corpus's own
  support invariant - a `3.55x` relaxation, not the order of magnitude the `6.2x` gap needs;
- the unconstrained arm reproduces `(1-e)^200` to within `0.001` at every point, so section 3's
  arithmetic is confirmed rather than replaced;
- the column-prefix control reproduces `1` of `15` boards at zero noise, because `14` carry a covered
  hole, which scopes EXP-035's null to that decoder and not to constrained decoding.

So the fork in section 5 did not resolve to either declared branch: the floor constraint is real,
`3.55x`-real, and insufficient. That is the argument for the one mechanism the curve has not priced -
a learned validity prior over *reachable* boards - and it is the recorded next object in DIRECTION
addendum ten. `0b` and `0c` (the checkpoint audit and the fit-health instrument) remain unrun and are
now more valuable, not less: `0b` is what prices a reader against `0.000871` instead of against F1.

## 9. Resolved 2026-11-25: both deferred audits ran, and they name the next object's target

Section 4's `0b` and `0c` are closed (`docs/EXP052_CHECKPOINT_AUDIT.md`,
`docs/EXP053_FIT_HEALTH.md`, aggregates under `docs/evidence/`, all gates green, clean head
`31056af`).

- **`0b` prices the programme in the gate's currency for the first time.** The standing reader is
  `0.063` per-cell at the stage lattice (`72.4x` the requirement) and `0.138667` at its own
  (`159.3x`); the best committed reader in the audit is that same incumbent, and no checkpoint
  produces a single exact board out of `15`. The `49x` figure was a granted-lattice read and is
  retired as an incumbent figure.
- **`0b` also says what the errors look like**: `77` clusters over `15` boards, `91.3%` of errors
  adjacent to another, largest cluster `43` cells, and the priced support decoder repairing `0` of
  `416`. The floor rule is not a weak decoder here; it is blind, because the errors do not float.
  That is the target a learned validity prior has to hit, and it is a harder target than EXP-049's
  `3.55x` suggests.
- **`0c` says the fit is not the constraint for the standing reader** (`corpus-limited`, flat curve,
  mix error `2.66x` below held-out) **and that the `240`/`1,024` baseline is not converged**
  (`overfitting`: development accuracy falls `11.6` points from a step-`512` peak, `z = -14.64`). The
  capacity ladder that used that checkpoint as its `240` point has to be re-derived; the `135x`
  baseline figure is withdrawn pending a converged run.

So the fork in section 5 resolves to `0a`'s mechanism after all, but with a sharper bar: the next card
is the learned validity prior over reachable boards, and it is priced at `6.2x` on the crossing with
`3.55x` (the support decoder's own measured worth) as the floor it must beat, against an error
structure that is `91.3%` clustered and `100%` invisible to support.

