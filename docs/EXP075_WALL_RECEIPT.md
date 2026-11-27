# EXP-075 - the wall receipt: exactness is out of reach for every pointwise read-out rule

**Status.** Run and **accepted**: the section 5 wall is stated, with its kill criterion met and its
arithmetic in the gate's own currency. Receipts `runs/exp075-gates-job-r2.json` (`passed`, `712.3` s)
and `runs/exp075-read-job-r2.json` (`passed`, `0.7` s), both at head `ea159f5` with
`git_dirty: false`; report `runs/exp075-wall.json`; measurement `runs/exp074-ceiling.json` and
`runs/exp074-granted-logits.npz`; card EXP-075 in [EXPERIMENT_CARDS.md](EXPERIMENT_CARDS.md).

## 1. Why the decision is re-issued

EXP-074 measured the right quantity and decided with the wrong rule. Its second kill clause fired on
the union's *oracle* bound F1 (`0.943857`) - a number computed by an oracle that is told which cells
are in the union and corrected everywhere else - as if a pointwise rule could attain it. It wrote
`wall: refused` against a measurement that says the opposite (V-310). The measurement stands
untouched: the union is re-derived here from the committed logits by digest, so it cannot move
between the two cards. The record's rule that a re-run gets a new card naming the one it replaces is
followed exactly: EXP-075 decides EXP-074's measurement under a criterion that only the arm's own
reachable set can falsify.

## 2. What the deciding report verifies first

In order, on one clean head, before any arithmetic:

1. **r4, EXP-068, EXP-069, EXP-070, EXP-071** - the ghost audit equals `runs/regime-ghost-r28.json`
   block for block except `elapsed_seconds`: `3`/`26`, mirrored `2`/`27` accepted, combined `0`/`28`,
   strata `11`/`194`/`0` and `17`/`115`/`0`, aggregate `0`/`28`/`2,986`, registration refused at
   `1.911356`.
2. **EXP-072's refused ladder** - all eight lever rows recomputed from the committed stage logits
   reproduce the report to `1e-6`, and the decision still reads `0.737637` at step `768`,
   `0.756720` at step `1,024`, paired `+0.019083`, `refused`.
3. **EXP-073's refused ensemble** - `0.703611` (control, `-0.034026`) and `0.766714` (lever,
   `+0.009994`), both refused as mechanism and as replacement.
4. **EXP-074's measurement** - every granted row recomputed from the logit cache matches, step
   `1,024` is exactly EXP-045's `0.797222`, and the whole union block compares equal to the retained
   report.

## 3. The bound

The cells that **every** one of the eight committed lever checkpoints misclassifies when the target
lattice is granted:

| measure | value |
| --- | --- |
| union cells / cells | `69` / `3,000` |
| union per-cell error | `2.300%` |
| ratio to EXP-049's `0.000870657` (support, 95% exact) | `26.417x` |
| ratio to EXP-049's `0.000244949` (identity, 95% exact) | `93.897x` |
| implied `(1-e)^200` exact-board probability | `0.009526` |
| boards above the requirement | `15` of `15` |
| clients above the requirement | `3` of `3` (`2.300%`, `2.500%`, `2.100%`) |
| stage-lattice union | `77` cells (`2.567%`) |
| oracle bound F1 (reported, never used) | `0.943857` |

Per-board union errors out of `200` cells: `2, 7, 5, 6, 3, 7, 7, 5, 4, 3, 3, 3, 1, 5, 8`.

The argument the number carries: every read-out rule the record has tried on this baseline -
threshold, threshold shift, per-client constant, per-board refinement, structured decoding, coverage,
width, a rebuilt head, checkpoint aggregation - is a pointwise function of one checkpoint's per-cell
logits or a selection among them. For the `69` cells above, all eight members are wrong, so no such
rule can be right on them. The most favourable pointwise rule conceivable still carries `2.300%`
per-cell error where exactness needs `0.087%`.

## 4. The wall, stated

On the fifteen held-out boards of this corpus, with the committed `240`/`1,024` fit, at perfect
geometry, no pointwise read-out rule over these weights can reach the exactness release gate: the
irreducible error is `26.417x` the `95%` support requirement and `93.897x` the identity one, on every
board and in every client. The constrained route is bounded separately and does not close it: the
validity prior measured `3.37x` against the `3.55x` floor and `6.2x` target (EXP-055), and the
structure ceiling measured `3.55x` in the gate's currency (EXP-049). Two independent mechanisms, a
measured cause, an arithmetic bound and a cheap decisive instrument run first: section 5's four
clauses are met.

## 5. What the wall does and does not touch

- **It does not touch the certified read.** `0/2,986` with `28` of `28` exact boards is a
  granted-frame teacher and instrument; nothing here re-reads it, and the wall is about model
  read-outs, not about that instrument.
- **It is not a release or held-out accuracy claim.** It says what cannot be reached, not what was
  achieved; the granted lattice is an instrument and no product may use it.
- **It changes nothing about the granted-frame dependency.** The wall is measured *with* the frame
  granted, which makes it stronger, not weaker: even perfect geometry does not rescue the gate.
- **It is not a wall on reading in general.** It binds these committed weights, this corpus, this
  head and this budget. A different objective or a new information source is a different card - and
  every pointwise lever in the record has already been refused.

## 6. Failures retained

- EXP-074 (`runs/exp074-gates-job.json`, `runs/exp074-read-job.json`): the measurement passed, the
  criterion was invalid (V-310). Its receipt and report are kept unmodified.
- This card's first decide job (`runs/exp075-read-job.json`) passed but did not yet carry the
  EXP-072 and EXP-073 checks the card required; the instrument was extended and the pair re-run at
  one head (`-r2`). Both attempt receipts are kept.

## 7. What may happen next

The record now has no licensed activation lever at this baseline: capacity, width, lattice,
structure, coverage, aggregation and the canonicalizer are each refused, and this wall says why.
The next card must bring a **new information source or a new objective** - the unlabelled real
captures for unsupervised adaptation and plausibility review (P3, EXP-017 scope), or a card that
changes what the model is trained to predict - and any card that reads these logs again is refused
before a receipt exists.

## 8. Commands

    .venv/Scripts/python.exe -X utf8 scripts/run_bounded.py --memory-mib 4096 \
      --wall-seconds 900 --work-items 1 --threads 1 \
      --receipt runs/exp075-gates-job-r2.json -- \
      ".venv\Scripts\python.exe" scripts/exp075_wall_decision.py \
      --mode gates --output runs/exp075-gate-block.json

    .venv/Scripts/python.exe -X utf8 scripts/run_bounded.py --memory-mib 4096 \
      --wall-seconds 120 --work-items 18 --threads 1 \
      --receipt runs/exp075-read-job-r2.json -- \
      ".venv\Scripts\python.exe" scripts/exp075_wall_decision.py \
      --mode decide --output runs/exp075-wall.json
