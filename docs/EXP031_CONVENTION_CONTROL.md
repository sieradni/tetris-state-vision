# EXP-031: the wrong-convention control

**Verdict `stage-confirmed`.** The deterministic stage's lattice is a genuine geometry mechanism on
the held-out population, not a convention artefact. Receipts: `runs/exp031-read-job.json` (`passed`,
`30.79` s, clean head `9749898`), `runs/exp031-profile-job.json` (`passed`, `30.68` s). Aggregate:
`docs/evidence/exp031-convention/result.json`. Card: EXP-031 in
[EXPERIMENT_CARDS.md](EXPERIMENT_CARDS.md). Record: V-246 in [BUG_LOG.md](BUG_LOG.md).

## Why a control, and why this one

EXP-030 measured the stage's transfer at `+0.190937` F1 and `1.695097` cells of basis displacement,
then refused itself: the card had declared a `1.5`-cell ceiling whose rationale was "above it a
convention error is more likely than a geometry error" (V-244). The number was a belief in disguise.
Re-scoring was not available and should not have been - the repair is to ask the question the
constant was standing in for, directly:

> If the same estimator, asked a question the board does not answer, produces the same gain, then the
> gain was never about the board.

So the control is the stage's **own basis with its two axes exchanged**: identical anchors, identical
origin, identical pixels, identical weights and forward pass. Only the convention differs. A
convention artefact carries both arms, because both sample a plausible-looking grid; a geometry
mechanism lifts only the arm whose basis is the board's.

## The measurement

Fifteen held-out development boards (`console_tv_v4`, `mobile_dark_v4`, `mobile_light_v4`), frozen
weights `a9fcba2c...` from `runs/exp026-fit`, `1,024` steps, one raster per board.

| arm | held-out F1 | Δ vs own | displacement | FP | FN |
|---|---|---|---|---|---|
| own (learned lattice) | `0.656766` | - | `2.989956` | 234 | 182 |
| **stage** (detected lattice) | **`0.847703`** | **`+0.190937`** | `1.695097` | 135 | 54 |
| **flipped** (same anchors, `u`↔`v`) | **`0.521607`** | **`-0.135159`** | `9.574522` | 395 | 236 |
| oracle (granted lattice, ceiling) | `0.898894` | `+0.242128` | `0.0` | 117 | 11 |

Per client, the control is worse than the learned lattice *everywhere*: `console_tv_v4`
`0.631579 -> 0.583333`, `mobile_dark_v4` `0.734597 -> 0.519149`, `mobile_light_v4`
`0.601399 -> 0.460432`. The stage beats the learned lattice everywhere too: `0.791045`, `0.869159`,
`0.880779`.

The two bases are `9.404520` cells apart at the mean cell - the control is a different convention, not
a rounding of the same one - and the arms are `0.326096` apart in F1, sixteen times the `0.02` floor.

All seven declared gates green: `corpus_valid`, `run_complete` (`complete`, `1,024` steps),
`population_identity` (15 boards, three clients), `label_integrity` (0 excluded), `own_identity`
(`0.656766` to `1e-9`), `stage_identity` (`0.847703` to `1e-9`, reproducing EXP-030 exactly),
`convention_control` (the `9.404520`-cell separation). The rule decided it: `stage - own >= 0.02`
(`0.190937`) **and** `flipped - own < 0.02` (`-0.135159`).

## What it settles, and what it does not

Settled: EXP-030's transfer is real, the stage is the ranked teacher for a learned canonicalizer, and
the `1.5`-cell constant in EXP-030 was the defective part of that card. EXP-030 itself is **not**
re-scored; it keeps its declared `stage-fails`, and V-244 remains open as the record of the bad gate.

Also settled, as a rule rather than a fact: a distance threshold is not evidence about a mechanism.
AGENTS.md now carries this as its fifth lattice clause.

Not settled: one checkpoint, one seed, one raster per board; synthetic generators only, so this is
label integrity between generated clients, not real-screenshot accuracy; and exactly one wrong
convention was run. A second wrong convention that still lifted the read would weaken - not reverse -
the conclusion, and would need its own card.

## What the student of this stage is worth

The stage captures `78.9%` of EXP-029's `0.242` granted-lattice gap at `1.695097` cells. The residual
to the oracle is `0.051191`, and that is the number a learned canonicalizer must beat the deterministic
one by to be worth its cost - the registration error is no longer part of its target, only the stage's
transfer penalty on clients its constants were never fitted to. Structured decoding's case is
untouched: at `6.3%` per-cell error even the granted lattice yields `0` exact boards of `15`.
