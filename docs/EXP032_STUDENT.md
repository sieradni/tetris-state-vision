# EXP-032 to EXP-034: the learned canonicalizer did not land, and the reason is the teacher

**Outcome: all three cards return `student-fails`; the deterministic stage stays the standing lattice
read at `0.847703`; the canonicalizer item is attempted and unlanded; the ordering moves structured
decoding to the ranked mechanism.** Nothing here weakens EXP-029, EXP-030 or EXP-031: the stage's
held-out `1.695097` cells and its control-confirmed status stand. What failed is the specific idea that
the stage can be distilled into a learned predictor trained on the training mix.

## The three cards

| card | design | verdict | reasons | student F1 | displacement | fit |
|---|---|---|---|---|---|---|
| EXP-032 | absolute basis, global pool, `lr 3e-3`, `14` epochs | `student-fails` | `below_floor` | `0.268507` | `14.456060` | diverged (`46.9 -> 18.7`) |
| EXP-033 | absolute basis, spatial head, median prior, `lr 8e-4`, `24` epochs | `student-fails` | `below_floor`, `gate_failed` | `0.267003` | `14.478812` | `fit_converged: false` (`48.7 -> 19.1`) |
| EXP-034 | **correction** to the reader's basis, zero-initialised last layer | `student-fails` | `below_floor`, `gate_failed` | `0.373851` | `12.860572` | `fit_converged: false` (`64.1 -> 18.8`) |

All three ran on the same frozen checkpoint (`a9fcba2c...`, `runs/exp026-fit`, `1,024` steps), the same
`504` training drawings (`36` declared training rows x `14` render seeds, training clients only), the
same fifteen held-out boards, the same prepared pixels, the same forward pass and the same bounded
runner. Every card reproduces `own 0.656766`, `stage 0.847703` and `oracle 0.898894` to `1e-9` from its
own instrument, with `teacher_only`, `population_identity`, `label_integrity` and `corpus_valid` green.

EXP-032 is an instrument defect (V-247: a global average pool discards the position a basis is made of,
and `lr 3e-3` diverged). EXP-033 was its declared repair (V-248: spatial head, median prior, a third of
the rate) and it also stalled. EXP-034 tested the second diagnosis — that an *absolute* regression at
`96x192` needs sub-pixel placement — by learning a **correction** to the reader's own basis with a
zero-initialised last layer, so step zero is exactly `own`. It stalled too, at the same ~`19`-cell floor.

## Why all three stalled: the teacher is wrong on the training mix

Three designs cannot fail at one floor by accident, so the instrument was pointed at its own
supervision. On six training drawings, the deterministic stage's basis against the board's true lattice:

| drawing | client | stage vs target (cells) |
|---|---|---|
| `training-0-v0` | `web_clean_v4` | `1.324` |
| `training-0-v1` | `handheld_dmg_v4` | `2.221` |
| `training-0-v2` | `access_large_v4` | `0.144` |
| `training-1-v0` | `battle_v4` | `7.097` |
| `training-1-v1` | `arcade_tile_v4` | `10.921` |
| `training-1-v2` | `minimal_dark_v4` | `5.350` |

The stage measures `1.695097` on the fifteen held-out boards and up to `10.921` cells on the training
mix. That is not a contradiction: the stage's constants were declared for the development population,
which is what EXP-030 and EXP-031 measured. But it is fatal to distillation, because a student trained
on the mix is taught a basis that is wrong by up to eleven cells on a third of its drawings. The
`~19`-cell loss floor is the teacher's own error, and the student learned it faithfully.

## What this changes

1. **The canonicalizer item is unlanded at this budget, and the budget is not the only obstacle.** A
   student of this stage cannot be better than its teacher on the population it trains on. Any future
   student needs a teacher validated *on the mix* (a measured per-client error table, not one
   held-out number), or supervision that does not come from the stage at all.
2. **The standing read is unchanged.** `stage 0.847703` at `1.695097` cells remains the number the
   programme quotes, and `0.051191` remains the residual to the oracle - unclaimed, not closed.
3. **The ordering moves.** Structured decoding becomes the ranked mechanism: its case (`6.3%` per-cell
   error yields `0` exact boards of `15` even at the granted lattice) never depended on a learned
   lattice, so the student's failure does not touch it. Coverage still waits.
4. **A lesson worth keeping.** A teacher is only a teacher where it was measured. EXP-031 proved the
   stage's *held-out* geometry by control and that result stands; EXP-032 to EXP-034 show what happens
   when a proven instrument is reused as supervision outside the population it was validated on.

## Limits

Synthetic generators only. One checkpoint, one training seed, `96x192` student input, one teacher. The
`~19`-cell floor is measured on the training mix through this teacher; a differently declared teacher
would need its own table. The three student cards are preserved unmodified - including the two whose
rule fired on an instrument defect - because a card is never re-scored after its run.
