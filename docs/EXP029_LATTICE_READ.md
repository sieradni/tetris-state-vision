# EXP-029: the held-out deficit is the lattice, not the read

Status: **measured, 2026-11-21.** Pre-registered at `83c332f` before any receipt existed
([EXPERIMENT_CARDS.md](EXPERIMENT_CARDS.md) EXP-029, `TRIALS["EXP-029"]`,
`scripts/reader_lattice_read.py`, `tests/test_reader_lattice_029.py`). Report
`runs/exp029-read.json`; receipts `runs/exp029-profile-r2-job.json` (`passed`, `5.415` s) and
`runs/exp029-read-r3-job.json` (`passed`, `74.216` s); aggregate
`docs/evidence/exp029-lattice/result.json`. Two attempts failed on the instrument's own report
assembly and are kept (`runs/exp029-profile-job.json`, `runs/exp029-read-job.json`,
`runs/exp029-read-r2-job.json`).

## The question

Six reader arms - EXP-022 through EXP-028 - scored their cells at the checkpoint's **own predicted
lattice**. The training receipts record what that lattice is worth on the deciding split:
`runs/exp026-fit/summary.json` reports `development.mean_geometry_error_cells = 3.048582` at the
end of `1,024` steps, against `2.238397` at its own untrained initialisation, a `0.25`-cell bar and
a deterministic raster instrument measured at `0.329`. M48 measured the consequence for a fixed
read: a `2.48`-cell displacement moves F1 from `0.974763` to `0.037152`.

So the appearance campaign (EXP-024 to EXP-028) measured appearance *through* a three-cell
misregistration. Its flat result was consistent with two different worlds: appearance carries
nothing, or nothing appearance-shaped could be resolved through that lattice. EXP-029 separates
them with one read and no training.

## The instrument

The same frozen weights (`a9fcba2c...`), the same prepared raster and the same forward pass are
scored twice per board:

- **own** - the model's own predicted lattice (the committed read, reproduced exactly);
- **oracle** - the target lattice, granted cell for cell, by replacing `decode_lattice` for every
  stage of the forward.

The prepared pixels are byte-identical between the two conditions of every pair (`lattice_identity`
gate: 15/15 pairs), so the difference is the registration term alone. Nothing is trained, no
threshold enters the record, and the `own` arm must reproduce the committed EXP-026 held-out F1 to
`1e-9` (`source_identity` gate).

## The result

| condition | population | F1 at `0.0` | best swept | label-free per board | exact boards | per-cell error |
|---|---|---|---|---|---|---|
| own | training mix (36) | `0.823970` | `0.828194` | `0.654237` | `0/36` | `5.22%` |
| own | held-out (15) | `0.656766` | `0.686109` | `0.603497` | `0/15` | `13.87%` |
| **oracle** | training mix (36) | `0.890047` | `0.913505` | `0.696467` | `0/36` | `3.22%` |
| **oracle** | **held-out (15)** | **`0.898894`** | **`0.935875`** | `0.691711` | `0/15` | **`4.27%`** |

Delta: **`+0.242128`** on the held-out split (twelve times the declared `0.02` floor) and
`+0.066077` on the training mix.

Per client at the granted lattice, against the `0.70` bar every arm from EXP-019 onward missed:
`console_tv_v4` `0.8641` (`0.6316` own), `mobile_dark_v4` `0.8842` (`0.7346`), `mobile_light_v4`
`0.9466` (`0.6014`). **All three held-out clients clear the bar when the lattice is right, with no
training on them** - the first time the programme has read the deciding population above `0.70`
without supervision from those clients.

Registration on the same boards: mean `2.989956` cells, max `4.727453`, against the `0.25`-cell
bar and the deterministic instrument's `0.329`.

## What it means

**The binding stage is the canonicalizer.** EXP-023's `+0.196` (clients in the stream) and EXP-029's
`+0.242` (lattice granted) are the same size, and the second is available without any supervision
from the deciding clients. EXP-024 to EXP-028's flat results are therefore fully explained: they
varied a channel that costs `0.006` F1 while a channel that costs `0.242` was held fixed. Their
verdicts stand as measurements *conditional on a three-cell misregistration* and must never again be
cited as evidence that appearance is the only closed explanation.

**The next stage has a number.** A mechanism that recovers the lattice to within the deterministic
instrument's `0.329` mean would sit between the own (`0.657`) and the granted (`0.899`) read; the
gap that remains is the mechanism's own error, not the reader's. This is the S1 fallback MODEL_DESIGN
section 6 already pre-specifies ("fall back to the M55 instrument as a declared geometry stage and
say so") - it is now the ranked next step rather than a contingency.

**The read is not uniformly healthy.** At the granted lattice some training-mix clients are still
weak: `web_glass_v4` reads `0.3529` at *both* lattices (a read-side failure, untouched by geometry),
`battle_v4` `0.4138 -> 0.5455`, `handheld_pocket_v4` `0.7143 -> 0.6667` (slightly worse). Geometry is
the dominant term on the deciding population, not the only one, and a canonically-placed read still
has clients it cannot read.

**Exactness is unaffected, and the arithmetic says why.** Per-cell error falls `13.87% -> 4.27%`,
and `0/15` boards are exact in both conditions: `(1-0.042667)^200 = 1.6e-4` per board, so fifteen
boards are expected to yield `0.002` exact. A canonicalizer is necessary for the gate and nowhere
near sufficient - see [EXACTNESS_ARITHMETIC.md](EXACTNESS_ARITHMETIC.md).

## Limits, stated so the result is not over-read

1. **The granted lattice is an upper bound, not an achievement.** No mechanism in this report
   predicts the target lattice; the verdict names the stage to attack and is not a result.
2. **Synthetic generators only.** This prices a registration bound on generated clients, not
   real-screenshot accuracy.
3. **One checkpoint, one seed, one raster per board.** Both conditions share them, which is what
   makes the delta the registration term alone; it is not an independent replicate. The effect is
   `0.242` against a `0.02` floor, so the power critique that applies to the appearance arms
   (`0.006` moves on a 15-board read) does not apply here.
4. **The displacement number is this instrument's own definition** (per-cell distance in the target
   basis) and is not the training receipt's `mean_geometry_error_cells`; the two agree in size
   (`2.99` against `3.05`), which is a consistency check, not a shared computation.
