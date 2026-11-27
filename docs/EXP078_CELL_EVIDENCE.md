# EXP-078 - the local-evidence read path: refused

**Status.** Run and **refused**. The occupancy head is given the cell's own raster at the cell's own
resolution, beside the decoder latent it already sees, and the read does not improve at any lattice.
Receipts `runs/exp078-profile-r4-job.json`, `runs/exp078-fit-r2-job.json`,
`runs/exp078-gates-r2-job.json`, `runs/exp078-control-read-job.json` and
`runs/exp078-read-job.json`, all `passed`, at head `750174c` with `git_dirty: false`; reports
`runs/exp078-read.json` and `runs/exp078-control-read.json`; aggregate `runs/exp078-result.json`;
card EXP-078 in [EXPERIMENT_CARDS.md](EXPERIMENT_CARDS.md).

## 1. The question

The rest of the programme's arms changed *where* the read looks, *how* its output is
parameterised, or *what else* the head is told about the board. None of them changed what the
decision is allowed to see at the cell itself: the head is one pointwise `Linear(240, 1)` over a
pooled decoder latent. The pixels support `0.974763` F1 at `0.54%` per-cell error from thirty
deterministic colour statistics read at the true lattice (M48); the existing head's own
label-chosen ceiling is `0.862637` (EXP-040); this checkpoint reads `0.756720` at the stage lattice
and `0.797222` at the granted one.

So this card asks the one question the record had left open: **is the head's input the binding
term?** If a step *inside* a cell is what the latent averages away, then a raster patch read at the
cell's own placement should raise the head's ceiling toward the pixel bound. It does not.

## 2. The mechanism, exactly

`--cell-evidence 1` (config `cell_evidence`, `ModelConfig` refuses anything but `0`/`1`):

    grid      = 5 x 5 offsets in cell units, -0.45 .. 0.45         # not a parameter, a declaration
    patch     = sample_features(pixels, lattice, coordinates, grid) # B x cells x 25 x 3, raw raster
    evidence  = Linear(75 -> 240) -> SiLU -> Linear(240 -> 240)     # learned projection
    head      = Linear(2*240 -> 1)(cat(latent, evidence))           # the published decision, widened

Nothing is averaged: the `75` values are the raster sampled at the cell's own predicted lattice,
including the lines at a quarter and a half cell where a boundary inside the cell falls. The
published head's draw is consumed first on a throwaway layer and the RNG restored, so every other
tensor keeps the control's initialization; only the projection and the widened head are new. At `0`
no tensor, parameter, buffer or draw is added - the state dict is byte-identical to the published
model, which `tests/test_cell_evidence.py` asserts against a control built under the same seed.

## 3. The one clean pass

| job | receipt | result |
| --- | --- | --- |
| `2`-step admission profile | `runs/exp078-profile-r4-job.json` | `passed`, `69.2` s, peak `1,065.7` MiB |
| matched `240`/`1,024` fit with `--cell-evidence 1` | `runs/exp078-fit-r2-job.json` | `passed`, `2,619.0` s, peak `1,148.3` MiB, checkpoint round-trip exact |
| standing gate block | `runs/exp078-gates-r2-job.json` | see section 3.1 |
| control read (EXP-044's `240` checkpoint, both lattices) | `runs/exp078-control-read-job.json` | `passed`, `41.4` s, stage F1 exactly `0.756720`, granted exactly `0.797222` |
| arm read (same conditions) | `runs/exp078-read-job.json` | `passed`, `41.8` s |

The fit is `1,024` steps at seed `20261026`, three snapshots at the `384` cadence, `1.4x` the
projected cost the card's cap was raised for. The arm's own predicted-lattice displacement is
`2.714031` cells against the control's `2.888360`: the geometry did not degrade.

### 3.1 The standing gates

`runs/exp078-gates-r2-job.json` is `passed` in `445.8` s with `0` problems: the r4 ghost block, the
EXP-068 mirrored `2`/`27`, EXP-069's `0`/`28`, EXP-070's strata and EXP-071's `1.911356` refusal all
reproduce block for block, so the read-path change moved none of them. The arm read's own gate block
is green except `source_identity` (by construction: the trial's constant is the *control's* read, so
it is red for any other checkpoint) and `stage_sane` (a trial/population property, red in the
control read too). The aggregate's `control_reproduced` is `true`.

## 4. The result

| read | control | arm | delta |
| --- | --- | --- | --- |
| stage lattice, F1 at `0.0` | `0.756720` | **`0.680823`** | **`-0.075897`** |
| stage lattice, label-chosen ceiling over the `41`-point sweep | `0.787687` | `0.689705` | `-0.097982` |
| granted lattice, F1 at `0.0` | `0.797222` | **`0.697706`** | **`-0.099516`** |
| granted lattice, label-chosen ceiling (the deciding number) | `0.837174` | **`0.709210`** | `-0.127964` |
| granted lattice, cells wrong per `200` | `19.47` | `29.87` | `+10.40` |
| the checkpoint's own lattice, cells wrong per `200` | `32.40` | `37.80` | `+5.40` |
| exact boards (any lattice) | `0` | `0` | - |

Against the two bars the card names: the arm's granted-lattice ceiling is `-0.153427` from the
existing head's `0.862637` and `-0.265553` from the `30`-statistic pixel bound `0.974763`.

Paired board by board at the stage lattice: mean `-0.076500`, `1` of `15` positive, worst
`dev-6913-v0` (`0.857143` -> `0.659794`, `-0.197349`), best `dev-6916-v1` (`+0.031281`). Per client,
arm against control: `0.633734` / `0.691897` / `0.690472` against `0.697592` / `0.761958` /
`0.786051` - worse on all three, and worst where the control is strongest (`mobile_light_v4`,
`-0.095579`).

**Verdict: refused.** The pre-registered kill was "the arm must reach `0.862637` granted-lattice F1,
the existing head's own label-chosen ceiling"; the arm reaches `0.709210`, `0.153427` short.

## 5. What the shape of the loss says

The arm is worse at **every** lattice, including the granted one - and the granted condition is the
clean one, because the true lattice is supplied and no registration error remains. So this is not a
sampling or placement effect. The mechanism added the raster at the cell and the head chose less
from it than from the latent alone. Two readings survive and are not distinguished by this pass:

1. **budget.** A `480`-wide head plus a `75 -> 240 -> 240` projection is a new, high-variance input
   path, and `1,024` steps at `1e-3` is the budget that already made EXP-046's nonlinear head an
   anti-lever (`0.667463`). This arm is the same shape of result at a larger width.
2. **overlap.** The detail tap (`--occupancy-detail 1`, part of this baseline) already feeds the
   stride-2 feature of the same pixels into the latent, so a `5x5` patch of the same raster may be a
   noisier duplicate rather than new information - EXP-077's failure in the other direction:
   redundancy rather than absence.

Both say the same thing about the wall: the binding term is not "what else the head may look at".
Neither reading is a mechanism claim until measured; a trunk-frozen, head-only fit of this same
evidence path would separate (1) from (2) without another `2,619` s trunk fit, and that is the cheap
object this pass names, not one it runs.

## 6. Prediction, and where it missed

Registered before the profile existed: refused; granted-lattice ceiling in `0.780`-`0.860`; stage
`0.0` read in `0.730`-`0.790`; zero exact boards. Held: refused, zero exact boards. Missed both
bands - the ceiling landed `0.070790` below its floor and the stage read `0.049177` below its. The
direction was right; the magnitude was badly underestimated, and the miss is recorded rather than
reframed: the card expected a redundant-but-harmless patch and measured a harmful one.

## 7. Failures retained

- `runs/exp078-profile` - the first profile, `passed`, but its receipt is
  `runs/exp078-profile-job.json`, written by a launch that failed before the child started (a
  forward-slash child path, V-030). The admission join pairs a directory with `<dir>-job.json`, so
  that pairing cannot admit a fit. Retained, not cited.
- `runs/exp078-profile-r2` - a second launch, refused by the runner's exclusive receipt open
  (`FileExistsError` on `runs/exp078-profile-r2-job.json`, which the first successful profile had
  already written). Retained, not cited.
- `runs/exp078-profile-r3` - `passed`, but `git_dirty: true`: the aggregate script was not yet
  committed. Not evidence; the clean `r4` profile is the one the fit admits against.
- `runs/exp078-fit` - refused by the admission join at `4.2` s (the failed profile's receipt). No
  summary, no checkpoint.
- `runs/exp078-gates-job.json` - the gate block's first launch, killed with its supervisor when the
  synchronous call hit the tool's `295` s ceiling; the receipt is stuck at `running` and is retained
  as a failed attempt. The detached `r2` launch is the gate block of record.

No instrument defect was found: the control read reproduces `0.756720` and `0.797222` to the digit,
so the read path for a checkpoint without the field is unchanged, and no numbered bug-log entry is
opened by this card.

## 8. What this licenses

Nothing on the read side, and the wall is untouched. It closes the last variant of "give the head
more input": capacity, head shape, width, budget, lattice, canonicalization, aggregation, structure,
coverage, vertical context and now per-cell raster evidence are each refused at a measured baseline.
What it does **not** license is a claim that the pixel bound is unreachable in general: `0.974763` is
measured from a deterministic read at the true lattice, so the bound exists in these pixels; this
pass only shows that handing the head the raw patch does not get there at this budget.

For unsupervised adaptation the implication is one line: **not worth building now.** The deficit is
representational and survives the granted lattice, and adaptation cannot add labelled boundary
evidence - it can only move confidence and the operating point, which fifteen arms have already
measured as not the wall.

## 9. Commands

    .venv/Scripts/python.exe scripts/run_bounded.py --memory-mib 2048 --wall-seconds 5400 \
      --work-items 2 --threads 1 --receipt runs/exp078-fit-r2-job.json -- \
      ".venv\Scripts\python.exe" scripts/train_m2_stream.py --output runs/exp078-fit-r2 \
      --model accuracy --component-capacity 64 --component-identity-readout positional \
      --component-endpoint-term length --occupancy-factor 4 --occupancy-positive-weight 4 \
      --occupancy-detail 1 --cell-evidence 1 --curriculum stream-v1 --corpus v4m \
      --native-capture --capture-max-side 512 --trunk-dimension 240 --steps 1024 \
      --seed 20261026 --learning-rate .001 --wall-seconds 5400 --evaluate-every 128 \
      --development-groups 8 --checkpoint-every 384 --admission runs/exp078-profile-r4

    .venv/Scripts/python.exe scripts/reader_stage_read.py --trial EXP-045 \
      --output runs/exp078-control-read.json
    .venv/Scripts/python.exe scripts/reader_stage_read.py --trial EXP-045 \
      --run runs/exp078-fit-r2 --output runs/exp078-read.json
    .venv/Scripts/python.exe scripts/exp078_aggregate.py
