# EXP-079 - the trunk-frozen discriminator

**Verdict: `overlap-explains`. The local-evidence read path is closed, not repriced.** A head given
the entire budget on EXP-078's own trunk - the most favourable trunk the path has ever had - reached a
granted-lattice ceiling of `0.693038`, below the control's `0.837174` and `0.016172` *below* the joint
fit it was meant to beat. Capacity was not what bound EXP-078.

The rule was committed at `45a48d8` before any EXP-079 receipt existed, and is applied here as
written.

## 1. What was asked, and what ran

EXP-078's joint arm reached `0.709210` at the granted lattice against a `0.862637` bar. Two readings
survived: the head was starved of budget by a trunk that had to learn the same time, or the `5x5`
patch carries nothing the trunk does not already carry through the detail tap. This card holds the
trunk fixed and hands the head-side parameters the whole budget, so the only thing that changes is how
much capacity is spent.

One arm, one control read, at the pre-registered shape:

| | declared | observed |
|---|---|---|
| steps | `1,024` | `1,024` |
| trunk | `runs/exp078-fit-r2`, frozen | `264` frozen tensors, `0` moved |
| head-side | `cell_evidence.*`, `occupancy.*` from the seeded start | `6` trainable tensors |
| seed / rate / corpus | `20261026` / `.001` / `v4m` native `512` | identical |
| wall / ceiling | `5,400` s / `2,048` MiB | `1,088.7` s, peak `702,418,944` B in the profile |

## 2. The freeze, and the proof it held

`--freeze-trunk 1` loads the declared source, restores the head-side tensors to the model's own seeded
initialization, and sets `requires_grad = False` on everything else. The run cannot silently become a
no-op: it refuses if no `cell_evidence.` tensor is trainable, and it refuses to publish if any frozen
tensor moved or carries a gradient.

The fit's own summary:

    {"trainable": ["cell_evidence.0.bias", "cell_evidence.0.weight",
                   "cell_evidence.2.bias", "cell_evidence.2.weight",
                   "occupancy.bias", "occupancy.weight"],
     "frozen": 264, "moved": [], "gradients": []}

`tests/test_freeze_trunk.py` asserts the same properties a fit produces, the way the flag-off
guarantee is asserted: one honest update leaves every frozen tensor bit-identical and grad-free, the
head-side tensors do carry gradients, and a trunk tensor that moves is named. The parser refusals are
checked by their own message, so a missing argument cannot pass for a refusal.

## 3. Result

Control read reproduces the committed numbers exactly (`0.756720` stage, `0.797222` granted), so the
comparison is like-for-like:

| | control | EXP-078 arm (joint) | EXP-079 arm (head only) |
|---|---|---|---|
| stage F1 @ `0.0` | `0.756720` | `0.680823` | `0.655738` |
| stage label-chosen ceiling | `0.787687` | `0.689705` | `0.677914` |
| granted F1 @ `0.0` | `0.797222` | `0.697706` | `0.670549` |
| **granted label-chosen ceiling** | **`0.837174`** | **`0.709210`** | **`0.693038`** |
| wrong cells / `200`, stage | `23.53` | `32.07` | `28.00` |
| wrong cells / `200`, granted | `19.47` | `29.87` | `26.40` |
| exact boards, stage | `0` | `0` | `0` |

Against the two recorded bars: `-0.169599` from `0.862637` and `-0.281725` from the `0.974763`
thirty-statistic pixel bound. Against the control's granted ceiling: `-0.144136`. Against the joint
arm on the *same trunk*: **`-0.016172`**. Paired at the stage lattice, `12` of `15` boards negative,
mean `-0.088381`.

Wrong-cell counts tell the same story from the other side: the head-only arm repairs `3.47` cells per
`200` against the joint arm at the granted lattice (`3.07` at stage) and remains `6.93` worse than the
control, which never sees the patch.

## 4. The branch the rule selects

The pre-registered rule reads the granted-lattice label-chosen ceiling of this fit and nothing else:

- `>= 0.862637` would have been **`budget-binding`**;
- `< 0.837174` is **`overlap-explains`**;
- `[0.837174, 0.862637)` would have been **`budget-partial`**.

`0.693038` is below `0.837174`, so the fit selects **`overlap-explains`**, and no required gate is
red: `corpus_valid`, `run_complete`, `population_identity`, `label_integrity`, `control_reproduced`
and `frozen_trunk_held` all pass. The two gates that are red in every arm read - `source_identity`,
which compares the arm against the *published* checkpoint it is not, and `stage_sane`, a trial
property of reading an arm's own lattice - are the same two EXP-078 carried and are outside the
declared required set, which is unchanged from EXP-078's aggregate.

The pre-registered prediction held on its branch and missed both bands low: the granted ceiling
(`0.720`-`0.835`) came in `0.026962` under its floor and the stage read (`0.700`-`0.760`)
`0.044262` under its own, while `zero exact boards` held. The miss is recorded rather than reframed.

**One line on adaptation:** if the deficit survives with capacity freed and the patch supplies nothing
the trunk lacks, adaptation cannot reach it - adaptation moves confidence and the operating point, not
the information before the decision - so unsupervised adaptation is not worth building on this read.

**One line on the direction:** the local-evidence read path is closed, not repriced. Its own failure
mode was capacity, that was tested directly, and freeing capacity made the arm slightly worse.

## 5. What would have changed the reading, and what does not

The frozen trunk is EXP-078's *patch-trained* trunk, so `0.837174` is a cross-trunk comparison; the
`0.709210`-anchored delta is the direct one and it is negative. The head was reset to its seeded
initialization, which is a handicap against the joint arm - the joint head had `1,024` steps of
co-adaptation - so a head-only arm landing between `0.709210` and `0.837174` would have been
ambiguous between capacity and reset cost. It landed *below* the joint arm: freeing capacity bought
nothing before that handicap is counted, and both pre-registered thresholds are far above the result.
Neither reading is narrowed by the confounds in the direction that would rescue the patch.

## 6. Retained failures

- `runs/exp079-profile` - the child ran outside `run_bounded`, refused by the job-identity guard
  (V-030). Retained, not deleted.
- `runs/exp079-profile-r2` - failed at `training_snapshot._signature`: a trainable-only optimizer is
  refused because the snapshot requires every named tensor to be owned exactly once. Fixed by keeping
  the whole parameter set in the optimizer and freezing through `requires_grad`; the card carries the
  amendment, made before any receipt existed.
- `runs/exp079-fit` - refused at admission: its job carried `--work-items 1`, and every training job
  in this project is declared `2`. The profile was retaken with the declared shape.
- `runs/exp079-profile-r3` - same shape (`--work-items 1`), superseded by r4.
- The standing gate block needed no retry: `runs/exp079-gates-job.json` is `passed` in `424.5` s with
  `0` problems over its `7` gates, which is what the aggregate's `ghost_audit` records.

## 7. Commands

    .venv/Scripts/python.exe scripts/run_bounded.py --memory-mib 2048 --wall-seconds 900 \
      --work-items 2 --threads 1 --receipt runs/exp079-profile-r4-job.json -- \
      ".venv\Scripts\python.exe" scripts/train_m2_stream.py --output runs/exp079-profile-r4 \
      --model accuracy --component-capacity 64 --component-identity-readout positional \
      --component-endpoint-term length --occupancy-factor 4 --occupancy-positive-weight 4 \
      --occupancy-detail 1 --cell-evidence 1 --freeze-trunk 1 --init-weights-from runs/exp078-fit-r2 \
      --curriculum stream-v1 --corpus v4m --native-capture --capture-max-side 512 \
      --trunk-dimension 240 --steps 2 --seed 20261026 --learning-rate .001 --wall-seconds 600 \
      --evaluate-every 128 --development-groups 8 --checkpoint-every 64 --profile-square

    .venv/Scripts/python.exe scripts/run_bounded.py --memory-mib 2048 --wall-seconds 5400 \
      --work-items 2 --threads 1 --receipt runs/exp079-fit-r2-job.json -- \
      ".venv\Scripts\python.exe" scripts/train_m2_stream.py --output runs/exp079-fit-r2 \
      --model accuracy --component-capacity 64 --component-identity-readout positional \
      --component-endpoint-term length --occupancy-factor 4 --occupancy-positive-weight 4 \
      --occupancy-detail 1 --cell-evidence 1 --freeze-trunk 1 --init-weights-from runs/exp078-fit-r2 \
      --curriculum stream-v1 --corpus v4m --native-capture --capture-max-side 512 \
      --trunk-dimension 240 --steps 1024 --seed 20261026 --learning-rate .001 --wall-seconds 5400 \
      --evaluate-every 128 --development-groups 8 --checkpoint-every 384 \
      --admission runs/exp079-profile-r4

    .venv/Scripts/python.exe scripts/reader_stage_read.py --trial EXP-045 \
      --output runs/exp079-control-read.json
    .venv/Scripts/python.exe scripts/reader_stage_read.py --trial EXP-045 \
      --run runs/exp079-fit-r2 --output runs/exp079-read.json
    .venv/Scripts/python.exe scripts/exp079_aggregate.py
