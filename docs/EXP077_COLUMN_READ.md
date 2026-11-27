# EXP-077 - the column-context read-out at the committed baseline: refused

**Status.** Run and **refused**. The one structural change the record itself names - per-cell vertical
context, the column below the cell - is measured at the baseline every bar in this programme is
defined at, with no new code. Receipts `runs/exp077-profile-r3-job.json`, `runs/exp077-fit-r5-job.json`,
`runs/exp077-gates-r4-job.json`, `runs/exp077-control-read-job.json` and `runs/exp077-read-job.json`,
all `passed`, at head `c92f613` with `git_dirty: false`; report `runs/exp077-read.json`; aggregate
`runs/exp077-result.json`; card EXP-077 in [EXPERIMENT_CARDS.md](EXPERIMENT_CARDS.md).

## 1. What was asked, and what was already there

M4's conclusion named the change: "the occupancy head needs cell-relative vertical context - a
per-column stack profile, or a tap that sees the column below the cell", and M5 built exactly that tap
(`--occupancy-column 1`: the mean decoder cell feature strictly below and strictly above the cell in
its own column, plus the two span fractions, through a zero-initialised `2*dimension+2 -> dimension`
projection). M5 measured it at `64` steps in the M3-era objective, where the arm sat at `0.312087` F1
and its AUC rose `+0.017048` while F1 and precision fell, and concluded the vertical structure was not
the missing information.

It had never been measured at the `240`-wide, `1,024`-step, v4-native baseline whose stage-lattice
read is `0.756720` and whose replacement bar is `0.862637`. That is the measurement this card makes,
and it needs no new module: the tap is frozen and zero-initialised, so step zero is the published
function and no digest moves.

The "per-column stack profile supervision" half of the arm was **not** built, and the card records
why: a profile target is a new loss term or head, the training entry point is a single `main()` with
no injection seam, and a replacement loop would confound the paired comparison. The tap is the
information path the profile would have organised; if the tap does not pay here, the profile has
nothing to organise.

## 2. The one clean pass

Five bounded jobs, one at a time, all at head `c92f613`:

| job | receipt | result |
| --- | --- | --- |
| `2`-step admission profile | `runs/exp077-profile-r3-job.json` | `passed` |
| matched `240`/`1,024` fit with `--occupancy-column 1` | `runs/exp077-fit-r5-job.json` | `passed`, `2,652.7` s, peak `1.14` GiB, checkpoint round-trip exact |
| ghost audit | `runs/exp077-gates-r4-job.json` | `passed`, identical to `runs/regime-ghost-r28.json`, `0` problems |
| control read (EXP-044's `240` checkpoint, stage lattice) | `runs/exp077-control-read-job.json` | `passed`, `45.6` s, stage F1 exactly `0.756720` |
| arm read (`--occupancy-column 1` checkpoint, same conditions) | `runs/exp077-read-job.json` | `passed`, `45.7` s |

The fit took `2,652.7` s against EXP-044's `1,899.2` for the same recipe without the tap: the column
projection adds a per-cell read of `2*dimension+2` features, and the arm is `1.40x` slower. Three
snapshots at the `384` cadence, `467` MB on disk against the card's `1.5` GiB.

The ghost audit reproduced r4 `3`/`26`, EXP-068's mirrored `2`/`27` accepted, EXP-069's `0`/`28`,
EXP-070's strata `11`/`194`/`0` and `17`/`115`/`0` with the `0`/`28`/`2,986` aggregate, and EXP-071's
`1.911356` refusal, block for block.

## 3. The result

| read | control | arm | delta |
| --- | --- | --- | --- |
| stage lattice (the deciding condition) | `0.756720` | **`0.744620`** | **`-0.012100`** |
| the checkpoint's own lattice | `0.675567` | `0.571116` | `-0.104451` |
| granted lattice (oracle) | `0.797222` | `0.793080` | `-0.004142` |
| granted-lattice per-cell error | `33.718%` | `34.289%` | `+0.571` pts |
| exact boards | `0` | `0` | - |
| to the `0.862637` bar | - | `-0.118017` | - |

Paired board by board at the stage lattice: mean `-0.019604`, `5` of `15` positive, worst
`dev-6917-v0` (`0.764706` against `0.880000`, `-0.115294`, `mobile_light_v4`), best `dev-6915-v2`
(`+0.059431`). Per client: `0.688131` / `0.759803` / `0.738856` against `0.697592` / `0.761958` /
`0.786051` - the largest single client fall is `mobile_light_v4` at `-0.047195`.

**Verdict: refused.** The stage-lattice read is `0.012100` below the control, under the `0.020` floor
in magnitude and `0.118017` under the bar, with the same `0` exact boards.

## 4. What the shape of the loss says

The arm is worse at **every** lattice, including the granted one (`-0.004142`, per-cell error up
`0.571` points). That rules out placement as the cause: with the frame given, the read is still worse.
It also drains the tap's own best case - the oracle F1 is an upper bound on what any read can
recover from these weights, and it fell. So the column summary did not add information the head
lacked; at this budget it cost a little, most where the control was strongest
(`mobile_light_v4` `0.786051` -> `0.738856`).

That is M5's finding reproduced at `16x` the steps and on the current objective: a column summary can
say a column has material, not which row is filled, and the head spends capacity on the former. The
`0.242`-F1 placement term, the `0.125` width/budget term and now the vertical-context term are each
measured; none of them is the tail.

## 5. Prediction, and where it missed

Registered before the profile job existed: refused, stage F1 in `0.746`-`0.776`, paired delta in
`-0.010`-`+0.010`, zero exact boards. Held: refused, zero exact boards. Missed: the band - the arm
landed `0.744620`, `0.001380` under it, with a delta of `-0.012100`, `0.002100` worse than the
registered worst case. The miss is recorded, not reframed; the direction was right and the magnitude
was slightly underestimated.

## 6. Failures retained

- `runs/exp077-fit` - killed at step `412`. The measured rate (`0.311`-`0.373` steps/s) projected past
  the declared `2,800` s cap, so the attempt was stopped rather than wasted at its warp; no receipt
  exists and it is not evidence.
- `runs/exp077-fit-r2` - refused by the harness's own admission join in `6.2` s (`failed`, exit `1`):
  the fit's declared `2,048` MiB ceiling must equal the profile's, and the profile had been taken at
  `4,096`. The lesson is a card-ordering one, recorded in the card's amendment.
- Two `memory_pressure` refusals (exit `125`, `os_commit_reservation`) at `4,096` and `2,048` MiB
  when the host's commit sat at `36.7`-`39.6` GB against a `40.79` GB stop threshold; the chain ran
  once commit fell to `32.6` GB.
- The clean r5 chain is the one that decides. No instrument defect was found: the control read
  reproduces `0.756720` to the digit, so the read path is unchanged, and no numbered bug-log entry is
  opened by this card.

## 7. What this licenses

Nothing on the read side, and the wall is untouched. It closes the last structural lever the record
named: capacity, head shape, width, budget, lattice, canonicalization, aggregation, structure,
coverage and now vertical context are each refused at a measured baseline. The certified `0/2,986`
granted-frame read, the `26.417x` wall, and the granted-frame dependency are all as they were.

## 8. Commands

    .venv/Scripts/python.exe -X utf8 scripts/run_bounded.py --memory-mib 2048 \
      --wall-seconds 3600 --work-items 2 --threads 1 \
      --receipt runs/exp077-fit-r5-job.json -- ".venv\Scripts\python.exe" \
      scripts/train_m2_stream.py --output runs/exp077-fit-r3 --model accuracy \
      --component-capacity 64 --component-identity-readout positional \
      --component-endpoint-term length --occupancy-factor 4 --occupancy-positive-weight 4 \
      --occupancy-detail 1 --occupancy-column 1 --curriculum stream-v1 --corpus v4m \
      --native-capture --capture-max-side 512 --trunk-dimension 240 --steps 1024 \
      --seed 20261026 --learning-rate .001 --wall-seconds 3600 --evaluate-every 128 \
      --development-groups 8 --checkpoint-every 384 --admission runs/exp077-profile-r3

    .venv/Scripts/python.exe scripts/reader_stage_read.py --trial EXP-045 \
      --output runs/exp077-control-read.json
    .venv/Scripts/python.exe scripts/reader_stage_read.py --trial EXP-045 \
      --run runs/exp077-fit-r3 --output runs/exp077-read.json
    .venv/Scripts/python.exe scripts/exp077_aggregate.py
