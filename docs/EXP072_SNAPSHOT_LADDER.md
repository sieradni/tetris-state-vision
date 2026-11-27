# EXP-072 - the width ladder read at every retained checkpoint

**Status.** Run and refused. Deciding receipts: the gate job
`runs/exp072-gates-job-r7.json` (`passed`, exit `0`) and the read job
`runs/exp072-read-job-r7.json` (`passed`, exit `0`), both at head `52ed74d` with
`git_dirty: false`; report `runs/exp072-ladder.json`, gate report
`runs/exp072-gates.json`, gate block `runs/exp072-gate-block.json`, row ledger
`runs/exp072-ladder-rows.jsonl`. The card is EXP-072 in
[EXPERIMENT_CARDS.md](EXPERIMENT_CARDS.md).

## 1. Why this card

EXP-053 measured the two EXP-044 fits as capacity points and disqualified both of
their final steps: the `240` lever's development accuracy peaks at step `512`
(`0.823889`) and ends at `1024` (`0.707778`), and the `192` control is not monotone
either. Its open item was therefore the ladder re-derived at the best point each fit
actually reached rather than at the arbitrary final step. Both fits retained every
checkpoint, so the re-derivation needs no training, no new population and no new
label: only a declared way to pick the points and a read of the committed weights.

## 2. What was read

`scripts/exp072_snapshot_ladder.py` takes each fit's eight checkpoints
(`training-snapshots/step-000128-*` through `step-001024-*`) and, for each one,
verifies the `tensors.pt` digest against its own `manifest.json`, verifies the tensor
shapes and dtypes against the manifest's signature, loads the tensors into a fresh
copy of the model its fit's checkpoint config declares, and reads it with the same
path EXP-044 used: `reader_convention_read.score_case` at the stage lattice,
`reader_occupancy_read.pooled`, F1 at the `0.0` crossing with the label-chosen best
threshold reported beside it. Each arm's final checkpoint is read through the same
opening path EXP-044's own journal used, and both reproduce the published finals
(`0.631462`, `0.756720`) exactly.

Two selection rules were declared before the run:

- **development peak** (admissible): the checkpoint with the highest committed
  `development.cell_accuracy`, ties to the earlier step. The control's is step `128`
  (`0.798333`), the lever's step `512` (`0.823889`, tied with `768`, so the earlier
  step wins).
- **best** (label-chosen bound, never the verdict): the checkpoint with the highest
  held-out F1.

## 3. Gates

The gate job re-runs `scripts/regime_ghost_audit.py` and its report equals
`runs/regime-ghost-r28.json` block for block except `elapsed_seconds`:

| gate | measured |
| --- | --- |
| r4 candidate | `3` errors, `26` exact |
| EXP-068 mirrored admission | accepted; mirrored arm `2` errors, `27` exact |
| EXP-069 combined read | `0` errors, `28` exact |
| EXP-070 strata | ghost `11` boards / `194` locked / `0` errors; ghost-free `17` / `115` / `0` |
| EXP-070 aggregate | `0` errors, `28` exact, `2,986` fixed cells |
| EXP-071 registration | refused; `recovered_mean` `1.911356` against stage `0.329292`, control `1.216648`, read `2` errors, `28`/`28` features matched |
| read population | `15` boards, `3` clients, `3,000` cells at every one of the `16` checkpoints |

The read job refuses to start unless every one of those numbers matches the block, so
a mismatched instrument cannot produce a decision.

## 4. The measurement

Held-out F1 at the stage lattice, both fits, all sixteen checkpoints:

| step | `192` dev | `192` F1 | `192` bound | `240` dev | `240` F1 | `240` bound |
| --- | --- | --- | --- | --- | --- | --- |
| 128 | 0.798333 | 0.621866 | 0.714796 | 0.786111 | 0.492991 | 0.697248 |
| 256 | 0.737778 | 0.663170 | 0.808950 | 0.766667 | 0.683138 | 0.713351 |
| 384 | 0.711111 | 0.588539 | 0.807993 | 0.775556 | 0.637844 | 0.846767 |
| 512 | 0.797778 | 0.683855 | 0.757370 | 0.823889 | 0.704341 | 0.708469 |
| 640 | 0.739444 | 0.644168 | 0.776899 | 0.805000 | 0.742594 | 0.824379 |
| 768 | 0.782778 | 0.737637 | 0.763934 | 0.823889 | 0.745530 | 0.770241 |
| 896 | 0.548333 | 0.467206 | 0.778163 | 0.803889 | 0.744837 | 0.770062 |
| 1,024 | 0.731111 | 0.631462 | 0.817494 | 0.707778 | 0.756720 | 0.792880 |

At their best checkpoints, by client:

| client | `192` at `768` | `240` at `1,024` | paired |
| --- | --- | --- | --- |
| `console_tv_v4` | 0.690678 | 0.709402 | +0.018724 |
| `mobile_dark_v4` | 0.756757 | 0.783333 | +0.026576 |
| `mobile_light_v4` | 0.763419 | 0.775348 | +0.011929 |
| all five boards | 0.737637 | 0.756720 | +0.019083 |

Every checkpoint of both arms scores `0` exact boards out of `15`; best per-cell error
is `0.117667` for the lever (step `1,024`) and `0.127333` for the control (step `768`).

## 5. The verdict

Refused, by the card's own arithmetic:

- paired best-vs-best `+0.019083`, which is `0.000917` below this programme's `0.020`
  claim floor;
- lever best `0.756720`, which is `0.105917` below the `0.862637` replacement bar;
- the lever is positive in all three clients but at `+0.011929` to `+0.026576`, so no
  client reaches the floor alone either.

The lever's best checkpoint is its final step, and the control's is not, so this is
not the "budget still binding" case the card allowed for: the lever did converge, and
at convergence it is `0.019083` ahead. EXP-044's published `+0.125258` compared both
arms at step `1,024`; crediting each arm with its own best step removes almost all of
it. The width lever is not worth a direction change at this budget, corpus, head and
seed.

## 6. Prediction against measurement

Six of ten registered predictions held.

| claim | registered | measured | held |
| --- | --- | --- | --- |
| control development peak is step `128` | `128` | `128` | yes |
| control peak read `<= 0.60` | `0.60` | `0.621866` | no |
| lever development peak is step `512` | `512` | `512` | yes |
| lever peak read in `0.75`-`0.82` | `[0.75, 0.82]` | `0.704341` | no |
| control best in `0.68`-`0.75` | `[0.68, 0.75]` | `0.737637` | yes |
| lever best in `0.78`-`0.84` | `[0.78, 0.84]` | `0.756720` | no |
| delta at best about `+0.09`, `>= 0.020` | `[0.02, 0.14]` | `0.019083` | no |
| the lever is refused | `refused` | `refused` | yes |
| exact boards stay `0` | `0` | `0` / `0` | yes |
| lever positive in `>= 2` of `3` clients | `2` | `3` | yes |

The shape was right and the size was wrong: I over-credited the lever by `0.023` at
its best point and under-credited the control at its peak by `0.022`. The refusal
itself turned on `0.000917`, so the registered delta was the one term that mattered
and it missed by less than one thousandth of an F1 point.

## 7. What this closes, and what it does not

Closed: EXP-053's open item. The ladder has now been read at every retained point of
both fits, and no point of either arm reaches the replacement bar or clears the claim
floor against the other arm's best. No re-reading of these weights can change that,
and the card forbids re-tuning against the same read.

Also measured, as a by-product: the `9`-scored-board development probe does not order
checkpoints. It selects steps whose held-out reads are `0.116` (control) and `0.052`
(lever) worse than each arm's best, so its `~0.80` accuracy is a training diagnostic
and never a model-selection instrument.

Not closed: trunk width as a mechanism. This is one seed, one corpus (`v4m`), one
head (`Linear(dim, 1)` occupancy beside the unchanged decoders) and one `1,024`-step
budget; a different head or corpus is a different card and would need its own
arithmetic. Nothing here touches the certified `0/2,986` read, which is a
granted-frame teacher and instrument, nothing here is a release or held-out claim, and
nothing here changes what the read depends on. No third width, no seed re-roll and no
longer schedule at `192` is licensed by this result.

## 8. Failures retained

| attempt | receipt | outcome |
| --- | --- | --- |
| r1 | `runs/exp072-ladder-job.json` | failed, `425.36` s: gate and reads in one job; the audit's `sys.modules` purge orphaned the read path (V-307) |
| r2 | `runs/exp072-gates-job.json` | gate report identical to r28 but refused on my pre-registered EXP-068 quote (`1`/`27`); the measured count is `2`/`27` |
| r3 | `runs/exp072-read-job-r3.json` | interrupted at `340.697` s by the desktop restart, fifteen reads lost because the report was memory-only (V-309) |
| r4 | `runs/exp072-read-job-r4.json` | failed at report assembly after all eighteen rows (`KeyError: 'f1'`, V-308); no read lost, the ledger held them |
| r5 | `runs/exp072-read-job-r5.json` | passed, `20.407` s ledger replay, report written; superseded because its gate receipt cited a different head |
| r6 | `runs/exp072-gates-job-r6.json`, `runs/exp072-read-job-r6.json` | gate passed and clean at `a4ba47a`, read passed but recorded `git_dirty: true` (this card was edited while it started), so the pair cannot close the experiment |
| r7 | `runs/exp072-gates-job-r7.json`, `runs/exp072-read-job-r7.json` | the deciding pair, both `passed`, both clean at `52ed74d`, identical numbers |

## 9. Limitations

Two committed fits, one seed, synthetic generators only, one raster per board, `15`
held-out boards across three clients. The label-chosen bound is reported for mechanism
only; at the lever's best checkpoint it is `0.792880`, still `0.069757` below the
replacement bar, so even perfect threshold placement could not have rescued the arm.
The read is the stage lattice, not the checkpoint's own placement, for continuity with
EXP-044/EXP-045.

## 10. Commands

    .venv/Scripts/python.exe -X utf8 scripts/run_bounded.py --memory-mib 4096 \
      --wall-seconds 900 --work-items 1 --threads 1 \
      --receipt runs/exp072-gates-job-r7.json -- \
      ".venv\Scripts\python.exe" scripts/exp072_snapshot_ladder.py \
      --gates-only --output runs/exp072-gate-block.json

    .venv/Scripts/python.exe -X utf8 scripts/run_bounded.py --memory-mib 4096 \
      --wall-seconds 600 --work-items 18 --threads 1 \
      --receipt runs/exp072-read-job-r7.json -- \
      ".venv\Scripts\python.exe" scripts/exp072_snapshot_ladder.py \
      --output runs/exp072-ladder.json

The gate report is `runs/exp072-gates.json` (sha256
`cafb2ad738b84ed2...`), carried into the read report by digest, so the read job's
decision is explicit about which gate block it consumed.
