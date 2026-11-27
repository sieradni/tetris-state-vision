# EXP-073 - checkpoint ensembling as the per-cell-error object

**Status.** Run and refused, as a mechanism and as a replacement. Receipts:
`runs/exp073-gates-job.json` (`passed`), `runs/exp073-read-job.json` (`passed`),
`runs/exp073-train-job.json` (`passed`), all at head `4850308` with `git_dirty: false`;
reports `runs/exp073-ensemble.json`, `runs/exp073-train-mix.json`, gate block
`runs/exp073-gate-block.json`, per-cell logit caches `runs/exp073-logits-192.npz` and
`runs/exp073-logits-240.npz`. The card is EXP-073 in [EXPERIMENT_CARDS.md](EXPERIMENT_CARDS.md).

## 1. Why this card, and why not the wall protocol

EXP-072 refused the width ladder and left the programme on a single term: per-cell error.
Two cards were licensed by that result - a per-cell-error object with its own ceiling, or the
section 5 wall protocol. The wall protocol is not admissible yet by its own clause 5.4 ("a cheap
decisive instrument has been run first"), and its converse says a direction with a feasibility
argument is attacked before it is retired. EXP-072's ladder supplied a candidate instrument for
free: it measured a `0.27` F1 swing across eight checkpoints of one trajectory at fixed weights and
fixed data. If that swing is jitter, averaging eight members should cancel it; if it is drift,
averaging cannot. Either answer is decisive, and the arm costs eight model loads and no fit. The
per-cell-error object was therefore taken first, with its ceiling stated in advance: the arm can
at most approach the granted-lattice oracle `0.898894`, and cannot reach the `0.026%` release gate.

## 2. Instrument and gates

`scripts/exp073_ensemble_read.py` reloads every checkpoint of both EXP-044 arms through the same
verified path EXP-072 used, keeps the per-cell logits, checks each checkpoint's F1 and per-cell
error against EXP-072's committed row, and then averages logits cell by cell across all eight
checkpoints of an arm. One rule, registered before the run: mean over every checkpoint, read at the
unchanged `0.0` crossing (mean logit `0` is mean probability `0.5`). No checkpoint is selected, no
parameter is fitted and no threshold is tuned.

Gates, all green in the deciding read:

- the ghost audit equals `runs/regime-ghost-r28.json` block for block except elapsed (`574.6` s):
  r4 `3`/`26`, EXP-068 accepted with its mirrored arm at `2`/`27`, EXP-069 combined `0`/`28`,
  EXP-070 strata `11`/`194`/`0` and `17`/`115`/`0` with aggregate `0`/`28`/`2,986`, EXP-071
  refused at `1.911356`;
- all `16` single-checkpoint rows reproduce EXP-072's ladder to `1e-6`, and the re-derived ladder
  decision equals the record: control `0.737637` at step `768`, lever `0.756720` at step `1,024`,
  paired `+0.019083`, `refused`;
- every read scores `15` boards, `3` clients and `3,000` cells, with identical client sets.

## 3. The arm

| arm | best single checkpoint | ensemble F1 | delta | per-cell error | exact |
| --- | --- | --- | --- | --- | --- |
| `192` control | `0.737637` at step `768` | `0.703611` | `-0.034026` | `0.158667` (single `0.127333`) | `0` |
| `240` lever | `0.756720` at step `1,024` | `0.766714` | `+0.009994` | `0.109333` (single `0.117667`) | `0` |

Per client:

| client | `192` single | `192` ensemble | delta | `240` single | `240` ensemble | delta |
| --- | --- | --- | --- | --- | --- | --- |
| `console_tv_v4` | 0.690678 | 0.662835 | -0.027843 | 0.709402 | 0.707424 | -0.001978 |
| `mobile_dark_v4` | 0.756757 | 0.725528 | -0.031229 | 0.783333 | 0.788671 | +0.005338 |
| `mobile_light_v4` | 0.763419 | 0.721137 | -0.042282 | 0.775348 | 0.801636 | +0.026288 |

The lever ensemble is non-negative on `8` of `15` boards, the control's on `1` of `15`.

## 4. The refusal, and what it measures

The lever's `+0.009994` is `0.010006` short of the `0.020` floor and the board count is `8`/`15`
against a required `11`; the control's ensemble is `0.034026` *below* its best single. Both
ensembles are below `0.862637`. The ensemble's own label-chosen bound (`0.773273` for the lever) is
*lower* than the best single's (`0.792880`), so the loss is not threshold placement: averaging moves
the ranking as well as the operating point. The lever's per-cell error does improve
(`0.117667 -> 0.109333`), which is the one part of the registered prediction that held, and it is
too small to clear the floor on its own.

The mechanism this refutes is the one the card named: that the `0.27` swing is label-independent
jitter. It is not. The eight checkpoints of one trajectory are systematically different estimators:
their mean sits `0.034` under the control's best member and just under the lever's final member.
Averaging a drifting trajectory moves the estimate toward the trajectory's centre of mass, not
toward the truth, so at this budget and corpus a free aggregation cannot lower per-cell error.

## 5. The training-mix diagnostic

Declared before the run, on the lever arm only, on the `36`-case training mix (`7,200` cells):
best single `0.643544` at step `512` (`0.118472` per-cell error) against ensemble `0.627201`
(`0.138194`), delta `-0.016343`, `19` of `36` boards non-negative, label-chosen bound `0.655296`.
The diagnostic shows the same sign as the held-out control arm and the opposite sign to the
prediction, and being a training-mix number it cannot decide anything; it is recorded because the
doctrine requires model results twice.

## 6. Predictions

| claim | registered | measured | held |
| --- | --- | --- | --- |
| lever ensemble `0.80`-`0.84` | `[0.80, 0.84]` | `0.766714` | no |
| control ensemble `0.78`-`0.82` | `[0.78, 0.82]` | `0.703611` | no |
| both clear the `0.020` floor against own best | `>= 0.020` | `-0.034026`, `+0.009994` | no |
| lever positive in `3` of `3` clients | `3` | `2` | no |
| lever non-negative on `>= 11` of `15` boards | `11` | `8` | no |
| lever per-cell error `0.09`-`0.11` | `[0.09, 0.11]` | `0.109333` | yes |
| `0` exact boards | `0` | `0` | yes |
| both ensembles below `0.862637` | `below` | `below` | yes |
| accepted as mechanism, refused as replacement | `accepted` | `refused` | no |
| diagnostic `+0.03`-`0.06` | `[0.03, 0.06]` | `-0.016343` | no |

`3` of `10` held. The registration was wrong in the direction of the arm being useful, which is
the most informative way for a mechanism card to fail.

## 7. What this closes, and what it leaves

Closed: checkpoint aggregation as a per-cell-error lever, on both arms and on both populations.
Together with the refusals already recorded, no cheap mechanism in the record now moves per-cell
error: capacity heads (EXP-041/042/046), trunk width (EXP-044/072), lattice and canonicalization
(EXP-029-039, EXP-071), structured decoding (EXP-035), coverage (EXP-036) and aggregation (here).

Left: the section 5 wall protocol, which is now licensed rather than premature - a cheap decisive
instrument has been bought and run (`5.4`), and two independent mechanisms are measured (capacity
and geometry). The bound is arithmetic: the granted-lattice oracle reads `0.898894` F1, about
`6.3%` per-cell error, against a `0.026%` release gate, and EXP-035 measured the residual as per-cell
label error. Nothing here touches the certified `0/2,986` granted-frame read, nothing here is a
release or held-out claim, and nothing here changes the granted-frame dependency.

## 8. Failures and defects

None in this pass: the gate, read and diagnostic receipts all passed on their first attempts at one
clean head (`4850308`, `git_dirty: false`), so no numbered failure and no bug-log entry were needed.
The smoke test that preceded them read two checkpoints of each arm outside a bounded job and wrote
nothing; it is recorded here only so the record shows the instrument was exercised before launch.

## 9. Limitations

Two committed fits, one seed, synthetic generators only, one raster per board, `15` held-out boards
and `3` clients. The arm is a read-side aggregation of committed weights: it can say nothing about
training-time averaging (EMA, SWA), which is a different mechanism and would be a different card.
The bound is label-chosen and is reported for mechanism only.

## 10. Commands

    .venv/Scripts/python.exe -X utf8 scripts/run_bounded.py --memory-mib 4096 \
      --wall-seconds 900 --work-items 1 --threads 1 \
      --receipt runs/exp073-gates-job.json -- \
      ".venv\Scripts\python.exe" scripts/exp073_ensemble_read.py \
      --mode gates --output runs/exp073-gate-block.json

    .venv/Scripts/python.exe -X utf8 scripts/run_bounded.py --memory-mib 4096 \
      --wall-seconds 1200 --work-items 18 --threads 1 \
      --receipt runs/exp073-read-job.json -- \
      ".venv\Scripts\python.exe" scripts/exp073_ensemble_read.py \
      --mode read --output runs/exp073-ensemble.json

    .venv/Scripts/python.exe -X utf8 scripts/run_bounded.py --memory-mib 4096 \
      --wall-seconds 2400 --work-items 18 --threads 1 \
      --receipt runs/exp073-train-job.json -- \
      ".venv\Scripts\python.exe" scripts/exp073_ensemble_read.py \
      --mode train --output runs/exp073-train-mix.json

Timings: gate `574.6` s, held-out read `217.5` s, diagnostic `348.4` s; peak job commit
`1.29` GiB, under the declared `4,096` MiB.
