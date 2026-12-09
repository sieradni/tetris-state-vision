# Owner decisions: the three open basis changes

Status: **owner packet, 2026-11-19; D1-D3 approved (section 8); forward compute policy adopted
2026-11-20.** Docs-only. This page states, for each question, the exact ask, what either answer
authorizes, what happens to receipts already published, and a pre-registered card. The owner
approved all three on 2026-11-19 and explicitly made D2/D3 non-blocking. The forward compute
decision is now recorded in section 9: corpus generation is CPU-only and GPU-independent, CUDA
is the forward training-throughput device, and EXP-017 is optional basis evidence rather than a
corpus or training blocker. Approval is not a receipt; no EXP-016/EXP-017 run exists.

The three are grouped here for one reason. Each is not an ordinary experiment but a change to a
**measurement basis** — the population a model is trained on, the ruler a verdict is judged
against, or the device a number is measured on. **Amended 2026-12-09.** Under [AGENTS.md](../AGENTS.md) decision rights this page is a closed
record. A basis change - a population, a ruler, a device - is a research parameter and therefore a
card decision; the three asks below are answered in section 8 and none of them blocks work. What
stays reserved is narrow: a product claim or release text, real captures, push and publishing,
and the reserved list itself. The paragraphs below are kept as the record of why these three were
once treated as reservations.

The programme's own rules reserve basis changes
to the owner: [PLAN.md](PLAN.md) section 2.1 leaves corpus-v4 admission and the pricing curve to
the owner, [DECISION_AUDIT.md](DECISION_AUDIT.md) section 3 leaves `0.25`/`0.10` and the `5.0` s
budget to the owner, and [COMPUTE.md](COMPUTE.md) section 3 says a run is comparable only with a
receipt produced on the same device and thread count. This page makes those calls answerable in
one place, without re-reading the plan.

## 1. The ledger

| # | Decision | A "yes" admits | A "no" leaves | Card |
|---|---|---|---|---|
| **D1** | Corpus v4 admission (PLAN Step 1b) | A new training population and its bounded gate; **no training** | Corpus v3 as the record; Steps 2-4 unstarted | EXP-015 |
| **D2** | `0 -> 2.5`-cell pricing curve | One read-only calibration of the `0.25`/`0.10` ruler | The ruler uncalibrated; nothing else moves | EXP-016 |
| **D3** | Three-seed GPU re-baseline | Six paired fits that measure the CPU/CUDA difference | GPU stays throughput-only; no cross-device claim | EXP-017 |

Reply form, so the answer needs no prose:

```
D1 corpus v4:        yes / no
D2 pricing curve:    yes / no
D3 GPU re-baseline:  yes / no
Sequence:            S1 (plan order) / S2 (price-first)
```

Section 6 states S1 and S2 in full. The agent does not choose between them.

## 2. D1 — corpus v4 admission (PLAN Step 1b)

### 2.1 The ask

> **Do you admit corpus v4 as Step 1b's population — at least `20,000` training cases, at least
> `20` appearance families the training split can draw, continuous photometric axes, the
> `holdout-v1` board and archetype blocks extended to a larger group space, and at least one
> admitted development client rendered outside the current `10`-`32` px training band — and
> authorize the bounded gate EXP-015 to measure whether that corpus is `corpus-valid`?**

### 2.2 Why it is the owner's

- PLAN section 2.1 names corpus-v4 admission as the owner's. It is the exit condition of Step 1:
  `corpus_audit` must report `corpus-valid` "on a scale-up with continuous appearance axes and a
  board/archetype/resolution holdout".
- A corpus is a population. `COMPUTE.md` section 3 records that even a device flag leaves
  "scheduling, hyperparameters, seeds, population, thresholds and every pricing constant"
  untouched; a population change is a different kind of act.
- The scale-up is not a loop bound. `sample_case_v3` accepts only `group_index < 4096` and
  `view in (0, 1, 2)`, i.e. `4,096 x 3 = 12,288` cases per split at the generator's own cap, and
  `holdout-v1`'s board blocks leave training `3,072` groups, or `9,216` cases
  ([HOLDOUT_DESIGN.md](HOLDOUT_DESIGN.md) section 3). Reaching `20,000` needs `6,667` training
  groups (`6,667 x 3 = 20,001`; HOLDOUT_DESIGN section 4), so the group space must be extended,
  not merely sampled harder.
- Step 1a found the third holdout axis missing, not merely weak: every admitted development
  client sits at `10`-`18` px inside training's `10`-`32` px band, so the resolution axis is
  reported **unheld** ([HOLDOUT_DESIGN.md](HOLDOUT_DESIGN.md) section 2). v4 has to supply an
  admitted client outside that band before a resolution-transfer claim exists.

### 2.3 What a "yes" authorizes, and what it does not

**Authorizes:** a v4 sampler and client pool behind a new opt-in policy; the continuous
photometric axes (gamma, contrast, palette jitter, blur, noise, scale, crop) crossed with the
extended group/view space; an audit path for v4; and the EXP-015 gate run. It authorizes writing
`docs/corpus-v4-audit.json`, its summary and a v4 drift pin, and — only if a shared generation or
audit source moves — re-issuing the v3 gate and pin as a new revision at the v4 head.

**Does not authorize:** any model training; EXP-002 or Steps 2a-2c; any claim that v4 improves
accuracy; any change to the `0.25`/`0.10` bars, the `5.0` s budget or the device policy; any edit
to a published receipt, verdict or deciding population; any mutation of the v3 defaults that
would change a v3 case.

### 2.4 What either answer does to receipts already published

- **Yes.** No published model number is re-scored. Every v3 receipt keeps its v3 scope; the v3
  corpus gate and pin either stay byte-identical (if v4 is additive) or are re-issued as a new
  revision with identical facts (if v4 moves a shared source), with the old revision preserved.
  The v4 gate is a **new** artifact and a new pin; it does not overwrite `docs/corpus-v3-audit.json`.
- **No.** Corpus v3 stays the record. Step 1 remains open, so PLAN section 2 keeps Steps 2a-2c
  barred behind Step 1's missing exit number. Nothing published moves.

### 2.5 Card EXP-015 — corpus v4 admission gate

*Pre-registered here; not admitted. On a yes this text is entered in
[EXPERIMENT_CARDS.md](EXPERIMENT_CARDS.md) under `EXP-015` and launched from the commit that
enters it. One card, one corpus question; no model.*

- **Population.** v4 training split, `6,667` groups x `3` views = `20,001` cases, under
  `holdout-v1`'s `75` / `18.75` / `6.25` board-block proportions extended to the larger group
  space. Gate sample: `192` groups x `3` views x `3` splits = `1,728` cases, twice the v3 gate's
  `864`-case sample. The full-corpus count is arithmetic over the sampler declaration, not a
  rendering of all `26,668` cases: the audit holds its cases in memory, and `864` cases already
  peak at `512,118,784` B, so a full render would exceed the declared job ceiling (about
  `15.8` GB by linear scaling).
- **Admission.** Three conditions, all declared before the run:
  1. **Additive v4.** A new sampler/pool module and a new policy name; `sample_case_v3`,
     `TRAIN_CLIENTS`, `DEV_CLIENTS` and the v3 split mapping are unchanged, so an old
     `(group, view, split, seed)` still yields the same pixels and labels.
  2. **Continuous axes.** Gamma, contrast, palette jitter, blur, noise, scale and crop are drawn
     from declared continuous ranges and crossed with the group/view space; at least one of them
     has at least `8` distinct emitted values in the gate sample, the audit's own coverage
     minimum for a declared axis.
  3. **Families and the resolution band.** At least `20` appearance families are drawable by the
     training split. (v3 draws `12` in training and declares `20` across all splits —
     `12` training / `3` development / `5` audit-only — so this card reads PLAN's `20` as
     training-drawable families, because DECISION_AUDIT section 2 records the binding defect as
     `12` training configs.) At least one admitted development client renders outside the
     `10`-`32` px band; the existing `review_lowres_8px` config at `(8, 8)` px is the named
     candidate, but it must be re-declared as admitted in the v4 pool, not by mutating
     `DEV_CLIENTS` (which would change `sample_client`'s modulo and every v3 split).
- **The seven answers** (DIRECTION section 2):
  1. **Mechanism.** Continuous photometric parameter draws crossed with a larger group/view
     space; procedural generation only. No read-side mechanism, no learned component, no new
     inference-path statistic.
  2. **Information.** Appearance coverage the `12`-config training list cannot express: the
     literature's largest measured lever is continuous photometric randomization, and the
     release population is a client nobody wrote a config for.
  3. **Generalization.** The `holdout-v1` board and archetype blocks are retained, and the new
     out-of-band client is the declared resolution test. A green corpus gate admits the
     population; it does not by itself claim transfer.
  4. **Population.** `20,001` training cases; `1,728` audited cases across the three splits;
     case and family counts are arithmetic, not model scores.
  5. **Kill.** Numeric, below.
  6. **Cost.** `1,728` cases at the measured gate rate of `0.0571` s/case (`49.31` s for `864`
     cases, `runs/corpus-gate-r11-job.json`) is `98.6` s, plus a `49.3` s v3 control gate on its
     own receipt; declare a `900` s wall, `4,096` MiB commit, `1,728` work items, one thread. No
     images are materialised.
  7. **Learning-path check.** It moves condition 1 (data): scale and diversity are decisions 11
     and 12, the audit's binding pair and highest-priority revisit.
- **Metric.** The audit's own `verdict` and `defects`; `cases`, `groups`, `splits`; the emitted
  axes with their distinct-value counts and ranges; the holdout leakage result; the training
  family count; the declared cell band of every admitted development client.
- **Kill.** `corpus-v4-refused` if **any** of: the verdict is not `corpus-valid`; `defects` is
  non-empty; training cases `< 20,000`; training-drawable families `< 20`; no continuous axis
  emits `>= 8` distinct values; holdout leakage is non-empty; or no admitted development client
  has a cell band wholly outside `[10, 32]` px. The refusal names the failed condition and
  publishes no corpus.
- **Control.** The v3 gate is re-run at the same head and must still report `corpus-valid` with
  `0` defects on `864` cases; the v3 pin must verify byte-identically, or be re-issued as a new
  revision with identical facts if a shared source moved. A v4 run that cannot reproduce the v3
  gate is `control-diverges` and publishes no v4 verdict.
- **Cost and receipt.** Job `runs/corpus-v4-gate-r1-job.json`; full report
  `runs/corpus-v4-gate-r1.json`; committed summary `docs/corpus-v4-audit.json` in the existing
  `corpus-audit-summary/1` format; pin `docs/corpus-v4-drift-pin.json` in `corpus-drift-pin/1`.
  `tests/test_corpus_drift.py` is repointed to the v4 pin in a new test; the v3 pin and its test
  stay unchanged.
- **Disk.** `< 0.1` GiB retained (summary, pin, logs; no images), against the headroom recorded
  in [SPACE_PLAN.md](SPACE_PLAN.md) section 3.
- **Declared bounds.** The gate audits `1,728` of `26,668` cases; it is a sample at twice the v3
  gate's density, not a per-case census. A green gate says the population is valid, not that a
  model trained on it will transfer. The continuous axes are additive; v3 stays byte-identical.
- **Decision.** Pass = Step 1's exit is measured, and Step 2 may be pre-registered. Fail = no
  Step 2 run is admitted; the named condition is the next v4 revision, under a new card.

### 2.6 Ordering consequence

D1 is the only one of the three on PLAN's critical path. Its exit is Step 1's exit, and PLAN
section 2 forbids starting Step 2's spend before that number exists. A yes does **not** start
Step 2; it admits the population and its gate.

## 3. D2 — the `0 -> 2.5`-cell pricing curve

### 3.1 The ask

> **Do you authorize EXP-016, a read-only displacement-to-readability curve on the existing
> 30-statistic true-lattice read — `0` to `2.5` cells in `0.25` steps along both lattice axes —
> reported as the largest displacement at which the committed read still meets its own standing
> `0.70` F1 / `0.90` AUC gates, with the explicit understanding that moving the `0.25`/`0.10`
> registration bars remains a separate decision you have not made?**

### 3.2 Why it is the owner's

- PLAN section 2.1 leaves the curve to the owner, and DECISION_AUDIT section 3 says plainly
  that "changing `0.25`/`0.10`" stays the owner's. Running the curve without a decision to act
  would produce a number nobody is licensed to use.
- It is not a "read-side arm on the old corpus" of the kind PLAN section 4 stops. It is a
  calibration of the ruler: the read is held fixed and the lattice is moved, so it measures the
  metric's tolerance rather than making another attempt to pass the bar. The 30-statistic read is
  already a declared instrument/teacher under DIRECTION section 3, never a shipped reader.

### 3.3 What a "yes" authorizes, and what it does not

**Authorizes:** one read on committed v3 data and the committed pixel read-out; the EXP-016
receipt. **Does not authorize:** changing `0.25` or `0.10`; re-scoring EXP-001, EXP-001b or any
EXP-005-EXP-014 number; promoting the coverage/abstention product; using the 30-statistic read in
the inference path; treating a flat curve as a solved registration.

### 3.4 What either answer does to receipts already published

- **Yes.** A new calibration receipt; no published receipt changes and no verdict moves. If the
  curve says the read survives past `0.25`, the packet records that fact and any re-pricing is a
  **new** owner decision; if it says the read collapses before `0.25`, every failing registration
  verdict is shown to have been judged at or beyond the cliff.
- **No.** The `0.25` bar remains anchored only by `M48` at `2.48` cells losing `0.938` F1
  ([DECISION_AUDIT.md](DECISION_AUDIT.md) row 10). Nothing else moves.

### 3.5 Card EXP-016 — displacement-to-readability curve

*Pre-registered here; not admitted. On a yes this text is entered in
[EXPERIMENT_CARDS.md](EXPERIMENT_CARDS.md) under `EXP-016`. No training, no search, no model.*

- **Population.** The committed M3 pixel-ceiling population: the `28` nonempty deciding boards
  from `36` training images, `5,600` known cells (`667` occupied, `4,933` empty), `12` ancestry
  groups ([M3_OCCUPANCY_PIXEL_CEILING.md](M3_OCCUPANCY_PIXEL_CEILING.md), Outcome). It is the
  population the 30-statistic read was measured on, so the `d = 0` row is an exact control.
- **Admission.** One read-only pass. Render each of the `36` images once through the committed
  replay path, then sample `pixel_ceiling.cell_features` at the true lattice and at
  `d in {0, 0.25, ..., 2.5}` cells along **two** declared translations — `+u` and `+v`, the
  lattice's own axes, sign fixed before the run. Fit the committed leave-one-group-out logistic
  read once at `d = 0` and apply those same weights at every displacement, so the curve prices
  geometry and not a re-fit. No training, no new feature, no threshold, no label change.
- **The seven answers** (DIRECTION section 2):
  1. **Mechanism.** Translation of the sampling lattice. No new computation in the read; the
     read-out is held fixed.
  2. **Information.** None added. The curve measures how much geometric error the committed
     read tolerates; it is a calibration, not a capability.
  3. **Generalization.** Not a generalization claim. The read is an instrument/teacher under
     DIRECTION section 3, and the curve inherits the population's scope.
  4. **Population.** The M3 deciding population above; no selection on the curve's outcome.
  5. **Kill.** Control failure only, numeric below; the curve itself cannot "fail" a mechanism.
  6. **Cost.** `36` replays plus `21` unique feature rows x `36` = `756` feature extractions (the
     `d = 0` row is shared by both axes) = `792` work items. The measured pixel-ceiling study did
     `36` replays-plus-extractions in `3.317` s (`runs/m3-occpix-ceiling-r1-r2-job.json`; the
     `2`-item profile took `2.031` s), so `22 x 3.317 = 72.97` s is the worst case; declare a
     `300` s wall, `1,024` MiB commit, `792` work items, one thread.
  7. **Learning-path check.** It prices decision 10, the bar every registration verdict uses;
     it does not move a model condition by itself.
- **Metric.** Per displacement and axis: occupied-cell F1 at the fixed `0.0` crossing, fold-mean
  AUC, and best swept F1; then `d_gate`, the largest `d` with F1 `>= 0.70`, and `d_auc`, the
  largest `d` with fold-mean AUC `>= 0.90`. Report both axes, the worse axis, and the bar
  distances against `0.25` and `2.5`.
- **Kill / control.** At `d = 0` the per-cell logits must equal the committed
  `docs/evidence/m3-occupancy-pixel-ceiling-r1/scope.json` `pixel_logits` within `1e-6`, and the
  aggregates must reproduce **`0.9780058651026393`** F1 and **`0.997598907703785`** fold-mean AUC
  within `1e-6`. The within-group label-shuffled control at `d = 0` must reproduce
  **`0.0029455081001472753`** F1 and **`0.48853146197549563`** fold-mean AUC within `1e-6`, i.e.
  stay collapsed. Any miss reads `control-diverges` and publishes no curve.
- **Reading.** `read-holds-to-<d_gate>` — the curve is published either way; no threshold is
  changed. If `d_gate >= 2.5` the curve is right-censored at the declared range, and a wider
  range would need a new card, not a new threshold.
- **Cost and receipt.** Job `runs/exp016-curve-r1-job.json`; committed receipt
  `docs/exp016-displacement-curve.json` carrying every per-displacement row, the `d = 0` control
  comparison and the source hashes. The harness refuses a dirty tree and records `git_head`.
- **Disk.** `< 0.05` GiB retained (one JSON, one log; no rasters, no weights).
- **Declared bounds.** Translation-only: the curve prices a rigid lattice shift, not rotation,
  scale or per-corner error. It uses the training-fit synthetic pixel-ceiling population, so it
  prices the read, not the held-out clients. One read-out and one population bound it; it is a
  calibration, not a registration result.
- **Decision.** Publish `d_gate` per axis. The owner reads it against `0.25`; the card itself
  changes no bar, no verdict and no published number.

### 3.6 Ordering consequence

D2 is independent of D1 and D3: it uses only committed v3 data and the committed read. It can run
before, beside or after either. Its only ordering relevance is that its result could change what
D1 is scaled toward — see section 6.

## 4. D3 — the three-seed GPU re-baseline

### 4.1 The ask

> **Do you authorize EXP-017, a three-seed paired CPU-one-thread versus CUDA block of EXP-001's
> unchanged `4,096`-step fit on P1 (seeds `20261026`, `20261027`, `20261028`), to measure the
> device difference per seed and pooled with a `95%` interval — so GPU rows either become
> comparable to the published CPU rows with a measured offset, or are marked as a separate
> basis?**

### 4.2 Why it is the owner's

- `COMPUTE.md` section 3: "A run is comparable only with a receipt produced on the same device
  and the same thread count," and accelerating "is therefore a **re-baseline**, not a free
  speedup." The existing evidence is one seed per policy — CPU1 `2.6722805`, CPU8 `2.9108361`,
  CUDA `2.2019467` mean corner error at `623` / `596` / `329` s — and a 2-step smoke agreeing to
  `8.7e-05` shows the spread is accumulated float-order rounding over `4,096` Adam updates, not
  a per-step bug.
- `DIRECTION.md` section 7: "A directional claim that changes the program needs a three-seed
  paired block." Three trajectories from one seed each are not a ranking, so the CUDA row "must
  not be quoted as an improvement" (COMPUTE section 3).
- The stake is the device basis for every claim-bearing training run that follows. `COMPUTE.md`
  section 1 measures `14,003` ms/step on one CPU thread against `328` ms/step on the GPU —
  `43x`, or `15.9` h against `22.4` min for a `4,096`-step fit. The GPU is the practical route to
  the reader trial the other two decisions enable, but its accuracy numbers are not yet on a
  comparable basis.

### 4.3 What a "yes" authorizes, and what it does not

**Authorizes:** six bounded fits — three seeds on CPU at one thread, the same three on CUDA —
the curator that pairs them, and the EXP-017 receipt. **Does not authorize:** adopting CUDA as
the default; changing any published CPU number; quoting V-218's one-seed `2.2019467` as an
improvement; changing seeds, population, schedule, thresholds or the device policy; using the GPU
for a claim-bearing run before the block lands.

### 4.4 What either answer does to receipts already published

- **Yes.** The published CPU receipts are unchanged; the CPU control rows must reproduce their
  means exactly. The new block either shows the device offset's interval contains `0`
  (`device-offset-within-noise`) or measures it (`device-offset-measured`). If the offset is at
  the `0.25`-cell usability scale, cross-device comparisons are forbidden without re-measurement.
  V-218's one-seed CUDA row remains historical and is not rewritten.
- **No.** V-218's rule stands: GPU is throughput-only, and a GPU row can enter a comparison only
  against another GPU row at the same thread count. Nothing published moves.

### 4.5 Card EXP-017 — three-seed CPU/CUDA re-baseline

*Pre-registered here; not admitted. On a yes this text is entered in
[EXPERIMENT_CARDS.md](EXPERIMENT_CARDS.md) under `EXP-017`. One mechanism, unchanged from
EXP-001; six fits, no new model.*

- **Population.** P1, the `326` fully corner-visible cases (`288` development + `40`
  audit-held-out, minus the `2` cropped `heldout_custom_same` cases), `1,304` corner values per
  seed, the three held-out clients, sampler seed `20261026`, three views per group.
- **Admission.** EXP-001's mechanism 1 exactly: the pilot `ImageEncoder`, the 8-number linear
  corner head, batch `1`, AdamW(`lr=1e-3`, `weight_decay=.01`), gradient clip `1.0`, `4,096`
  updates. Seeds `20261026`, `20261027`, `20261028`, each on CPU (`--device cpu`, one thread) and
  CUDA (`--device cuda`, eight threads, `--gpu-mib 4096`). Everything else is the published
  configuration; no threshold, population, schedule or metric moves. The pairing is
  policy-to-policy - the published CPU-one-thread basis against the declared CUDA-eight-thread
  basis - not a device-only contrast, because those are the two policies a future run would use.
- **The seven answers** (DIRECTION section 2):
  1. **Mechanism.** None added. The same fit is run on two device policies to measure the
     device's effect.
  2. **Information.** None added. The block prices the measurement basis, not model capability.
  3. **Generalization.** Not a generalization claim; P1 is the same held-out population
     EXP-001 used.
  4. **Population.** P1's `326` scored cases; the third seed is the only new draw, declared
     here.
  5. **Kill.** Control failure only, numeric below; the block measures a difference rather than
     passing a bar.
  6. **Cost.** Three CPU fits at the published `623` s each = `1,869` s; three CUDA fits at
     `329` s each = `987` s. Six jobs, `900` s wall and `4,096` work items each; CPU jobs declare
     `4,096` MiB commit, CUDA jobs `6,144` MiB (COMPUTE section 2 requires at least `4 GiB` for a
     CUDA context). CUDA jobs also declare `--gpu-mib 4096`. Total about `48` min serial, or about
     `31` min with a CPU and a GPU job overlapping, which COMPUTE section 2 permits when their
     limits do not overlap.
  7. **Learning-path check.** It does not move a model condition. It decides whether the
     accelerator can carry the claim-bearing training for Step 2 on a comparable basis.
- **Metric.** Per seed and device: mean and p95 corner error over the `1,304` values. Paired by
  case and seed, `Delta = CUDA - CPU1` for each of `326 x 3 = 978` seed-case values; the pooled
  mean's `95%` interval bootstraps the `326` cases (each case's three-seed mean), so the three
  seeds are not counted as independent cases. Report the per-client breakdown and the CPU
  control rows first.
- **Kill / control.** The CPU1 seed `20261026` mean must equal **`2.672281`** within `1e-6` and
  seed `20261027` must equal **`3.391933`** within `1e-6` (EXP-001's published per-seed means);
  the `326` case identities must equal EXP-001's. Any miss reads `control-diverges` and publishes
  no device claim.
- **Reading.** `device-offset-within-noise` if the pooled interval contains `0`;
  `device-offset-measured` if it does not; `device-offset-at-bar-scale` if the interval lies
  wholly outside `+/-0.25` cell, the usability bar used as a scale rather than as a new
  threshold. No threshold, verdict or policy changes automatically.
- **Cost and receipt.** Six jobs `runs/exp017-{cpu,cuda}-s<seed>-r1-job.json`, each with its own
  run directory; committed receipt `docs/exp017-gpu-rebaseline.json` carrying every seed row,
  the paired differences, the interval and the source hashes. A curator refuses to write unless
  all six job receipts are `passed`, `git_dirty: false`, at the same head, and the two CPU
  controls reproduce.
- **Disk.** `< 0.1` GiB retained. A full EXP-001 run directory is `3.9` MB including both weight
  snapshots, so six of them are about `24` MB; no optimizer state and no extra snapshots are
  kept.
- **Declared bounds.** One architecture, one population and three seeds; the interval is over
  cases, not clients, so it bounds this device-policy difference on P1 rather than every client.
  A measured offset is a property of the two policies, not of "the GPU" in general.
- **Decision.** Publish the interval. The owner decides whether GPU rows are comparable with the
  measured offset or remain a separate basis; the card changes no default.

### 4.6 Ordering consequence

D3 is independent of D1 and D2 as a run, but it is the **device basis** for any claim-bearing
training that Step 2 performs on the accelerator. It does not gate D1's corpus gate, which does
no training. A yes on D3 does not start Step 2.

## 5. What none of these decisions does

- None changes a threshold, a verdict, a deciding population or a published receipt.
- None starts training: D1 is generation plus audit, D2 is a read, D3 is a re-measurement of an
  existing fit.
- None licenses the coverage/abstention product, a new architecture, or a new inference-path
  statistic.
- None is a claim that the programme's direction changes. A yes on any of them is a basis
  measurement; the claim that follows is still Step 2's to make.

## 6. Ordering: the plan order, and the price-first option

Two sequences are live. The agent does not pick between them.

**S1 — plan order.** `D1 -> (D2 and D3 in parallel) -> Step 2`. This follows PLAN section 2:
Step 1's exit (the v4 gate) is the number Step 2 is barred on. D2 and D3 can run while v4 is
built; neither gates Step 2's start, but D3 must land before any claim-bearing GPU training
inside Step 2.

**S2 — price-first.** `D2 -> D1 -> D3 -> Step 2`. This is the efficiency option, and it is an
owner sequencing choice, not an agent preference: D2 is one read of about `73` s on committed
v3 data, and it can change **what the corpus is scaled toward**. If the read still meets its
`0.70` F1 gate at, say, `1.0` cell, then `0.25` is inside the read's own readable region and the
owner may choose to re-price the bar before spending on a `20,000`-case corpus aimed at `0.25`.
If the read collapses before `0.25`, S2 has confirmed the target before D1 spends, and D1 proceeds
as specified. Either way, D2's result does not change a threshold by itself; re-pricing remains
a separate decision.

| Relation | Consequence |
|---|---|
| D1 -> Step 2 | Step 2a-2c cannot start before D1's gate reports `corpus-valid` (PLAN section 2) |
| D2 -> D1 | No hard dependency. S2 uses D2 to check the target before the scale-up; S1 runs it beside D1 |
| D3 -> Step 2 | No hard dependency on D1, but any claim-bearing GPU training in Step 2 needs D3's measured basis first |
| D2 vs D3 | Independent; either can run first |

## 7. Verification of this page

Every path, section and figure below was checked against the tree in this pass, not copied from
an earlier summary.

- **Head and tree.** `git rev-parse HEAD` = `94088ae`; the working tree was clean before this
  docs-only edit. No run named here exists.
- **Counts.** `6,667 x 3 = 20,001`; `192 x 3 x 3 = 1,728`; `21 x 36 = 756`, plus `36` replays =
  `792` work items; `3 x 623 = 1,869`; `3 x 329 = 987`; `326 x 3 = 978`.
- **Measured costs.** Corpus gate `49.31` s / `864` cases / `512,118,784` B peak, from
  `runs/corpus-gate-r11-job.json`; pixel ceiling `3.317` s / `36` work items / `266,182,656` B,
  from `runs/m3-occpix-ceiling-r1-r2-job.json` (the `2`-item profile `2.031` s), matching
  [M3_OCCUPANCY_PIXEL_CEILING.md](M3_OCCUPANCY_PIXEL_CEILING.md) Outcome; CPU/CUDA fits
  `623` / `329` s, from [COMPUTE.md](COMPUTE.md) section 3.
- **Control numbers.** Pixel ceiling `0.9780058651026393` F1 / `0.997598907703785` fold-mean AUC
  and shuffled `0.0029455081001472753` / `0.48853146197549563`, from
  `docs/evidence/m3-occupancy-pixel-ceiling-r1/scope.json`; EXP-001 per-seed means `2.672281` /
  `3.391933`, from [EXPERIMENT_CARDS.md](EXPERIMENT_CARDS.md) EXP-001's result.
- **Stale figure corrected in place.** DECISION_AUDIT section 2 said the generator "tops out at
  `12,285` cases per split"; `4,096` groups x `3` views is `12,288` (`12,285 = 4,095 x 3`, one
  group short). The audit now states `12,288`. The packet quotes the arithmetic, not the old
  figure.
- **Documentation contracts.** `python -m unittest tests.test_limits_policy
  tests.test_workflow_contract tests.test_plan_contract` is the docs-only check
  ([COMPUTE.md](COMPUTE.md) section 4); its result is recorded in the commit that adds this page,
  not in the page.

## 8. Owner response (2026-11-19)

The owner approved **D1**, **D2** and **D3** and directed that D2/D3 must not block corpus work.
This is a decision record, not a run record: the cards above stay pre-registered and no
EXP-016/EXP-017 receipt exists.

| # | Response | Effect now |
|---|---|---|
| **D1** | Yes | The small-baseline v4 path is admitted as an additive population and measuring stick. Its gate is `432` cases, `corpus-valid`, `0` defects, `98.0` s, `113,569,792` B peak; see [CORPUS_V4_DESIGN.md](CORPUS_V4_DESIGN.md) section 8. This is not the `20,000`-case EXP-015 scale-up, which remains deferred. The v3 corpus and pin are unchanged. |
| **D2** | Yes, approved | The read-only displacement curve is authorized but not run. `0.25` / `0.10` remain the bars; any re-pricing is a new owner decision. |
| **D3** | Yes, approved and moved forward | CUDA is the forward training-throughput device. EXP-017 is optional basis evidence: same-device comparisons stand until it lands, but no corpus gate or training-throughput job waits on it. |

**Sequence.** Corpus first, as directed: D2/D3 are not blockers for the v4 corpus or for measuring
new work against it. When either is run, its own card supplies the admission, control and receipt
rules; this response does not relax them.

## 9. Forward compute and generation decision (adopted, 2026-11-20)

This is the decision the v4 reports carry so the GPU/EXP item is no longer read as a pending
blocker. It changes no threshold, receipt, published number or model result.

- **Corpus generation is CPU-only and deterministic.** `render_v4` is a Pillow pipeline, the
  sampler consumes seeds and worlds, and no corpus case imports CUDA or checks for a GPU. The
  audit, visual gate and screenshot instrument therefore run wherever the CPU job runs; GPU
  availability cannot refuse, delay or reshape the corpus.
- **The corpus's experiment parameters are fixed with the baseline.** Seed `20261119`, `192`
  groups per split, views `0/1/2`, the three declared splits, four capture classes, the
  renderer-derived effect values, and the three sparse effect variants. The measured report
  `docs/corpus-v4-render-effects.md` prints them beside the per-dimension counts.
- **CUDA is the forward training-throughput device.** A later training run may use CUDA without
  waiting for a corpus decision. The existing comparison rule stands: a GPU result is compared
  with another GPU result at the same thread policy until EXP-017 supplies a measured offset;
  that is a claim-basis rule, not a gate on running the corpus or generating screenshots.
- **D2's pricing curve is also non-blocking.** The `0.25` / `0.10` bars remain the bars until a
  separate owner re-pricing; no corpus gate waits on EXP-016 either.
