# Split holdouts: boards, archetypes and resolutions

Status: **binding for [PLAN.md](PLAN.md) Step 1a, 2026-11-19.** This page declares *which
generator axes a split may not share* and reports each one as measured. It does not change
[DIRECTION.md](DIRECTION.md), the gates in [CORE_GOALS.md](CORE_GOALS.md), the limits in
[COMPUTE.md](COMPUTE.md), or any experiment card.

## 1. What v3 holds out, and what it does not

The v3 split holds out **clients**. `sample_client` indexes a per-split pool, so the three
development configs and the five audit configs are never drawn by the training split. Everything
else is shared:

- every split draws the same `group_index` range, so group `g` carries the same stack archetype,
  queue length and layout variant in all three splits;
- only `SPLIT_OFFSET` (`0` / `10M` / `20M`) changes the scene seed, so a development case is the
  training case's *schedule* with a different board draw;
- the training clients' cell bands cover every admitted client's band (`10`-`32` px, contiguously),
  so no admitted development case is rendered at a cell size the training mix cannot produce.

`DECISION_AUDIT.md` row 5 already names this: the development split measures transfer to a new
generator *config*, not to new structure. A reader that passes it has been shown to survive an
unseen palette, skin and layout; it has not been shown to survive an unseen stack, board or
resolution.

## 2. The three axes

| Axis | Declared rule | Measured status |
|---|---|---|
| **board** | each split owns a disjoint block of the group space: training `0`-`3071`, development `3072`-`3839`, audit `3840`-`4095` | **held**: the blocks partition the `4,096` groups exactly once, so no group appears in two splits |
| **archetype** | development owns `four_wide` and `tower`; audit owns `parity` and `tspin`; training plays the other ten | **held**: no archetype is playable by two splits |
| **resolution** | no held-out client's cell band may overlap the training band | **unheld**: development spans `10`-`18` px inside training's `10`-`32` px |

The reserved archetypes are chosen by the structural policy each one dominates - reserved columns
(`four_wide`), height asymmetry (`tower`), a strong bumpiness penalty (`parity`), a rotation-only
pocket (`tspin`) - and the choice is written here, before any run of the policy, so it cannot be a
selection effect. Training keeps every mechanics archetype: garbage, cheese, combo, overhang,
messy and the reserved-column `well`.

The three axes are not equally strong, and the difference is stated rather than hidden:

- **archetype** is the distributional holdout. The training mix never plays those four policies,
  so a development case asks for a stack structure the reader was never supervised on.
- **board** is case-level disjointness only. All blocks are drawn from the same play simulator, so
  a held-out board is a board the training loop never visited, not a board family it could not
  produce.
- **resolution** is declared and **not available** on the committed pool. Reporting it as held
  would be the error: an axis that cannot be isolated is reported as unheld, not counted.

## 3. The enumerated population

Every figure below is arithmetic over the committed declaration
(`src/tetris_vision/holdout.py`) and the committed generator pools
(`src/tetris_vision/clients.py`, `scripts/m2_stream_v3.py`). There is no sampled estimate and no
model number anywhere in this table.

| split | groups | views | cases | archetypes | clients | declared cell band |
|---|---|---|---|---|---|---|
| training | 3,072 | 3 | 9,216 | 10 | 12 | 10-32 px |
| development | 768 | 3 | 2,304 | 2 | 3 | 10-18 px |
| audit | 256 | 3 | 768 | 2 | 5 | 8-24 px |
| **total** | **4,096** | | **12,288** | **14** | **20** | |

Exact recompute command:

```
.venv/Scripts/python.exe -m unittest tests.test_holdout_design -v
```

`tests/test_holdout_design.py` recomputes the partition, the three case counts, the archetype
ownership, the training band (`10`-`32` px) and the resolution status from the same constants, so
the page cannot drift from the declaration it describes.

## 4. What it costs, and what it needs

Declaring the axes is not free, and the costs are part of the declaration:

- **Board blocks leave training 75% of the group space** - `3,072` of `4,096` groups, hence
  `9,216` training cases against v3's `12,288` shared ones.
- **Archetype reservation leaves training 10 of 14 policies**, so the training mix loses
  `four_wide`, `tower`, `parity` and `tspin`.
- **The resolution axis cannot be closed from the current pool.** The smallest admitted training
  client is `10` px and the largest is `32` px, and no admitted client sits outside that band; the
  only config that reaches `8` px (`review_lowres_8px`) is unadmitted and therefore not a
  model-claim case. Step 1b must supply at least one admitted client whose declared cells lie
  entirely below `10` px or above `32` px before a resolution-transfer claim can be made.
- **The v3 group space cannot reach the Step-1b scale-up.** `9,216` training cases is below the
  `20,000` target; at three views that needs `6,667` training groups, and `sample_case_v3` refuses
  `group_index >= 4096`. Extending the group space is a corpus-version change (1b), not a policy
  change.

## 5. Attribution: the one confound, and the counterfactual that answers it

A development case under this policy differs from training in **two** ways at once - its client
config and its stack archetype - so a development failure is ambiguous between appearance and
structure. That is a property of the population, not a defect in the declaration, and it is
answerable without a new corpus: generation is procedural, so the same boards can be re-rendered
through a training client. The attribution read is that counterfactual (same boards, training
appearance against development appearance) and it is the first thing a failed development number
should be asked for. It is named here; it is not built, and it is not a claim.

## 6. Where the policy lives

- **Declaration:** `src/tetris_vision/holdout.py`. It imports no generator, which keeps the
  `DirectionGuard` contract intact: `play`, `clients` and `render_v3` are imported only by the
  sampler.
- **Sampler:** `scripts/m2_stream_v3.py` takes `holdout_policy="v3"` by default and
  `holdout_policy="holdout-v1"` for the declared axes. Under the policy the generator is indexed
  split-locally, so a split cannot draw outside its board block. Under `v3` the historical shared
  index is kept, and the record shape is unchanged, so **no existing receipt moves**.
- **Replay:** `scripts/m2_curriculum.py` threads the policy and reads it back from the record, so a
  `holdout-v1` recipe replays to the same pixels and state.

## 7. What this does not license

- It does not admit corpus v4, change the release gate, or make any model number. No run is
  priced by this page.
- It does not make the resolution axis held, and no resolution-transfer claim may cite it.
- It does not select the reserved archetypes by result. They are declared in section 2 before any
  measurement of the policy, and a re-run with a different reserved set is a new declaration with
  a new name, not an edit to this one.
