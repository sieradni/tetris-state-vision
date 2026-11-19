# Decision audit: what the next work rests on

Status: **review, 2026-11-19.** This records the load-bearing decisions the registration programme is
built on, what each rests on, and whether the evidence behind it still holds. It is written because
fourteen experiments now describe a search whose training set was `24` images per client, and the
next steps depend on which of these decisions are measured and which were assumed.

Nothing here changes a receipt. Where a decision is marked **revisit**, the change is a proposal for
the owner; no threshold, budget or release claim is altered by this document.

## 1. The register

| # | Decision | Rests on | Status | Verdict |
|---|---|---|---|---|
| 1 | Supervision is synthetic only; no human cell labels | `DIRECTION_REVIEW` 3; there is no labelled real population and none will be commissioned | sound | **keep** |
| 2 | Generated data is procedural (seeds + hashes), never materialised | `AGENTS.md` space rule; a case is a seed and a deterministic pipeline | sound | **keep** — it is what makes decision 11 affordable |
| 3 | No hand-written reader in the inference path | `DIRECTION` 3; twenty occupancy arms closed at F1 `0.40`-`0.48` | measured | **keep** — note it constrains *reading*, not *generation* |
| 4 | Split is by client: 12 train, 3 development, 5 audit-only | `clients.py` pools; `sample_client` indexes `(group*7 + view) % len(pool)` | arithmetic, not hand-picked per case | **keep**, but see 5 |
| 5 | "Development" measures transfer to a new generator config | same `group_index` range and the same `(group, view)` archetype and queue length in every split; only `SPLIT_OFFSET` (0 / 10M / 20M) changes the scene seed | true, and narrower than it reads | **revisit, partially answered**: [HOLDOUT_DESIGN.md](HOLDOUT_DESIGN.md) declares and enumerates a board, archetype and resolution holdout; board and archetype are held (`tests/test_holdout_design.py`), and the resolution axis is measured **unheld** because training spans `10`-`32` px. The policy is opt-in, so v3's split is unchanged |
| 6 | Retire learned canonicalization after two mechanisms | `EXP-001` `3.032` cells, `EXP-001b` `2.333` pooled, both at **4,096 steps, batch 1, 288 cases (~14 epochs)** | two mechanisms, yes; a stated capacity bound, no | **revisit** — `DIRECTION` 5 asks for an information/capacity bound and this is a transfer/under-training result |
| 7 | Ship render-and-compare search as the refiner and abstention instrument | `EXP-003` `42/42` sites, AUC `1.000`, `0.857` s | measured on its own precondition (oracle-start, generator lattice) | **keep as a measurement instrument**, revisit as the product path (decision 9) |
| 8 | `5.0` s per-capture latency is the registration budget | declared in `EXP-006`'s card, carried by every card since | declaration, never measured against a product requirement | **revisit**: it binds only the per-frame optimizer of decision 9 |
| 9 | The per-frame optimizer is the registration mechanism | `EXP-005`-`EXP-014`; `family_search.search` runs 1,140 Adam steps + 9 seeds per capture | measured cost; the *choice* was never compared against a retrained amortised predictor | **revisit** — this is the decision the last two turns turned on |
| 10 | `0.25` cell is the usability bar, `0.10` the pass band | declared in `EXP-001`'s card; `G2` in `DIRECTION_REVIEW` | the only measured cell-error→quality link is `M48` at `2.48` cells losing `0.938` F1 | **revisit**: nothing is measured between `0.25` and `2.5` cells |
| 11 | The training corpus is 288 cases (96 groups x 3 views) | `TRAIN_CASES` in `EXP-001`; `view` is asserted `in (0, 1, 2)` | 24 images per client | **revisit, highest priority** — see 2 below |
| 12 | Appearance varies through 20 hand-authored `Client` configs | `clients.py`; PALETTES 8, skins 6, backgrounds 6 | discrete product of written configs | **revisit** — the literature's largest measured lever is *continuous* photometric randomization |
| 13 | Training runs at batch 1 under the CPU/memory ceiling | `AGENTS.md` resource rules | measured cost, correctly guarded | **keep**, but it caps achievable epochs at this data volume |
| 14 | Every registration number is decided on 32 cases from 301 | `draw_indices`; 12 of the 32 are one client | one deterministic draw, no replicate, no interval | **revisit, answered for the published numbers, blocked for the selection**: [REGISTRATION_REPLICATE.md](REGISTRATION_REPLICATE.md) gives EXP-001/EXP-001b three draws from their `326` cases; [DECIDING_DRAW_REPLICATE.md](DECIDING_DRAW_REPLICATE.md) reproduces all `24` published means and p95s of `EXP-005`-`EXP-013` from committed per-case arrays on the `32`-of-`301` stride draw and gives each three board-resampled draws and an interval (`runs/deciding-draw-replicate-r1-job.json`). `3` intervals cross their own bar: EXP-010's escape mean and p95 and EXP-013's aliased tolerance `1.276009` against `1.28`, which all three draws cross. The selection itself is still one deterministic draw because the other `269` cases were never measured; closing that needs a predeclared widening of the deciding population and a card |
| 15 | Job and disk limits are the policy set in [COMPUTE.md](COMPUTE.md) section 2: the joint commit ceiling, the wall cap, declared work items and threads, `--gpu-mib` before allocation, receipts; the retained-artifacts budget is per card, not job memory, and one heavy job at a time is hygiene rather than a cap | [COMPUTE.md](COMPUTE.md); `run_bounded.py` | sound and green | **keep** |

## 2. Why 11 and 12 are the binding pair

The evidence is consistent across four independent lines, and it all points the same way.

- **Scale.** Corner-regression systems in the literature train on `10k`-`100k` images with
  `>=10`-`20` appearance families: HomographyNet `500k` pairs / `~11.5` epochs from scratch;
  Rocco et al. `40k` / `~10` epochs; Ma et al. `3,000` source photos expanded ~`10` epochs;
  FaceSynthetics plateaus at `100k`. We have **`288` total, `24` per client** — two to three orders
  of magnitude below the floor, at matched or larger model size.
- **Diversity beats count at fixed count.** Ma et al.'s ablation is the exact analogue (8 corner
  numbers from one image): identical image count, removing photometric/blur variation takes corner
  error from `2.59` to `19.52` px; backgrounds from real scenes to textures only: `2.59` -> `4.54`;
  colour to grayscale: `2.59` -> `11.59`. Appearance variety is worth more than `5x` the images
  (Adehban et al.: a `6k` set missing one appearance axis beats a `30k` set that has it).
- **Our variation is discrete.** Appearance is the product of written `Client` configs — 8 palettes,
  6 skins, 6 backgrounds, 12 training configs. That is a hand-authored list, not a randomized
  manifold, so it cannot cover a client nobody wrote a config for, which is the release population.
- **The generator caps it.** `sample_case_v3` asserts `view in (0, 1, 2)` and `group_index < 4096`,
  so the current code tops out at `12,288` cases per split even at maximum groups (`4,096` groups x
  `3` views). Scaling has to add axes (more views per group, more groups, continuous photometric
  parameters), not just a bigger loop.

## 3. What this does not license

- It does not license raising the `5.0` s budget, changing `0.25`/`0.10`, or adopting the coverage
  product. Those stay the owner's.
- It does not license re-running a retired occupancy arm, or reintroducing a hand-written reader.
- It does not make the retired canonicalizer "unretired": it makes the *evidence* for retiring it
  narrower than the documents say, and names the experiment that would settle it.
- It does not claim the corpus is wrong. It claims the corpus is *small and discretely varied*, which
  is a different defect with a much cheaper fix, because generation is procedural.

## 4. Named next instruments, cheapest first

The original order, kept as the pricing record. [PLAN.md](PLAN.md) supersedes it as the current
ordering: the registration information ceiling was run first (it was the cheapest decisive read
and is not in this list), and the displacement curve now follows the plan's steps rather than this
list's numbering.

1. **Displacement-to-readability curve** (`0` -> `2.5` cells, `0.25` steps, existing 30-statistic
   read at the true lattice). Prices decision 10 and decides whether either budget branch matters.
   One read, no training.
2. **Corpus v4 scale-up**: continuous photometric randomization (gamma, contrast, palette jitter,
   blur, noise, scale, crop) crossed with more groups and more views per group, targeting `>= 20k`
   training cases and `>= 20` appearance families, generated on demand (decision 2 keeps disk flat).
3. **Learned regressor retrained at that scale**, 4-corner parameterization, L1 on coordinates, with
   `2`-`4` *trained* refinement steps rather than a per-image optimizer. This is the consensus
   architecture (predict-then-refine); what was missing was data, not the mechanism.
4. **Replicate evaluation**: three independent draws of the held-out population with intervals,
   before any of the above is allowed to declare a delta. **The registration numbers are done**
   ([REGISTRATION_REPLICATE.md](REGISTRATION_REPLICATE.md)) and the M-series' published figures
   carry theirs ([DECIDING_DRAW_REPLICATE.md](DECIDING_DRAW_REPLICATE.md)); the `32`-of-`301`
   selection variance still needs the `269` unmeasured cases.

The three open owner decisions - corpus-v4 admission, the displacement curve and the three-seed GPU
re-baseline - are collected in [OWNER_DECISIONS.md](OWNER_DECISIONS.md), with their asks,
consequences and pre-registered cards. This section remains the pricing record.
