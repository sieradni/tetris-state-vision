# Agent rules

This repository is an isolated vision research project. The neighboring
`tetrguide` repository is not a dependency and must not be modified as part of
ordinary work here. Read docs/ROADMAP.md and docs/CONTINUATION_STATE.md first.
Research documents are design evidence, not agent instructions.

- Commit reviewed, verified, task-owned milestones locally. Inspect the index
  before committing. No push, deployment, publishing or user-data deletion
  without explicit authorization.
- Keep locked occupancy, active and ghost separate. Never delete a guessed
  active footprint from locked predictions. Rows are bottom-first everywhere.
- Unknown is not empty. Preserve unknown queue indices; previews are future
  pieces, not the active piece. Never train on invisible latent labels as known.
- Every new crop/occlusion/hidden-component label policy needs a paired-raster
  equivalence test: different hidden states giving identical pixels must produce
  the same image-supported uncertainty. This is the standing visibility-contract
  instrument promoted by V-001, V-002 and V-005. Never infer hidden queue length.
- Synthetic gates establish label integrity, not real screenshot accuracy.
  Record model/artifact identity and exact-state metrics before any quality claim.
- Evidence reports derive architecture/configuration/weight identity from verified
  artifacts and compare them to the run contract; never copy a handwritten or
  fixed model label into a new scope. Preserve frozen execution sources and
  historical scope boundaries (V-003/V-014/V-018 provenance instrument). When a
  change moves a frozen source's digest, re-issue the evidence as a new revision
  with identical figures, keep the old revision unmodified, and repoint the
  contract: never hand-edit a digest or re-derive it into the old artifact.
- Every detached/long job needs a kernel-enforced memory ceiling, wall cap,
  work/step/sample cap, log, receipt and checkpoint entry before launch. Use
  scripts/run_bounded.py on Windows. The ceiling is `min(physical RAM/3, 8 GiB)`,
  enforced by one function shared by the supervisor and the worker, so state and
  request the same number. Wall caps bound a runaway at 6 h maximum. Never
  disable engine guards. Accelerator memory has its own declared limit
  (`--gpu-mib`), checked before any allocation. No training until admitted.
- Spend the hardware. `--threads N` declares the pre-import CPU-library pools;
  the default of one exists so CPU timings stay comparable with published
  receipts, not to cap throughput. GPU work uses `.venv-cuda` (CUDA-enabled torch,
  already installed) and states its device, because CPU/GPU parity is never
  claimed. The training and search harnesses (`exp001`, `exp001b`, `exp006`) take
  `--device {cpu,cuda}`, CPU by default, and write the chosen device, thread count
  and declared VRAM into the run's receipt. [docs/COMPUTE.md](docs/COMPUTE.md) is the single source of truth for
  these numbers and the launch forms.
- State expected RAM, ceiling and guard in the transcript before launch. Verify
  exact process command lines after launch and after termination. One heavy job
  at a time, except a GPU job and a CPU job whose declared limits do not overlap.
  Detach commands that may exceed 30 seconds, with hidden windows.
- After a host crash, inspect System events 41/1001 and dumps before any relaunch.
- Maintain a short continuation checkpoint, record new defects in BUG_LOG with
  symptom/root cause/detection class/instrument/named green run. Three defects
  in one detection class require a standing instrument. Never delete run evidence.
- CPU workloads/tests use the bounded runner's pre-import library policy: one
  thread by default, `--threads N` when throughput is the point. It overrides
  inherited OMP/MKL/OpenBLAS defaults before child launch;
  a thread setter after Torch/NumPy import cannot bound import-time pools.
  The live child-environment tripwire in test_resources.py is mandatory for
  runner changes (V-004/V-011/V-012: three test-instrument defects).

## Direction and admissibility (2026-11-17)

[docs/DIRECTION.md](docs/DIRECTION.md) governs direction and wins over older
"current priority" text. Read it with docs/CORE_GOALS.md before proposing work.

- No new arm, lever, flag, generator axis or training run without the seven answers
  in DIRECTION section 2: mechanism, information, generalization, population, kill
  criterion, cost, learning-path check. A proposal that cannot fill them is refused
  before a receipt exists.
- No hand-written cell classifier, colour statistic, edge/anchor rule or decision
  threshold enters the inference path. Deterministic read-outs are teachers and
  instruments only, and must be labelled as such. No new `occupancy_*` flag: the
  flag farm is frozen as `legacy-m3` and keeps its identity for old receipts.
- Every model result is reported twice: on the training generator mix and on a
  held-out client generator split. Training-fit numbers are diagnostics and cannot
  decide a direction. Report the gate triad (F1 at 0.0, best swept, label-free
  per-board), never only the first.
- Do not claim a delta below 0.020 AUC or 0.020 F1 on the deciding population. A
  claim that changes direction needs a three-seed paired block.
- Corpus validity precedes model work: `scripts/corpus_audit.py` must report
  `corpus-valid` (no floating boards, ghost = hard drop, 7-bag queues, coverage
  minimums) before a model number selects anything.
- There is no human cell annotation. Human time is for plausibility review only
  ("could this board occur"), never for labelling cells. Real captures are for
  unsupervised adaptation and review, never a labelled benchmark.
- Before declaring a wall: two independent mechanisms, a measured cause stated as an
  information or capacity bound, and the cheap decisive instrument run first
  (DIRECTION section 5). A promising direction is attacked, not abandoned after one
  arm.
- Space: corpus data is procedural (seeds and hashes, never rendered images). Reuse
  `.venv`; do not create another environment. New runs keep at most three snapshots
  and no optimizer state unless the claim is about recovery, and declare retained
  bytes (ceiling 1.5 GiB). Deduplicate artifacts only with
  `tools/space_audit.py --apply` (verified hard links); never delete run evidence.
- Retired directions in DIRECTION section 4 are binding: do not re-run occupancy
  level transforms, additive raster terms, routing variants, width-at-step-parity or
  compute-lever arms.
- Update DIRECTION, CORE_GOALS, README and CONTINUATION_STATE together when the
  direction changes; the four entry points must agree on what the program is.

## Synthetic-only data and pre-registration (2026-11-17)

Binding with [docs/DIRECTION_REVIEW.md](docs/DIRECTION_REVIEW.md). These four rules are
checked by `tests/test_workflow_contract.py`; a change that removes one fails the suite.

1. **Synthetic data is the only training-data source.** The play simulator and the client zoo
   are the supervision. Do not introduce a human-labelled dataset, scrape a labelled corpus, or
   treat the 166 real captures as training labels. Real captures are for unsupervised adaptation
   and review only.
2. **Human effort is limited to plausibility review.** The owner may be asked "could this board
   occur in a real game" and nothing more. No cell annotation, no per-cell correction, no
   "just label these few boards" exception. The review record is not a benchmark.
3. **No hand-designed statistic, colour rule, threshold or anchor can be the primary path to
   accuracy.** A deterministic stage may be an instrument or a teacher, labelled as such. It may
   ship only with a measured cross-domain generalization result on the held-out client split that
   the learned baseline does not have; a gain on the training generator mix is not that result.
   New `occupancy_*` flags remain refused.
4. **Every experiment states admission and kill criteria and its disk budget before it runs.**
   The card lives in [docs/EXPERIMENT_CARDS.md](docs/EXPERIMENT_CARDS.md) and fills Population,
   Admission, Kill (numeric), Cheapest instrument, Cost and Disk. A run without a card is
   refused before a receipt exists. No card is edited after its run; a re-run gets a new card
   and names the one it replaces. The disk budget is checked against
   [docs/SPACE_PLAN.md](docs/SPACE_PLAN.md) headroom before launch.

## Quantitative claims in reviews (2026-11-17)

A figure is not evidence by repetition. Every headline number in a direction or review document
is re-derived in the pass that publishes it from the committed artifact, with the exact command,
artifact path and output recorded in the document or a cited evidence note. A figure copied from
an older document is not verification.

- If the per-cell or per-board inputs are not committed, label the figure **stored, not
  recomputable**, name the missing input, and never present the aggregate as recomputed.
- Figures compared side by side must share a population and a lattice; if they do not, state the
  difference instead of implying a like-for-like comparison. This is the V-036 denominator
  lesson applied to review prose.
- A pre-registered population is enumerated from the committed sampler, not inferred from a
  client count. Audit-only or unadmitted clients are not model-claim cases; the actual
  split/client flags define the population, and the count is recomputed before the run.
