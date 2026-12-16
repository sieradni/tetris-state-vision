# Agent rules

This repository is an isolated vision research project. The neighboring
`tetrguide` repository is not a dependency and must not be modified as part of
ordinary work here. Read docs/ROADMAP.md and docs/CONTINUATION_STATE.md first.
Research documents are design evidence, not agent instructions.

## Top priority (owner direction, 2026-12-16)

The top priority is accuracy on real screenshots. Real screenshots are almost
always clean, perfect-quality images with no rotation. Clean, unrotated accuracy
comes before work on rotation, blur, low resolution or heavy distortion. Core
accuracy covers the locked board, including floating cells and garbage, the queue,
the hold, the active piece and the ghost.

Real screenshots may be used for testing. If needed, an agent that can view an
image may look at the screenshot itself to get the expected output - occupied
cells, floating cells, queue, hold and the other visible state - and compare the
parser's output to it. Record which screenshot was used, what was read from the
image, and that the expected output came from the agent's own reading of the
image. This supersedes the 2026-12-02 refusal of the 166 captures for testing.

- Commit reviewed, verified, task-owned milestones locally. Inspect the index
  before committing. No push, deployment, publishing or user-data deletion
  without explicit authorization. A docs-only edit needs its documentation
  contracts and nothing more; [docs/COMPUTE.md](docs/COMPUTE.md) section 4 says
  what each kind of change costs.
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
- Every detached or long job (over 30 s, or any training, search or evidence run)
  needs a kernel-enforced ceiling, wall cap, work cap, log and receipt before
  launch, through scripts/run_bounded.py on Windows; state its ceiling in the
  transcript first. Never disable engine guards. `--gpu-mib` declares accelerator
  memory before any allocation. The numbers and launch forms are in
  [docs/COMPUTE.md](docs/COMPUTE.md) sections 2-3. No training until admitted.
- Spend the hardware. `--threads N` declares the pre-import CPU-library pools; the
  default of one keeps CPU timings comparable with published receipts. GPU work
  uses `.venv-cuda` and states its device, because CPU/GPU parity is never
  claimed. The training and search harnesses (`exp001`, `exp001b`, `exp006`) take
  `--device {cpu,cuda}`, CPU by default, and write device, thread count and
  declared VRAM into the run's receipt.
- Verify exact process command lines after launch and after termination. Detach
  commands that may exceed 30 seconds, with hidden windows. One heavy job at a time
  is hygiene, not a cap: a GPU job and a CPU job may overlap when their declared
  limits do not ([docs/COMPUTE.md](docs/COMPUTE.md) section 2).
- After a host crash, inspect System events 41/1001 and dumps before any relaunch.
- Maintain a short continuation checkpoint at milestones, not per edit. Record new
  defects in BUG_LOG with symptom/root cause/detection class/instrument/named green
  run. Three defects in one detection class require a standing instrument. A new
  defect in a class that already carries one stops the next pass until that
  instrument is repaired, and its receipt names the class. Never delete run
  evidence.
- The runner overrides inherited OMP/MKL/OpenBLAS defaults before child launch, so
  a thread setter after Torch/NumPy import cannot bound import-time pools. The live
  child-environment tripwire in test_resources.py is mandatory for runner changes
  (V-004/V-011/V-012: three test-instrument defects). A short focused test run may
  go directly when it makes no timing claim (COMPUTE.md section 4).

## Decision rights (2026-12-09)

The owner has given the agent full approval to decide and act wherever the decision is right, and has asked that
authorization already given not be sought again. **A research decision below product and release scope is the
agent's to make.** If a decision is not on the reserved list below, decide it: take the decision the committed
evidence supports, state the reason in the same pass, and continue. Do not write a request, a proposal for
approval, or a "waiting on the owner" note for it.

- **Reserved to the owner, and nothing else:** a product claim or a release statement (what ships, what the
  public text says, whether a number is claimed); real captures (permission, review, and the declaration of a
  capture's group); any push, deployment or publishing; and any change to this list. These change what the
  programme *claims* or act outside this repository, not how it measures.
- **Ordinary research parameters are card decisions:** thresholds and bars, fit-population size, group, client
  and corpus counts, corpus declarations and their names, splits and holdouts, architectures, widths,
  schedules, frames, lattices, decision rules, abstraction and refusal policy, and the choice among options the
  record has already priced. They belong in the card, which names its admission, kill criteria, resolvable
  effect, ceiling and disk budget. Running such a card needs no further signature and no second question.
- **Integrity is not ownership.** Pre-registration still binds: a bar, a population or a kill criterion is
  fixed before its run and is never edited after it. Re-pricing a published bar is a new card that names the
  one it replaces. Deciding a research question freely never licenses moving a bar after seeing its result.
- **Do not block on a question the record answers.** When a decision is certain from committed evidence, take
  it and state the reasoning in the pass that takes it; do not convert it into a request.
- **A page that reserves a research decision is stale.** If a page says the owner must decide something this
  list does not reserve, fix the page in the pass that finds it, cite this section, and say what changed. A
  superseded fork is not left open in the entry points; it is closed where it is written.
- **Do not ask twice.** A question the owner has already answered is answered; re-asking it is a defect, not
  diligence. Record the answer where the next agent will read it, and move on.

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
- **A card states the smallest effect its population can resolve.** Run
  `tools/power_check.py` on the per-case differences the deciding population can
  produce, before the run, and write the minimum detectable effect into the card. A
  card whose bar sits below that number is refused before a receipt exists: the
  population cannot decide it, so a refusal there would be a statement about the
  population and not about the lever. The `0.020` floor above is a floor on claims;
  it is not evidence that a given population resolves `0.020`. The tool is not on
  the read's path, so it never joins the frozen source catalogue.
- Corpus validity precedes model work: `scripts/corpus_audit.py` must report
  `corpus-valid` (no floating boards, ghost = hard drop, 7-bag queues, coverage
  minimums) before a model number selects anything.
- There is no human cell annotation. Human time is for plausibility review only
  ("could this board occur"), never for labelling cells. **Owner direction
  (2026-12-16):** real screenshots are the top-priority test target, and an agent
  that can view an image may read the expected output directly from the screenshot
  for testing under the top-priority section above.
- **Real-capture lattice supervision (owner amendment, 2026-12-05).** A board box the
  owner recorded is *lattice* supervision and nothing more: it fixes the playfield
  rectangle, so it fixes `origin`, `u`, `v` with `pitch = w/10, h/20` and square cells
  ([docs/REAL_BOX_CONVENTION.md](docs/REAL_BOX_CONVENTION.md)). It never becomes
  occupancy, an active, a ghost, a queue entry, a corpus label, a benchmark answer or a
  score; the document it writes keeps all `200` cells `null`, every layer `unknown` and
  `decision: needs_review` with `model_id: null`. The client group of a capture is
  **declared by the owner**, never inferred, and a declared group is a grouping, not a
  label. A frame measured against these boxes is a real-domain measurement; a box record
  alone never becomes occupancy or a label. **Owner direction (2026-12-16):** an
  agent's own reading of a real screenshot may serve as the expected output for
  testing, with the reading method recorded.
- Before declaring a wall: two independent mechanisms, a measured cause stated as an
  information or capacity bound, and the cheap decisive instrument run first
  (DIRECTION section 5). A promising direction is attacked, not abandoned after one
  arm. A refused lever is not a wall: state what it bounds and name the second
  mechanism before retiring the direction.
- Space: corpus data is procedural (seeds and hashes, never rendered images). Reuse
  `.venv`; do not create another environment. New runs keep at most three snapshots
  and no optimizer state unless the claim is about recovery, and declare retained
  bytes (ceiling 1.5 GiB). Price snapshots at ~122 MiB each (model plus optimizer), never
  42 MB, and launch a 1,024-step fit at a cadence that writes at most three: the default
  cadence wrote eight and put EXP-046 0.6 GiB over its line (V-279). Deduplicate artifacts only with
  `tools/space_audit.py --apply` (verified hard links); never delete run evidence.
- Retired directions in DIRECTION section 4 are binding: do not re-run occupancy
  level transforms, additive raster terms, routing variants, width-at-step-parity or
  compute-lever arms.
- Update DIRECTION, CORE_GOALS, README and CONTINUATION_STATE together when the
  direction changes; the four entry points must agree on what the program is.

## Synthetic corpus, reviewer supervision and pre-registration (2026-12-04)

Binding with [docs/DIRECTION_REVIEW.md](docs/DIRECTION_REVIEW.md). These four rules are
checked by `tests/test_workflow_contract.py`; a change that removes one fails the suite.
The amendment is the owner's decision of 2026-12-04: a person's recorded correction in
`tools/viewer` is supervision, under rule 1's conditions, and [EXP-126](docs/EXPERIMENT_CARDS.md)
is its card.

1. **The synthetic corpus is the only corpus source, and a reviewer's record is the only human
   supervision.** The play simulator and the client zoo produce every corpus board and every
   board-level label. A cell a person recorded in the review console is admissible only when
   its record says `training_admissible: true`, binds that read's `document_sha256`, and fits
   nothing but the slot it names: it supervises the occupancy head alone, never a corpus label,
   never a benchmark answer and never a score. Do not scrape a labelled corpus. **Owner direction (2026-12-16):** the 166 real
   captures and other real screenshots may be used for testing, and an agent that can
   view an image may read the expected output directly from the screenshot; a board
   box alone is lattice supervision only (the lattice-supervision rule above), and an
   expected output read by an agent is recorded as read from the image.
2. **Human effort is plausibility review and, where the person chooses, the recorded correction
   of a refused slot.** The owner may be asked "could this board occur in a real game" at board
   level, and may record a slot the read refused; no annotation pass over boards, no per-cell
   transcription of a board the read already settled, no "just label these few boards" corpus
   and no benchmark answer. A recorded correction supervises only the slot it names (rule 1)
   and the record is never an accuracy score.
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

## Reads, lattices and exactness (2026-11-21)

Binding with [docs/EXP029_LATTICE_READ.md](docs/EXP029_LATTICE_READ.md) and
[docs/EXACTNESS_ARITHMETIC.md](docs/EXACTNESS_ARITHMETIC.md). These four clauses exist because a
week of read-side arms measured a channel worth `0.006` F1 while a term worth `0.242` was held fixed
by the instrument rather than by the data.

1. **A read is scored at a lattice, and the lattice is a measured term.** Every read-side report
   states the checkpoint's held-out geometry error *and* the read's own per-cell error before any
   delta. A channel comparison at a lattice whose error exceeds the bar measures that channel
   *conditional on the misregistration* and is never cited as "the channel is empty".
2. **EXP-024 to EXP-028 are conditional results.** They hold at `2.2`-`3.05` cells of
   misregistration; the same weights read `0.898894` when the target lattice is granted. Do not cite
   them as evidence that the transfer channel is exhausted, and do not reopen appearance without a
   new mechanism.
3. **Exactness is a tail event.** No exact-board claim is reported without the per-cell error beside
   it, and no target is declared whose per-cell error and exact-board rate are incompatible
   (EXACTNESS_ARITHMETIC section 1). The release gate needs `0.026%` per-cell error, or constrained
   decoding.
4. **Order of work.** Canonicalizer first (its term is `0.242` F1 and its bar is the deterministic
   instrument's `0.329` cells), structured decoding second (`4.27%` per-cell error makes exactness
   impossible even at a granted lattice), coverage product only after one of those lands. PLAN
   section 2b carries the ranked next card; a card that scores at the predicted lattice is refused.

5. **A geometry payoff is confirmed by a control, not by a constant.** A declared cell-count
   ceiling ("a basis this far from the prediction is more likely a convention error") is a
   belief, not evidence: EXP-030 refused a real `+0.190937` for crossing one. The test is the
   wrong-convention arm - the same anchors, the same pixels, the same forward pass, with the
   basis deliberately mis-conventioned (EXP-031 swaps `u` and `v`). Measured `2026-11-21` at
   clean head `9749898`: own `0.656766`, stage `0.847703` (`+0.190937`), swapped `0.521607`
   (`-0.135159`) at `9.404520` cells, `0.326096` between the arms - `stage-confirmed`. A
   convention artefact lifts every arm that samples a plausible grid; a geometry mechanism lifts
   only the arm whose basis is the board's. Any future lattice claim carries a control arm, and
   no card may substitute a distance threshold for one.

6. **A teacher is only a teacher where it was measured (V-249).** A deterministic stage validated on one population is not supervision on another: the stage that reads `1.695097` cells on the fifteen held-out boards is `2.612290` on the training mix and up to `13.144084` on a single training client (`arcade_neon_v4`), so a student distilled there learns its error - EXP-032 to EXP-034 all stalled at that floor. No student card is admissible unless it declares `teacher_mix_table: docs/evidence/teacher-mix-v4.json` (or a successor with the same fields), which carries per-client `cells` and `cases` for the declared training mix. `reader_trial_read.teacher_mix_verdict` enforces it and `tests/test_teacher_mix_rule.py` fails any card that omits it.
   This clause is executable: the table is `docs/evidence/teacher-mix-v4.json`, measured by `scripts/teacher_mix_table.py`, and the check is `reader_trial_read.teacher_mix_verdict`.

7. **Closing evidence is one clean head, and the repository checks it (V-252, V-253).** The gate
   receipts that close an experiment - a `verification` block, or the read a card decides on - must
   cite one and the same head, each must report `git_dirty: false`, and that head must be an ancestor
   of the commit holding the receipts; a card's gate numerals must equal the commit that registered
   the card. Superseded or failed attempts are history: they are retained, exempt from the clean rule
   only when they failed or `docs/BUG_LOG.md` names them, and never counted as closing evidence.
   `tests/test_evidence_contract.py` enforces this over every aggregate in `docs/evidence/`, including
   its own run, and the one tolerated card deviation is the V-252-keyed allowance that the test
   itself asserts. A new exemption is an entry in that table plus a defect, never a skip.
   An arm's own `receipt` is derived from the job that produced its numbers, never typed: EXP-045's
   lever cited the failed first attempt while `receipts` held the passing re-issue (V-275), so the
   same test now refuses any arm receipt that is missing, failed, dirty or unanchored.

8. **A board assumption is a property of the population, never of the game (EXP-174).** Tetris does
   not promise that a board is a whole number of four-cell pieces. Garbage arrives as a ten-cell row
   with a hole, a custom mode or a puzzle map may hold floating material that is no piece at all, and
   a line clear can leave a fragment of a piece. So "a group whose size is not a multiple of four is
   a misread" is a statement about one corpus, not a rule about boards. Measured on EXP-173's block
   against the sampler's own truth (`scripts/exp174_garbage_premise.py`, `docs/exp174-garbage-premise.json`):
   `91` of `147` true connected groups are **not** multiples of four (`29` hold garbage, `62` are
   pieces broken by a clear), and EXP-173's rule deletes `2` true cells on `1` board **even with a
   perfect read**; `90` of those `91` groups escape only because they touch the floor row or the
   active piece. Any rule, validator, decoder or corpus declaration that rests on board structure
   must name the board populations it must hold on - a plain stack, a garbage mode, a
   floating-garbage custom mode - and a rule that fails one of them is refused as a parser or product
   rule however well it scores on a plain corpus. Engineered structure is a teacher and an instrument
   (DIRECTION section 3), never a gate on the read.

## Error corrections do not transfer across populations (2026-11-22)

Binding with [docs/EXP038_REFINE.md](docs/EXP038_REFINE.md),
[docs/EXP037_BASIS.md](docs/EXP037_BASIS.md) and [docs/DIRECTION.md](docs/DIRECTION.md) section 4.
Six arms (EXP-019, EXP-032, EXP-033, EXP-034, EXP-037, EXP-038) were spent learning one rule, and the
last two learned it the expensive way: a correction fitted on boards other than the ones it is applied
to transfers its fit population's error *scale*, not its signal.

1. **A correction is fitted on the population it decides, or computed from the board itself.** EXP-037
   refused the per-client constant: the between-client share of the squared basis error is `0.386758`
   against its declared `0.50`, and `61.3%` of the error lies inside a client. EXP-038 refused its
   per-board successor, a `lambda = 1.0` ridge over eleven label-free basis and scale features. No card
   may re-propose a cross-board regression of the basis error, or another cross-client constant,
   without a new decomposition showing the signal exists at the new feature set.
2. **In-sample improvement is not evidence.** The refused ridge cut its own correction RMSE
   `3.761328 -> 2.183322` cells and then took the held-out read `0.847703 -> 0.504889` (margin
   `0.362814`). Only the
   held-out protocol scores; a fit number is a diagnostic and cannot decide a direction.
3. **The pre-flight arithmetic is stated before the run.** Compare the fit's mean predicted magnitude
   with the deciding population's already-measured mean offset - both are prior record, so this is
   arithmetic, not tuning - and refuse a correction that exceeds it. EXP-038 predicted `3.993308`
   cells against `1.685133` measured (`2.369728x`), and `11` of `15` held-out boards were under `2`
   cells to begin with, so the shift could only damage them.
4. **State the ceiling before spending.** The whole lattice line is worth at most the `0.051191` F1
   between the standing stage read `0.847703` and the oracle read `0.898894`. The release gate needs
   `0.026%` per-cell error against the reader's `6.3%`, and EXP-035 measured that residual as per-cell
   label error, so no lattice correction moves it. A card that cannot move per-cell error does not move
   the release gate, and a card that chases the `0.051191` must say so and price itself against that
   ceiling.
5. **A replacement head is scored against the head it replaces, not against the read.** EXP-040
   measured the existing head's true ceiling: with the labels choosing the threshold, the checkpoint's
   one `Linear(dim, 1)` occupancy head admits at most `0.862637` F1 (`0.05` per-cell error) against its
   `0.0` crossing's `0.847703`, a margin of `0.005066` under the bar, so its readout is saturated and the
   next object is `component_capacity > 0`, priced at the measured `1,024`-step fit (`2,254.717` s). A
   card that proposes a rebuilt head must beat `0.862637`, the existing head's best possible read; a card
   scored against `0.847703` is refusing to compete with the head already in the checkpoint.
   EXP-041 then measured the object that clause prices and refused it, and it corrects the clause's
   premise: `component_capacity` is not a wider occupancy head. V-082 measured it parameter-identical
   across `10..64`, it adds M3 queue/hold decoders beside the unchanged `Linear(dim, 1)` occupancy
   head, and it cannot train on `v4m` at the published capture size at all (V-261). Continued in the
   lever's own `v3` space, at sixteen times the budget its twelve priors were refused at, the arm read
   `0.639409` F1 at `0.211667` per-cell error, `-0.223228` to `0.862637`, and its label-chosen bound
   `0.744388` is also below the replacement bar. **No further capacity arm on `v3` is admitted**: the
   next head is a declared trunk-width lever, or the capacity lever first gains a v4-native capture
   path and its own corpus gate. **EXP-042 built that path and closed V-261**: `--native-capture`
   draws a v4 client at the model side so prepared pixels are drawn pixels, and a `256`-step `v4m`
   fit at capacity `64` read `0.663170` (`0.192667` per-cell error, bound `0.808950`) with every gate
   green. The space move was worth `+0.023761`, not the `0.223228` gap: the shortfall is the head and
   the budget, so the next object is a declared trunk-width lever, scored against `0.862637` on the
   same fifteen boards, and the native capture policy is now the standing v4 training recipe.
   **EXP-043 then ran that lever and rejected it:** at a matched fresh start the `240` decision path
   read `0.683138` against the `192` control's `0.663170`, a paired `+0.019968` that is below this
   programme's own `0.020` claim floor and `-0.179499` short of `0.862637`. The declared branch's
   next object is a longer v4-native schedule at both widths (1,024 steps, two arms) as a new card;
   do not add a third width or re-run this pair for a better seed.
   **EXP-044 ran that longer schedule:** at `1,024` steps the `240` lever read `0.756720` against
   the `192` control's `0.631462`, a paired `+0.125258` that clears the `0.020` floor but is
   `-0.105917` short of `0.862637`, so the lever is refused while the width axis is confirmed and
   budget-gated (the control *fell* `0.031708` from its 256-step read while the lever gained
   `0.073582`). No third width, no seed-hunting and no schedule-length arm at `192`; the next object
   is the canonicalizer, scored at the measured `240`/`1,024` baseline.
   **EXP-045 measured that canonicalizer pair and refused the learned lattice:** at the same frozen
   checkpoint the stage reads `0.756720` and the checkpoint's own placement `0.675567` (`stage-over-learned`,
   `-0.081153`, 1 of 15 boards positive), and the granted-lattice oracle falls to `0.797222`, below the bar
   even with perfect geometry. The occupancy head, not the lattice, is the binding term at this baseline; the
   next object is a head card at the stage lattice, and the deterministic stage stays the standing read.
   **EXP-046 measured that head and refused it:** a `64`-unit hidden layer (`Linear(240,64)-GELU-Linear(64,1)`)
   fitted at the same seed, steps, corpus and trunk reads `0.667463` at the stage lattice against `0.756720`
   (`-0.089257`, `control-over-head`, `2` of `15` positive), worse at every lattice, with its granted-lattice
   ceiling (`0.683636`) `0.073084` *below* the control's stage read - so geometry cannot repair the head's
   calibration. A nonlinear head at this budget is an anti-lever, not a capacity gain. The next object is the
   **wall protocol** (DIRECTION section 5): two independent mechanisms with a measured cause before any further
   occupancy-head arm. No more head-capacity shapes, no seed-hunting, and the stage stays the standing read.
