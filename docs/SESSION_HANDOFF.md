# Session handoff - 2026-11-27 (for a fresh session)

**Purpose.** Everything a new session needs to start on ideas rather than archaeology: what is proven,
what is closed, what the arithmetic says can and cannot reach the gate, and the ranked moves that are
still admissible. Every number here is already committed; nothing on this page is a new claim.
Read [PLAN.md](PLAN.md), [DIRECTION.md](DIRECTION.md) and [FRAME_ADMISSIBILITY.md](FRAME_ADMISSIBILITY.md)
before opening a card - this page does not override them.

## 1. The goal, and the gap that matters

Goal 6 of [CORE_GOALS.md](CORE_GOALS.md): **95% exact complete state on the readable real population**,
abstentions counted as failures, certified on the 328 held-out synthetic cases with plausibility on the
166 captures. One wrong cell out of 200 kills a board.

Two measured facts govern every choice:

- The **information ceiling** for any per-cell read of these pixels is `0.974763` F1 (`0.54%` error,
  true lattice, 30 statistics). That implies ~`34%` exact boards - still far from 95%
  ([NEXT_STEPS_ANALYSIS.md](NEXT_STEPS_ANALYSIS.md) section 1).
- The **best structure the corpus guarantees** (every component touches the floor) moves the gate's
  requirement only to `0.087%` per-cell, and the best measured read is `0.54%` - `6.2x` short
  ([EXACTNESS_ARITHMETIC.md](EXACTNESS_ARITHMETIC.md) section 4).

So: more per-cell fitting cannot reach the gate. Only a *true* constraint/decoder that changes the
board-level exponent can, and the one version tried so far (EXP-035, column prefix from the floor) was
invalid because the boards contain holes.

## 2. Repo state

- Head `eb03956`, tree clean, nothing pushed (branch far ahead of `origin/main`).
- Full suite **`3,214` tests `OK`** at this head: `runs/exp081-suite-r8-job.json` (`passed`, exit `0`,
  272.5 s). Contract trio: `tests.test_plan_contract tests.test_workflow_contract tests.test_limits_policy`.
- `runs/` is ignored by design except the seven EXP-082 evidence files (`runs/exact-decode-job-r14.json`, `runs/exact-decode-job-r16.json`, `runs/exp082-audit-job-r3.json`, `runs/exp082-suite-r16-job.json`, `runs/exact-decode/read-r14.json`, `runs/exact-decode/certified-r3.json`, `runs/exp082-audit/audit-r3.json`); everything else is cited by path + sha256 from committed docs.
- Runner: `.venv/Scripts/python.exe scripts/run_bounded.py --memory-mib N --wall-seconds W --work-items K --receipt runs/<name>-job.json -- ".venv\\Scripts\\python.exe" <cmd>`.

## 3. The number table (all committed)

| what | value | where |
|---|---|---|
| per-cell, deterministic ink read (arm A) | `0.856333`, `0/15` exact boards | `docs/PERCELL95_RESULT.md` |
| per-cell, learned reader (arm B) | `0.882667`, `0/15` | same |
| full parse, held-out | board `0/15`, queue `0/12` (3 unscored), hold `0/15`, all three `0/12` | `docs/fullparse-read-r1.json` |
| full parse, certified | board `0/28`, queue `0/25` (3), hold **`1/25`** (`0.04`), all three `0/22` (6) | same, `populations.certified` |
| certified scenes pinned | `28/28` boards, `2,986/2,986` cells, exact | `cell_pin` in the card |
| certified instrument read (deterministic, granted frame) | `0` errors / `2,986` cells, `28/28` exact | `docs/EXP080_CERTIFIED_INSTRUMENT_READ.md` |
| same instrument, recovered frame | `2` errors, `27/28` exact at `1.911` cells displacement, `accepted: false` | same |
| frame cost | `0.2176` s/board (`88%` = `detect_box`) | `runs/frame_cost/timing.json` |
| runtime wall | `2.300%` union per-cell error, `26.417x` the gate's support requirement | `docs/EXP075_WALL_RECEIPT.md` |
| head ceiling | `0.862637` F1 (label-chosen threshold) | EXP-040 |

**Read these together:** the board component is `0` exact at `88.3%` per-cell; the queue head's argmax
is the *active piece* at every scored position; hold is `0/15` held-out and `1/25` certified.

## 4. Closed lines - do not spend here again

- Registration search: EXP-010/011/012/013 (`basin-escape` reads, control-invalid re-ranking).
- Lattice/canonicalizer: EXP-031 to EXP-039 (students fail, basis and per-board refinement refused);
  the deterministic stage is the standing frame and `detect_box` dominates its cost.
- Occupancy-head capacity: EXP-040/046; EXP-047/048 ceiling arms.
- Local evidence / cell evidence / trunk-frozen head-only: EXP-078, EXP-079 - capacity was not binding;
  the detail tap already carries those pixels. Unsupervised adaptation is not worth building.
- Column read-out tap: EXP-077 (`0.744620` vs `0.756720`) - a read-out, refused.
- Re-issue requirement: retired (`docs/REISSUE_REPRICING.md`); one reasoned allowance entry, no
  artifact rewriting, no hand-edited digests.

## 5. What is genuinely open

| # | Move | Cost | Why it is the best next idea |
|---|---|---|---|
| A | **Exact decoder over committed margins** - take the committed checkpoint's per-cell probabilities on the 15 held-out boards, decode with the *real* generator constraints (gravity/support **with holes**, piece vocabulary, `10x20`, no floating cells), and measure exact boards. No fit, no new pixels, no spend beyond a declared rule. | hours, CPU only | The only untested route that changes the board-level exponent; EXP-035 failed on an invalid constraint set, not on the idea. The cheapest honest probe of the gate's actual shape. |
| B | **Queue/hold crop-and-classify** - deterministic read of the queue strip and hold panel (palette/template match, the route that beat the network on cells) against the committed labels. | ~1 day, no fit | Queue is `0` and hold is `0.04`; the learned head reads the active piece. Panel geometry is fixed and the labels exist; a deterministic reader is a directly measurable alternative. |
| C | **Per-column stack-profile target card** - the last agreed head card; priced at EXP-044 (`1,899.2` s fit, `660`-`765` s gate, one allowance entry). | 1 fit + gate | Agreed and admissible, but predicted **null by construction** (the tap already carries those pixels). Only worth it if the owner wants the card closed. Run `tools/space_audit.py --apply` first (`1.467` GiB reclaimable). |
| D | **Owner decisions** - the 166 captures (no labels exist; permission, not compute) and a product-frame ruling (deterministic runtime frame is an owner call; no admissible product frame exists today). | owner | Both block anything that would make the certified read a product claim. |

Recommended sequence: **A first** (cheap, and it tells you whether exact decoding is worth building),
then **B** (attacks the two components at flat zero), then decide C.

## 6. Invariants a new session must not break

1. **Rule before numbers.** A card's rule commits first; any clarification is an appended scope note
   committed *before* the first value, with the `ordering` block proving it.
2. **No invented boards, no retraining without a card, no thresholds moved after seeing a number.**
3. **The M3 pixel-gated `targets_for` path is never a scoring route** - registration cells are a
   verification pin only. Scoring reads `component_tensors` on the state.
4. **Held-out numbers must reproduce byte-identically** under their documented command
   (`sha256 ae42ef2087cdd01f...` for `runs/fullparse/read-r6.json`).
5. **Gate-receipt contract:** any code change invalidates a cited suite receipt (`code changed after
   runs/... ran`); repoint the citations in `docs/CONTINUATION_STATE.md`, then run the suite.
6. `runs/` is ignored except the seven EXP-082 evidence files; everything else stays local, cited by path + sha256.
7. Nothing is pushed without the owner.

## 7. Known debt (fix opportunistically)

- `docs/CONTINUATION_STATE.md` is 6,900+ lines; it is the log, not the brief. This page is the brief.
- Some older sections of `docs/FULLPARSE_RESULT.md` and of individual EXP cards quote superseded
  "unscored" text; the card `docs/fullparse-read-r1.json` is authoritative where they disagree.
- `docs/NEXT_STEPS_ANALYSIS.md` (2026-11-25) is the best existing analysis of why the per-cell bar is
  not the gate; read it before proposing another occupancy head.
