# Frame admissibility - is there a product frame, and which one?

**Status.** Analysis, no run. This page opens no card, runs nothing, re-reads no committed log and
claims no measurement: every figure below is quoted from a committed artifact or evidence note named
beside it. It exists because two agreed candidate cards and two owner decisions are all priced
against a *frame*, and the record has never stated which frame a product may use. It answers that in
observable terms and reprices the two cards; it does not resolve the owner's side of it.

## 1. What a frame is, and what makes one admissible

A **frame** is the mapping from image pixels to the `10x20` board - an origin and two axes, from which
cell coordinates follow. It is not a detail of the read: the same frozen weights score `0.656766` at
their own predicted lattice and `0.898894` with the target lattice granted (EXP-029,
[EXP029_LATTICE_READ.md](EXP029_LATTICE_READ.md)), so the frame is a term of the same size as the
channel the read is trying to recover.

The product is an adapter-facing reader: inputs are pixels and a validity mask, outputs are state
(CORE_GOALS requirement 3). A frame is therefore admissible as a **product** frame only if all three
hold:

1. **Computable at inference** from pixels and validity alone - no labels, no oracle geometry, no
   between-run state.
2. **Permitted by the direction rules.** DIRECTION section 3 admits deterministic geometry only as a
   *measurement instrument* or a *teacher*, "labelled as one"; "no new hand-written cell classifier,
   colour statistic, edge detector, anchor rule or decision threshold enters the inference path"; and
   "any hand-built stage that survives must be justified by a generalization argument, not by a delta
   on the 28-board population".
3. **Measured on the population the claim is made on.** Training-fit numbers are diagnostics
   (DIRECTION "Direction and admissibility" in AGENTS.md; PLAN section 1).

The record's ladder is scored at exactly two frames, and it says so:

| frame | what supplies it | held-out figure | source |
| --- | --- | --- | --- |
| **granted** | the truth lattice, available only from labels | `0.797222` granted read at the `240`/`1,024` baseline; `0.898894` in EXP-029 | EXP-045, EXP-029 |
| **stage** | the deterministic stage's own placement | `1.695097` cells on the fifteen held-out boards | `docs/evidence/teacher-mix-v4.json` (V-249) |

The certified read states its own frame explicitly: it is "the fixed locked-cell read on the deciding
population **with the granted frame available as a per-cell instrument**, `28/28` exact, `0` false
positives and `0` false negatives" (DIRECTION addendum twenty-four; EXP-069,
`runs/regime-ghost-r20-job.json`, `passed`, `54.983` s, head `251985a`).

## 2. Candidate (a) - the exact-state reader on the certified granted frame

**What it would be.** Ship the `0` / `2,986` read as the product: `28` of `28` boards exact over the
fixed `28`-board, `2,986`-cell, `12`-group anchored population.

**What the record says.**

- **It is an instrument read by its own definition** - the sentence quoted above. The same addendum
  prices the alternative: "the stage frame alone is unchanged at `7` strict errors (`3` after the tie
  threshold) and the head is unchanged at `8`/`23`/`21`." The zero exists *because* the granted frame
  was available.
- **The frame is label-derived by construction.** Addendum twenty-four's alias finding is the sharpest
  statement of what that costs: on the residual board the stage centre fell `+1.907372` cells in x, so
  the cell's stage patch *was* a different, locked cell's pixels - "at the stage frame the cell's
  pixels are a locked cell's pixels, so no function of them can recover the frame error". A granted
  frame is not a harder version of the product's problem; it is a different problem.
- **No product may use it.** The wall is "measured at a granted lattice no product may use"
  (DIRECTION addendum twenty-nine), and it names the certified read as "a teacher and instrument"; the
  standing scope note in every recent refusal is that "the granted-frame dependency is unchanged".
- **It is also not sufficient even granted.** At the current baseline the granted read is `0.797222`
  against the head's own ceiling `0.862637` (EXP-040, the label-chosen threshold at `5%` per-cell
  error) - so the frame is necessary and not enough, which is why the target lever is still being
  priced at all.

**Verdict: admissible only as the certification and instrument frame; not admissible as a product
frame.** A `0` / `2,986` figure is a capability statement about the reader given the frame, and the
record already reports it that way.

## 3. Candidate (b) - stage frame plus abstention, with the deterministic stage as an instrument

**What it would be.** The product runs the deterministic stage to place the board, reads cells at that
lattice, and abstains on boards whose own read is flat. This is the declared fallback of the direction:
"if that program cannot reach the bar, the honest fallback is a *declared coverage* product (abstain
where the image does not determine the answer), not more scalar levers on the same tensor"
(DIRECTION section 0, item 6).

It fails two independent tests, and they must be kept separate because only the first is a decision.

**Test 1, permission - answered yes on 2026-11-29.** DIRECTION section 3 permits deterministic
geometry as an instrument or teacher and requires a generalization argument for any hand-built stage
that survives. The stage has a measured cross-domain figure (`1.695097` cells on the fifteen held-out
boards; `2.612290` on the training mix and up to `13.144084` on a single training client, V-249), but
the rule's wording governs the *inference path*, and exporting the stage as a runtime component is an
admission nothing in the record had granted. The owner took it on 2026-11-29
([OWNER_ACTION_SHEET.md](OWNER_ACTION_SHEET.md)): the stage frame may ship as a product inference component,
so this half is closed and only the measurement half remains.

**Test 2, measurement - closed, and it is a null.** With the ruling yes, the product's accuracy is
the read at the stage frame and its abstention instrument is already measured:

- **EXP-036, `coverage-null`.** Board-level abstention on the read's own label-free logit gap, over the
  same fifteen held-out boards, detector, crossing and scorer that produced `0.847703`: shortfall the
  whole `0.02` floor, full coverage reproduces `0.847703`, dropping the flattest third *lowers* the
  read to `0.833898`, and the only point above the bar is one board at `0.925620` on `6.7%` coverage.
  "The read's confidence does not separate wrong from undetermined" (DIRECTION addendum five).
- **The read under it is worse today than when it was measured.** At the `240`/`1,024` v4-native
  baseline the stage-frame read is `0.756720` at `11.7667%` per-cell error (EXP-044, reproduced to the
  digit by EXP-078 and EXP-079's control reads), and any pointwise read-out over these weights is wrong
  on at least `2.300%` of cells even with the frame granted - `26.417x` the support requirement
  (EXP-075, [EXP075_WALL_RECEIPT.md](EXP075_WALL_RECEIPT.md)).
- **The release gate is not reachable from either number.** `95%` exact on the readable population counts
  abstentions as failures (CORE_GOALS requirement 6), and DIRECTION_REVIEW splits that claim rather than
  letting a synthetic fit stand in for it.

**Verdict: the frame is admitted, the number is not.** The ruling this section was blocked on was taken on
2026-11-29 ([OWNER_ACTION_SHEET.md](OWNER_ACTION_SHEET.md)), so the permission half is closed. What remains
is measurement: the product's abstention instrument is a measured null and its read is
`26.417x`-adjacent to the exactness requirement, so the next object is a pre-registered coverage card, not a
product.

## 4. Candidate (c) - any frame that needs a learned canonicalizer

**What it would be.** A learned placement stage, or a product that inherits one, supplying the frame the
reader was trained under.

**What the record says.**

- **EXP-001b refused it.** Corner error `2.055838` / `2.609540` cells mean and `6.348762` / `7.430264`
  p95 across two seeds, pooled mean `2.494094` -> `2.332689`, against the `0.25`-cell bar - so "learned
  canonicalization is retired" (CORE_GOALS, P2 row).
- **The reader's own displacement is no better.** `2.989956` cells against the same `0.25` bar and the
  `0.329` deterministic instrument (EXP-029).
- **The distillation road is refused by the teacher rule.** The stage is `2.612290` cells wrong on the
  training mix and up to `13.144084` on one client, so a student learns its error: EXP-032, EXP-033 and
  EXP-034 all return `student-fails`, and every student card must now declare
  `teacher_mix_table: docs/evidence/teacher-mix-v4.json` or be refused before a receipt (V-249,
  `tests/test_teacher_mix_rule.py`).

**Verdict: not admissible.** Refused at eight to ten times the bar, and its cheapest replacement -
distilling the deterministic stage - is refused by the teacher-mix rule.

## 5. The verdict, per frame

| frame | computable at inference? | permitted by the rules? | measured on the deciding population? | verdict |
| --- | --- | --- | --- | --- |
| (a) granted / certified | **no** - label-derived by construction | instrument and teacher only | `0` / `2,986`, `28/28` exact | **certification frame, never product** |
| (b) stage + abstention | yes | **admitted 2026-11-29** - the owner admitted a deterministic stage as a product inference component | read `0.756720` at `11.7667%`; abstention `coverage-null` | **frame admitted; no product number yet** |
| (c) learned canonicalizer | yes | yes | `2.06`-`2.61` cells against a `0.25` bar | **refused** |

**Measured 2026-11-27.** The boundary is now executable rather than argued: the certified read
re-executed at `694cd7a` reads `0` errors / `2,986` cells (`28`/`28` exact) with the granted frame and
`2` errors / `27` exact with a label-free recovered frame at `1.911356` cells
([EXP080_CERTIFIED_INSTRUMENT_READ.md](EXP080_CERTIFIED_INSTRUMENT_READ.md),
[certified-instrument-read-r1.json](certified-instrument-read-r1.json)).

**There was no admissible product frame before 2026-11-29.** The three candidates closed in three different
currencies - the only frame the reader is certified on is label-derived; the only frame available at
runtime was a deterministic component the rules admitted only as an instrument; and the learned replacement
is refused by measurement. That was not a claim that no product is possible: the product goal depended on a
decision (b) rather than on another experiment, and the owner took it on 2026-11-29
([OWNER_ACTION_SHEET.md](OWNER_ACTION_SHEET.md)): the stage frame is admitted as a product inference component.
What that leaves is measurement, not permission. The read at that frame is `0.756720` at `11.7667%` per-cell
error and its abstention instrument is `coverage-null`, so a new pre-registered card has to re-measure coverage
before any product figure is stated.

## 6. Repricing options 1 and 2

Both agreed options are priced against the **granted** frame and its `0.862637` ceiling. This page does
not change that rule; it states what each option is worth under each frame.

| option | under (a) granted | under (b) stage + abstention | under (c) learned |
| --- | --- | --- | --- |
| **1.** default-off new-target head plus one re-issue pass (`60` artifacts in `14` groups) | **worth its cost, as an instrument-scoped question.** It is the only remaining path with a mechanism to move per-cell error where the pixels are known to carry `0.974763` at `0.54%` (M48). It does not produce a product frame and cannot close the product goal alone. | **changes shape, product value zero.** The card would also have to be scored at the stage frame and paired with a coverage instrument, and EXP-036 measured that instrument flat; only its diagnostic value survives. | not applicable - the frame is refused before the head matters. |
| **2.** column-profile card, pre-registered rule `>= 0.862637` | **worth its cost, and it is the cheaper decisive test** of the target lever; still a capability claim against an instrument ceiling, never a product number. | **changes shape as above, and it is premature**: no stage-frame scoring exists for it, and the abstention instrument it would pair with is a null. | not applicable. |

**When either becomes pointless.** Both are pointless under one owner ruling: if the programme stops
buying instrument-scoped accuracy and ships the wall of EXP-075 plus the certified instrument read, then
neither the target head nor the column profile has a purpose. Option 2 is also pointless *after* option 1
if the first card shows the target lever has no headroom - which is why the agreed sequence is `1` then
`2`, not parallel.

**What "worth its cost" means here.** Each is roughly one `1,899` s fit plus a `660`-`765` s gate (the
prices recorded in [EXP076_BLOCKED.md](EXP076_BLOCKED.md) section 3), with no re-issue pass:
[REISSUE_REPRICING.md](REISSUE_REPRICING.md) records that the executable contract pins one live
catalogue digest and that the `60`-artifact pass was a pricing error.
Under frame (a) that buys an answer to "does the target lever have headroom"; it does not buy a product
frame, and the record must not let the first be reported as the second.

## 7. The owner-only decisions

1. **Frame admission - answered yes, 2026-11-29** ([OWNER_ACTION_SHEET.md](OWNER_ACTION_SHEET.md)). The
   question was whether a deterministic geometry stage may run as a product inference component, and under
   which measured cross-domain figure - currently `1.695097` cells on the fifteen held-out boards. The
   answer admits it. The product read target is therefore "the read at the stage frame plus whatever
   abstention survives a re-measurement", and options 1 and 2 change shape as in section 6. The yes admits a
   card; it does not admit a product claim, because the abstention instrument is `coverage-null` until a
   re-measurement and the read under that frame is `0.756720` at `11.7667%`.
2. **The `166` captures** - unchanged from [EXP076_BLOCKED.md](EXP076_BLOCKED.md) section 2: `0` of `166`
   permitted, `0` reviewed, group fields unresolved, pixels outside this workspace. This page adds
   nothing to that and does not touch it.

The capture decision is not resolved here, and the frame decision was the owner's to take elsewhere; naming
both was the whole of this page's authority.

## 8. What this changes, and what it does not

- **Changes:** nothing measured. It states a frame the record has been implicit about, gives each
  candidate a verdict in the currency that closes it, and reprices the two agreed options against it.
- **Does not change:** the wall at `26.417x` (EXP-075), the certified `0` / `2,986` read, the
  granted-frame dependency, the refused read-side arms (EXP-045, EXP-077, EXP-078, EXP-079), or any
  card.
- **Does not license:** a new threshold, a new `occupancy_*` flag, a re-read of committed logs, or a
  product claim made on the granted frame. Re-measuring coverage at a shipped stage frame would be a new
  card with its own pre-registration; this page prices that card and does not write it.

## 9. Where this page sits

- Companion to [EXP076_BLOCKED.md](EXP076_BLOCKED.md), which refused the two candidate *paths* before a
  receipt, and to [EXP075_WALL_RECEIPT.md](EXP075_WALL_RECEIPT.md), which stated the wall.
- Indexed in the top checkpoint of [CONTINUATION_STATE.md](CONTINUATION_STATE.md) and in
  [PLAN.md](PLAN.md) section 4, where it is the stated reason a product-frame claim is not worked.
- Deferring, not restating: [COMPUTE.md](COMPUTE.md) owns the limits, [SPACE_PLAN.md](SPACE_PLAN.md) the
  disk budget, [OWNER_DECISIONS.md](OWNER_DECISIONS.md) the existing ledger. The frame decision in
  section 7 is not yet an entry there, and adding one would be the owner's act.
