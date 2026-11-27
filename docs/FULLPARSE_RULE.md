# The full-parse rule, pre-registered (2026-11-27)

**Status.** Rule text, committed **before** any full-parse result exists. This file is the ordering
record: `docs/fullparse-read-r1.json` must carry this file's commit hash and that commit must be an
ancestor of the run receipt. No threshold moves after the numbers appear.

## 1. What is scored

For every board of the held-out population the parse is the triple

1. **board** - the `10x20` locked occupancy board at the `0.0` crossing on the learned reader's read
   at the deterministic stage lattice (the same read EXP-081 scored, same frame, same weights);
2. **visible queue tokens** - the model's queue-token argmax over the declared capacity, compared
   cell for cell against the committed component targets, **only where `queue_token_known` is true**;
   unknown middle positions and unobserved ends are excluded from the comparison, never guessed and
   never counted correct;
3. **hold** - the model's `hold_piece` argmax, compared only where `hold_piece_known` is true.

Previews are future pieces and are never treated as the active piece; hidden queue length is never
inferred; a component whose target is unknown for a board contributes no credit and no penalty for
that board.

## 2. Exactness

- **Board exact:** all `200` labelled cells of the board correct (`false_positive == false_negative == 0`).
- **Queue exact:** every known token of that board matches; a board with zero known tokens cannot be
  queue-exact and is reported as `not_scored`, not as a pass.
- **Hold exact:** the known hold piece matches; `hold_piece_known == false` is `not_scored`.
- **All three exact:** board exact **and** queue exact **and** hold exact on the same board.

## 3. Population and denominators

`reader_trial_read.heldout_population(trial="EXP-045")`: `15` held-out development boards over
`console_tv_v4`, `mobile_dark_v4`, `mobile_light_v4`, `3,000` labelled cells. Denominator for each
component is the number of boards where that component is scorable; denominators are reported
explicitly and must sum to `15` as `scored + not_scored`.

## 4. Threshold and verdict

Per-component acceptance is **exact-board rate `>= 0.950000`**, i.e. at least `15/15` on this
population. The combined rate is judged against the same `0.95`. A component below it is reported
with its distance to `0.950000` in boards and in points; no arm is retuned.

## 5. Plumbing checks that must pass before the number is believed

- the queue logits are rank `3` with width `capacity+1` and `8` classes, and the target token tensor
  has the same width - otherwise the run is `void`;
- `hold_piece` logits are `(batch, 7)` and the target is `(batch,)`;
- a hand-check on one board: the predicted token string and the committed token string are printed
  side by side with the known mask, and the first board's queue is read by eye against its scene;
- a re-run reproduces the report byte for byte (no sampling, no dropout at eval).

## 6. What this does not claim

No real-domain claim, no capture read, no training or fitting in this pass, no change to the shipping
gate (exact board + visible queue + hold is now *measured*, not adopted). A component that cannot be
scored because its decoder or target is absent is reported by path, never estimated.

## 7. Scope note: the 28-board certified population (appended 2026-11-27, before any number)

The card also covers the fixed `28`-board / `2,986`-cell anchored population of EXP-068/069. Reading it
requires, per board, the committed scene (prepared pixels plus `state.queue`/`state.hold`), because
section 1's queue and hold comparisons are against `component_tensors` on the state.

The committed registration `runs/m3-occscale-registration-r2/result.json` carries `36` cases with
`sample_id` (`training-20261026-v0`), string `group_id`, `split: training`, and per-cell `mapping`,
`known`, `occupied`, `offsets` and logits - but no pixels and no scene state, so `component_tensors`
cannot be formed from it. `m2_stream_v4.sample_case_v4` takes an integer `group_index`; the
registration's integer group index, base seed and corpus space were not stored with the cases, so the
scenes are not reconstructable from the committed workspace.

**Consequence, fixed in advance:** the certified block reports each component as **`unscored`**, never
as zero and never as an estimate. The missing artifacts are named in the card:
`docs/evidence/`-committed case reconstructions (or the pixels plus states) for
`runs/m3-occscale-registration-r2/result.json`'s `36` cases, carrying `group_index`, `view`, `split`,
`space` and seed per `sample_id`. No threshold, denominator or scoring definition above changes.

## 8. Certified population: scenes replayed from committed recipes (2026-11-27, before any certified value)

The 28 boards are reconstructed, not guessed. `runs/m3-occscale-lever-r1/training-probe.jsonl`
carries the source run's recorded recipes, and `probe_population.training_extension_specs(base_seed,
3, 12)` widens them to the twelve ancestry groups - the same widening the registration instrument
applied. `m2_curriculum.replay_case` rebuilds each scene from its stored recipe, and
`m2_curriculum.sample_for` rebuilds the widened ones; every replayed recipe must equal its stored
recipe bit for bit or the run aborts. The 28 non-empty boards are identified from the registration's
own committed `occupied`/`known` cells, which remain a verification pin, never a scoring route.
Scoring is section 1-4 unchanged: same instrument, same stage lattice, same `0.0` crossing.
