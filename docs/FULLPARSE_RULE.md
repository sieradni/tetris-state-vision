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
