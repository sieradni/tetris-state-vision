# The full parse at the committed baseline (2026-11-27)

**Rule fixed first:** `docs/FULLPARSE_RULE.md` at commit `6a71115` (`2026-11-27T02:23:52-08:00`).
The run receipt `runs/fullparse-job-r4.json` records `6a71115` as its own head, so every number below
post-dates the rule. Nothing in the rule moved after the numbers appeared.

**Population.** `reader_trial_read.heldout_population(trial="EXP-045")`: `15` held-out boards,
`3,000` labelled cells, clients `console_tv_v4`, `mobile_dark_v4`, `mobile_light_v4`. Model:
`runs/exp044-d240-fit/checkpoint` (`dimension 240`, `component_capacity 64`, positional identity,
`length` endpoint), read at the deterministic stage lattice, `0.0` crossing, no sampling.

## Result

| component | exact | scored | not scored | rate | gap to `0.950000` |
|---|---|---|---|---|---|
| exact `10x20` locked board | `0` | `15` | `0` | `0.000000` | `14` boards / `0.950000` |
| visible queue tokens | `0` | `12` | `3` | `0.000000` | `11` boards / `0.950000` |
| hold slot | `0` | `15` | `0` | `0.000000` | `14` boards / `0.950000` |
| **all three exact** | **`0`** | `12` | `3` | `0.000000` | `11` boards / `0.950000` |

The target is not close: `0` of `15` boards is `15` boards short on the board component and on hold.
The binding constraint is **all three jointly**, and the board alone already binds: `0/15` exact means
the combined rate cannot exceed zero whatever the queue and hold do.

The `3` unscored queue boards are the rule's unknown rule working: their state carries no observed
queue token (`queue.items` empty or unobserved), so they are excluded, never counted correct.

## Why the component scores are zero, and why that is capability

The plumbing checks all pass: `queue_tokens` is rank `3`, width `capacity+1 = 65`, `8` classes; the
target has the same width; `hold_piece` is `(1, 7)` against a `(1,)` target.

The hand-check required by the rule, on `dev-6912-v1` (`mobile_light_v4`):

| | committed | model |
|---|---|---|
| visible queue | `T, S, J, Z, EOS` | `I, I, I, I, I` |
| hold | `J` (index `5`) | `I` (index `0`) |

The committed tokens decode exactly to that scene's `queue.items = (T, S, J, Z)` with
`end_observed = True`, and the committed hold index to `hold = J`. The label alignment is exact; the
prediction is simply wrong. The active piece of that scene is an `I`, and the queue head's argmax is
the active piece class at **every** scored position — the head reads the most salient piece on screen
instead of the queue strip. The fit's own training probe agrees: `readable_component_cases 5`,
`exact_readable_components 0` (`runs/exp044-d240-fit/summary.json`). This is the collapse the record
already names at every M3 budget (`0/54` queue tokens, `0/9` hold at `128` updates; best `9/90` and
`3/12` with the identity-loss scale raised), reproduced here at the `1,024`-update baseline.

So: **not a wiring fault, not an off-by-one, not an indexing error** — a decoder that was supervised,
is correctly aligned, and has not learned identity. No retraining in this pass, as the rule requires.

## Consistency with the committed reads

The board component reproduces EXP-081 exactly: `0/15` exact boards at the same lattice, same
weights, same `0.0` crossing, whose per-cell accuracy was `0.882667` (gap `0.067333` to `0.95`).
The full parse is therefore `0` on a population where the board's own cell accuracy is `88.3%` —
exactness and per-cell accuracy are far apart, and the queue/hold half is at a flat zero.

## What would move each component

- **Board:** a better read at the same frame — EXP-040 puts the learned head's ceiling at `0.862637`
  AUC-like separation and the deterministic 30-statistic read reaches `0.974763` F1 with the frame
  granted; exact boards need all `200` cells right, which no committed arm has achieved on held-out
  data (`0/15` in every read).
- **Queue:** the head must stop reading the active piece. The record's two identity levers (loss
  scale, shared read-out) moved `0/54 → 9/90` and cost other heads; a positional-query read-out with
  a dedicated queue-strip crop is the untried structural lever, and it costs a fit.
- **Hold:** same decoder family, `0/15`; the hold panel is small and painted in the same palette as
  the previews, so a crop-and-classify read (the deterministic route that beat the network on cells)
  is the cheap first attempt before another fit.

## Rerun

```
.venv/Scripts/python.exe scripts/run_bounded.py --memory-mib 3072 --wall-seconds 900 --work-items 15 \
  --receipt runs/fullparse-job-r5.json -- ".venv\\Scripts\\python.exe" \
  scripts/percell95_read.py --mode parse --output runs/fullparse/read-r5.json
```

`runs/` is gitignored by design; the committed artifact `docs/fullparse-read-r1.json` carries the
component table, the per-board rows, the receipt path and sha256, and the report sha256, so every
number traces to that command.

## The 28-board certified population: unscored, not estimated

Scope note appended at `3f63490` (`2026-11-27T02:33:11-08:00`), before this block was written; the
rule of `6a71115` is unchanged.

| component | exact | scored | not scored | rate | gap to `0.950000` |
|---|---|---|---|---|---|
| exact `10x20` locked board | `unscored` | `0` | `28` | `null` | `null` |
| visible queue tokens | `unscored` | `0` | `28` | `null` | `null` |
| hold slot | `unscored` | `0` | `28` | `null` | `null` |
| all three exact | `unscored` | `0` | `28` | `null` | `null` |

**Missing artifact, named:** `runs/m3-occscale-registration-r2/result.json` carries `36` cases with
`sample_id`, string `group_id`, `split: training`, and per-cell `mapping`/`known`/`occupied`/`offsets`
and logits - but no pixels and no `state.queue`/`state.hold`. The queue and hold comparisons must be
against `component_tensors` on the state, and `m2_stream_v4.sample_case_v4` takes an integer
`group_index` that the registration did not store alongside the cases, so the scenes cannot be
reconstructed from this workspace. To produce the block: a committed case list for those `36`
`sample_id`s carrying `group_index`, `view`, `split`, `space` and base seed per case (or the prepared
pixels plus states), then the same instrument with `--population certified`.

## Held-out numbers reproduce unchanged

Re-run at clean head `3f63490` (`runs/fullparse-job-r6.json`, `passed`, exit `0`, `12.6 s`) produced
`runs/fullparse/read-r6.json` with `sha256 ae42ef2087cdd01f...`, **byte-identical** to the receipted
`runs/fullparse/read-r4.json`. Same command, same numbers: `0/15` board, `0/12` queue, `0/15` hold,
`0/12` all three. No threshold moved across this edit.
