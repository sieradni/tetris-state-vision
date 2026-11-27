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

`runs/` is ignored except the EXP-082 evidence files; the committed artifact `docs/fullparse-read-r1.json` carries the
component table, the per-board rows, the receipt path and sha256, and the report sha256, so every
number traces to that command.

## The 28-board certified population: scored from replayed committed recipes

Scope notes `3f63490` (hitherto unscored) and `13983b5` (the replay derivation), both committed before
any certified value; the rule of `6a71115` is unchanged.

| component | exact | scored | not scored | rate | gap to `0.950000` |
|---|---|---|---|---|---|
| exact `10x20` locked board | `0` | `28` | `0` | `0.000000` | `27` boards / `0.950000` |
| visible queue tokens | `0` | `25` | `3` | `0.000000` | `24` boards / `0.950000` |
| hold slot | `1` | `25` | `3` | `0.040000` | `23` boards / `0.910000` |
| **all three exact** | **`0`** | `22` | `6` | `0.000000` | `21` boards / `0.950000` |

**The scenes are the registered ones, cell for cell.** The `28` boards are replayed from the committed
recipe ledger `runs/m3-occscale-lever-r1/training-probe.jsonl` (stored entries by `replay_case`, widened
entries by `sample_for`) and pinned against the registration's own cells: `28` of `28` boards and
`2,986` of `2,986` known cells reproduce `occupied`/`known` exactly, orientation `bottom-first`, no
partial overlap accepted. Three boards were hand-decoded: committed tokens `Z T T T O J EOS`,
`S Z L I I J EOS`, `S Z L I I J EOS` against scenes `Z T T T O J`, `S Z L I I J`, `S Z L I I J`, and
committed holds `S`/`J`/`J` against the scenes' own holds - all agree, so the near-zero rates are the
model, not the plumbing.

Rerun: `OMP_NUM_THREADS=1 .venv/Scripts/python.exe scripts/fullparse_certified.py --output
runs/fullparse/certified.json`; the card `docs/fullparse-read-r1.json` carries `components`,
`cell_pin` and `hand_check`. The earlier "missing artifact" note is retired: the ledger plus
`training_extension_specs` supplies the `group_index` the registration did not store.

## Constraint-decoded board (scope notes 9 and 10)

The board was re-scored from the same committed margins under the corpus support invariant with an
exact DP over supported boards (`docs/EXP082_EXACT_DECODE.md`, head `ceb3405`). On the `15` held-out
boards the decode is proven to return valid complete states (`15/15` truth boards supported, `15/15`
zero-noise boards reproduced, `13/13` corruptions repaired) and still reads **`0/15`** exact boards at
`0.885000` per-cell, with queue `0/12` (3 unscored), hold `0/15` and all-three `0/12`.

The `28`-board certified population is **not** decodable under that constraint: its truth boards are
sparse probes (1-53 occupied cells), `27` of `28` place material above empty cells (`314` floating
cells) - verified independently off the registration's own cells (`27/28`, `314` cells,
`runs/exp082-audit/audit-r2.json`) - and the pre-registered gates therefore report
`truth_supported 1/28` and `zero_noise_truth_reproduced 1/28` - `status: void`,
`verdict: instrument-failure`, no certified decode rate. What the same run measures on certified is the component-head half, which reproduces the
carried-over read exactly: board `0/28` (`0.0`-crossing, carried over), queue `0/25` (`3` not scored),
hold `1/25`, all-three `0/22` (`6` not scored). Queue and hold are head reads, never decoder outputs.

## Held-out numbers reproduce unchanged

Re-run at clean head `3f63490` (`runs/fullparse-job-r6.json`, `passed`, exit `0`, `12.6 s`) produced
`runs/fullparse/read-r6.json` with `sha256 ae42ef2087cdd01f...`, **byte-identical** to the receipted
`runs/fullparse/read-r4.json`. Same command, same numbers: `0/15` board, `0/12` queue, `0/15` hold,
`0/12` all three. No threshold moved across this edit.
