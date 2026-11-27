# EXP-082 - the constraint-decoded board: exact, valid, and still `0/15`

**Verdict: `no-go` on held-out, `instrument-failure` on certified.** An exact maximum-likelihood decode
under the corpus support invariant - every 4-connected component of occupied cells reaches the floor,
holes allowed, no column prefix - produces **`0` exact boards on the `15` held-out boards** at
`0.885000` per-cell accuracy against the committed crossing's `0.882667`. The constraint set is proven
to decode known-good held-out boards to valid complete states, so that zero is a property of the read.
On the certified population the same gates fail: `27` of its `28` truth boards are not supported at all
(`314` floating cells), because those scenes are sparse probe boards rather than play-reachable stacks,
so the arm is void there by its own pre-registered rule. Run at clean head `82894a1`; scope notes
`0648b3d` and `e5f85ca` fixed the decoders, gates, provenance labels and go rules before any value.

## 1. What was decoded, and what each column is

| column | production | population |
|---|---|---|
| **board** | **exact DP** over the checkpoint's own occupancy logits, maximising `sum(margin)` over boards whose occupied components all reach row 0 | held-out: measured. certified: **void** (gate failed); the certified board figure quoted here is the pre-existing `0.0`-crossing read, carried over and reproduced exactly by this run's identity arm |
| **queue** | **component-head read**: `queue_tokens` argmax over `capacity+1` classes, compared on the whole observed visible queue | held-out and certified: measured in this run |
| **hold** | **component-head read**: `hold_piece` argmax over `7` classes | held-out and certified: measured in this run |
| **all three** | conjunction of the board decode and the two component-head reads | as above |

The DP consumes occupancy margins only: it **cannot condition on queue or hold**, so those two columns
are never decoder outputs and are labelled as head reads throughout. Their plumbing checks (rank `3`,
width `capacity+1`, `8` classes, `(1,7)` and `(1,)` shapes) pass in both runs.

The exact decoder is a broken-profile dynamic program over the `10x20` board: state = canonical frontier
partition with a sign carrying "contains a row-0 cell", a component may not close before it is grounded,
pruning only by the admissible bound `score + remaining positives >= descent score`. Its optimum is the
true maximum over supported occupancy boards, not a descent.

## 2. Held-out: measured, valid, `0/15`

| arm | per-cell accuracy | exact boards |
|---|---|---|
| identity (control) | `0.882667` | `0` / `15` |
| EXP-049 descent | `0.886000` | `0` / `15` |
| **exact DP** | **`0.885000`** | **`0` / `15`** |

| gate | required | measured |
|---|---|---|
| ground-truth boards supported | `15` / `15` | **`15` / `15`** |
| `±12` margins around the truth decode back to the truth | `15` / `15` | **`15` / `15`** |
| single-cell corruption → valid board differing from the corruption | all | **`13` / `13`** (`1` also restores the truth) |
| decoded boards supported | `15` / `15` | **`15` / `15`** |
| queue/hold plumbing | all | all `true` |

The identity arm reproduces the committed `0.882667` and `0/15` exactly. The two committed per-cell
baselines are `0.856333` (arm A, deterministic ink) and `0.882667` (arm B, learned).

Components on held-out: board `0/15`, queue `0/12` (`3` unscored), hold `0/15`, all three `0/12`.

## 3. Certified: the gate fails before a rate exists

The `28` boards are the same replayed scenes behind the certified read
(`runs/m3-occscale-lever-r1/training-probe.jsonl` plus
`probe_population.training_extension_specs(base_seed, 3, 12)`, rebuilt by `m2_curriculum.replay_case` /
`sample_for`, selected by the registration's own `occupied`/`known`).

| gate | required | measured |
|---|---|---|
| ground-truth boards supported | `28` / `28` | **`1` / `28`** - `27` boards carry `314` floating cells |
| `±12` margins around the truth decode back to the truth | `28` / `28` | **`1` / `28`** (only the one supported board) |
| single-cell corruption → valid and different | all tested | `22` / `22` valid and different |
| decoded boards supported | `28` / `28` | `28` / `28` |
| queue/hold plumbing | all | all `true` |

`failed_gates: ["truth_supported", "zero_noise_truth_reproduced"]`, `status: void`,
`verdict: instrument-failure`. The cause is the population, not the solver: these certified scenes are
probe boards with `1`-`53` occupied cells, and `27` of them place material above empty cells, so no
sample of the corpus's play invariant exists to decode against. A constraint decode of these boards is
undefined; the arm reports the failure instead of a number.

What the same run does measure on certified is the component-head half, and it reproduces the
carried-over read exactly:

| certified column | source | exact | scored | not scored | rate |
|---|---|---|---|---|---|
| board | **carried over** - pre-existing `0.0`-crossing read, reproduced by this run's identity arm | `0` | `28` | `0` | `0.000000` |
| queue | component-head read, this run | `0` | `25` | `3` | `0.000000` |
| hold | component-head read, this run | `1` | `25` | `3` | `0.040000` |
| all three | conjunction, this run | `0` | `22` | `6` | `0.000000` |

The identity arm's per-cell accuracy on certified is `0.853571` (descent `0.858214`, exact DP
`0.859643`); the DP figures are **diagnostic only** - `void`, outside the constraint's domain, and never
a certified board result.

### 3a. The certified failure is the population, checked off the registration

`scripts/exp082_audit.py` (`runs/exp082-audit/audit-r3.json`, head `82894a1`) never calls this arm or
its population switch. It reads the registration's committed `occupied` cells and walks 4-adjacency
from row 0: **`27` of the `28` non-empty boards carry `314` cells that cannot reach the floor** - the
same board names and total the arm reports (`names_equal: true`, `registration_unreachable_cells 314`,
`report_unreachable_cells 314`). One rejected board, `training-20261030-v0`, has exactly two occupied
cells, at `(row 1, col 6)` and `(row 2, col 4)`, with row 0 empty; no play can leave that behind. On
held-out the gate predicate and the same independent walk agree on `15/15` boards and both report
supported, so the gate path is correct where it passes.

The audit also records a helper defect it found rather than hiding it: `corpus_validity.support_stats`
accepts a component when any of its cells has material directly below inside the same component, so a
floating vertical stack counts as grounded; on these boards it accepts `4` the rule rejects, reporting
`23` instead of `27` (V-311, OPEN). The arm and the audit use floor reachability, not that helper.

## 4. Why the exact decode is `0` on held-out

The support invariant almost never binds on this reader's errors. Across the held-out population the
exact optimum sits only `0.352212` above the committed descent's score and changes `9` cells in total.
The reader misses between `9` and `43` cells on every one of the `15` boards, so the error is interior
boundary noise rather than floating junk:

- the release gate needs `0.087%` per-cell error with this structure (EXP-049's crossing
  `0.000870657`); this read is `0.115`, about `132x` above it;
- at `0.115` per-cell error the exact-board product is about `2.6e-11` per board, so `0` of `15` is the
  expected outcome, not a near miss.

## 5. What this settles

- **The failure is upstream of decoding.** A provably exact, provably valid decoder under the real
  generator constraint set does not buy one exact board at `88.5%` per-cell accuracy.
- **The certified population cannot carry a constraint claim.** Its boards are probes, not play-reachable
  stacks; the support gate fails `27` of `28`. This is a fact about the population that the certified
  read never surfaced, and it is why the certified board column stays carried over.
- **Queue and hold are not decode results.** They are component-head reads, measured here on both
  populations, and on certified they reproduce the carried-over `0/25`, `1/25`, `0/22` exactly - so the
  carried-over values are verified, not assumed.
- No threshold, checkpoint, corpus, label or scoring definition moved; no training; nothing pushed.

## 6. Rerun, receipts and the head convention

Every receipt cited here was produced with a clean tree (`git_dirty: false`) at commit `82894a1`. At the
head holding this report, `git diff --name-only 82894a1 HEAD` prints only `.gitattributes`,
`.gitignore`, the four `docs/` files (`EXP082_EXACT_DECODE.md`, `BUG_LOG.md`, `FULLPARSE_RESULT.md`,
`SESSION_HANDOFF.md`) and the seven committed `runs/` evidence files - the packaging that ships the
evidence and the prose that cites it; no script, gate, threshold, label, corpus or checkpoint differs between the
receipted commit and the head. Each receipt therefore measures the code state being left behind.

All seven evidence files are committed at this head, so a clone can check every figure:

| path | bytes | sha256 |
|---|---|---|
| `runs/exact-decode-job-r14.json` | `1,933` | `1982206c9c59edddac258325b584533a094ec64563538330c076454a8adba668` |
| `runs/exact-decode-job-r16.json` | `1,942` | `e0a839a68a3bfc6bc829cf8066d33ea21db75665ca62ed68baeb57c27f75a399` |
| `runs/exp082-audit-job-r3.json` | `1,894` | `2e959980f710425eeec0b52918b5b3356c13857f3b231a8be30f92990302f877` |
| `runs/exp082-suite-r16-job.json` | `1,878` | `f62b251f5bc90996024aebccdd195804bca75025a06a4a55a0337ee2063edfae` |
| `runs/exact-decode/read-r14.json` | `71,240` | `4b4075d14b23684dd3c3428bbddb34d732bfd976a4aca423e6467d05f4b43b05` |
| `runs/exact-decode/certified-r3.json` | `133,196` | `8841fd5380df56fe4cbaf2b3c8bdff26a298679d1d1b5df68f084fc578e6bc50` |
| `runs/exp082-audit/audit-r3.json` | `1,612` | `84a619235251e00cf8babf1edf3051131ca62635f9392cdcf7247000ff0374a9` |

`git show HEAD:<path> | sha256sum` reproduces each of these from a fresh clone, and the numbers in
sections 2, 3 and 3a are read from the last three files. The `.gitignore` exception names exactly these
seven paths; everything else under `runs/` stays ignored. One cited `runs/` path is an input rather than
evidence and remains local-only by design: `runs/m3-occscale-lever-r1/training-probe.jsonl`, `11,643`
bytes, `sha256 979890b270b5bc0ad01ec0b3a7c7e1d163826124e00d366a3a4a11d7b0662019`, kept out by the
`runs/*` rule. No figure above depends on a clone having it: replaying those scenes also needs the
checkpoint and corpus, which are not shipped either.

| receipt | artifact | head | diff against final HEAD |
|---|---|---|---|
| `runs/exact-decode-job-r14.json` (`passed`, `38.6` s) | `runs/exact-decode/read-r14.json` | `82894a1` | packaging, `docs/` and these `runs/` files only |
| `runs/exact-decode-job-r16.json` (`passed`, `325.3` s) | `runs/exact-decode/certified-r3.json` | `82894a1` | packaging, `docs/` and these `runs/` files only |
| `runs/exp082-audit-job-r3.json` (`passed`, `5.4` s) | `runs/exp082-audit/audit-r3.json` | `82894a1` | packaging, `docs/` and these `runs/` files only |
| `runs/exp082-suite-r16-job.json` (`passed`, `3,214` tests `OK`, `525.1` s) | full suite | `82894a1` | packaging, `docs/` and these `runs/` files only |

The two decode runs were repeated at `82894a1` even though `scripts/exact_decode.py` had not changed
since `ceb3405`: the file-level diff between that earlier head and this one includes
`scripts/exp082_audit.py`, which is outside `runs/` and `docs/`, so the earlier receipts no longer
satisfied the no-changed-input condition and are not cited. The repeat reproduced both reports
byte-identically (`read-r14.json` = `read-r12.json`, `certified-r3.json` = `certified-r2.json`,
`audit-r3.json` = `audit-r2.json`), so no table value moved. The full suite was not repeated because its
receipt already names `82894a1` and nothing outside these files changed after it.

```
.venv/Scripts/python.exe scripts/run_bounded.py --memory-mib 3072 --wall-seconds 900 --work-items 15 --receipt runs/exact-decode-job-r14.json -- ".venv\Scripts\python.exe" scripts/exact_decode.py --population held_out --output runs/exact-decode/read-r14.json
.venv/Scripts/python.exe scripts/run_bounded.py --memory-mib 3072 --wall-seconds 1200 --work-items 28 --receipt runs/exact-decode-job-r16.json -- ".venv\Scripts\python.exe" scripts/exact_decode.py --population certified --output runs/exact-decode/certified-r3.json
.venv/Scripts/python.exe scripts/run_bounded.py --memory-mib 2048 --wall-seconds 600 --work-items 15 --receipt runs/exp082-audit-job-r3.json -- ".venv\Scripts\python.exe" scripts/exp082_audit.py --output runs/exp082-audit/audit-r3.json
```

`corpus_validity.support_stats` remains as recorded in V-311 (OPEN): this pass does not change the
helper, and the audit and the arm use floor reachability instead.
