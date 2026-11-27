# EXP-082 - the constraint-decoded board: exact, valid, and still `0/15`

**Verdict: `no-go`.** An exact maximum-likelihood decode under the corpus support invariant - every
4-connected component of occupied cells reaches the floor, holes allowed, no column prefix - produces
**`0` exact boards on the `15` held-out boards**, `0` visible queues, `0` holds and `0` all-three, at
`0.885000` per-cell accuracy against the committed crossing's `0.882667`. The constraint set is proven
to decode known-good boards to valid complete states, so this is a property of the read, not of the
solver. Run at clean head `ccedb99`; scope note `0648b3d` fixed the decoder, its validity checks and
this go rule before any number existed.

## 1. What was decoded

The committed `runs/exp044-d240-fit/checkpoint` was read on the same `15` held-out development boards
(`3` clients, `2,986` known cells) and the same deterministic stage lattice as the `0.882667` read, and
its per-cell occupancy logits were decoded three ways:

| arm | rule | per-cell accuracy | exact boards |
|---|---|---|---|
| **identity** (control) | `margin >= 0`, unchanged | `0.882667` | `0` / `15` |
| **descent** | EXP-049's committed support descent | `0.886000` | `0` / `15` |
| **exact** | maximum of `sum(margin)` over supported boards, by DP | `0.885000` | `0` / `15` |

For reference, the two committed per-cell baselines are `0.856333` (arm A, the deterministic ink read)
and `0.882667` (arm B, the learned reader); the identity arm below reproduces the latter and `0/15`
exactly, so the population, lattice and
labels are the ones behind `ae42ef2087cdd01f...`. The exact decoder is a broken-profile dynamic program
over the `10x20` board: the state is the canonical partition of the frontier into components with a
sign carrying "contains a row-0 cell", a component may not close before it is grounded, and pruning uses
only the admissible bound `score + remaining positive weights >= descent score`. Its optimum is
therefore the true maximum over supported occupancy boards, not a descent.

## 2. The instrument is proven before it is believed

| check | required | measured |
|---|---|---|
| ground-truth boards satisfy the invariant | `15` / `15` | **`15` / `15`** |
| margins fixed at `+12`/`-12` around the truth decode back to the truth | `15` / `15` | **`15` / `15`** |
| one-cell truth corruption decodes to a valid board different from the corruption | all | **`13` / `13`** (two boards have no single removal that breaks support) |
| decoded boards are supported | `15` / `15` | **`15` / `15`** |
| queue/hold plumbing (rank, width, classes, shapes) | all | all `true` |

The `13` corruption repairs are the non-triviality test: a decoder that echoed its input or emitted no
valid board would fail here, which is exactly how EXP-035's column-prefix constraint set died. `1` of
the `13` also restores the truth cell; the other `12` repair the board a different valid way, which is
allowed - the check is validity, not label agreement.

## 3. Why the exact decode is `0` as well

The support invariant almost never binds on this reader's errors. Across the whole population the exact
optimum sits only `0.352212` above the committed descent's score, and the decoded board differs from the
identity board by `9` cells in total. The reader's error is interior boundary noise - a cell or two off
at stack edges - not floating junk that a support decoder can remove:

- the decoded board misses between `9` and `43` cells on every one of the `15` boards, so the error is
  spread over the whole population rather than concentrated on a few repairable boards;
- the release gate needs `0.087%` per-cell error with this structure (EXP-049's measured crossing
  `0.000870657`); this read is `0.115`, about `132x` above it;
- at `0.115` per-cell error the exact-board product is about `2.6e-11` per board, so `0` of `15` is the
  expected outcome, not a near miss.

So the constraint route is real but far too small a lever here: it changes a handful of cells and cannot
move a tail event whose input error is two orders of magnitude above the gate.

## 4. Components

| component | exact | scored | not scored | rate |
|---|---|---|---|---|
| exact board (all arms) | `0` | `15` | `0` | `0.000000` |
| visible queue tokens | `0` | `12` | `3` | `0.000000` |
| hold slot | `0` | `15` | `0` | `0.000000` |
| all three exact | `0` | `12` | `3` | `0.000000` |

The `3` unscored queue boards carry no observed queue token, exactly as in `docs/FULLPARSE_RESULT.md`.
Certified population, for comparison, is the pre-existing crossing read, **not re-decoded in this pass**:
board `0/28`, queue `0/25` (`3` not scored), hold `1/25` (`0.040000`), all-three `0/22` (`6` not
scored) - `docs/fullparse-read-r1.json`. The exact-decode arm is held-out only and makes no certified
claim.

## 5. What this settles

- **The failure is upstream of decoding.** A provably exact, provably valid decoder under the real
  generator constraint set does not buy one exact board at `88.5%` per-cell accuracy. The wall is the
  per-cell read, as `EXACTNESS_ARITHMETIC` section 4 said; this is now measured on the committed
  margins rather than simulated ones.
- **The constraint is not the unlocked lever.** Its whole effect is `9` cells and `0.352212` of
  objective across `15` boards.
- **No threshold, checkpoint, corpus, label or scoring definition moved**; no training; nothing pushed.

## 6. Rerun

```
.venv/Scripts/python.exe scripts/run_bounded.py --memory-mib 3072 --wall-seconds 900 --work-items 15 \
  --receipt runs/exact-decode-job-r8.json -- ".venv\\Scripts\\python.exe" \
  scripts/exact_decode.py --output runs/exact-decode/read-r8.json
```

Receipts: `runs/exact-decode-job-r8.json` (`passed`, exit `0`, `13.5` s, peak `529,743,872` B,
`git_dirty: false`, head `ccedb99`), `runs/exact-decode/read-r8.json`
(`sha256 93331f3b41444763...`). A second execution under the same command produced
`runs/exact-decode/read-r9.json` **byte-identically** (`sha256` equal). `runs/` is gitignored; the
figures above are the report's own.
