# The `60`-artifact re-issue is a price, not a barrier - repricing the new-target path

**Status.** Analysis, no run. This page reads the committed tree and its own history and claims no
measurement: every number and digest below is quoted from a file or a commit beside it. It amends one
**cost** statement - EXP-076 section 3 and the direction addenda thirty and thirty-one that repeat it -
and leaves every deciding figure, gate, refusal and wall untouched.

## 1. The claim being priced

EXP-076 section 3 ends the objective candidate like this:

> What remains is a genuinely new predicted quantity ... That is not a flag: it is a new head or tap in
> `src/tetris_vision/model.py`, and that file is a frozen execution source for this record's evidence.
> `60` of the `106` committed aggregates under `docs/evidence/` cite it ... That is a re-issue pass over
> `60` artifacts in `14` groups, and it is its own task with its own receipts.

Addendum thirty repeats the price ("the rule requires a re-issue pass over those `60` artifacts"), and
addendum thirty-one keeps it as one of the two remaining owner decisions. It is the only stated blocker
on the last synthetic path, so its size decides whether that path is worth taking at all.

## 2. What the executable contract actually pins

The tree enforces three things, and they have different scopes:

| mechanism | file | what it pins | consequence of a source change |
| --- | --- | --- | --- |
| frozen evidence manifest | `docs/frozen-evidence-manifest.json` - `308` directories, `25` root files, `frozen-evidence-manifest/1` | sha256 of every file **inside** `docs/evidence` | closed artifacts are immutable; the manifest holds **no source reference at all** |
| live catalogue allowance | `docs/catalogue-allowances.json` | `live` equals the digest of `src/tetris_vision/**/*.py` + `source_snapshot.SCRIPTS` + `pyproject.toml`/`uv.lock` | one value moves, with a `reason` a human writes; `covers` names the experiments whose cards keep the digest they ran under |
| card pins | `tests/test_reader_trial_021.py`, `tests/test_reader_trial_022.py`, `tests/test_reader_appearance_028.py` | each card keeps its historical digest string, and `live == allowance["live"]` | only the allowance needs editing |

No check compares a closed artifact's `catalogue_sha256` to `live`. `tools/check_frozen_evidence.py`
verifies the evidence files' own bytes and nothing about sources. The manifest is the only thing that
makes an artifact immutable, and it is byte-scoped to the evidence tree.

## 3. What the practice has been, twice

- `4fd8d9f` ("Register EXP-078 and build the default-off local-evidence read path") changed
  `src/tetris_vision/model.py` (`+42`), `src/tetris_vision/losses.py` (`+11`) and
  `scripts/train_m2_stream.py` (`+20`), added `tests/test_cell_evidence.py` (`+140`), and touched **no**
  file under `docs/evidence/`. The allowance records the move from `d2bd26a3` and states that "every
  closed card keeps the digest it ran under".
- EXP-079 then moved `live` from `8a471117` to `97bbe4ec` for its own harness change, with its control
  read reproducing `0.756720` at the stage lattice and `0.797222` at the granted one to the digit. Again
  no evidence file was re-issued.

So the operative rule, as executed by the two most recent source-moving commits, is the reasoned
allowance. It is not 60 re-issues, and it was never run as 60 re-issues.

## 4. What survives of the re-issue rule

Everything the rule exists to protect:

1. **A closed artifact is never modified.** `frozen-evidence-manifest` enforces it file by file, and
   `4fd8d9f`/EXP-079 honoured it.
2. **A digest is never hand-edited into an old artifact**, and old revisions are never re-derived into
   the artifact that carried them (AGENTS.md, provenance rule).
3. **A new card may not cite an old artifact as its own receipt.** Its receipts are produced under the
   digest current at its own head.

What does not survive is the *inference* that a new head must first re-issue `60` artifacts. A new
card's evidence does not exist yet; when it is produced it cites the new catalogue, so there is nothing
to repoint. The re-issue rule applies where a live claim depends on an artifact produced by a different
source - and no live claim here does: every closed card is quoted as history, under the digest it ran
under, which is exactly what the allowance's `reason` says.

## 5. The price of the profile card, corrected

| item | recorded price | source |
| --- | --- | --- |
| matched `240`-wide, `1,024`-step v4-native fit | `1,899.2` s | EXP-044 receipt, quoted in EXP-076 section 3 |
| snapshots at `--checkpoint-every 384` | `122` MiB each (V-279) | EXP-076 section 3 |
| ghost gate | `660`-`765` s this session | EXP-076 section 3 |
| catalogue allowance | one entry with its `reason` | `docs/catalogue-allowances.json`, EXP-078 precedent |
| re-issue pass | **not required** | this page, sections 2-4 |

The disk precondition is real and unchanged: `tools/space_audit.py` reports `1.467` GiB reclaimable
over `1,212` files with `applied: false`, and it must run with `--apply` before three snapshots are
written. That is an ordinary housekeeping step, not a research decision.

Reproduce the check, from the checkout root:

```
.venv/Scripts/python.exe - <<'EOF'
import json
m = json.load(open('docs/frozen-evidence-manifest.json'))
print(m['format'], len(m['directories']), 'dirs', len(m['root_files']), 'root files')
print([k for k in m if 'src' in str(k).lower()])          # [] - no source reference
a = json.load(open('docs/catalogue-allowances.json'))
print(sorted(a), a['live'][:12], a['covers'])              # live + covers + reason
EOF
git show --stat 4fd8d9f | head -20                           # model.py moved, no docs/evidence
.venv/Scripts/python.exe tools/space_audit.py                # 1.467 GiB reclaimable, applied false
```

## 6. Verdict

**The blocker on the last synthetic path is a pricing error, not a rule.** The record can admit the
per-column stack-profile card the way it admitted EXP-078: card first with a numeric rule committed
before any receipt, a head that is default-off and adds no tensor, parameter or draw when off, one
catalogue allowance entry carrying the reason, and the card's own receipts and gate. Nothing about the
wall at `26.417x`, the certified `0/2,986` read, the granted-frame dependency or any refusal changes.

**Value, not just price.** Cheapness is not information. A per-column height is the count of filled
cells in that column - a deterministic function of the occupancy label - so supervising a profile head
adds no label the read does not already see. EXP-076 section 3 refused the loss-only variant on exactly
that ground ("a column-mean match ... is already inside the BCE bias"), and the head variant changes
the parameterisation, not the information: it is a **generalization bet** (a monotone structural
constraint could denoise), not an information gain. The record's three structural results lean against
that bet - structured decoding null (EXP-035, `0` exact boards in every arm), per-board refinement
refused (EXP-038, predicted `3.993308` against a `1.685133` measured mean), self-consistency selection
refused (EXP-039, `0.847703` -> `0.663732`). So the corrected price makes the card **affordable, not
promising**: it is worth one fit only if the owner wants the structural-constraint hypothesis closed on
measurement, and its prediction must be registered as a structural bet before any receipt. The only
path that adds *information* is the `166` captures, and that remains the owner's decision.

**One choice is left with the owner.** If the owner prefers the stricter reading of AGENTS.md - that a
source move obliges the `60`-artifact pass even where no check requires it - the pass remains available
and this page does not forbid it. What this page establishes is narrower and sufficient for planning:
the tree does not require it, no test detects its absence, and the two source-moving commits since
EXP-076 paid one allowance entry instead.

## 7. What this does not license

- **No head without a card.** This page writes no card and no code; it prices one.
- **No reopening of the structural route.** EXP-077's refusal stands: the column *tap* is a read-out and
  it is measured and refused (`0.744620` against `0.756720`). The profile is a *target*, which is what
  EXP-076's candidate 2 named, and it must be scored as one.
- **No product claim.** [FRAME_ADMISSIBILITY.md](FRAME_ADMISSIBILITY.md) still records that no
  admissible product frame exists; a lower per-cell error at the granted frame is a capability, not a
  frame.
- **No re-reading of committed logs, no re-tuning of a refused arm, no release or held-out claim.**

## 8. Where this page sits

- Amends [EXP076_BLOCKED.md](EXP076_BLOCKED.md) section 3's cost sentence, and through it direction
  addenda thirty and thirty-one. The two refusals in EXP-076 (P3, and the objective candidate as then
  priced) stand as written; only the price of the second changes.
- Recorded as [DIRECTION.md](DIRECTION.md) addendum thirty-five.
- Reprices option 1 in [FRAME_ADMISSIBILITY.md](FRAME_ADMISSIBILITY.md) section 6, which listed "the
  re-issue's receipts" as part of that option's cost.
- Indexed in the top checkpoint of [CONTINUATION_STATE.md](CONTINUATION_STATE.md) and in
  [PLAN.md](PLAN.md) section 2.
