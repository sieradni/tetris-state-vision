# EXP-080 - the certified instrument read, executed: `0` errors / `2,986` cells at the granted frame

**Status.** **Run and reproduced**, 2026-11-27, from a clean tree at head `694cd7a`. Receipt
`runs/exp080-certified-read-r3.json` (`sha256 2d58c902…`), job receipt
`runs/exp080-certified-read-r3-job.json` (`sha256 3c454c24…`), both written by
`scripts/run_bounded.py`; committed summary [certified-instrument-read-r1.json](certified-instrument-read-r1.json).

This is a **re-execution of a registered rule, not a new arm**: the rule is EXP-069's mirrored frame
admission, committed at `251985a` before any EXP-069 receipt, and the instrument is the committed
`scripts/regime_ghost_audit.py`. No card is opened because a card pre-registers a *new* quantity, and
this run measures the one already registered - its verdict is equality with the committed result. No
checkpoint, corpus, image, source or label was changed, no model was run, and nothing was fitted
beyond the head family the instrument already fits (one linear softmax, leave-one-ancestry-group out,
uniform weights).

## 1. The reading taken, in one sentence

**The certified instrument read is the fixed locked-cell read over the `2,986`-cell anchored population
with the granted frame supplied per cell and scored as errors and exact boards - an instrument and a
teacher, never a product frame** ([FRAME_ADMISSIBILITY.md](FRAME_ADMISSIBILITY.md) section 2).

That is the reading the frame and the instrument definitions give, and it is the *cheapest* admissible
one: no fit, no new head, no capture, `633.4` s of wall clock under contention and `570` MB peak, on
artifacts that were already frozen.

## 2. The command, and two launches it refused

```
.venv/Scripts/python.exe scripts/run_bounded.py --memory-mib 1200 --wall-seconds 900 \
  --work-items 28 --receipt runs/exp080-certified-read-r3-job.json -- \
  "C:\Users\micha\Code\tetris-state-vision\.venv\Scripts\python.exe" \
  scripts/regime_ghost_audit.py --output runs/exp080-certified-read-r3.json
```

Declared before launch: `1,200` MiB commit ceiling, `900` s wall, `28` work items, one CPU thread, no
accelerator. Measured: `633.423` s, exit `0`, peak job commit `569,847,808` B, `status: passed`,
`git_dirty: false`, head `694cd7a`.

Two earlier launches were refused and are retained as attempts, not evidence: the first because a
relative child executable used forward slashes (V-030's guard), the second because a receipt path
exists and receipts open exclusively. The second attempt's supervisor was killed by a tool timeout
while the host was running the neighbouring `tetrguide` eval sweep; it wrote no output. The third
launch redirected output to a log and survived, at `633` s against the instrument's `53.6` s nominal -
the same audit on a contended host, with identical inputs.

## 3. The result

| quantity | value |
| --- | --- |
| **certified read, granted frame** | **`0` errors / `2,986` cells, `28` of `28` exact boards** |
| false positives / false negatives | `0` / `0` |
| admitted cells (mirrored rule) | `3`, all `gain`, `0` overlapping the ghost admission |
| no board regressed | `true` |
| fixed read, strict stage patch | `7` errors, `25` exact |
| fixed read, stage lattice | `32` errors, `24` exact |
| fixed read, granted lattice without the admission | `16` errors, `19` exact |
| head on the granted frame (strict) | `8` locked-cell errors, `23` exact, `21` joint exact |
| ghost-bearing stratum | `11` boards, `1,199` cells, `0` errors, `11` exact |
| ghost-free stratum | `17` boards, `1,787` cells, `0` errors, `17` exact |

The two strata sum to the population (`1,199 + 1,787 = 2,986` cells, `11 + 17 = 28` boards), so the
zero is not carried by one client family.

## 4. Reproduction against the committed result

`runs/regime-ghost-r20.json` is the committed EXP-069 read. Every **measured** field agrees:

- `features_match: 28`, maximum absolute fixed-logit difference `4.98282851424392e-07`;
- stage mean displacement `0.329292` cells; true-operating `309` TP / `16` FP / `0` FN;
- `0` / `2,986`, `28` / `28`, `7` strict, `32` stage, `8`/`23`/`21` head - all identical.

Six differences exist and all are prose or additions, none is a measurement: the `question` and
`scope` strings (the current revision carries EXP-070's sentence), the `stratum` block and its gated
`verdict.stratum` (EXP-070's split), the `registration` block (EXP-070's recovered-frame arm), and the
self-recorded digest of `scripts/regime_ghost_audit.py` (`190d80ac…` -> `2ae52f63…`) by exactly those
text and block additions. That digest move is recorded here as the record requires: the *artifacts*
keep their digests, and this run carries its own.

## 5. The frame boundary, measured in the same run

The same instrument now also scores the accepted read with a **label-free recovered frame** - the
committed detector's box translated over a declared origin grid, scored by the unchanged
`box_search.score_box`:

| frame | mean displacement | read |
| --- | --- | --- |
| granted (truth lattice) | `0` by construction | `0` errors, `28` exact |
| deterministic stage | `0.329292` cells | `7` strict errors, `25` exact |
| **recovered from pixels** | **`1.911356` cells** | **`2` errors, `27` exact** |
| wrong-convention control | `1.216648` cells | fails its own gate |

`15` of `28` boards worsen by more than a quarter cell, the arm's own checks fail
(`mean_below_015`, `big_boards_within_050`, `no_board_worse`, `read_at_recovered_frame`), and its
registered prediction is missed on six of seven readings. Verdict in the receipt: `kill: true`,
`accepted: false`.

**That is the frame statement in executable form:** the certification survives at the granted frame
and does not survive a frame a product could compute. It is not a new result - it is the
`0` / `2,986` result reproduced beside the reason it cannot be shipped, in one artifact and one pass.

## 6. The structural wall, stated as a claim on the record's results

**Claim.** No pointwise read-out over this checkpoint's logits can reach the release gate, and the
certified zero is not an exception to that - it is what the gate looks like when the frame is handed
in with the labels.

1. **The floor is measured, not argued.** The union of every pointwise rule the record has fitted is
   wrong on `2.300%` of cells with the frame granted - `26.417x` EXP-049's `0.000870657` support
   requirement, and an implied `(1-e)^200` exact-board probability of `0.009526`
   ([EXP075_WALL_RECEIPT.md](EXP075_WALL_RECEIPT.md), rows for union per-cell error, ratio and
   probability).
2. **The head is saturated at that floor.** With the labels choosing the threshold, the checkpoint's
   own head admits at most `0.862637` F1 (`0.05` per-cell error), a margin of `0.005066` under the
   `0.867703` bar (EXP-040).
3. **The pixel instrument is the only thing that clears it:** `0.974763` F1 at `0.54%` per-cell error
   (M48), i.e. the information exists and the learned read does not reach it.
4. **Exactness needs `0.026%` per-cell error** (EXACTNESS_ARITHMETIC section 1) - two orders below the
   floor at (1), and below the zero this receipt certifies only by being *given* the frame.
5. **The certified read is instrumented by the frame, per its own definition** (section 1 above), and
   section 5 measures what happens without it: `2` errors, `27` exact.

## 7. What this does not claim

- **Not a product frame.** The granted frame is label-derived; section 5 shows the read degrades when a
  computable frame replaces it. [FRAME_ADMISSIBILITY.md](FRAME_ADMISSIBILITY.md) still records that no
  admissible product frame exists.
- **Not a real-domain result.** The population is the training generator mix, `28` boards, `12`
  ancestry groups, head fitted leave-one-group out; every number here is a diagnostic on synthetic
  boards. No capture was read, copied or permissioned; `0` of `166` remain `draft`.
- **Not a new lever.** Nothing was fitted beyond the instrument's committed head family, no
  `occupancy_*` flag exists, no threshold was chosen, and the column-profile head was not built.
- **Not a claim that the reader is finished.** It says what is certified and at which frame.

## 8. Reproduce it

```
.venv/Scripts/python.exe - <<'EOF'
import hashlib, json
for p in ("runs/exp080-certified-read-r3.json", "runs/exp080-certified-read-r3-job.json"):
    print(p, hashlib.sha256(open(p, "rb").read()).hexdigest())
d = json.load(open("runs/exp080-certified-read-r3.json"))
print(d["status"], d["mirror"]["combined_read"]["errors"], d["mirror"]["combined_read"]["exact"])
EOF
```

and re-run the command in section 2 into fresh receipt names. The instrument is deterministic on its
inputs; the two strata, the frame-boundary block and the wall arithmetic in
[certified-instrument-read-r1.json](certified-instrument-read-r1.json) are read from that report.

## 9. What changes for the plan

The synthetic line now closes on an **executed receipt** rather than on an analysis: the only read the
record certifies is certified again at this head, and the same artifact carries the reason it is an
instrument. Two consecutive passes have now spent their conclusions without a new measurement
([REISSUE_REPRICING.md](REISSUE_REPRICING.md)); this one spends a measurement instead.

- The **next step inside the synthetic corpus** is still the per-column stack-profile card, priced at
  one fit and one gate, and still predicted null by structure
  ([REISSUE_REPRICING.md](REISSUE_REPRICING.md) section 6).
- The **next step that adds information** is the `166` captures, and that is the owner's.
- If neither is taken, the honest deliverable is the wall of section 6 plus this certified read,
  reported as a capability with its frame attached - which is what [PLAN.md](PLAN.md) section 4b says
  the fallback is.
