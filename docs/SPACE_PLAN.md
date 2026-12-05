# Space plan: what the tree holds and what the ceiling leaves

Status: **binding, 2026-11-17.** This is the disk plan required by the direction review and the
AGENTS space rule. The tree ceiling and the per-card retained-artifacts budget are stated once in
[COMPUTE.md](COMPUTE.md) section 2; this page records the measurement against them, and the tree
must never exceed the ceiling. Numbers below are from commands run in this pass.

## 1. Measured before

```
du -sb .   -> 36,276,931,289 bytes  (33.79 GiB apparent)
du -sh .   -> 35G                   (allocated)
du -sh runs .venv .venv-cuda docs
           -> 30G, 637M, 4.1G, 155M
```

`runs/` is the only large mutable area. Its weight files are reproducible artifacts; its
receipts, logs, scope/diagnosis JSON and frozen sources are evidence and are never deleted.

## 2. What was reclaimed

Ran the sanctioned operation, never a deletion:

```
.venv/Scripts/python.exe scripts/run_bounded.py --memory-mib 1024 --wall-seconds 1800 \
  --work-items 1 --receipt runs/space-audit-v3-r1-job.json -- \
  '.venv\Scripts\python.exe' tools/space_audit.py --root runs --apply \
  --output runs/space-audit-v3-r1.json
```

Result (`runs/space-audit-v3-r1.json`): 1,019 files considered, **9 duplicate files linked**,
**139,088,241 bytes (0.13 GiB)** reclaimed, 0 failures. Every path, byte and digest is
unchanged; only the inode is shared. Earlier phases had already reclaimed the large duplicate
checkpoint groups, so this pass found little left above the 8 MiB floor.

## 3. Measured after

```
du -sb .   -> 36,138,014,763 bytes  (33.66 GiB apparent)
du -sh .   -> 34G                   (allocated)
```

Headroom: **2,516,690,901 bytes (2.34 GiB) apparent**, and **2 GiB by `du -sh`** against the
ceiling stated in [COMPUTE.md](COMPUTE.md) section 2. The tree is under it on both measures.

## 4. How the next experiments fit

| card | retained budget | RAM / wall | fits? |
|---|---|---|---|
| EXP-001 corner probe | 0.6 GiB | <= 6 GiB, <= 2 h | yes, leaves >= 1.4 GiB |
| EXP-002 reader at GT corners | 1.0 GiB | <= 6 GiB, <= 4 h | yes, if EXP-001 is retired first (three snapshots each, no optimizer state) |
| EXP-003 procedural recovery | 0.2 GiB | <= 1 GiB, <= 30 min | yes, no weights |

Cards run sequentially under the hygiene rule in [COMPUTE.md](COMPUTE.md) section 2, and each
retires its predecessor's snapshots or keeps at most three. The live budget is therefore the largest single card (1.0 GiB), not the sum.
With 2 GiB allocated headroom the next experiment fits without further pruning and leaves at
least 1 GiB of safety.

If a future card cannot fit, the order of sacrifice is: (1) retire the previous card's
snapshots, keeping its receipts and logs; (2) hard-link any remaining duplicates at a lower
floor; (3) `.venv-cuda` (4.1 GiB) is the declared accelerator environment, not spare disk: it carries
CUDA-enabled torch and every GPU job uses it ([COMPUTE.md](COMPUTE.md)). Retiring it is the
owner's decision, not a space-audit action. Deleting `docs/evidence/`, receipts, logs or the read-path
artifacts is never an option.

## 5. What must survive

- `docs/evidence/` (frozen evidence and its manifest) and every receipt, log, scope and
  diagnosis JSON under `runs/`.
- The corpus gate artifact (`docs/corpus-v3-audit.json`) and the source needed to reproduce it.
- The inference/read path and the client zoo: they are the product and the generator of record.
- `.venv` and `.venv-cuda`: both are reused environments (CPU and accelerator), not caches.
  No third environment is created.

Weights and optimizer states are reproducible artifacts, not evidence. They are the only thing a
future space emergency may retire, and only after the run's receipts and identity are retained.



## 6. Measurement after EXP-022 (2026-11-21)

- **Before this pass:** `du -sh .` was `43G` against the `36` GiB ceiling, with `runs/` at `38,092`
  MB. The overrun predates EXP-022; the card added the last `~2.2` GiB of it.
- **Sanctioned hard-link audit:** `runs/space-audit-exp022-r1.json` (`passed`, `81.257` s) found
  `99` duplicate files; `du -sh .` fell to `37G`. No path, byte or digest changed, only the inode.
- **Retirements, both receipted per file with size and sha256:** `runs/space-retire-exp021-r1.json`
  (`22` rolling snapshot files, `1,019,055,747` B) and `runs/space-retire-exp022-r1.json` (`32`
  rolling snapshot files, `1,482,262,770` B). Only weights and optimizer states were removed; every
  `checkpoint` directory, receipt, log, ledger, `summary.json`, code archive and probe render is
  retained, as sections 2 and 5 require.
- **After:** `35.92` GiB by unique-inode accounting, `37G` by `du -sh` (which counts allocated
  clusters and shared blocks once). EXP-022 itself retains `0.711` GiB across six run directories.
- **Remaining large holders, for the next space pass and not touched here:** `runs/attempts` `5,652`
  MB, `runs/exp018-fit` and `runs/exp019-fit` (`787` MB each, still carrying their rolling
  snapshots), `runs/exp020-fit` `315` MB, and the `~250` MB `m*` experiment runs. The order of
  sacrifice in section 4 applies to them unchanged.



## 7. Measurement after EXP-023 (2026-11-21)

- **EXP-023 retained `0.1497` GiB (`160,725,911` B)**, inside its declared `<= 0.35` GiB: one
  `256`-step run, the profile and the read. Its rolling snapshots were retired after the read under
  `runs/space-retire-exp023-r1.json` (`12` files, `555,849,045` B, every file with its sha256).
  Every checkpoint directory, receipt, ledger, summary, code archive and probe is kept.
- **The tree was still `36.069` GiB unique, `69` MiB over the ceiling**, so the completed
  EXP-018/019/020 cards' rolling snapshots were retired under `runs/space-retire-018-020-r1.json`
  (`38` files, `1,760,186,744` B). Those runs keep their checkpoints, receipts and ledgers; EXP-020,
  which has no Result, loses its last saved state (step `192`) and keeps its ledgers.
- **After:** `35.465` GiB by unique apparent bytes and `35.80` GiB by `du --block-size=1`, both
  under the `36` GiB ceiling.



## 8. Measurement after EXP-024 (2026-11-21)

- **EXP-024 retained `0.1519` GiB (`163,118,213` B)**, inside its declared `<= 0.35` GiB: one
  `256`-step arm and its profile. Rolling snapshots were retired after the read under
  `runs/space-retire-exp024-r1.json` (`12` files, `555,849,045` B, every file with its sha256);
  every checkpoint, ledger, receipt, code archive and probe is kept.
- **The tree measures `35.617` GiB by unique apparent bytes and `35.96` GiB by
  `du --block-size=1`**, under the `36` GiB ceiling. No further retirement was needed this card.



## 9. Measurement after EXP-025 (2026-11-21)

- **Space was made before the arm.** The tree measured `35.96` GiB allocated against the `36` GiB
  ceiling while EXP-025 was priced at `0.40` GiB, so the pre-v4 pilot rolling snapshots were retired
  under `runs/space-retire-pilots-r1.json` (`128` files, `5.86` GB apparent, `2.5` GiB unique),
  taking the tree to `33.46` GiB before the pre-registration commit.
- **EXP-025 retained `0.1561` GiB (`167,635,145` B)**, inside its declared `<= 0.35` GiB, after
  `runs/space-retire-exp025-r1.json` (`20` files, `926,415,688` B, every file with its sha256).
  Every checkpoint, ledger, receipt, code archive and probe is kept.
- **After:** `33.273` GiB by unique apparent bytes and `33.62` GiB by `du --block-size=1`, under the
  `36` GiB ceiling with about `2.3` GiB of headroom.


## 10. Measurement after EXP-026 (2026-11-21)

- **No preparation retirement was needed.** After EXP-025 the tree measured `33.62` GiB allocated
  against the `36` GiB ceiling and EXP-026 was declared at `<= 0.35` GiB retained, so the arm ran
  inside the existing headroom and only its own rolling snapshots were retired after the read.
- **EXP-026 retained `0.1562` GiB (`167,726,002` B)**, inside its declared `<= 0.35` GiB, after
  `runs/space-retire-exp026-r1.json` (`20` files, `926,415,688` B, every file with its sha256).
  The retired total matches EXP-025's exactly because both arms wrote the same architecture on the
  same `128`-step schedule; the two sha256 sets are disjoint, so nothing was counted twice. Every
  checkpoint, ledger, receipt, code archive and probe is kept.
- **After:** `33.430` GiB by unique apparent bytes (`34.292` before the retirement) and
  `33.78` GiB by `du --block-size=1`, under the `36` GiB ceiling with about
  `2.2` GiB of headroom.


## 11. Measurement after EXP-027 (2026-11-21)

- **No space was made and none was needed.** EXP-027 is a read on the frozen EXP-026 checkpoint: no
  weights, no snapshots and no rendered images. It was declared at `<= 0.02` GiB and the tree had
  about `2.2` GiB of headroom, so the card ran inside the existing budget.
- **EXP-027 retained `45,026` B (`0.000042` GiB)** - the profile report, both read reports (the
  refused one is kept), the scored report and three job receipts. No retirement was performed.
- **After:** `33.430` GiB by unique apparent bytes and `33.78` GiB by `du --block-size=1`, under the
  `36` GiB ceiling with about `2.2` GiB of headroom.

## 12. Measurement after EXP-028 (2026-11-21)

- **No space was made and none was needed.** EXP-028 is a read on the frozen EXP-026 checkpoint:
  no weights, no snapshots and no rendered images. It was declared at `<= 0.02` GiB and the tree
  had about `2.5` GiB of headroom, so the card ran inside the existing budget.
- **EXP-028 retained `26,203` B (`0.000024` GiB)** - the profile report, both job receipts and the
  scored report. No retirement was performed.
- **After:** `33.430` GiB by unique apparent bytes and `33.52` GiB by `du --block-size=1`, under the
  `36` GiB ceiling with about `2.5` GiB of headroom.

## 13. Measurement after the 2026-12-04 space pass (EXP-128 state)

The tree had been over its line since section 12: every experiment from EXP-029 to EXP-128 kept its
rolling snapshots and no space pass ran, so the last recorded headroom was six weeks stale while 693
job receipts landed. This pass measured it, reclaimed it and recorded it.

- **Before:** `45.40` GiB apparent (`du -sb .`, this pass) and `46` GiB allocated (`du -sh .`).
  `runs/` alone was `40.39` GiB by unique apparent bytes, with `1,813` snapshot files summing to
  `48.90` GiB before hard links are counted once.
- **Sanctioned hard-link audit:** `runs/space-audit-v4-r1.json` (`passed`, `1,221` files considered,
  `23` duplicate files, `1,574,665,891` B = `1.467` GiB reclaimable), then applied as
  `runs/space-audit-v4-apply-r1.json` (`passed`, `16` files linked, `675,690,204` B); every path,
  byte and digest unchanged, only the inode shared.
- **Retirements, four receipted passes:** `runs/space-retire-v4-r1.json` (`36` runs, `188` files,
  `10,284,682,760` B), `-r2` (`19` runs, `76` files, `3,674,995,639` B), `-r3` (`3` runs, `12` files,
  `580,110,648` B) and `-r4` (`12` runs, `48` files, `2,320,438,730` B). Every file is listed with its
  bytes and sha256; only `training-snapshots/` was removed, and every selected run keeps its final
  `checkpoint`, `summary.json`, curve, ledgers, probes, code archive and every job receipt.
  `runs/exp044-base-fit` and `runs/exp044-d240-fit` are excluded because
  `scripts/exp072_snapshot_ladder.py` reads their snapshots at every retained point; recovery,
  stream and accumulation runs are excluded by name because a claim names them.
- **After, closed and re-measured:** `37,678,040,922` B apparent = `35.09` GiB, and `37,982,308,352` B
  allocated = `35.37` GiB (`du --block-size=1`), under the `36` GiB ceiling with `0.91` / `0.63` GiB
  of headroom (`976,664,742` / `672,397,312` B). This reading is taken with the pass's closing
  evidence and prose in place: the full suite's receipts - `runs/suite-space-handoff-r1..r6-job.json`
  (`memory_pressure`, exit `125`, host OS-commit pressure, no test failure seen), `-r7` (`failed`,
  exit `1`, a relative child path refused under V-030) and `-r8` (`passed`, exit `0`, `3,488` tests
  `OK`) - and the closing edits to this page, [CONTINUATION_STATE.md](CONTINUATION_STATE.md),
  [DIRECTION.md](DIRECTION.md) and [PLAN.md](PLAN.md).
- **What the headroom buys:** a docs-only change costs nothing; the next card must plan its own
  retirement before launch, because `0.63` GiB allocated is below the `1.5` GiB per-card ceiling in
  [COMPUTE.md](COMPUTE.md) section 2. The order of sacrifice is section 4's; this pass did not touch
  `runs/attempts` weights, and a later pass may extend retirement there.
- **Evidence kept:** every receipt, log, scope/diagnosis JSON and every `docs/evidence/` file. The
  selected runs' final checkpoints were not touched; only their rolling snapshot weights were.
