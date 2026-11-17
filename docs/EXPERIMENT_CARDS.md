# Pre-registered experiment cards

Status: **binding, 2026-11-17.** Every run admitted under [DIRECTION.md](DIRECTION.md) section 2
needs a card here before its receipt exists. A card states the deciding population, the admission
conditions, a numeric kill criterion, the cheapest instrument, the cost and the retained disk
budget. `tests/test_workflow_contract.py` fails if a card loses a field or its kill stops being
numeric. Cards are not edited after a run; a re-run gets a new card and names the one it replaces.

## EXP-001 - learned corner probe on held-out clients

- Population: P1, the 328 affine cases the committed sampler actually labels held out: 288 development + 40 audit-held-out, all from the 3 development clients (`heldout_handheld_1bit`, `heldout_custom_same`, `heldout_mobile_dark`), seed 20261026, three views per group. The 5 review configs are audit-only and unadmitted; they are not model-claim cases. The corner metric is scored on the 326 cases with all four corners in frame; the 2 cropped `heldout_custom_same` cases are coverage failures and are never dropped silently ([CORNER_AUDIT.md](CORNER_AUDIT.md)). Population amended 2026-11-17 before any EXP-001 run; P0 is a diagnostic only.
- Admission: a quad head on the existing stem, synthetic corner ground truth from the generator, photometric and warp-back cycle terms, no hand-written edge/anchor/inset rule, no new flag; the read path keeps the DIRECTION section 3 prohibition. No audit-only case enters the score.
- Kill: mean corner error **> 0.25 cell** on P1 after two independent mechanisms (direct regression, then render-and-compare refinement); the 0.10-0.25 band buys exactly one more mechanism, not a pass. Secondary kill: 95th-percentile error **> 0.40 cell**.
- Cheapest instrument: this card is the instrument - corner error needs no reader and no state labels beyond the generator's own geometry.
- Cost: 4,096 updates, two seeds, <= 6 GiB peak, <= 2 h wall each, CPU only.
- Disk: <= 0.6 GiB retained (three snapshots, no optimizer state); declared against the headroom in [SPACE_PLAN.md](SPACE_PLAN.md).
- Decision: pass starts EXP-002; kill retires learned canonicalization after a second mechanism.

## EXP-002 - cell reader at ground-truth corners

- Population: P1, same 328 cases; the corners come from the generator, so the card measures the reader alone. The 326 fully visible cases are scored; the 2 cropped cases are coverage failures and, if non-empty, count as exact failures against the full P1 denominator. The exact success band therefore has to be met on the scored subset with enough margin to absorb them.
- Admission: 10x20 coordinate queries over the canonical raster, occupancy/type/visibility heads, `unknown` as a class, the standing paired-raster equivalence test in the suite.
- Kill: cell occupancy F1 **< 0.90** on P1, or exact non-empty board rate **< 0.70** at ground-truth corners. Success band: F1 >= 0.95 and exact rate >= 0.95.
- Cheapest instrument: ground-truth corners isolate the reader; no canonicalizer training is charged to this card.
- Cost: 8,192 updates, two seeds, <= 6 GiB peak, <= 4 h wall each.
- Disk: <= 1.0 GiB retained (three snapshots, no optimizer state).
- Decision: pass admits the full reader (EXP-001 + EXP-002 stack); kill sends the effort to EXP-003 and the coverage product.

## EXP-003 - procedural renderer oracle-start recovery

- Population: 32 held-out client cases with a non-empty stack, drawn from P1.
- Admission: the existing procedural corpus-v3 renderer only; the true state is perturbed by one cell and one wrong piece; no training and no learned renderer.
- Kill: recovery **< 90%** of cells, or residual ranking of the true state against a wrong state **AUC < 0.90**, or more than **2 s** per capture on the declared CPU. Success: recovery >= 95% and AUC >= 0.90.
- Cheapest instrument: no learned component is trained; this is the cheapest possible read of whether render-and-compare can identify a discrete state under client variation.
- Cost: one bounded diagnostic, <= 1 GiB peak, <= 30 min.
- Disk: <= 0.2 GiB retained (report, logs, no weights).
- Decision: pass makes render-and-compare the refiner and abstention signal for B; kill ends the learned-renderer plan before it is commissioned.

## EXP-004 - TENT-style adaptation on the 166 captures (deferred)

- Population: the 166 unlabelled captures for adaptation; P1 for the before/after negative-transfer check. No real accuracy is claimed because no real labels exist.
- Admission: a checkpoint that already passes EXP-002; adaptation limited to affine modulation and batch statistics for 100 steps; no real labels and no pseudo-label threshold added to the read path.
- Kill: held-out synthetic exact-board rate falls by **> 0.02**, or the pre-registered consistency metric improves by **< 0.02**, or calibration ECE worsens by **> 0.02**.
- Cheapest instrument: P1 before/after plus the consistency residual on the 166 captures; this cannot certify real accuracy, only negative transfer and consistency.
- Cost: <= 30 min, <= 4 GiB peak.
- Disk: <= 0.3 GiB retained.
- Decision: only runs after EXP-002 passes; kill means the transfer layer is abandoned, not retuned.
