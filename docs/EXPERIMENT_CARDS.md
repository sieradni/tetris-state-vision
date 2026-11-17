# Pre-registered experiment cards

Status: **binding, 2026-11-17.** Every run admitted under [DIRECTION.md](DIRECTION.md) section 2
needs a card here before its receipt exists. A card states the deciding population, the admission
conditions, a numeric kill criterion, the cheapest instrument, the cost and the retained disk
budget. `tests/test_workflow_contract.py` fails if a card loses a field or its kill stops being
numeric. Cards are not edited after a run; a re-run gets a new card and names the one it replaces.

## EXP-001 - learned corner probe on held-out clients

- Population: P1, the 328 affine cases the committed sampler actually labels held out: 288 development + 40 audit-held-out, all from the 3 development clients (`heldout_handheld_1bit`, `heldout_custom_same`, `heldout_mobile_dark`), seed 20261026, three views per group. The 5 review configs are audit-only and unadmitted; they are not model-claim cases. The corner metric is scored on the 326 cases with all four corners in frame; the 2 cropped `heldout_custom_same` cases are coverage failures and are never dropped silently ([CORNER_AUDIT.md](CORNER_AUDIT.md)). Population amended 2026-11-17 before any EXP-001 run; P0 is a diagnostic only.
- Admission: the existing `ImageEncoder` stem in its declared pilot configuration (`widths=(16,32,64,96)`, `dimension=64`, 4 heads, 2 residual stages; 434,272 encoder parameters), plus a new 8-number linear corner head on the board token, trained from scratch on synthetic corner targets only. The head bias is initialized to the mean visible training corner (data-derived; no P1). No occupancy/type heads, no detector, no hand threshold/edge/inset rule, no new flag; the read path keeps the DIRECTION section 3 prohibition. No audit-only case enters the score. Pre-run amendment 2026-11-17: the pilot stem is the existing declared stem chosen to fit the card's CPU cost; no EXP-001 result existed when this was fixed.
- Metric: per-case four corner errors in cells, each Euclidean pixel error divided by the case's `appearance.effective_cell` (the audit's scale); the primary summary is mean and 95th percentile over the 1,304 corner errors of the 326 scored cases; per-case means and per-client/split summaries are reported.
- Kill: mechanism 1 (direct quad regression) fails if, on **either** seed (`20261026`, `20261027`), mean corner error **> 0.25 cell** or 95th-percentile error **> 0.40 cell**. Pass requires **both** seeds to meet both bars. This card runs mechanism 1 only: a fail requires the render-and-compare second mechanism (a new EXP-001b card) before learned canonicalization is retired; a pass unblocks EXP-002. EXP-002 is not started in the fail case.
- Cheapest instrument: this card is the instrument - corner error needs no reader and no state labels beyond the generator's own geometry.
- Cost: 4,096 optimizer updates per seed, two seeds, batch 1, <= 2 GiB peak, <= 1 h wall each, CPU only.
- Disk: <= 0.6 GiB retained (two final weight snapshots, no optimizer state; logs); declared against the headroom in [SPACE_PLAN.md](SPACE_PLAN.md).
- Decision: pass unblocks EXP-002; fail means mechanism 1 failed and a second mechanism is required; no retirement from this card alone.

**Result (2026-11-17, fail, mechanism 1).** Both seeds ran 4,096 updates on the 288 synthetic training cases and scored exactly the 326 fully corner-visible P1 cases (1,304 corner values per seed; the 2 cropped custom-skin cases remain separate coverage failures). Seed `20261026`: mean **2.672281 cells**, p95 **6.573999**; seed `20261027`: mean **3.391933**, p95 **7.573947**. Pooled: mean **3.032107**, p95 **7.218401**, max 16.211193. Both seeds miss both bars. All three held-out clients miss the mean bar on both seeds; the 1-bit handheld client is worst (5.2740/6.7049 mean), while the custom-skin client is closest (0.7606/0.8171). The audit-held-out split does not rescue it (2.6003/3.7951 mean).

The mechanism is therefore **failed**, not retired: the pre-registered consequence is the render-and-compare second mechanism (new EXP-001b card) before any final B verdict. **EXP-002 has not been started** and remains blocked. The result is not comparable to the occupancy F1 references (true lattice `0.974763`, predicted lattice `0.037152`, learned head `0.439024`) or to M55 hand geometry (`0.329300` mean, `2/28` over threshold); those measure different quantities and populations. Receipt: [exp001-corner-probe.json](exp001-corner-probe.json); narrative: [EXP001_CORNER_PROBE.md](EXP001_CORNER_PROBE.md).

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
