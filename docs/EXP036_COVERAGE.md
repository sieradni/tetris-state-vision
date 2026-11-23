# EXP-036: the coverage product on the standing read is a null

**Verdict: `coverage-null`, shortfall `0.020000`.** The plan's ranked item after EXP-035 was the
coverage product - separate "wrong" from "not determined" by abstaining on the read's own label-free
confidence. Measured on the standing read (`0.847703` at the declared `0.0` crossing over the `15`
held-out boards), abstention does not improve it.

| floor (logits) | coverage | boards | pooled F1 at `0.0` | per-cell error | exact |
|---|---|---|---|---|---|
| `0.0` | `1.000000` | `15` | `0.847703` | `6.3000%` | `0` |
| `0.25` | `0.533333` | `8` | `0.833898` | `6.1250%` | `0` |
| `0.5` | `0.200000` | `3` | `0.866397` | `5.5000%` | `0` |
| `1.0` | `0.066667` | `1` | `0.925620` | `4.5000%` | `0` |
| `1.5` and above | `0.000000` | `0` | - | - | `0` |

The `0.0` floor is the identity gate and reproduces the standing read to `1e-9`. The curve then goes
the wrong way: dropping the flattest third of the boards *lowers* the read (`0.833898`), so the
confidence gap does not separate wrong boards from undetermined ones. The only point above the bar is
one board in fifteen at `6.7%` coverage, which is not a product claim.

- **Rule.** Confirmed only if a floor at `>= 0.60` retention reaches `0.867703` (`0.847703 + 0.02`).
  No floor does; the best eligible point is the full-coverage read itself, so the shortfall is the
  whole `0.02` floor.
- **What it settles.** The rank's last surviving argument - that the read can at least know when it is
  wrong - is not supported by its own logits. Coverage, structure and a learned canonicalizer have now
  all been measured against the standing read and none beats it, so `0.847703` remains the cited
  number and V-249's teacher-validity condition is closed on evidence rather than on a hope.
- **What it does not say.** Board-level abstention on *this* confidence is dead; a cell-level or
  model-based uncertainty is untested, and the one high-F1 board does not support a claim.
- **Next hypothesis.** The deterministic teacher's `2.612290`-cell error on the training mix is a
  per-client *basis* error (V-249), so the next card corrects the basis per client and admits itself
  against `docs/evidence/teacher-mix-v4.json`. Nothing else in the record has a measured, unaddressed
  defect behind it.

**Receipts.** `runs/exp036-read-r2-job.json` `passed`, exit `0`, `14.923` s child, clean head
`e365100`, `git_dirty: false`; the refused first attempt `runs/exp036-read-job.json` is kept
(V-254). Aggregate: [docs/evidence/exp036-coverage/result.json](evidence/exp036-coverage/result.json).
