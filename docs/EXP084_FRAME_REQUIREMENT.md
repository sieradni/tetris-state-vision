# EXP-084 — void: the card's control contradicted its own interpolation

**Verdict `control-diverges`, `status: void`.** This pass publishes no `d_95` and is not evidence. It is
retained, unmodified, because a failed attempt is history: card `EXP-084` at `7db4709`; receipt
`runs/exp084-job-r1.json` (`passed`, exit `0`, `348.5` s, `git_dirty: false` at `7db4709`, `sha256
faa2e168…`); report `runs/exp084/report-r1.json` (`sha256 5e9e6670…`).

## 1. What happened

The card declared two things that cannot both hold: the displacement interpolation moves the lattice
**origin** while holding the basis `(u, v)` at the deterministic stage's, and the control required the
`t = 1` endpoint of that path to reproduce the **granted** lattice's exact rate. When the stage's basis
differs from the truth's, the endpoint is a different sampling, so the endpoint cannot reproduce the
granted read.

It did not: `98` of `446` boards exact at `t = 1`, against the `301` of `446` that `EXP-083` measured on
the same boards, the same read, the same seed. The control fired exactly as pre-registered and the pass is
void by its own rule. The defect is in the card's arithmetic, recorded as **V-312**; nothing in
`EXP-083` is affected, and no committed read moved.

## 2. What it does and does not tell us

**Not a result.** The `d_95` of `0.067` that this pass computed describes the endpoint of a path whose
endpoint is not the granted lattice; it is withdrawn and must not be cited.

**A diagnostic worth carrying to the re-issue, labelled as a diagnostic.** The pass did measure the
deterministic stage's own opening state on `446` census boards, as the distance of its origin from the
truth origin in cell units: **median `0.094` cells**, mean `1.659`, `p95` `9.988`, minimum `0.007`,
maximum `26.656`. By client the medians are `1.407` (`console_tv_v4`), `0.051` (`mobile_dark_v4`) and
`0.067` (`mobile_light_v4`). The opening-step exact rate was `34` of `446`.

That distribution is the opposite of a uniformly poor stage: on two of the three held-out clients the
deterministic stage already sits **inside** the quarter-cell tolerance `EXP-083` measured, and the mean
is carried by a tail that is more than an order of magnitude out. If `EXP-085` reproduces that shape on
its own metric, the frame's problem is **tail repair**, not uniform accuracy - which is a different
engineering object from the one the record has been describing, and a cheaper one.

**Superseded by** `EXP-085`, which interpolates origin, `u` and `v` together so that `t = 1` *is* the
granted lattice by construction and the same reproduction control becomes meaningful.
