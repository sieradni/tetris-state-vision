"""EXP-144: is the frame split a measurable calibration mechanism, and can one shippable read hold both frames?

EXP-143 banked the truth-target refit at the shipped frame (`0.540030`/`0.534399`/`0.532207` against the
shipped head's `0.455638`, an effect about ten times the `0.007824` seed spread) and refused it at the exact
frame (`0.470291`/`0.455766`/`0.455776` against `0.522488`, losing `0.052197`/`0.066722`/`0.066712` there in
all three draws). No tested form held both frames. This card asks whether that split is caused by a
mechanism inside the deployable pipeline, and whether mixing the fit across the two pixel placements buys a
head that keeps the shipped-frame gain and does not lose the granted lattice.

The frame the read-out ships at is the **shipped frame** - the checkpoint's own placement, with `lattice`
left `None`. The exact frame is a diagnostic: it grants the renderer's own lattice, which no deployment can
know (EXP-135 leaves every registered arm at `0` exact boards, and no arm reaches the `5%` per-cell error a
lattice estimate would need). So the exact-frame half of every claim here is a robustness demand on one
shipped map, never a second shipping frame.

Three candidate mechanisms sit inside the deployable envelope, and the card fixes one arms-facing prediction
for each before the run:

1. **Fit-frame calibration (the hypothesis under test).** The truth refit's coefficients are fitted against
   pixels drawn at the shipped lattice, so they encode that placement's residual tone; when the same board
   is sampled at the granted lattice the score distribution moves and a fixed `logit > 0` crossing lands
   wrong. If that is the mechanism, a head fitted on the **union of both placements of the same `540`
   boards with the same truth labels** must both keep the shipped-frame gain and recover the exact frame.
   The rival is that the split is the pixel data itself - EXP-136 measured `fourwide`'s exact-frame cells
   holding `0.64` grey levels of spread against `1.03` empty, so no linear map on those features can read
   them - and then mixing cannot move `fourwide` at the exact frame however it is fitted.
2. **The standardised fit and the V-365 un-standardising install.** The installed map is
   `(w/sd) . x + (b - mean . (w/sd))`, so the fit's penalty is a *scale-weighted* ridge on the raw
   coefficients (`lambda/sd^2` per feature) rather than a uniform one. If that convention is the mechanism,
   fitting the identical design with the penalty on the raw coefficients instead must move the read-out by
   more than the programme's `0.020` floor. The prediction that excludes it is that the two conventions
   agree to within `0.020` at both frames.
3. **The linear-cell logit geometry.** A cell's score is linear in its own `64` features and the crossing is
   plain `logit > 0`; nothing per-column, per-board or thresholded enters. That geometry is held fixed in
   every arm - it is what makes the arms comparable, not a variable here - and the card states that a repair
   needing anything outside it (a fitted threshold, a per-board offset, anything derived from the projection
   or the exact constraint at inference) is a refusal, not an option.

Arms, all on the checkpoint's own `Linear(64, 1)` occupancy head, cell view only from the frozen forward
pass on a board's own pixels, `540` fit boards, plain `logit > 0`, no threshold, no per-board adjustment, no
column offset:

- `truth`  - standardised design, shipped-frame patches, truth target. EXP-143's arm, and the gate.
- `raw`    - the same design with **no standardisation anywhere** and the penalty on the raw coefficients.
- `mixed`  - standardised design over the union of the shipped-frame and exact-frame rows of the same boards,
             same labels.
- `structural` - standardised design, shipped-frame patches, the head's own constrained decisions. Carried so
             target-loss and head-imitation stay separated at this read-out.

Seed definition, aggregation and the `0.020` floor are EXP-143's, unchanged: the seed varies the fit-data
draw only (`600000 + 20000*s + client_index*1000 + index`, `s` in `{0, 1, 2}`, `index < 180`), the `120`
held-out boards at `700000 + client_index*1000 + index` are identical in every seed, and a claim is met only
if **all three seeds** clear **every** component at **every** frame it names.
"""
from __future__ import annotations

import argparse
import json
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))
from tetris_vision.clients_v4 import REAL_MATCH_CLIENTS_V4
from tetris_vision.play import simulate
from tetris_vision.render_v4 import render_case_v4
from tetris_vision.runtime import ImageParser
from tetris_vision.state import Lattice
from exp135_head_at_frame import ARCHETYPE_ORDER, f1, lattice_dict, truth_grid
from exp138_refusal_rule import constrained, json_ready
from exp139_surface_distillation import Features, fit_logistic
from exp141_column_context import design

RULED = ("own", "truth")
BOARDS = 40
BUDGET = 180
SEEDS = (0, 1, 2)
SEED_OFFSET = 20000
ARMS = ("truth", "raw", "mixed", "structural")
BAR = {"seeds": SEEDS,
       "margin": 0.020,
       "ships_at": ("the shipped frame - the checkpoint's own placement, `lattice=None`; the exact frame is a"
                    " granted-lattice diagnostic that no deployment can compute, so it is a robustness"
                    " demand on one shipped map and never a second shipping frame"),
       "seed_definition": ("fit-data draw: training boards at 600000+20000*s+client_index*1000+index,"
                           " index < 180, for s in {0,1,2}; the 120 held-out boards at"
                           " 700000+client_index*1000+index are identical in every seed, and the fitter is"
                           " deterministic Newton from zero, so nothing else varies"),
       "aggregation": ("a claim is met only if all three seeds clear every component at every frame it"
                       " names; the worst seed decides and no statistic is averaged across seeds or frames"),
       "own": {"base_pooled": 0.4556379977009091, "base_board_median": 0.39801980198019804,
               "base_client_median": {"realmatch_fourtris": 0.44047619047619047,
                                      "realmatch_fourwide": 0.3496131042106321,
                                      "realmatch_blueprint": 0.5030120481927711},
               "projection_pooled": 0.5043896321070235, "projection_board_median": 0.455229,
               "projection_client_median": {"realmatch_fourtris": 0.448916,
                                            "realmatch_fourwide": 0.404819,
                                            "realmatch_blueprint": 0.565256}},
       "truth": {"base_pooled": 0.5224876680530032, "base_board_median": 0.577352,
                 "base_client_median": {"realmatch_fourtris": 0.676475,
                                        "realmatch_fourwide": 0.061072,
                                        "realmatch_blueprint": 0.670913},
                 "projection_pooled": 0.5562048133108844, "projection_board_median": 0.605153,
                 "projection_client_median": {"realmatch_fourtris": 0.683709,
                                              "realmatch_fourwide": 0.138119,
                                              "realmatch_blueprint": 0.671282}},
       "prior": {"exp143_truth_own": {0: 0.5400303927057506, 1: 0.5343989453736508,
                                      2: 0.5322066326530612},
                 "exp143_truth_truth": {0: 0.47029055056277813, 1: 0.4557660474526393,
                                        2: 0.45577617328519854},
                 "exp143_truth_own_board_median": {0: 0.6165158371040723, 1: 0.6048256285482563,
                                                   2: 0.6141439205955335},
                 "exp143_truth_truth_board_median": {0: 0.5378151260504203, 1: 0.5333333333333333,
                                                     2: 0.5346370143149284},
                 "exp143_truth_truth_fourwide": {0: 0.223801, 1: 0.143945, 2: 0.159397},
                 "exp143_structural_own": {0: 0.4861244019138756, 1: 0.48924336236750965,
                                           2: 0.48691948894747517},
                 "exp143_structural_truth": {0: 0.5347690449833954, 1: 0.5283168316831683,
                                             2: 0.5240516229956981}},
       "note": ("every threshold is a committed prior figure plus the programme's `0.020` claim floor: the"
                " shipped head and the projection from EXP-135/EXP-138, the refit figures from EXP-143's"
                " three-draw block, and the seed-0 gate reproduces EXP-143's arms at `1e-6` so the probe"
                " runs on that same instrument")}


def git_state():
    head = subprocess.run(["git", "rev-parse", "HEAD"], cwd=ROOT, capture_output=True, text=True)
    status = subprocess.run(["git", "status", "--porcelain"], cwd=ROOT, capture_output=True, text=True)
    return {"head": head.stdout.strip() or None, "dirty": bool(status.stdout.strip())}


def pooled_f1(pairs):
    return float(f1(np.concatenate([truth for truth, _ in pairs]),
                    np.concatenate([predicted for _, predicted in pairs])))


def median(values):
    return float(np.median(values))


def client_medians(boards, frame, key):
    return {client.name: median([board["arms"][frame][key] for board in boards
                                 if board["client"] == client.name])
            for client in REAL_MATCH_CLIENTS_V4 if client.held_out}


CLIENTS = ("realmatch_fourtris", "realmatch_fourwide", "realmatch_blueprint")


def beats(entry, baseline, arm, prefix, margin, components=("pooled", "board", "clients")):
    pooled_ok = entry[arm] >= baseline[f"{prefix}_pooled"]+margin
    board_ok = entry[f"{arm}_board_median"] >= baseline[f"{prefix}_board_median"]+margin
    clients_ok = all(entry[f"{arm}_client_median"][name]
                     >= baseline[f"{prefix}_client_median"][name]+margin for name in CLIENTS)
    wanted = {"pooled": pooled_ok, "board": board_ok, "clients": clients_ok}
    return {"pooled": entry[arm], "pooled_clears": bool(pooled_ok),
            "board_median": entry[f"{arm}_board_median"], "board_median_clears": bool(board_ok),
            "client_medians": entry[f"{arm}_client_median"], "client_medians_clear": bool(clients_ok),
            "clears": bool(all(wanted[name] for name in components))}


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--checkpoint", type=Path, default=ROOT / "src/tetris_vision/example-checkpoint")
    parser.add_argument("--boards", type=int, default=BOARDS)
    parser.add_argument("--budget", type=int, default=BUDGET)
    parser.add_argument("--report", type=Path, default=ROOT / "docs/exp144-frame-calibration.json")
    parser.add_argument("--overwrite-existing", action="store_true")
    arguments = parser.parse_args(argv)

    read = ImageParser.from_checkpoint(arguments.checkpoint)
    model = read.model
    if not isinstance(model.occupancy, torch.nn.Linear):
        raise SystemExit(f"the occupancy head is {type(model.occupancy).__name__}, not the published "
                         "Linear(dimension, 1) this card refits")
    capture = Features(model)
    published = (model.occupancy.weight.detach().clone(), model.occupancy.bias.detach().clone())

    def restore():
        with torch.no_grad():
            model.occupancy.weight.copy_(published[0])
            model.occupancy.bias.copy_(published[1])

    def granted_lattice(state):
        frame = lattice_dict(state.board.lattice)
        return Lattice(*(tuple(frame[key]) for key in ("origin", "u", "v")))

    started = time.perf_counter()
    training = [client for client in REAL_MATCH_CLIENTS_V4 if not client.held_out]
    decision = []
    for client_index, client in enumerate(REAL_MATCH_CLIENTS_V4):
        if not client.held_out:
            continue
        for index in range(arguments.boards):
            seed = 700000+client_index*1000+index
            world = simulate(seed, ARCHETYPE_ORDER[(client_index+index) % len(ARCHETYPE_ORDER)],
                             queue_length=client.queue_count)
            decision.append((client, render_case_v4(world, client, seed ^ 0x5EED)))

    per_seed = {}
    for block in SEEDS:
        rows = []
        for client_index, client in enumerate(REAL_MATCH_CLIENTS_V4):
            if client.held_out:
                continue
            for index in range(arguments.budget):
                seed = 600000+SEED_OFFSET*block+client_index*1000+index
                world = simulate(seed, ARCHETYPE_ORDER[(client_index+index) % len(ARCHETYPE_ORDER)],
                                 queue_length=client.queue_count)
                drawn = render_case_v4(world, client, seed ^ 0x5EED)
                truth = truth_grid(drawn.state)
                granted = granted_lattice(drawn.state)
                cells, own = capture.read(read, drawn.image, None)
                visible_own = cells["visible"].numpy().ravel()
                teacher = constrained(cells["logits"].numpy(), cells["visible"].numpy(),
                                      cells["visible"].numpy()).ravel()
                cells_exact, exact = capture.read(read, drawn.image, granted)
                visible_exact = cells_exact["visible"].numpy().ravel()
                rows.append({"own": design(own), "visible_own": visible_own,
                             "exact": design(exact), "visible_exact": visible_exact,
                             "teacher": teacher, "truth": truth.ravel()})
            print(f"  seed {block} fit corpus {client.name} (both placements)", flush=True)

        own_design = np.concatenate([row["own"][row["visible_own"]] for row in rows])
        exact_design = np.concatenate([row["exact"][row["visible_exact"]] for row in rows])
        truth_own = np.concatenate([row["truth"][row["visible_own"]] for row in rows]).astype(np.float64)
        truth_exact = np.concatenate([row["truth"][row["visible_exact"]] for row in rows]).astype(np.float64)
        structural = np.concatenate([row["teacher"][row["visible_own"]] for row in rows]).astype(np.float64)

        mean, deviation = own_design.mean(0), own_design.std(0)+1e-9
        mixed_mean, mixed_deviation = (np.concatenate([own_design, exact_design]).mean(0),
                                       np.concatenate([own_design, exact_design]).std(0)+1e-9)
        heads = {}
        weight, bias, steps = fit_logistic((own_design-mean)/deviation, truth_own)
        heads["truth"] = {"weight": weight, "bias": bias, "mean": mean, "deviation": deviation,
                          "steps": steps}
        weight, bias, steps = fit_logistic(own_design, truth_own)
        heads["raw"] = {"weight": weight, "bias": bias, "mean": None, "deviation": None, "steps": steps}
        weight, bias, steps = fit_logistic((np.concatenate([own_design, exact_design])-mixed_mean)
                                           / mixed_deviation,
                                           np.concatenate([truth_own, truth_exact]))
        heads["mixed"] = {"weight": weight, "bias": bias, "mean": mixed_mean,
                          "deviation": mixed_deviation, "steps": steps}
        weight, bias, steps = fit_logistic((own_design-mean)/deviation, structural)
        heads["structural"] = {"weight": weight, "bias": bias, "mean": mean, "deviation": deviation,
                               "steps": steps}

        boards = []
        pooled = {frame: {"base": [], "projection": []} | {arm: [] for arm in ARMS} for frame in RULED}
        for client, drawn in decision:
            truth = truth_grid(drawn.state)
            granted = granted_lattice(drawn.state)
            record = {"client": client.name, "held_out": True, "arms": {}}
            for frame in RULED:
                cells, features = capture.read(read, drawn.image,
                                               None if frame == "own" else granted)
                visible = cells["visible"].numpy()
                logit = cells["logits"].numpy()
                base = (logit > 0) & visible
                projection = constrained(logit, visible, visible)
                record["arms"][frame] = {"f1_base": float(f1(truth, base)),
                                         "f1_projection": float(f1(truth, projection))}
                pooled[frame]["base"].append((truth[visible], base[visible]))
                pooled[frame]["projection"].append((truth[visible], projection[visible]))
                flat = design(features)
                for arm in ARMS:
                    head = heads[arm]
                    scored = flat if head["mean"] is None else (flat-head["mean"])/head["deviation"]
                    predicted = ((scored @ head["weight"]+head["bias"]).reshape(
                        features.shape[0], features.shape[1]) > 0) & visible
                    record["arms"][frame][f"f1_{arm}"] = float(f1(truth, predicted))
                    pooled[frame][arm].append((truth[visible], predicted[visible]))
            boards.append(record)
        restore()

        totals = {}
        for frame in RULED:
            summary = [board["arms"][frame] for board in boards]
            entry = {"base": pooled_f1(pooled[frame]["base"]),
                     "projection": pooled_f1(pooled[frame]["projection"]),
                     "base_board_median": median([row["f1_base"] for row in summary]),
                     "projection_board_median": median([row["f1_projection"] for row in summary]),
                     "base_client_median": client_medians(boards, frame, "f1_base"),
                     "projection_client_median": client_medians(boards, frame, "f1_projection")}
            for arm in ARMS:
                entry[arm] = pooled_f1(pooled[frame][arm])
                entry[f"{arm}_board_median"] = median([row[f"f1_{arm}"] for row in summary])
                entry[f"{arm}_client_median"] = client_medians(boards, frame, f"f1_{arm}")
            totals[frame] = entry

        gates = {
            "base_reproduced": bool(abs(totals["own"]["base"]-BAR["own"]["base_pooled"]) <= 1e-12),
            "base_truth_reproduced": bool(abs(totals["truth"]["base"]-BAR["truth"]["base_pooled"]) <= 1e-12),
            "projection_reproduced": bool(abs(totals["own"]["projection"]
                                              - BAR["own"]["projection_pooled"]) <= 1e-12),
            "projection_truth_reproduced": bool(abs(totals["truth"]["projection"]
                                                    - BAR["truth"]["projection_pooled"]) <= 1e-12),
            "truth_arm_reproduces_exp143": bool(
                abs(totals["own"]["truth"]-BAR["prior"]["exp143_truth_own"][block]) <= 1e-6
                and abs(totals["truth"]["truth"]-BAR["prior"]["exp143_truth_truth"][block]) <= 1e-6),
            "structural_arm_reproduces_exp143": bool(
                abs(totals["own"]["structural"]-BAR["prior"]["exp143_structural_own"][block]) <= 1e-6
                and abs(totals["truth"]["structural"]-BAR["prior"]["exp143_structural_truth"][block]) <= 1e-6),
        }

        mixed_both = {
            "own": beats(totals["own"], BAR["own"], "mixed", "base", BAR["margin"]),
            "truth": beats(totals["truth"], BAR["truth"], "mixed", "base", BAR["margin"])}
        mixed_both["clears"] = bool(mixed_both["own"]["clears"] and mixed_both["truth"]["clears"])

        mechanism = {
            "exact_pooled_gain": float(totals["truth"]["mixed"]-totals["truth"]["truth"]),
            "exact_board_gain": float(totals["truth"]["mixed_board_median"]
                                      - totals["truth"]["truth_board_median"]),
            "exact_fourwide_gain": float(totals["truth"]["mixed_client_median"]["realmatch_fourwide"]
                                         - totals["truth"]["truth_client_median"]["realmatch_fourwide"]),
            "shipped_pooled_loss": float(totals["own"]["truth"]-totals["own"]["mixed"]),
            "shipped_arm_still_clears": beats(totals["own"], BAR["own"], "mixed", "base", BAR["margin"]),
        }
        mechanism["clears"] = bool(
            mechanism["exact_pooled_gain"] >= BAR["margin"]
            and mechanism["exact_board_gain"] >= BAR["margin"]
            and mechanism["exact_fourwide_gain"] >= BAR["margin"]
            and mechanism["shipped_pooled_loss"] <= BAR["margin"]
            and mechanism["shipped_arm_still_clears"]["clears"])

        convention = {}
        for frame in RULED:
            convention[frame] = {
                "pooled": float(totals[frame]["raw"]-totals[frame]["truth"]),
                "board_median": float(totals[frame]["raw_board_median"]
                                      - totals[frame]["truth_board_median"]),
                "clients": {name: float(totals[frame]["raw_client_median"][name]
                                        - totals[frame]["truth_client_median"][name])
                            for name in CLIENTS}}
        convention["clears"] = bool(all(
            abs(convention[frame][stat]) <= BAR["margin"]
            for frame in RULED for stat in ("pooled", "board_median"))
            and all(abs(value) <= BAR["margin"] for frame in RULED
                    for value in convention[frame]["clients"].values()))

        per_seed[str(block)] = {"gates": gates, "totals": totals,
                                "claims": {"mixed_holds_both_frames": mixed_both,
                                           "mixing_is_the_mechanism": mechanism,
                                           "standardisation_is_not_the_mechanism": convention},
                                "fit": {arm: {"steps": heads[arm]["steps"]} for arm in ARMS}}
        print(f"  seed {block}: own truth {totals['own']['truth']:.6f} mixed {totals['own']['mixed']:.6f} | "
              f"exact truth {totals['truth']['truth']:.6f} mixed {totals['truth']['mixed']:.6f} | "
              f"raw {totals['own']['raw']:.6f}/{totals['truth']['raw']:.6f}", flush=True)
    capture.close()

    names = ("mixed_holds_both_frames", "mixing_is_the_mechanism", "standardisation_is_not_the_mechanism")
    aggregation = {name: {"per_seed": {str(block): bool(per_seed[str(block)]["claims"][name]["clears"])
                                       for block in SEEDS}}
                    for name in names}
    for name in names:
        aggregation[name]["met"] = bool(all(aggregation[name]["per_seed"].values()))
    void = not all(all(per_seed[str(block)]["gates"].values()) for block in SEEDS)
    verdicts = {name: ("void" if void else ("met" if aggregation[name]["met"] else "refused"))
                for name in names}
    spread = {}
    for frame in RULED:
        for arm in ARMS:
            values = [per_seed[str(block)]["totals"][frame][arm] for block in SEEDS]
            spread[f"{frame}_{arm}_pooled"] = {"values": values,
                                               "spread": float(max(values)-min(values))}
    report = {"experiment": "EXP-144", "git": git_state(),
              "question": ("is the shipped/exact frame split caused by a measurable calibration mechanism,"
                           " and can one shippable read-out hold both frames inside a pre-registered"
                           " trade against the shipped-frame gain?"),
              "bar": BAR, "void": bool(void), "verdicts": verdicts, "aggregation": aggregation,
              "spread": spread, "seeds": per_seed, "seconds": round(time.perf_counter()-started, 3),
              "population": {"fit_clients": [client.name for client in training],
                             "fit_boards_per_client": arguments.budget,
                             "held_out_boards": len(decision)}}
    path = arguments.report
    if path.is_file() and not arguments.overwrite_existing:
        try:
            written = json.loads(path.read_text(encoding="utf-8")).get("git", {}).get("head")
        except json.JSONDecodeError:
            written = None
        if written and written != report["git"]["head"]:
            raise SystemExit(f"refusing to overwrite a report written at {written} (V-362)")
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(json_ready(report), indent=1)+"\n", encoding="utf-8", newline="\n")
    print(json.dumps({"void": bool(void), "verdicts": verdicts,
                      "aggregation": aggregation, "spread": spread}, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
