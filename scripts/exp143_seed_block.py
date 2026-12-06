"""EXP-143: does the truth-target refit's shipped-frame gain survive three paired fit draws, at both frames?

EXP-142 measured one deterministic block: the truth-target refit read `0.540030` pooled against the shipped
`0.455638` and cleared the board median and every client's median, but its gain reversed at the exact frame
(`0.470291` against `0.522488`) and `fourwide` missed the projection's margin by `0.003571`. One block
cannot tell an effect from a draw. This card re-runs the same instrument on three fit draws and judges the
same three questions at both frames, per draw, with no averaging across frames or across bars.

What the seed varies, and only this: the **fit-data draw** - the `540` training boards come from seed
offset `600000 + 20000*s + client_index*1000 + index` for `s` in `{0, 1, 2}`. Seed `0` is EXP-142's own
block, so it must reproduce that card's figures exactly at the gate. The fitter is deterministic (penalised
Newton from zero on a standardised design, no random initialisation), and the `120` held-out boards are the
same ones at `700000 + client_index*1000 + index` for every seed: the seed never touches the decision
population, which the gate proves by reproducing the shipped `0.455638` and the projection `0.504390` in
every seed.

Aggregation, fixed before the run: a claim is met only if **all three seeds** clear **every** component
(pooled, board median, every client's median) at the frame or frames it names. The worst seed decides; no
mean across seeds, no frame cherry-picking, and one component short is a refusal.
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
SEED_OFFSET = 20000       # fit-block stride; the held-out block at `700000` is never reached
ARMS = ("truth", "structural")
BAR = {"seeds": SEEDS,
       "margin": 0.020,
       "seed_definition": ("fit-data draw: training boards at 600000+20000*s+client_index*1000+index,"
                           " index < 180, for s in {0,1,2}; the 120 held-out boards at"
                           " 700000+client_index*1000+index are identical in every seed, and the fitter is"
                           " deterministic Newton from zero, so nothing else varies"),
       "aggregation": ("a claim is met only if all three seeds clear every component (pooled, board median,"
                       " every client median) at every frame it names; the worst seed decides and no"
                       " statistic is averaged across seeds or frames"),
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
       "prior_truth_refit": 0.5400303927057506,
       "prior_structural_refit": 0.4861244019138756,
       "note": ("every threshold is a committed prior figure plus the programme's `0.020` claim floor; the"
                " seed-0 arm must reproduce EXP-142's `0.540030` and `0.486124` at `1e-6`, so the block is"
                " the same instrument on a new draw and not a new instrument")}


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


def clears(entry, baseline, arm, prefix, margin):
    """One arm against one baseline at one frame, as three separately reported components."""
    pooled_ok = entry[arm] >= baseline[f"{prefix}_pooled"]+margin
    board_ok = entry[f"{arm}_board_median"] >= baseline[f"{prefix}_board_median"]+margin
    clients_ok = all(entry[f"{arm}_client_median"][name]
                     >= baseline[f"{prefix}_client_median"][name]+margin
                     for name in baseline[f"{prefix}_client_median"])
    return {"pooled": entry[arm], "pooled_clears": bool(pooled_ok),
            "board_median": entry[f"{arm}_board_median"], "board_median_clears": bool(board_ok),
            "client_medians": entry[f"{arm}_client_median"], "client_medians_clear": bool(clients_ok),
            "clears": bool(pooled_ok and board_ok and clients_ok)}


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--checkpoint", type=Path, default=ROOT / "src/tetris_vision/example-checkpoint")
    parser.add_argument("--boards", type=int, default=BOARDS)
    parser.add_argument("--budget", type=int, default=BUDGET)
    parser.add_argument("--report", type=Path, default=ROOT / "docs/exp143-seed-block.json")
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
        blocks = {client.name: [] for client in training}
        for client_index, client in enumerate(REAL_MATCH_CLIENTS_V4):
            if client.held_out:
                continue
            for index in range(arguments.budget):
                seed = 600000+SEED_OFFSET*block+client_index*1000+index
                world = simulate(seed, ARCHETYPE_ORDER[(client_index+index) % len(ARCHETYPE_ORDER)],
                                 queue_length=client.queue_count)
                drawn = render_case_v4(world, client, seed ^ 0x5EED)
                truth = truth_grid(drawn.state)
                cells, features = capture.read(read, drawn.image, None)
                visible = cells["visible"].numpy()
                teacher = constrained(cells["logits"].numpy(), visible, visible)
                blocks[client.name].append({"features": features.astype(np.float64), "visible": visible,
                                            "teacher": teacher, "truth": truth})
            print(f"  seed {block} fit corpus {client.name}", flush=True)
        fit_features = np.concatenate([design(b["features"])[b["visible"].ravel()]
                                       for name in blocks for b in blocks[name]])
        targets = {"truth": np.concatenate([b["truth"][b["visible"]] for name in blocks
                                            for b in blocks[name]]).astype(np.float64),
                   "structural": np.concatenate([b["teacher"][b["visible"]] for name in blocks
                                                 for b in blocks[name]]).astype(np.float64)}
        mean, deviation = fit_features.mean(0), fit_features.std(0)+1e-9
        heads = {}
        for arm in ARMS:
            weight, bias, _ = fit_logistic((fit_features-mean)/deviation, targets[arm])
            heads[arm] = (weight, bias)

        boards = []
        pooled = {frame: {"base": [], "projection": []} |
                  {arm: [] for arm in ARMS} for frame in RULED}
        for client, drawn in decision:
            truth = truth_grid(drawn.state)
            truth_frame = lattice_dict(drawn.state.board.lattice)
            granted = {"own": None,
                       "truth": Lattice(*(tuple(truth_frame[key]) for key in ("origin", "u", "v")))}
            record = {"client": client.name, "held_out": True, "arms": {}}
            for frame in RULED:
                cells, features = capture.read(read, drawn.image,
                                               None if frame == "own" else granted[frame])
                visible = cells["visible"].numpy()
                logit = cells["logits"].numpy()
                base = (logit > 0) & visible
                projection = constrained(logit, visible, visible)
                record["arms"][frame] = {"f1_base": float(f1(truth, base)),
                                         "f1_projection": float(f1(truth, projection))}
                pooled[frame]["base"].append((truth[visible], base[visible]))
                pooled[frame]["projection"].append((truth[visible], projection[visible]))
                flat = (design(features)-mean)/deviation
                for arm in ARMS:
                    predicted = ((flat @ heads[arm][0]+heads[arm][1]).reshape(
                        features.shape[0], features.shape[1]) > 0) & visible
                    record["arms"][frame][f"f1_{arm}"] = float(f1(truth, predicted))
                    pooled[frame][arm].append((truth[visible], predicted[visible]))
            boards.append(record)
        restore()

        totals = {}
        for frame in RULED:
            rows = [board["arms"][frame] for board in boards]
            entry = {"base": pooled_f1(pooled[frame]["base"]),
                     "projection": pooled_f1(pooled[frame]["projection"]),
                     "base_board_median": median([row["f1_base"] for row in rows]),
                     "projection_board_median": median([row["f1_projection"] for row in rows]),
                     "base_client_median": client_medians(boards, frame, "f1_base"),
                     "projection_client_median": client_medians(boards, frame, "f1_projection")}
            for arm in ARMS:
                entry[arm] = pooled_f1(pooled[frame][arm])
                entry[f"{arm}_board_median"] = median([row[f"f1_{arm}"] for row in rows])
                entry[f"{arm}_client_median"] = client_medians(boards, frame, f"f1_{arm}")
            totals[frame] = entry

        gates = {
            "base_reproduced": bool(abs(totals["own"]["base"]-BAR["own"]["base_pooled"]) <= 1e-12),
            "base_truth_reproduced": bool(abs(totals["truth"]["base"]
                                              - BAR["truth"]["base_pooled"]) <= 1e-12),
            "projection_reproduced": bool(abs(totals["own"]["projection"]
                                              - BAR["own"]["projection_pooled"]) <= 1e-12),
            "projection_truth_reproduced": bool(abs(totals["truth"]["projection"]
                                                    - BAR["truth"]["projection_pooled"]) <= 1e-12)}
        if block == 0:
            gates["seed0_truth_matches_exp142"] = bool(
                abs(totals["own"]["truth"]-BAR["prior_truth_refit"]) <= 1e-6)
            gates["seed0_structural_matches_exp142"] = bool(
                abs(totals["own"]["structural"]-BAR["prior_structural_refit"]) <= 1e-6)

        claims = {
            "shipped_frame_beats_baseline": clears(totals["own"], BAR["own"], "truth", "base",
                                                   BAR["margin"]),
            "exact_frame_beats_baseline": clears(totals["truth"], BAR["truth"], "truth", "base",
                                                 BAR["margin"]),
            "both_frames_beat_projection": {
                "own": clears(totals["own"], BAR["own"], "truth", "projection", BAR["margin"]),
                "truth": clears(totals["truth"], BAR["truth"], "truth", "projection", BAR["margin"])},
        }
        claims["both_frames_beat_projection"]["clears"] = bool(
            claims["both_frames_beat_projection"]["own"]["clears"]
            and claims["both_frames_beat_projection"]["truth"]["clears"])
        per_seed[str(block)] = {"gates": gates, "totals": totals, "claims": claims,
                                "fit": {arm: {"train_f1": float(
                                    f1(targets[arm] > 0.5,
                                       ((fit_features-mean)/deviation) @ heads[arm][0]
                                       + heads[arm][1] > 0))} for arm in ARMS}}
        print(f"  seed {block}: own truth {totals['own']['truth']:.6f} "
              f"exact truth {totals['truth']['truth']:.6f}", flush=True)
    capture.close()

    aggregation = {}
    for name in ("shipped_frame_beats_baseline", "exact_frame_beats_baseline"):
        seeds = {block: per_seed[str(block)]["claims"][name]["clears"] for block in SEEDS}
        aggregation[name] = {"per_seed": seeds, "met": bool(all(seeds.values()))}
    projection = {block: per_seed[str(block)]["claims"]["both_frames_beat_projection"]["clears"]
                  for block in SEEDS}
    aggregation["both_frames_beat_projection"] = {"per_seed": projection,
                                                  "met": bool(all(projection.values()))}
    spread = {}
    for frame in RULED:
        for arm in ("truth", "structural"):
            values = [per_seed[str(block)]["totals"][frame][arm] for block in SEEDS]
            spread[f"{frame}_{arm}_pooled"] = {"values": values,
                                               "spread": float(max(values)-min(values))}
    verdicts = {"shipped_frame_beats_baseline": "met" if aggregation["shipped_frame_beats_baseline"]["met"]
                else "refused",
                "exact_frame_beats_baseline": "met" if aggregation["exact_frame_beats_baseline"]["met"]
                else "refused",
                "both_frames_beat_projection": "met"
                if aggregation["both_frames_beat_projection"]["met"] else "refused"}
    report = {"experiment": "EXP-143", "git": git_state(),
              "question": ("does the truth refit's gain over the shipped head survive three paired fit"
                           " draws at both frames, and is the `fourwide` projection miss stable?"),
              "bar": BAR, "verdicts": verdicts, "aggregation": aggregation, "spread": spread,
              "seeds": per_seed, "seconds": round(time.perf_counter()-started, 3),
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
    print(json.dumps({"verdicts": verdicts, "aggregation": aggregation, "spread": spread}, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
