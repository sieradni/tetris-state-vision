"""EXP-210: a learned whole-board reader trained on the synthetic v4 roster.

The frozen read family (a linear or nonlinear map on the frozen checkpoint's `64`-dimensional
features) is closed on measurement (EXP-197 to EXP-201): the pixels carry a client's own direction
(`0.955133` fitted on that client's rows), the cross-client map inverts it, and no read of the
frozen features recovers it.  This card asks a different question: can a **new trained model**,
which has no frozen phase and eats the rectified board pixels directly, learn the read from the
synthetic v4 roster, which spans the appearance axes (palette, piece style, ghost, grid, background)
that the three held-out real-match clients use?

Mechanism (fixed before the run):

* Frame: the frozen checkpoint's own predicted lattice (`lattice=None`, the shipped frame) is read
  from one forward pass and is used to resample the prepared image onto a canonical `10 x 20` board
  at `16` px a cell, sampling **cell centres** (`((i + 0.5) / 16)` cells).  No geometry is fitted,
  no granted frame enters the claim.  The same frame the frozen read samples is the frame this
  reader sees, so the model comparison is like-for-like.
* Input: each crop is standardised per channel over its own spatial extent
  (`(x - mean) / (std + 1e-3)`), so a palette enters as relative contrast, not as an absolute colour.
* Model: four stride-2 `3 x 3` convolutions (`3 -> 16 -> 32 -> 64 -> 64`), ReLU, then a `1 x 1`
  convolution to one logit per cell; `160 x 320` in, `20 x 10` out, no hand-designed feature.
* Training: `Adam(lr=1e-3, weight_decay=1e-4)`, batch `16`, `16` epochs, binary cross-entropy
  against the corpus truth grid on the v4 **training** clients (`TRAIN_CLIENTS_V4`, 14 clients,
  `60` boards each = `840` boards a seed).  The decision population is the same `120` held-out
  real-match boards every prior card used.  Three seeds vary only the fit-data draw
  (`600000 + 20000*s + client_index*1000 + index`); model initialisation (`20261215`) and shuffle
  seed (`210000`) are fixed.
* Control: the identical architecture, crops, steps and cost trained with the truth grid's rows
  reversed (`label[::-1]`) - the same pixels and the same label population paired in the wrong
  spatial arrangement.
* Diagnostic (`reader_granted`, not a claim): the trained reader evaluated on crops rectified at
  the renderer's own lattice, so the frame term is priced.

Evidence only: the reader lives in this script; `src/` is unchanged.
"""
from __future__ import annotations

import argparse
import json
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
from PIL import Image
import torch
from torch.nn import functional as F

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))
from tetris_vision.clients_v4 import REAL_MATCH_CLIENTS_V4, TRAIN_CLIENTS_V4
from tetris_vision.play import simulate
from tetris_vision.render_v4 import render_case_v4
from tetris_vision.runtime import ImageParser, cell_read, granted_tensor, prepare_image, run_model
from tetris_vision.state import Lattice
from exp135_head_at_frame import ARCHETYPE_ORDER, f1, lattice_dict, truth_grid
from exp138_refusal_rule import json_ready

ROWS, COLUMNS = 20, 10
PXC = 16
WIDTH, HEIGHT = COLUMNS*PXC, ROWS*PXC
SEEDS = (0, 1, 2)
SEED_OFFSET = 20000
FIT_BOARDS = 60
DECISION_BOARDS = 40
EPOCHS = 16
BATCH = 16
INIT_SEED = 20261215
SHUFFLE_SEED = 210000
MARGIN = 0.020
BANKED = 0.5400303927057506
BANKED_CLIENT_MEDIAN = {
    "realmatch_fourtris": (0.708277, 0.702022, 0.701795),
    "realmatch_fourwide": (0.401248, 0.40483, 0.390751),
    "realmatch_blueprint": (0.687293, 0.692121, 0.691608),
}
BANKED_POOLED = {0: 0.5400303927057506, 1: 0.5343989453736508, 2: 0.5322066326530612}
BASE_POOLED = 0.4556379977009091
BASE_BOARD_MEDIAN = 0.39801980198019804
BASE_CLIENT_MEDIAN = {"realmatch_fourtris": 0.44047619047619047,
                      "realmatch_fourwide": 0.3496131042106321,
                      "realmatch_blueprint": 0.5030120481927711}
CLIENTS = ("realmatch_fourtris", "realmatch_fourwide", "realmatch_blueprint")
ARMS = ("base", "reader", "control")
BAR = {
    "seeds": SEEDS,
    "margin": MARGIN,
    "mechanism": ("a `3 -> 16 -> 32 -> 64 -> 64` stride-2 `3 x 3` convolutional network with ReLU and a "
                  "`1 x 1` output convolution, over the frozen checkpoint's predicted lattice resampled to a "
                  "`10 x 20` board at `16` px a cell (`160 x 320` input, `20 x 10` logits), per-crop per-channel "
                  "standardised, trained with Adam(`lr=1e-3`, `weight_decay=1e-4`, batch `16`, `16` epochs) by "
                  "binary cross-entropy against the corpus truth grid on the v4 training roster "
                  "(`TRAIN_CLIENTS_V4`, 14 clients, `60` boards each)"),
    "control": ("the identical architecture, crops, steps, initialisation and cost trained with the truth grid's "
                "rows reversed (`truth[::-1]`), so the same pixels and the same label population are paired in "
                "the wrong spatial arrangement"),
    "ships_at": ("the shipped frame - the frozen checkpoint's own predicted lattice, `lattice=None`; the granted "
                 "placement is a diagnostic no deployment can compute"),
    "seed_definition": ("fit-data draw: one v4 training-roster board at "
                        "`600000 + 20000*s + client_index*1000 + index`, `index < 60`, for `s in {0,1,2}`; the "
                        "`120` held-out real-match decision boards at `700000 + client_index*1000 + index`, "
                        "`index < 40` over the three held-out real-match clients, are identical in every seed; "
                        "model initialisation (seed `20261215`) and the shuffle seed (`210000`) are fixed"),
    "aggregation": ("a claim is met only if all three seeds clear every component it names; the worst seed "
                    "decides and no statistic is averaged across seeds or frames"),
    "own": {"base_pooled": BASE_POOLED, "base_board_median": BASE_BOARD_MEDIAN,
            "base_client_median": BASE_CLIENT_MEDIAN},
    "banked": {"pooled": BANKED, "bar": BANKED + MARGIN,
               "client_median": {name: list(values) for name, values in BANKED_CLIENT_MEDIAN.items()},
               "per_seed_pooled": {str(key): value for key, value in BANKED_POOLED.items()}},
    "note": ("the bar is the banked truth-refit read's committed `0.540030` on this same 120-board population "
             "plus the programme's `0.020` floor; the candidate is trained on a different fit population (the 14 "
             "v4 training clients), so the banked arm is compared as a committed prior, not refitted here"),
    "diagnostics": {"what": ("`reader_granted` evaluates the trained reader on crops rectified at the renderer's "
                             "own lattice; it is a diagnostic and enters no admission test"),
                    "claimed": False},
}


class Reader(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.body = torch.nn.Sequential(
            torch.nn.Conv2d(3, 16, 3, 2, 1), torch.nn.ReLU(),
            torch.nn.Conv2d(16, 32, 3, 2, 1), torch.nn.ReLU(),
            torch.nn.Conv2d(32, 64, 3, 2, 1), torch.nn.ReLU(),
            torch.nn.Conv2d(64, 64, 3, 2, 1), torch.nn.ReLU(),
            torch.nn.Conv2d(64, 1, 1))

    def forward(self, x):
        return self.body(x)[:, 0]


def git_state():
    head = subprocess.run(["git", "rev-parse", "HEAD"], cwd=ROOT, capture_output=True, text=True)
    status = subprocess.run(["git", "status", "--porcelain"], cwd=ROOT, capture_output=True, text=True)
    return {"head": head.stdout.strip() or None, "dirty": bool(status.stdout.strip())}


def resize_rectify(prepared, geometry):
    """Resample the prepared image onto a canonical 10 x 20 board at cell centres."""
    origin, u, v = geometry[0], geometry[1], geometry[2]
    columns = (torch.arange(WIDTH, dtype=torch.float32)+0.5)/PXC
    rows = (torch.arange(HEIGHT, dtype=torch.float32)+0.5)/PXC
    row, column = torch.meshgrid(rows, columns, indexing="ij")
    points = origin[None, None, :] + column[..., None]*u[None, None, :] + row[..., None]*v[None, None, :]
    grid = (2*points-1).reshape(1, HEIGHT, WIDTH, 2)
    crop = F.grid_sample(prepared.pixels[None].float(), grid, align_corners=False,
                         mode="bilinear", padding_mode="border")
    return crop[0].half()


def standardise_batch(crops):
    x = torch.stack([crop.float() for crop in crops])
    mean = x.mean(dim=(2, 3), keepdim=True)
    deviation = x.std(dim=(2, 3), keepdim=True)+1e-3
    return (x-mean)/deviation


def granted_lattice(state):
    frame = lattice_dict(state.board.lattice)
    return Lattice(*(tuple(frame[key]) for key in ("origin", "u", "v")))


def auroc(scores, labels):
    positives = labels > 0.5
    count_pos = int(positives.sum())
    count_neg = int(labels.size-count_pos)
    if count_pos == 0 or count_neg == 0:
        return None
    order = np.argsort(scores, kind="mergesort")
    ranks = np.empty(scores.size)
    ranks[order] = np.arange(1, scores.size+1)
    return float((ranks[positives].sum()-count_pos*(count_pos+1)/2)/(count_pos*count_neg))


def median(values):
    return float(np.median(values)) if values else None


def pooled_f1(pairs):
    return float(f1(np.concatenate([truth for truth, _ in pairs]),
                    np.concatenate([predicted for _, predicted in pairs])))


def summarise(per_seed, seeds):
    names = ("the_trained_reader_beats_the_banked_read", "the_control_does_not_lift")
    aggregation = {name: {"per_seed": {str(block): bool(per_seed[str(block)]["claims"][name]["clears"])
                                       for block in seeds}} for name in names}
    for name in names:
        aggregation[name]["met"] = bool(all(aggregation[name]["per_seed"].values()))
    void = not all(all(per_seed[str(block)]["gates"].values()) for block in seeds)
    verdicts = {name: ("void" if void else ("met" if aggregation[name]["met"] else "refused"))
                for name in names}
    if void:
        attribution = "void"
    elif aggregation["the_trained_reader_beats_the_banked_read"]["met"] and \
            aggregation["the_control_does_not_lift"]["met"]:
        attribution = "trained-reader-adopts"
    elif aggregation["the_control_does_not_lift"]["met"] and all(
            per_seed[str(block)]["claims"]["the_trained_reader_beats_the_banked_read"]["pooled_beats_banked"]
            for block in seeds):
        attribution = "trained-reader-lifts-but-harms-a-client"
    elif all(per_seed[str(block)]["claims"]["the_trained_reader_beats_the_banked_read"]["pooled_beats_banked"]
             for block in seeds):
        attribution = "trained-reader-lifts-but-not-over-its-control"
    else:
        attribution = "trained-reader-fails"
    spread = {}
    for arm in ARMS + ("reader_granted",):
        values = [per_seed[str(block)]["totals"][arm] for block in seeds]
        spread[f"{arm}_pooled"] = {"values": values, "spread": float(max(values)-min(values))}
    return aggregation, bool(void), verdicts, attribution, spread


def train_reader(crops, labels, arm):
    torch.manual_seed(INIT_SEED)
    net = Reader()
    optimiser = torch.optim.Adam(net.parameters(), lr=1e-3, weight_decay=1e-4)
    y = torch.from_numpy(np.stack(labels).astype(np.float32))
    if arm == "control":
        y = torch.flip(y, dims=(1,))
    n = len(crops)
    for _ in range(EPOCHS):
        generator = torch.Generator().manual_seed(SHUFFLE_SEED)
        order = torch.randperm(n, generator=generator)
        for start in range(0, n, BATCH):
            index = order[start:start+BATCH].tolist()
            optimiser.zero_grad()
            logits = net(standardise_batch([crops[i] for i in index]))
            loss = F.binary_cross_entropy_with_logits(logits, y[index])
            loss.backward()
            optimiser.step()
    net.eval()
    return net


def predict(net, crops):
    outputs = []
    with torch.no_grad():
        for start in range(0, len(crops), BATCH):
            outputs.append(net(standardise_batch(crops[start:start+BATCH])).numpy())
    return np.concatenate(outputs, axis=0)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--checkpoint", type=Path, default=ROOT / "src" / "tetris_vision" / "example-checkpoint")
    parser.add_argument("--seeds", type=str, default=",".join(str(seed) for seed in SEEDS))
    parser.add_argument("--report", type=Path, default=ROOT / "docs" / "exp210-trained-reader.json")
    parser.add_argument("--parts", type=str, default=None)
    parser.add_argument("--overwrite-existing", action="store_true")
    arguments = parser.parse_args(argv)
    seeds = tuple(int(value) for value in arguments.seeds.split(",") if value.strip())

    if arguments.parts:
        parts = [json.loads(Path(name).read_text(encoding="utf-8"))
                 for name in arguments.parts.split(",") if name.strip()]
        if not parts:
            raise SystemExit("no part reports to merge")
        per_seed, population, elapsed = {}, None, 0.0
        for part in parts:
            per_seed.update(part["seeds"])
            population = population or part["population"]
            elapsed += float(part.get("seconds", 0.0))
        merged = tuple(sorted(int(block) for block in per_seed))
        if population is not None:
            population = dict(population, seeds=list(merged))
        aggregation, void, verdicts, attribution, spread = summarise(per_seed, merged)
        report = {"experiment": "EXP-210", "git": git_state(), "question": parts[0]["question"],
                  "shipping_frame": BAR["ships_at"], "bar": BAR, "void": void, "verdicts": verdicts,
                  "attribution": attribution, "aggregation": aggregation, "spread": spread,
                  "seeds": per_seed, "seconds": round(elapsed, 3),
                  "merged_from": [str(name) for name in arguments.parts.split(",") if name.strip()],
                  "population": population}
        arguments.report.parent.mkdir(parents=True, exist_ok=True)
        arguments.report.write_text(json.dumps(json_ready(report), indent=1)+"\n", encoding="utf-8",
                                    newline="\n")
        print(json.dumps({"void": void, "attribution": attribution, "verdicts": verdicts},
                         indent=1))
        return 0

    read = ImageParser.from_checkpoint(arguments.checkpoint)
    model = read.model
    started = time.perf_counter()

    # Decision population: identical in every seed.
    decision = []
    for client_index, client in enumerate(REAL_MATCH_CLIENTS_V4):
        if not client.held_out:
            continue
        for index in range(DECISION_BOARDS):
            seed = 700000+client_index*1000+index
            world = simulate(seed, ARCHETYPE_ORDER[(client_index+index) % len(ARCHETYPE_ORDER)],
                             queue_length=client.queue_count)
            drawn = render_case_v4(world, client, seed ^ 0x5EED)
            truth = truth_grid(drawn.state)
            prepared = prepare_image(drawn.image, max_side=read.max_side)
            with torch.no_grad():
                out = run_model(model, prepared, None)
            cells = cell_read(out, prepared)
            own_geometry = out["lattice"][0].detach()
            with torch.no_grad():
                granted_out = run_model(model, prepared, granted_tensor(granted_lattice(drawn.state), prepared))
            granted_geometry = granted_out["lattice"][0].detach()
            decision.append({
                "client": client.name, "truth": truth,
                "visible": cells["visible"].numpy(),
                "base_logits": cells["logits"].numpy(),
                "own_crop": resize_rectify(prepared, own_geometry),
                "granted_crop": resize_rectify(prepared, granted_geometry),
            })
        print(f"  decision {client.name} done", flush=True)

    base_pooled = pooled_f1([(row["truth"][row["visible"]], (row["base_logits"] > 0)[row["visible"]])
                             for row in decision])
    base_board_median = median([float(f1(row["truth"], (row["base_logits"] > 0) & row["visible"]))
                                for row in decision])
    base_client_median = {name: median([float(f1(row["truth"], (row["base_logits"] > 0) & row["visible"]))
                                        for row in decision if row["client"] == name]) for name in CLIENTS}
    decision_seconds = time.perf_counter()-started
    print(f"  decision rows ready: base {base_pooled:.9f} median {base_board_median:.9f}", flush=True)

    per_seed = {}
    training = TRAIN_CLIENTS_V4
    for block in seeds:
        seed_started = time.perf_counter()
        fit_crops, fit_labels = [], []
        for client_index, client in enumerate(training):
            for index in range(FIT_BOARDS):
                seed = 600000+SEED_OFFSET*block+client_index*1000+index
                world = simulate(seed, ARCHETYPE_ORDER[(client_index+index) % len(ARCHETYPE_ORDER)],
                                 queue_length=client.queue_count)
                drawn = render_case_v4(world, client, seed ^ 0x5EED)
                prepared = prepare_image(drawn.image, max_side=read.max_side)
                with torch.no_grad():
                    out = run_model(model, prepared, None)
                geometry = out["lattice"][0].detach()
                fit_crops.append(resize_rectify(prepared, geometry))
                fit_labels.append(truth_grid(drawn.state))
            print(f"  seed {block} fit corpus {client.name}", flush=True)

        reader = train_reader(fit_crops, fit_labels, "reader")
        control = train_reader(fit_crops, fit_labels, "control")
        reader_logits = predict(reader, [row["own_crop"] for row in decision])
        control_logits = predict(control, [row["own_crop"] for row in decision])
        granted_logits = predict(reader, [row["granted_crop"] for row in decision])

        def score(logits, frame):
            pooled = []
            board_f1 = []
            per_client = {name: [] for name in CLIENTS}
            scores = {name: [] for name in CLIENTS}
            assignments = []
            for row, logit in zip(decision, logits):
                predicted = (logit > 0) & row["visible"]
                pooled.append((row["truth"][row["visible"]], predicted[row["visible"]]))
                value = float(f1(row["truth"], predicted))
                board_f1.append(value)
                per_client[row["client"]].append(value)
                scores[row["client"]].append((logit[row["visible"]].ravel(), row["truth"][row["visible"]].ravel()))
                labels = row["truth"].ravel()
                assignments.append(int(((logit.ravel() > 0) == labels).sum()))
            aucs = {name: (None if not pairs else auroc(
                np.concatenate([value for value, _ in pairs]),
                np.concatenate([truth for _, truth in pairs]))) for name, pairs in scores.items()}
            return {"pooled": pooled_f1(pooled), "board_median": median(board_f1),
                    "client_median": {name: median(per_client[name]) for name in CLIENTS},
                    "client_auroc": aucs}

        base_score = score([row["base_logits"] for row in decision], "base")
        reader_score = score(reader_logits, "reader")
        control_score = score(control_logits, "control")
        granted_score = score(granted_logits, "granted")

        gates = {
            "base_pooled_reproduced": bool(abs(base_score["pooled"]-BASE_POOLED) <= 1e-12),
            "base_board_median_reproduced": bool(abs(base_score["board_median"]-BASE_BOARD_MEDIAN) <= 1e-9),
            "base_client_median_reproduced": bool(all(
                abs(base_score["client_median"][name]-BASE_CLIENT_MEDIAN[name]) <= 1e-9 for name in CLIENTS)),
            "decision_population_is_120_boards": bool(len(decision) == 120),
            "fit_population_is_840_boards": bool(len(fit_crops) == 840),
            "reader_is_deterministic": bool(np.array_equal(reader_logits, predict(reader, [row["own_crop"] for row in decision]))),
        }

        candidate = {
            "pooled": reader_score["pooled"], "banked": BANKED, "bar": BANKED+MARGIN,
            "pooled_beats_banked": bool(reader_score["pooled"] >= BANKED+MARGIN),
            "client_median": reader_score["client_median"],
            "client_median_change_vs_banked": {
                name: float(reader_score["client_median"][name]-BANKED_CLIENT_MEDIAN[name][block])
                for name in CLIENTS},
            "fourwide_auroc": reader_score["client_auroc"]["realmatch_fourwide"],
            "fourwide_bar": 0.520,
        }
        candidate["no_client_harmed"] = bool(all(
            value >= -MARGIN for value in candidate["client_median_change_vs_banked"].values()))
        candidate["fourwide_above_chance"] = bool(
            candidate["fourwide_auroc"] is not None and candidate["fourwide_auroc"] >= 0.520)
        candidate["clears"] = bool(candidate["pooled_beats_banked"] and candidate["no_client_harmed"]
                                   and candidate["fourwide_above_chance"])

        control = {
            "pooled": control_score["pooled"],
            "reader_minus_control": float(reader_score["pooled"]-control_score["pooled"]),
            "margin": MARGIN,
        }
        control["clears"] = bool(control["reader_minus_control"] >= MARGIN)

        per_seed[str(block)] = {
            "gates": gates,
            "seconds": round(time.perf_counter()-seed_started, 3),
            "totals": {
                "base": base_score["pooled"],
                "reader": reader_score["pooled"],
                "control": control_score["pooled"],
                "reader_granted": granted_score["pooled"],
            },
            "detail": {"base": base_score, "reader": reader_score, "control": control_score,
                       "reader_granted": granted_score},
            "claims": {"the_trained_reader_beats_the_banked_read": candidate,
                       "the_control_does_not_lift": control},
        }
        print(f"  seed {block}: base {base_score['pooled']:.6f} reader {reader_score['pooled']:.6f} "
              f"control {control_score['pooled']:.6f} granted {granted_score['pooled']:.6f} | "
              f"reader client medians {reader_score['client_median']}", flush=True)

    aggregation, void, verdicts, attribution, spread = summarise(per_seed, seeds)
    report = {
        "experiment": "EXP-210", "git": git_state(),
        "question": ("does a learned whole-board convolutional reader, trained on the v4 synthetic training "
                     "roster at the frozen checkpoint's predicted frame, beat the banked truth-refit read "
                     "on the 120 held-out real-match boards?"),
        "shipping_frame": BAR["ships_at"], "bar": BAR, "void": bool(void),
        "verdicts": verdicts, "attribution": attribution, "aggregation": aggregation,
        "spread": spread, "seeds": per_seed,
        "seconds": round(time.perf_counter()-started, 3),
        "decision_seconds": round(decision_seconds, 3),
        "population": {"fit_clients": [client.name for client in training],
                       "fit_boards_per_client": FIT_BOARDS,
                       "fit_boards": len(training)*FIT_BOARDS,
                       "decision_clients": list(CLIENTS),
                       "decision_boards": len(decision),
                       "seeds": list(seeds)},
    }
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
    print(json.dumps({"void": bool(void), "attribution": attribution, "verdicts": verdicts,
                      "aggregation": aggregation}, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
