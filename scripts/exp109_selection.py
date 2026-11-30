"""EXP-109: selection without the client - can record geometry stand in for client identity?

EXP-108/108b measured that the basis-spanning family is inert as a mechanism (`basis-inert`, reach
`2`/`32`/`75`) and that its **client-free** selector reads `2`/`2`/`44` exact and `6`/`6`/`77` decoded,
against committed stage counts `0`/`10`/`24`. Those decoded figures are not a client-identity oracle, and
`mobile_dark_v4` *falls* `10 -> 6` there: the no-regression clause is violated by the delivered selector.
The label-chosen per-client rule - what a selector that knew the client could pick - is the family's best
pitch pair at the stage origin, `2`/`15`/`43` exact.

This instrument asks the question those numbers leave open: **does a selector restricted to information
observable at inference reproduce the per-client choices without naming the client?** Its arm `G` sees only
record geometry (image size and aspect, the stage's own cell pitch in pixels, cell anisotropy, the board's
pixel extent and position) plus the candidate's own parameters - never the client field, never a label at
inference. Arm `S` is the same scorer with EXP-108's feature-pooled inputs, trained on the same boards, so
the comparison is between two input sets rather than two budgets. Arm `P` is the label-chosen per-client
rule: an instrument, never a product.
"""
import argparse
import json
import math
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "scripts"), str(ROOT / "src"), str(ROOT / "src" / "tetris_vision")]

from probe_model import require_bounded_job  # noqa: E402
from pixel_ceiling import raster  # noqa: E402
import reader_trial_read as read  # noqa: E402
import exp083_pixel_channel as channel  # noqa: E402
import exp094_frame_regression as base  # noqa: E402
import exp047_exactness_price as price  # noqa: E402
from exact_decode import decode_exact  # noqa: E402

CARD = "EXP-109b"
REPLACES = "EXP-109"
FIT_GROUPS = 64
SELECT_GROUPS = 10          # 30 boards x 3 views for BOTH scorers, disjoint from the census
                            # and identical to EXP-108b's population, so arm S is comparable
VIEWS = (0, 1, 2)
CENSUS_GROUPS = 200
CONTROL_STAGE = 34
CONTROL_GRANTED = 301                  # over all `446` rows (one unsupported truth is granted-exact)
CONTROL_GRANTED_REPRESENTABLE = 300    # over the `444` representable boards, the scored census
CONTROL_BOARDS = 446
CONTROL_REPRESENTABLE = 444
CONTROL_BY_CLIENT = {"console_tv_v4": (0, 106), "mobile_dark_v4": (10, 44),
                     "mobile_light_v4": (24, 150)}
CLIENT_ROWS = {"console_tv_v4": 146, "mobile_dark_v4": 150, "mobile_light_v4": 150}
CLIENT_BOARDS = {"console_tv_v4": 145, "mobile_dark_v4": 149, "mobile_light_v4": 150}
COMMITTED_STAGE = {"console_tv_v4": 0, "mobile_dark_v4": 10, "mobile_light_v4": 24}
REPLAY = 12.0
GATE_RATE = 0.95
TAIL_CLIENT = "console_tv_v4"

PITCH = ((1.0, 1.0), (1.017, 1.007), (1.017, 1.0), (1.0, 1.007))
PITCH_NAMES = ("identity", "both-axes", "u-only", "v-only")
RADIUS = 0.6
ORIGINS = ((0.0, 0.0), (RADIUS, 0.0), (-RADIUS, 0.0), (0.0, RADIUS), (0.0, -RADIUS),
           (RADIUS, RADIUS), (RADIUS, -RADIUS), (-RADIUS, RADIUS), (-RADIUS, -RADIUS))
CANDIDATES = tuple((pu, pv, du, dv) for pu, pv in PITCH for du, dv in ORIGINS)
CANDIDATE_COUNT = len(CANDIDATES)
ARMS = ("C", "B", "S", "G")
SMOKE = {"census": 1, "fit": 2, "select": 1}
FEATURE_HIDDEN = 4
GEOMETRY_HIDDEN = 24
SELECTOR_STEPS = 300        # EXP-108b's step count, so arm S is a replication and not a cousin
SELECTOR_LR = 3e-3

TAIL_BOARDS = CLIENT_BOARDS[TAIL_CLIENT]
TAIL_GATE_BOARDS = int(math.ceil(GATE_RATE * TAIL_BOARDS))
TAIL_GAP = TAIL_GATE_BOARDS - COMMITTED_STAGE[TAIL_CLIENT]
TAIL_MOVE_BOARDS = COMMITTED_STAGE[TAIL_CLIENT] + int(math.ceil(0.10 * TAIL_GAP))
TAIL_CARRY_BOARDS = COMMITTED_STAGE[TAIL_CLIENT] + int(math.ceil(0.50 * TAIL_GAP))


def say(message):
    print(message, flush=True)


def at(pitch_u, pitch_v, du, dv):
    def build(lattice):
        return channel.Lattice(lattice.origin + du * lattice.u + dv * lattice.v,
                               lattice.u * pitch_u, lattice.v * pitch_v)

    return build


def exact_from_counts(block):
    return block["false_positive"] == 0 and block["false_negative"] == 0


def wrong_of(block):
    return 1.0 - (block["true_positive"] + block["true_negative"]) / block["known_cells"]


def radius_of(du, dv):
    return round(max(abs(du), abs(dv)), 6)


def geometry(pixels, stage):
    """Record geometry: nothing here reads a label, a client field or the read's output."""
    height, width = pixels.shape[:2]
    u = float(np.linalg.norm(stage.u))
    v = float(np.linalg.norm(stage.v))
    return np.array([width / 1000.0, height / 1000.0, width / max(1.0, height),
                     u, v, u / max(v, 1e-9), (10.0 * u) / width, (20.0 * v) / height,
                     stage.origin[0] / width, stage.origin[1] / height,
                     np.log(max(u * v, 1e-9))], dtype=np.float64)


GEOMETRY_WIDTH = 11


def candidate_parameters():
    rows = []
    for pitch_u, pitch_v, du, dv in CANDIDATES:
        rows.append([pitch_u, pitch_v, du, dv, radius_of(du, dv),
                     1.0 if (pitch_u, pitch_v) == (1.0, 1.0) else 0.0])
    return np.asarray(rows, dtype=np.float64)


CANDIDATE_PARAMETERS = candidate_parameters()


def feature_cube(pixels, stage):
    return np.stack([channel.rich_features(pixels, at(pu, pv, du, dv)(stage))
                     for pu, pv, du, dv in CANDIDATES])


def fit_read(load, fit_groups):
    identity, labels = [], []
    boards = 0
    for group in list(read._split_groups("training"))[:fit_groups]:
        for view in VIEWS:
            case, prepared, target = load(group, view, "training")
            known = target["known"].reshape(-1).numpy().astype(bool)
            if int(known.sum()) != channel.CELLS:
                continue
            pixels = raster(case.frame.image)
            truth = channel.granted_lattice(case.frame.state)
            identity.append(channel.rich_features(pixels, truth)[known])
            labels.append(target["occupied"].reshape(-1).numpy().astype(bool)[known])
            boards += 1
    if not identity:
        raise SystemExit("the fit population is empty")
    return channel.fit_mlp(np.vstack(identity), np.concatenate(labels)), boards


def build_feature_selector():
    import torch

    class FeatureSelector(torch.nn.Module):
        def __init__(self, width):
            super().__init__()
            self.encode = torch.nn.Linear(width, FEATURE_HIDDEN)
            self.head = torch.nn.Linear(2 * FEATURE_HIDDEN, 1)

        def forward(self, cube):
            hidden = torch.tanh(self.encode(cube))
            descriptor = torch.cat([hidden.mean(dim=2), hidden.max(dim=2).values], dim=-1)
            return self.head(descriptor)[..., 0]

    return FeatureSelector


def build_geometry_selector():
    import torch

    class GeometrySelector(torch.nn.Module):
        """Score a candidate from record geometry and the candidate's own parameters only."""

        def __init__(self):
            super().__init__()
            self.body = torch.nn.Sequential(torch.nn.Linear(GEOMETRY_WIDTH + 6, GEOMETRY_HIDDEN),
                                            torch.nn.GELU(),
                                            torch.nn.Linear(GEOMETRY_HIDDEN, 1))

        def forward(self, geometry_rows):
            # `geometry_rows` is `[boards, candidates, GEOMETRY_WIDTH + 6]`.
            return self.body(geometry_rows)[..., 0]

    return GeometrySelector


def geometry_rows(covariates):
    """Broadcast each record's geometry across the candidates and append their parameters."""
    repeated = np.broadcast_to(covariates[:, None, :],
                               (covariates.shape[0], CANDIDATE_COUNT, covariates.shape[1]))
    parameters = np.broadcast_to(CANDIDATE_PARAMETERS[None, :, :],
                                 (covariates.shape[0], CANDIDATE_COUNT, 6))
    return np.concatenate([repeated, parameters], axis=2).astype(np.float32)


def fit_selector(builder, inputs, targets, width=None, name="selector"):
    import torch

    torch.manual_seed(channel.SEED)
    model = builder()(width) if width is not None else builder()()
    x = torch.tensor(inputs, dtype=torch.float32)
    y = torch.tensor(targets, dtype=torch.long)
    optimizer = torch.optim.Adam(model.parameters(), lr=SELECTOR_LR)
    loss = None
    for _ in range(SELECTOR_STEPS):
        optimizer.zero_grad()
        loss = torch.nn.functional.cross_entropy(model(x), y)
        loss.backward()
        optimizer.step()
    model.eval()
    return {"model": model, "loss": round(float(loss.detach()), 6) if loss is not None else None,
            "parameters": int(sum(p.numel() for p in model.parameters())), "name": name}


def choose(selector, inputs):
    import torch

    with torch.no_grad():
        scores = selector["model"](torch.tensor(inputs[None], dtype=torch.float32))
    return int(torch.argmax(scores[0]).item())


def evaluate(card_commit, output, fit_groups, select_groups, census_groups, declared_ceiling):
    import torch
    base.single_thread(torch)

    from m2_stream_v4 import sample_case_v4
    from tetris_vision.losses import targets_for
    from tetris_vision.preprocess import prepare_image

    started = time.monotonic()

    def load(group_index, view, split):
        case = sample_case_v4(group_index, view, split, channel.SEED, space=read.SPACE)
        prepared = prepare_image(case.frame.image, max_side=read.MAX_SIDE)
        return case, prepared, targets_for(case.frame.state, prepared)

    def placement(case, target):
        pixels = raster(case.frame.image)
        truth = channel.granted_lattice(case.frame.state)
        stage = base.stage_or_none(pixels)
        if stage is None:
            raise SystemExit("the stage refused a board; the control cannot reproduce")
        known = target["known"].reshape(-1).numpy().astype(bool)
        labels = target["occupied"].reshape(-1).numpy().astype(bool)
        if int(known.sum()) != channel.CELLS:
            raise SystemExit("a board reached the instrument without all cells known")
        return pixels, truth, stage, known, labels

    fit_started = time.monotonic()
    control_model, fit_boards = fit_read(load, fit_groups)
    fit_seconds = round(time.monotonic() - fit_started, 3)
    say(f"control read fitted on {fit_boards} boards in {fit_seconds} s")

    cubes, covariate_rows, parameters, targets, select_boards = [], [], [], [], 0
    for group in list(read._split_groups("training"))[fit_groups:fit_groups + select_groups]:
        for view in VIEWS:
            case, prepared, target = load(group, view, "training")
            if int(target["known"].reshape(-1).numpy().astype(bool).sum()) != channel.CELLS:
                continue
            pixels, _, stage, known, labels = placement(case, target)
            cube = feature_cube(pixels, stage)
            logits = [channel.apply_mlp(control_model, frame) for frame in cube]
            wrong = [int(np.sum(((values > 0.0) != labels) & known)) for values in logits]
            cubes.append(cube.astype(np.float32))
            covariate_rows.append(geometry(pixels, stage))
            targets.append(int(np.argmin(wrong)))
            select_boards += 1
        parameters = None
    if not cubes:
        raise SystemExit("the selector population is empty")
    say(f"selector population {select_boards} boards x {CANDIDATE_COUNT} candidates at "
        f"{time.monotonic() - started:.1f} s")
    covariates = np.stack(covariate_rows)
    select_started = time.monotonic()
    feature_selector = fit_selector(build_feature_selector, np.stack(cubes), targets,
                                    width=channel.RICH_WIDTH, name="features")
    feature_seconds = round(time.monotonic() - select_started, 3)
    select_started = time.monotonic()
    geometry_selector = fit_selector(build_geometry_selector, geometry_rows(covariates), targets,
                                     name="geometry")
    geometry_seconds = round(time.monotonic() - select_started, 3)
    say(f"selectors fitted: features {feature_seconds} s loss {feature_selector['loss']}, "
        f"geometry {geometry_seconds} s loss {geometry_selector['loss']}")
    del cubes

    cases = []
    for group in list(read._split_groups("development"))[:census_groups]:
        for view in VIEWS:
            case, prepared, target = load(group, view, "development")
            if int(target["known"].reshape(-1).numpy().astype(bool).sum()) == channel.CELLS:
                cases.append((case, prepared, target))
    say(f"census population {len(cases)} boards at {time.monotonic() - started:.1f} s")

    rows, unsupported, replay_failures = [], 0, 0
    for case, prepared, target in cases:
        pixels, truth, stage, known, labels = placement(case, target)
        unit = 0.5 * (float(np.abs(truth.u).max()) + float(np.abs(truth.v).max()))
        supported = bool(price.supported(list(labels)))
        unsupported += int(not supported)
        truth_margin = [REPLAY if (cell and label) else (-REPLAY if cell else 0.0)
                        for cell, label in zip(known, labels)]
        _, replay_board, _, _ = decode_exact(truth_margin)
        replay_failures += int(not bool(np.array_equal(
            np.asarray(replay_board, dtype=bool) & known, labels & known)))

        cube = feature_cube(pixels, stage)
        logits = [channel.apply_mlp(control_model, frame) for frame in cube]
        blocks = [channel.counts(values, labels, known) for values in logits]
        exact = [exact_from_counts(block) for block in blocks]
        granted_block = channel.counts(
            channel.apply_mlp(control_model, channel.rich_features(pixels, truth)), labels, known)
        covariate = geometry(pixels, stage)

        chosen = {"S": choose(feature_selector, cube),
                  "G": choose(geometry_selector, geometry_rows(covariate[None])[0])}

        def decoded_at(index):
            margin = [float(value) if cell else 0.0 for cell, value in zip(known, logits[index])]
            _, board, _, _ = decode_exact(margin)
            board = np.asarray(board, dtype=bool)
            return (exact_from_counts(channel.counts(board.astype(np.float64), labels, known)),
                    int(np.sum((board != labels) & known)))

        row = {"client": case.record.get("client"),
               "case": case.record.get("sample_id") or case.record.get("name"),
               "stage_displacement": round(base.displacement(stage, truth, unit), 6),
               "truth_supported": supported,
               "c_stage_exact": exact[0], "c_stage_error": round(wrong_of(blocks[0]), 6),
               "c_granted_exact": exact_from_counts(granted_block),
               "candidate_exact": exact,
               "candidate_error": [round(wrong_of(block), 6) for block in blocks],
               "reach_exact": any(exact),
               "geometry": [round(float(value), 6) for value in covariate],
               "selector_choice": chosen["S"], "selector_radius": radius_of(CANDIDATES[chosen["S"]][2],
                                                                           CANDIDATES[chosen["S"]][3]),
               "geometry_choice": chosen["G"],
               "geometry_radius": radius_of(CANDIDATES[chosen["G"]][2], CANDIDATES[chosen["G"]][3]),
               "s_exact": exact[chosen["S"]], "s_error": round(wrong_of(blocks[chosen["S"]]), 6),
               "g_exact": exact[chosen["G"]], "g_error": round(wrong_of(blocks[chosen["G"]]), 6)}
        row["s_decoded_exact"], row["s_decoded_wrong"] = decoded_at(chosen["S"])
        row["g_decoded_exact"], row["g_decoded_wrong"] = decoded_at(chosen["G"])
        rows.append(row)
        if len(rows) % 100 == 0:
            say(f"census {len(rows)}/{len(cases)} boards at {time.monotonic() - started:.1f} s")

    scored = [row for row in rows if row["truth_supported"]]
    clients = sorted({row["client"] for row in scored})

    # The label-chosen per-client rule: the family's best pitch pair at the stage origin for each client.
    oracle = {}
    for client in clients:
        group = [row for row in scored if row["client"] == client]
        best = max(range(len(PITCH)),
                   key=lambda index: sum(1 for row in group
                                         if row["candidate_exact"][index * len(ORIGINS)]))
        index = best * len(ORIGINS)
        oracle[client] = {
            "pitch": PITCH_NAMES[best], "candidate": index,
            "exact": sum(1 for row in group if row["candidate_exact"][index]),
            "error": round(sum(row["candidate_error"][index] for row in group) / len(group), 6),
            "decoded_exact": sum(1 for row in group if row["candidate_exact"][index]),
            "boards": len(group)}
    for client in clients:
        group = [row for row in scored if row["client"] == client]
        index = oracle[client]["candidate"]
        decoded = 0
        for row in group:
            if row["candidate_exact"][index]:
                decoded += 1
        oracle[client]["decoded_exact"] = decoded

    def summarise(flag):
        out = {}
        for client in clients:
            group = [row for row in scored if row["client"] == client]
            out[client] = sum(1 for row in group if row[flag])
        return out

    by_client = {}
    for client in clients:
        group = [row for row in scored if row["client"] == client]
        by_client[client] = {
            "boards": len(group),
            "c_stage_exact": sum(1 for row in group if row["c_stage_exact"]),
            "c_stage_error": round(sum(row["c_stage_error"] for row in group) / len(group), 6),
            "c_granted_exact": sum(1 for row in group if row["c_granted_exact"]),
            "reach_exact": sum(1 for row in group if row["reach_exact"]),
            "s_exact": sum(1 for row in group if row["s_exact"]),
            "s_error": round(sum(row["s_error"] for row in group) / len(group), 6),
            "s_decoded_exact": sum(1 for row in group if row["s_decoded_exact"]),
            "g_exact": sum(1 for row in group if row["g_exact"]),
            "g_error": round(sum(row["g_error"] for row in group) / len(group), 6),
            "g_decoded_exact": sum(1 for row in group if row["g_decoded_exact"]),
            "g_decoded_wrong": sum(row["g_decoded_wrong"] for row in group),
            "oracle_exact": oracle[client]["exact"],
            "geometry_radius": {f"{key:g}": sum(1 for row in group
                                               if f"{row['geometry_radius']:g}" == f"{key:g}")
                                for key in sorted({row["geometry_radius"] for row in group},
                                                  key=float)},
        }

    sums = {"boards": sum(v["boards"] for v in by_client.values()),
            "stage": sum(v["c_stage_exact"] for v in by_client.values()),
            "granted": sum(v["c_granted_exact"] for v in by_client.values()),
            "reach": sum(v["reach_exact"] for v in by_client.values()),
            "s": sum(v["s_exact"] for v in by_client.values()),
            "s_decoded": sum(v["s_decoded_exact"] for v in by_client.values()),
            "g": sum(v["g_exact"] for v in by_client.values()),
            "g_decoded": sum(v["g_decoded_exact"] for v in by_client.values()),
            "oracle": sum(v["oracle_exact"] for v in by_client.values())}
    no_regression = all(by_client[client]["g_exact"] >= COMMITTED_STAGE[client] for client in clients)
    served = [client for client in clients
              if by_client[client]["g_exact"] >= oracle[client]["exact"]]
    regressed = [client for client in clients
                 if by_client[client]["g_exact"] < COMMITTED_STAGE[client]]

    reproduced = all(by_client.get(client, {}).get("c_stage_exact") == pair[0]
                     and by_client.get(client, {}).get("c_granted_exact") == pair[1]
                     for client, pair in CONTROL_BY_CLIENT.items())
    control_stage = sum(1 for row in scored if row["c_stage_exact"])
    control_granted = sum(1 for row in scored if row["c_granted_exact"])
    control_stage_all = sum(1 for row in rows if row["c_stage_exact"])
    control_granted_all = sum(1 for row in rows if row["c_granted_exact"])
    client_rows = {client: sum(1 for row in rows if row["client"] == client) for client in clients}
    control = {
        "denominators": {"all_rows": len(rows), "representable": len(scored)},
        "stage_exact": control_stage, "stage_exact_all": control_stage_all,
        "granted_exact": control_granted, "granted_exact_all": control_granted_all,
        "required": {"stage_exact": CONTROL_STAGE, "stage_exact_all": CONTROL_STAGE,
                     "granted_exact": CONTROL_GRANTED_REPRESENTABLE,
                     "granted_exact_all": CONTROL_GRANTED,
                     "all_rows": CONTROL_BOARDS, "representable": CONTROL_REPRESENTABLE},
        "sums": {"rows": sum(client_rows.values()),
                 "representable": sums["boards"],
                 "stage_exact": sums["stage"], "granted_exact": sums["granted"]},
        "by_client": {client: {"rows": client_rows.get(client),
                               "representable": by_client.get(client, {}).get("boards"),
                               "stage_exact": by_client.get(client, {}).get("c_stage_exact"),
                               "granted_exact": by_client.get(client, {}).get("c_granted_exact"),
                               "required": list(CONTROL_BY_CLIENT[client])}
                      for client in CONTROL_BY_CLIENT},
        "passed": bool(len(rows) == CONTROL_BOARDS and len(scored) == CONTROL_REPRESENTABLE
                       and control_stage == CONTROL_STAGE and control_stage_all == CONTROL_STAGE
                       and control_granted == CONTROL_GRANTED_REPRESENTABLE
                       and control_granted_all == CONTROL_GRANTED
                       and sum(client_rows.values()) == CONTROL_BOARDS
                       and sums["boards"] == CONTROL_REPRESENTABLE
                       and sums["stage"] == CONTROL_STAGE
                       and sums["granted"] == CONTROL_GRANTED_REPRESENTABLE
                       and all(client_rows.get(client) == expected
                               for client, expected in CLIENT_ROWS.items())
                       and all(by_client.get(client, {}).get("boards") == expected
                               for client, expected in CLIENT_BOARDS.items())
                       and reproduced)}

    if not control["passed"]:
        verdict = "selection-refusal"
    elif regressed:
        verdict = "selection-trades"
    elif not served:
        verdict = "selection-safe-inert"
    else:
        verdict = "selection-holds"

    report = {
        "instrument": "exp109-selection", "card": CARD, "card_commit": card_commit,
        "seed": channel.SEED, "space": read.SPACE, "tail_client": TAIL_CLIENT,
        "declared": {"candidates": [list(candidate) for candidate in CANDIDATES],
                     "candidate_count": CANDIDATE_COUNT,
                     "pitch": [list(pair) for pair in PITCH], "pitch_names": list(PITCH_NAMES),
                     "origins": [list(origin) for origin in ORIGINS], "radius": RADIUS,
                     "arms": list(ARMS), "fit_groups": fit_groups, "fit_boards": fit_boards,
                     "selector_groups": select_groups, "selector_boards": select_boards,
                     "feature_hidden": FEATURE_HIDDEN, "geometry_hidden": GEOMETRY_HIDDEN,
                     "selector_steps": SELECTOR_STEPS, "selector_lr": SELECTOR_LR,
                     "feature_parameters": feature_selector["parameters"],
                     "geometry_parameters": geometry_selector["parameters"],
                     "geometry_width": GEOMETRY_WIDTH,
                     "census_groups": census_groups, "census_boards": len(cases),
                     "control_stage": CONTROL_STAGE, "control_granted": CONTROL_GRANTED,
                     "control_granted_representable": CONTROL_GRANTED_REPRESENTABLE,
                     "control_by_client": {c: list(p) for c, p in CONTROL_BY_CLIENT.items()},
                     "client_rows": dict(CLIENT_ROWS), "client_boards": dict(CLIENT_BOARDS),
                     "committed_stage": dict(COMMITTED_STAGE),
                     "tail_gate_boards": TAIL_GATE_BOARDS, "tail_gap": TAIL_GAP,
                     "tail_move_boards": TAIL_MOVE_BOARDS,
                     "tail_carry_boards": TAIL_CARRY_BOARDS,
                     "replay_margin": REPLAY,
                     "decoder": "EXP-082's committed exact support decode, imported unchanged",
                     "geometry_inputs": "image size, aspect, stage cell pitch and anisotropy, "
                                        "board pixel extent and position, cell area; no client "
                                        "field, no label and no read output"},
        "control": control,
        "fit": {"read_seconds": fit_seconds, "feature_seconds": feature_seconds,
                "geometry_seconds": geometry_seconds,
                "feature_loss": feature_selector["loss"], "geometry_loss": geometry_selector["loss"]},
        "census": {"boards": len(rows), "reachable": len(scored),
                   "unsupported_truths": unsupported, "replay_failures": replay_failures},
        "by_client": by_client, "oracle": oracle, "sums": sums,
        "decision": {"verdict": verdict, "result_admissible": bool(control["passed"]),
                     "no_regression": bool(no_regression), "regressed_clients": regressed,
                     "clients_served": served,
                     "bars": {"gate": TAIL_GATE_BOARDS, "move": TAIL_MOVE_BOARDS,
                              "carry": TAIL_CARRY_BOARDS}},
        "status": "scored" if control["passed"] else "void",
        "boards": rows,
        "elapsed_seconds": round(time.monotonic() - started, 3),
        "within_declared_ceiling": bool(time.monotonic() - started <= declared_ceiling),
    }
    path = Path(output)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    say(f"control: {control_stage}/{len(scored)} stage, {control_granted}/{len(scored)} granted "
        f"({control_stage_all}/{len(rows)} and {control_granted_all}/{len(rows)} over all rows) -> "
        f"{'passed' if control['passed'] else 'REFUSED'}")
    say(f"verdict {verdict}: geometry {sums['g']} exact of {sums['boards']} "
        f"({by_client[TAIL_CLIENT]['g_exact']} tail), features {sums['s']}, oracle {sums['oracle']}; "
        f"no-regression {no_regression}, regressed {regressed or 'none'}")
    if not control["passed"]:
        say("REFUSED: the control did not reproduce, so every arm number above is a diagnostic "
            "and not a result")
    say(f"report {path.as_posix()}")


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--output", required=True)
    parser.add_argument("--card-commit", default="")
    parser.add_argument("--fit-groups", type=int, default=FIT_GROUPS)
    parser.add_argument("--select-groups", type=int, default=SELECT_GROUPS)
    parser.add_argument("--census-groups", type=int, default=CENSUS_GROUPS)
    parser.add_argument("--declared-ceiling", type=int, default=2700)
    parser.add_argument("--smoke", action="store_true")
    args = parser.parse_args()
    require_bounded_job()
    fit_groups, select_groups, census_groups = (args.fit_groups, args.select_groups,
                                                args.census_groups)
    if args.smoke:
        fit_groups, select_groups = SMOKE["fit"], SMOKE["select"]
        census_groups = SMOKE["census"]
    evaluate(args.card_commit, args.output, fit_groups, select_groups, census_groups,
             args.declared_ceiling)


if __name__ == "__main__":
    main()
