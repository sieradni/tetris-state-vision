"""EXP-110: selection over the full record-observable covariate set.

EXP-109b closed the client-free selection route on eleven image-derived covariates (size, aspect, cell pitch,
anisotropy, board extent and position, cell area) and named, unclaimed, that **keypoint scale and spread** and
**per-record colour/skin statistics** were never tested. This pass supplies them: the same family, the same
`36` placements, the same decode, the same `30`-board selector population and the same `300` steps, with arm
`G5` seeing `26` covariates - the eleven, six measuring the grid-line peaks' spread against the stage's own
lattice, and nine measuring the record's colour and skin.

Arms: `S` (EXP-108b's feature selector, a replication), `G4` (EXP-109b's geometry arm, continuity), `G5` (the
object of this pass), `P` (the label-chosen per-client pair, an instrument). The instrument also prints each
covariate's per-client mean and spread and its separability between the two mobile clients, so the reason a
verdict gets is measured rather than argued.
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

CARD = "EXP-110b"
REPLACES = "EXP-110"
FIT_GROUPS = 64
SELECT_GROUPS = 10          # 30 boards x 3 views: EXP-109b's population, so arm S is a replication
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
SELECTOR_REPLICATION = {"console_tv_v4": 2, "mobile_dark_v4": 2, "mobile_light_v4": 44}
GEOMETRY_STAGE = {"console_tv_v4": 0, "mobile_dark_v4": 2, "mobile_light_v4": 3}
ORACLE_STAGE = {"console_tv_v4": 2, "mobile_dark_v4": 15, "mobile_light_v4": 43}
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
ARMS = ("C", "B", "S", "G4", "G5")
SMOKE = {"census": 1, "fit": 2, "select": 1}
FEATURE_HIDDEN = 4
COVARIATE_HIDDEN = 24
SELECTOR_STEPS = 300
SELECTOR_LR = 3e-3

TAIL_BOARDS = CLIENT_BOARDS[TAIL_CLIENT]
TAIL_GATE_BOARDS = int(math.ceil(GATE_RATE * TAIL_BOARDS))
TAIL_GAP = TAIL_GATE_BOARDS - COMMITTED_STAGE[TAIL_CLIENT]
TAIL_MOVE_BOARDS = COMMITTED_STAGE[TAIL_CLIENT] + int(math.ceil(0.10 * TAIL_GAP))
TAIL_CARRY_BOARDS = COMMITTED_STAGE[TAIL_CLIENT] + int(math.ceil(0.50 * TAIL_GAP))

GEOMETRY_NAMES = ("width_k", "height_k", "aspect", "pitch_u", "pitch_v", "anisotropy",
                  "board_w_share", "board_h_share", "origin_x_share", "origin_y_share", "log_cell_area")
SPREAD_NAMES = ("spread_u_cells", "spread_v_cells", "found_u_share", "found_v_share",
                "strength_u", "strength_v")
COLOUR_NAMES = ("red", "green", "blue", "luma_mean", "luma_sd", "saturation", "hue_cos", "hue_sin",
                "gradient_energy")
COVARIATE_NAMES = GEOMETRY_NAMES + SPREAD_NAMES + COLOUR_NAMES
COVARIATE_WIDTH = len(COVARIATE_NAMES)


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


def keypoint_spread(pixels, stage):
    """Grid-line peaks against the stage's own lattice: how far the keypoints scatter, in cells.

    The stage returns a lattice, not a keypoint list, so the keypoints are measured where they are visible: the
    raster's column and row edge profiles, compared with the lines the stage's lattice predicts. `spread_*` is
    the standard deviation of the best peak's offset in cells, `found_*` the share of predicted lines with a peak
    inside half a cell, and `strength_*` the mean peak height over the profile's mean.
    """
    grey = np.asarray(pixels, dtype=np.float64).mean(2)
    energy_u = np.abs(np.diff(grey, axis=1)).sum(0)
    energy_v = np.abs(np.diff(grey, axis=0)).sum(1)
    height, width = grey.shape

    def measure(profile, positions, pitch, limit):
        offsets, heights = [], []
        for position in positions:
            low = int(max(0, math.floor(position - 0.5 * pitch)))
            high = int(min(len(profile), math.ceil(position + 0.5 * pitch) + 1))
            if high <= low:
                continue
            window = profile[low:high]
            index = int(np.argmax(window)) + low
            heights.append(float(window.max()))
            offsets.append((index - position) / max(pitch, 1e-9))
        if not offsets:
            return 0.0, 0.0, 0.0
        offsets = np.asarray(offsets)
        inside = np.abs(offsets) <= 0.5
        reference = float(np.mean(heights)) if heights else 0.0
        return (float(np.std(offsets[inside])) if inside.any() else 0.0,
                float(inside.mean()),
                float(reference / max(float(profile.mean()), 1e-9)))

    u = stage.u
    v = stage.v
    pitch_u = float(np.linalg.norm(u))
    pitch_v = float(np.linalg.norm(v))
    columns = [stage.origin + column * u + 10.0 * v for column in range(11)]
    rows = [stage.origin + 5.0 * u + row * v for row in range(21)]
    spread_u, found_u, strength_u = measure(energy_u, [point[0] for point in columns], pitch_u, width)
    spread_v, found_v, strength_v = measure(energy_v, [point[1] for point in rows], pitch_v, height)
    return np.array([spread_u, spread_v, found_u, found_v, strength_u, strength_v], dtype=np.float64)


def colour_statistics(pixels):
    """The record's own colour and skin: means, spread, saturation, hue and sharpness. No label is read."""
    values = np.asarray(pixels, dtype=np.float64) / 255.0
    red, green, blue = values[..., 0], values[..., 1], values[..., 2]
    luma = 0.299 * red + 0.587 * green + 0.114 * blue
    high = values.max(axis=2)
    low = values.min(axis=2)
    saturation = np.where(high > 1e-6, (high - low) / np.maximum(high, 1e-6), 0.0)
    delta = np.maximum(high - low, 1e-6)
    hue = np.where(high == red, ((green - blue) / delta) % 6.0,
                   np.where(high == green, (blue - red) / delta + 2.0, (red - green) / delta + 4.0))
    angle = hue * (math.pi / 3.0)
    weight = saturation.reshape(-1)
    total = float(weight.sum())
    cosine = float((np.cos(angle).reshape(-1) * weight).sum() / total) if total > 1e-9 else 0.0
    sine = float((np.sin(angle).reshape(-1) * weight).sum() / total) if total > 1e-9 else 0.0
    gradient = float(np.abs(np.diff(luma, axis=0)).mean() + np.abs(np.diff(luma, axis=1)).mean())
    return np.array([float(red.mean()), float(green.mean()), float(blue.mean()),
                     float(luma.mean()), float(luma.std()), float(saturation.mean()),
                     cosine, sine, gradient], dtype=np.float64)


def record_covariates(pixels, stage):
    """Every covariate this pass allows: the eleven of EXP-109b plus spread and colour."""
    return np.concatenate([geometry(pixels, stage), keypoint_spread(pixels, stage),
                           colour_statistics(pixels)])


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


def covariate_rows(covariates):
    """Broadcast each record's covariates across the candidates and append their parameters."""
    repeated = np.broadcast_to(covariates[:, None, :],
                               (covariates.shape[0], CANDIDATE_COUNT, covariates.shape[1]))
    parameters = np.broadcast_to(CANDIDATE_PARAMETERS[None, :, :],
                                 (covariates.shape[0], CANDIDATE_COUNT, 6))
    return np.concatenate([repeated, parameters], axis=2).astype(np.float32)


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


def build_covariate_selector():
    import torch

    class CovariateSelector(torch.nn.Module):
        """Score a candidate from record covariates and the candidate's own parameters only."""

        def __init__(self, width):
            super().__init__()
            self.body = torch.nn.Sequential(torch.nn.Linear(width + 6, COVARIATE_HIDDEN),
                                            torch.nn.GELU(),
                                            torch.nn.Linear(COVARIATE_HIDDEN, 1))

        def forward(self, rows):
            return self.body(rows)[..., 0]

    return CovariateSelector


def fit_selector(builder, inputs, targets, width=None, name="selector"):
    import torch

    torch.manual_seed(channel.SEED)
    model = builder()(width)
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
    with torch.no_grad():
        fitted = int((torch.argmax(model(x), dim=-1) == y).sum().item())
    return {"model": model, "loss": round(float(loss.detach()), 6) if loss is not None else None,
            "parameters": int(sum(p.numel() for p in model.parameters())), "name": name,
            "train_accuracy": round(fitted / len(targets), 6)}


def choose(selector, inputs):
    import torch

    with torch.no_grad():
        scores = selector["model"](torch.tensor(inputs[None], dtype=torch.float32))
    return int(torch.argmax(scores[0]).item())


def separability(matrix, clients):
    """Per-covariate per-client mean and spread, and the gaps that decide whether a scorer can tell them apart."""
    table, gaps = {}, []
    names = COVARIATE_NAMES[:matrix.shape[1]]
    for index, name in enumerate(names):
        column = matrix[:, index]
        entry = {}
        for client in clients:
            values = matrix[np.asarray(clients) == client, index]
            entry[client] = {"mean": round(float(values.mean()), 6),
                             "sd": round(float(values.std()), 6)}
        # The distinct client set, not the per-board label list: filtering the labels gave 290 entries, so
        # `len(mobile) == 2` was never true and every gap printed `0.0` (V-328, EXP-110b).
        distinct = sorted(set(clients))
        mobile = [client for client in distinct if client.startswith("mobile")]
        console = [client for client in distinct if client.startswith("console")]
        table[name] = entry
        if len(mobile) == 2:
            left, right = (np.asarray(matrix[np.asarray(clients) == client, index])
                           for client in mobile)
            pooled = math.sqrt(0.5 * (float(left.var()) + float(right.var()))) or 1e-9
            gap = abs(float(left.mean()) - float(right.mean())) / pooled
        else:
            gap = 0.0
        if console:
            reference = np.asarray(matrix[np.asarray(clients) == console[0], index])
            others = np.asarray(matrix[[client.startswith("mobile") for client in clients], index])
            pooled = math.sqrt(0.5 * (float(reference.var()) + float(others.var()))) or 1e-9
            against = abs(float(reference.mean()) - float(others.mean())) / pooled
        else:
            against = 0.0
        gaps.append({"name": name, "mobile_gap": round(gap, 6), "console_gap": round(against, 6)})
    gaps.sort(key=lambda item: item["mobile_gap"], reverse=True)
    return {"by_client": table, "gaps": gaps}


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

    cubes, covariates_fit, targets, select_boards = [], [], [], 0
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
            covariates_fit.append(record_covariates(pixels, stage))
            targets.append(int(np.argmin(wrong)))
            select_boards += 1
    if not cubes:
        raise SystemExit("the selector population is empty")
    say(f"selector population {select_boards} boards x {CANDIDATE_COUNT} candidates at "
        f"{time.monotonic() - started:.1f} s")
    covariates = np.stack(covariates_fit)
    full_rows = covariate_rows(covariates)
    partial_rows = covariate_rows(covariates[:, :len(GEOMETRY_NAMES)])

    fitted = {}
    for name, builder, inputs, width in (
            ("features", build_feature_selector, np.stack(cubes), channel.RICH_WIDTH),
            ("geometry", build_covariate_selector, partial_rows, len(GEOMETRY_NAMES)),
            ("covariates", build_covariate_selector, full_rows, COVARIATE_WIDTH)):
        began = time.monotonic()
        fitted[name] = fit_selector(builder, inputs, targets, width=width, name=name)
        fitted[name]["seconds"] = round(time.monotonic() - began, 3)
        say(f"  {name}: loss {fitted[name]['loss']}, train accuracy "
            f"{fitted[name]['train_accuracy']}, {fitted[name]['seconds']} s")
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
        covariates_here = record_covariates(pixels, stage)

        chosen = {"S": choose(fitted["features"], cube),
                  "G4": choose(fitted["geometry"], covariate_rows(covariates_here[:len(GEOMETRY_NAMES)][None])[0]),
                  "G5": choose(fitted["covariates"], covariate_rows(covariates_here[None])[0])}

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
               "covariates": [round(float(value), 6) for value in covariates_here]}
        for arm in ("S", "G4", "G5"):
            index = chosen[arm]
            row[f"{arm.lower()}_choice"] = index
            row[f"{arm.lower()}_radius"] = radius_of(CANDIDATES[index][2], CANDIDATES[index][3])
            row[f"{arm.lower()}_exact"] = exact[index]
            row[f"{arm.lower()}_error"] = round(wrong_of(blocks[index]), 6)
            row[f"{arm.lower()}_decoded_exact"], row[f"{arm.lower()}_decoded_wrong"] = decoded_at(index)
        rows.append(row)
        if len(rows) % 100 == 0:
            say(f"census {len(rows)}/{len(cases)} boards at {time.monotonic() - started:.1f} s")

    scored = [row for row in rows if row["truth_supported"]]
    clients = sorted({row["client"] for row in scored})

    oracle = {}
    for client in clients:
        group = [row for row in scored if row["client"] == client]
        best = max(range(len(PITCH)),
                   key=lambda index: sum(1 for row in group
                                         if row["candidate_exact"][index * len(ORIGINS)]))
        index = best * len(ORIGINS)
        oracle[client] = {"pitch": PITCH_NAMES[best], "candidate": index,
                          "exact": sum(1 for row in group if row["candidate_exact"][index]),
                          "error": round(sum(row["candidate_error"][index] for row in group)
                                         / len(group), 6),
                          "boards": len(group)}
        oracle[client]["decoded_exact"] = oracle[client]["exact"]

    by_client = {}
    for client in clients:
        group = [row for row in scored if row["client"] == client]
        entry = {"boards": len(group),
                 "c_stage_exact": sum(1 for row in group if row["c_stage_exact"]),
                 "c_stage_error": round(sum(row["c_stage_error"] for row in group) / len(group), 6),
                 "c_granted_exact": sum(1 for row in group if row["c_granted_exact"]),
                 "reach_exact": sum(1 for row in group if row["reach_exact"]),
                 "oracle_exact": oracle[client]["exact"]}
        for arm in ("s", "g4", "g5"):
            entry[f"{arm}_exact"] = sum(1 for row in group if row[f"{arm}_exact"])
            entry[f"{arm}_error"] = round(sum(row[f"{arm}_error"] for row in group) / len(group), 6)
            entry[f"{arm}_decoded_exact"] = sum(1 for row in group if row[f"{arm}_decoded_exact"])
            entry[f"{arm}_radius"] = {f"{key:g}": sum(1 for row in group
                                                      if f"{row[f'{arm}_radius']:g}" == f"{key:g}")
                                      for key in sorted({row[f"{arm}_radius"] for row in group},
                                                        key=float)}
        by_client[client] = entry

    sums = {"boards": sum(v["boards"] for v in by_client.values()),
            "stage": sum(v["c_stage_exact"] for v in by_client.values()),
            "granted": sum(v["c_granted_exact"] for v in by_client.values()),
            "reach": sum(v["reach_exact"] for v in by_client.values()),
            "oracle": sum(v["oracle_exact"] for v in by_client.values())}
    for arm in ("s", "g4", "g5"):
        sums[arm] = sum(v[f"{arm}_exact"] for v in by_client.values())
        sums[f"{arm}_decoded"] = sum(v[f"{arm}_decoded_exact"] for v in by_client.values())

    regressed = [client for client in clients
                 if by_client[client]["g5_exact"] < COMMITTED_STAGE[client]]
    served = [client for client in clients
              if by_client[client]["g5_exact"] >= oracle[client]["exact"]]
    no_regression = not regressed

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
                 "stage_exact": sums["stage"], "granted_exact": sums["granted"],
                 "reach": sums["reach"], "selector": sums["s"],
                 "geometry": sums["g4"], "covariates": sums["g5"], "oracle": sums["oracle"]},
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

    replication = {client: by_client.get(client, {}).get("s_exact") for client in clients}
    geometry_stage = {client: by_client.get(client, {}).get("g4_exact") for client in clients}
    replication_ok = replication == {client: SELECTOR_REPLICATION[client] for client in clients}
    continuity_ok = geometry_stage == {client: GEOMETRY_STAGE[client] for client in clients}

    matrix = np.asarray([[row["covariates"][index] for index in range(COVARIATE_WIDTH)]
                         for row in scored])
    labels_of = [row["client"] for row in scored]
    separation = separability(matrix, labels_of)

    table_ok = any(item["mobile_gap"] > 0.0 for item in separation["gaps"])
    if not control["passed"]:
        verdict = "covariate-refusal"
    elif not replication_ok or not continuity_ok or not table_ok:
        verdict = "covariate-refusal"
    elif regressed:
        verdict = "covariate-trades"
    elif not served:
        verdict = "covariate-safe-inert"
    else:
        verdict = "covariate-holds"

    report = {
        "instrument": "exp110-covariates", "card": CARD, "card_commit": card_commit,
        "seed": channel.SEED, "space": read.SPACE, "tail_client": TAIL_CLIENT,
        "declared": {"candidates": [list(candidate) for candidate in CANDIDATES],
                     "candidate_count": CANDIDATE_COUNT,
                     "pitch": [list(pair) for pair in PITCH], "pitch_names": list(PITCH_NAMES),
                     "origins": [list(origin) for origin in ORIGINS], "radius": RADIUS,
                     "arms": list(ARMS), "fit_groups": fit_groups, "fit_boards": fit_boards,
                     "selector_groups": select_groups, "selector_boards": select_boards,
                     "feature_hidden": FEATURE_HIDDEN, "covariate_hidden": COVARIATE_HIDDEN,
                     "selector_steps": SELECTOR_STEPS, "selector_lr": SELECTOR_LR,
                     "covariate_names": list(COVARIATE_NAMES), "covariate_width": COVARIATE_WIDTH,
                     "geometry_width": len(GEOMETRY_NAMES), "spread_width": len(SPREAD_NAMES),
                     "colour_width": len(COLOUR_NAMES),
                     "census_groups": census_groups, "census_boards": len(cases),
                     "control_stage": CONTROL_STAGE, "control_granted": CONTROL_GRANTED,
                     "control_granted_representable": CONTROL_GRANTED_REPRESENTABLE,
                     "control_by_client": {c: list(p) for c, p in CONTROL_BY_CLIENT.items()},
                     "client_rows": dict(CLIENT_ROWS), "client_boards": dict(CLIENT_BOARDS),
                     "committed_stage": dict(COMMITTED_STAGE),
                     "selector_replication": dict(SELECTOR_REPLICATION),
                     "geometry_stage": dict(GEOMETRY_STAGE),
                     "oracle_stage": dict(ORACLE_STAGE),
                     "tail_gate_boards": TAIL_GATE_BOARDS, "tail_gap": TAIL_GAP,
                     "tail_move_boards": TAIL_MOVE_BOARDS, "tail_carry_boards": TAIL_CARRY_BOARDS,
                     "replay_margin": REPLAY,
                     "decoder": "EXP-082's committed exact support decode, imported unchanged",
                     "covariate_sources": "image size, the stage lattice's own basis and origin, the "
                                          "raster's grid-line edge profiles against that lattice, and the "
                                          "record's RGB/luma/saturation/hue/gradient statistics; no client "
                                          "field, no label and no read output"},
        "control": control,
        "fit": {name: {key: value for key, value in fitted[name].items() if key != "model"}
                for name in fitted} | {"read_seconds": fit_seconds},
        "census": {"boards": len(rows), "reachable": len(scored),
                   "unsupported_truths": unsupported, "replay_failures": replay_failures},
        "by_client": by_client, "oracle": oracle, "sums": sums, "separability": separation,
        "decision": {"verdict": verdict, "result_admissible": bool(control["passed"]),
                     "no_regression": bool(no_regression), "regressed_clients": regressed,
                     "clients_served": served,
                     "selector_replication": replication, "replication_ok": bool(replication_ok),
                     "geometry_stage": geometry_stage, "continuity_ok": bool(continuity_ok),
                     "separability_ok": bool(table_ok),
                     "largest_mobile_gap": separation["gaps"][0] if separation["gaps"] else None,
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
    say("per client, stage / S / G4 / G5 / oracle: " + ", ".join(
        f"{client.replace('_v4', '').replace('_tv', '')} "
        f"{by_client[client]['c_stage_exact']}/{by_client[client]['s_exact']}"
        f"/{by_client[client]['g4_exact']}/{by_client[client]['g5_exact']}"
        f"/{oracle[client]['exact']}" for client in clients))
    say("separable on (mobile gap, console gap): " + ", ".join(
        f"{item['name']} {item['mobile_gap']:.3f}/{item['console_gap']:.3f}"
        for item in separation["gaps"][:6]))
    say(f"separability table: {'computed' if table_ok else 'BROKEN (every mobile gap is zero)'}")
    say(f"verdict {verdict}: covariates {sums['g5']} exact of {sums['boards']} "
        f"({by_client[TAIL_CLIENT]['g5_exact']} tail), geometry {sums['g4']}, features {sums['s']}, "
        f"oracle {sums['oracle']}; no-regression {no_regression}, regressed {regressed or 'none'}")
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
