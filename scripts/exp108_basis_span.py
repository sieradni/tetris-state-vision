"""EXP-108: the basis-spanning family - can any declared scale-and-shift recover the tail client?

EXP-107 refused single-axis *translation* of the stage's own basis with reach `0` on `console_tv_v4` and
scoped that refusal to translation. Its cause probe measured what the residual is: rotation exactly `0.0`
degrees, and a **pitch** error - the stage's cells are `1.86%` too small at the median, `27` of `146` boards
within `0.6%`, and `20` of `mobile_light_v4`'s `24` recovered boards in-band. This card spans the basis:
each candidate scales the stage's `u` and `v` independently and then shifts the origin in two dimensions.

Declared family (`36` placements per board, priced in the card at the measured `0.1475` s per placement):

  pitch   `(1.000, 1.000)` identity, `(1.017, 1.007)` the two axes' measured medians, `(1.017, 1.000)` and
          `(1.000, 1.007)` each axis alone, so the report can attribute a gain to `u` or to `v` rather than to
          "pitch" as a block. The multipliers are the reciprocal of the measured pitch ratios (`0.983017`
          along `u`, `0.993072` along `v`), not a widening.
  origin  the stage's own origin and the eight points at `0.6` cells on both axes and both diagonals.

Arms:

  C  the committed read at the stage lattice. The control: it must reproduce `34` stage / `301` granted of
     `446` and per client `0`/`10`/`24` and `106`/`44`/`150`, or the pass is `basis-refusal`.
  B  the family's **oracle reach**, no fit and no selection: the same read at all `36` placements, reported
     per pitch pair and per radius, with the best candidate beside it. It is a bound, never a product.
  S  one mechanism: the supervised selector of EXP-107, unchanged in form, scored over the `36` placements
     from their per-cell features alone - it never sees the read's output.
  F  the **exactness falloff**, an instrument: the read at the granted lattice displaced by
     `{0, 0.03, 0.06, 0.12, 0.25}` cells on both axes at once. It measures the radius a candidate grid must
     resolve, which is what decides whether a discrete family can ever be exact.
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

FIT_GROUPS = 64
SELECT_GROUPS = 10           # 30 boards x 3 views, disjoint from the census
VIEWS = (0, 1, 2)
CENSUS_GROUPS = 200
CARD = "EXP-108b"
REPLACES = "EXP-108"
CONTROL_STAGE = 34
CONTROL_GRANTED = 301           # over all `446` rows: one granted-exact board has an unsupported truth
CONTROL_GRANTED_REPRESENTABLE = 300   # over the `444` representable boards, which are the scored census
CONTROL_BOARDS = 446
CONTROL_REPRESENTABLE = 444
# `(stage exact, granted exact)` per client on the `444` representable boards, from the committed EXP-106
# report; the board count is separate because the bars are drawn from it, not from either count (V-322).
CONTROL_BY_CLIENT = {"console_tv_v4": (0, 106), "mobile_dark_v4": (10, 44),
                     "mobile_light_v4": (24, 150)}
# `rows` is every board the client contributes; `CLIENT_BOARDS` is the representable subset that is scored.
CLIENT_ROWS = {"console_tv_v4": 146, "mobile_dark_v4": 150, "mobile_light_v4": 150}
CLIENT_BOARDS = {"console_tv_v4": 145, "mobile_dark_v4": 149, "mobile_light_v4": 150}
REPLAY = 12.0
GATE_RATE = 0.95
TAIL_CLIENT = "console_tv_v4"

# The declared pitch pairs: the reciprocal of the measured per-axis pitch ratios, and each axis alone.
PITCH = ((1.0, 1.0), (1.017, 1.007), (1.017, 1.0), (1.0, 1.007))
PITCH_NAMES = ("identity", "both-axes", "u-only", "v-only")
# The declared origin set: the stage's own, then the eight points at `0.6` cells.
RADIUS = 0.6
ORIGINS = ((0.0, 0.0), (RADIUS, 0.0), (-RADIUS, 0.0), (0.0, RADIUS), (0.0, -RADIUS),
           (RADIUS, RADIUS), (RADIUS, -RADIUS), (-RADIUS, RADIUS), (-RADIUS, -RADIUS))
CANDIDATES = tuple((pu, pv, du, dv) for pu, pv in PITCH for du, dv in ORIGINS)
CANDIDATE_COUNT = len(CANDIDATES)
FALLOFF = (0.0, 0.03, 0.06, 0.12, 0.25)
ARMS = ("C", "B", "S")
SMOKE = {"census": 1, "fit": 2, "select": 1}
SELECTOR_HIDDEN = 4
SELECTOR_STEPS = 300
SELECTOR_LR = 3e-3

TAIL_BOARDS = CLIENT_BOARDS[TAIL_CLIENT]
TAIL_GATE_BOARDS = int(math.ceil(GATE_RATE * TAIL_BOARDS))
TAIL_GAP = TAIL_GATE_BOARDS - CONTROL_BY_CLIENT[TAIL_CLIENT][0]
TAIL_MOVE_BOARDS = CONTROL_BY_CLIENT[TAIL_CLIENT][0] + int(math.ceil(0.10 * TAIL_GAP))
TAIL_CARRY_BOARDS = CONTROL_BY_CLIENT[TAIL_CLIENT][0] + int(math.ceil(0.50 * TAIL_GAP))


def say(message):
    print(message, flush=True)


def scaled(lattice, pitch_u, pitch_v):
    """The stage's basis with each axis scaled about its own origin; no label enters this."""
    return channel.Lattice(lattice.origin, lattice.u * pitch_u, lattice.v * pitch_v)


def at(pitch_u, pitch_v, du, dv):
    """The candidate operator: scale the stage's basis, then displace its origin in cells."""

    def build(lattice):
        scaled_lattice = scaled(lattice, pitch_u, pitch_v)
        return channel.Lattice(scaled_lattice.origin + du * lattice.u + dv * lattice.v,
                               scaled_lattice.u, scaled_lattice.v)

    return build


def exact_from_counts(block):
    return block["false_positive"] == 0 and block["false_negative"] == 0


def wrong_of(block):
    return 1.0 - (block["true_positive"] + block["true_negative"]) / block["known_cells"]


def radius_of(du, dv):
    return round(max(abs(du), abs(dv)), 6)


def feature_cube(pixels, lattice):
    """The declared placements of one board as `[candidates, cells, features]`."""
    return np.stack([channel.rich_features(pixels, at(pu, pv, du, dv)(lattice))
                     for pu, pv, du, dv in CANDIDATES])


def falloff_cube(pixels, truth):
    """The read at the granted lattice displaced on both axes by each declared radius."""
    return [channel.rich_features(pixels, channel.Lattice(
        truth.origin + step * truth.u + step * truth.v, truth.u, truth.v)) for step in FALLOFF]


def fit_read(load, fit_groups):
    """The committed read, refitted exactly as EXP-106's control and EXP-107's control refitted it."""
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


def build_selector():
    import torch

    class Selector(torch.nn.Module):
        """One learned encoder over a cell, pooled over the board, one score per candidate."""

        def __init__(self, width):
            super().__init__()
            self.encode = torch.nn.Linear(width, SELECTOR_HIDDEN)
            self.head = torch.nn.Linear(2 * SELECTOR_HIDDEN, 1)

        def forward(self, cube):
            hidden = torch.tanh(self.encode(cube))
            descriptor = torch.cat([hidden.mean(dim=2), hidden.max(dim=2).values], dim=-1)
            return self.head(descriptor)[..., 0]

    return Selector


def fit_selector(cubes, targets):
    import torch

    torch.manual_seed(channel.SEED)
    model = build_selector()(cubes.shape[-1])
    x = torch.tensor(cubes, dtype=torch.float32)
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
            "parameters": int(sum(p.numel() for p in model.parameters()))}


def selector_choice(selector, cube):
    import torch

    with torch.no_grad():
        scores = selector["model"](torch.tensor(cube[None], dtype=torch.float32))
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
        return pixels, truth, stage, known, labels, feature_cube(pixels, stage)

    fit_started = time.monotonic()
    control_model, fit_boards = fit_read(load, fit_groups)
    fit_seconds = round(time.monotonic() - fit_started, 3)
    say(f"control read fitted on {fit_boards} boards in {fit_seconds} s")

    cubes, targets, select_boards = [], [], 0
    for group in list(read._split_groups("training"))[fit_groups:fit_groups + select_groups]:
        for view in VIEWS:
            case, prepared, target = load(group, view, "training")
            if int(target["known"].reshape(-1).numpy().astype(bool).sum()) != channel.CELLS:
                continue
            _, _, _, known, labels, cube = placement(case, target)
            logits = [channel.apply_mlp(control_model, frame) for frame in cube]
            wrong = [int(np.sum(((values > 0.0) != labels) & known)) for values in logits]
            cubes.append(cube.astype(np.float32))
            targets.append(int(np.argmin(wrong)))
            select_boards += 1
    if not cubes:
        raise SystemExit("the selector population is empty")
    say(f"selector population {select_boards} boards x {CANDIDATE_COUNT} candidates at "
        f"{time.monotonic() - started:.1f} s")
    select_started = time.monotonic()
    selector = fit_selector(np.stack(cubes), targets)
    select_seconds = round(time.monotonic() - select_started, 3)
    say(f"selector fitted in {select_seconds} s, loss {selector['loss']}, "
        f"{selector['parameters']} parameters")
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
        pixels, truth, stage, known, labels, cube = placement(case, target)
        unit = 0.5 * (float(np.abs(truth.u).max()) + float(np.abs(truth.v).max()))
        supported = bool(price.supported(list(labels)))
        unsupported += int(not supported)
        truth_margin = [REPLAY if (cell and label) else (-REPLAY if cell else 0.0)
                        for cell, label in zip(known, labels)]
        _, replay_board, _, _ = decode_exact(truth_margin)
        replay_exact = bool(np.array_equal(np.asarray(replay_board, dtype=bool) & known,
                                           labels & known))
        replay_failures += int(not replay_exact)

        logits = [channel.apply_mlp(control_model, frame) for frame in cube]
        blocks = [channel.counts(values, labels, known) for values in logits]
        exact = [exact_from_counts(block) for block in blocks]
        granted_block = channel.counts(
            channel.apply_mlp(control_model, channel.rich_features(pixels, truth)), labels, known)

        falloff = [exact_from_counts(channel.counts(
            channel.apply_mlp(control_model, frame), labels, known))
            for frame in falloff_cube(pixels, truth)]

        choice = selector_choice(selector, cube)
        margin = [float(value) if cell else 0.0 for cell, value in zip(known, logits[choice])]
        _, decoded, _, _ = decode_exact(margin)
        decoded = np.asarray(decoded, dtype=bool)
        row = {"client": case.record.get("client"),
               "case": case.record.get("sample_id") or case.record.get("name"),
               "stage_displacement": round(base.displacement(stage, truth, unit), 6),
               "truth_supported": supported, "replay_exact": replay_exact,
               "c_stage_exact": exact[0], "c_stage_error": round(wrong_of(blocks[0]), 6),
               "c_granted_exact": exact_from_counts(granted_block),
               "c_granted_error": round(wrong_of(granted_block), 6),
               "candidate_exact": exact,
               "candidate_error": [round(wrong_of(block), 6) for block in blocks],
               "reach_exact": any(exact),
               "falloff_exact": falloff,
               "selector_choice": choice,
               "selector_pitch": PITCH_NAMES[choice // len(ORIGINS)],
               "selector_radius": radius_of(CANDIDATES[choice][2], CANDIDATES[choice][3]),
               "s_exact": exact_from_counts(blocks[choice]),
               "s_error": round(wrong_of(blocks[choice]), 6),
               "s_decoded_exact": exact_from_counts(
                   channel.counts(decoded.astype(np.float64), labels, known)),
               "s_decoded_wrong": int(np.sum((decoded != labels) & known))}
        rows.append(row)
        if len(rows) % 100 == 0:
            say(f"census {len(rows)}/{len(cases)} boards at {time.monotonic() - started:.1f} s")

    for row in rows:
        if len(row["candidate_exact"]) != CANDIDATE_COUNT:
            raise SystemExit("a board carries the wrong number of candidates; nothing is summarised")
    scored = [row for row in rows if row["truth_supported"]]
    clients = sorted({row["client"] for row in scored})

    def group_of(client):
        return [row for row in scored if row["client"] == client]

    by_client = {}
    for client in clients:
        group = group_of(client)
        by_client[client] = {
            "boards": len(group),
            "c_stage_exact": sum(1 for row in group if row["c_stage_exact"]),
            "c_stage_error": round(sum(row["c_stage_error"] for row in group) / len(group), 6),
            "c_granted_exact": sum(1 for row in group if row["c_granted_exact"]),
            "c_granted_error": round(sum(row["c_granted_error"] for row in group) / len(group), 6),
            "reach_exact": sum(1 for row in group if row["reach_exact"]),
            "best_candidate_error": round(sum(min(row["candidate_error"]) for row in group)
                                          / len(group), 6),
            "s_exact": sum(1 for row in group if row["s_exact"]),
            "s_error": round(sum(row["s_error"] for row in group) / len(group), 6),
            "s_decoded_exact": sum(1 for row in group if row["s_decoded_exact"]),
            "selector_pitch": {name: sum(1 for row in group if row["selector_pitch"] == name)
                               for name in PITCH_NAMES},
            "falloff_exact": {f"{step:g}": sum(1 for row in group if row["falloff_exact"][index])
                              for index, step in enumerate(FALLOFF)},
        }

    # The declared family, reported whole: every pitch pair at every radius, per client.
    family = {}
    for client in clients:
        group = group_of(client)
        family[client] = {}
        for name, (pu, pv) in zip(PITCH_NAMES, PITCH):
            family[client][name] = {}
            for du, dv in ORIGINS:
                index = CANDIDATES.index((pu, pv, du, dv))
                key = f"{radius_of(du, dv):g}"
                entry = family[client][name].setdefault(
                    key, {"exact": 0, "error": 0.0, "placements": 0})
                entry["exact"] += sum(1 for row in group if row["candidate_exact"][index])
                entry["error"] += sum(row["candidate_error"][index] for row in group)
                entry["placements"] += len(group)
        for name in family[client]:
            for key, entry in family[client][name].items():
                entry["error"] = round(entry["error"] / max(1, entry["placements"]), 6)

    reproduced = all(by_client.get(client, {}).get("c_stage_exact") == pair[0]
                     and by_client.get(client, {}).get("c_granted_exact") == pair[1]
                     for client, pair in CONTROL_BY_CLIENT.items())
    control_stage = sum(1 for row in scored if row["c_stage_exact"])
    control_granted = sum(1 for row in scored if row["c_granted_exact"])
    control_stage_all = sum(1 for row in rows if row["c_stage_exact"])
    control_granted_all = sum(1 for row in rows if row["c_granted_exact"])
    client_rows = {client: sum(1 for row in rows if row["client"] == client) for client in clients}
    sums = {"rows": sum(client_rows.values()),
            "representable": sum(by_client[client]["boards"] for client in clients),
            "stage_exact": sum(by_client[client]["c_stage_exact"] for client in clients),
            "granted_exact": sum(by_client[client]["c_granted_exact"] for client in clients)}
    control = {
        "denominators": {"all_rows": len(rows), "representable": len(scored)},
        "stage_exact": control_stage, "stage_exact_all": control_stage_all,
        "granted_exact": control_granted, "granted_exact_all": control_granted_all,
        "required": {"stage_exact": CONTROL_STAGE, "stage_exact_all": CONTROL_STAGE,
                     "granted_exact": CONTROL_GRANTED_REPRESENTABLE,
                     "granted_exact_all": CONTROL_GRANTED,
                     "all_rows": CONTROL_BOARDS, "representable": CONTROL_REPRESENTABLE},
        "by_client": {client: {"rows": client_rows.get(client),
                               "representable": by_client.get(client, {}).get("boards"),
                               "stage_exact": by_client.get(client, {}).get("c_stage_exact"),
                               "granted_exact": by_client.get(client, {}).get("c_granted_exact"),
                               "stage_exact_all": sum(1 for row in rows
                                                      if row["client"] == client
                                                      and row["c_stage_exact"]),
                               "granted_exact_all": sum(1 for row in rows
                                                        if row["client"] == client
                                                        and row["c_granted_exact"]),
                               "required": list(CONTROL_BY_CLIENT[client])}
                      for client in CONTROL_BY_CLIENT},
        "sums": sums,
        "passed": bool(len(rows) == CONTROL_BOARDS and len(scored) == CONTROL_REPRESENTABLE
                       and control_stage == CONTROL_STAGE
                       and control_stage_all == CONTROL_STAGE
                       and control_granted == CONTROL_GRANTED_REPRESENTABLE
                       and control_granted_all == CONTROL_GRANTED
                       and sums["rows"] == CONTROL_BOARDS
                       and sums["representable"] == CONTROL_REPRESENTABLE
                       and sums["stage_exact"] == CONTROL_STAGE
                       and sums["granted_exact"] == CONTROL_GRANTED_REPRESENTABLE
                       and all(client_rows.get(client) == rows_expected
                               for client, rows_expected in CLIENT_ROWS.items())
                       and all(by_client.get(client, {}).get("boards") == boards_expected
                               for client, boards_expected in CLIENT_BOARDS.items())
                       and reproduced)}

    tail = group_of(TAIL_CLIENT)
    tail_s = sum(1 for row in tail if row["s_exact"])
    tail_reach = sum(1 for row in tail if row["reach_exact"])
    regressed = [client for client in CONTROL_BY_CLIENT
                 if client != TAIL_CLIENT
                 and by_client[client]["s_exact"] < CONTROL_BY_CLIENT[client][0]]
    if not control["passed"]:
        verdict = "basis-refusal"
    elif tail_s >= TAIL_CARRY_BOARDS and not regressed:
        verdict = "basis-carries"
    elif tail_s >= TAIL_MOVE_BOARDS and not regressed:
        verdict = "basis-moves"
    elif tail_s >= TAIL_MOVE_BOARDS:
        verdict = "basis-trades"
    else:
        verdict = "basis-inert"

    report = {
        "instrument": "exp108-basis-span", "card": CARD, "replaces": REPLACES,
        "card_commit": card_commit,
        "seed": channel.SEED, "space": read.SPACE, "tail_client": TAIL_CLIENT,
        "declared": {"pitch": [list(pair) for pair in PITCH], "pitch_names": list(PITCH_NAMES),
                     "origins": [list(origin) for origin in ORIGINS], "radius": RADIUS,
                     "candidates": [list(candidate) for candidate in CANDIDATES],
                     "candidate_count": CANDIDATE_COUNT,
                     "falloff": list(FALLOFF), "arms": list(ARMS),
                     "fit_groups": fit_groups, "fit_boards": fit_boards,
                     "selector_groups": select_groups, "selector_boards": select_boards,
                     "selector_hidden": SELECTOR_HIDDEN, "selector_steps": SELECTOR_STEPS,
                     "selector_lr": SELECTOR_LR, "selector_parameters": selector["parameters"],
                     "census_groups": census_groups, "census_boards": len(cases),
                     "control_stage": CONTROL_STAGE, "control_granted": CONTROL_GRANTED,
                     "control_by_client": {client: list(pair)
                                           for client, pair in CONTROL_BY_CLIENT.items()},
                     "client_boards": dict(CLIENT_BOARDS), "client_rows": dict(CLIENT_ROWS),
                     "control_granted_representable": CONTROL_GRANTED_REPRESENTABLE,
                     "control_representable": CONTROL_REPRESENTABLE,
                     "tail_gate_boards": TAIL_GATE_BOARDS, "tail_gap": TAIL_GAP,
                     "tail_move_boards": TAIL_MOVE_BOARDS,
                     "tail_carry_boards": TAIL_CARRY_BOARDS,
                     "replay_margin": REPLAY,
                     "decoder": "EXP-082's committed exact support decode, imported unchanged",
                     "information_source": "the 36 placements' per-cell features; the read's output "
                                           "is not an input to the selector"},
        "control": control,
        "fit": {"read_seconds": fit_seconds, "selector_seconds": select_seconds,
                "selector_loss": selector["loss"]},
        "census": {"boards": len(rows), "reachable": len(scored),
                   "unsupported_truths": unsupported, "replay_failures": replay_failures},
        "by_client": by_client,
        "family": family,
        "endpoints": {"tail_exact": tail_s, "tail_boards": len(tail),
                      "tail_error": round(sum(row["s_error"] for row in tail) / max(1, len(tail)), 6),
                      "tail_reach": tail_reach,
                      "tail_decoded_exact": sum(1 for row in tail if row["s_decoded_exact"]),
                      "tail_decoded_wrong": sum(row["s_decoded_wrong"] for row in tail),
                      "regressed_clients": regressed},
        "status": "scored" if control["passed"] else "void",
        "decision": {"verdict": verdict, "result_admissible": bool(control["passed"]),
                     "bars": {"move": TAIL_MOVE_BOARDS, "carry": TAIL_CARRY_BOARDS,
                              "gate": TAIL_GATE_BOARDS},
                     "reach_ceiling": tail_reach},
        "boards": rows,
        "elapsed_seconds": round(time.monotonic() - started, 3),
        "within_declared_ceiling": bool(time.monotonic() - started <= declared_ceiling),
    }
    path = Path(output)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    say(f"control: {control_stage}/{len(scored)} stage, {control_granted}/{len(scored)} granted "
        f"({control_stage_all}/{len(rows)} and {control_granted_all}/{len(rows)} over all rows, "
        f"the difference being the boards whose truth is unsupported) -> "
        f"{'passed' if control['passed'] else 'REFUSED'}")
    say(f"verdict {verdict}: tail client {tail_s} of {len(tail)} under the selector against the "
        f"control's {sum(1 for row in tail if row['c_stage_exact'])}, reach {tail_reach}; "
        f"falloff {by_client[TAIL_CLIENT]['falloff_exact']}; regressed {regressed or 'none'}")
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
    parser.add_argument("--declared-ceiling", type=int, default=3900)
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
