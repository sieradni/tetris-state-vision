"""EXP-107: the tail client - is the board determinable at the stage's own lattice?

EXP-106 measured the residue: the stage frame's error is a tail, `194` of `444` boards beyond a quarter
cell with none exact, and one client carries it. This instrument asks the question that tail leaves open
and answers it on the client's own boards rather than on the pooled census.

It reports three things, one fit:

- **C** the committed read at the stage lattice. Its per-client stage and granted counts are the control
  and must reproduce the committed `34` stage / `301` of `446` granted read, and `0`/`10`/`24` by client.
- **R** a reach instrument, no fit and no selection: the same read at `13` declared stage-relative
  candidates - the stage itself and `+/-{0.5, 2, 8}` cells on each of the two axes. For every board it
  records the *smallest declared radius* at which the board is exact, which is the cause measurement: a
  board exact at `0.5` cell is a refinement away, one exact only at `8` is a detection failure.
- **S** the one mechanism: a supervised selector over the same `13` candidates that picks one candidate
  per board and reads at it. Its declared information source is the multi-candidate feature set - the
  `158` per-cell values of all `13` placements, pooled by a learned encoder - and it never sees the read's
  output. That is what separates it from the refused label-free rankings (EXP-099 to EXP-101), which
  scored candidates by the read's own logits or by pixel agreement at the predicted rows.

The granted lattice is evaluated as an instrument and is never an input to `S`. Labels are used to fit
`S` on the training split and to score every arm, exactly as the control is.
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
SELECT_GROUPS = 22           # 66 boards x 3 views: the selector's own fit, disjoint from the census
VIEWS = (0, 1, 2)
CENSUS_GROUPS = 200
CONTROL_STAGE = 34
CONTROL_GRANTED = 301
CONTROL_BOARDS = 446
# `(stage exact, granted exact)` per client on the `444` representable boards, from the committed
# EXP-106 report; the board count is separate because the bars are drawn from it, not from either count.
CONTROL_BY_CLIENT = {"console_tv_v4": (0, 106), "mobile_dark_v4": (10, 44),
                     "mobile_light_v4": (24, 150)}
CLIENT_BOARDS = {"console_tv_v4": 145, "mobile_dark_v4": 149, "mobile_light_v4": 150}
REPLAY = 12.0
GATE_RATE = 0.95
TAIL_CLIENT = "console_tv_v4"

# The declared candidate ladder. Radii are cells along one axis, measured from the stage's own origin;
# `0.5` is a refinement, `2` is a cell or two, `8` is the width of the board - the scale at which a box
# detector has locked onto something that is not the well. Nothing here is fitted or tuned.
RADII = (0.5, 2.0, 8.0)
CANDIDATES = ((0.0, 0.0), (RADII[0], 0.0), (-RADII[0], 0.0), (0.0, RADII[0]), (0.0, -RADII[0]),
              (RADII[1], 0.0), (-RADII[1], 0.0), (0.0, RADII[1]), (0.0, -RADII[1]),
              (RADII[2], 0.0), (-RADII[2], 0.0), (0.0, RADII[2]), (0.0, -RADII[2]))
CANDIDATES = tuple((float(du), float(dv)) for du, dv in CANDIDATES)
ARMS = ("C", "R", "S")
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


def at(lattice, du, dv):
    """The same board read under a declared displacement of the stage's own basis."""
    return channel.Lattice(lattice.origin + du * lattice.u + dv * lattice.v, lattice.u, lattice.v)


def exact_from_counts(block):
    return block["false_positive"] == 0 and block["false_negative"] == 0


def wrong_of(block):
    return 1.0 - (block["true_positive"] + block["true_negative"]) / block["known_cells"]


def radius_of(index):
    """The declared radius a candidate sits at, in cells; `0` is the stage itself."""
    du, dv = CANDIDATES[index]
    return round(max(abs(du), abs(dv)), 6)


def feature_cube(pixels, lattice):
    """The `13` candidate placements of one board as `[candidates, cells, features]`."""
    return np.stack([channel.rich_features(pixels, at(lattice, du, dv)) for du, dv in CANDIDATES])


def fit_read(load, fit_groups):
    """The committed read, refitted exactly as EXP-106's control refitted it."""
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
    """Cross-entropy over candidates, label = the candidate with the fewest wrong cells."""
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
        """One board: its raster, the granted frame, the stage's frame, the labels, the cube."""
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
    say(f"selector population {select_boards} boards x {len(CANDIDATES)} candidates at "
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

        choice = selector_choice(selector, cube)
        exact_radii = [radius_of(index) for index, flag in enumerate(exact) if flag]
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
               "recovery_radius": min(exact_radii) if exact_radii else None,
               "selector_choice": choice, "selector_radius": radius_of(choice),
               "s_exact": exact_from_counts(blocks[choice]),
               "s_error": round(wrong_of(blocks[choice]), 6),
               "s_decoded_exact": exact_from_counts(
                   channel.counts(decoded.astype(np.float64), labels, known)),
               "s_decoded_wrong": int(np.sum((decoded != labels) & known))}
        rows.append(row)
        if len(rows) % 100 == 0:
            say(f"census {len(rows)}/{len(cases)} boards at {time.monotonic() - started:.1f} s")

    for row in rows:
        if len(row["candidate_exact"]) != len(CANDIDATES):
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
            "s_exact": sum(1 for row in group if row["s_exact"]),
            "s_error": round(sum(row["s_error"] for row in group) / len(group), 6),
            "s_decoded_exact": sum(1 for row in group if row["s_decoded_exact"]),
            "recovery_radius": {key: sum(1 for row in group
                                         if ("none" if row["recovery_radius"] is None
                                             else f"{row['recovery_radius']:g}") == key)
                               for key in sorted({"none" if row["recovery_radius"] is None
                                                  else f"{row['recovery_radius']:g}"
                                                  for row in group},
                                                 key=lambda key: (key == "none", key))},
            "selector_radius": {key: sum(1 for row in group if f"{row['selector_radius']:g}" == key)
                                for key in sorted({f"{row['selector_radius']:g}"
                                                   for row in group},
                                                  key=float)},
        }

    reproduced = all(by_client.get(client, {}).get("c_stage_exact")
                     == control[0] and by_client.get(client, {}).get("c_granted_exact") == control[1]
                     for client, control in CONTROL_BY_CLIENT.items())
    control_stage = sum(1 for row in rows if row["c_stage_exact"])
    control_granted = sum(1 for row in rows if row["c_granted_exact"])
    control = {"boards": len(rows), "stage_exact": control_stage, "required_stage": CONTROL_STAGE,
               "granted_exact": control_granted, "required_granted": CONTROL_GRANTED,
               "by_client": {client: {"stage_exact": by_client.get(client, {}).get("c_stage_exact"),
                                      "granted_exact": by_client.get(client, {}).get("c_granted_exact"),
                                      "required": list(CONTROL_BY_CLIENT[client])}
                             for client in CONTROL_BY_CLIENT},
               "passed": bool(len(rows) == CONTROL_BOARDS and control_stage == CONTROL_STAGE
                              and control_granted == CONTROL_GRANTED and reproduced)}

    tail = group_of(TAIL_CLIENT)
    tail_s = sum(1 for row in tail if row["s_exact"])
    tail_reach = sum(1 for row in tail if row["reach_exact"])
    regressed = [client for client in CONTROL_BY_CLIENT
                 if client != TAIL_CLIENT
                 and by_client[client]["s_exact"] < CONTROL_BY_CLIENT[client][0]]
    if not control["passed"]:
        verdict = "tail-refusal"
    elif tail_s >= TAIL_CARRY_BOARDS and not regressed:
        verdict = "tail-carries"
    elif tail_s >= TAIL_MOVE_BOARDS and not regressed:
        verdict = "tail-moves"
    elif tail_s >= TAIL_MOVE_BOARDS:
        verdict = "tail-trades"
    else:
        verdict = "tail-inert"

    report = {
        "instrument": "exp107-tail-client", "card": "EXP-107", "card_commit": card_commit,
        "seed": channel.SEED, "space": read.SPACE, "tail_client": TAIL_CLIENT,
        "declared": {"candidates": [list(candidate) for candidate in CANDIDATES],
                     "radii": list(RADII), "arms": list(ARMS),
                     "fit_groups": fit_groups, "fit_boards": fit_boards,
                     "selector_groups": select_groups, "selector_boards": select_boards,
                     "selector_hidden": SELECTOR_HIDDEN, "selector_steps": SELECTOR_STEPS,
                     "selector_lr": SELECTOR_LR, "selector_parameters": selector["parameters"],
                     "census_groups": census_groups, "census_boards": len(cases),
                     "control_stage": CONTROL_STAGE, "control_granted": CONTROL_GRANTED,
                     "control_by_client": {client: list(pair)
                                           for client, pair in CONTROL_BY_CLIENT.items()},
                     "tail_gate_boards": TAIL_GATE_BOARDS, "tail_gap": TAIL_GAP,
                     "tail_move_boards": TAIL_MOVE_BOARDS,
                     "tail_carry_boards": TAIL_CARRY_BOARDS,
                     "replay_margin": REPLAY,
                     "decoder": "EXP-082's committed exact support decode, imported unchanged",
                     "information_source": "the 13-candidate feature set; the read's output is not "
                                           "an input to the selector"},
        "control": control,
        "fit": {"read_seconds": fit_seconds, "selector_seconds": select_seconds,
                "selector_loss": selector["loss"]},
        "census": {"boards": len(rows), "reachable": len(scored),
                   "unsupported_truths": unsupported, "replay_failures": replay_failures},
        "by_client": by_client,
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
    say(f"control: stage {control_stage}/{len(rows)} granted {control_granted}/{len(rows)} -> "
        f"{'passed' if control['passed'] else 'REFUSED'}")
    say(f"verdict {verdict}: tail client {tail_s} of {len(tail)} exact under the selector against "
        f"the control's {sum(1 for row in tail if row['c_stage_exact'])}, reach {tail_reach}; "
        f"radius histogram {by_client[TAIL_CLIENT]['recovery_radius']}; "
        f"regressed {regressed or 'none'}")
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
    parser.add_argument("--declared-ceiling", type=int, default=3600)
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
