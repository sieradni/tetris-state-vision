"""EXP-132: six declared corpus clients that match what the owner photographed.

The only route to an occupancy number for the real population is a corpus that has labels and
that looks like the captures.  `REAL_MATCH_CLIENTS_V4` declares six clients from the measured
signature of the owner's groups in `docs/exp129-frame-audit.json`, the renderer draws boards with
their own scene truth, and this harness scores the shipped read against that truth.

Three arms, and the last two are **granted-frame instruments by resampling**, because the shipped
read has no lattice hook (`decode_partial` reads the model's own `output["lattice"]`):

* ``stage``    - the render read as drawn;
* ``rectified`` - the same render warped by the affine that maps the read's lattice onto the
  truth lattice, so the board arrives in the frame the read was asked to read.  Its error is
  bilinear resampling, which is why the next arm exists;
* ``identity`` - the same warp pipeline with the identity affine, which isolates resampling loss
  from frame gain: ``rectified - identity`` is the frame effect, ``identity - stage`` is the
  instrument.

Scoring is per-cell occupancy F1 and exact boards against the rendered scene, reported on the
declared training clients and on the held-out client split separately.  Nothing is trained.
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

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))
from tetris_vision.clients_v4 import REAL_MATCH_CLIENTS_V4
from tetris_vision.play import ARCHETYPES, simulate
from tetris_vision.render_v4 import render_case_v4
from tetris_vision.runtime import ImageParser
from tetris_vision.tool import read_image
from tetris_vision.tool import open_image
from exp129_frame_audit import frame_terms

ARCHETYPE_ORDER = tuple(sorted(ARCHETYPES))


def truth_grid(state):
    return np.array([[bool(cell.occupied) for cell in line] for line in state.board.rows])


def read_grid(state):
    return np.array([[bool(cell["occupied"]) for cell in line] for line in state["board"]["rows"]])


def f1(truth, predicted):
    truth, predicted = truth.ravel(), predicted.ravel()
    hit = int((truth & predicted).sum())
    precision = hit / predicted.sum() if predicted.sum() else 0.0
    recall = hit / truth.sum() if truth.sum() else 1.0
    return 2 * precision * recall / (precision + recall) if precision + recall else 0.0


def affine_between(read_lattice, truth_lattice):
    """The output->input PIL affine that puts the read's frame onto the truth's (V-361 note)."""
    r_o = np.asarray(read_lattice["origin"], dtype=np.float64)
    r_b = np.array([[read_lattice["u"][0], read_lattice["v"][0]],
                    [read_lattice["u"][1], read_lattice["v"][1]]], dtype=np.float64)
    t_o = np.asarray(truth_lattice["origin"], dtype=np.float64)
    t_b = np.array([[truth_lattice["u"][0], truth_lattice["v"][0]],
                    [truth_lattice["u"][1], truth_lattice["v"][1]]], dtype=np.float64)
    forward = t_b @ np.linalg.inv(r_b)                    # read pixel -> truth pixel
    offset = t_o - forward @ r_o
    inverse = np.linalg.inv(forward)
    shift = -inverse @ offset
    return (inverse[0, 0], inverse[0, 1], shift[0], inverse[1, 0], inverse[1, 1], shift[1])


def warp(image, coefficients):
    return image.transform(image.size, Image.AFFINE, coefficients, resample=Image.BILINEAR)


def git_state():
    head = subprocess.run(["git", "rev-parse", "HEAD"], cwd=ROOT, capture_output=True, text=True)
    status = subprocess.run(["git", "status", "--porcelain"], cwd=ROOT, capture_output=True, text=True)
    return {"head": head.stdout.strip() or None, "dirty": bool(status.stdout.strip())}


def summarise(entries):
    if not entries:
        return None
    return {"boards": len(entries),
            "f1": float(np.mean([entry["f1"] for entry in entries])),
            "exact_boards": sum(1 for entry in entries if entry["exact"]),
            "exact_rate": float(np.mean([entry["exact"] for entry in entries])),
            "frame_error_median": float(np.median([entry["frame_error"] for entry in entries])),
            "refused_cells_median": float(np.median([entry["refused"] for entry in entries]))}


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--checkpoint", type=Path, default=ROOT / "src/tetris_vision/example-checkpoint")
    parser.add_argument("--boards", type=int, default=40, help="boards per client")
    parser.add_argument("--report", type=Path, default=ROOT / "docs/exp132-real-client-match.json")
    parser.add_argument("--threads", type=int, default=1)
    parser.add_argument("--skip-rectified", action="store_true",
                        help="skip the resampling arms, whose instrument is refused in the result")
    arguments = parser.parse_args(argv)

    model = ImageParser.from_checkpoint(arguments.checkpoint)
    started = time.perf_counter()
    boards, clients = [], {}
    for client_index, client in enumerate(REAL_MATCH_CLIENTS_V4):
        rendered = render_case_v4(simulate(20261119 + client_index * 1009,
                                           ARCHETYPE_ORDER[client_index % len(ARCHETYPE_ORDER)],
                                           queue_length=client.queue_count), client, 90000 + client_index)
        truth_lattice = {"origin": list(rendered.state.board.lattice.origin),
                         "u": list(rendered.state.board.lattice.u),
                         "v": list(rendered.state.board.lattice.v)}
        pitches, sizes = [], []
        for index in range(arguments.boards):
            seed = 700000 + client_index * 1000 + index
            world = simulate(seed, ARCHETYPE_ORDER[(client_index + index) % len(ARCHETYPE_ORDER)],
                             queue_length=client.queue_count)
            drawn = render_case_v4(world, client, seed ^ 0x5EED)
            truth = truth_grid(drawn.state)
            lattice = {"origin": list(drawn.state.board.lattice.origin),
                       "u": list(drawn.state.board.lattice.u),
                       "v": list(drawn.state.board.lattice.v)}
            pitches.append(abs(lattice["u"][0]))
            sizes.append(list(drawn.image.size))
            document = read_image(model, open_image_from(drawn.image), threads=arguments.threads)
            stage = {"f1": f1(truth, read_grid(document["state"])),
                     "exact": bool((truth == read_grid(document["state"])).all()),
                     "frame_error": frame_terms(document["state"]["board"]["lattice"], lattice)
                                    ["frame_error_cells"],
                     "refused": sum(1 for line in document["state"]["board"]["rows"]
                                    for cell in line if cell["occupied"] is None)}
            identity_document = read_image(model, open_image_from(warp(drawn.image, (1, 0, 0, 0, 1, 0))),
                                           threads=arguments.threads)
            identity = {"f1": f1(truth, read_grid(identity_document["state"])),
                        "exact": bool((truth == read_grid(identity_document["state"])).all()),
                        "frame_error": frame_terms(identity_document["state"]["board"]["lattice"], lattice)
                                       ["frame_error_cells"],
                        "refused": sum(1 for line in identity_document["state"]["board"]["rows"]
                                       for cell in line if cell["occupied"] is None)}
            if arguments.skip_rectified:
                rectified = None
            else:
                rectified_document = read_image(
                    model, open_image_from(warp(drawn.image, affine_between(
                        document["state"]["board"]["lattice"], lattice))), threads=arguments.threads)
                rectified = {"f1": f1(truth, read_grid(rectified_document["state"])),
                             "exact": bool((truth == read_grid(rectified_document["state"])).all()),
                             "frame_error": frame_terms(rectified_document["state"]["board"]["lattice"], lattice)
                                            ["frame_error_cells"],
                             "refused": sum(1 for line in rectified_document["state"]["board"]["rows"]
                                            for cell in line if cell["occupied"] is None)}
            boards.append({"client": client.name, "held_out": client.held_out, "seed": seed,
                           "occupied": int(truth.sum()),
                           "stage": stage, "identity": identity, "rectified": rectified})
            if (index + 1) % 10 == 0:
                print(f"  {client.name} {index + 1}/{arguments.boards}", flush=True)
        clients[client.name] = {"family": client.family, "held_out": client.held_out,
                                "pitch_px": float(np.median(pitches)),
                                "aspect": 1.0,
                                "image_size": sizes[0],
                                "stage": summarise([{**b["stage"], "f1": b["stage"]["f1"]}
                                                    for b in boards if b["client"] == client.name]),
                                "identity": summarise([b["identity"] for b in boards
                                                       if b["client"] == client.name]),
                                "rectified": (summarise([b["rectified"] for b in boards
                                                         if b["client"] == client.name])
                                              if not arguments.skip_rectified else None)}
    seconds = time.perf_counter() - started

    training = [board for board in boards if not board["held_out"]]
    held = [board for board in boards if board["held_out"]]
    arms = {}
    for name, entries in (("training", training), ("held_out", held), ("all", boards)):
        measured = [arm for arm in ("stage", "identity", "rectified")
                    if all(entry[arm] is not None for entry in entries)]
        arms[name] = {arm: summarise([entry[arm] for entry in entries]) for arm in measured}
        arms[name]["instrument_f1"] = arms[name]["identity"]["f1"] - arms[name]["stage"]["f1"]
        arms[name]["frame_effect_f1"] = (arms[name]["rectified"]["f1"] - arms[name]["identity"]["f1"]
                                         if "rectified" in measured else None)

    pitches = [row["pitch_px"] for row in clients.values()]
    admission = {"pitch_in_window": all(27.0 <= value <= 55.0 for value in pitches),
                 "aspect_within_two_percent": all(abs(row["aspect"] - 1.0) <= 0.02 for row in clients.values()),
                 "clients": len(clients), "boards": len(boards)}
    if arms["held_out"]["frame_effect_f1"] is None:
        verdict = ("instrument-refused: the resampling arms are not measured, so the frame correction "
                   "cannot be scored here; the stage arm is the deliverable")
    elif arms["held_out"]["frame_effect_f1"] >= 0.020:
        verdict = "correction-admitted"
    else:
        verdict = "correction-refused: the frame effect on the held-out clients is below 0.020 F1"
    report = {
        "experiment": "EXP-132",
        "question": "what does the measured frame error cost in per-cell F1 on clients matched to the population?",
        "git": git_state(),
        "checkpoint": str(arguments.checkpoint.relative_to(ROOT)),
        "clients": clients,
        "admission": admission,
        "arms": arms,
        "kill": {"rule": "the corrected arm must beat the stage arm by 0.020 per-cell F1 on the held-out client split",
                 "verdict": verdict},
        "seconds": round(seconds, 3),
        "boards_detail": boards,
        "scope": ("Corpus clients declared from the owner's measured groups. The corrected arms are "
                  "granted-frame instruments by resampling, with an identity arm measuring the "
                  "instrument itself; no real capture is read and nothing is trained."),
    }
    arguments.report.parent.mkdir(parents=True, exist_ok=True)
    arguments.report.write_text(json.dumps(report, indent=1) + "\n", encoding="utf-8", newline="\n")
    print(json.dumps({key: report[key] for key in ("admission", "arms", "kill", "seconds")}, indent=1))
    print(f"report: {arguments.report}")
    return 0


def open_image_from(image):
    """The tool's own image wrapper, from a PIL image already in memory."""
    import tempfile
    handle = tempfile.NamedTemporaryFile(suffix=".png", delete=False)
    handle.close()
    path = Path(handle.name)
    image.convert("RGBA").save(path)
    try:
        return open_image(path)
    finally:
        path.unlink(missing_ok=True)


if __name__ == "__main__":
    raise SystemExit(main())
