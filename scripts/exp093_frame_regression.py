"""EXP-093: the same affine map with a bound the data fits - the re-issue of EXP-092 after V-314.

EXP-090 refused a translation-only arm (`98` of `446`) and a basis-only arm (`88`) and admitted one
mechanism: a single joint per-board frame estimate that may move to a different grid. EXP-092 measured
that mechanism at `0` of `446` with a clip that excluded `541` of its `1,535` training targets - a bound
its card called non-binding and was not (V-314). This pass changes only that bound, to the range EXP-090
measured on this census (pitch ratio `-0.995` to `0.787`, origin shift to `26.656` cells), so every
measured target is representable; population, resolution, architecture, steps, seed, read and bars are
EXP-092's, unchanged.

One convolutional regressor maps a `192 x 192` grey canvas of the capture plus the stage's own six lattice
values to the truth frame in the stage's basis: the origin shift `(a_x, a_y)` and `10 (X - I)`, where
`X = S^-1 [u_t, v_t]`. The predicted lattice is `u = S X[:,0]`, `v = S X[:,1]`,
`origin = stage.origin + S a`, with `S` the stage's basis as columns. There is no candidate set, no score
and no criterion to optimise, which is what distinguishes this from EXP-013's candidate re-ranking and
EXP-039's self-consistency selection.

The read is EXP-083's `A158N`, refit identically, and the census is EXP-083/085/090's `446` boards.
"""
import argparse
import json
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

READ_GROUPS = 64
FIT_GROUPS = 512
WARM_GROUPS = 64
CENSUS_GROUPS = 200
IMAGE = 192
STEPS = 3000
BATCH = 32
LR = 1e-3
WEIGHT_DECAY = 1e-4
NEAR_CELLS = 0.25
A_CLIP = 30.0
R_CLIP = (-10.0, 20.0)
CONTROL_STAGE = 34
CONTROL_GRANTED = 301
CONTROL_BOARDS = 446
GRANT_TOTAL, GRANT_NEAR, GRANT_FAR = 168, 89, 37
PARTIAL_TOTAL = 99
MIN_FIT_BOARDS = 1024
CELLS = channel.CELLS


def centres(lattice):
    rows = (np.arange(CELLS) // 10)[:, None].astype(np.float64)
    columns = (np.arange(CELLS) % 10)[:, None].astype(np.float64)
    a, b = columns + 0.5, rows + 0.5
    return lattice.origin[None, :] + a * lattice.u[None, :] + b * lattice.v[None, :]


def displacement(lattice, truth, unit):
    return float(np.linalg.norm(centres(lattice) - centres(truth), axis=1).mean() / unit)


def stage_or_none(pixels):
    """The stage's prior, or `None` where `detect_box` refuses the capture (scope note 1)."""
    try:
        return channel.stage_lattice_for(pixels)
    except ValueError:
        return None


def rotation_degrees(stage, truth):
    cosine = float(np.dot(truth.u, stage.u) / (np.linalg.norm(truth.u) * np.linalg.norm(stage.u)))
    return float(np.degrees(np.arccos(np.clip(cosine, -1.0, 1.0))))


def frame_terms(stage, truth):
    """`(a_x, a_y, 10 (X - I))`: the truth lattice written in the stage's own basis."""
    basis = np.stack([stage.u, stage.v], axis=1)
    shift = np.linalg.solve(basis, truth.origin - stage.origin)
    transform = np.linalg.solve(basis, np.stack([truth.u, truth.v], axis=1))
    residual = (transform - np.eye(2)) * 10.0
    return np.array([shift[0], shift[1], residual[0, 0], residual[0, 1],
                     residual[1, 0], residual[1, 1]], dtype=np.float64)


def predicted(stage, out):
    basis = np.stack([stage.u, stage.v], axis=1)
    shift = np.clip(np.asarray(out[:2], dtype=np.float64), -A_CLIP, A_CLIP)
    residual = np.clip(np.asarray(out[2:], dtype=np.float64), R_CLIP[0], R_CLIP[1]).reshape(2, 2)
    transform = np.eye(2) + residual / 10.0
    return channel.Lattice(stage.origin + basis @ shift, basis @ transform[:, 0],
                           basis @ transform[:, 1])


def canvas(pixels):
    """The declared `192 x 192` grey canvas: aspect preserved, zero-padded, bilinear."""
    from PIL import Image

    grey = np.clip(np.asarray(pixels, dtype=np.float64).mean(axis=2), 0.0, 255.0).astype(np.uint8)
    height, width = grey.shape
    scale = IMAGE / max(height, width)
    new_w, new_h = max(1, int(round(width * scale))), max(1, int(round(height * scale)))
    resized = Image.fromarray(grey).resize((new_w, new_h), Image.BILINEAR)
    out = np.zeros((IMAGE, IMAGE), dtype=np.uint8)
    top, left = (IMAGE - new_h) // 2, (IMAGE - new_w) // 2
    out[top:top + new_h, left:left + new_w] = np.asarray(resized)
    return out


def scalars(stage, pixels):
    height, width = pixels.shape[:2]
    scale = 1.0 / max(height, width)
    return np.array([stage.origin[0] * scale, stage.origin[1] * scale,
                     stage.u[0] * scale, stage.u[1] * scale,
                     stage.v[0] * scale, stage.v[1] * scale,
                     width * scale, height * scale], dtype=np.float64)


def build_net(torch):
    class Net(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.body = torch.nn.Sequential(
                torch.nn.Conv2d(1, 16, 3, padding=1), torch.nn.ReLU(),
                torch.nn.Conv2d(16, 16, 3, padding=1), torch.nn.ReLU(), torch.nn.MaxPool2d(2),
                torch.nn.Conv2d(16, 32, 3, padding=1), torch.nn.ReLU(),
                torch.nn.Conv2d(32, 32, 3, padding=1), torch.nn.ReLU(), torch.nn.MaxPool2d(2),
                torch.nn.Conv2d(32, 48, 3, padding=1), torch.nn.ReLU(), torch.nn.MaxPool2d(2))
            self.head = torch.nn.Sequential(
                torch.nn.Linear(48 * 16 + 48 + 8, 64), torch.nn.ReLU(), torch.nn.Linear(64, 6))

        def forward(self, image, extra):
            features = self.body(image)
            pooled = torch.nn.functional.adaptive_avg_pool2d(features, (4, 4)).flatten(1)
            global_mean = features.mean(dim=(2, 3))
            return self.head(torch.cat([pooled, global_mean, extra], dim=1))

    return Net()


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--card-commit", required=True)
    parser.add_argument("--smoke", action="store_true",
                        help="tiny pre-run path check; its report is not evidence")
    args = parser.parse_args(argv)
    require_bounded_job()
    if args.smoke:
        global READ_GROUPS, FIT_GROUPS, WARM_GROUPS, CENSUS_GROUPS, STEPS, BATCH, MIN_FIT_BOARDS
        READ_GROUPS, FIT_GROUPS, WARM_GROUPS, CENSUS_GROUPS, STEPS, BATCH = 2, 2, 1, 2, 2, 8
        MIN_FIT_BOARDS = 1

    from m2_stream_v4 import sample_case_v4
    from tetris_vision.losses import targets_for
    from tetris_vision.preprocess import prepare_image

    import torch
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    torch.manual_seed(channel.SEED)

    started = time.monotonic()

    def load(group_index, view, split):
        case = sample_case_v4(group_index, view, split, channel.SEED, space=read.SPACE)
        prepared = prepare_image(case.frame.image, max_side=read.MAX_SIDE)
        return case, prepared, targets_for(case.frame.state, prepared)

    # ---- the declared read, refit identically -------------------------------------------------
    fit_rich, fit_labels = [], []
    for group in list(read._split_groups("training"))[:READ_GROUPS]:
        for view in (0, 1, 2):
            case, prepared, target = load(group, view, "training")
            known = target["known"].reshape(-1).numpy().astype(bool)
            if int(known.sum()) != CELLS:
                continue
            pixels = raster(case.frame.image)
            fit_rich.append(channel.rich_features(pixels, channel.granted_lattice(case.frame.state))[known])
            fit_labels.append(target["occupied"].reshape(-1).numpy().astype(bool)[known])
    fit_rich, fit_labels = np.vstack(fit_rich), np.concatenate(fit_labels)
    model = channel.fit_mlp(fit_rich, fit_labels)

    # ---- the regressor's fit population --------------------------------------------------------
    images, extras, targets, stage_fields, truth_fields = [], [], [], [], []
    outside_clip, rotations, refusals = 0, [], {}
    for group in list(read._split_groups("training"))[:FIT_GROUPS]:
        for view in (0, 1, 2):
            case = sample_case_v4(group, view, "training", channel.SEED, space=read.SPACE)
            pixels = raster(case.frame.image)
            truth = channel.granted_lattice(case.frame.state)
            stage = stage_or_none(pixels)
            if stage is None:
                client = case.record.get("client")
                refusals[client] = refusals.get(client, 0) + 1
                continue
            value = frame_terms(stage, truth)
            if (np.abs(value[:2]).max() > A_CLIP
                    or np.abs(value[2:]).max() > R_CLIP[1]
                    or np.abs(value[2:]).min() < R_CLIP[0]):
                outside_clip += 1
            rotations.append(rotation_degrees(stage, truth))
            images.append(canvas(pixels))
            extras.append(scalars(stage, pixels))
            targets.append(value)
            stage_fields.append(np.concatenate([stage.origin, stage.u, stage.v]))
            truth_fields.append(np.concatenate([truth.origin, truth.u, truth.v]))

    if len(images) < MIN_FIT_BOARDS:
        report = {"instrument": "exp093-frame-regression", "card": "EXP-093",
                  "card_commit": args.card_commit, "seed": channel.SEED, "space": read.SPACE,
                  "fit": {"declared_boards": FIT_GROUPS * 3, "boards_with_prior": len(images),
                          "stage_refusals": refusals, "floor": MIN_FIT_BOARDS},
                  "decision": {"verdict": "population-short"}, "status": "void",
                  "elapsed_seconds": round(time.monotonic() - started, 3)}
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps(report, indent=2), encoding="utf-8")
        print(json.dumps({"verdict": "population-short", "boards": len(images),
                          "refusals": refusals}, indent=2))
        return 0

    images = np.stack(images)
    extras = np.stack(extras)
    targets = np.stack(targets)
    stage_fields = np.stack(stage_fields)
    truth_fields = np.stack(truth_fields)
    count = len(images)

    def as_lattice(fields):
        return channel.Lattice(fields[0:2], fields[2:4], fields[4:6])

    def tensor_images(batch):
        return torch.from_numpy(batch).unsqueeze(1).float().div_(255.0)

    def displacement_of(net, batch_indices):
        rows = []
        for start in range(0, len(batch_indices), 64):
            index = batch_indices[start:start + 64]
            with torch.no_grad():
                out = net(tensor_images(images[index]), torch.from_numpy(extras[index]).float())
            for position, item in enumerate(index):
                stage = as_lattice(stage_fields[item])
                truth = as_lattice(truth_fields[item])
                unit = 0.5 * (float(np.abs(truth.u).max()) + float(np.abs(truth.v).max()))
                rows.append(displacement(predicted(stage, out[position].numpy()), truth, unit))
        return rows

    net = build_net(torch)
    optimizer = torch.optim.Adam(net.parameters(), lr=LR, weight_decay=WEIGHT_DECAY)
    generator = np.random.default_rng(channel.SEED)
    before = displacement_of(net, np.arange(count))
    first_loss = last_loss = None
    net.train()
    for step in range(STEPS):
        index = generator.integers(0, count, BATCH)
        value = torch.nn.functional.smooth_l1_loss(
            net(tensor_images(images[index]), torch.from_numpy(extras[index]).float()),
            torch.from_numpy(targets[index]).float(), beta=1.0)
        optimizer.zero_grad()
        value.backward()
        optimizer.step()
        if step == 0:
            first_loss = float(value.item())
        last_loss = float(value.item())
    net.eval()
    after = displacement_of(net, np.arange(count))

    # ---- scoring ------------------------------------------------------------------------------
    unavailable = 0
    outside_inference = 0

    def evaluate(rows_input):
        nonlocal unavailable, outside_inference
        arms = {"stage": [], "joint": [], "granted": []}
        rows = []
        for case, target in rows_input:
            pixels = raster(case.frame.image)
            truth = channel.granted_lattice(case.frame.state)
            stage = stage_or_none(pixels)
            if stage is None:
                unavailable += 1
                continue
            terms = frame_terms(stage, truth)
            if (np.abs(terms[:2]).max() > A_CLIP or np.abs(terms[2:]).max() > R_CLIP[1]
                    or np.abs(terms[2:]).min() < R_CLIP[0]):
                outside_inference += 1
            with torch.no_grad():
                out = net(tensor_images(canvas(pixels)[None, :, :]),
                          torch.from_numpy(scalars(stage, pixels)[None, :]).float())[0].numpy()
            joint = predicted(stage, out)
            unit = 0.5 * (float(np.abs(truth.u).max()) + float(np.abs(truth.v).max()))
            known = target["known"].reshape(-1).numpy().astype(bool)
            labels = target["occupied"].reshape(-1).numpy().astype(bool)
            row = {"client": case.record.get("client"),
                   "case": case.record.get("sample_id") or case.record.get("name"),
                   "stage_displacement": round(displacement(stage, truth, unit), 6),
                   "joint_displacement": round(displacement(joint, truth, unit), 6),
                   "rotation_deg": round(rotation_degrees(stage, truth), 6),
                   "predicted": [round(float(value), 6) for value in out], "arms": {}}
            for name, lattice in (("stage", stage), ("joint", joint), ("granted", truth)):
                logits = channel.apply_mlp(model, channel.rich_features(pixels, lattice))
                block = channel.counts(logits, labels, known)
                arms[name].append(block)
                row["arms"][name] = bool(np.array_equal((logits > 0.0)[known], labels[known]))
            rows.append(row)
        return rows, arms

    census_cases = []
    for group in list(read._split_groups("development"))[:CENSUS_GROUPS]:
        for view in (0, 1, 2):
            case, prepared, target = load(group, view, "development")
            known = target["known"].reshape(-1).numpy().astype(bool)
            if int(known.sum()) == CELLS:
                census_cases.append((case, target))
    census_rows, census_arms = evaluate(census_cases)

    warm_cases = []
    for group in list(read._split_groups("training"))[-WARM_GROUPS:]:
        for view in (0, 1, 2):
            case, prepared, target = load(group, view, "training")
            known = target["known"].reshape(-1).numpy().astype(bool)
            if int(known.sum()) == CELLS:
                warm_cases.append((case, target))
    warm_rows, warm_arms = evaluate(warm_cases)

    def summary(rows, arms):
        pooled = {name: channel.pool(blocks) for name, blocks in arms.items()}
        clients = sorted({row["client"] for row in rows})
        return {name: {
            "exact_boards": sum(1 for row in rows if row["arms"][name]),
            "boards": len(rows),
            "exact_rate": round(sum(1 for row in rows if row["arms"][name]) / len(rows), 6),
            "error": round(channel.error_rate(pooled[name]), 6),
            "mean_displacement": round(float(np.mean([row[f"{name}_displacement"] for row in rows])), 6)
            if name in ("stage", "joint") else 0.0,
            "by_client": {client: {
                "boards": sum(1 for row in rows if row["client"] == client),
                "exact_boards": sum(1 for row in rows if row["client"] == client and row["arms"][name])}
                for client in clients}} for name in ("stage", "joint", "granted")}

    census = summary(census_rows, census_arms)
    warm = summary(warm_rows, warm_arms)
    near = [row for row in census_rows if row["stage_displacement"] <= NEAR_CELLS]
    far = [row for row in census_rows if row["stage_displacement"] > NEAR_CELLS]
    split = {
        "near": {"boards": len(near),
                 "stage": sum(1 for row in near if row["arms"]["stage"]),
                 "joint": sum(1 for row in near if row["arms"]["joint"]),
                 "granted": sum(1 for row in near if row["arms"]["granted"])},
        "far": {"boards": len(far),
                "stage": sum(1 for row in far if row["arms"]["stage"]),
                "joint": sum(1 for row in far if row["arms"]["joint"]),
                "granted": sum(1 for row in far if row["arms"]["granted"])}}

    reproduced = (census["stage"]["exact_boards"] == CONTROL_STAGE
                  and census["granted"]["exact_boards"] == CONTROL_GRANTED
                  and len(census_rows) == CONTROL_BOARDS)
    total = census["joint"]["exact_boards"]
    if not reproduced:
        verdict = "control-diverges"
    elif (total >= GRANT_TOTAL and split["near"]["joint"] >= GRANT_NEAR
          and split["far"]["joint"] >= GRANT_FAR):
        verdict = "joint-carries"
    elif total >= PARTIAL_TOTAL:
        verdict = "joint-partial"
    else:
        verdict = "joint-refused"

    census_rotations = [row["rotation_deg"] for row in census_rows]
    report = {
        "instrument": "exp093-frame-regression", "card": "EXP-093",
        "replaces": {"card": "EXP-092", "card_commit": "50acb50",
                     "receipt": "runs/exp092-job-r2.json", "defect": "V-314",
                     "result": "joint-refused, confounded by the clip"},
        "card_commit": args.card_commit, "seed": channel.SEED, "space": read.SPACE,
        "declared": {"read_groups": READ_GROUPS, "fit_groups": FIT_GROUPS, "warm_groups": WARM_GROUPS,
                     "census_groups": CENSUS_GROUPS, "image": IMAGE, "steps": STEPS, "batch": BATCH,
                     "lr": LR, "weight_decay": WEIGHT_DECAY, "near_cells": NEAR_CELLS,
                     "a_clip": A_CLIP, "r_clip": list(R_CLIP),
                     "grant": {"total": GRANT_TOTAL, "near": GRANT_NEAR, "far": GRANT_FAR},
                     "partial_total": PARTIAL_TOTAL,
                     "parameterisation": "truth origin in stage cells and 10 (X - I), X = S^-1 [u_t, v_t]"},
        "fit": {"boards": count, "declared_boards": FIT_GROUPS * 3, "stage_refusals": refusals,
                "targets_outside_clip": outside_clip,
                "rotation_deg_max": round(float(np.max(rotations)), 6),
                "first_loss": round(first_loss, 6), "last_loss": round(last_loss, 6),
                "displacement_before": round(float(np.mean(before)), 6),
                "displacement_after": round(float(np.mean(after)), 6)},
        "control": {"reproduced": bool(reproduced), "stage": census["stage"]["exact_boards"],
                    "granted": census["granted"]["exact_boards"], "boards": len(census_rows),
                    "expected": {"stage": CONTROL_STAGE, "granted": CONTROL_GRANTED,
                                 "boards": CONTROL_BOARDS}},
        "rotation": {"census_max_deg": round(float(np.max(census_rotations)), 6),
                     "census_median_deg": round(float(np.median(census_rotations)), 6),
                     "boards_over_0_25_deg": sum(1 for value in census_rotations if value > 0.25)},
        "census": census, "split": split, "warm": warm,
        "decision": {"verdict": verdict, "total": total,
                     "gap_share": round((total - CONTROL_STAGE) / (CONTROL_GRANTED - CONTROL_STAGE), 6),
                     "far_share": round(split["far"]["joint"] / max(1, split["far"]["granted"]), 6),
                     "grant": {"total": GRANT_TOTAL, "near": GRANT_NEAR, "far": GRANT_FAR}},
        "unavailable_boards": unavailable,
        "targets_outside_clip_inference": outside_inference,
        "boards": census_rows, "warm_boards": warm_rows,
        "elapsed_seconds": round(time.monotonic() - started, 3),
        "status": "scored" if reproduced else "void",
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps({"verdict": verdict,
                      "census": {name: census[name]["exact_boards"] for name in census},
                      "error": {name: census[name]["error"] for name in census},
                      "mean_displacement": {name: census[name]["mean_displacement"] for name in census},
                      "split": split, "fit": report["fit"], "rotation": report["rotation"],
                      "decision": report["decision"], "control": report["control"],
                      "warm": {name: warm[name]["exact_boards"] for name in warm},
                      "elapsed": report["elapsed_seconds"]}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
