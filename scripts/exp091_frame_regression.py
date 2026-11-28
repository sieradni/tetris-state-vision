"""EXP-091: one feed-forward frame estimate - can a single map carry the frame?

EXP-090 refused a translation-only arm (`98` of `446` exact) and a basis-only arm (`88`) and admitted
one mechanism: a single joint per-board frame estimate that may move to a different grid. This pass
builds it as a regression, not a search.

The stage's lattice is exactly axis-aligned on every measured board (EXP-090: `0.0` degrees of angle
error), so the frame is four numbers: the truth origin expressed in stage cells and the two pitch
ratios. One convolutional regressor maps a `192 x 192` grey canvas of the capture plus the stage's own
six lattice values to `(a_x, a_y, 10 p_x, 10 p_y)`; the predicted lattice is the stage origin plus the
predicted shift along the stage basis, with each pitch scaled by `1 + p`. There is no candidate set, no
score, no criterion and no threshold, which is what distinguishes this from EXP-013's candidate
re-ranking and EXP-039's self-consistency selection.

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
A_CLIP = 40.0
P_CLIP = (-0.95, 5.0)
CONTROL_STAGE = 34
CONTROL_GRANTED = 301
CONTROL_BOARDS = 446
GRANT_TOTAL, GRANT_NEAR, GRANT_FAR = 168, 89, 37
PARTIAL_TOTAL = 99
CELLS = channel.CELLS


def centres(lattice):
    rows = (np.arange(CELLS) // 10)[:, None].astype(np.float64)
    columns = (np.arange(CELLS) % 10)[:, None].astype(np.float64)
    a, b = columns + 0.5, rows + 0.5
    return lattice.origin[None, :] + a * lattice.u[None, :] + b * lattice.v[None, :]


def displacement(lattice, truth, unit):
    return float(np.linalg.norm(centres(lattice) - centres(truth), axis=1).mean() / unit)


def axis_aligned(lattice):
    return abs(float(lattice.u[1])) < 1e-6 and abs(float(lattice.v[0])) < 1e-6


def residual(stage, truth):
    """`(a_x, a_y, 10 p_x, 10 p_y)` - the truth lattice in the stage's own coordinates."""
    shift = np.linalg.solve(np.stack([stage.u, stage.v], axis=1), truth.origin - stage.origin)
    ratio_u = float(np.linalg.norm(truth.u) / np.linalg.norm(stage.u) - 1.0)
    ratio_v = float(np.linalg.norm(truth.v) / np.linalg.norm(stage.v) - 1.0)
    return np.array([shift[0], shift[1], 10.0 * ratio_u, 10.0 * ratio_v], dtype=np.float64)


def predicted(stage, out):
    a_x = float(np.clip(out[0], -A_CLIP, A_CLIP))
    a_y = float(np.clip(out[1], -A_CLIP, A_CLIP))
    ratio_u = float(np.clip(out[2] / 10.0, P_CLIP[0], P_CLIP[1]))
    ratio_v = float(np.clip(out[3] / 10.0, P_CLIP[0], P_CLIP[1]))
    return channel.Lattice(stage.origin + a_x * stage.u + a_y * stage.v,
                           stage.u * (1.0 + ratio_u), stage.v * (1.0 + ratio_v))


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
                torch.nn.Linear(48 * 16 + 48 + 8, 64), torch.nn.ReLU(), torch.nn.Linear(64, 4))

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
        global READ_GROUPS, FIT_GROUPS, WARM_GROUPS, CENSUS_GROUPS, STEPS, BATCH
        READ_GROUPS, FIT_GROUPS, WARM_GROUPS, CENSUS_GROUPS, STEPS, BATCH = 2, 2, 1, 2, 2, 8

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
    outside_clip = 0
    for group in list(read._split_groups("training"))[:FIT_GROUPS]:
        for view in (0, 1, 2):
            case = sample_case_v4(group, view, "training", channel.SEED, space=read.SPACE)
            pixels = raster(case.frame.image)
            truth = channel.granted_lattice(case.frame.state)
            stage = channel.stage_lattice_for(pixels)
            if not (axis_aligned(stage) and axis_aligned(truth)):
                raise SystemExit("a lattice is not axis-aligned; the four-parameter frame does not hold")
            value = residual(stage, truth)
            if not (P_CLIP[0] <= value[2] / 10.0 <= P_CLIP[1] and P_CLIP[0] <= value[3] / 10.0 <= P_CLIP[1]):
                outside_clip += 1
            images.append(canvas(pixels))
            extras.append(scalars(stage, pixels))
            targets.append(value)
            stage_fields.append(np.concatenate([stage.origin, stage.u, stage.v]))
            truth_fields.append(np.concatenate([truth.origin, truth.u, truth.v]))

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
    def evaluate(rows_input):
        arms = {"stage": [], "joint": [], "granted": []}
        rows = []
        for case, target in rows_input:
            pixels = raster(case.frame.image)
            truth = channel.granted_lattice(case.frame.state)
            stage = channel.stage_lattice_for(pixels)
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

    report = {
        "instrument": "exp091-frame-regression", "card": "EXP-091",
        "card_commit": args.card_commit, "seed": channel.SEED, "space": read.SPACE,
        "declared": {"read_groups": READ_GROUPS, "fit_groups": FIT_GROUPS, "warm_groups": WARM_GROUPS,
                     "census_groups": CENSUS_GROUPS, "image": IMAGE, "steps": STEPS, "batch": BATCH,
                     "lr": LR, "weight_decay": WEIGHT_DECAY, "near_cells": NEAR_CELLS,
                     "a_clip": A_CLIP, "p_clip": list(P_CLIP),
                     "grant": {"total": GRANT_TOTAL, "near": GRANT_NEAR, "far": GRANT_FAR},
                     "partial_total": PARTIAL_TOTAL,
                     "parameterisation": "truth origin in stage cells, ten times the pitch ratios"},
        "fit": {"boards": count, "targets_outside_pitch_clip": outside_clip,
                "first_loss": round(first_loss, 6), "last_loss": round(last_loss, 6),
                "displacement_before": round(float(np.mean(before)), 6),
                "displacement_after": round(float(np.mean(after)), 6)},
        "control": {"reproduced": bool(reproduced), "stage": census["stage"]["exact_boards"],
                    "granted": census["granted"]["exact_boards"], "boards": len(census_rows),
                    "expected": {"stage": CONTROL_STAGE, "granted": CONTROL_GRANTED,
                                 "boards": CONTROL_BOARDS}},
        "census": census, "split": split, "warm": warm,
        "decision": {"verdict": verdict, "total": total,
                     "gap_share": round((total - CONTROL_STAGE) / (CONTROL_GRANTED - CONTROL_STAGE), 6),
                     "far_share": round(split["far"]["joint"] / max(1, split["far"]["granted"]), 6),
                     "grant": {"total": GRANT_TOTAL, "near": GRANT_NEAR, "far": GRANT_FAR}},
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
                      "split": split, "fit": report["fit"],
                      "decision": report["decision"], "control": report["control"],
                      "warm": {name: warm[name]["exact_boards"] for name in warm},
                      "elapsed": report["elapsed_seconds"]}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
