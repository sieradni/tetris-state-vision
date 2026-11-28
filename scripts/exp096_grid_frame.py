"""EXP-096: the discrete grid frame - a finite alphabet of lattices and a learned selector.

EXP-095 refused the continuous pooled map (`joint-refused`, `0` of `446`) and left one form open: a
per-board frame decided as one of a finite set of lattices. This instrument tests that form the only way
it can be tested honestly - it measures the *ceiling* of a declared alphabet under a truth-chosen class,
and then measures whether a classifier on the same trunk can choose the class.

The alphabet lives in EXP-095's own parameterisation - the truth origin in stage cells and `10 (X - I)`,
`X = S^-1 [u_t, v_t]` - so class `k` applied to a board is `predicted(stage, class_k)`, the same
construction, clipping and basis as the continuous map. Class `0` is the identity, so "the stage's grid
is already right" is always decidable. The other classes are k-medoids of the *training* target
distribution at the sizes the card declares, and `K = 1,535` is the whole fit population.

Three bounded stages, as in EXP-094/095: `alphabet` builds the class sets and the fit labels from the
cached population; `fit` trains the `64`-class selector in exactly-resumable chunks; `score` measures the
census once per arm - stage, granted, selector and the four oracle ceilings - with the same read.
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
import exp094_frame_regression as base  # noqa: E402

STEPS = 1500
BATCH = 32
LR = 1e-3
WEIGHT_DECAY = 1e-4
NEAR_CELLS = 0.25
FRAME_REQUIREMENT = 0.064
A_CLIP = 30.0
R_CLIP = (-10.0, 20.0)
ALPHABET_SIZES = (16, 64, 256, 1535)
K_SELECT = 64
MEDOID_ITERS = 12
CENSUS_GROUPS = 200
WARM_GROUPS = 64
CONTROL_STAGE = 34
CONTROL_GRANTED = 301
CONTROL_BOARDS = 446
GRANT_TOTAL, GRANT_NEAR, GRANT_FAR = 168, 89, 37
PARTIAL_TOTAL = 99
CELLS = channel.CELLS
SMOKE = {"steps": 4, "sizes": (4, 8), "select": 4, "census": 1, "warm": 1, "chunk": 4}


def say(message):
    print(message, flush=True)


def clipped(values):
    """Clip exactly as the emitter does: shift to `+/- A_CLIP`, residual to `R_CLIP`."""
    out = np.array(values, dtype=np.float64, copy=True)
    out[..., :2] = np.clip(out[..., :2], -A_CLIP, A_CLIP)
    out[..., 2:] = np.clip(out[..., 2:], R_CLIP[0], R_CLIP[1])
    return out


def kmedoids(data, count, seed=channel.SEED, iters=MEDOID_ITERS):
    """Deterministic k-medoids: k-means++ seeding, Lloyd assignment, medoid update."""
    rng = np.random.default_rng(seed)
    n = len(data)
    centres = [data[int(rng.integers(n))]]
    distance = ((data - centres[0]) ** 2).sum(axis=1)
    for _ in range(count - 1):
        probabilities = distance / distance.sum()
        centres.append(data[int(rng.choice(n, p=probabilities))])
        distance = np.minimum(distance, ((data - centres[-1]) ** 2).sum(axis=1))
    centres = np.array(centres)
    for _ in range(iters):
        squared = ((data[:, None, :] - centres[None, :, :]) ** 2).sum(axis=2)
        assignment = squared.argmin(axis=1)
        for index in range(count):
            members = np.where(assignment == index)[0]
            if len(members) == 0:
                continue
            block = data[members]
            pairwise = ((block[:, None, :] - block[None, :, :]) ** 2).sum(axis=2)
            centres[index] = block[int(pairwise.sum(axis=1).argmin())]
    return centres


def lattice_arrays(stage, classes):
    """`predicted(stage, class_k)` for every class, as `(K, 2)` origin, `u` and `v` arrays."""
    basis = np.stack([stage.u, stage.v], axis=1)
    shift = np.clip(classes[:, :2], -A_CLIP, A_CLIP)
    residual = np.clip(classes[:, 2:], R_CLIP[0], R_CLIP[1]).reshape(-1, 2, 2)
    transform = np.eye(2)[None] + residual / 10.0
    origin = stage.origin[None, :] + shift @ basis.T
    u = transform[:, 0, 0][:, None] * basis[None, :, 0] + transform[:, 1, 0][:, None] * basis[None, :, 1]
    v = transform[:, 0, 1][:, None] * basis[None, :, 0] + transform[:, 1, 1][:, None] * basis[None, :, 1]
    return origin, u, v


def class_centres(origin, u, v):
    rows = (np.arange(CELLS) // 10)[:, None].astype(np.float64)
    columns = (np.arange(CELLS) % 10)[:, None].astype(np.float64)
    a, b = (columns + 0.5)[None, :, :], (rows + 0.5)[None, :, :]
    return origin[:, None, :] + a * u[:, None, :] + b * v[:, None, :]


def class_displacements(stage, truth, classes):
    """Every class's displacement against one board's truth, in cells (the alphabet's own metric)."""
    origin, u, v = lattice_arrays(stage, classes)
    centres = class_centres(origin, u, v)
    target = base.centres(truth)
    unit = 0.5 * (float(np.abs(truth.u).max()) + float(np.abs(truth.v).max()))
    return np.linalg.norm(centres - target[None, :, :], axis=2).mean(axis=1) / unit


def class_lattice(stage, vector):
    origin, u, v = lattice_arrays(stage, np.asarray(vector, dtype=np.float64)[None, :])
    return channel.Lattice(origin[0], u[0], v[0])


def build_selector(torch, classes):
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
                torch.nn.Linear(48 * 16 + 48 + 8, 64), torch.nn.ReLU(), torch.nn.Linear(64, classes))

        def forward(self, image, extra):
            features = self.body(image)
            pooled = torch.nn.functional.adaptive_avg_pool2d(features, (4, 4)).flatten(1)
            global_mean = features.mean(dim=(2, 3))
            return self.head(torch.cat([pooled, global_mean, extra], dim=1))

    return Net()


def single_thread(torch):
    torch.set_num_threads(1)
    try:
        torch.set_num_interop_threads(1)
    except RuntimeError:
        pass


def nearest_labels(data, classes):
    squared = ((data[:, None, :] - classes[None, :, :]) ** 2).sum(axis=2)
    return squared.argmin(axis=1)


def self_check(select):
    """The vectorised emitter and metric must agree with EXP-094/095's scalar ones."""
    with np.load(ROOT / "runs" / "exp094" / "cache" / "population.npz") as data:
        targets, stages, truths = data["targets"], data["stage_fields"], data["truth_fields"]
    classes = clipped(targets[:select])
    algebra, scalar = [], []
    for board in range(0, len(targets), 97):
        stage = channel.Lattice(stages[board][0:2], stages[board][2:4], stages[board][4:6])
        truth = channel.Lattice(truths[board][0:2], truths[board][2:4], truths[board][4:6])
        unit = 0.5 * (float(np.abs(truth.u).max()) + float(np.abs(truth.v).max()))
        algebra.append(class_displacements(stage, truth, classes))
        for index in range(len(classes)):
            scalar.append(base.displacement(base.predicted(stage, classes[index]), truth, unit))
    algebra = np.concatenate(algebra)
    return {"pairs": int(len(algebra)),
            "max_abs_difference": float(np.max(np.abs(algebra - np.array(scalar))))}


def stage_alphabet(cache, sizes, select):
    import torch  # noqa: F401  (imported for symmetry with the other stages)
    started = time.monotonic()
    with np.load(ROOT / "runs" / "exp094" / "cache" / "population.npz") as data:
        targets = data["targets"]
    population = clipped(targets)
    identity = np.zeros(6, dtype=np.float64)
    payload, meta = {}, {}
    for size in sizes:
        if size >= len(population):
            # `K = 1,535` is the whole fit population: every training frame is a class, plus identity.
            classes = np.vstack([identity, population])
        else:
            classes = np.vstack([identity, kmedoids(population, size - 1)])
        payload[f"classes_{size}"] = classes
        distances = np.sort(((population[:, None, :] - classes[None, :, :]) ** 2).sum(axis=2), axis=1)
        nearest = np.sqrt(distances[:, 0])
        meta[str(size)] = {"alphabet_size": int(len(classes)),
                           "nearest_class_distance_median": round(float(np.median(nearest)), 6),
                           "nearest_class_distance_p95": round(float(np.percentile(nearest, 95)), 6)}
        say(f"alphabet K={size}: {len(classes)} classes at {time.monotonic() - started:.1f} s")
    labels = nearest_labels(population, payload[f"classes_{select}"])
    counts = np.bincount(labels, minlength=len(payload[f"classes_{select}"]))
    payload["labels"] = labels.astype(np.int64)
    payload["select"] = np.array([select])
    np.savez(cache / "alphabet.npz", **payload)
    elapsed = time.monotonic() - started
    base_rate = float(counts.max() / counts.sum())
    payload_meta = {"stage": "alphabet", "select": select, "sizes": list(sizes),
                    "boards": int(len(population)), "base_rate": round(base_rate, 6),
                    "labels_per_class": [int(counts[i]) for i in range(len(counts))],
                    "classes": meta, "elapsed_seconds": round(elapsed, 3)}
    (cache / "alphabet-meta.json").write_text(json.dumps(payload_meta, indent=2), encoding="utf-8")
    say(f"alphabet stage done in {elapsed:.1f} s: {len(population)} boards, "
        f"base rate {base_rate:.6f} at K={select}")
    return payload_meta


def stage_fit(cache, steps, select, chunk_steps):
    import torch
    single_thread(torch)

    started = time.monotonic()
    with np.load(cache / "alphabet.npz") as data:
        labels = data["labels"]
    with np.load(ROOT / "runs" / "exp094" / "cache" / "population.npz") as data:
        images, extras = data["images"], data["extras"]
    count = len(images)

    def tensor_images(batch):
        return torch.from_numpy(batch).unsqueeze(1).float().div_(255.0)

    def accuracy(net):
        correct = 0
        for start in range(0, count, 256):
            index = slice(start, start + 256)
            with torch.no_grad():
                out = net(tensor_images(images[index]), torch.from_numpy(extras[index]).float())
            correct += int((out.argmax(dim=1).numpy() == labels[index]).sum())
        return correct / count

    state_path = cache / "selector.pt"
    if state_path.exists():
        state = torch.load(state_path, weights_only=False)
        net = build_selector(torch, select)
        net.load_state_dict(state["net"])
        optimizer = torch.optim.Adam(net.parameters(), lr=LR, weight_decay=WEIGHT_DECAY)
        optimizer.load_state_dict(state["optimizer"])
        generator = np.random.default_rng()
        generator.bit_generator.state = state["rng"]
        step_done = int(state["step"])
        first_loss, last_loss = state["first_loss"], state["last_loss"]
        before = state["accuracy_before"]
        chunks = list(state["chunk_seconds"])
        say(f"resuming the selector at step {step_done} of {steps} after {len(chunks)} chunks")
    else:
        torch.manual_seed(channel.SEED)
        net = build_selector(torch, select)
        optimizer = torch.optim.Adam(net.parameters(), lr=LR, weight_decay=WEIGHT_DECAY)
        generator = np.random.default_rng(channel.SEED)
        step_done, first_loss, last_loss, chunks = 0, None, None, []
        net.eval()
        before = accuracy(net)
        say(f"selector accuracy before {before:.6f} at {time.monotonic() - started:.1f} s")

    target_step = min(step_done + chunk_steps, steps)
    net.train()
    fitted = time.monotonic()
    while step_done < target_step:
        index = generator.integers(0, count, BATCH)
        value = torch.nn.functional.cross_entropy(
            net(tensor_images(images[index]), torch.from_numpy(extras[index]).float()),
            torch.from_numpy(labels[index]).long())
        optimizer.zero_grad()
        value.backward()
        optimizer.step()
        step_done += 1
        if step_done == 1:
            first_loss = float(value.item())
        last_loss = float(value.item())
        if step_done % 250 == 0 or step_done == steps:
            spent = time.monotonic() - fitted
            say(f"step {step_done}/{steps}, loss {last_loss:.6f}, {spent:.1f} s this chunk, "
                f"{spent / max(1, step_done - (target_step - chunk_steps)):.3f} s/step")

    chunks.append(round(time.monotonic() - fitted, 3))
    torch.save({"net": net.state_dict(), "optimizer": optimizer.state_dict(),
                "rng": generator.bit_generator.state, "step": step_done,
                "first_loss": first_loss, "last_loss": last_loss,
                "accuracy_before": before, "chunk_seconds": chunks}, state_path)
    complete = step_done == steps
    after = None
    if complete:
        net.eval()
        after = accuracy(net)
    elapsed = sum(chunks)
    alphabet_meta = json.loads((cache / "alphabet-meta.json").read_text(encoding="utf-8"))
    meta = {"stage": "fit", "boards": count, "classes": select, "steps": step_done,
            "declared_steps": steps, "batch": BATCH, "complete": bool(complete),
            "first_loss": round(first_loss, 6), "last_loss": round(last_loss, 6),
            "accuracy_before": round(float(before), 6),
            "accuracy_after": None if after is None else round(float(after), 6),
            "base_rate": alphabet_meta["base_rate"],
            "chunks": chunks, "elapsed_seconds": round(elapsed, 3)}
    (cache / "fit-meta.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    say(f"selector chunk done: step {step_done}/{steps}, {chunks[-1]:.1f} s this chunk, "
        f"{elapsed:.1f} s total" + (f", accuracy {before:.6f} -> {after:.6f}" if complete else ""))
    return meta


def stage_score(cache, card_commit, output, sizes, select):
    import torch
    single_thread(torch)

    from m2_stream_v4 import sample_case_v4
    from tetris_vision.losses import targets_for
    from tetris_vision.preprocess import prepare_image

    started = time.monotonic()
    with np.load(ROOT / "runs" / "exp094" / "cache" / "read.npz") as data:
        model = channel.fit_mlp(data["fit_rich"], data["fit_labels"])
    with np.load(cache / "alphabet.npz") as data:
        classes = {size: data[f"classes_{size}"] for size in sizes}
    alphabet_meta = json.loads((cache / "alphabet-meta.json").read_text(encoding="utf-8"))
    fit_meta = json.loads((cache / "fit-meta.json").read_text(encoding="utf-8"))
    net = build_selector(torch, select)
    state = torch.load(cache / "selector.pt", weights_only=False)
    net.load_state_dict(state["net"])
    net.eval()

    def tensor_images(batch):
        return torch.from_numpy(batch).unsqueeze(1).float().div_(255.0)

    arms = ["stage", "selector", "granted"] + [f"oracle_{size}" for size in sizes]
    unavailable = 0
    agreement = []

    def evaluate(rows_input):
        nonlocal unavailable
        blocks = {name: [] for name in arms}
        rows = []
        for case, target in rows_input:
            pixels = raster(case.frame.image)
            truth = channel.granted_lattice(case.frame.state)
            stage = base.stage_or_none(pixels)
            if stage is None:
                unavailable += 1
                continue
            unit = 0.5 * (float(np.abs(truth.u).max()) + float(np.abs(truth.v).max()))
            with torch.no_grad():
                logits = net(tensor_images(base.canvas(pixels)[None, :, :]),
                             torch.from_numpy(base.scalars(stage, pixels)[None, :]).float())[0]
            chosen = int(logits.argmax(dim=0).item())
            row = {"client": case.record.get("client"),
                   "case": case.record.get("sample_id") or case.record.get("name"),
                   "stage_displacement": round(base.displacement(stage, truth, unit), 6),
                   "rotation_deg": round(base.rotation_degrees(stage, truth), 6),
                   "selector_class": chosen, "arms": {}, "oracle_class": {}, "matching": {}}
            lattices = {"stage": stage, "granted": truth}
            lattices["selector"] = class_lattice(stage, classes[select][chosen])
            for size in sizes:
                vector = classes[size]
                distance = class_displacements(stage, truth, vector)
                best = int(distance.argmin())
                row["oracle_class"][str(size)] = best
                row["matching"][str(size)] = bool(best == chosen)
                lattices[f"oracle_{size}"] = class_lattice(stage, vector[best])
                row[f"oracle_{size}_displacement"] = round(float(distance[best]), 6)
            row["selector_displacement"] = round(
                base.displacement(lattices["selector"], truth, unit), 6)
            row["selector_matches_oracle"] = bool(row["matching"][str(select)])
            agreement.append(row["selector_matches_oracle"])
            for name in arms:
                lattice = lattices[name]
                logits_cells = channel.apply_mlp(model, channel.rich_features(pixels, lattice))
                known = target["known"].reshape(-1).numpy().astype(bool)
                labels = target["occupied"].reshape(-1).numpy().astype(bool)
                blocks[name].append(channel.counts(logits_cells, labels, known))
                row["arms"][name] = bool(np.array_equal((logits_cells > 0.0)[known], labels[known]))
            rows.append(row)
        return rows, blocks

    def build(split, groups_limit, description):
        cases = []
        split_groups = list(read._split_groups(split))
        chosen = split_groups[:groups_limit] if split == "development" else split_groups[-groups_limit:]
        for group in chosen:
            for view in (0, 1, 2):
                case = sample_case_v4(group, view, split, channel.SEED, space=read.SPACE)
                prepared = prepare_image(case.frame.image, max_side=read.MAX_SIDE)
                target = targets_for(case.frame.state, prepared)
                known = target["known"].reshape(-1).numpy().astype(bool)
                if int(known.sum()) == CELLS:
                    cases.append((case, target))
        say(f"{description} population {len(cases)} boards at {time.monotonic() - started:.1f} s")
        return cases

    census_cases = build("development", CENSUS_GROUPS, "census")
    census_rows, census_blocks = evaluate(census_cases)
    say(f"census scored at {time.monotonic() - started:.1f} s")
    warm_cases = build("training", WARM_GROUPS, "training-mix")
    warm_rows, warm_blocks = evaluate(warm_cases)
    say(f"training-mix slice scored at {time.monotonic() - started:.1f} s")

    def summary(rows, blocks):
        pooled = {name: channel.pool(blocks[name]) for name in arms}
        clients = sorted({row["client"] for row in rows})
        out = {}
        for name in arms:
            exact = sum(1 for row in rows if row["arms"][name])
            key = f"{name}_displacement"
            if name == "stage":
                key = "stage_displacement"
            elif name == "granted":
                key = None
            elif name == "selector":
                key = "selector_displacement"
            out[name] = {"exact_boards": exact, "boards": len(rows),
                         "exact_rate": round(exact / len(rows), 6),
                         "error": round(channel.error_rate(pooled[name]), 6),
                         "mean_displacement": round(float(np.mean([row[key] for row in rows])), 6)
                         if key else 0.0}
            if name in ("stage", "selector", "granted"):
                out[name]["by_client"] = {
                    client: {"boards": sum(1 for row in rows if row["client"] == client),
                             "exact_boards": sum(1 for row in rows
                                                 if row["client"] == client and row["arms"][name])}
                    for client in clients}
        return out

    census = summary(census_rows, census_blocks)
    warm = summary(warm_rows, warm_blocks)
    near = [row for row in census_rows if row["stage_displacement"] <= NEAR_CELLS]
    far = [row for row in census_rows if row["stage_displacement"] > NEAR_CELLS]
    split = {"near": {"boards": len(near)}, "far": {"boards": len(far)}}
    for name in arms:
        split["near"][name] = sum(1 for row in near if row["arms"][name])
        split["far"][name] = sum(1 for row in far if row["arms"][name])

    ceilings = {}
    for size in sizes:
        distances = [row[f"oracle_{size}_displacement"] for row in census_rows]
        ceilings[str(size)] = {
            "alphabet_size": alphabet_meta["classes"][str(size)]["alphabet_size"],
            "exact_boards": census[f"oracle_{size}"]["exact_boards"],
            "error": census[f"oracle_{size}"]["error"],
            "mean_displacement": round(float(np.mean(distances)), 6),
            "median_displacement": round(float(np.median(distances)), 6),
            "share_within_near": round(sum(1 for value in distances if value <= NEAR_CELLS) / len(distances), 6),
            "share_within_requirement": round(
                sum(1 for value in distances if value <= FRAME_REQUIREMENT) / len(distances), 6),
            "nearest_class_distance_median": alphabet_meta["classes"][str(size)][
                "nearest_class_distance_median"],
            "selector_matches_oracle": round(
                sum(1 for row in census_rows if row["matching"][str(size)]) / len(census_rows), 6)}

    reproduced = (census["stage"]["exact_boards"] == CONTROL_STAGE
                  and census["granted"]["exact_boards"] == CONTROL_GRANTED
                  and len(census_rows) == CONTROL_BOARDS)
    total = census["selector"]["exact_boards"]
    if not reproduced:
        verdict = "control-diverges"
    elif (total >= GRANT_TOTAL and split["near"]["selector"] >= GRANT_NEAR
          and split["far"]["selector"] >= GRANT_FAR):
        verdict = "grid-carries"
    elif total >= PARTIAL_TOTAL:
        verdict = "grid-partial"
    else:
        verdict = "grid-refused"

    report = {
        "instrument": "exp096-grid-frame", "card": "EXP-096", "card_commit": card_commit,
        "replaces": None, "seed": channel.SEED, "space": read.SPACE,
        "declared": {"steps": STEPS, "batch": BATCH, "lr": LR, "weight_decay": WEIGHT_DECAY,
                     "alphabet_sizes": list(sizes), "select": select, "medoid_iters": MEDOID_ITERS,
                     "image": base.IMAGE, "near_cells": NEAR_CELLS,
                     "frame_requirement": FRAME_REQUIREMENT, "a_clip": A_CLIP,
                     "r_clip": list(R_CLIP), "census_groups": CENSUS_GROUPS,
                     "warm_groups": WARM_GROUPS,
                     "grant": {"total": GRANT_TOTAL, "near": GRANT_NEAR, "far": GRANT_FAR},
                     "partial_total": PARTIAL_TOTAL,
                     "parameterisation": "truth origin in stage cells and 10 (X - I), X = S^-1 [u_t, v_t]",
                     "alphabet": "identity class 0 plus k-medoids of the clipped training targets",
                     "labels": "nearest class in the clipped target space"},
        "alphabet": alphabet_meta,
        "fit": {"boards": fit_meta["boards"], "classes": fit_meta["classes"],
                "steps": fit_meta["steps"], "declared_steps": fit_meta["declared_steps"],
                "first_loss": fit_meta["first_loss"], "last_loss": fit_meta["last_loss"],
                "accuracy_before": fit_meta["accuracy_before"],
                "accuracy_after": fit_meta["accuracy_after"],
                "base_rate": fit_meta["base_rate"]},
        "staged": {"execution": "three bounded stages, cached population and exactly-resumable fit",
                   "alphabet_seconds": alphabet_meta["elapsed_seconds"],
                   "fit_seconds": fit_meta["elapsed_seconds"], "fit_steps": fit_meta["steps"],
                   "score_seconds": round(time.monotonic() - started, 3)},
        "control": {"reproduced": bool(reproduced), "stage": census["stage"]["exact_boards"],
                    "granted": census["granted"]["exact_boards"], "boards": len(census_rows),
                    "expected": {"stage": CONTROL_STAGE, "granted": CONTROL_GRANTED,
                                 "boards": CONTROL_BOARDS}},
        "census": census, "warm": warm, "split": split, "ceilings": ceilings,
        "selector": {"census_exact": total,
                     "census_top1_agreement": round(float(np.mean(agreement)), 6),
                     "fit_accuracy_before": fit_meta["accuracy_before"],
                     "fit_accuracy_after": fit_meta["accuracy_after"],
                     "base_rate": fit_meta["base_rate"]},
        "verdict": verdict,
        "decision": {"verdict": verdict, "total": total,
                     "gap_share": round((total - CONTROL_STAGE) / (CONTROL_GRANTED - CONTROL_STAGE), 6),
                     "far_share": round(split["far"]["selector"] / max(1, split["far"]["granted"]), 6),
                     "grant": {"total": GRANT_TOTAL, "near": GRANT_NEAR, "far": GRANT_FAR}},
        "unavailable_boards": unavailable,
        "boards": census_rows, "warm_boards": warm_rows,
        "elapsed_seconds": round(alphabet_meta["elapsed_seconds"] + fit_meta["elapsed_seconds"]
                                 + (time.monotonic() - started), 3),
        "status": "scored" if reproduced else "void",
    }
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(report, indent=2), encoding="utf-8")
    say(json.dumps({"verdict": verdict,
                    "census": {name: census[name]["exact_boards"] for name in arms},
                    "ceilings": {size: ceilings[size]["exact_boards"] for size in ceilings},
                    "selector": report["selector"], "split": split,
                    "decision": report["decision"], "control": report["control"],
                    "fit": report["fit"], "elapsed": report["elapsed_seconds"]}, indent=2))
    return report


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--stage", choices=("alphabet", "fit", "score", "all"), default="all")
    parser.add_argument("--cache", type=Path, default=ROOT / "runs" / "exp096" / "cache")
    parser.add_argument("--output", type=Path)
    parser.add_argument("--card-commit", required=True)
    parser.add_argument("--chunk-steps", type=int, default=None,
                        help="steps this job may take; the schedule resumes exactly from its state")
    parser.add_argument("--smoke", action="store_true",
                        help="a path check at tiny scale; writes no evidence")
    args = parser.parse_args(argv)
    require_bounded_job()

    global STEPS, CENSUS_GROUPS, WARM_GROUPS, ALPHABET_SIZES, K_SELECT
    if args.smoke:
        STEPS, CENSUS_GROUPS, WARM_GROUPS = SMOKE["steps"], SMOKE["census"], SMOKE["warm"]
        ALPHABET_SIZES, K_SELECT = SMOKE["sizes"], SMOKE["select"]
    args.cache.mkdir(parents=True, exist_ok=True)
    output = args.output or args.cache / "report.json"
    if args.stage in ("alphabet", "all"):
        stage_alphabet(args.cache, ALPHABET_SIZES, K_SELECT)
    if args.stage in ("fit", "all"):
        stage_fit(args.cache, STEPS, K_SELECT, args.chunk_steps or STEPS)
    if args.stage in ("score", "all"):
        check = self_check(K_SELECT)
        say(f"self check against EXP-094's scalar emitter: max difference {check['max_abs_difference']:.3e}")
        stage_score(args.cache, args.card_commit, output, ALPHABET_SIZES, K_SELECT)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
