"""EXP-094: EXP-093's instrument, run in three resumable bounded stages.

EXP-093's card declared EXP-092's cost (`3,357.9` s for the identical population and step count) plus
sixty percent of headroom, and its one run consumed the whole `5,400` s ceiling without writing a report
(V-315). The work itself is unchanged here - the same `512` training groups times three views, the same
`192 x 192` canvas, the same `~53k`-parameter regressor, the same `3,000` steps at batch `32`, the same
seed, optimiser, learning rate, weight decay and bounds, and the same pre-registered bars. What changes is
how the run is executed and observed: the population build checkpoints every `64` groups and resumes from
its checkpoint, the fit checkpoints its weights, and each stage writes its own elapsed clock, so a ceiling
that is too small localises itself instead of costing the whole run again.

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
CHECKPOINT_GROUPS = 64
CELLS = channel.CELLS
CACHE_FIELDS = ("images", "extras", "targets", "stage_fields", "truth_fields")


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


def say(message):
    print(message, flush=True)


def single_thread(torch):
    """One thread, set at most once per process: torch refuses a second interop setting."""
    torch.set_num_threads(1)
    try:
        torch.set_num_interop_threads(1)
    except RuntimeError:
        pass


def save_partial(path, state):
    payload = {name: np.stack(state[name]) if state[name] else np.zeros((0,)) for name in CACHE_FIELDS}
    payload["done"] = np.array(state["done"])
    payload["outside_clip"] = np.array(state["outside_clip"])
    payload["refusals_json"] = np.array(json.dumps(state["refusals"]))
    payload["rotations"] = np.array(state["rotations"], dtype=np.float64)
    np.savez(path, **payload)


def load_partial(path):
    with np.load(path, allow_pickle=False) as data:
        state = {"done": int(data["done"]), "outside_clip": int(data["outside_clip"]),
                 "refusals": json.loads(str(data["refusals_json"])),
                 "rotations": [float(value) for value in data["rotations"]]}
        for name in CACHE_FIELDS:
            state[name] = [value for value in data[name]]
    return state


def stage_population(cache):
    from m2_stream_v4 import sample_case_v4
    from tetris_vision.losses import targets_for
    from tetris_vision.preprocess import prepare_image

    started = time.monotonic()
    reading, label_parts = [], []
    for position, group in enumerate(list(read._split_groups("training"))[:READ_GROUPS]):
        for view in (0, 1, 2):
            case = sample_case_v4(group, view, "training", channel.SEED, space=read.SPACE)
            prepared = prepare_image(case.frame.image, max_side=read.MAX_SIDE)
            target = targets_for(case.frame.state, prepared)
            known = target["known"].reshape(-1).numpy().astype(bool)
            if int(known.sum()) != CELLS:
                continue
            pixels = raster(case.frame.image)
            reading.append(channel.rich_features(pixels, channel.granted_lattice(case.frame.state))[known])
            label_parts.append(target["occupied"].reshape(-1).numpy().astype(bool)[known])
        say(f"read {position + 1}/{READ_GROUPS} groups, {time.monotonic() - started:.1f} s")
    fit_rich, fit_labels = np.vstack(reading), np.concatenate(label_parts)
    np.savez(cache / "read.npz", fit_rich=fit_rich, fit_labels=fit_labels)
    say(f"read fit cached: {fit_rich.shape} at {time.monotonic() - started:.1f} s")

    partial = cache / "pop-partial.npz"
    resumed = partial.exists()
    if resumed:
        state = load_partial(partial)
        say(f"resuming population at group {state['done']} of {FIT_GROUPS}")
    else:
        state = {"done": 0, "outside_clip": 0, "rotations": [], "refusals": {}}
        for name in CACHE_FIELDS:
            state[name] = []
    start_done = state["done"]

    groups = list(read._split_groups("training"))[:FIT_GROUPS]
    rebuilt = time.monotonic()
    for index in range(state["done"], len(groups)):
        for view in (0, 1, 2):
            case = sample_case_v4(groups[index], view, "training", channel.SEED, space=read.SPACE)
            pixels = raster(case.frame.image)
            truth = channel.granted_lattice(case.frame.state)
            stage = stage_or_none(pixels)
            if stage is None:
                client = case.record.get("client")
                state["refusals"][client] = state["refusals"].get(client, 0) + 1
                continue
            value = frame_terms(stage, truth)
            if (np.abs(value[:2]).max() > A_CLIP
                    or np.abs(value[2:]).max() > R_CLIP[1]
                    or np.abs(value[2:]).min() < R_CLIP[0]):
                state["outside_clip"] += 1
            state["rotations"].append(rotation_degrees(stage, truth))
            state["images"].append(canvas(pixels))
            state["extras"].append(scalars(stage, pixels))
            state["targets"].append(value)
            state["stage_fields"].append(np.concatenate([stage.origin, stage.u, stage.v]))
            state["truth_fields"].append(np.concatenate([truth.origin, truth.u, truth.v]))
        state["done"] = index + 1
        if state["done"] % CHECKPOINT_GROUPS == 0 or state["done"] == len(groups):
            save_partial(partial, state)
            spent = time.monotonic() - rebuilt
            done_now = state["done"] - start_done
            say(f"population {state['done']}/{len(groups)} groups, boards {len(state['images'])}, "
                f"{spent:.1f} s, {spent / max(1, done_now):.2f} s/group this run")

    payload = {name: np.stack(state[name]) if state[name] else np.zeros((0,)) for name in CACHE_FIELDS}
    np.savez(cache / "population.npz", **payload)
    elapsed = time.monotonic() - started
    meta = {"stage": "population", "declared_groups": FIT_GROUPS, "groups": state["done"],
            "read_groups": READ_GROUPS, "boards": len(state["images"]),
            "stage_refusals": state["refusals"], "targets_outside_clip": state["outside_clip"],
            "rotation_deg_max": round(float(np.max(state["rotations"])), 6) if state["rotations"] else 0.0,
            "resumed": bool(resumed), "elapsed_seconds": round(elapsed, 3)}
    (cache / "population-meta.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    say(f"population stage done in {elapsed:.1f} s: {meta['boards']} boards, "
        f"{meta['targets_outside_clip']} targets outside the clip")
    return meta


def stage_fit(cache, chunk_steps):
    """Train the declared schedule in chunks, checkpointing the exact state between them.

    The state saved between chunks is the net, the optimiser, the batch generator's bit generator and
    the step counter, so a chunk boundary is invisible to the trajectory: the next chunk draws the same
    indices and takes the same steps as an uninterrupted run would have.
    """
    import torch
    single_thread(torch)

    started = time.monotonic()
    with np.load(cache / "population.npz") as data:
        images = data["images"]
        extras = data["extras"]
        targets = data["targets"]
        stage_fields = data["stage_fields"]
        truth_fields = data["truth_fields"]
    count = len(images)

    def tensor_images(batch):
        return torch.from_numpy(batch).unsqueeze(1).float().div_(255.0)

    def as_lattice(fields):
        return channel.Lattice(fields[0:2], fields[2:4], fields[4:6])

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

    state_path = cache / "fit-state.pt"
    if state_path.exists():
        state = torch.load(state_path, weights_only=False)
        net = build_net(torch)
        net.load_state_dict(state["net"])
        optimizer = torch.optim.Adam(net.parameters(), lr=LR, weight_decay=WEIGHT_DECAY)
        optimizer.load_state_dict(state["optimizer"])
        generator = np.random.default_rng()
        generator.bit_generator.state = state["rng"]
        step_done = int(state["step"])
        first_loss = state["first_loss"]
        last_loss = state["last_loss"]
        before_mean = state["displacement_before"]
        chunks = list(state["chunk_seconds"])
        say(f"resuming the fit at step {step_done} of {STEPS} after {len(chunks)} chunks")
    else:
        torch.manual_seed(channel.SEED)
        net = build_net(torch)
        optimizer = torch.optim.Adam(net.parameters(), lr=LR, weight_decay=WEIGHT_DECAY)
        generator = np.random.default_rng(channel.SEED)
        step_done = 0
        first_loss = last_loss = None
        chunks = []
        before = displacement_of(net, np.arange(count))
        before_mean = float(np.mean(before))
        say(f"before displacement {before_mean:.6f} at {time.monotonic() - started:.1f} s")

    target_step = min(step_done + chunk_steps, STEPS)
    net.train()
    fitted = time.monotonic()
    while step_done < target_step:
        index = generator.integers(0, count, BATCH)
        value = torch.nn.functional.smooth_l1_loss(
            net(tensor_images(images[index]), torch.from_numpy(extras[index]).float()),
            torch.from_numpy(targets[index]).float(), beta=1.0)
        optimizer.zero_grad()
        value.backward()
        optimizer.step()
        step_done += 1
        if step_done == 1:
            first_loss = float(value.item())
        last_loss = float(value.item())
        if step_done % 250 == 0 or step_done == STEPS:
            spent = time.monotonic() - fitted
            say(f"step {step_done}/{STEPS}, loss {last_loss:.6f}, {spent:.1f} s this chunk, "
                f"{spent / max(1, step_done - (target_step - chunk_steps)):.3f} s/step")

    chunks.append(round(time.monotonic() - fitted, 3))
    torch.save({"net": net.state_dict(), "optimizer": optimizer.state_dict(),
                "rng": generator.bit_generator.state, "step": step_done,
                "first_loss": first_loss, "last_loss": last_loss,
                "displacement_before": before_mean, "chunk_seconds": chunks}, state_path)
    elapsed = sum(chunks)
    complete = step_done == STEPS
    if complete:
        net.eval()
        after = displacement_of(net, np.arange(count))
        torch.save(net.state_dict(), cache / "weights.pt")
        after_mean = round(float(np.mean(after)), 6)
    else:
        after_mean = None
    meta = {"stage": "fit", "boards": count, "steps": step_done, "declared_steps": STEPS,
            "batch": BATCH, "complete": bool(complete),
            "first_loss": round(first_loss, 6), "last_loss": round(last_loss, 6),
            "displacement_before": round(before_mean, 6),
            "displacement_after": after_mean,
            "chunks": chunks, "elapsed_seconds": round(elapsed, 3)}
    (cache / "fit-meta.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    say(f"fit chunk done: step {step_done}/{STEPS}, {chunks[-1]:.1f} s this chunk, "
        f"{elapsed:.1f} s total" + (f", {before_mean:.6f} -> {after_mean}" if complete else ""))
    return meta


def stage_score(cache, card_commit, output):
    import torch
    single_thread(torch)

    from m2_stream_v4 import sample_case_v4
    from tetris_vision.losses import targets_for
    from tetris_vision.preprocess import prepare_image

    started = time.monotonic()
    with np.load(cache / "read.npz") as data:
        model = channel.fit_mlp(data["fit_rich"], data["fit_labels"])
    population_meta = json.loads((cache / "population-meta.json").read_text(encoding="utf-8"))
    fit_meta = json.loads((cache / "fit-meta.json").read_text(encoding="utf-8"))
    net = build_net(torch)
    net.load_state_dict(torch.load(cache / "weights.pt"))
    net.eval()

    def tensor_images(batch):
        return torch.from_numpy(batch).unsqueeze(1).float().div_(255.0)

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
            case = sample_case_v4(group, view, "development", channel.SEED, space=read.SPACE)
            prepared = prepare_image(case.frame.image, max_side=read.MAX_SIDE)
            target = targets_for(case.frame.state, prepared)
            known = target["known"].reshape(-1).numpy().astype(bool)
            if int(known.sum()) == CELLS:
                census_cases.append((case, target))
    say(f"census population {len(census_cases)} boards at {time.monotonic() - started:.1f} s")
    census_rows, census_arms = evaluate(census_cases)
    say(f"census scored at {time.monotonic() - started:.1f} s")

    warm_cases = []
    for group in list(read._split_groups("training"))[-WARM_GROUPS:]:
        for view in (0, 1, 2):
            case = sample_case_v4(group, view, "training", channel.SEED, space=read.SPACE)
            prepared = prepare_image(case.frame.image, max_side=read.MAX_SIDE)
            target = targets_for(case.frame.state, prepared)
            known = target["known"].reshape(-1).numpy().astype(bool)
            if int(known.sum()) == CELLS:
                warm_cases.append((case, target))
    warm_rows, warm_arms = evaluate(warm_cases)
    say(f"training-mix slice scored at {time.monotonic() - started:.1f} s")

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
        "instrument": "exp094-frame-regression", "card": "EXP-094",
        "replaces": {"card": "EXP-093", "card_commit": "9da095e",
                     "card_script_commit": "87b9fde",
                     "receipt": "runs/exp093-job-r1.json", "defect": "V-315",
                     "result": "wall_timeout at 5400 s, no report written"},
        "card_commit": card_commit, "seed": channel.SEED, "space": read.SPACE,
        "declared": {"read_groups": READ_GROUPS, "fit_groups": FIT_GROUPS, "warm_groups": WARM_GROUPS,
                     "census_groups": CENSUS_GROUPS, "image": IMAGE, "steps": STEPS, "batch": BATCH,
                     "lr": LR, "weight_decay": WEIGHT_DECAY, "near_cells": NEAR_CELLS,
                     "a_clip": A_CLIP, "r_clip": list(R_CLIP),
                     "grant": {"total": GRANT_TOTAL, "near": GRANT_NEAR, "far": GRANT_FAR},
                     "partial_total": PARTIAL_TOTAL,
                     "parameterisation": "truth origin in stage cells and 10 (X - I), X = S^-1 [u_t, v_t]"},
        "fit": {"boards": int(population_meta["boards"]),
                "declared_boards": FIT_GROUPS * 3,
                "stage_refusals": population_meta["stage_refusals"],
                "targets_outside_clip": int(population_meta["targets_outside_clip"]),
                "rotation_deg_max": population_meta["rotation_deg_max"],
                "first_loss": fit_meta["first_loss"], "last_loss": fit_meta["last_loss"],
                "displacement_before": fit_meta["displacement_before"],
                "displacement_after": fit_meta["displacement_after"]},
        "staged": {"execution": "three resumable bounded stages, checkpointed population",
                   "population_seconds": population_meta["elapsed_seconds"],
                   "population_groups": population_meta["groups"],
                   "population_resumed": population_meta["resumed"],
                   "fit_seconds": fit_meta["elapsed_seconds"],
                   "fit_steps": fit_meta["steps"],
                   "score_seconds": round(time.monotonic() - started, 3)},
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
        "elapsed_seconds": round(
            population_meta["elapsed_seconds"] + fit_meta["elapsed_seconds"]
            + (time.monotonic() - started), 3),
        "status": "scored" if reproduced else "void",
    }
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(report, indent=2), encoding="utf-8")
    say(json.dumps({"verdict": verdict,
                    "census": {name: census[name]["exact_boards"] for name in census},
                    "error": {name: census[name]["error"] for name in census},
                    "mean_displacement": {name: census[name]["mean_displacement"]
                                          for name in census},
                    "split": split, "fit": report["fit"], "rotation": report["rotation"],
                    "decision": report["decision"], "control": report["control"],
                    "warm": {name: warm[name]["exact_boards"] for name in warm},
                    "staged": report["staged"], "elapsed": report["elapsed_seconds"]}, indent=2))
    return report


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--stage", choices=("population", "fit", "score", "all"), default="all")
    parser.add_argument("--cache", type=Path, default=ROOT / "runs" / "exp094" / "cache")
    parser.add_argument("--output", type=Path)
    parser.add_argument("--card-commit", required=True)
    parser.add_argument("--chunk-steps", type=int, default=None,
                        help="steps this job may take; the schedule resumes exactly from its state")
    parser.add_argument("--smoke", action="store_true",
                        help="tiny pre-run path check; its report is not evidence")
    args = parser.parse_args(argv)
    require_bounded_job()

    output = args.output or ROOT / "runs" / "exp094" / "report-r1.json"
    if args.smoke:
        global READ_GROUPS, FIT_GROUPS, WARM_GROUPS, CENSUS_GROUPS, STEPS, BATCH, MIN_FIT_BOARDS
        global CHECKPOINT_GROUPS
        READ_GROUPS, FIT_GROUPS, WARM_GROUPS, CENSUS_GROUPS, STEPS, BATCH = 2, 3, 1, 2, 4, 8
        MIN_FIT_BOARDS, CHECKPOINT_GROUPS = 1, 2
        if args.cache == ROOT / "runs" / "exp094" / "cache":
            args.cache = ROOT / "runs" / "exp094" / "smoke-cache"

    args.cache.mkdir(parents=True, exist_ok=True)
    started = time.monotonic()
    if args.stage in ("population", "all"):
        stage_population(args.cache)
    if args.stage in ("fit", "all"):
        fit_meta = stage_fit(args.cache, args.chunk_steps or STEPS)
        if not fit_meta.get("complete"):
            say(json.dumps({"fit": "chunk-incomplete", "steps": fit_meta["steps"],
                            "declared_steps": fit_meta["declared_steps"]}, indent=2))
            return 0
    if args.stage in ("score", "all"):
        minimum = MIN_FIT_BOARDS
        population_meta = json.loads((args.cache / "population-meta.json").read_text(encoding="utf-8"))
        if int(population_meta["boards"]) < minimum:
            report = {"instrument": "exp094-frame-regression", "card": "EXP-094",
                      "card_commit": args.card_commit,
                      "fit": {"declared_boards": FIT_GROUPS * 3,
                              "boards_with_prior": int(population_meta["boards"]),
                              "stage_refusals": population_meta["stage_refusals"],
                              "floor": minimum},
                      "decision": {"verdict": "population-short"}, "status": "void",
                      "elapsed_seconds": round(time.monotonic() - started, 3)}
            output.parent.mkdir(parents=True, exist_ok=True)
            output.write_text(json.dumps(report, indent=2), encoding="utf-8")
            say(json.dumps({"verdict": "population-short",
                            "boards": int(population_meta["boards"]),
                            "refusals": population_meta["stage_refusals"]}, indent=2))
            return 0
        stage_score(args.cache, args.card_commit, output)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
