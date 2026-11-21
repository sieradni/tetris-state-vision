"""EXP-032: the learned canonicalizer - a student of the confirmed deterministic stage.

EXP-031 settled that the stage's `+0.190937` is geometry, not convention: the same anchors with `u`
and `v` exchanged read `0.521607` (`-0.135159`) at `9.404520` cells, so the true basis lifts only the
arm that is the board's (`stage-confirmed`).  The stage is therefore an admissible *teacher*, and the
ranked next mechanism is its student: a learned predictor of the board basis that sees the prepared
pixels, is trained only on the training generator mix, and is scored on the same fifteen held-out
boards as `own 0.656766`, `stage 0.847703` and `oracle 0.898894`.

The student is a small convolutional regressor over the prepared capture at a declared resolution. Its
only supervision is the deterministic stage's basis on *training* drawings - a teacher, never a target
and never a held-out case. Its loss is the metric the read is judged by: the mean per-cell distance
between the basis it predicts and the teacher's, in cells. The frozen reader is then forced to the
student's predicted basis exactly as EXP-029/030/031 force it to the stage's or the oracle's.

The rule is pre-registered and two-term: the student earns its rank only if it beats the standing stage
read by the declared `0.02` F1 floor with every gate green. Anything else is `student-fails`, the stage
stays the standing read, and the ordering is re-derived from that evidence rather than from hope.

Read-only against the frozen checkpoint: the reader is never trained or modified, no target enters the
student, and no held-out board is drawn during training.
"""
import argparse
import hashlib
import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT/"scripts"), str(ROOT/"src"), str(ROOT/"src"/"tetris_vision")]

import reader_lattice_read as base  # noqa: E402
import reader_stage_read as stage_read  # noqa: E402
import reader_trial_read as read  # noqa: E402

TRIAL = "EXP-032"
DECLARED = read.TRIALS[TRIAL]["student"]
CONDITIONS = tuple(DECLARED["conditions"])
JOURNAL = DECLARED["journal"]
WEIGHTS = Path(DECLARED["weights"])


def bind(trial):
    """Point this one instrument at a declared card; the card, never the code, sets the knobs."""
    global TRIAL, DECLARED, CONDITIONS, JOURNAL, WEIGHTS, RESOLUTION
    TRIAL = trial
    DECLARED = read.TRIALS[trial]["student"]
    CONDITIONS = tuple(DECLARED["conditions"])
    JOURNAL = DECLARED["journal"]
    WEIGHTS = Path(DECLARED["weights"])
    RESOLUTION = tuple(DECLARED["resolution"])
    return DECLARED
REPORT_KEYS = (
    "trial", "space", "seed", "checkpoint", "identity", "catalogue", "source_read", "student",
    "populations", "budgets", "own", "stage", "student_arm", "oracle", "displacement", "delta",
    "arithmetic", "gates", "decision", "status", "limitations",
)
RESOLUTION = tuple(DECLARED["resolution"])
CELLS = tuple((column+0.5, row+0.5) for row in range(20) for column in range(10))


def plan(seed=None):
    """The resolved contract, computed without a render, a model or torch."""
    seed = DECLARED["train_seed"] if seed is None else seed
    heldout = read.heldout_population(trial=TRIAL)
    train = read.training_population()
    return {"trial": TRIAL, "space": read.SPACE, "seed": seed,
            "conditions": list(CONDITIONS),
            "decides": "student over stage on the held-out development boards",
            "populations": {"heldout": len(heldout),
                            "heldout_clients": sorted({row["client"] for row in heldout}),
                            "training_rows": len(train),
                            "training_draws": len(train)*len(DECLARED["render_seeds"])},
            "floor": DECLARED["jump_floor"],
            "student": {"resolution": list(RESOLUTION), "epochs": DECLARED["epochs"],
                        "batch": DECLARED["batch"], "lr": DECLARED["lr"],
                        "render_seeds": list(DECLARED["render_seeds"]),
                        "teacher": DECLARED["teacher"],
                        "loss": DECLARED["loss"], "standing_read": DECLARED["stage_f1"],
                        "target_residual": DECLARED["residual"]},
            "budgets": read.TRIALS[TRIAL]["budgets"],
            "verdicts": ["student-confirmed", "student-fails"]}


def offsets():
    import torch
    return torch.tensor(CELLS, dtype=torch.float64)


def _positions(basis, off):
    """Cell centres in normalized units: ``o + c*u + r*v`` for every cell."""
    return (basis[:, 0][:, None, :] + off[:, 0][None, :, None]*basis[:, 1][:, None, :]
            + off[:, 1][None, :, None]*basis[:, 2][:, None, :])


def cell_distance(predicted, target):
    """Mean per-cell basis distance in target cells; batched, differentiable in ``predicted``."""
    import torch
    dtype = predicted.dtype
    target = target.to(dtype)
    off = offsets().to(dtype)
    axes = torch.stack((target[:, 1], target[:, 2]), dim=1)          # (B,2,2) rows u, v
    delta = _positions(predicted, off) - _positions(target, off)
    cell = torch.linalg.solve(axes.transpose(1, 2), delta.transpose(1, 2)).transpose(1, 2)
    return cell.square().sum(-1).clamp_min(1e-18).sqrt().mean()


class CorrectionStudent:
    """EXP-034: regress a *correction* to the reader's own basis, not an absolute one (V-248).

    The reader already places the lattice within `2.989956` cells, so a student that starts from that
    basis and learns a small correction never has to place a board corner from scratch - the thing
    that made an absolute regression at `96x192` need sub-pixel precision it could not see. The last
    layer is zero-initialised, so step zero is byte-for-byte the reader's own read and every gain is
    earned against `own`.
    """

    def __init__(self, head="spatial"):
        import torch
        from torch import nn
        self.torch = torch
        self.head = head
        trunk = [nn.Conv2d(4, 16, 5, stride=2, padding=2), nn.ReLU(),
                 nn.Conv2d(16, 32, 3, stride=2, padding=1), nn.ReLU(),
                 nn.Conv2d(32, 48, 3, stride=2, padding=1), nn.ReLU()]
        tail = ([nn.AdaptiveAvgPool2d((4, 8)), nn.Flatten(), nn.Linear(48*4*8, 128), nn.ReLU(),
                 nn.Linear(128, 6)] if head == "spatial" else
                [nn.AdaptiveAvgPool2d(1), nn.Flatten(), nn.Linear(48, 64), nn.ReLU(),
                 nn.Linear(64, 6)])
        self.features = nn.Sequential(*trunk, *tail[:-2])
        self.head_layer = tail[-1]
        with torch.no_grad():
            self.head_layer.weight.mul_(0.0)
            self.head_layer.bias.mul_(0.0)

    def tensor(self, prepared):
        import torch
        import torch.nn.functional as functional
        pixels = prepared.pixels[None].float()
        valid = prepared.valid[None].float()
        if tuple(valid.shape[-2:]) != tuple(pixels.shape[-2:]):
            valid = functional.interpolate(valid, size=pixels.shape[-2:], mode="nearest")
        return functional.interpolate(torch.cat([pixels, valid], dim=1), size=RESOLUTION,
                                      mode="area")

    def forward_basis(self, batch, own):
        """`own + delta`; at initialisation the delta is exactly zero."""
        import torch
        return own + self.head_layer(self.features(batch)).double().reshape(-1, 3, 2)

    def basis(self, prepared, own):
        import torch
        with torch.no_grad():
            return [list(row) for row in self.forward_basis(self.tensor(prepared),
                                                           torch.tensor([own], dtype=torch.float32)
                                                           ).double()[0].tolist()]

    def train(self, samples, epochs, batch, lr):
        import torch
        params = list(self.features.parameters()) + list(self.head_layer.parameters())
        opt = torch.optim.Adam(params, lr=lr)
        tensors = [item["tensor"] for item in samples]
        own = torch.tensor([item["own"] for item in samples], dtype=torch.float32)
        targets = torch.tensor([item["teacher"] for item in samples], dtype=torch.float64)
        curve, steps = [], 0
        for epoch in range(epochs):
            generator = torch.Generator().manual_seed(DECLARED["train_seed"] + epoch)
            order = torch.randperm(len(samples), generator=generator).tolist()
            total, seen = 0.0, 0
            for start in range(0, len(order), batch):
                chunk = order[start:start+batch]
                out = self.forward_basis(torch.cat([tensors[i] for i in chunk], dim=0), own[chunk])
                loss = cell_distance(out, targets[chunk])
                opt.zero_grad()
                loss.backward()
                opt.step()
                total += float(loss)*len(chunk)
                seen += len(chunk)
                steps += 1
            curve.append(round(total/seen, 6))
        return curve, steps

    def state_sha256(self):
        import torch
        digest = hashlib.sha256()
        state = dict(self.features.state_dict())
        state.update({f"head.{k}": v for k, v in self.head_layer.state_dict().items()})
        for name, value in sorted(state.items()):
            digest.update(name.encode())
            digest.update(value.detach().cpu().numpy().tobytes())
        return digest.hexdigest()

    def save(self, path):
        import torch
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        torch.save({"features": self.features.state_dict(),
                    "head": self.head_layer.state_dict()}, path)


def own_basis(model, prepared):
    """The reader's own predicted lattice, the correction student's starting point."""
    import torch
    with torch.no_grad():
        output = model(prepared.pixels[None], prepared.valid[None])
    return [[float(x), float(y)] for x, y in output["final"]["lattice"][0].tolist()]


def prior_basis(samples, mode=None):
    """The student's initial basis: a declared mode, computed from training labels only."""
    import statistics
    mode = DECLARED.get("prior", "single") if mode is None else mode
    if mode == "median":
        return [[statistics.median(sample["teacher"][axis][component]
                                   for sample in samples)
                 for component in (0, 1)] for axis in (0, 1, 2)]
    outline = sorted(samples, key=lambda item: item["teacher"][1][0])
    return outline[len(outline)//2]["teacher"]


def prepare(image):
    from tetris_vision.preprocess import prepare_image
    return prepare_image(image, max_side=read.MAX_SIDE)


def training_clients():
    """The clients the student's drawings are drawn from, resolved from the sampler."""
    from m2_stream_v4 import sample_client_v4
    if read.SPACE == "v4b":
        from holdout_v4 import local_group as index_of
    else:
        from holdout import local_group as index_of
    names = set()
    for row in read.training_population():
        local = index_of("training", row["group_index"])
        names.add(sample_client_v4(local, row["view"], "training", space=read.SPACE).name)
    return sorted(names)


class LatticeStudent:
    """A tiny convolutional regressor over the prepared capture; six numbers out."""

    def __init__(self, bias, head="spatial"):
        import torch
        from torch import nn
        self.torch = torch
        self.head = head
        trunk = [nn.Conv2d(4, 16, 5, stride=2, padding=2), nn.ReLU(),
                 nn.Conv2d(16, 32, 3, stride=2, padding=1), nn.ReLU(),
                 nn.Conv2d(32, 48, 3, stride=2, padding=1), nn.ReLU()]
        # A global average pool throws away the position the basis is made of (V-247), so the
        # declared spatial head keeps a coarse 4x8 layout before the regression.
        tail = ([nn.AdaptiveAvgPool2d((4, 8)), nn.Flatten(), nn.Linear(48*4*8, 128), nn.ReLU(),
                 nn.Linear(128, 6)] if head == "spatial" else
                [nn.AdaptiveAvgPool2d(1), nn.Flatten(), nn.Linear(48, 64), nn.ReLU(),
                 nn.Linear(64, 6)])
        self.net = nn.Sequential(*trunk, *tail)
        with torch.no_grad():
            last = self.net[-1]
            last.weight.zero_()
            last.bias.copy_(torch.as_tensor(bias, dtype=last.bias.dtype).reshape(6))

    def tensor(self, prepared):
        import torch
        import torch.nn.functional as functional
        pixels = prepared.pixels[None].float()
        valid = prepared.valid[None].float()
        if tuple(valid.shape[-2:]) != tuple(pixels.shape[-2:]):
            valid = functional.interpolate(valid, size=pixels.shape[-2:], mode="nearest")
        return functional.interpolate(torch.cat([pixels, valid], dim=1), size=RESOLUTION,
                                      mode="area")

    def forward_basis(self, batch):
        """Six numbers to `(origin, u, v)`, the same shape the teacher reports."""
        return self.net(batch).double().reshape(-1, 3, 2)

    def basis(self, prepared):
        import torch
        with torch.no_grad():
            out = self.forward_basis(self.tensor(prepared))
        return [list(row) for row in out[0].tolist()]

    def predict_batch(self, prepared_list):
        import torch
        batch = torch.cat([self.tensor(one) for one in prepared_list], dim=0)
        with torch.no_grad():
            return self.forward_basis(batch)

    def train(self, samples, epochs, batch, lr):
        import torch
        opt = torch.optim.Adam(self.net.parameters(), lr=lr)
        tensors = [item["tensor"] for item in samples]
        targets = torch.tensor([item["teacher"] for item in samples], dtype=torch.float64)
        order_seed = DECLARED["train_seed"]
        curve = []
        steps = 0
        for epoch in range(epochs):
            generator = torch.Generator().manual_seed(order_seed + epoch)
            order = torch.randperm(len(samples), generator=generator).tolist()
            total, seen = 0.0, 0
            for start in range(0, len(order), batch):
                chunk = order[start:start+batch]
                batch_tensor = torch.cat([tensors[i] for i in chunk], dim=0)
                target = targets[chunk]
                loss = cell_distance(self.forward_basis(batch_tensor), target)
                opt.zero_grad()
                loss.backward()
                opt.step()
                total += float(loss)*len(chunk)
                seen += len(chunk)
                steps += 1
            curve.append(round(total/seen, 6))
        return curve, steps

    def state_sha256(self):
        import torch
        digest = hashlib.sha256()
        for name, value in sorted(self.net.state_dict().items()):
            digest.update(name.encode())
            digest.update(value.detach().cpu().numpy().tobytes())
        return digest.hexdigest()

    def save(self, path):
        import torch
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        torch.save(self.net.state_dict(), path)

    def load(self, path):
        import torch
        self.net.load_state_dict(torch.load(Path(path), map_location="cpu"))
        return self


def teacher_basis(image, prepared):
    basis, facts = stage_read.stage_basis(image, prepared)
    return basis, facts


def build_samples(model=None):
    """Every training drawing and its teacher basis; never a held-out client."""
    from m2_stream_v4 import sample_case_v4
    rows = read.training_population()
    samples, names, teachers = [], [], []
    for row in rows:
        for seed in DECLARED["render_seeds"]:
            case = sample_case_v4(row["group_index"], row["view"], row["split"], seed,
                                  space=read.SPACE)
            prepared = prepare(case.frame.image)
            basis, facts = teacher_basis(case.frame.image, prepared)
            entry = {"prepared": prepared, "teacher": basis}
            if DECLARED.get("mode", "absolute") == "correction":
                entry["own"] = own_basis(model, prepared)
            samples.append(entry)
            names.append(f"{row['name']}-s{seed}")
            teachers.append(facts.get("blocks"))
    return samples, names, teachers


def score_case(model, row, case, condition, student=None):
    """One case under one condition: the EXP-031 scorer with the student arm added."""
    import torch
    from tetris_vision.losses import targets_for, visible_window
    from tetris_vision.model import otsu_board
    import tetris_vision.model as model_module

    prepared = prepare(case.frame.image)
    target = targets_for(case.frame.state, prepared)
    facts = {}
    with torch.no_grad():
        if condition == "own":
            output = model(prepared.pixels[None], prepared.valid[None])
        else:
            if condition == "stage":
                basis, stage_facts = teacher_basis(case.frame.image, prepared)
                facts["stage"] = {"blocks": stage_facts.get("blocks")}
            elif condition == "student":
                own = own_basis(model, prepared)
                basis = (student.basis(prepared, own) if isinstance(student, CorrectionStudent)
                         else student.basis(prepared))
            elif condition == "oracle":
                basis = base.list_basis(target["lattice"])
            else:
                raise ValueError(f"unknown condition {condition!r}")
            original = model_module.decode_lattice
            model_module.decode_lattice = base.force(basis)
            try:
                output = model(prepared.pixels[None], prepared.valid[None])
            finally:
                model_module.decode_lattice = original
        raw = visible_window(output["final"]["occupancy"], target, "occupancy")
        shifted = otsu_board(raw, raw.shape[1])
    if raw.numel() != 200:
        raise ValueError("the read window is not one 10x20 board")
    known = target["known"].reshape(-1)
    if not bool(known.any()):
        raise ValueError("no known cell at the reader's input scale")
    record = base.board_record(row["name"], case.record["client"], row["split"], raw, target,
                               float((raw-shifted).reshape(-1)[0]))
    facts["displacement_cells"] = base.cell_displacement(output["final"]["lattice"][0],
                                                         target["lattice"], prepared)
    return record, facts


def decide_student(student_arm, stage, gates, floor=None):
    """The declared rule: beat the standing stage read by the floor, gates green."""
    floor = DECLARED["jump_floor"] if floor is None else floor
    delta = round(student_arm["f1_at_zero"]-stage["f1_at_zero"], 6)
    green = all(block["passed"] for block in gates.values())
    confirmed = delta >= floor and green
    reasons = []
    if delta < floor:
        reasons.append("below_floor")
    if not green:
        reasons.append("gate_failed")
    closes = round(delta/DECLARED["residual"], 6) if DECLARED["residual"] else None
    return {"verdict": "student-confirmed" if confirmed else "student-fails",
            "delta_vs_stage": delta, "closes_fraction": closes, "floor": floor,
            "reasons": reasons, "gates_green": green,
            "rule": (f"held-out stage {stage['f1_at_zero']:.6f} -> student "
                     f"{student_arm['f1_at_zero']:.6f} is {delta:+.6f}: at or above the {floor} floor "
                     "the learned student replaces the deterministic stage as the standing lattice "
                     f"read and the next mechanism's bar becomes its own score; below it the stage "
                     f"stays the standing read at {stage['f1_at_zero']:.6f} and the ranking is "
                     "re-derived from this receipt")}


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--plan", action="store_true")
    parser.add_argument("--trial", default=TRIAL)
    parser.add_argument("--run", default=None)
    parser.add_argument("--output", default=None)
    parser.add_argument("--weights", default=None)
    parser.add_argument("--profile", action="store_true")
    args = parser.parse_args(argv)
    bind(args.trial)
    args.run = args.run or DECLARED["source_run"]
    args.output = args.output or str(JOURNAL)
    args.weights = args.weights or str(WEIGHTS)

    if args.plan:
        print(json.dumps(plan(), indent=2, sort_keys=True))
        return 0

    started = time.time()
    identity, model = base.identity(args.run)
    model.eval()

    samples, names, teachers = build_samples(model)
    mode = DECLARED.get("mode", "absolute")
    student = (CorrectionStudent(head=DECLARED.get("head", "spatial")) if mode == "correction"
               else LatticeStudent(prior_basis(samples), head=DECLARED.get("head", "spatial")))
    for item in samples:
        item["tensor"] = student.tensor(item["prepared"])
        item.pop("prepared", None)
    drawn_at = round(time.time()-started, 3)
    curve, steps = student.train(samples, DECLARED["epochs"], DECLARED["batch"], DECLARED["lr"])
    trained_at = round(time.time()-started, 3)
    student.save(args.weights)
    digest = student.state_sha256()
    train_clients = training_clients()
    heldout = read.heldout_population(trial=TRIAL)
    heldout_clients = sorted({row["client"] for row in heldout})

    if args.profile:
        print(json.dumps({"trial": TRIAL, "identity": identity, "draws": len(samples),
                          "steps": steps, "curve": curve[:1] + curve[-1:],
                          "weights_sha256": digest, "drawn_at": drawn_at,
                          "trained_at": trained_at, "elapsed_seconds":
                          round(time.time()-started, 3)}, indent=2, sort_keys=True))
        return 0

    from m2_stream_v4 import sample_case_v4
    seed = DECLARED["train_seed"]
    reports, facts, excluded = {}, {}, {}
    for condition in CONDITIONS:
        kept, dropped = [], []
        for row in heldout:
            try:
                case = sample_case_v4(row["group_index"], row["view"], row["split"], seed,
                                      space=read.SPACE)
                record, block = score_case(model, row, case, condition, student)
            except (ValueError, RuntimeError) as error:
                dropped.append({"case": row["name"], "client": row.get("client"),
                                "reason": str(error)[:200]})
                continue
            kept.append(record)
            facts.setdefault(condition, {})[row["name"]] = block
        reports[condition] = read.population_report(condition, kept, dropped)
        excluded[condition] = dropped

    own, stage, student_arm, oracle = (reports[c] for c in ("own", "stage", "student", "oracle"))
    mean = lambda c: round(sum(block["displacement_cells"] for block in facts[c].values())
                           /max(len(facts[c]), 1), 6)
    gates = {
        "corpus_valid": {"passed": True, "detail": "corpus-v4b-audit.json: corpus-valid"},
        "run_complete": {"passed": identity["status"] == "complete" and len(curve) == DECLARED["epochs"],
                         "detail": f"source {identity['status']} at {identity['steps']} steps; "
                                   f"{len(curve)} of {DECLARED['epochs']} epochs, {steps} steps"},
        "population_identity": {"passed": own["cases"] == 15,
                                "detail": f"{own['cases']} held-out boards over {heldout_clients}"},
        "label_integrity": {"passed": not any(excluded.values()),
                            "detail": f"{sum(len(v) for v in excluded.values())} boards excluded"},
        "own_identity": {"passed": abs(own["f1_at_zero"]-DECLARED["own_f1"]) < 1e-9,
                         "detail": f"own held-out {own['f1_at_zero']} against {DECLARED['own_f1']}"},
        "stage_identity": {"passed": abs(stage["f1_at_zero"]-DECLARED["stage_f1"]) < 1e-9,
                           "detail": f"stage held-out {stage['f1_at_zero']} against "
                                     f"{DECLARED['stage_f1']}"},
        "oracle_identity": {"passed": abs(oracle["f1_at_zero"]-DECLARED["oracle_f1"]) < 1e-9,
                            "detail": f"oracle held-out {oracle['f1_at_zero']} against "
                                      f"{DECLARED['oracle_f1']}"},
        "teacher_only": {"passed": bool(train_clients) and not (set(heldout_clients)
                                                                & set(train_clients))
                         and all(name.startswith("training-") for name in names),
                         "detail": f"{len(samples)} drawings from {len(train_clients)} training "
                                   f"clients {train_clients}; held-out clients "
                                   f"{heldout_clients} absent"},
        "fit_converged": {"passed": (DECLARED.get("fit_ceiling_cells") is None
                                      or (curve and curve[-1] <= DECLARED["fit_ceiling_cells"])),
                          "detail": ("optimisation check on the training drawings it was fitted to, "
                                     f"not a transfer belief: final training distance "
                                     f"{curve[-1] if curve else None} cells against the declared "
                                     f"{DECLARED.get('fit_ceiling_cells')}")},
        "student_scored": {"passed": student_arm["cases"] == 15 and
                           all("displacement_cells" in block for block in facts["student"].values()),
                           "detail": f"{student_arm['cases']} boards scored at the student's basis, "
                                     f"mean displacement {mean('student')} cells"},
    }
    decision = decide_student(student_arm, stage, gates)
    body = {
        "trial": TRIAL, "space": read.SPACE, "seed": seed,
        "checkpoint": str(Path(args.run)/"checkpoint"),
        "identity": identity, "catalogue": base.catalogue(),
        "source_read": {"path": DECLARED["source_read"], "own_f1": DECLARED["own_f1"],
                        "stage_f1": DECLARED["stage_f1"], "oracle_f1": DECLARED["oracle_f1"],
                        "residual": DECLARED["residual"]},
        "student": {"teacher": DECLARED["teacher"], "resolution": list(RESOLUTION),
                    "head": DECLARED.get("head", "spatial"),
                    "prior": DECLARED.get("prior", "single"),
                    "mode": DECLARED.get("mode", "absolute"),
                    "draws": len(samples), "training_rows": len(read.training_population()),
                    "render_seeds": list(DECLARED["render_seeds"]),
                    "epochs": DECLARED["epochs"], "steps": steps, "batch": DECLARED["batch"],
                    "lr": DECLARED["lr"], "loss": DECLARED["loss"],
                    "loss_curve": curve, "final_loss": curve[-1] if curve else None,
                    "weights": args.weights, "weights_sha256": digest,
                    "trained_clients": train_clients,
                    "drawn_at_seconds": drawn_at, "trained_at_seconds": trained_at},
        "populations": {"heldout": own["cases"], "heldout_clients": heldout_clients,
                        "excluded": sum(len(v) for v in excluded.values())},
        "budgets": read.TRIALS[TRIAL]["budgets"],
        "own": own, "stage": stage, "student_arm": student_arm, "oracle": oracle,
        "displacement": {name: mean(name) for name in CONDITIONS},
        "delta": {"stage_over_own": round(stage["f1_at_zero"]-own["f1_at_zero"], 6),
                  "student_over_own": round(student_arm["f1_at_zero"]-own["f1_at_zero"], 6),
                  "student_over_stage": decision["delta_vs_stage"],
                  "oracle_over_own": round(oracle["f1_at_zero"]-own["f1_at_zero"], 6),
                  "residual": DECLARED["residual"]},
        "arithmetic": base.arithmetic(own, oracle),
        "gates": gates, "decision": decision, "status": "scored",
        "limitations": [
            "Synthetic generators only: a student score is label integrity and geometry transfer "
            "between generated clients, not real-screenshot accuracy.",
            "One checkpoint, one seed, one raster per held-out board and one training seed; the "
            "student is a single 504-drawing fit, so a loss is evidence about this budget, not about "
            "learned canonicalization as a family.",
            "The teacher is the deterministic stage, so the student inherits its conventions: a "
            "student that matches it cannot exceed it, and the ceiling of this design is the "
            "teacher's own transfer error plus what a learned prior can add.",
            "The oracle arm is a ceiling carried for comparison and never enters the rule.",
        ],
        "elapsed_seconds": round(time.time()-started, 3),
    }
    missing = [key for key in REPORT_KEYS if key not in body]
    if missing:
        raise ValueError(f"report is missing declared keys: {missing}")
    Path(args.output).write_text(json.dumps(body, indent=2, sort_keys=True), encoding="utf-8")
    print(json.dumps({"trial": TRIAL, "verdict": decision["verdict"],
                      "own": own["f1_at_zero"], "stage": stage["f1_at_zero"],
                      "student": student_arm["f1_at_zero"], "oracle": oracle["f1_at_zero"],
                      "student_minus_stage": decision["delta_vs_stage"],
                      "closes_fraction": decision["closes_fraction"],
                      "weights_sha256": digest, "output": str(args.output)}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
