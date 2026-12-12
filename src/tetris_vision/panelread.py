"""A learned panel reader: the queue strip and the hold from the image alone.

The whole-frame component head reads one shared context at every queue position, so
position carries no information and the head names the most salient piece - usually
the active piece - in every slot (`docs/QUEUE_HOLD_READ.md` section 3). A per-slot
query over the whole frame fixes that in principle, but measured here it memorised the
layouts it was fitted on and read nothing on held-out scenes
(`docs/queue-hold-proof-r2.json`).

This module is the lever that works: a **dense, position-free** read of a dedicated
panel crop. One classifier scores every four-pixel token of the crop for the seven
pieces or background, so a piece is named by its own pixels wherever it sits; the
queue is then the detections ordered along the strip, which is a geometric fact about
the image and not a learned one.

Two facts place the crop, and neither is a colour rule. The read's own predicted board
lattice says where the board is, and the generator's declared panel convention says the
queue sits to the right of the board and the hold to its left. Nothing here reads the
latent layout, a palette or a hand-written threshold.

The output dict uses the keys and shapes `tetris_vision.runtime.decode_components`
already reads, and a detection reaches a slot with its own probability, so a slot below
the document's confidence bar stays `untyped` and no guess is ever an observation.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass
import json
from pathlib import Path

import torch
from torch import nn
from torch.nn import functional as F

from .state import check

# The same vocabulary and state order the document contract uses.
PANEL_PIECES = tuple("IOTSZJL")
PANEL_EOS = len(PANEL_PIECES)
BACKGROUND = PANEL_EOS
QUEUE_STATES = ("visible", "absent", "cropped", "unknown")
HOLD_STATES = ("observed", "empty", "absent", "cropped", "unknown")
SLOT_STATES = ("observed", "unknown", "cropped")
CAPACITY = 10
# The strip is about 100 by 400 prepared pixels at this corpus, so these crops keep a
# mino's own edge: a squash to a square frame left about two pixels per mino.
CROP_WIDTH, QUEUE_HEIGHT, HOLD_HEIGHT = 320, 384, 192
STRIDE = 4
# The smallest gap between two queue icons the corpus can draw: a three-mino pitch at
# the smallest declared icon size. Two detections closer than half of it are one icon.
MINIMUM_GAP = 10.
ARTIFACT_PARTS = ("manifest.json", "weights.pt")


@dataclass(frozen=True)
class PanelConfig:
    width: int = 32
    dimension: int = 128
    capacity: int = CAPACITY
    crop_width: int = CROP_WIDTH
    queue_height: int = QUEUE_HEIGHT
    hold_height: int = HOLD_HEIGHT

    def __post_init__(self):
        check(type(self.width) is int and 8 <= self.width <= 64, "panel width 8..64")
        check(type(self.dimension) is int and 32 <= self.dimension <= 192,
              "panel dimension 32..192")
        check(type(self.capacity) is int and 1 <= self.capacity <= CAPACITY, "panel capacity 1..10")
        check(type(self.crop_width) is int and 64 <= self.crop_width <= 512, "panel crop width 64..512")
        check(type(self.queue_height) is int and 64 <= self.queue_height <= 768, "queue crop height 64..768")
        check(type(self.hold_height) is int and 64 <= self.hold_height <= 768, "hold crop height 64..768")


def board_region(geometry, size):
    """The board's own box in prepared pixels, from the read's lattice (origin, u, v).

    The model's lattice is in the prepared frame's normalized coordinates, so it is
    scaled by the frame's own width and height here.
    """
    scale = torch.tensor([float(size[0]), float(size[1])], dtype=geometry.dtype)
    origin = geometry[0]*scale
    u = geometry[1]*scale
    v = geometry[2]*scale
    corners = torch.stack((origin, origin+10*u, origin+20*v, origin+10*u+20*v))
    return (corners[:, 0].min(), corners[:, 1].min(), corners[:, 0].max(), corners[:, 1].max())


def panel_boxes(geometry, size):
    """The queue side and the hold side of the board, in prepared pixels.

    The declared convention is the generator's: panels sit beside the board and never
    overlap it. A side the frame cuts away becomes a zero-width box, which samples as a
    blank crop, so a cut-off panel reads as cropped instead of reading the board.
    """
    width, height = float(size[0]), float(size[1])
    x0, _, x1, _ = (float(value) for value in board_region(geometry, size))
    # The crop stops short of the board's own border, so the frame's edge is not
    # read as panel content.
    gap = max(4., (x1-x0)*.12)
    # The hold is drawn in the upper part of its side, so its crop stops at a
    # declared height instead of stretching over the whole frame.
    return ((min(width, x1+gap), 0., width, height),
            (0., 0., max(0., x0-gap), min(height, 240.)))


def _sample(pixels, box, columns, rows):
    width, height = pixels.shape[-1], pixels.shape[-2]
    left, top, right, bottom = box
    if right-left <= 1 or bottom-top <= 1:      # the frame cut this side away
        return torch.zeros(1, 3, rows, columns, dtype=pixels.dtype)
    x = left+(right-left)*(torch.arange(columns, dtype=pixels.dtype)+.5)/columns
    y = top+(bottom-top)*(torch.arange(rows, dtype=pixels.dtype)+.5)/rows
    grid = torch.stack(torch.meshgrid(y, x, indexing="ij")[::-1], -1)[None]
    grid = grid.div(torch.tensor([width-1., height-1.], dtype=pixels.dtype)).mul(2).sub(1)
    return F.grid_sample(pixels[None], grid, align_corners=True)


def panel_crops(pixels, geometry, config=None):
    """Two grid-sampled crops of the prepared frame, one per panel side."""
    config = config or PanelConfig()
    queue_box, hold_box = panel_boxes(geometry, (pixels.shape[-1], pixels.shape[-2]))
    return (_sample(pixels, queue_box, config.crop_width, config.queue_height),
            _sample(pixels, hold_box, config.crop_width, config.hold_height))


class PanelReaderNet(nn.Module):
    """A dense piece classifier over each panel crop, plus a panel-presence decision.

    The classifier is fully convolutional and shares one set of weights at every
    position, so a piece is named by its own pixels and not by where it sits. Presence
    is one decision per side: a panel that was looked at and holds nothing is `empty`,
    and a side with no panel at all is `absent`.
    """

    def __init__(self, config: PanelConfig = PanelConfig()):
        super().__init__()
        self.config = config
        width, dimension = config.width, config.dimension
        self.stem = nn.Sequential(
            nn.Conv2d(3, width, 3, stride=2, padding=1), nn.GroupNorm(4, width), nn.SiLU(),
            nn.Conv2d(width, 2*width, 3, stride=2, padding=1), nn.GroupNorm(8, 2*width), nn.SiLU(),
            nn.Conv2d(2*width, dimension, 3, padding=1), nn.GroupNorm(8, dimension), nn.SiLU())
        self.classes = nn.Conv2d(dimension, BACKGROUND+1, 1)
        self.presence = nn.Sequential(nn.Linear(dimension, 64), nn.SiLU(), nn.Linear(64, 2))
        self.pieces = nn.Linear(dimension, len(PANEL_PIECES))
        self.empty = nn.Linear(dimension, 1)

    def head(self, crop):
        features = self.stem(crop)
        return features, self.classes(features), self.presence(features.mean((2, 3)))

    def forward(self, pixels, geometry):
        queue_crop, hold_crop = panel_crops(pixels, geometry, self.config)
        queue_features, queue_classes, queue_present = self.head(queue_crop)
        hold_features, hold_classes, hold_present = self.head(hold_crop)
        return {"queue_classes": queue_classes,
                "queue_present": queue_present,
                "hold_classes": hold_classes,
                "hold_present": hold_present,
                "capacity": self.config.capacity,
                # The strips' own pixel frames, so a detection can be ordered and
                # drawn back into the source image.
                "queue_box": panel_boxes(geometry, (pixels.shape[-1], pixels.shape[-2]))[0],
                "hold_box": panel_boxes(geometry, (pixels.shape[-1], pixels.shape[-2]))[1]}


def panel_targets(scene, layout, prepared, geometry, *, config=None):
    """Label maps for one rendered scene, from the scene's own queue, hold and layout.

    A token is a piece when its centre lies inside that slot's icon box, and background
    otherwise. The slot boxes are the generator's own, mapped through the same crop the
    reader sees, so the label and the input describe one frame.
    """
    config = config or PanelConfig()
    pieces = tuple(scene.queue) if scene.queue_present else ()
    check(len(pieces) <= config.capacity, "scene queue exceeds the reader's capacity")
    queue_box, hold_box = panel_boxes(geometry, prepared.pixels.shape[-1:-3:-1])
    scale_x, scale_y = prepared.scale_x, prepared.scale_y

    def to_crop(box, crop_box, columns, rows):
        left, top, right, bottom = crop_box
        sx, sy = (right-left)/columns, (bottom-top)/rows
        return ((box[0]*scale_x-left)/sx-.5, (box[1]*scale_y-top)/sy-.5,
                (box[2]*scale_x-left)/sx-.5, (box[3]*scale_y-top)/sy-.5)

    def label_map(boxes, labels, crop_box, columns, rows):
        target = torch.full((1, rows, columns), BACKGROUND, dtype=torch.long)
        columns_axis = torch.arange(columns).float()
        rows_axis = torch.arange(rows).float()[:, None]
        for box, label in zip(boxes, labels):
            x0, y0, x1, y1 = to_crop(box, crop_box, columns, rows)
            centre_x, centre_y = (x0+x1)/2, (y0+y1)/2
            # Only the middle of an icon is its own label: the icon's edge tokens are
            # the same pixels as its neighbour's gap, and they stay background.
            half_x, half_y = max(.5, (x1-x0)*.28), max(.5, (y1-y0)*.28)
            inside = (torch.arange(columns).float()-centre_x).abs().le(half_x)[None, :] &                      (torch.arange(rows).float()-centre_y).abs().le(half_y)[:, None]
            target[0][inside] = label
        return target

    columns, rows = config.crop_width//STRIDE, config.queue_height//STRIDE
    queue_slots = [layout.slot_box(index) for index in range(len(pieces))]
    queue_labels = [PANEL_PIECES.index(piece) for piece in pieces]
    hold_columns, hold_rows = config.crop_width//STRIDE, config.hold_height//STRIDE
    held = [layout.hold_box] if (scene.hold_present and scene.hold) else []
    return {"queue": label_map(queue_slots, queue_labels, queue_box, columns, rows),
            "queue_present": 0 if scene.queue_present else 1,
            "hold": label_map(held, [PANEL_PIECES.index(scene.hold)] if held else [],
                              hold_box, hold_columns, hold_rows),
            "hold_present": 0 if scene.hold_present else 1}


def panel_loss(output, targets):
    """Dense classification plus one presence decision per panel side."""
    def dense(logits, target):
        return F.cross_entropy(logits, target.expand(logits.shape[0], -1, -1))
    return (dense(output["queue_classes"], targets["queue"])
            + dense(output["hold_classes"], targets["hold"])
            + .5*F.cross_entropy(output["queue_present"], torch.tensor([targets["queue_present"]]))
            + .5*F.cross_entropy(output["hold_present"], torch.tensor([targets["hold_present"]])))


def _peaks(classes, *, bar, minimum_gap=MINIMUM_GAP, merge=14.):
    """The strip's detections, one per icon, ordered along the strip.

    One icon yields several detections - every token over its own pixels answers with
    the same piece - so detections closer than one icon are merged, keeping the most
    confident. The axis is the strip's own: a queue drawn across reads across, and one
    drawn down reads down. Position-free: nothing here knows a slot index.
    """
    probability = classes.softmax(1)[0]                       # (classes, rows, columns)
    best, identity = probability[:BACKGROUND].max(0)          # (rows, columns)
    found = []
    for row in range(best.shape[0]):
        column = int(best[row].argmax())
        if float(best[row, column]) >= bar:
            found.append([row*STRIDE, column*STRIDE, float(best[row, column]), int(identity[row, column])])
    if not found:
        return []
    across = (max(item[1] for item in found)-min(item[1] for item in found)
              > max(item[0] for item in found)-min(item[0] for item in found))
    axis = 1 if across else 0
    found.sort(key=lambda item: item[axis])
    clusters = [[found[0]]]
    for item in found[1:]:
        if item[axis]-clusters[-1][-1][axis] <= merge:
            clusters[-1].append(item)
        else:
            clusters.append([item])
    kept = [max(cluster, key=lambda item: item[2]) for cluster in clusters]
    kept.sort(key=lambda item: item[axis])
    return [tuple(item) for item in kept[:15]]


def _log_probabilities(kept):
    """Detection probabilities as the eight-class log-probability the document reads."""
    tokens = []
    for row, column, probability, identity in kept:
        token = torch.full((PANEL_EOS+1,), -20.)
        token[identity] = torch.log(torch.tensor(max(probability, 1e-6)))
        token[BACKGROUND] = torch.log(torch.tensor(max(1.-probability, 1e-6)))
        tokens.append(token)
    return tokens


@torch.no_grad()
def read_panels(model, prepared, geometry, *, bar=0.5):
    """The queue and the hold as the document's own component dict, from pixels only."""
    model.eval()
    with torch.no_grad():
        output = model(prepared.pixels, geometry)
        queue = _peaks(output["queue_classes"], bar=bar)
        hold = _peaks(output["hold_classes"], bar=bar)
    capacity = output["capacity"]
    tokens = torch.full((capacity+1, PANEL_EOS+1), -20.)
    for index, token in enumerate(_log_probabilities(queue)[:capacity]):
        tokens[index] = token
    if len(queue) < capacity:
        tokens[len(queue)][PANEL_EOS] = 20.                    # the end is what was seen
    queue_present = int(output["queue_present"][0].argmax()) == 0
    hold_present = int(output["hold_present"][0].argmax()) == 0
    held = _log_probabilities(hold[:1])
    hold_piece = torch.full((len(PANEL_PIECES),), -20.)
    hold_status = torch.full((len(HOLD_STATES),), -20.)
    if held:
        hold_piece = held[0][:len(PANEL_PIECES)]
        hold_status[0] = 20.                                    # observed
    elif hold_present:
        hold_status[1] = 20.                                    # empty, and it was looked at
    else:
        hold_status[2] = 20.                                    # absent
    return {"queue_tokens": tokens[None],
            "queue_slot_status": torch.zeros(1, capacity, len(SLOT_STATES)),
            "queue_status": (torch.tensor([[20., -20., -20., -20.]]) if queue_present
                             else torch.tensor([[-20., 20., -20., -20.]])),
            "queue_anchors": torch.full((1, 2), 20. if queue_present else -20.),
            "hold_status": hold_status[None],
            "hold_piece": hold_piece[None],
            "capacity": capacity,
            "detections": {"queue": [(row*STRIDE, column*STRIDE, round(probability, 4), PANEL_PIECES[identity])
                                     for row, column, probability, identity in queue],
                           "hold": [(row*STRIDE, column*STRIDE, round(probability, 4), PANEL_PIECES[identity])
                                    for row, column, probability, identity in hold[:1]]}}


class PanelReader:
    """A saved panel reader and the evidence its manifest declares."""

    def __init__(self, model, record, path):
        self.model = model.cpu().eval()
        self.record = record
        self.path = Path(path)

    @classmethod
    def load(cls, directory):
        directory = Path(directory)
        missing = [name for name in ARTIFACT_PARTS if not (directory/name).is_file()]
        if missing:
            raise FileNotFoundError(f"panel reader artifact is incomplete: missing {', '.join(missing)}")
        record = json.loads((directory/"manifest.json").read_text(encoding="utf-8"))
        config = PanelConfig(**{key: record["config"][key] for key in PanelConfig.__dataclass_fields__})
        model = PanelReaderNet(config)
        model.load_state_dict(torch.load(directory/"weights.pt", map_location="cpu", weights_only=True),
                              strict=True)
        return cls(model, record, directory)

    @staticmethod
    def save(directory, model, metadata):
        directory = Path(directory)
        directory.mkdir(parents=True, exist_ok=False)
        torch.save(model.state_dict(), directory/"weights.pt")
        record = {"format_version": 1, "kind": "panel-reader", "config": asdict(model.config),
                  "parameters": sum(parameter.numel() for parameter in model.parameters()),
                  "torch_version": str(torch.__version__), "metadata": metadata}
        (directory/"manifest.json").write_text(json.dumps(record, indent=2, allow_nan=False)+"\n",
                                               encoding="utf-8")
        return record

    @property
    def admitted(self):
        return self.record.get("metadata", {}).get("component_read") == "admitted"

    def read(self, prepared, geometry):
        return read_panels(self.model, prepared, geometry)


def find_panel_reader(directory):
    """The optional `panel-reader/` artifact beside a checkpoint, or `None`."""
    candidate = Path(directory)/"panel-reader"
    return PanelReader.load(candidate) if (candidate/"manifest.json").is_file() else None
