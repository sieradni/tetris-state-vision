"""A learned panel read: measured geometry, and one decision per icon.

The whole-frame component head sees one shared context at every queue position, so it
names the most salient piece in every slot (`docs/QUEUE_HOLD_READ.md` section 3). A dense
per-token read of a fixed side crop named real pieces but dropped slots, because the slot
order came from a merge distance chosen in advance (section 5).

This module keeps the part that worked - a small classifier that names one icon from its
own pixels - and *measures* the geometry instead of guessing it. The measurement is the
classifier's own answer: every candidate layout the generator can declare (its three queue
flows, its icon size, and an origin on a bounded grid beside the read's own predicted board
lattice) is placed on the image, one crop is taken per slot, and the layout whose slots the
classifier answers with the most confident pieces is the one the panel is on. No colour
rule, no edge statistic and no merge distance decides a slot; the same trained card that
names the piece also says where the strip is, because a crop on an icon names a piece and a
crop on the panel's background does not.

The output dict uses the keys and shapes `tetris_vision.runtime.decode_components` already
reads, so the document, its six states and its version rules are unchanged. A slot whose
crop the classifier refuses is `unknown`; a panel the read looked at and found no piece in
is an empty queue, which is a different claim.

The search is bounded: `ORIGIN_LIMITS` says how far from the read's own board the panel may
start, and that box is the generator's declared convention (`sample_layout` draws the queue
origin 24..50 pixels right of the board and 20..70 below its top). A panel outside it is
not guessed at; the queue stays `unknown`.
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
NO_PIECE = PANEL_EOS
QUEUE_STATES = ("visible", "absent", "cropped", "unknown")
HOLD_STATES = ("observed", "empty", "absent", "cropped", "unknown")
SLOT_STATES = ("observed", "unknown", "cropped")
CAPACITY = 16
# One prepared pixel per crop pixel.
CROP_WIDTH, QUEUE_HEIGHT, HOLD_HEIGHT = 640, 448, 192
SLOT_WIDTH, SLOT_HEIGHT = 32, 16
# The generator's declared layout, which the measurement searches.
ICON_SIZES = tuple(6. + index/2 for index in range(13))     # 6.0 .. 12.0
FLOWS = ("vertical", "horizontal", "wrapped")
WRAP_COLUMNS = 3
# How far from the read's own board the panel may start, in source pixels, and how far
# the panel's own origin may sit from the board's top: the generator's declared range,
# widened by the lattice's measured error so a misregistered board still contains it.
ORIGIN_LIMITS = (-72, 96, -16, 140)
HOLD_LIMITS = (-24, 40, 0, 128)
ORIGIN_STEP, REFINE_STEP = 4, 1
ALIGN_BATCH = 8192
PIECE_BAR = .5
SLOT_NEGATIVE_WEIGHT = .35
ARTIFACT_PARTS = ("manifest.json", "weights.pt")


@dataclass(frozen=True)
class PanelConfig:
    width: int = 32
    dimension: int = 96
    capacity: int = CAPACITY
    crop_width: int = CROP_WIDTH
    queue_height: int = QUEUE_HEIGHT
    hold_height: int = HOLD_HEIGHT
    slot_width: int = SLOT_WIDTH
    slot_height: int = SLOT_HEIGHT

    def __post_init__(self):
        check(type(self.width) is int and 8 <= self.width <= 64, "panel width 8..64")
        check(type(self.dimension) is int and 32 <= self.dimension <= 192, "panel dimension 32..192")
        check(type(self.capacity) is int and 1 <= self.capacity <= CAPACITY, "panel capacity 1..16")
        check(type(self.crop_width) is int and 128 <= self.crop_width <= 768, "crop width 128..768")
        check(type(self.queue_height) is int and 128 <= self.queue_height <= 768, "queue height 128..768")
        check(type(self.hold_height) is int and 64 <= self.hold_height <= 512, "hold height 64..512")


def board_region(geometry, size):
    """The board's own box in prepared pixels, from the read's lattice (origin, u, v)."""
    scale = torch.tensor([float(size[0]), float(size[1])], dtype=geometry.dtype)
    origin, u, v = geometry[0]*scale, geometry[1]*scale, geometry[2]*scale
    corners = torch.stack((origin, origin+10*u, origin+20*v, origin+10*u+20*v))
    return (corners[:, 0].min(), corners[:, 1].min(), corners[:, 0].max(), corners[:, 1].max())


def panel_boxes(geometry, size):
    """The two side boxes, in prepared pixels: queue right of the board, hold left."""
    width, height = float(size[0]), float(size[1])
    x0, _, x1, _ = (float(value) for value in board_region(geometry, size))
    gap = max(4., (x1-x0)*.12)
    return ((min(width, x1+gap), 0., width, height), (0., 0., max(0., x0-gap), height))


def _crop(pixels, left, top, columns, rows):
    """One prepared-pixel-per-canvas-pixel crop, blank outside the frame."""
    width, height = pixels.shape[-1], pixels.shape[-2]
    canvas = torch.zeros(1, 3, rows, columns, dtype=pixels.dtype)
    x0, y0 = int(round(float(left))), int(round(float(top)))
    x_start, y_start = max(0, x0), max(0, y0)
    x_end, y_end = min(width, x0+columns), min(height, y0+rows)
    if x_end <= x_start or y_end <= y_start:
        return canvas
    patch = pixels[:, y_start:y_end, x_start:x_end]
    canvas[0, :, y_start-y0:y_start-y0+patch.shape[1], x_start-x0:x_start-x0+patch.shape[2]] = patch
    return canvas


def side_crops(pixels, geometry, config=None):
    """The queue canvas and the hold canvas, anchored at the board's own edges."""
    config = config or PanelConfig()
    (queue_left, queue_top, _, _), (_, _, hold_right, _) = panel_boxes(
        geometry, (pixels.shape[-1], pixels.shape[-2]))
    # The hold sits at the frame's left edge, so its canvas is right-aligned on the board:
    # everything left of the board is inside it, and a board at the edge leaves it blank.
    return (_crop(pixels, queue_left, queue_top, config.crop_width, config.queue_height),
            _crop(pixels, hold_right-config.crop_width, 0., config.crop_width, config.hold_height))


def slot_origin(icon, flow, index):
    """The generator's own slot origin, relative to the panel's top-left corner."""
    column, row = ((0, index) if flow == "vertical" else
                   (index, 0) if flow == "horizontal" else
                   (index % WRAP_COLUMNS, index//WRAP_COLUMNS))
    return (12+column*(5*icon+8), 28+row*(3*icon+4))


def slot_box(icon, flow, index):
    """The generator's own slot box, relative to the panel's top-left corner."""
    x, y = slot_origin(icon, flow, index)
    return (x, y-2, x+4*icon+8, y+2*icon+2)


def slot_centre(icon, flow, index):
    box = slot_box(icon, flow, index)
    return ((box[0]+box[2])/2, (box[1]+box[3])/2)


class _Sampler:
    """Slot crops for many boxes at once, in prepared pixels."""

    MARGIN = 48

    def __init__(self, pixels, width, height):
        # A box may sit partly outside the frame. Replicating its edge pixels there would
        # show the reader a made-up icon at the frame's rim, so the frame is padded with
        # black and the sample is taken from the padded copy.
        margin = self.MARGIN
        self.pixels = F.pad(pixels, (margin, margin, margin, margin))
        self.width, self.height = width, height
        self.x = (torch.arange(width, dtype=torch.float32)+.5)/width
        self.y = (torch.arange(height, dtype=torch.float32)+.5)/height
        self.frame = torch.tensor([pixels.shape[-1]-1., pixels.shape[-2]-1.], dtype=torch.float32)

    def __call__(self, boxes):
        if not len(boxes):
            return torch.zeros(0, 3, self.height, self.width)
        box = torch.tensor(boxes, dtype=torch.float32)
        left, top, right, bottom = box[:, 0], box[:, 1], box[:, 2], box[:, 3]
        x = left[:, None]+(right-left)[:, None]*self.x[None, :]
        y = top[:, None]+(bottom-top)[:, None]*self.y[None, :]
        grid = torch.stack((x[:, None, :].expand(-1, self.height, -1),
                            y[:, :, None].expand(-1, -1, self.width)), -1)
        # The padded copy carries a margin on every side, so the coordinates shift with it.
        grid = grid.add(self.MARGIN).div(self.frame.add(2*self.MARGIN)).mul(2).sub(1)
        return F.grid_sample(self.pixels[None].expand(len(boxes), -1, -1, -1), grid,
                             align_corners=True)


@torch.no_grad()
def _slot_scores(model, sampler, boxes, batch=ALIGN_BATCH):
    """The classifier's answer for each box.

    Three numbers per box, because they are three different questions: how much of the
    answer is "a piece is here" (`mass`, which is what a gap box must *not* have), which
    piece, and how strongly that one piece won.
    """
    masses, values, names = [], [], []
    for start in range(0, len(boxes), batch):
        logits = model.slot(sampler(boxes[start:start+batch]))
        probability = logits.softmax(-1)
        value, index = probability.max(-1)
        masses.append(1.-probability[:, NO_PIECE])
        values.append(value)
        names.append(index)
    return torch.cat(masses), torch.cat(values), torch.cat(names)


def _origins(limits, step):
    left, right, top, bottom = limits
    return [(left+dx, top+dy) for dx in range(0, right-left+1, step)
            for dy in range(0, bottom-top+1, step)]


@torch.no_grad()
def align_queue(model, prepared, geometry, config=None):
    """The declared lattice that explains the strip: one icon per slot, and a gap between.

    A candidate is a declared flow, a declared icon pitch and an origin. It is accepted as
    the panel's only when it explains the strip in *both* directions: every slot in its
    prefix answers with a piece, and every box between two neighbours answers "no piece".
    That is what a lattice is - one icon per slot, a gap between icons - and it is why a
    strip shifted by half an icon cannot win: its slots clip icons and its gaps land on
    them, so its own margin goes negative. Ranking then prefers uniform per-slot
    confidences over a single peak, and, among equals, the origin nearest the generator's
    declared convention.

    Coordinates stay in source pixels, where the declared layout lives, and are scaled to
    the prepared frame only to cut.
    """
    config = config or PanelConfig()
    pixels = prepared.pixels
    scale_x, scale_y = prepared.scale_x, prepared.scale_y
    size = (pixels.shape[-1], pixels.shape[-2])
    x0, _, x1, _ = (float(value) for value in board_region(geometry, size))
    right = x1/scale_x
    sampler = _Sampler(pixels, config.slot_width, config.slot_height)

    def cut(boxes, origin):
        return [((origin[0]+box[0])*scale_x, (origin[1]+box[1])*scale_y,
                 (origin[0]+box[2])*scale_x, (origin[1]+box[3])*scale_y)
                for box in boxes]

    def slot_boxes(icon, flow, origin, count):
        return cut([slot_box(icon, flow, index) for index in range(count)], origin)

    def gap_boxes(icon, flow, origin, count):
        """The box between two neighbours, at the same size as a slot."""
        found = []
        for index in range(count):
            first, second = slot_box(icon, flow, index), slot_box(icon, flow, index+1)
            found.append(((first[0]+second[0])/2, (first[1]+second[1])/2,
                          (first[2]+second[2])/2, (first[3]+second[3])/2))
        return cut(found, origin)

    origins = [(right+dx, dy) for dx in range(ORIGIN_LIMITS[0], ORIGIN_LIMITS[1]+1, ORIGIN_STEP)
               for dy in range(ORIGIN_LIMITS[2], ORIGIN_LIMITS[3]+1, ORIGIN_STEP)]
    probe, candidates = 3, []
    for flow in FLOWS:
        for icon in ICON_SIZES:
            boxes = []
            for origin in origins:
                boxes.extend(slot_boxes(icon, flow, origin, probe))
            mass, probability, piece = _slot_scores(model, sampler, boxes)
            values, names = probability.tolist(), piece.tolist()
            for number, origin in enumerate(origins):
                answers = [(names[position], values[position])
                           for position in range(number*probe, (number+1)*probe)]
                count = sum(1 for name, value in answers
                            if name != NO_PIECE and value >= PIECE_BAR)
                if count == probe:
                    candidates.append((count, min(value for _, value in answers),
                                       flow, icon, origin))
    candidates.sort(key=lambda item: (-item[0], -item[1]))
    shortlist, seen = [], {}
    for count, weakest, flow, icon, origin in candidates:
        key = (flow, icon)
        seen.setdefault(key, 0)
        if seen[key] >= 6:
            continue
        seen[key] += 1
        shortlist.append((flow, icon, origin))
    best = None
    for flow, icon, origin in shortlist:
        mass, probability, piece = _slot_scores(
            model, sampler, slot_boxes(icon, flow, origin, config.capacity))
        named = []
        for index in range(len(probability)):
            if int(piece[index]) == NO_PIECE or float(probability[index]) < PIECE_BAR:
                break                       # the strip ends here, or this slot is refused
            named.append((int(piece[index]), float(probability[index])))
        if not named:
            continue
        gaps = _slot_scores(model, sampler,
                            gap_boxes(icon, flow, origin, len(named)-1))[0]
        # The strip ends where the panel does, so the box one slot past the last icon is
        # part of the lattice's own test: a candidate that can only explain the image by
        # running one slot into the panel's border has not measured the strip. It is
        # scored beside the gaps, and it is what stops a strip being extended by one.
        if len(named) <= config.capacity:
            past = _slot_scores(model, sampler,
                                slot_boxes(icon, flow, origin, len(named)+1)[len(named):])[0]
            gaps = torch.cat((gaps, past))
        # A gap must answer "no piece". Its piece *mass* is what the margin is measured
        # against - the strongest piece probability any gap shows.
        gap_piece = float(gaps.max()) if len(gaps) else 0.
        values = [value for _, value in named]
        weakest = min(values)
        margin = weakest-gap_piece
        near = -abs((origin[0]-right)-37.)-abs(origin[1]-45.)
        # A lattice must separate an icon from the gap beside it, and it must do so for
        # every icon it claims: the weakest slot is the measure, not the best one.
        key = (round(margin, 4) > 0., len(named), round(margin, 4),
               round(weakest, 4), near)
        if best is None or key > best[0]:
            best = (key, flow, icon, origin, named, margin, gap_piece)
    if best is None or not best[4]:
        return None
    key, flow, icon, origin, named, margin, gap_piece = best
    return {"flow": flow, "icon": icon, "origin": origin, "slots": named,
            "margin": round(margin, 4), "gap_piece": round(gap_piece, 4)}


@torch.no_grad()
def align_hold(model, prepared, config=None, icon=None):
    """The hold icon's own box, measured the same way, or `None` if no crop names a piece."""
    config = config or PanelConfig()
    pixels = prepared.pixels
    scale_x, scale_y = prepared.scale_x, prepared.scale_y
    sampler = _Sampler(pixels, config.slot_width, config.slot_height)
    sizes = (icon,) if icon else ICON_SIZES
    boxes, tags = [], []
    for size in sizes:
        for dx in range(HOLD_LIMITS[0], HOLD_LIMITS[1]+1, ORIGIN_STEP):
            for dy in range(HOLD_LIMITS[2], HOLD_LIMITS[3]+1, ORIGIN_STEP):
                boxes.append((dx*scale_x, dy*scale_y, (dx+4*size+8)*scale_x,
                              (dy+2*size+4)*scale_y))
                tags.append((dx, dy, size))
    mass = _slot_scores(model, sampler, boxes)[0]
    best = None
    for position in torch.argsort(mass, descending=True)[:6].tolist():
        dx, dy, size = tags[position]
        for step_x in range(-ORIGIN_STEP, ORIGIN_STEP+1, REFINE_STEP):
            for step_y in range(-ORIGIN_STEP, ORIGIN_STEP+1, REFINE_STEP):
                left, top = dx+step_x, dy+step_y
                box = ((left*scale_x, top*scale_y, (left+4*size+8)*scale_x,
                        (top+2*size+4)*scale_y),)
                value, probability, name = _slot_scores(model, sampler, list(box))
                if int(name[0]) == NO_PIECE or float(probability[0]) < PIECE_BAR:
                    continue
                if best is None or float(value[0]) > best[0]:
                    best = (float(value[0]), int(name[0]), box[0])
    return None if best is None else {"piece": best[1], "probability": best[0], "box": best[2]}


class PanelReaderNet(nn.Module):
    """One classifier for a single icon, and one decision on whether a panel is present."""

    def __init__(self, config: PanelConfig = PanelConfig()):
        super().__init__()
        self.config = config
        width, dimension = config.width, config.dimension
        self.stem = nn.Sequential(
            nn.Conv2d(3, width, 3, stride=2, padding=1), nn.GroupNorm(4, width), nn.SiLU(),
            nn.Conv2d(width, 2*width, 3, stride=2, padding=1), nn.GroupNorm(8, 2*width), nn.SiLU(),
            nn.Conv2d(2*width, dimension, 3, padding=1), nn.GroupNorm(8, dimension), nn.SiLU())
        self.presence = nn.Linear(dimension, 2)
        self.slot = nn.Sequential(
            nn.Conv2d(3, 24, 3, stride=2, padding=1), nn.GroupNorm(4, 24), nn.SiLU(),
            nn.Conv2d(24, 48, 3, stride=2, padding=1), nn.GroupNorm(8, 48), nn.SiLU(),
            nn.Conv2d(48, 96, 3, stride=2, padding=1), nn.GroupNorm(8, 96), nn.SiLU(),
            nn.Flatten(), nn.Linear(96*(config.slot_height//8)*(config.slot_width//8), 64), nn.SiLU(),
            nn.Linear(64, NO_PIECE+1))

    def forward(self, pixels, geometry):
        queue_crop, hold_crop = side_crops(pixels, geometry, self.config)
        return {"queue_present": self.presence(self.stem(queue_crop).mean((2, 3))),
                "hold_present": self.presence(self.stem(hold_crop).mean((2, 3))),
                "capacity": self.config.capacity}


def slot_examples(scene, layout, prepared, generator, config=None, jitter=2.):
    """The crops one scene teaches: every true slot, and hard negatives.

    The layout search cuts a box at every candidate origin and pitch, so the card must
    answer two questions, not one: "which piece is this" at a true slot, and "nothing" at
    everything else the search will show it. The negatives are therefore taken where the
    search actually cuts: a half-icon shift on every side of every icon, the gap between
    two neighbours, the panel's own outline, the side region's texture, and the black
    frame beyond the panel.
    """
    config = config or PanelConfig()
    scale_x, scale_y = prepared.scale_x, prepared.scale_y
    pieces = tuple(scene.queue) if scene.queue_present else ()
    crops, labels = [], []

    def add(box, label):
        left, top = box[0], box[1]
        crops.append((left*scale_x, top*scale_y, box[2]*scale_x, box[3]*scale_y))
        labels.append(label)

    for index, piece in enumerate(pieces):
        box = layout.slot_box(index)
        left, top = generator.uniform(-jitter, jitter), generator.uniform(-jitter, jitter)
        add((box[0]+left, box[1]+top, box[2]+left, box[3]+top), PANEL_PIECES.index(piece))
    if scene.queue_present:
        icon = layout.icon_size
        panel = layout.queue_box(max(1, len(pieces)))
        width, height = 4*icon+8, 2*icon+4
        # Half an icon off a true slot is the crop a shifted lattice cuts: part piece, part
        # gap. It must answer "nothing", so the search cannot rank a shift above the lattice.
        for index in range(min(len(pieces), 4)):
            box = layout.slot_box(index)
            for shift_x, shift_y in ((-icon/2, 0), (icon/2, 0), (0, -icon/2), (0, icon/2)):
                add((box[0]+shift_x, box[1]+shift_y, box[2]+shift_x, box[3]+shift_y), NO_PIECE)
        for index in range(min(max(0, len(pieces)-1), 3)):
            first, second = layout.slot_box(index), layout.slot_box(index+1)
            middle_x = (first[0]+first[2]+second[0]+second[2])/4
            middle_y = (first[1]+first[3]+second[1]+second[3])/4
            add((middle_x-width/2, middle_y-height/2, middle_x+width/2, middle_y+height/2),
                NO_PIECE)
        for edge in ((panel[0], (panel[1]+panel[3])/2), (panel[2], (panel[1]+panel[3])/2),
                     ((panel[0]+panel[2])/2, panel[3])):
            add((edge[0]-width/2, edge[1]-height/2, edge[0]+width/2, edge[1]+height/2), NO_PIECE)
        # The box one and two slots past the last icon is the crop a lattice one slot too
        # long cuts: the panel's own fill and its bottom border. It must answer "nothing",
        # or the search can extend a strip by a slot and still claim one token per icon.
        for step in (1, 2):
            add(layout.slot_box(len(pieces)-1+step), NO_PIECE)
        # The border straddle, half an icon off that box on each side, so the card does not
        # learn one exact offset of the panel's edge.
        for step in (1, 2):
            box = layout.slot_box(len(pieces)-1+step)
            for shift_y in (-icon/2, icon/2):
                add((box[0], box[1]+shift_y, box[2], box[3]+shift_y), NO_PIECE)
            for shift_x in (-icon/2, icon/2):
                add((box[0]+shift_x, box[1], box[2]+shift_x, box[3]), NO_PIECE)
        taken = [layout.slot_box(index) for index in range(len(pieces))]
        for _ in range(6):
            left = generator.uniform(panel[0]-180, panel[2]+180)
            top = generator.uniform(-40, panel[3]+120)
            box = (left, top, left+width, top+height)
            if any(box[0] < other[2] and other[0] < box[2]
                   and box[1] < other[3] and other[1] < box[3] for other in taken):
                continue
            add(box, NO_PIECE)
    hold = layout.hold_box
    # The same box shape the search cuts for the hold: the icon plus the slot's own margin.
    elsewhere = ((hold[0]+4)*scale_x, (hold[1]+28)*scale_y,
                 (hold[0]+4+4*layout.icon_size+8)*scale_x,
                 (hold[1]+28+2*layout.icon_size+4)*scale_y)
    hold_label = (PANEL_PIECES.index(scene.hold) if (scene.hold_present and scene.hold)
                  else NO_PIECE)
    return crops, torch.tensor(labels), [elsewhere], hold_label


def panel_loss(output, targets, slot_logits=None, slot_targets=None, hold_logits=None,
               hold_target=None):
    """The two presence decisions and one class per slot crop."""
    loss = (.5*F.cross_entropy(output["queue_present"], torch.tensor([targets["queue_present"]]))
            + .5*F.cross_entropy(output["hold_present"], torch.tensor([targets["hold_present"]])))
    if slot_logits is not None and slot_logits.shape[0]:
        # Half of a scene's crops are negatives by design; without this weight the seven
        # piece classes would be starved and the card would answer "nothing" everywhere.
        weight = torch.ones(NO_PIECE+1)
        weight[NO_PIECE] = SLOT_NEGATIVE_WEIGHT
        loss = loss+F.cross_entropy(slot_logits, slot_targets, weight=weight)
    if hold_logits is not None:
        loss = loss+F.cross_entropy(hold_logits, torch.tensor([hold_target]))
    return loss


def panel_targets(scene):
    """The two presence labels one rendered scene teaches."""
    return {"queue_present": 0 if scene.queue_present else 1,
            "hold_present": 0 if scene.hold_present else 1}


@torch.no_grad()
def read_panels(model, prepared, geometry, *, config=None):
    """The queue and the hold as the document's own component dict, from pixels only."""
    config = config or PanelConfig()
    model.eval()
    pixels = prepared.pixels
    output = model(pixels, geometry)
    capacity = config.capacity
    tokens = torch.full((capacity+1, PANEL_EOS+1), -20.)
    status = torch.zeros(1, capacity, len(SLOT_STATES))
    queue_present = int(output["queue_present"][0].argmax()) == 0
    hold_present = int(output["hold_present"][0].argmax()) == 0
    # The lattice, not the presence head, decides that a queue is there: a strip whose
    # slots and gaps the card separates is the strongest evidence the image can give.
    alignment = align_queue(model, prepared, geometry, config)
    refused = False
    if alignment is not None:
        named = alignment["slots"]
        for index, (piece, probability) in enumerate(named):
            tokens[index][piece] = torch.log(torch.tensor(max(probability, 1e-6)))
            tokens[index][NO_PIECE] = torch.log(torch.tensor(max(1.-probability, 1e-6)))
        if len(named) < capacity:
            tokens[len(named)][PANEL_EOS] = 20.
        else:
            refused = True
    hold_piece = torch.full((len(PANEL_PIECES),), -20.)
    hold_status = torch.full((len(HOLD_STATES),), -20.)
    found = (align_hold(model, prepared, config,
                        icon=(alignment["icon"] if alignment else None))
             if hold_present else None)
    if not hold_present:
        hold_status[2] = 20.                                  # absent
    elif found is None:
        hold_status[1] = 20.                                  # looked at, nothing there
    else:
        hold_status[0] = 20.                                  # observed
        hold_piece[found["piece"]] = torch.log(torch.tensor(max(found["probability"], 1e-6)))
    return {"queue_tokens": tokens[None],
            "queue_slot_status": status,
            # A panel whose slots this read could not place is `unknown`: it is not an
            # empty queue, because "no icon was found" and "no icon is there" differ.
            "queue_status": (torch.tensor([[20., -20., -20., -20.]]) if alignment is not None
                             else torch.tensor([[-20., 20., -20., -20.]]) if not queue_present
                             else torch.tensor([[-20., -20., -20., 20.]])),
            "queue_anchors": torch.tensor([[20., -20. if refused else 20.]]),
            "hold_status": hold_status[None],
            "hold_piece": hold_piece[None],
            "capacity": capacity,
            "align": (None if alignment is None else {
                "flow": alignment["flow"], "icon": alignment["icon"],
                "length": len(alignment["slots"]),
                "origin": [round(float(value), 1) for value in alignment["origin"]],
                "margin": alignment["margin"], "gap_piece": alignment["gap_piece"],
                "confidence": [round(float(value), 3) for _, value in alignment["slots"]]}),
            "hold": (None if found is None else {"piece": PANEL_PIECES[found["piece"]],
                                                 "probability": round(found["probability"], 3)})}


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
        model.load_state_dict(torch.load(directory/"weights.pt", map_location="cpu",
                                         weights_only=True), strict=True)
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
