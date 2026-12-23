"""M2 checkpoint inspection. Every result requires review; this is not release parsing."""
from dataclasses import replace
from pathlib import Path

import torch
from PIL import Image
from torch.nn import functional as F

from .checkpoint import load_checkpoint
from .clean_confidence import evaluate as evaluate_confidence
from .losses import PIECE_NAMES, TYPE_NAMES
from .panelread import find_panel_reader
from .preprocess import prepare_image
from .shapes import rotated_shape
from .state import Board, Cell, FallingPiece, Icon, Lattice, Queue, VisionState


def _coverage(prepared, points):
    grid = points.reshape(1, -1, 1, 2)
    sampled = F.grid_sample(prepared.valid[None].float(), 2*grid-1, align_corners=False)
    return sampled.reshape(points.shape[:-1])


@torch.no_grad()
def cell_frame(output, prepared):
    """The sampled lattice, whether it registers, and the per-cell footprint check.

    Shared by the document and the per-cell read so the two can never describe different frames:
    every claimed cell is one of the 26x10 samples this function's footprint check passed.
    """
    geometry = output["lattice"][0].detach().cpu()
    corners = torch.tensor([[0., 0.], [10., 0.], [0., 20.], [10., 20.]])
    projected = geometry[0]+corners[:, :1]*geometry[1]+corners[:, 1:]*geometry[2]
    limits = torch.tensor([prepared.resized_size[0]/prepared.padded_size[0],
                           prepared.resized_size[1]/prepared.padded_size[1]])
    inner = torch.tensor([[.15, .15], [9.85, .15], [.15, 19.85], [9.85, 19.85]])
    interior = geometry[0]+inner[:, :1]*geometry[1]+inner[:, 1:]*geometry[2]
    registered = (bool(output["registration"][0] > 0) and bool((projected >= 0).all())
                  and bool((projected <= limits).all()) and bool((_coverage(prepared, interior) >= .99).all()))
    row, column = torch.meshgrid(torch.arange(26), torch.arange(10), indexing="ij")
    centers = torch.stack((column+.5, row+.5), -1)
    yy, xx = torch.meshgrid(torch.tensor([-.35, 0., .35]), torch.tensor([-.35, 0., .35]), indexing="ij")
    offsets = torch.stack((xx, yy), -1).reshape(1, 1, 9, 2)
    locations = centers[:, :, None]+offsets
    points = geometry[0]+locations[..., :1]*geometry[1]+locations[..., 1:]*geometry[2]
    cell_visible = (_coverage(prepared, points).min(-1).values >= .99)
    return geometry, registered, cell_visible


@torch.no_grad()
def cell_read(output, prepared, *, rows=20):
    """The per-cell decision the document thresholds, exposed for a coverage measurement.

    `logits` is the read's own occupancy tensor for the board's rows (bottom-first), so a caller can
    ask which cells the read was *least* sure of without re-running the forward pass; `visible` is
    the same footprint decision the document uses to refuse a cell.  Nothing is thresholded here:
    the shipped decision stays `logit > 0` on a visible cell, and a cell whose footprint failed is
    refused however confident its logit looks.
    """
    _, registered, cell_visible = cell_frame(output, prepared)
    logits = output["occupancy"][0].detach().cpu()[:rows]
    visible = (cell_visible[:rows].clone() if registered
               else torch.zeros((rows, 10), dtype=torch.bool))
    return {"logits": logits, "visible": visible, "registered": bool(registered)}


# The learned queue/hold head's own vocabulary and the bar it must pass to name a
# piece. A slot below the bar keeps its occupancy and loses only the identity, so a
# guess can never be read as an observation. The bar is a declared operating point:
# it is high on purpose, and the read refuses more slots when it is raised.
COMPONENT_PIECES = tuple("IOTSZJL")
COMPONENT_QUEUE_STATUSES = ("visible", "absent", "cropped", "unknown")
COMPONENT_HOLD_STATUSES = ("observed", "empty", "absent", "cropped", "unknown")
COMPONENT_SLOT_STATUSES = ("observed", "unknown", "cropped")
COMPONENT_CONFIDENCE = .9


def _certainty(logits):
    probability, identity = logits.softmax(-1).max(-1)
    return int(identity), float(probability)


@torch.no_grad()
def decode_components(components):
    """The learned queue/hold head as a `Queue` and an `Icon`, refusals included.

    Every slot keeps its own status: `observed` names the piece above
    `COMPONENT_CONFIDENCE`, `untyped` says a piece is there but was not named,
    `unknown`/`cropped` say the slot was not resolved, and an absent or unread
    panel is `absent`/`unknown` with no items. The hold distinguishes `empty`
    from `absent` and `unknown` the same way. No slot is filled from a guess, and
    no panel is given a length the image did not show.
    """
    tokens = components["queue_tokens"][0]
    slots = components["queue_slot_status"][0]
    capacity = int(tokens.shape[0])-1
    status = COMPONENT_QUEUE_STATUSES[_certainty(components["queue_status"][0])[0]]
    if status != "visible":
        return Queue((), status, False, False), _hold_icon(components)
    items = []
    ended = False
    # The head emits one token per slot plus a final end-of-queue token, so the last
    # position answers "is this the end" and never holds an item.
    for index in range(capacity+1):
        identity, probability = _certainty(tokens[index])
        if identity == len(COMPONENT_PIECES):
            ended = True
            break
        if index == capacity:
            break
        slot = COMPONENT_SLOT_STATUSES[_certainty(slots[index])[0]]
        if slot != "observed":
            items.append(Icon(slot))
        elif probability < COMPONENT_CONFIDENCE:
            items.append(Icon("untyped"))
        else:
            items.append(Icon("observed", COMPONENT_PIECES[identity]))
    start, end = (bool(value) for value in components["queue_anchors"][0] > 0)
    return Queue(tuple(items), "visible", end and ended, start), _hold_icon(components)


def _hold_icon(components) -> Icon:
    """The hold's own status; its piece only above the same bar, always as `untyped`."""
    status = COMPONENT_HOLD_STATUSES[_certainty(components["hold_status"][0])[0]]
    if status != "observed":
        return Icon(status)
    identity, probability = _certainty(components["hold_piece"][0])
    return (Icon("observed", COMPONENT_PIECES[identity]) if probability >= COMPONENT_CONFIDENCE
            else Icon("untyped"))


@torch.no_grad()
def decode_partial(output, prepared, *, model_id, components_admitted=False, panel=None):
    """Deterministic serialization only; no game-playability repairs or acceptance.

    `components_admitted` is the artifact's own declaration that its panel read was
    measured and may name a slot. Without it the panels stay `unknown`, because a read
    that was never measured cannot turn a logit into an observation. `panel` is that
    read's own output - the learned panel reader's queue and hold, from the image - and
    it is preferred over the model's optional joint component head when both exist.
    """
    columns, rows = 10, 20
    geometry, registered, cell_visible = cell_frame(output, prepared)
    factors = torch.tensor([prepared.padded_size[0]/prepared.scale_x, prepared.padded_size[1]/prepared.scale_y])
    source_geometry = geometry*factors
    lattice = Lattice(*(tuple(vector.tolist()) for vector in source_geometry)) if registered else None
    occupancy = output["occupancy"][0].detach().cpu()
    visibility = output["observability"][0].detach().cpu()
    probabilities = output["semantic"][0].detach().cpu().softmax(-1)
    board_rows = []
    for r in range(rows):
        line = []
        for c in range(columns):
            if not registered or not bool(cell_visible[r, c]) or not bool(visibility[r, c] > 0):
                line.append(Cell(None, visibility="hidden"))
                continue
            occupied = bool(occupancy[r, c] > 0)
            certainty, type_index = probabilities[r, c].max(-1)
            semantic = TYPE_NAMES[int(type_index)] if occupied and float(certainty) >= .5 else None
            line.append(Cell(occupied, semantic))
        board_rows.append(tuple(line))

    def layer(index):
        if not registered or not bool(output["layer_known"][0, index] > 0):
            return FallingPiece("unknown")
        identity = int(output["layer_type"][0, index].argmax())
        if identity == 0:
            if index == 0 and not bool(cell_visible.all()):
                return FallingPiece("unknown")
            return FallingPiece("absent")
        piece = PIECE_NAMES[identity-1]
        rotations = output["pose_rotation"][0, index].detach().cpu().log_softmax(-1)
        column_scores = output["pose_column"][0, index].detach().cpu().log_softmax(-1)
        row_scores = output["pose_row"][0, index].detach().cpu().log_softmax(-1)
        candidates = []
        for rotation in range(4):
            shape = rotated_shape(piece, rotation)
            for r in range(26-max(rr for _, rr in shape)):
                for c in range(10-max(cc for cc, _ in shape)):
                    score = float(rotations[rotation]+row_scores[r]+column_scores[c])
                    candidates.append((score, rotation, c, r, shape))
        _, _, c, r, shape = max(candidates, key=lambda item: item[0])
        cells = tuple((c+cc, r+rr) for cc, rr in shape)
        if not all(bool(cell_visible[rr, cc]) for cc, rr in cells):
            return FallingPiece("unknown")
        return FallingPiece("observed", piece, cells)

    components = panel if (panel is not None and components_admitted) else (
        output["components"] if "components" in output and components_admitted else None)
    queue, hold = (decode_components(components) if components is not None
                   else (Queue((), "unknown", False, False), Icon("unknown")))
    return VisionState(Board(tuple(board_rows), lattice), layer(0), layer(1),
                       queue, hold, "needs_review",
                       producer="TetrisStateNet-M3-uncalibrated" if "components" in output else "TetrisStateNet-M2-uncalibrated", model_id=model_id)


# A frame above this many pixels is reduced to `WORKING_SIDE` before it is read.
MAX_WORKING_PIXELS = 8_000_000
WORKING_SIDE = 2560


def _rescale_lattice(lattice, sx, sy):
    return Lattice(*((x*sx, y*sy) for x, y in (lattice.origin, lattice.u, lattice.v)))


class ImageParser:
    """One-image API around an owned M2 artifact; never returns accepted."""
    def __init__(self, model, record, path=None):
        self.model = model.cpu().eval()
        self.record = record
        self.max_side = record.get("metadata", {}).get("arguments", {}).get("max_side", 960)
        self.clean_read = True
        # A read the artifact does not declare as measured may not name a panel slot.
        # `admitted` is set only with the fit's own measurement behind it, so the default
        # keeps every existing artifact reporting the panels `unknown`. The optional
        # `panel-reader/` artifact beside the checkpoint is that measured read.
        self.panel = find_panel_reader(path) if path is not None else None
        self.component_read = ("admitted" if self.panel is not None and self.panel.admitted
                               else record.get("metadata", {}).get("component_read", "uncalibrated"))

    @classmethod
    def from_checkpoint(cls, path: str | Path):
        model, record = load_checkpoint(path)
        return cls(model, record, path)

    @torch.no_grad()
    def panels(self, output, prepared):
        """The learned panel read at the frame this pass sampled, or `None`.

        The crop geometry is the read's own predicted lattice, the same frame the board
        columns are sampled on, so the panels and the board cannot describe two frames.
        """
        if self.panel is None:
            return None
        geometry = cell_frame(output, prepared)[0]
        return self.panel.read(prepared, geometry)

    @torch.no_grad()
    def parse_image_with_confidence(self, image, lattice=None):
        """Read one image and return `(state, confidence)` with the calibrated clean verdict.

        A 4K or larger screenshot is read on a reduced copy, and every lattice stays in the
        source image's own pixels on the way in and out.
        """
        width, height = image.size
        if width*height > MAX_WORKING_PIXELS:
            factor = min(1., WORKING_SIDE/max(width, height))
            size = (max(1, round(width*factor)), max(1, round(height*factor)))
            sx, sy = size[0]/width, size[1]/height
            state, confidence = self._parse_working_image(
                image.resize(size, Image.Resampling.LANCZOS),
                None if lattice is None else _rescale_lattice(lattice, sx, sy))
            if state.board is not None and state.board.lattice is not None:
                state = replace(state, board=replace(
                    state.board, lattice=_rescale_lattice(state.board.lattice, 1/sx, 1/sy)))
            return state, confidence
        return self._parse_working_image(image, lattice)

    @torch.no_grad()
    def _parse_working_image(self, image, lattice=None):
        fallback_reason = "learned-read-uncalibrated"
        if lattice is None and getattr(self, "clean_read", True):
            # A clean screenshot has a structural read; its calibrated confidence decides whether
            # the frame is inside the validated envelope or must be reported uncertain/refused.
            from .clean import read_clean
            clean_state, clean_info = read_clean(image)
            if clean_state is not None:
                # A board-only structural read is used for tightly cropped or lightly padded
                # real frames; a synthetic frame with a very wide empty right margin keeps the
                # learned read so its cell type semantics are not replaced by a bare occupancy grid.
                features = clean_info.get("features") or {}
                wide_margin = (bool(clean_info.get("board_only"))
                               and float(features.get("right_room_cells", 0.0)) > 8.0)
                if not wide_margin:
                    confidence = evaluate_confidence(features)
                    return replace(clean_state, model_id=self.record["weights_sha256"]), confidence
                fallback_reason = "learned-read-uncalibrated"
            else:
                fallback_reason = "no-clean-lattice"
        prepared = prepare_image(image, max_side=self.max_side)
        if not bool(prepared.valid.any()):
            state = VisionState(None, FallingPiece("unknown"), FallingPiece("unknown"),
                                Queue((), "unknown", False, False), Icon("unknown"), "unsupported",
                                producer="TetrisStateNet-M2-uncalibrated", model_id=self.record["weights_sha256"])
            return state, evaluate_confidence(None, fallback_reason)
        output = run_model(self.model, prepared,
                           None if lattice is None else granted_tensor(lattice, prepared))
        state = decode_partial(output, prepared, model_id=self.record["weights_sha256"],
                               components_admitted=self.component_read == "admitted",
                               panel=self.panels(output, prepared))
        return state, evaluate_confidence(None, fallback_reason)

    @torch.no_grad()
    def parse_image(self, image, lattice=None):
        """Read one image, optionally at a granted lattice in source-image pixels.

        A granted `Lattice` is converted to the prepared image's own boundaries and handed to the
        model, so the read samples the frame it is told instead of the frame it predicts.  That is
        the only difference: the weights, the threshold and the document are unchanged, and the
        returned document carries the granted lattice, so what was sampled is verifiable.
        """
        return self.parse_image_with_confidence(image, lattice=lattice)[0]


@torch.no_grad()
def read_cells(parser, image, lattice=None):
    """One read pass's document and per-cell logits, from the same forward pass."""
    prepared = prepare_image(image, max_side=parser.max_side)
    if not bool(prepared.valid.any()):
        return None, None
    output = run_model(parser.model, prepared,
                       None if lattice is None else granted_tensor(lattice, prepared))
    panel = parser.panels(output, prepared) if hasattr(parser, "panels") else None
    return (decode_partial(output, prepared, model_id=parser.record["weights_sha256"],
                           components_admitted=getattr(parser, "component_read", "uncalibrated") == "admitted",
                           panel=panel),
            cell_read(output, prepared))


def run_model(model, prepared, granted=None):
    """The final-stage output, through the pixel-only path unless a frame was granted.

    One helper so the read cannot drift from the declaration: with no frame this is exactly
    `model(pixels, valid)`, and a frame goes through the separately named `forward_at_frame`.
    """
    if granted is None:
        return model(prepared.pixels[None], prepared.valid[None])["final"]
    return model.forward_at_frame(prepared.pixels[None], prepared.valid[None], granted)["final"]


@torch.no_grad()
def occupancy_at_frame(parser, image, lattice=None):
    """The per-cell read at a frame, with no document built around it.

    A head study needs the logits, the footprint decision and the frame those cells were sampled on,
    and nothing a document adds: the semantic head, the pose decoders, the review contract.  Reading
    through this entry keeps the head and the frame in one place (`run_model` -> `cell_read` -> the
    same `cell_frame` geometry), so a caller cannot score cells at one frame while reporting another,
    and it builds no document it would discard.

    `lattice` is a `Lattice` in source-image pixels, exactly as `parse_image` takes it.  The returned
    `lattice` is the frame the samples were placed on, so a measurement can state it rather than
    assume it.
    """
    prepared = prepare_image(image, max_side=parser.max_side)
    if not bool(prepared.valid.any()):
        return None
    output = run_model(parser.model, prepared,
                       None if lattice is None else granted_tensor(lattice, prepared))
    cells = cell_read(output, prepared)
    factors = torch.tensor([prepared.padded_size[0]/prepared.scale_x,
                            prepared.padded_size[1]/prepared.scale_y])
    source = output["lattice"][0].detach().cpu()*factors
    cells["lattice"] = Lattice(*(tuple(vector.tolist()) for vector in source)) \
        if cells["registered"] else None
    return cells


def granted_tensor(lattice, prepared):
    """A source-pixel `Lattice` in the prepared image's padded boundaries, as the model takes it.

    The document multiplies the model's geometry by `padded/scale` to report source pixels, so this
    divides by the same factor: the composition is the identity, and a granted frame round-trips.
    """
    if not isinstance(lattice, Lattice):
        raise ValueError("a granted lattice is a Lattice in source-image pixels")
    factors = torch.tensor([prepared.padded_size[0]/prepared.scale_x,
                            prepared.padded_size[1]/prepared.scale_y], dtype=torch.float32)
    vectors = torch.tensor([lattice.origin, lattice.u, lattice.v], dtype=torch.float32)/factors
    if not bool(torch.isfinite(vectors).all()):
        raise ValueError("a granted lattice must be finite")
    return vectors[None]
