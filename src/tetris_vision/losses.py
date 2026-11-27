"""Image-supported M2 targets. Unknown values never become negative labels."""
import torch
from torch.nn import functional as F

from .shapes import normalize, rotated_shape
from .state import check

TYPE_NAMES = tuple("IOTSZJLG")
PIECE_NAMES = tuple("IOTSZJL")


# The reader's own label floor, in prepared pixels: a board whose cell band is narrower than this
# carries no known cell at all, so `targets_for` marks none of it readable.  The read population
# (V-234) and the training stream (V-236) both admit by this one number.
READ_CELL_FLOOR_PX = 10


def targets_for(state, prepared, *, component_capacity=0, layer_evidence=False):
    check(state.board is None or (state.board.width == 10 and state.board.height == 20),
          "M2 target capacity is one 10x20 board")
    width, height = prepared.padded_size
    occupied = torch.zeros((20, 10))
    known = torch.zeros((20, 10), dtype=torch.bool)
    semantic = torch.zeros((20, 10), dtype=torch.long)
    typed = torch.zeros((20, 10), dtype=torch.bool)
    lattice = torch.tensor([[0., 1.], [.1, 0.], [0., -.05]])
    registered = state.board is not None and state.board.lattice is not None and bool(prepared.valid.any())
    readable_scale = False
    if registered:
        geometry = state.board.lattice.transformed(prepared.scale_x, prepared.scale_y)
        lattice = torch.tensor([geometry.origin, geometry.u, geometry.v])/torch.tensor([width, height])
        readable_scale = min(sum(x*x for x in geometry.u)**.5, sum(x*x for x in geometry.v)**.5) >= READ_CELL_FLOOR_PX
        cell_valid = torch.ones((20, 10), dtype=torch.bool)
        # Account for source PNG transparency as well as letterbox padding. This
        # mask is based on target geometry; predicted geometry cannot hide loss.
        offsets = ((-.35, -.35), (0., -.35), (.35, -.35), (-.35, 0.), (0., 0.), (.35, 0.),
                   (-.35, .35), (0., .35), (.35, .35))
        grid = []
        for r in range(20):
            for c in range(10):
                points = []
                for dx, dy in offsets:
                    points.append([2*(geometry.origin[0]+(c+.5+dx)*geometry.u[0]+(r+.5+dy)*geometry.v[0])/width-1,
                                   2*(geometry.origin[1]+(c+.5+dx)*geometry.u[1]+(r+.5+dy)*geometry.v[1])/height-1])
                grid.append(points)
        coverage = F.grid_sample(prepared.valid[None].float(), torch.tensor([grid]), align_corners=False)
        cell_valid = (coverage[0, 0].min(-1).values >= .99).reshape(20, 10)
        for r, row in enumerate(state.board.rows):
            for c, cell in enumerate(row):
                if readable_scale and bool(cell_valid[r, c]) and cell.occupied is not None:
                    occupied[r, c], known[r, c] = float(cell.occupied), True
                    if cell.occupied and cell.semantic is not None:
                        semantic[r, c], typed[r, c] = TYPE_NAMES.index(cell.semantic), True
    layer_type = torch.zeros(2, dtype=torch.long)
    layer_known = torch.zeros(2, dtype=torch.bool)
    pose_known = torch.zeros(2, dtype=torch.bool)
    column = torch.zeros(2, dtype=torch.long)
    row = torch.zeros(2, dtype=torch.long)
    rotations = torch.zeros((2, 4), dtype=torch.bool)
    for index, layer in enumerate((state.active, state.ghost)):
        if not registered or not readable_scale or layer.status not in {"observed", "absent"}:
            continue
        layer_known[index] = True
        if layer.status == "absent" and not bool(prepared.valid[:, :prepared.resized_size[1], :prepared.resized_size[0]].all()):
            layer_known[index] = False
            continue
        if layer.status == "observed":
            left, bottom = min(c for c, _ in layer.cells), min(r for _, r in layer.cells)
            if not (0 <= left < 10 and 0 <= bottom < 26):
                layer_known[index] = False
                continue
            layer_grid = [[[2*(geometry.origin[0]+(c+.5+dx)*geometry.u[0]+(r+.5+dy)*geometry.v[0])/width-1,
                            2*(geometry.origin[1]+(c+.5+dx)*geometry.u[1]+(r+.5+dy)*geometry.v[1])/height-1]
                           for dx, dy in offsets] for c, r in layer.cells]
            coverage = F.grid_sample(prepared.valid[None].float(), torch.tensor([layer_grid]), align_corners=False)
            if not bool((coverage >= .99).all()):
                layer_known[index] = False
                continue
            layer_type[index] = 1+PIECE_NAMES.index(layer.piece)
            column[index], row[index], pose_known[index] = left, bottom, True
            rotations[index] = torch.tensor([normalize(layer.cells) == rotated_shape(layer.piece, rotation)
                                              for rotation in range(4)])
    result = {key: value.unsqueeze(0) for key, value in {
        "lattice": lattice, "registered": torch.tensor(registered),
        "occupied": occupied, "known": known, "semantic": semantic, "typed": typed,
        "layer_type": layer_type, "layer_known": layer_known, "pose_known": pose_known,
        "column": column, "row": row, "rotations": rotations}.items()}
    check(type(layer_evidence) is bool, "layer evidence target option must be boolean")
    if layer_evidence:
        from .layer_evidence import dense_targets
        # Image support is independent of whether locked occupancy is certain.
        support = cell_valid if registered and readable_scale else torch.zeros_like(known)
        result["layer_cells"] = dense_targets(state, result, support[None])
    check(type(component_capacity) is int and 0 <= component_capacity <= 64, "bounded optional component target capacity required")
    if component_capacity:
        # Source Icon fields have no pixel support geometry. Until a resized
        # component observer exists, refuse altered/invalid source evidence.
        check(prepared.source_size == prepared.resized_size and
              bool(prepared.valid[:, :prepared.resized_size[1], :prepared.resized_size[0]].all()),
              "M3 component targets require unchanged fully valid source pixels")
        from .components import component_tensors
        result["components"] = component_tensors([state], capacity=component_capacity)
    return result


def masked_mean(value, mask):
    return (value*mask).sum()/mask.sum().clamp_min(1)


def balanced_occupancy(logits, target, mask, positive_weight=1):
    """Per-image class-balanced cell error; ``positive_weight`` is the class budget.

    The weight multiplies only the occupied-cell mean and the divisor grows with it, so
    the term's total magnitude is unchanged. This moves the per-cell decision; it is not
    another scale on the whole term (that lever is closed).
    """
    errors = F.binary_cross_entropy_with_logits(logits, target, reduction="none")
    positive, negative = mask & (target == 1), mask & (target == 0)
    positive_count, negative_count = positive.sum((1, 2)), negative.sum((1, 2))
    if positive_weight == DATA_DERIVED_BUDGET:
        positive_weight = (negative_count.float()/positive_count.clamp_min(1).float()
                           ).clamp(.1, 10.)
    per_image = ((positive_weight*(errors*positive).sum((1, 2))/positive_count.clamp_min(1))+
                 (errors*negative).sum((1, 2))/negative_count.clamp_min(1))
    per_image = per_image/(positive_weight*(positive_count > 0).float()+
                           (negative_count > 0).float()).clamp_min(1)
    return masked_mean(per_image, mask.any((1, 2)))


def geometry_error(predicted, target):
    # Four boundary anchors and all 200 centers, measured in source cell units.
    row, column = torch.meshgrid(torch.arange(20, device=predicted.device),
                                torch.arange(10, device=predicted.device), indexing="ij")
    centers = torch.stack((column+.5, row+.5), -1).reshape(-1, 2)
    anchors = torch.tensor([[0., 0.], [10., 0.], [0., 20.], [10., 20.]], device=predicted.device)
    coordinates = torch.cat((centers, anchors)).to(predicted.dtype)
    def points(lattice):
        return lattice[:, None, 0]+coordinates[None, :, :1]*lattice[:, None, 1]+coordinates[None, :, 1:]*lattice[:, None, 2]
    spacing = torch.stack((target[:, 1].norm(dim=-1), target[:, 2].norm(dim=-1)), -1).clamp_min(1e-6)
    return (points(predicted)-points(target))/spacing[:, None]


# Declared structural scale for the fit-gate lever, and its admission join. One tuple so
# the driver, the loss and the admission gate cannot disagree (V-052).
OCCUPANCY_FACTORS = (1, 4)


def require_occupancy_detail(detail, summary):
    """One declaration of the admission join for the precision detail tap."""
    if (detail not in (0, 1) or
            summary.get("arguments", {}).get("occupancy_detail", 0) != detail or
            summary.get("recovery_contract", {}).get("occupancy_detail", 0) != detail):
        raise ValueError("occupancy detail differs from resource admission")


def require_occupancy_detail_stencil(stencil, summary):
    """One declaration of the admission join for the 2x2 in-cell detail stencil."""
    if (type(stencil) is not int or stencil not in (0, 1) or
            summary.get("arguments", {}).get("occupancy_detail_stencil", 0) != stencil or
            summary.get("recovery_contract", {}).get("occupancy_detail_stencil", 0) != stencil):
        raise ValueError("occupancy detail stencil differs from resource admission")


def require_occupancy_deform(deform, summary):
    """One declaration of the admission join for the per-cell registration lever."""
    if (type(deform) is not int or deform not in (0, 1, 2, 3) or
            summary.get("arguments", {}).get("occupancy_deform", 0) != deform or
            summary.get("recovery_contract", {}).get("occupancy_deform", 0) != deform):
        raise ValueError("occupancy deform differs from resource admission")


# Declared placed-target lever: 0 is the published objective; 1 supervises the displacement the
# detail tap applies against the displacement that would put each cell's sample on the cell it
# should have read, derived from the target lattice. The weight is the auxiliary-term scale the
# semantic, visibility and pose heads already use, declared before any receipt: the term reports
# where a sample belongs and must not be able to dominate the published objective.
OCCUPANCY_PLACED_WEIGHTS = (0, 1)
PLACED_TARGET_WEIGHT = .25


def require_occupancy_placed(value, summary):
    """One declaration of the admission join for the placed-target lever."""
    if (type(value) is not int or value not in OCCUPANCY_PLACED_WEIGHTS or
            summary.get("arguments", {}).get("occupancy_placed", 0) != value or
            summary.get("recovery_contract", {}).get("occupancy_placed", 0) != value):
        raise ValueError("occupancy placed differs from resource admission")


OCCUPANCY_COLUMN_ARMS = (0, 1)
OCCUPANCY_OFFSET_ROWS = (-2, -1, 0, 1, 2)
OCCUPANCY_NORMALISE_ARMS = (0, 1)
OCCUPANCY_MARGIN_HINGE_ARMS = (0, 1)
# Declared before any receipt (docs/M9_SUPERVISED_MARGIN.md), and not searched afterwards: one logit of
# separation between the board's lowest occupied cell and its highest empty cell, at half the weight of
# the occupancy likelihood term (factor 4), so the term shapes the boundary without dominating the fit.
MARGIN_HINGE_MARGIN = 1.0
MARGIN_HINGE_WEIGHT = .5
OCCUPANCY_ANCHOR_ARMS = (0, 1)
# Declared before any receipt (docs/M10_SUPERVISED_ANCHOR.md) and not searched afterwards: the same one-logit
# margin as the hinge, anchored to zero on both sides, at the same half-occupancy weight. The margin is a unit of
# the read's own scale; it is not a threshold and does not move.
ANCHOR_MARGIN = 1.0
ANCHOR_WEIGHT = .5
OCCUPANCY_QUANTILE_ANCHOR_ARMS = (0, 1)
# Declared before any receipt (docs/M11_QUANTILE_ANCHOR.md) and not searched afterwards: the same margin, the
# same weight and therefore the same scale as the M10 extremal anchor, with only the statistic changed from the
# board's extreme cells to its within-class quantiles. `linear` is PyTorch's h=(n-1)q interpolation on the
# sorted class logits, so the value is a real logit of that board and not an extrapolation.
ANCHOR_OCCUPIED_QUANTILE = .10
ANCHOR_EMPTY_QUANTILE = .90
QUANTILE_INTERPOLATION = "linear"
OCCUPANCY_DENSE_HINGE_ARMS = (0, 1)
# Declared before any receipt (docs/M12_DENSE_HINGE.md) and not searched afterwards: the same margin and weight as
# M9/M10/M11, with the class balance fixed at one half each. The balance is a *class* weight, not a frequency
# weight - it reads nothing about how many cells carry each label, and it is what stops the 4,933 empty cells from
# outvoting the 667 occupied ones inside a term that charges every cell.
DENSE_OCCUPIED_BALANCE = .5
DENSE_EMPTY_BALANCE = .5
OCCUPANCY_MIDPOINT_ARMS = (0, 1)
# Declared distribution-shaping weight (M32): the occupancy term's own scale is ~0.5, so a unit
# weight on the per-board mass charge is comparable to it and is fixed rather than tuned.
MASS_WEIGHT = 1.0
OCCUPANCY_MASS_ARMS = (0, 1)
# Declared before any receipt (docs/M13_MIDPOINT_ANCHOR.md) and not searched afterwards: the target location is the
# boundary a consumer applies, so it has no margin to tune - a nonzero target would be a separation claim, and
# separation is the published objective's job. The class balance is equal class weight, never a cell count.
MIDPOINT_TARGET = 0.0
MIDPOINT_OCCUPIED_BALANCE = .5
MIDPOINT_EMPTY_BALANCE = .5


def require_occupancy_offset_rows(value, summary):
    """One declaration of the admission join for the declared sampling offset."""
    if (type(value) is not int or value not in OCCUPANCY_OFFSET_ROWS or
            summary.get("arguments", {}).get("occupancy_offset_rows", 0) != value or
            summary.get("recovery_contract", {}).get("occupancy_offset_rows", 0) != value):
        raise ValueError("occupancy offset rows differs from resource admission")


def require_occupancy_midpoint(value, summary):
    """One declaration of the admission join for the midpoint anchor."""
    if (type(value) is not int or value not in OCCUPANCY_MIDPOINT_ARMS or
            summary.get("arguments", {}).get("occupancy_midpoint", 0) != value or
            summary.get("recovery_contract", {}).get("occupancy_midpoint", 0) != value):
        raise ValueError("occupancy midpoint differs from resource admission")


def require_occupancy_dense_hinge(value, summary):
    """One declaration of the admission join for the dense class-balanced hinge."""
    if (type(value) is not int or value not in OCCUPANCY_DENSE_HINGE_ARMS or
            summary.get("arguments", {}).get("occupancy_dense_hinge", 0) != value or
            summary.get("recovery_contract", {}).get("occupancy_dense_hinge", 0) != value):
        raise ValueError("occupancy dense hinge differs from resource admission")


def require_occupancy_quantile_anchor(value, summary):
    """One declaration of the admission join for the quantile-anchored margin."""
    if (type(value) is not int or value not in OCCUPANCY_QUANTILE_ANCHOR_ARMS or
            summary.get("arguments", {}).get("occupancy_quantile_anchor", 0) != value or
            summary.get("recovery_contract", {}).get("occupancy_quantile_anchor", 0) != value):
        raise ValueError("occupancy quantile anchor differs from resource admission")


def require_occupancy_anchor(value, summary):
    """One declaration of the admission join for the supervised two-sided anchor."""
    if (type(value) is not int or value not in OCCUPANCY_ANCHOR_ARMS or
            summary.get("arguments", {}).get("occupancy_anchor", 0) != value or
            summary.get("recovery_contract", {}).get("occupancy_anchor", 0) != value):
        raise ValueError("occupancy anchor differs from resource admission")


def require_occupancy_margin_hinge(value, summary):
    """One declaration of the admission join for the supervised margin."""
    if (type(value) is not int or value not in OCCUPANCY_MARGIN_HINGE_ARMS or
            summary.get("arguments", {}).get("occupancy_margin_hinge", 0) != value or
            summary.get("recovery_contract", {}).get("occupancy_margin_hinge", 0) != value):
        raise ValueError("occupancy margin hinge differs from resource admission")


def require_occupancy_centre(value, summary):
    """One declaration of the admission join for the structurally centred read."""
    if (type(value) is not int or value not in (0, 1) or
            summary.get("arguments", {}).get("occupancy_centre", 0) != value or
            summary.get("recovery_contract", {}).get("occupancy_centre", 0) != value or
            summary.get("config", {}).get("occupancy_centre", 0) != value):
        raise ValueError("occupancy centre differs from resource admission")


def require_occupancy_stack_monotone(value, summary):
    """One declaration of the admission join for the monotone per-column read."""
    if (type(value) is not int or value not in (0, 1) or
            summary.get("arguments", {}).get("occupancy_stack_monotone", 0) != value or
            summary.get("recovery_contract", {}).get("occupancy_stack_monotone", 0) != value or
            summary.get("config", {}).get("occupancy_stack_monotone", 0) != value):
        raise ValueError("occupancy stack monotone differs from resource admission")


def require_occupancy_crossing_threshold(value, summary):
    """One declaration of the admission join for the per-board crossing decision rule."""
    if (type(value) is not int or value not in (0, 1) or
            summary.get("arguments", {}).get("occupancy_crossing_threshold", 0) != value or
            summary.get("recovery_contract", {}).get("occupancy_crossing_threshold", 0) != value or
            summary.get("config", {}).get("occupancy_crossing_threshold", 0) != value):
        raise ValueError("occupancy crossing threshold differs from resource admission")


def require_occupancy_skyline_recovery(value, summary):
    """One declaration of the admission join for the joint skyline decision."""
    if (type(value) is not int or value not in (0, 1) or
            summary.get("arguments", {}).get("occupancy_skyline_recovery", 0) != value or
            summary.get("recovery_contract", {}).get("occupancy_skyline_recovery", 0) != value or
            summary.get("config", {}).get("occupancy_skyline_recovery", 0) != value):
        raise ValueError("occupancy skyline recovery differs from resource admission")


def require_occupancy_tap_span(value, summary):
    """One declaration of the admission join for the declared row-span tap geometry."""
    if (type(value) is not int or value not in (0, 1) or
            summary.get("arguments", {}).get("occupancy_tap_span", 0) != value or
            summary.get("recovery_contract", {}).get("occupancy_tap_span", 0) != value or
            summary.get("config", {}).get("occupancy_tap_span", 0) != value):
        raise ValueError("occupancy tap span differs from resource admission")


def require_occupancy_normalise(value, summary):
    """One declaration of the admission join for the declared output parameterisation."""
    if (type(value) is not int or value not in OCCUPANCY_NORMALISE_ARMS or
            summary.get("arguments", {}).get("occupancy_normalise", 0) != value or
            summary.get("recovery_contract", {}).get("occupancy_normalise", 0) != value):
        raise ValueError("occupancy normalise differs from resource admission")


CELL_EVIDENCE_ARMS = (0, 1)


def require_cell_evidence(value, summary):
    """One declaration of the admission join for the local-evidence read path (EXP-078)."""
    if (type(value) is not int or value not in CELL_EVIDENCE_ARMS or
            summary.get("arguments", {}).get("cell_evidence", 0) != value or
            summary.get("recovery_contract", {}).get("cell_evidence", 0) != value):
        raise ValueError("cell evidence differs from resource admission")


def require_occupancy_column(value, summary):
    """One declaration of the admission join for the column read-out lever."""
    if (type(value) is not int or value not in OCCUPANCY_COLUMN_ARMS or
            summary.get("arguments", {}).get("occupancy_column", 0) != value or
            summary.get("recovery_contract", {}).get("occupancy_column", 0) != value):
        raise ValueError("occupancy column differs from resource admission")


def placed_target_displacement(lattice, target_lattice, rows, columns, reach):
    """Per-cell displacement, in cells, from where the tap samples to where it should sample.

    The target is the *target lattice's* cell of the same index, so this is information the
    occupancy labels alone cannot carry: it says which cell the tap should have read, not what
    that cell contains. Both latices are detached - the box is supervised by the geometry term,
    and this term must only ever move the field. Targets are clipped to the arm's own reach, so a
    lattice that is further away than the field can move does not ask for an impossible sample.
    """
    device = lattice.device
    row, column = torch.meshgrid(torch.arange(rows, device=device),
                                 torch.arange(columns, device=device), indexing="ij")
    coordinates = torch.stack((column+.5, row+.5), -1).reshape(1, rows*columns, 1, 2).to(lattice.dtype)

    def points(basis):
        return (basis.detach()[:, None, None, 0]+coordinates[..., :1]*basis.detach()[:, None, None, 1]
                +coordinates[..., 1:]*basis.detach()[:, None, None, 2])

    delta = points(target_lattice)-points(lattice)
    basis = lattice.detach()[:, None, 1:]
    u, v = basis[..., 0, :], basis[..., 1, :]
    determinant = u[..., 0]*v[..., 1]-u[..., 1]*v[..., 0]
    determinant = torch.where(determinant.abs() < 1e-6, torch.full_like(determinant, 1e-6),
                              determinant)
    # The basis is applied to the target-minus-predicted *difference*, so these are already the
    # displacement in cells along each axis: no cell index is subtracted (unlike an absolute
    # position, which would carry the cell's own column and row).
    along_u = ((delta[..., 0]*v[..., 1]-delta[..., 1]*v[..., 0])/determinant).squeeze(-1)
    along_v = ((u[..., 0]*delta[..., 1]-u[..., 1]*delta[..., 0])/determinant).squeeze(-1)
    displacement = torch.stack((along_u, along_v), -1)
    return displacement.clamp(-reach, reach)


def placed_displacement_term(output, target, reach=None):
    """Masked smooth-L1 between the applied field and the placed-target displacement."""
    if reach is None:
        from .model import DEFORM_REACH
        reach = DEFORM_REACH
    offsets = output.get("occupancy_deform_offsets")
    if offsets is None:
        raise ValueError("the placed-target term needs the deformation field the tap applied")
    rows, columns = (int(value) for value in target["occupied"].shape[-2:])
    total = int(offsets.shape[1])
    if columns <= 0 or total % columns:
        raise ValueError("the applied field does not cover a rectangular cell grid")
    produced = total//columns
    if produced < rows:
        raise ValueError("the applied field cannot cover the labelled board")
    field = offsets.reshape(offsets.shape[0], produced, columns, 2)[:, :rows]
    field = field.reshape(offsets.shape[0], rows*columns, 2)
    wanted = placed_target_displacement(output["lattice"], target["lattice"], rows, columns, reach)
    if wanted.shape != field.shape:
        raise ValueError("placed-target displacement and applied field differ in shape")
    error = F.smooth_l1_loss(field, wanted, reduction="none").mean(-1)
    known = target["known"][:, :rows].reshape(offsets.shape[0], -1).bool()
    return masked_mean(error, known)


def require_occupancy_resolution(resolution, summary):
    """One declaration of the admission join for the stride-1 resolution lever."""
    if (type(resolution) is not int or resolution not in (0, 1) or
            summary.get("arguments", {}).get("occupancy_resolution", 0) != resolution or
            summary.get("recovery_contract", {}).get("occupancy_resolution", 0) != resolution):
        raise ValueError("occupancy resolution differs from resource admission")


def require_occupancy_context(context, summary):
    """One declaration of the admission join for the occupancy representation lever."""
    if (context not in (0, 1) or
            summary.get("arguments", {}).get("occupancy_context", 0) != context or
            summary.get("recovery_contract", {}).get("occupancy_context", 0) != context):
        raise ValueError("occupancy context differs from resource admission")


def require_pixel_query_level(level, summary):
    """One declaration of the admission join for the pixel-query level freedom."""
    if (type(level) is not int or level not in (0, 1) or
            summary.get("arguments", {}).get("pixel_query_level", 0) != level or
            summary.get("recovery_contract", {}).get("pixel_query_level", 0) != level):
        raise ValueError("pixel query level differs from resource admission")


def require_occupancy_mass(value, summary):
    """One declaration of the admission join for the per-board mass match."""
    if (type(value) is not int or value not in OCCUPANCY_MASS_ARMS or
            summary.get("arguments", {}).get("occupancy_mass", 0) != value or
            summary.get("recovery_contract", {}).get("occupancy_mass", 0) != value):
        raise ValueError("occupancy mass differs from resource admission")


def require_occupancy_read_level(value, summary):
    """One declaration of the admission join for the board-defined read level."""
    if (type(value) is not int or value not in (0, 1) or
            summary.get("arguments", {}).get("occupancy_read_level", 0) != value or
            summary.get("recovery_contract", {}).get("occupancy_read_level", 0) != value):
        raise ValueError("occupancy read level differs from resource admission")


def require_occupancy_support_crossing(value, summary):
    """One declaration of the admission join for the support-defined crossing level."""
    if (type(value) is not int or value not in (0, 1) or
            summary.get("arguments", {}).get("occupancy_support_crossing", 0) != value or
            summary.get("recovery_contract", {}).get("occupancy_support_crossing", 0) != value):
        raise ValueError("occupancy support crossing differs from resource admission")


def require_occupancy_pixel_sole(value, summary):
    """One declaration of the admission join for the pixel-sole read."""
    if (type(value) is not int or value not in (0, 1) or
            summary.get("arguments", {}).get("occupancy_pixel_sole", 0) != value or
            summary.get("recovery_contract", {}).get("occupancy_pixel_sole", 0) != value):
        raise ValueError("occupancy pixel sole read differs from resource admission")


def require_occupancy_pixel_edge_gate(value, summary):
    """One declaration of the admission join for the edge-gated contrast read."""
    if (type(value) is not int or value not in (0, 1) or
            summary.get("arguments", {}).get("occupancy_pixel_edge_gate", 0) != value or
            summary.get("recovery_contract", {}).get("occupancy_pixel_edge_gate", 0) != value):
        raise ValueError("occupancy pixel edge gate differs from resource admission")


def require_occupancy_pixel_contrast(value, summary):
    """One declaration of the admission join for the interior-contrast read."""
    if (type(value) is not int or value not in (0, 1) or
            summary.get("arguments", {}).get("occupancy_pixel_contrast", 0) != value or
            summary.get("recovery_contract", {}).get("occupancy_pixel_contrast", 0) != value):
        raise ValueError("occupancy pixel contrast differs from resource admission")


def require_occupancy_pixel_edge(value, summary):
    """One declaration of the admission join for the pixel edge ring."""
    if (type(value) is not int or value not in (0, 1) or
            summary.get("arguments", {}).get("occupancy_pixel_edge", 0) != value or
            summary.get("recovery_contract", {}).get("occupancy_pixel_edge", 0) != value):
        raise ValueError("occupancy pixel edge differs from resource admission")


def require_occupancy_column_step_crossing(value, summary):
    """One declaration of the admission join for the per-column step crossing."""
    if (type(value) is not int or value not in (0, 1) or
            summary.get("arguments", {}).get("occupancy_column_step_crossing", 0) != value or
            summary.get("recovery_contract", {}).get("occupancy_column_step_crossing", 0) != value):
        raise ValueError("occupancy column step crossing differs from resource admission")


def require_occupancy_read_standardise(value, summary):
    """One declaration of the admission join for the label-free read standardisation."""
    if (type(value) is not int or value not in (0, 1) or
            summary.get("arguments", {}).get("occupancy_read_standardise", 0) != value or
            summary.get("recovery_contract", {}).get("occupancy_read_standardise", 0) != value):
        raise ValueError("occupancy read standardise differs from resource admission")


def require_occupancy_balance(value, summary):
    """One declaration of the admission join for the data-derived class balance."""
    if (type(value) is not int or value not in (0, 1) or
            summary.get("arguments", {}).get("occupancy_balance", 0) != value or
            summary.get("recovery_contract", {}).get("occupancy_balance", 0) != value):
        raise ValueError("occupancy balance differs from resource admission")


def require_occupancy_pixel_query(query, summary):
    """One declaration of the admission join for the per-cell pixel-statistics read-out."""
    if (type(query) is not int or query not in (0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15) or
            summary.get("arguments", {}).get("occupancy_pixel_query", 0) != query or
            summary.get("recovery_contract", {}).get("occupancy_pixel_query", 0) != query):
        raise ValueError("occupancy pixel query differs from resource admission")


def require_occupancy_factor(factor, summary):
    """One declaration of the admission join for the occupancy scale."""
    if (type(factor) is not int or factor not in OCCUPANCY_FACTORS or
            summary.get("arguments", {}).get("occupancy_factor", 1) != factor or
            summary.get("recovery_contract", {}).get("occupancy_factor", 1) != factor):
        raise ValueError("occupancy factor differs from resource admission")


# Declared class budget on occupied cells inside the balanced per-cell term, and its
# admission join. Unlike OCCUPANCY_FACTORS this changes the split between classes, not
# the term's total weight: the closed scale lever is never re-run through this name.
POSITIVE_CELL_WEIGHTS = (1, 4)
# Declared data-derived budget: each image's own prevalence ratio, clamped. It is an internal
# sentinel rather than a declared class budget, so it never widens the driver's choices; the
# admission join requires the matching `occupancy_balance` declaration instead.
DATA_DERIVED_BUDGET = -1


def require_positive_weight(weight, summary):
    """One declaration of the admission join for the occupancy class budget."""
    if weight == DATA_DERIVED_BUDGET:
        if (summary.get("arguments", {}).get("occupancy_balance") != 1 or
                summary.get("recovery_contract", {}).get("occupancy_balance") != 1):
            raise ValueError("data-derived budget without its declared balance")
        return
    if (type(weight) is not int or weight not in POSITIVE_CELL_WEIGHTS or
            summary.get("arguments", {}).get("occupancy_positive_weight", 1) != weight or
            summary.get("recovery_contract", {}).get("occupancy_positive_weight", 1) != weight):
        raise ValueError("occupancy positive weight differs from resource admission")


# Declared geometry-stage policy: 0 averages every stage's lattice error (published objective),
# 1 spends the geometry term on the final lattice only - the one the occupancy head reads.
GEOMETRY_STAGE_POLICIES = (0, 1)
LATTICE_SUPPORT_LEVERS = (0, 1)
LATTICE_RESIDUAL_LEVERS = (0, 1)
# 0 published, 1 the gated single channel, 2 the summed two-path read (M20: the free channel added to the
# lattice-sampled read under the declared envelope)
OCCUPANCY_LATTICE_FREE_LEVERS = (0, 1, 2)
LATTICE_BOARD_REFINE_LEVERS = (0, 1)
LATTICE_BOARD_REFINE_LEVERS = (0, 1)


def require_lattice_support(value, summary):
    """One declaration of the admission join for the box-origin support lever."""
    if (type(value) is not int or value not in LATTICE_SUPPORT_LEVERS or
            summary.get("arguments", {}).get("lattice_support", 0) != value or
            summary.get("recovery_contract", {}).get("lattice_support", 0) != value):
        raise ValueError("lattice support differs from resource admission")


# Declared box-extent lever: 0 is the published objective; 1 adds a relative log-scale term on the
# final lattice - the axis-resolved quantity the placement probe reports as L1/L2.
BOX_EXTENT_WEIGHTS = (0.0, 1.0)


def require_box_extent_weight(weight, summary):
    """One declaration of the admission join for the box-extent supervision lever."""
    if (type(weight) is not float or weight not in BOX_EXTENT_WEIGHTS or
            summary.get("arguments", {}).get("box_extent_weight", 0.0) != weight or
            summary.get("recovery_contract", {}).get("box_extent_weight", 0.0) != weight):
        raise ValueError("box extent weight differs from resource admission")


def extent_error(lattice, target):
    """Relative log-scale error of the lattice basis per axis, in nats: shape [batch, 2]."""
    predicted = torch.stack((lattice[:, 1].norm(dim=-1), lattice[:, 2].norm(dim=-1)), -1).clamp_min(1e-6)
    reference = torch.stack((target[:, 1].norm(dim=-1), target[:, 2].norm(dim=-1)), -1).clamp_min(1e-6)
    return torch.log(predicted/reference)


# Declared geometry-capacity lever: 0 is the published objective; 1 adds a boundary support-anchor
# geometry term on the final lattice. The published geometry mean dilutes the four boundary anchors
# into 200 interior centers - they carry 1/51 of it - so the box is weakly pinned exactly where it is
# read. This term spends weight 1.0, the geometry term's own weight, on the eight boundary support
# anchors.
SUPPORT_ANCHOR_WEIGHTS = (0.0, 1.0)
SUPPORT_ANCHORS = ((0., 0.), (5., 0.), (10., 0.), (0., 10.), (10., 10.),
                   (0., 20.), (5., 20.), (10., 20.))


def support_anchor_error(lattice, target):
    """Normalized error of the eight boundary support anchors, shape [batch, 8, 2]."""
    coordinates = torch.tensor(SUPPORT_ANCHORS, device=lattice.device, dtype=lattice.dtype)

    def points(basis):
        return (basis[:, None, 0]+coordinates[None, :, :1]*basis[:, None, 1]
                +coordinates[None, :, 1:]*basis[:, None, 2])
    spacing = torch.stack((target[:, 1].norm(dim=-1), target[:, 2].norm(dim=-1)), -1).clamp_min(1e-6)
    return (points(lattice)-points(target))/spacing[:, None]


def support_anchor_term(lattice, target, registered):
    """The declared capacity term: masked mean smooth-L1 of the boundary anchors' error."""
    error = support_anchor_error(lattice, target)
    return masked_mean(F.smooth_l1_loss(error, torch.zeros_like(error), reduction="none").mean((1, 2)),
                       registered)


def require_occupancy_lattice_free(value, summary):
    """One declaration of the admission join for the lattice-agnostic read-out lever."""
    if (type(value) is not int or value not in OCCUPANCY_LATTICE_FREE_LEVERS or
            summary.get("arguments", {}).get("occupancy_lattice_free", 0) != value or
            summary.get("recovery_contract", {}).get("occupancy_lattice_free", 0) != value):
        raise ValueError("occupancy lattice-free readout differs from resource admission")


# 0 pooled context only, 1 the coarse local stencil on the fixed lattice, 2 the same stencil de-meaned (M22),
# 3 the same five taps read on the locally normalised field, so the channel is scale invariant (M23)
OCCUPANCY_FREE_STENCIL_LEVERS = (0, 1, 2, 3)


def require_occupancy_free_stencil(value, summary):
    """One declaration of the admission join for the free channel's local stencil."""
    if (type(value) is not int or value not in OCCUPANCY_FREE_STENCIL_LEVERS or
            summary.get("arguments", {}).get("occupancy_free_stencil", 0) != value or
            summary.get("recovery_contract", {}).get("occupancy_free_stencil", 0) != value):
        raise ValueError("occupancy free-channel stencil differs from resource admission")


# Declared ordering lever (M25): exactness needs every occupied cell on a board to outrank every empty one, and M24
# measured an 18.95% inversion rate on the record-best arm, so this term charges the pairs themselves. Both constants are
# fixed here, before any receipt: the margin is the record's declared unit separation (the same 1.0 the M9-M11 terms use)
# and the weight is the half-occupancy weight every auxiliary statement on this read has carried since M4.
OCCUPANCY_PAIR_RANK_ARMS = (0, 1)
PAIR_RANK_MARGIN = 1.0
PAIR_RANK_WEIGHT = .5


def require_occupancy_pair_rank(value, summary):
    """One declaration of the admission join for the within-board pair-order term."""
    if (type(value) is not int or value not in OCCUPANCY_PAIR_RANK_ARMS or
            summary.get("arguments", {}).get("occupancy_pair_rank", 0) != value or
            summary.get("recovery_contract", {}).get("occupancy_pair_rank", 0) != value):
        raise ValueError("occupancy pair rank differs from resource admission")


def require_lattice_board_refine(value, summary):
    """One declaration of the admission join for the per-board refinement capacity lever."""
    if (type(value) is not int or value not in LATTICE_BOARD_REFINE_LEVERS or
            summary.get("arguments", {}).get("lattice_board_refine", 0) != value or
            summary.get("recovery_contract", {}).get("lattice_board_refine", 0) != value):
        raise ValueError("lattice board refinement differs from resource admission")


def require_lattice_board_refine(value, summary):
    """One declaration of the admission join for the per-board refinement capacity lever."""
    if (type(value) is not int or value not in LATTICE_BOARD_REFINE_LEVERS or
            summary.get("arguments", {}).get("lattice_board_refine", 0) != value or
            summary.get("recovery_contract", {}).get("lattice_board_refine", 0) != value):
        raise ValueError("lattice board refinement differs from resource admission")


def require_lattice_residual(value, summary):
    """One declaration of the admission join for the per-stage lattice residual lever."""
    if (type(value) is not int or value not in LATTICE_RESIDUAL_LEVERS or
            summary.get("arguments", {}).get("lattice_residual", 0) != value or
            summary.get("recovery_contract", {}).get("lattice_residual", 0) != value):
        raise ValueError("lattice residual differs from resource admission")


def require_support_anchor_weight(weight, summary):
    """One declaration of the admission join for the capacity (support-anchor) lever."""
    if (type(weight) is not float or weight not in SUPPORT_ANCHOR_WEIGHTS or
            summary.get("arguments", {}).get("support_anchor_weight", 0.0) != weight or
            summary.get("recovery_contract", {}).get("support_anchor_weight", 0.0) != weight):
        raise ValueError("support anchor weight differs from resource admission")


def require_geometry_final_only(value, summary):
    """One declaration of the admission join for the geometry stage policy."""
    if (type(value) is not int or value not in GEOMETRY_STAGE_POLICIES or
            summary.get("arguments", {}).get("geometry_final_only", 0) != value or
            summary.get("recovery_contract", {}).get("geometry_final_only", 0) != value):
        raise ValueError("geometry stage policy differs from resource admission")


def visible_window(tensor, target, name):
    """The labelled visible board of a per-cell map, sized by the target, refused on mismatch.

    `tensor` is `(batch, visible_rows[+spawn_rows], columns[, classes])` and the target's `occupied` field
    is the labelled `(visible_rows, columns)`. Sizing the window from the label shape is what stops a
    structural change from silently truncating a score; a map that cannot cover the board is an error
    rather than a shorter slice (V-089).
    """
    rows, columns = (int(value) for value in target["occupied"].shape[-2:])
    shape = tuple(int(value) for value in tensor.shape)
    if tensor.dim() == 3:
        produced_rows, produced_columns = shape[1], shape[2]
    elif tensor.dim() == 4:
        produced_rows, produced_columns = shape[1], shape[2]
    else:
        raise ValueError("%s must be (batch, rows, columns[, classes]), got %s" % (name, shape))
    if produced_columns != columns or produced_rows < rows:
        raise ValueError("%s cannot cover the labelled %dx%d board: %s"
                         % (name, rows, columns, shape))
    return tensor[:, :rows]


def margin_hinge_term(output, target):
    """Declared supervision of the decision boundary: per board, the separation that thresholding needs.

    For every board carrying both occupied and empty *known* cells, the hinge is
    `max(0, margin - (lowest_occupied_logit - highest_empty_logit))`: it asks that the two modes not overlap
    by more than the declared margin, and nothing else. It is supervision, not a boundary rule - it never
    names a threshold, never touches the ranking of cells within a mode, and reads only the labels the
    occupancy term already uses (`unknown` cells are excluded from both sides, so an invisible cell is
    never treated as empty). Boards where one side is absent contribute nothing and are not counted, so a
    batch of empty boards has an exactly-zero hinge rather than an undefined one.
    """
    logits = visible_window(output["occupancy"], target, "occupancy")
    occupied = target["occupied"].bool() & target["known"].bool()
    empty = (target["occupied"] == 0) & target["known"].bool()
    total = logits.sum()*0.0
    qualifying = 0
    for index in range(logits.shape[0]):
        high, low = logits[index][occupied[index]], logits[index][empty[index]]
        if high.numel() and low.numel():
            total = total+F.relu(MARGIN_HINGE_MARGIN-(high.min()-low.max()))
            qualifying += 1
    return total/qualifying if qualifying else total


def anchor_term(output, target):
    """Declared supervision of the operating point: the margin, anchored to zero on both sides.

    For every board carrying both occupied and empty *known* visible cells, the term is
    `max(0, margin - lowest_occupied) + max(0, margin + highest_empty)`: the first half asks that every
    occupied cell sit at least `margin` above the `0.0` boundary a consumer applies, the second that every
    empty cell sit at least `margin` below it. The one-sided hinge could be satisfied by separating the two
    modes anywhere on the axis, which is how a better ranker became a worse thresholded detector (M9); this
    term names `0.0` itself, so the operating point is trained rather than inherited. It is supervision, not
    a boundary rule: it chooses no threshold, counts no cells, reads no prevalence, adds no parameter, and
    excludes `unknown` cells from both sides so an invisible cell is never treated as empty.
    """
    logits = visible_window(output["occupancy"], target, "occupancy")
    occupied = target["occupied"].bool() & target["known"].bool()
    empty = (target["occupied"] == 0) & target["known"].bool()
    total = logits.sum()*0.0
    qualifying = 0
    for index in range(logits.shape[0]):
        high, low = logits[index][occupied[index]], logits[index][empty[index]]
        if high.numel() and low.numel():
            total = total+F.relu(ANCHOR_MARGIN-high.min())+F.relu(ANCHOR_MARGIN+low.max())
            qualifying += 1
    return total/qualifying if qualifying else total


def mass_match_term(output, target):
    """Declared distribution shaping: each board's predicted positive mass meets its own occupancy.

    The M31 receipt shows the read ranks well enough for the per-cell gate under a label-fitted
    boundary (`0.763916`) while no label-free boundary finds the split (`0.278699`). The score mass
    sits in the wrong place, so this charges the read for where its mass is rather than for which
    cell is right:

        mean over boards [ (mean known sigmoid - mean known occupancy)^2 ]

    Known cells only, `unknown` never counted as empty, no parameter, no threshold, and nothing fitted
    at inference: the term exists only in the objective, and the boundary a consumer applies is still
    the fixed `0.0`.
    """
    logits = visible_window(output["occupancy"], target, "occupancy")
    occupied, known = target["occupied"], target["known"]
    if tuple(logits.shape) != tuple(occupied.shape):
        raise ValueError("the mass term needs one score per labelled cell")
    weight = known.float()
    count = weight.sum((1, 2)).clamp_min(1)
    predicted = (torch.sigmoid(logits)*weight).sum((1, 2))/count
    observed = (occupied.float()*weight).sum((1, 2))/count
    return masked_mean((predicted-observed)**2, weight.any((1, 2)))


def midpoint_term(output, target):
    """Declared supervision of *where the boundary sits*, with no separation claim at all.

    Every arm before this one charged a quantity that a global shift of the read could pay off: a summary statistic
    because raising the occupied side was charged once per board, and even the dense band because a wide band is
    indifferent to sliding inside itself. The measured consequence is a read whose optimum sits about three logits
    above the boundary the consumer applies (`+0.90` at control, `2.25`, `2.25`, `3.15` after the supervised arms).

    This term is a location instrument and nothing else. For every qualifying board, with `m_occupied` and `m_empty`
    the means of its known occupied and empty logits, it charges the distance of their midpoint from the declared
    target (the boundary itself):

        mean over qualifying boards [ |(m_occupied + m_empty)/2 - MIDPOINT_TARGET| ]

    A shift `+delta` moves both means by `delta`, so this charge grows linearly and unconditionally on drift and - 
    unlike every earlier term - it cannot be reduced by raising the occupied class. Equal class weight, known cells
    only, `unknown` never counted as empty, no parameters, no threshold, nothing read about prevalence. It is not a
    separation term: the published objective supplies separation, and a collapse of the two means is exactly what
    the declared AUC tolerance watches for.
    """
    logits = visible_window(output["occupancy"], target, "occupancy")
    occupied = target["occupied"].bool() & target["known"].bool()
    empty = (target["occupied"] == 0) & target["known"].bool()
    total = logits.sum()*0.0
    qualifying = 0
    for index in range(logits.shape[0]):
        high, low = occupied[index], empty[index]
        if high.any() and low.any():
            midpoint = (MIDPOINT_OCCUPIED_BALANCE*logits[index][high].mean()
                        + MIDPOINT_EMPTY_BALANCE*logits[index][low].mean())
            total = total+(midpoint-MIDPOINT_TARGET).abs()
            qualifying += 1
    return total/qualifying if qualifying else total


def dense_hinge_term(output, target):
    """Declared supervision of the operating point at *every* cell, class-balanced.

    Three per-board summaries have now failed to place the `0.0` boundary and each one raised the read instead
    (M9 hinge, M10 extrema, M11 quantiles: `49.9%` -> `64.5%` -> `78.0%` of cells positive at `0.0`). The diagnosis is
    that a summary charges one number per board, so raising the occupied summary is cheap while raising the whole
    read is paid across thousands of cells the summary never counts - the read's free additive level absorbs the
    pressure. This term charges every known visible cell and gives the two classes opposing forces inside the same
    band, so a global level shift is paid for on the empty side at the same time it is credited on the occupied
    side:

        per board:  0.5 * mean over known occupied cells of relu(margin - logit)
                  + 0.5 * mean over known empty cells    of relu(margin + logit)

    then averaged over boards carrying both classes. Every constant is fixed by the declaration; the class balance
    is equal class weight, not a cell count, so nothing is weighted by prevalence. If the term is satisfied on every
    known cell, every cell is a full margin away from `0.0` on its correct side, which makes `0.0` an exact boundary
    on the published population - that implication is the arm's fit gate.
    """
    logits = visible_window(output["occupancy"], target, "occupancy")
    occupied = target["occupied"].bool() & target["known"].bool()
    empty = (target["occupied"] == 0) & target["known"].bool()
    occupied_charge = F.relu(ANCHOR_MARGIN-logits)*occupied
    empty_charge = F.relu(ANCHOR_MARGIN+logits)*empty
    total = logits.sum()*0.0
    qualifying = 0
    for index in range(logits.shape[0]):
        high, low = occupied[index], empty[index]
        if high.any() and low.any():
            total = total+DENSE_OCCUPIED_BALANCE*occupied_charge[index].sum()/high.sum()
            total = total+DENSE_EMPTY_BALANCE*empty_charge[index].sum()/low.sum()
            qualifying += 1
    return total/qualifying if qualifying else total


def quantile_anchor_term(output, target):
    """Declared supervision of the operating point against the board's *mass*, not two of its cells.

    The extremal anchor bounds a board's lowest occupied and highest empty logit - two cells of two hundred - so
    the other ``99%`` are free to sit anywhere and the empty mass drifts as a block (M10: `64.5%` of cells above
    zero while the term was satisfied). This term replaces the extrema with within-class quantiles:
    `max(0, margin - q10(occupied)) + max(0, margin + q90(empty))`, so at least `90%` of each class is required to
    be on its side of the `0.0` boundary the consumer applies. It is supervision, not a boundary rule: it names no
    threshold, adds no parameter, counts no cells - a *quantile* of a board's own logits, not a share of the
    population - weights nothing by class frequency, and excludes `unknown` cells from both sides, so an invisible
    cell is never treated as empty. The interpolation convention is fixed by the declaration
    (`QUANTILE_INTERPOLATION`), so the value is always a real logit of the board being judged.
    """
    logits = visible_window(output["occupancy"], target, "occupancy")
    occupied = target["occupied"].bool() & target["known"].bool()
    empty = (target["occupied"] == 0) & target["known"].bool()
    total = logits.sum()*0.0
    qualifying = 0
    for index in range(logits.shape[0]):
        high, low = logits[index][occupied[index]], logits[index][empty[index]]
        if high.numel() and low.numel():
            total = total+F.relu(ANCHOR_MARGIN-torch.quantile(
                high, ANCHOR_OCCUPIED_QUANTILE, interpolation=QUANTILE_INTERPOLATION))
            total = total+F.relu(ANCHOR_MARGIN+torch.quantile(
                low, ANCHOR_EMPTY_QUANTILE, interpolation=QUANTILE_INTERPOLATION))
            qualifying += 1
    return total/qualifying if qualifying else total


# Declared symmetric ordering lever (M26): the M25 term charged one direction of every pair, and it failed by being paid
# cheaply - the read's empties were lifted toward the occupied mode (99.93% positive share, precision 0.119). This term
# charges a pair by the *closer* of its two directional violations, so it is the same charge whichever class is called
# occupied, it is exactly zero only when the pair is separated by the declared margin, and collapsing the two modes
# together charges both sides at once. Constants are fixed here, before any receipt, at the record's declared unit margin
# and the same half-occupancy weight the other auxiliary statements on this read carry.
OCCUPANCY_PAIR_GAP_ARMS = (0, 1)
PAIR_GAP_MARGIN = 1.0
PAIR_GAP_WEIGHT = .5


def require_occupancy_pair_gap(value, summary):
    """One declaration of the admission join for the symmetric within-board pair margin."""
    if (type(value) is not int or value not in OCCUPANCY_PAIR_GAP_ARMS or
            summary.get("arguments", {}).get("occupancy_pair_gap", 0) != value or
            summary.get("recovery_contract", {}).get("occupancy_pair_gap", 0) != value):
        raise ValueError("occupancy pair gap differs from resource admission")


def pair_gap_term(output, target):
    """Declared symmetric pair margin: a cross-class pair is charged unless it is separated by the declared margin.

    For every board carrying both classes among its *known* visible cells, each occupied/empty pair contributes
    `min(relu(margin - (occupied - empty)), relu(margin + (occupied - empty)))`, which is the smaller of the two
    directional violations, i.e. `relu(margin - |occupied - empty|)`. Written as the minimum of the two hinges rather
    than as an absolute value so the gradient is the gradient of a hinge on either side of the gap.

    What this buys over M25's one-sided form: the charge is symmetric in the two classes, so an arm cannot lower it by
    calling one mode the other, and pulling the two modes together raises both directional charges at once - the collapse
    that M25 measured at a 99.93% positive share is charged the full margin on every pair. What it costs, and is stated
    here rather than discovered later: a symmetric charge is blind to which side is occupied, so it cannot teach the read
    the orientation exactness needs - an inverted board separated by the margin is charged nothing. It is therefore a
    guard on the pair gap, not an orientation term, and this pass measures exactly that.

    It reads differences inside a board only, so a constant added to every cell leaves it unchanged (no board-level
    component), `unknown` cells are excluded from both sides, and the window is the labelled visible board, so a spawn row
    is never scored.
    """
    logits = visible_window(output["occupancy"], target, "occupancy")
    occupied = target["occupied"].bool() & target["known"].bool()
    empty = (target["occupied"] == 0) & target["known"].bool()
    total = logits.sum()*0.0
    qualifying = 0
    for index in range(logits.shape[0]):
        high, low = logits[index][occupied[index]], logits[index][empty[index]]
        if high.numel() and low.numel():
            gap = high[:, None]-low[None, :]
            total = total+torch.minimum(F.relu(PAIR_GAP_MARGIN-gap), F.relu(PAIR_GAP_MARGIN+gap)).mean()
            qualifying += 1
    return total/qualifying if qualifying else total


def pair_rank_term(output, target):
    """Declared ordering supervision: every occupied/empty pair on a board, one direction each.

    M24 showed exactness is not reachable by a level: a board is exact only when all of its occupied cells outrank all of
    its empty ones, and no level in the complete decision set repaired a board that does not. A term that charges the
    boundary cannot reach that; this one charges the pairs. For every board carrying both classes among its *known*
    visible cells it computes `mean(relu(margin - (occupied - empty)))` over the complete cross-class product - no
    sampling, no ordering of the pairs, no weight by class frequency - so it is exactly zero when the read separates the
    two classes by the declared margin and positive otherwise. It reads only differences inside a board, so it has no
    board-level component at all: a constant added to every cell of a board leaves it unchanged, which is why it cannot
    buy its way out of an inversion by moving the level. `unknown` cells are excluded from both sides, and the window is
    the labelled visible board, so a spawn row is never scored.
    """
    logits = visible_window(output["occupancy"], target, "occupancy")
    occupied = target["occupied"].bool() & target["known"].bool()
    empty = (target["occupied"] == 0) & target["known"].bool()
    total = logits.sum()*0.0
    qualifying = 0
    for index in range(logits.shape[0]):
        high, low = logits[index][occupied[index]], logits[index][empty[index]]
        if high.numel() and low.numel():
            total = total+F.relu(PAIR_RANK_MARGIN-(high[:, None]-low[None, :])).mean()
            qualifying += 1
    return total/qualifying if qualifying else total


def stage_loss(output, target, identity_factor=1, endpoint_term="joint", occupancy_factor=1,
               positive_weight=1, occupancy_placed=0, occupancy_margin_hinge=0, occupancy_anchor=0,
               occupancy_quantile_anchor=0, occupancy_dense_hinge=0, occupancy_midpoint=0,
               occupancy_pair_rank=0, occupancy_pair_gap=0, occupancy_mass=0):
    error = geometry_error(output["lattice"], target["lattice"])
    geometry = masked_mean(F.smooth_l1_loss(error, torch.zeros_like(error), reduction="none").mean((1, 2)), target["registered"])
    occupancy = balanced_occupancy(visible_window(output["occupancy"], target, "occupancy"),
                                   target["occupied"], target["known"], positive_weight)
    type_error = F.cross_entropy(visible_window(output["semantic"], target, "semantic").permute(0, 3, 1, 2),
                                 target["semantic"], reduction="none")
    semantic = masked_mean(type_error, target["typed"])
    visibility = F.binary_cross_entropy_with_logits(visible_window(output["observability"], target,
                                                                 "observability"), target["known"].float())
    registration = F.binary_cross_entropy_with_logits(output["registration"], target["registered"].float())
    layer_error = F.cross_entropy(output["layer_type"].transpose(1, 2), target["layer_type"], reduction="none")
    layers = masked_mean(layer_error, target["layer_known"])
    layer_visibility = F.binary_cross_entropy_with_logits(output["layer_known"], target["layer_known"].float())
    # Symmetric pieces have several equivalent rotations. Summing their
    # probability avoids teaching arbitrary labels and avoids inf*0 on unknowns.
    allowed = target["rotations"].clone()
    allowed[~allowed.any(-1)] = True
    rotation_error = -output["pose_rotation"].log_softmax(-1).masked_fill(~allowed, -torch.inf).logsumexp(-1)
    column_error = F.cross_entropy(output["pose_column"].transpose(1, 2), target["column"], reduction="none")
    row_error = F.cross_entropy(output["pose_row"].transpose(1, 2), target["row"], reduction="none")
    pose = masked_mean(rotation_error+column_error+row_error, target["pose_known"])
    result = {"geometry": geometry, "occupancy": occupancy, "semantic": semantic,
            "visibility": visibility, "registration": registration, "layers": layers,
            "layer_visibility": layer_visibility, "pose": pose}
    check(("layer_cells" in output) == ("layer_cells" in target), "layer evidence outputs/targets must match")
    if "layer_cells" in output:
        label = target["layer_cells"]
        result["layer_cells"] = balanced_occupancy(output["layer_cells"].flatten(0, 1),
            label["occupied"].flatten(0, 1), label["known"].flatten(0, 1))
    check(type(occupancy_factor) is int and occupancy_factor in OCCUPANCY_FACTORS,
          "occupancy factor must be1 or4")
    check(type(positive_weight) is int and (positive_weight in POSITIVE_CELL_WEIGHTS
          or positive_weight == DATA_DERIVED_BUDGET),
          "occupancy positive weight must be1 or4")
    check(type(occupancy_placed) is int and occupancy_placed in OCCUPANCY_PLACED_WEIGHTS,
          "occupancy placed must be0 or1")
    if occupancy_placed:
        # Declared placed-target lever: the term names the cell each sample should have read, which
        # the occupancy label alone cannot express, and it moves only the field.
        result["placed"] = placed_displacement_term(output, target)
    check(type(occupancy_margin_hinge) is int and occupancy_margin_hinge in OCCUPANCY_MARGIN_HINGE_ARMS,
          "occupancy margin hinge must be 0 (unsupervised boundary) or 1 (declared within-board margin)")
    if occupancy_margin_hinge:
        # Declared boundary supervision: the read has never been told where its decision boundary should
        # be, so this asks for the separation a threshold needs without naming the threshold.
        result["margin"] = margin_hinge_term(output, target)
    check(type(occupancy_anchor) is int and occupancy_anchor in OCCUPANCY_ANCHOR_ARMS,
          "occupancy anchor must be 0 (unsupervised boundary) or 1 (declared two-sided margin at zero)")
    if occupancy_anchor:
        # Declared operating-point supervision: the margin is anchored to the boundary a consumer applies,
        # so pinning the location is part of the objective rather than a choice made afterwards.
        result["anchor"] = anchor_term(output, target)
    check(type(occupancy_quantile_anchor) is int and
          occupancy_quantile_anchor in OCCUPANCY_QUANTILE_ANCHOR_ARMS,
          "occupancy quantile anchor must be 0 (unsupervised boundary) or 1 (declared within-class quantiles)")
    if occupancy_quantile_anchor:
        # Declared mass supervision: the same anchored margin, paid by the classes' quantiles instead of their
        # extreme cells, so the empty bulk cannot ride up while two bound cells satisfy the term.
        result["quantile"] = quantile_anchor_term(output, target)
    check(type(occupancy_dense_hinge) is int and occupancy_dense_hinge in OCCUPANCY_DENSE_HINGE_ARMS,
          "occupancy dense hinge must be 0 (unsupervised boundary) or 1 (declared per-cell class-balanced band)")
    if occupancy_dense_hinge:
        # Declared dense supervision: every known cell is charged inside the margin band, both classes equally, so
        # the read's free additive level cannot absorb the pressure it is under.
        result["dense"] = dense_hinge_term(output, target)
    check(type(occupancy_pair_rank) is int and occupancy_pair_rank in OCCUPANCY_PAIR_RANK_ARMS,
          "occupancy pair rank must be 0 (unsupervised order) or 1 (declared within-board pair order)")
    if occupancy_pair_rank:
        # Declared ordering supervision: exactness is a property of the pairs, not of the boundary, so the read is told
        # about the pairs themselves.
        result["pair"] = pair_rank_term(output, target)
    check(type(occupancy_pair_gap) is int and occupancy_pair_gap in OCCUPANCY_PAIR_GAP_ARMS,
          "occupancy pair gap must be 0 (unsupervised pair gap) or 1 (declared symmetric pair margin)")
    if occupancy_pair_gap:
        # Declared symmetric ordering supervision: the pair is charged by whichever of its two directional violations is
        # closer, so the two modes cannot be collapsed into each other to lower the charge.
        result["gap"] = pair_gap_term(output, target)
    check(type(occupancy_mass) is int and occupancy_mass in OCCUPANCY_MASS_ARMS,
          "occupancy mass must be 0 (unconstrained distribution) or 1 (declared per-board mass match)")
    if occupancy_mass:
        # Declared distribution shaping: the read is charged for the mass it puts above the boundary,
        # not only for which cells it gets right, so no label-free rule has to hunt for the split.
        result["mass"] = mass_match_term(output, target)
    check(type(occupancy_midpoint) is int and occupancy_midpoint in OCCUPANCY_MIDPOINT_ARMS,
          "occupancy midpoint must be 0 (unconstrained location) or 1 (declared midpoint at the boundary)")
    if occupancy_midpoint:
        # Declared location supervision: the midpoint of the two class means is charged against the boundary itself,
        # so a global shift of the read is paid for immediately instead of absorbed by the level.
        result["midpoint"] = midpoint_term(output, target)
    check(("components" in output) == ("components" in target), "joint component outputs/targets must match")
    if "components" in output:
        from .components import component_loss
        result["components"] = component_loss(output["components"], target["components"],
                                              identity_factor=identity_factor, endpoint_term=endpoint_term)[0]
    return result


def joint_loss(outputs, target, identity_factor=1, endpoint_term="joint", occupancy_factor=1,
               positive_weight=1, geometry_final_only=0, box_extent_weight=0.0,
               support_anchor_weight=0.0, occupancy_placed=0, occupancy_margin_hinge=0,
               occupancy_anchor=0, occupancy_quantile_anchor=0, occupancy_dense_hinge=0, occupancy_midpoint=0,
               occupancy_pair_rank=0, occupancy_pair_gap=0, occupancy_mass=0):
    check(type(geometry_final_only) is int and geometry_final_only in GEOMETRY_STAGE_POLICIES,
          "geometry stage policy must be0 or1")
    check(type(box_extent_weight) is float and box_extent_weight in BOX_EXTENT_WEIGHTS,
          "box extent weight must be0 or1")
    check(type(support_anchor_weight) is float and support_anchor_weight in SUPPORT_ANCHOR_WEIGHTS,
          "support anchor weight must be0 or1")
    per_stage = [stage_loss(stage, target, identity_factor, endpoint_term, occupancy_factor,
                            positive_weight, occupancy_placed, occupancy_margin_hinge, occupancy_anchor,
                            occupancy_quantile_anchor, occupancy_dense_hinge, occupancy_midpoint,
                            occupancy_pair_rank=occupancy_pair_rank, occupancy_pair_gap=occupancy_pair_gap,
                            occupancy_mass=occupancy_mass)
                 for stage in outputs["stages"]]
    terms = {key: sum(stage[key] for stage in per_stage)/len(per_stage) for key in per_stage[0]}
    if geometry_final_only:
        # Declared geometry lever: the occupancy read-out reads the final lattice only, so
        # every other stage's geometry mean is replaced by that one rather than diluting it.
        terms["geometry"] = per_stage[-1]["geometry"]
    if box_extent_weight:
        # Declared extent lever: the final basis's relative log-scale error, axis-resolved. The origin
        # and the occupancy read-out are untouched, so this is supervision of the four box parameters'
        # scale rather than of where the lattice sits.
        terms["box_extent"] = masked_mean(
            extent_error(outputs["final"]["lattice"], target["lattice"]).abs().mean(-1),
            target["registered"])
    if support_anchor_weight:
        # Declared capacity lever: the final lattice's boundary support anchors, supervised on
        # their own instead of diluted into the 200 interior centers.
        terms["support_anchor"] = support_anchor_term(outputs["final"]["lattice"],
                                                     target["lattice"], target["registered"])
    # Pilot hypotheses, not tuned or established research hyperparameters.
    weights = {"geometry": 1., "occupancy": 1.*occupancy_factor, "semantic": .25, "visibility": .25,
               "registration": .25, "layers": .5, "layer_visibility": .25, "pose": .25,
               "components": .5, "layer_cells": .5, "box_extent": box_extent_weight,
               "support_anchor": support_anchor_weight,
               "placed": PLACED_TARGET_WEIGHT*occupancy_placed,
               "margin": MARGIN_HINGE_WEIGHT*occupancy_margin_hinge,
               "anchor": ANCHOR_WEIGHT*occupancy_anchor,
               "quantile": ANCHOR_WEIGHT*occupancy_quantile_anchor,
               "dense": ANCHOR_WEIGHT*occupancy_dense_hinge,
               "midpoint": ANCHOR_WEIGHT*occupancy_midpoint,
               "pair": PAIR_RANK_WEIGHT*occupancy_pair_rank,
               "gap": PAIR_GAP_WEIGHT*occupancy_pair_gap,
               "mass": MASS_WEIGHT*occupancy_mass}
    total = sum(weights[key]*value for key, value in terms.items())
    return total, terms


@torch.no_grad()
def diagnostic_metrics(outputs, target):
    final = outputs["final"]
    known = target["known"]
    right = ((visible_window(final["occupancy"], target, "occupancy") > 0) == target["occupied"].bool()) | ~known
    count = int(known.sum())
    cell_accuracy = float((right & known).sum()/known.sum()) if count else None
    geometry = geometry_error(final["lattice"], target["lattice"]).norm(dim=-1).mean(-1)
    registered = target["registered"]
    result = {"known_cells": count, "cell_accuracy": cell_accuracy,
            "exact_locked_board": bool(right.all()) if count == known.numel() else None,
            "mean_geometry_error_cells": float(geometry[registered].mean()) if bool(registered.any()) else None,
            "note": "Synthetic M2 diagnostics; not complete-state or real-image accuracy."}
    if "layer_cells" in final:
        from .layer_evidence import grid_metrics
        result.update(grid_metrics(final["layer_cells"], target["layer_cells"], target["layer_type"]))
    return result
