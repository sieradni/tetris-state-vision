"""Raster-agreement acceptance over published candidate quads (EXP-013).

EXP-012 measured that a sweep which fits the `5.0` s ceiling cannot beat the committed answers, and its
`search-consensus-stalls` branch names what is left: the search side is closed at this budget, so the
next instrument must change the **information a selection rule sees**, not the number of starts or the
escape budget. EXP-011's post-hoc reading supplies the reason - on `9/12` aliased cases the objective
fell while only `2/12` moved nearer the truth - so a single-raster objective value is an aliased
signal on this client, and one way to see through aliasing without any new search is to ask the same
capture twice, at two softness levels, and accept a candidate only when the two answers agree.

This module is that rule and nothing else. It scores a **fixed candidate set** - the quads EXP-012's
receipt already publishes for each case - under:

* the campaign's terminal softening (`0.125` cell, the objective EXP-007/008/009 optimised), and
* a declared **soft** raster (`0.75` cell), where a one-cell aliasing pattern cannot dominate the
  residual.

The acceptance rule is: take the fine winner only when the soft raster picks the *same geometry*
(within `0.25` cell); otherwise reject the fine winner and fall back to the committed answer, which is
always in the set. Everything is profile-only: no descent, no search, no escape ring, no refit of any
published reading.

Because the candidate set is fixed and coarse, this instrument cannot manufacture a bar-quality answer
it was not handed - the card says so before the run and predicts the reading accordingly. What it can
settle is whether two-raster agreement is *selection information at all*: whether the cases where the
two rasters disagree are the cases where the fine raster is aliased, which is a question the receipt
answers case by case.
"""

from __future__ import annotations

import torch

from .appearance_match import matched_error, soften
from .blur_continuation import sigma_samples
from .family_search import _level_rasters, frame_of
from .objective_profile import TERMINAL_SIGMA_CELLS
from .refine import apply_homography

# The declared soft raster: six times the terminal softening, i.e. wider than one canonical cell so a
# one-cell aliasing pattern cannot decide the ranking. It is a *declared* level, not a tuned one: it is
# the coarsest entry of the campaign's own published softening schedule (`blur_continuation`'s
# `1.0` cell) scaled to stay inside the same family, and the card states that both levels are fixed
# before the run.
SOFT_SIGMA_CELLS = 0.75
# Two candidates are the same geometry when their mean corner distance is this small in the case's
# effective cells - the campaign's own registration bar, so "agree" never means "nearly a cell".
AGREEMENT_CELLS = 0.25
# The committed answer is always the first candidate, so the rejection fallback is always available.
FALLBACK_INDEX = 0


class MatchedReader:
    """The matched objective at a declared softening, scored at a quad rather than at parameters."""

    def __init__(self, capture, template, sigma_cells, decimation=1):
        self.grid, self.board, filtered, pixels, valid = _level_rasters(capture, template,
                                                                        decimation)
        self.sigma = sigma_samples(decimation, sigma_cells)
        self.target = soften(filtered, self.sigma).detach()
        self.sample = pixels * valid
        self.image_size = (capture.size[0], capture.size[1])
        self.sigma_cells = float(sigma_cells)
        self.evaluations = 0

    def __call__(self, quad_px):
        frame = frame_of(torch.as_tensor(quad_px, dtype=torch.float32), self.image_size)
        points = apply_homography(frame, self.grid.reshape(-1, 2)).reshape(*self.grid.shape[:2], 2)
        sampling = (2 * points - 1).unsqueeze(0)
        sampled = torch.nn.functional.grid_sample(self.sample, sampling, mode="bilinear",
                                                  padding_mode="zeros", align_corners=False)
        value, _, _ = matched_error(sampled, self.target, self.board, self.sigma,
                                    softened_target=self.target)
        self.evaluations += 1
        return float(value)


def quad_distance_cells(first, second, cell_px):
    """Mean corner distance in the case's effective cells - the campaign's geometry metric."""
    left = torch.as_tensor(first, dtype=torch.float32).reshape(4, 2)
    right = torch.as_tensor(second, dtype=torch.float32).reshape(4, 2)
    return float((left - right).norm(dim=1).mean()) / float(cell_px)


def candidate_quads(row, *, tolerance=1e-6):
    """The fixed candidate set a case's EXP-012 row publishes, deduplicated in a declared order.

    The committed answer is first (the rejection fallback), then the consensus answer, then the five
    sweep landings in their declared order, then the consensus and value landings. A quad that repeats
    an earlier one to `1e-6` px is dropped, so the set is exactly the distinct geometries the previous
    card published - nothing is re-searched, re-descented or re-tuned here.
    """
    declared = [("committed_answer", row["answer_quad_px"]),
                ("consensus_answer", row["sweep"]["consensus"]["quad_px"])]
    declared += [(f"sweep_landing_{index}", landing["quad_px"])
                 for index, landing in enumerate(row["sweep"]["landings"])]
    declared += [("consensus_landing", row["sweep"]["consensus"]["landing_quad_px"]),
                 ("value_landing", row["sweep"]["value"]["landing_quad_px"])]
    kept = []
    for name, quad in declared:
        if any(quad_distance_cells(quad, entry["quad_px"], 1.0) <= tolerance
               for entry in kept):
            continue
        kept.append({"name": name, "quad_px": [[float(value) for value in corner]
                                               for corner in quad]})
    return kept


def winner(values):
    """The lowest score; ties go to the earlier candidate, so the rule is deterministic."""
    return min(range(len(values)), key=lambda index: (values[index], index))


def acceptance(quads, fine, soft, cell_px, *, tolerance=AGREEMENT_CELLS, fallback=True):
    """Apply the declared gate: the fine winner stands only if the soft raster agrees with it.

    Returns both winners, whether they agree, and the accepted candidate - which is the fine winner
    when the rasters agree and, with `fallback` on (the declared gate), the committed answer when they
    do not, so a disagreement never publishes a landing two rasters disagree about.

    With `fallback=False` the gate's **own winner** is returned instead: the fine winner stands
    whether or not the soft raster agrees. That is the price a control needs, because a control that
    keeps the fallback is handed the committed answer on every disagreement and then measures the
    baseline rather than the instrument (V-213).
    """
    fine_index = winner(fine)
    soft_index = winner(soft)
    distance = quad_distance_cells(quads[fine_index]["quad_px"], quads[soft_index]["quad_px"],
                                   cell_px)
    agreed = bool(distance <= tolerance)
    accepted_index = fine_index if (agreed or not fallback) else FALLBACK_INDEX
    return {
        "fine_index": fine_index,
        "fine_name": quads[fine_index]["name"],
        "soft_index": soft_index,
        "soft_name": quads[soft_index]["name"],
        "winner_distance_cells": round(distance, 6),
        "agree": agreed,
        "fallback": bool(fallback),
        "accepted_index": accepted_index,
        "accepted_name": quads[accepted_index]["name"],
        "accepted_by_fallback": bool(not agreed and fallback),
    }


def gate_winner(quads, fine, soft, cell_px, *, tolerance=AGREEMENT_CELLS):
    """The rule's own winner with the committed-answer fallback disabled - a control's price (V-213).

    A control must price what the rule *chooses*, not what the gate publishes when it declines to
    choose: with the fallback on, a blind or permuted control inherits the committed answer on every
    disagreement and reports the baseline's error as if the instrument had earned it.
    """
    return acceptance(quads, fine, soft, cell_px, tolerance=tolerance, fallback=False)


def terminal_sigma_cells():
    """The fine level's declared softening, published so the receipt states both levels."""
    return float(TERMINAL_SIGMA_CELLS)
