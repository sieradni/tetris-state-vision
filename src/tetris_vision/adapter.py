"""Pure solver request contract. No runtime dependency on tetrguide."""
from dataclasses import dataclass

from .state import VisionState


class IncompleteState(ValueError):
    pass


@dataclass(frozen=True)
class SolverInput:
    rows_bottom_first: tuple[str, ...]
    pieces: str
    hold: str | None
    hold_available: bool


def solver_refusals(state: VisionState, *, hold_available: bool) -> tuple[str, ...]:
    """Every reason the state cannot become a solver request; empty means it can."""
    reasons = []
    if type(hold_available) is not bool:
        reasons.append("hold availability must be supplied explicitly as a boolean")
    if state.decision != "accepted" or state.board is None:
        reasons.append("state needs review or has no board")
    if state.board is not None and any(cell.occupied is None for row in state.board.rows for cell in row):
        reasons.append("unknown locked occupancy")
    if state.active.status != "observed":
        reasons.append("current piece is unresolved; the first preview is not current")
    if (state.queue.visibility != "visible" or not state.queue.start_observed
            or any(item.status != "observed" for item in state.queue.items)):
        reasons.append("queue is absent, cropped or contains unknown slots")
    if state.hold.status not in {"empty", "observed"}:
        reasons.append("hold panel is absent or unreadable")
    return tuple(reasons)


def to_solver_input(state: VisionState, *, hold_available: bool) -> SolverInput:
    """Temporal hold availability is caller-supplied; it cannot be read from pixels."""
    reasons = solver_refusals(state, hold_available=hold_available)
    if reasons:
        raise IncompleteState(reasons[0])
    return SolverInput(tuple("".join("1" if cell.occupied else "0" for cell in row)
                             for row in state.board.rows),
                       state.active.piece + "".join(item.piece for item in state.queue.items),
                       state.hold.piece, hold_available)
