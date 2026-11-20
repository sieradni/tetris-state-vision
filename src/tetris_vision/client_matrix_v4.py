"""The v4 client/UI matrix that the corpus and its screenshots must serve.

The matrix is deliberately derived from the client configuration and the renderer's own
layout rather than from the sampler.  A panel that is removed or added in ``render_v4``
therefore changes the requirement in the corpus audit and the committed coverage report.
"""

from __future__ import annotations

from .clients_v4 import (ALL_CLIENTS_V4, AUDIT_CLIENTS_V4, AUDIT_CLIENTS_V4B,
                         DEV_CLIENTS_V4, DEV_CLIENTS_V4B, TRAIN_CLIENTS_V4,
                         TRAIN_CLIENTS_V4B, ClientV4)
from .render_v4 import _layout

COMPONENTS = (
    "board",
    "active_piece",
    "active_shadow",
    "floating_piece",
    "ghost",
    "ghost_shadow",
    "hold",
    "next",
    "stats",
    "logo",
    "garbage_meter",
    "players",
    "touch_controls",
    "buttons",
    "webcam",
    "chat",
    "ad_banner",
    "labels",
    "frame",
    "grid",
    "occlusion",
)

CAPTURE_CLASSES = (384, 512, 640, 960)

def expected_components(client: ClientV4) -> dict[str, bool]:
    """Return the components this client renders, keyed by matrix component.

    ``occlusion`` is intentionally false for the released clients: their camera, chat and
    alert chrome sits outside the playable well, so a case must not hide a cell.
    """
    layout = _layout(client)
    touch = bool(layout.touch)
    return {
        "board": layout.board is not None,
        "active_piece": True,
        "active_shadow": True,
        "floating_piece": True,
        "ghost": client.ghost != "none",
        "ghost_shadow": client.ghost == "shadow",
        # The console layouts reserve a hold rectangle even for clients that do not draw
        # it; the draw call is gated on client.hold.
        "hold": bool(client.hold and layout.hold is not None),
        "next": layout.next is not None,
        "stats": layout.stats is not None,
        "logo": layout.logo is not None,
        "garbage_meter": layout.garbage is not None,
        "players": bool(layout.players),
        "touch_controls": touch,
        "buttons": touch,
        "webcam": layout.webcam is not None,
        "chat": layout.chat is not None,
        "ad_banner": layout.ad is not None,
        "labels": True,
        "frame": client.frame != "none",
        "grid": client.grid != "none",
        "occlusion": bool(layout.overlays),
    }


def split_of(client: ClientV4) -> str:
    """The declared split of a client in either space, from pool membership."""
    if client in TRAIN_CLIENTS_V4B:
        return "training"
    if client in DEV_CLIENTS_V4B:
        return "development"
    if client in AUDIT_CLIENTS_V4B:
        return "audit"
    raise KeyError(client.name)


def client_matrix(clients=None) -> list[dict]:
    """Return one matrix row per supported client, in stable client order."""
    clients = ALL_CLIENTS_V4 if clients is None else clients
    rows = []
    for client in clients:
        layout = _layout(client)
        rows.append({
            "name": client.name,
            "family": client.family,
            "split": split_of(client),
            "held_out": client.held_out,
            "ui": client.ui,
            "capture": client.capture,
            "capture_class": client.capture,
            "cell": client.cell,
            "canvas": list(layout.canvas),
            "piece": client.piece,
            "ghost": client.ghost,
            "frame": client.frame,
            "grid": client.grid,
            "queue_count": client.queue_count,
            "hold": client.hold,
            "stats": list(client.stats),
            "touch": client.touch,
            "webcam": client.webcam,
            "chat": client.chat,
            "ad": client.ad,
            "garbage": client.garbage,
            "players": client.players,
            "perspective": client.perspective,
            "components": expected_components(client),
        })
    return rows


def expected_component_map(clients=None) -> dict[str, dict[str, bool]]:
    clients = ALL_CLIENTS_V4 if clients is None else clients
    return {client.name: expected_components(client) for client in clients}


def component_requirements(clients=None) -> dict[str, list[str]]:
    """Return component -> clients that declare it."""
    clients = ALL_CLIENTS_V4 if clients is None else clients
    requirements = {component: [] for component in COMPONENTS}
    for client in clients:
        for component, declared in expected_components(client).items():
            if declared:
                requirements[component].append(client.name)
    return requirements
