"""Client definitions for corpus v4.

v4 is deliberately separate from :mod:`tetris_vision.clients` so that the v3 sampler, its
receipts and its drift pin remain byte-identical.  A v4 client describes the *screenshot* first:
which structural UI family it belongs to, what chrome and panels it has, and how its board,
pieces and ghost are drawn.  Colour is one axis among many, not the axis.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Final


# --------------------------------------------------------------------------------------
# Palettes
# --------------------------------------------------------------------------------------

def _is_hex(value) -> bool:
    """A ``#rrggbb`` colour string; the resolved-ink overrides are validated through this."""
    return (isinstance(value, str) and len(value) == 7 and value.startswith("#")
            and all(character in "0123456789abcdefABCDEF" for character in value[1:]))


def _palette(*, pieces, garbage, bg, ink, panel, panel_ink, accent, frame):
    return {
        "pieces": tuple(pieces),
        "garbage": garbage,
        "bg": bg,
        "ink": ink,
        "panel": panel,
        "panel_ink": panel_ink,
        "accent": accent,
        "frame": frame,
    }


PALETTES_V4: Final = {
    "distinct": _palette(
        pieces=("#52d6f4", "#ffd84a", "#c06bff", "#6ee06e", "#ff5f6d", "#5b8cff", "#ff9f43"),
        garbage="#7a8290", bg="#0e1420", ink="#e8eef8", panel="#182234",
        panel_ink="#e8eef8", accent="#52d6f4", frame="#2a3a52",
    ),
    "pastel": _palette(
        pieces=("#8ecae6", "#ffe066", "#cdb4db", "#b7e4c7", "#ffb4a2", "#a2d2ff", "#ffd6a5"),
        garbage="#b0b0b8", bg="#f3eef7", ink="#332b3d", panel="#fffaff",
        panel_ink="#332b3d", accent="#9b7ede", frame="#d8cbe6",
    ),
    "neon": _palette(
        pieces=("#00f5ff", "#fff700", "#b026ff", "#39ff14", "#ff073a", "#1f6bff", "#ff8c00"),
        garbage="#5a5a70", bg="#08060f", ink="#f4f4ff", panel="#14101f",
        panel_ink="#e8e6ff", accent="#00f5ff", frame="#2a2040",
    ),
    "gameboy": _palette(
        pieces=("#0d330d", "#16340f", "#1e4212", "#274d15", "#0d330d", "#16340f", "#1e4212"),
        garbage="#4a6a1a", bg="#9bbc0f", ink="#0f380f", panel="#2a4a0f",
        panel_ink="#d8f08a", accent="#cfe88a", frame="#8b8b6b",
    ),
    "cga": _palette(
        pieces=("#55ffff", "#ffff55", "#ff55ff", "#55ff55", "#ff5555", "#5555ff", "#ffffff"),
        garbage="#aaaaaa", bg="#000000", ink="#ffffff", panel="#101010",
        panel_ink="#ffffff", accent="#55ffff", frame="#444444",
    ),
    "colorblind": _palette(
        pieces=("#56b4e9", "#f0e442", "#cc79a7", "#009e73", "#d55e00", "#0072b2", "#e69f00"),
        garbage="#999999", bg="#101418", ink="#f5f5f5", panel="#1a2026",
        panel_ink="#f5f5f5", accent="#56b4e9", frame="#33404a",
    ),
    "mono8": _palette(
        pieces=("#f2f2f2", "#dedede", "#c6c6c6", "#aeaeae", "#969696", "#808080", "#696969"),
        garbage="#666666", bg="#111111", ink="#f2f2f2", panel="#1c1c1c",
        panel_ink="#f2f2f2", accent="#d9d9d9", frame="#444444",
    ),
    "paper": _palette(
        pieces=("#1f6feb", "#9a6c08", "#7b2cbf", "#2d6a4f", "#c1121f", "#023e8a", "#d94f03"),
        garbage="#8d99ae", bg="#f7f3ea", ink="#1b1b1b", panel="#fffdf7",
        panel_ink="#1b1b1b", accent="#b23a48", frame="#c9c2b6",
    ),
    "two_tone": _palette(
        pieces=("#f4f4f4", "#2ec4b6", "#f4f4f4", "#2ec4b6", "#f4f4f4", "#2ec4b6", "#2ec4b6"),
        garbage="#8d99ae", bg="#101820", ink="#f2f2f2", panel="#1a2530",
        panel_ink="#f2f2f2", accent="#2ec4b6", frame="#2f3e4e",
    ),
    "arcade": _palette(
        pieces=("#00e5ff", "#ffea00", "#ff00e5", "#00ff66", "#ff3131", "#3d5afe", "#ff9100"),
        garbage="#5c5c6e", bg="#12040c", ink="#fff4e6", panel="#24101a",
        panel_ink="#fff4e6", accent="#ffea00", frame="#3a1a2a",
    ),
    "hue_rotated": _palette(
        pieces=("#ff7a59", "#59d8ff", "#ffd166", "#8bd450", "#d16bff", "#4d7cff", "#ff5c8a"),
        garbage="#8a8a9a", bg="#101a1a", ink="#eaffff", panel="#162626",
        panel_ink="#eaffff", accent="#ff7a59", frame="#2a4040",
    ),
}

PIECES: Final = "IOTSZJL"
PIECE_INDEX: Final = {piece: index for index, piece in enumerate(PIECES)}

UI_FAMILIES: Final = (
    "side", "minimal", "handheld", "arcade", "accessibility", "custom",
    "battle", "mobile", "console", "stream",
)

PIECE_STYLES: Final = ("flat", "bevel", "glossy", "pixel", "outline", "tile", "sticker")
GHOST_STYLES: Final = ("alpha", "outline", "dotted", "shadow", "none")
GRID_STYLES: Final = ("lines", "dots", "none")
FRAME_STYLES: Final = ("none", "thin", "bezel", "tv", "plastic")
PANEL_STYLES: Final = ("flat", "rounded", "glass", "pixel")
BACKGROUND_STYLES: Final = ("solid", "gradient", "stars", "noise", "grid", "light")
FONT_STYLES: Final = ("sans", "mono", "pixel")
EFFECT_STYLES: Final = ("bloom", "scanlines", "vignette", "grain", "aberration")
STAT_ITEMS: Final = ("score", "level", "lines", "time", "combo")


# --------------------------------------------------------------------------------------
# Client
# --------------------------------------------------------------------------------------

@dataclass(frozen=True)
class ClientV4:
    """One synthetic screenshot client.

    ``cell`` is the native playfield cell size; ``capture`` is the longest side of the saved
    capture.  ``aspect`` stretches the board (and its lattice) horizontally; it is deliberately
    close to 1 so that a 10x20 board still reads as a 10x20 board.
    """

    name: str
    family: str
    ui: str = "side"
    palette: str = "distinct"
    piece: str = "bevel"
    ghost: str = "alpha"
    grid: str = "lines"
    frame: str = "thin"
    panel: str = "rounded"
    background: str = "gradient"
    font: str = "sans"
    effects: tuple[str, ...] = ()
    cell: int = 22
    capture: int = 512
    aspect: float = 1.0
    queue_count: int = 4
    hold: bool = True
    queue_side: str = "right"
    hold_side: str = "left"
    stats: tuple[str, ...] = ("score", "level", "lines")
    logo: bool = False
    touch: bool = False
    webcam: bool = False
    chat: bool = False
    ad: bool = False
    garbage: bool = False
    players: int = 0
    rotate: float = 0.0
    perspective: float = 0.0
    blur: float = 0.0
    noise: float = 0.0
    jpeg: int | None = None
    crop: bool = False
    admitted: bool = True
    held_out: bool = False

    # Declared continuous appearance overrides (EXP-015).  Every default is neutral, so a client
    # that sets none of them renders byte-identically to the committed v4 pipeline and the
    # baseline gate stays reproducible.
    palette_pieces: tuple[str, ...] | None = None
    palette_garbage: str | None = None
    gamma: float = 1.0
    contrast: float = 1.0
    crop_fraction: float = 0.0

    def __post_init__(self) -> None:
        if not isinstance(self.name, str) or not self.name:
            raise ValueError("client name required")
        if not isinstance(self.family, str) or not self.family:
            raise ValueError("client family required")
        if self.ui not in UI_FAMILIES:
            raise ValueError(f"unknown ui family: {self.ui}")
        if self.palette not in PALETTES_V4:
            raise ValueError(f"unknown palette: {self.palette}")
        if self.piece not in PIECE_STYLES:
            raise ValueError(f"unknown piece style: {self.piece}")
        if self.ghost not in GHOST_STYLES:
            raise ValueError(f"unknown ghost style: {self.ghost}")
        if self.grid not in GRID_STYLES:
            raise ValueError(f"unknown grid style: {self.grid}")
        if self.frame not in FRAME_STYLES:
            raise ValueError(f"unknown frame style: {self.frame}")
        if self.panel not in PANEL_STYLES:
            raise ValueError(f"unknown panel style: {self.panel}")
        if self.background not in BACKGROUND_STYLES:
            raise ValueError(f"unknown background style: {self.background}")
        if self.font not in FONT_STYLES:
            raise ValueError(f"unknown font style: {self.font}")
        if any(effect not in EFFECT_STYLES for effect in self.effects):
            raise ValueError("unknown capture effect")
        if len(set(self.effects)) != len(self.effects):
            raise ValueError("capture effects must be unique")
        if not (10 <= self.cell <= 40):
            raise ValueError("cell must be in 10..40")
        if not (320 <= self.capture <= 1024):
            raise ValueError("capture must be in 320..1024")
        if not (0.85 <= self.aspect <= 1.15):
            raise ValueError("aspect must be in 0.85..1.15")
        if not (1 <= self.queue_count <= 5):
            raise ValueError("queue_count must be in 1..5")
        if self.queue_side not in ("left", "right", "top"):
            raise ValueError("queue_side must be left, right or top")
        if self.hold_side not in ("left", "right", "top"):
            raise ValueError("hold_side must be left, right or top")
        if any(item not in STAT_ITEMS for item in self.stats):
            raise ValueError("unknown stat item")
        if len(set(self.stats)) != len(self.stats):
            raise ValueError("stats must be unique")
        if self.players not in (0, 1, 2, 3, 4):
            raise ValueError("players must be in 0..4")
        if self.touch and self.ui not in ("mobile", "stream"):
            raise ValueError("touch controls only make sense on mobile/stream layouts")
        if self.webcam and self.ui != "stream":
            raise ValueError("webcam only makes sense on the stream layout")
        if self.chat and self.ui != "stream":
            raise ValueError("chat only makes sense on the stream layout")
        if self.ad and self.ui not in ("mobile", "stream"):
            raise ValueError("ad banner only makes sense on mobile/stream layouts")
        if not (0.0 <= self.blur <= 2.0):
            raise ValueError("blur must be in 0..2")
        if not (0.0 <= self.noise <= 0.20):
            raise ValueError("noise must be in 0..0.20")
        if self.jpeg is not None and not (30 <= self.jpeg <= 95):
            raise ValueError("jpeg must be in 30..95")
        if not (-8.0 <= self.rotate <= 8.0):
            raise ValueError("rotate must be in -8..8 degrees")
        if not (0.0 <= self.perspective <= 0.20):
            raise ValueError("perspective must be in 0..0.20")
        if self.held_out and not self.admitted:
            raise ValueError("a held-out client must still be admitted to its own split")
        if self.palette_pieces is not None:
            if len(self.palette_pieces) != len(PIECES):
                raise ValueError("palette_pieces must give one colour per piece")
            if any(not _is_hex(colour) for colour in self.palette_pieces):
                raise ValueError("palette_pieces must be #rrggbb colours")
        if self.palette_garbage is not None and not _is_hex(self.palette_garbage):
            raise ValueError("palette_garbage must be a #rrggbb colour")
        if not (0.70 <= self.gamma <= 1.40):
            raise ValueError("gamma must be in 0.70..1.40")
        if not (0.70 <= self.contrast <= 1.40):
            raise ValueError("contrast must be in 0.70..1.40")
        if not (0.0 <= self.crop_fraction <= 0.10):
            raise ValueError("crop_fraction must be in 0..0.10")


# --------------------------------------------------------------------------------------
# The clients
# --------------------------------------------------------------------------------------

# Training: 14 clients, six structural families.  These are the only clients a v4 reader may
# train on.  Development and audit hold out whole UI layouts, not palette variants.
TRAIN_CLIENTS_V4: Final = (
    ClientV4(
        "web_clean_v4", "guideline", ui="side", palette="distinct", piece="bevel",
        ghost="alpha", grid="lines", frame="bezel", panel="rounded", background="gradient",
        cell=24, capture=512, queue_count=5, stats=("score", "level", "lines"), logo=True,
    ),
    ClientV4(
        "web_glass_v4", "modern", ui="side", palette="pastel", piece="glossy",
        ghost="outline", grid="dots", frame="thin", panel="glass", background="gradient",
        effects=("bloom",), rotate=-0.5, blur=0.35, cell=22, capture=512, queue_count=5,
        stats=("score", "level", "lines", "time"), logo=True,
    ),
    ClientV4(
        "web_flat_v4", "minimal", ui="side", palette="two_tone", piece="flat",
        ghost="shadow", grid="none", frame="thin", panel="flat", background="solid",
        cell=22, capture=512, aspect=1.06, queue_count=3, stats=("score", "lines"),
    ),
    ClientV4(
        "minimal_dark_v4", "minimal", ui="minimal", palette="distinct", piece="flat",
        ghost="shadow", grid="dots", frame="none", panel="flat", background="solid",
        font="mono", jpeg=90, cell=22, capture=512, queue_count=5,
        stats=("score", "level"),
    ),
    ClientV4(
        "minimal_light_v4", "minimal", ui="minimal", palette="paper", piece="outline",
        ghost="outline", grid="none", frame="thin", panel="flat", background="light",
        font="mono", cell=22, capture=512, queue_count=3, stats=("score", "lines"),
        hold_side="right", queue_side="left",
    ),
    ClientV4(
        "handheld_dmg_v4", "handheld", ui="handheld", palette="gameboy", piece="pixel",
        ghost="alpha", grid="none", frame="plastic", panel="pixel", background="solid",
        font="pixel", cell=16, capture=512, queue_count=1, hold=False,
        queue_side="right", stats=("score",),
    ),
    ClientV4(
        "handheld_pocket_v4", "handheld", ui="handheld", palette="mono8", piece="pixel",
        ghost="alpha", grid="none", frame="plastic", panel="pixel", background="solid",
        font="pixel", cell=16, capture=384, queue_count=1, hold=False,
        queue_side="right", stats=("score", "lines"),
    ),
    ClientV4(
        "arcade_neon_v4", "arcade", ui="arcade", palette="neon", piece="glossy",
        ghost="alpha", grid="lines", frame="bezel", panel="rounded", background="stars",
        effects=("bloom", "scanlines"), cell=28, capture=640, queue_count=5,
        stats=("score", "level", "lines"), logo=True,
    ),
    ClientV4(
        "arcade_cga_v4", "arcade", ui="arcade", palette="cga", piece="bevel",
        ghost="shadow", grid="lines", frame="bezel", panel="flat", background="solid",
        font="pixel", effects=("scanlines", "grain"), cell=28, capture=640,
        queue_count=3, stats=("score",),
    ),
    ClientV4(
        "access_hc_v4", "accessibility", ui="accessibility", palette="colorblind",
        piece="flat", ghost="outline", grid="none", frame="thin", panel="flat",
        background="solid", cell=28, capture=512, queue_count=3,
        stats=("score", "level", "lines"),
    ),
    ClientV4(
        "access_large_v4", "accessibility", ui="accessibility", palette="distinct",
        piece="bevel", ghost="alpha", grid="lines", frame="thin", panel="rounded",
        background="light", cell=30, capture=512, aspect=0.96, queue_count=4,
        stats=("score", "level", "lines", "time"),
    ),
    ClientV4(
        "custom_glass_v4", "custom", ui="custom", palette="pastel", piece="sticker",
        ghost="alpha", grid="none", frame="none", panel="glass", background="gradient",
        cell=22, capture=512, queue_count=5, stats=("score", "level"),
        logo=True,
    ),
    ClientV4(
        "custom_tile_v4", "custom", ui="custom", palette="two_tone", piece="tile",
        ghost="dotted", grid="dots", frame="thin", panel="flat", background="noise",
        font="mono", rotate=0.7, noise=0.02, jpeg=86, cell=20, capture=512, queue_count=4,
        stats=("score", "lines"), hold_side="right", queue_side="left",
    ),
    ClientV4(
        "battle_v4", "battle", ui="battle", palette="distinct", piece="bevel",
        ghost="alpha", grid="lines", frame="bezel", panel="rounded", background="gradient",
        cell=22, capture=512, queue_count=5, stats=("score", "level", "lines"),
        garbage=True, players=2,
    ),
)

# Development: mobile and TV are structurally unseen in training.
DEV_CLIENTS_V4: Final = (
    ClientV4(
        "mobile_dark_v4", "mobile", ui="mobile", palette="hue_rotated", piece="glossy",
        ghost="alpha", grid="dots", frame="thin", panel="rounded", background="gradient",
        cell=30, capture=960, queue_count=3, stats=("score", "level"),
        touch=True, ad=True, held_out=True,
    ),
    ClientV4(
        "mobile_light_v4", "mobile", ui="mobile", palette="distinct", piece="bevel",
        ghost="outline", grid="lines", frame="thin", panel="flat", background="light",
        cell=28, capture=960, queue_count=4, stats=("score", "level", "lines"),
        touch=True, held_out=True,
    ),
    ClientV4(
        "console_tv_v4", "console", ui="console", palette="neon", piece="glossy",
        ghost="alpha", grid="lines", frame="tv", panel="rounded", background="gradient",
        effects=("bloom", "scanlines"), cell=28, capture=960, queue_count=5,
        stats=("score", "level", "lines"), garbage=True, players=2, held_out=True,
    ),
)

# Audit: stream layout and a mono console, both unseen in training.
AUDIT_CLIENTS_V4: Final = (
    ClientV4(
        "stream_dark_v4", "stream", ui="stream", palette="distinct", piece="bevel",
        ghost="alpha", grid="lines", frame="bezel", panel="rounded", background="gradient",
        effects=("grain",), cell=30, capture=960, queue_count=5,
        stats=("score", "level"), webcam=True, chat=True, held_out=True,
    ),
    ClientV4(
        "stream_neon_v4", "stream", ui="stream", palette="neon", piece="glossy",
        ghost="outline", grid="dots", frame="thin", panel="glass", background="stars",
        effects=("bloom", "grain"), rotate=0.3, blur=0.3, cell=30, capture=960,
        queue_count=4, stats=("score", "lines"), webcam=True, chat=True, ad=True,
        held_out=True,
    ),
    ClientV4(
        "console_green_v4", "console", ui="console", palette="gameboy", piece="pixel",
        ghost="none", grid="none", frame="tv", panel="pixel", background="solid",
        font="pixel", perspective=0.015, cell=26, capture=960, queue_count=3, hold=False,
        stats=("score", "lines"), players=2, held_out=True,
    ),
)

ALL_CLIENTS_V4: Final = TRAIN_CLIENTS_V4 + DEV_CLIENTS_V4 + AUDIT_CLIENTS_V4

CLIENTS_BY_NAME_V4: Final = {client.name: client for client in ALL_CLIENTS_V4}


# --------------------------------------------------------------------------------------
# Palette helpers
# --------------------------------------------------------------------------------------

def palette_v4(client: ClientV4) -> dict:
    """Return the client's palette, with piece colours in ``IOTSZJL`` order.

    A resolved-ink override (the declared palette jitter of the admitted population) replaces the
    named palette's piece and garbage colours.  Because ``ink_aliases_v4`` reads this function,
    a jittered ink that collides with another piece automatically becomes ``unknown`` in the
    labels and in the renderer's identifiability block - the label follows the drawn pixels.
    """
    palette = PALETTES_V4[client.palette]
    if client.palette_pieces is None and client.palette_garbage is None:
        return palette
    resolved = dict(palette)
    if client.palette_pieces is not None:
        resolved["pieces"] = tuple(client.palette_pieces)
    if client.palette_garbage is not None:
        resolved["garbage"] = client.palette_garbage
    return resolved


def piece_colour(client: ClientV4, piece: str) -> str:
    return palette_v4(client)["pieces"][PIECE_INDEX[piece]]


def ink_aliases_v4(client: ClientV4) -> tuple[str, ...]:
    """Piece types whose ink is shared with another piece type.

    A shared ink means the *type* is not recoverable from colour alone.  The board labels must
    say ``unknown`` for those cells rather than pretend the renderer knows the piece.
    """
    pieces = palette_v4(client)["pieces"]
    seen: dict[str, str] = {}
    aliases: list[str] = []
    for piece, colour in zip(PIECES, pieces):
        if colour in seen:
            aliases.append(piece)
            aliases.append(seen[colour])
        else:
            seen[colour] = piece
    return tuple(sorted(set(aliases)))


def known_piece_types(client: ClientV4) -> tuple[str, ...]:
    aliases = set(ink_aliases_v4(client))
    return tuple(piece for piece in PIECES if piece not in aliases)


def _validate_clients(clients: tuple[ClientV4, ...], label: str) -> None:
    names = [client.name for client in clients]
    if len(names) != len(set(names)):
        raise ValueError(f"{label} client names must be unique")
    if not all(client.admitted for client in clients):
        raise ValueError(f"{label} clients must be admitted to their split")
    for client in clients:
        if client.held_out != (label != "training"):
            raise ValueError(f"{client.name}: held_out does not match its split")


_validate_clients(TRAIN_CLIENTS_V4, "training")
_validate_clients(DEV_CLIENTS_V4, "development")
_validate_clients(AUDIT_CLIENTS_V4, "audit")

if set(client.name for client in TRAIN_CLIENTS_V4) & set(client.name for client in DEV_CLIENTS_V4):
    raise ValueError("training and development clients overlap")
if set(client.name for client in TRAIN_CLIENTS_V4) & set(client.name for client in AUDIT_CLIENTS_V4):
    raise ValueError("training and audit clients overlap")
if set(client.name for client in DEV_CLIENTS_V4) & set(client.name for client in AUDIT_CLIENTS_V4):
    raise ValueError("development and audit clients overlap")


# Layout families that are structurally held out of training.  This is asserted by the tests.
HELD_OUT_LAYOUTS: Final = frozenset({"mobile", "console", "stream"})


def sample_client_v4(group: int, view: int, split: str = "training",
                     space: str = "v4") -> ClientV4:
    """Deterministically select a client for ``(group, view)``, a split and a declared space.

    ``space="v4"`` is the committed baseline pool (14/3/3) and stays the default, so every
    existing case, receipt and drift probe keeps its identity.  ``space="v4b"`` is the admitted
    population of EXP-015: 20 training configurations and one out-of-band development client.
    """
    if space not in SPACES_V4:
        raise ValueError(f"unknown space: {space}")
    pool = split_clients_v4(split, space)
    if group < 0 or view < 0:
        raise ValueError("group must be >= 0 and view >= 0")
    return pool[(group * 13 + view * 5) % len(pool)]


def split_clients_v4(split: str, space: str = "v4") -> tuple[ClientV4, ...]:
    if space not in SPACES_V4:
        raise ValueError(f"unknown space: {space}")
    pools = {
        "v4": {"training": TRAIN_CLIENTS_V4, "development": DEV_CLIENTS_V4,
               "audit": AUDIT_CLIENTS_V4},
        "v4b": {"training": TRAIN_CLIENTS_V4B, "development": DEV_CLIENTS_V4B,
                "audit": AUDIT_CLIENTS_V4B},
    }[space]
    if split not in pools:
        raise ValueError(f"unknown split: {split}")
    return pools[split]


# --------------------------------------------------------------------------------------
# The admitted population (EXP-015): 20 training configurations, one out-of-band client
# --------------------------------------------------------------------------------------

SPACES_V4: Final = ("v4", "v4b")

# Six added training configurations.  Each is a distinct appearance family realized on a layout
# training already owns, so they add appearance variety without moving the structural holdout:
# no mobile, console or stream layout appears here.  They are additive - TRAIN_CLIENTS_V4 above
# is untouched, so every committed v4 case keeps its pixels.
TRAIN_CLIENTS_V4B_EXTRA: Final = (
    ClientV4(
        "web_grid_v4", "guideline_grid", ui="side", palette="hue_rotated", piece="tile",
        ghost="dotted", grid="dots", frame="bezel", panel="pixel", background="grid",
        cell=20, capture=448, queue_count=4, stats=("score", "level", "lines"), logo=True,
    ),
    ClientV4(
        "web_sticker_v4", "modern_sticker", ui="side", palette="arcade", piece="sticker",
        ghost="shadow", grid="none", frame="thin", panel="glass", background="stars",
        effects=("vignette",), cell=24, capture=544, aspect=0.94, queue_count=5,
        stats=("score", "level", "lines", "combo"),
    ),
    ClientV4(
        "minimal_pixel_v4", "minimal_pixel", ui="minimal", palette="mono8", piece="pixel",
        ghost="none", grid="dots", frame="none", panel="pixel", background="solid",
        font="pixel", cell=18, capture=416, queue_count=2, hold_side="right",
        stats=("score", "time"),
    ),
    ClientV4(
        "handheld_light_v4", "handheld_light", ui="handheld", palette="paper", piece="flat",
        ghost="alpha", grid="none", frame="plastic", panel="flat", background="light",
        font="mono", cell=14, capture=448, queue_count=1, hold=False, queue_side="right",
        stats=("score",),
    ),
    ClientV4(
        "arcade_tile_v4", "arcade_tile", ui="arcade", palette="two_tone", piece="tile",
        ghost="dotted", grid="lines", frame="bezel", panel="flat", background="noise",
        cell=26, capture=704, queue_count=4, effects=("grain",),
        stats=("score", "level", "lines"),
    ),
    ClientV4(
        "access_mono_v4", "accessibility_mono", ui="accessibility", palette="cga",
        piece="outline", ghost="shadow", grid="lines", frame="thin", panel="rounded",
        background="solid", font="mono", cell=32, capture=480, queue_count=3,
        stats=("score", "level", "lines", "time"),
    ),
)

# One added development configuration: the declared resolution-holdout client.  Its cell band is
# wholly below the 10-32 px training band, which is what PLAN Step 1b requires before a
# resolution-transfer claim exists.  It is deliberately outside the committed 500-case visual
# gate, which is a baseline-slice instrument and is not redefined here.
DEV_CLIENTS_V4B_EXTRA: Final = (
    ClientV4(
        "console_tiny_v4", "console_tiny", ui="console", palette="distinct", piece="bevel",
        ghost="alpha", grid="lines", frame="tv", panel="rounded", background="gradient",
        cell=10, capture=352, queue_count=3, players=2, held_out=True,
    ),
)

TRAIN_CLIENTS_V4B: Final = TRAIN_CLIENTS_V4 + TRAIN_CLIENTS_V4B_EXTRA
DEV_CLIENTS_V4B: Final = DEV_CLIENTS_V4 + DEV_CLIENTS_V4B_EXTRA
AUDIT_CLIENTS_V4B: Final = AUDIT_CLIENTS_V4
ALL_CLIENTS_V4B: Final = TRAIN_CLIENTS_V4B + DEV_CLIENTS_V4B + AUDIT_CLIENTS_V4B
CLIENTS_BY_NAME_V4B: Final = {client.name: client for client in ALL_CLIENTS_V4B}

_validate_clients(TRAIN_CLIENTS_V4B, "training")
_validate_clients(DEV_CLIENTS_V4B, "development")
_validate_clients(AUDIT_CLIENTS_V4B, "audit")
_v4b_names = [client.name for client in ALL_CLIENTS_V4B]
if len(_v4b_names) != len(set(_v4b_names)):
    raise ValueError("v4b client names must be unique")
_committed = {client.name: client for client in ALL_CLIENTS_V4}
for _client in ALL_CLIENTS_V4B:
    if _client.name in _committed and _committed[_client.name] != _client:
        raise ValueError(f"v4b redefines committed client {_client.name}")


# --------------------------------------------------------------------------------------
# Real-match clients (EXP-132).  Declared from the measured signature of the owner's six
# groups in docs/exp129-frame-audit.json - playfield pitch in pixels per cell, capture size,
# and the skin family - so that a corpus client reproduces the population the captures came
# from.  They are deliberately NOT part of ALL_CLIENTS_V4/V4B: the committed populations, the
# drift pins and every earlier receipt keep their identity, and a card that wants these
# clients names them.
# --------------------------------------------------------------------------------------

REAL_MATCH_TRAIN_CLIENTS_V4: Final = (
    ClientV4("realmatch_tetrio_singleplayer", "tetrio-singleplayer", ui="side",
             palette="distinct", piece="bevel", ghost="alpha", grid="lines", frame="thin",
             panel="rounded", background="gradient", cell=34, capture=1024, aspect=1.0,
             queue_count=5, stats=("score", "level", "lines"), logo=True),
    ClientV4("realmatch_tetrio_tetra_league", "tetrio-tetra-league", ui="side",
             palette="neon", piece="glossy", ghost="outline", grid="lines", frame="bezel",
             panel="glass", background="gradient", cell=28, capture=922, aspect=1.0,
             queue_count=4, stats=("score", "lines"), logo=True),
    ClientV4("realmatch_tetrio_quickplay", "tetrio-quickplay", ui="side",
             palette="pastel", piece="flat", ghost="shadow", grid="dots", frame="thin",
             panel="flat", background="solid", cell=20, capture=672, aspect=1.0,
             queue_count=3, stats=("score",)),
)

REAL_MATCH_HELDOUT_CLIENTS_V4: Final = (
    ClientV4("realmatch_fourtris", "fourtris", ui="side",
             palette="distinct", piece="bevel", ghost="alpha", grid="lines", frame="thin",
             panel="rounded", background="gradient", cell=36, capture=1024, aspect=1.0,
             queue_count=5, stats=("score", "lines"), held_out=True),
    ClientV4("realmatch_fourwide", "fourwide", ui="side",
             palette="gameboy", piece="flat", ghost="shadow", grid="none", frame="thin",
             panel="flat", background="solid", cell=26, capture=889, aspect=1.0,
             queue_count=3, stats=("score",), held_out=True),
    ClientV4("realmatch_blueprint", "blueprint", ui="side",
             palette="two_tone", piece="bevel", ghost="alpha", grid="lines", frame="thin",
             panel="flat", background="solid", cell=34, capture=1024, aspect=1.0,
             queue_count=4, stats=("score", "lines"), held_out=True),
)

REAL_MATCH_CLIENTS_V4: Final = REAL_MATCH_TRAIN_CLIENTS_V4 + REAL_MATCH_HELDOUT_CLIENTS_V4
_validate_clients(REAL_MATCH_TRAIN_CLIENTS_V4, "training")
_validate_clients(REAL_MATCH_HELDOUT_CLIENTS_V4, "audit")
REAL_MATCH_BY_NAME_V4: Final = {client.name: client for client in REAL_MATCH_CLIENTS_V4}
