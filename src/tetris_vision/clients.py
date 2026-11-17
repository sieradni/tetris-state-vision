"""The client zoo: visual grammars a trained reader must survive.

Each :class:`Client` is a generator config, not a post-processing preset. The palette decides
per-cell identifiability directly: two piece types drawn with the same ink are the same cell,
and no renderer trick may label them apart. Held-out clients are separate specs that the
training split never draws, so ``development`` measures transfer to a new generator config.

No hand-written reader lives here. Generation-side code may be as explicit as it needs to be:
the anti-hand-design rule in ``docs/DIRECTION.md`` governs what reads an image, not what
writes a synthetic one.
"""

from dataclasses import dataclass

PIECES = ("I", "O", "T", "S", "Z", "J", "L")

_BASE = {"I": "#20d8d8", "O": "#e8d020", "T": "#a050d8", "S": "#38c848",
         "Z": "#e04040", "J": "#3858d8", "L": "#e88830"}
_GARBAGE = "#7a7a86"


def _shift(colour, amount):
    value = int(colour[1:], 16)
    channels = [(value >> 16) & 255, (value >> 8) & 255, value & 255]
    channels = [min(255, max(0, channel + amount)) for channel in channels]
    return "#" + "".join(f"{channel:02x}" for channel in channels)


def _palette(pieces, garbage=_GARBAGE):
    return {**pieces, "G": garbage}


PALETTES = {
    "distinct": _palette(_BASE),
    "hue_rotated": _palette({piece: _shift(colour, 34) for piece, colour in _BASE.items()}),
    "two_colour": _palette({piece: ("#e05858" if piece in "IOTS" else "#5878e0")
                            for piece in PIECES}),
    "mono4": _palette({piece: ("#d8d8d8", "#a8a8a8", "#787878", "#484848")[index // 2]
                       for index, piece in enumerate(PIECES)}),
    "one_bit": _palette({piece: "#c4c8b4" for piece in PIECES}, garbage="#8c9080"),
    "inverted": _palette({piece: _shift(colour, -70) for piece, colour in _BASE.items()},
                         garbage="#3a3a44"),
    "same_pair": _palette({"I": "#38c8c8", "J": "#38c8c8", "O": "#c8b830", "T": "#c8b830",
                           "S": "#c05050", "Z": "#c05050", "L": "#8858c8"}),
    "garbage_distinct": _palette(_BASE, garbage="#f0f0f0"),
}


@dataclass(frozen=True)
class Client:
    name: str
    family: str
    palette: str
    skin: str
    background: str
    grid: bool
    border: bool
    rounded: bool
    shadow: bool
    glass: float
    queue_flow: str
    queue_side: str
    hold_side: str
    effects: tuple[str, ...]
    distractors: tuple[str, ...]
    occluders: tuple[str, ...]
    jpeg: int | None
    blur: float
    noise: float
    rotation: float
    aspect: float
    perspective: float
    cells: tuple[int, int]
    dpr: int
    queue_visibility: str = "visible"
    admitted: bool = True
    held_out: bool = False
    crop: bool = False


TRAIN_CLIENTS = (
    Client("web_clean", "guideline web", "distinct", "flat", "dark", True, True, False, False,
           0.96, "vertical", "right", "left", (), (), (), None, 0.0, 0.0, 0.0, 1.0, 0.0,
           (16, 24), 1),
    Client("web_bevel", "guideline web", "distinct", "bevel", "dark", True, True, False, True,
           0.94, "vertical", "right", "left", (), ("score", "level"), (), None, 0.0, 0.0,
           0.0, 1.0, 0.0, (14, 22), 1),
    Client("console_glow", "official console", "distinct", "glossy", "gradient", False, True,
           True, True, 0.90, "horizontal", "bottom", "top",
           ("bloom", "particles", "vignette", "glow"), ("score", "timer", "combo"), (), None,
           0.0, 0.0, 0.0, 1.0, 0.0, (16, 28), 2),
    Client("handheld_mono4", "monochrome handheld", "mono4", "flat", "light", True, True,
           False, False, 1.0, "vertical", "right", "left", ("scanlines",), ("score",), (),
           None, 0.4, 0.0, 0.0, 1.0, 0.0, (10, 14), 1),
    Client("mobile_portrait", "mobile portrait", "distinct", "flat", "dark", False, True, True,
           False, 0.92, "horizontal", "top", "right", ("motion_blur",),
           ("score", "timer", "ad", "tutorial_arrow", "cursor"), ("banner", "cursor"),
           None, 0.3, 0.0, 0.0, 1.0, 0.0, (10, 14), 3),
    Client("custom_tile", "custom skin", "same_pair", "tile", "noise", False, False, False,
           True, 0.88, "wrapped", "left", "right", ("grain",), ("combo",), (),
           74, 0.5, 0.02, 0.0, 1.06, 0.0, (16, 24), 1, crop=True),
    Client("overlay_stream", "spectator overlay", "two_colour", "bevel", "stars", False, True,
           True, True, 0.86, "vertical", "right", "left",
           ("scanlines", "aberration", "vignette"), ("chat", "webcam", "score"),
           ("chat", "panel_overlap"), 62, 0.6, 0.01, 0.0, 1.0, 0.0, (14, 20), 2),
    Client("accessibility_hc", "accessibility high contrast", "distinct", "outline", "solid",
           True, True, False, False, 1.0, "vertical", "right", "left", (), ("score",), (),
           None, 0.0, 0.0, 0.0, 1.0, 0.0, (24, 32), 1),
    Client("modified_transparent", "modified client", "hue_rotated", "flat", "gradient", False,
           False, True, False, 0.55, "wrapped", "left", "right", ("glow",),
           ("cursor",), ("piece_overlay",), None, 0.0, 0.0, 1.5, 1.12, 0.0, (20, 28), 1,
           crop=True),
    Client("handheld_dmg", "monochrome handheld", "one_bit", "flat", "light", True, True,
           False, False, 1.0, "vertical", "right", "left", ("scanlines",), ("score",),
           (), 55, 0.5, 0.0, 0.0, 1.0, 0.0, (10, 12), 1, queue_visibility="occluded"),
    Client("arena_bright", "guideline arena", "garbage_distinct", "bevel", "gradient",
           False, True, True, True, 0.90, "vertical", "right", "left", ("glow",),
           ("score", "garbage_meter"), (), None, 0.0, 0.0, 0.0, 1.0, 0.0, (28, 32), 1),
    Client("retro_crt", "modified retro", "inverted", "noise", "solid", True, True, False,
           False, 0.90, "horizontal", "bottom", "top", ("scanlines", "glow", "grain"),
           ("score", "garbage_meter"), (), 55, 0.8, 0.03, 0.0, 0.92, 0.0, (12, 16), 1,
           queue_visibility="occluded"),
)

DEV_CLIENTS = (
    Client("heldout_handheld_1bit", "monochrome handheld", "one_bit", "flat", "light", True,
           True, False, False, 1.0, "vertical", "left", "right", ("scanlines", "grain"),
           ("score", "level"), (), 50, 0.7, 0.01, 0.0, 1.0, 0.0, (10, 12), 1,
           queue_visibility="occluded", held_out=True),
    Client("heldout_custom_same", "custom skin", "two_colour", "noise", "noise", False, True,
           True, True, 0.90, "wrapped", "top", "bottom", ("bloom",), ("combo", "timer"),
           (), 70, 0.4, 0.02, -1.0, 1.04, 0.0, (14, 18), 2, crop=True, held_out=True),
    Client("heldout_mobile_dark", "mobile portrait", "hue_rotated", "outline", "dark", False,
           True, True, False, 0.88, "horizontal", "top", "left", ("vignette",),
           ("score", "cursor", "tutorial_arrow"), ("cursor",), 66, 0.5, 0.0, 0.0, 1.0,
           0.0, (10, 14), 3, held_out=True),
)

AUDIT_CLIENTS = (
    Client("review_lowres_8px", "review: 240p", "one_bit", "flat", "light", True, True, False,
           False, 1.0, "vertical", "right", "left", ("scanlines",), ("score",), (), 30, 1.4,
           0.05, 0.0, 1.0, 0.0, (8, 8), 1, admitted=False),
    Client("review_perspective_8", "review: perspective", "distinct", "flat", "dark", True,
           True, False, False, 0.95, "horizontal", "bottom", "left", (),
           ("score", "cursor"), ("banner",), None, 0.0, 0.0, 0.0, 1.0, 8.0, (16, 20), 1,
           admitted=False),
    Client("review_perspective_4", "review: perspective", "distinct", "bevel", "dark", True,
           True, False, False, 0.95, "vertical", "right", "left", (),
           ("score",), ("banner",), None, 0.0, 0.0, 0.0, 1.0, 4.0, (16, 20), 1,
           admitted=False),
    Client("review_perspective_6", "review: perspective", "hue_rotated", "glossy", "dark",
           True, True, True, True, 0.9, "wrapped", "right", "top", ("bloom",),
           ("combo",), (), None, 0.0, 0.0, 0.0, 1.0, 6.0, (16, 24), 2, admitted=False),
    Client("review_occluded", "review: occlusion", "distinct", "bevel", "dark", True, True,
           False, False, 0.9, "vertical", "right", "left", (),
           ("chat", "webcam"), ("banner", "chat"), None, 0.2, 0.0, 0.0, 1.0, 0.0,
           (14, 18), 1, admitted=False),
)

ALL_CLIENTS = TRAIN_CLIENTS + DEV_CLIENTS + AUDIT_CLIENTS


def palette(client):
    return PALETTES[client.palette]


def ink_aliases(client):
    """Piece types that share one ink, and therefore cannot be told apart per cell."""
    colours = palette(client)
    groups = {}
    for piece in PIECES:
        groups.setdefault(colours[piece].lower(), []).append(piece)
    return {piece: tuple(groups[colours[piece].lower()]) for piece in PIECES}


def identifiability(client):
    """Palette-only identifiability: known when a cell's ink names exactly one piece type."""
    aliases = ink_aliases(client)
    known = {piece for piece in PIECES if len(aliases[piece]) == 1}
    return {
        "known_types": sorted(known),
        "ambiguous": {piece: aliases[piece] for piece in PIECES if piece not in known},
    }


def sample_client(group, view, split):
    if split not in {"training", "development", "audit"}:
        raise ValueError("explicit corpus split required")
    pool = (TRAIN_CLIENTS if split == "training" else
            DEV_CLIENTS if split == "development" else ALL_CLIENTS)
    return pool[(group * 7 + view) % len(pool)]
