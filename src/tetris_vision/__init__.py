"""Tetris state vision: a review-request read and its state contracts.

The supported Python surface is `tetris_vision.api`; it is importable without
the optional `train` extra and its version policy is in docs/RELEASES.md.
"""

__version__ = "0.5.11"

from . import api
from .api import API_VERSION, draw, read, read_many, version_info
from .reasons import ReadError

__all__ = ["__version__", "api", "API_VERSION", "draw", "read", "read_many", "version_info",
           "ReadError"]
