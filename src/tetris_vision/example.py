"""The example checkpoint the wheel carries, so a clean install can read without one.

The artifact is a deterministic fit of the committed model code on the project's
own synthetic generator at a declared seed, corpus, input size and step count -
no capture and no real image - and it exists so a user who has only the wheel can
run the documented quickstart. The fit is rebuilt by
`scripts/build_example_checkpoint.py` (EXP-128) and its facts are recorded in
`docs/example-checkpoint-r2.json`. Every read from it is a review request, never
an accuracy claim.
"""
from pathlib import Path

from .reasons import CheckpointMissing

EXAMPLE_CHECKPOINT = "example"
EXAMPLE_DIRECTORY = Path(__file__).parent/"example-checkpoint"
EXAMPLE_PARTS = ("manifest.json", "weights.pt")


def example_checkpoint() -> Path:
    """The packaged example checkpoint, or `checkpoint-missing` naming what is absent.

    A wheel that lost its package data must say so: `read --checkpoint example`
    exits `6` and names the packaged path instead of producing an empty read.
    """
    missing = [name for name in EXAMPLE_PARTS if not (EXAMPLE_DIRECTORY/name).is_file()]
    if missing:
        raise CheckpointMissing(
            f"the wheel's packaged example checkpoint is missing {', '.join(missing)} "
            f"at {EXAMPLE_DIRECTORY.as_posix()}: reinstall the distribution, or pass "
            f"--checkpoint with an artifact directory")
    return EXAMPLE_DIRECTORY


def resolve_checkpoint(path) -> Path:
    """`example` selects the packaged artifact; anything else is the path the caller named."""
    return example_checkpoint() if str(path) == EXAMPLE_CHECKPOINT else Path(path)
