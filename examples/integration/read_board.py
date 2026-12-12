"""Read one board through the supported Python API and print what a caller may use.

    python examples/integration/read_board.py board.png --checkpoint example

The exit status is the read's own reason code (docs/READ_TOOL.md section 4). Every
document is a review request; `--document` prints the whole JSON document.

This example is the contract a host program integrates: check the versions, read,
branch on `decision`, and build a work screen from `review.unresolved`.
"""
import argparse
import json

from tetris_vision import api


def summarize(document):
    """The few fields a host shows before it opens the review worklist."""
    state = document["state"]
    rows = state["board"]["rows"] if state["board"] else []
    settled = sum(cell["occupied"] is not None for row in rows for cell in row)
    return {"decision": document["decision"],
            "reason": document["reason"],
            "tool_version": document["tool_version"],
            "schema_version": document["schema_version"],
            "api_version": api.API_VERSION,
            "model_id": document["model_id"],
            "settled_cells": settled,
            "board_cells": len(rows)*10,
            "review_status": document["review"]["status"],
            "review_rows": len(document["review"]["unresolved"])}


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("image", help="a board image path")
    parser.add_argument("--checkpoint", default="example",
                        help="`example` for the packaged synthetic artifact, or an "
                             "artifact directory with manifest.json and weights.pt")
    parser.add_argument("--document", action="store_true",
                        help="print the whole document instead of the summary")
    args = parser.parse_args(argv)
    try:
        document = api.read(args.image, checkpoint=args.checkpoint)
    except api.ReadError as error:
        print(json.dumps({"reason": error.reason, "detail": error.detail}))
        return api.EXIT_CODES[error.reason]
    print(json.dumps(document if args.document else summarize(document), indent=2))
    return api.EXIT_CODES[document["reason"]]


if __name__ == "__main__":
    raise SystemExit(main())
