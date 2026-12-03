"""Single finite entry point for state validation, synthetic data, reads and evaluation."""
import argparse
import hashlib
import json
import sys
from pathlib import Path

from .reasons import reason_table
from .state import VisionState, check


def main(argv=None):
    parser = argparse.ArgumentParser(prog="tetris-vision")
    commands = parser.add_subparsers(dest="command", required=True)
    validate = commands.add_parser("validate", help="validate a rich state JSON")
    validate.add_argument("state", type=Path)
    read = commands.add_parser("read", help="read one image or a batch; documents need review, never accepted",
                               epilog=reason_table(), formatter_class=argparse.RawDescriptionHelpFormatter)
    read.add_argument("inputs", type=Path, nargs="+", metavar="INPUT",
                      help="an image, or a directory or several inputs for a batch")
    read.add_argument("--checkpoint", type=Path, required=True)
    read.add_argument("--out", type=Path)
    read.add_argument("--solver-hold", choices=("available", "unavailable"))
    read.add_argument("--threads", type=int, default=1, metavar="N",
                      help="CPU thread count 1..32; the default of 1 is the basis every published "
                           "figure is quoted at. On one measured host 4 threads read the same renders "
                           "2.34x faster per image (docs/READ_TOOL.md section 7).")
    demo = commands.add_parser("generate", help="generate 1..64 five-image counterfactual groups")
    demo.add_argument("--output", type=Path, required=True)
    demo.add_argument("--count", type=int, default=3)
    demo.add_argument("--seed", type=int, default=20261025)
    demo.add_argument("--profile", choices=("foundation", "diverse"), default="diverse")
    score = commands.add_parser("evaluate", help="score predictions against a manifest; missing predictions fail")
    score.add_argument("--manifest", type=Path, required=True)
    score.add_argument("--predictions", type=Path, required=True)
    args = parser.parse_args(argv)
    if args.command == "validate":
        state = VisionState.from_json(args.state.read_text(encoding="utf-8"))
        print(json.dumps({"valid": True, "schema_version": state.schema_version, "decision": state.decision}))
    elif args.command == "read":
        try:
            from .runtime import ImageParser
            from .reasons import REASON_EXITS, ReadError
            from .tool import (batch_document, batch_exit, exit_code, open_image, read_image,
                               write_document)
        except ImportError as error:
            print(f"tetris-vision read: optional train dependency required ({error})", file=sys.stderr)
            return 2
        single = len(args.inputs) == 1 and not args.inputs[0].is_dir()
        try:
            if single:
                image_parser = ImageParser.from_checkpoint(args.checkpoint)
                document = read_image(image_parser, open_image(args.inputs[0]),
                                      solver_hold=args.solver_hold, threads=args.threads)
                code = exit_code(document)
            else:
                document = batch_document(args.inputs, checkpoint=args.checkpoint,
                                          solver_hold=args.solver_hold, threads=args.threads)
                code = batch_exit(document)
        except ReadError as error:
            print(f"tetris-vision read: {error.reason}: {error.detail}", file=sys.stderr)
            return REASON_EXITS[error.reason]
        if args.out is None:
            print(json.dumps(document, indent=2, allow_nan=False))
        else:
            write_document(args.out, document)
        return code
    elif args.command == "generate":
        from .dataset import generate
        print(json.dumps(generate(args.output, count=args.count, seed=args.seed, profile=args.profile)))
    else:
        from .evaluate import Example, evaluate
        examples = []
        root = args.manifest.resolve().parent
        for line in args.manifest.read_text(encoding="utf-8").splitlines():
            record = json.loads(line)
            state_path = (root / record["state"]).resolve()
            check(state_path.is_relative_to(root), "state path escapes manifest root")
            if "state_sha256" in record:
                check(hashlib.sha256(state_path.read_bytes()).hexdigest() == record["state_sha256"],
                      "state checksum mismatch")
            target = VisionState.from_json(state_path.read_text(encoding="utf-8"))
            examples.append(Example(record["sample_id"], record["group_id"], record["family"], target))
        predictions = {}
        for line in args.predictions.read_text(encoding="utf-8").splitlines():
            record = json.loads(line)
            check(record["sample_id"] not in predictions, "duplicate prediction id")
            predictions[record["sample_id"]] = VisionState.from_dict(record["state"])
        print(json.dumps(evaluate(examples, predictions), indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
