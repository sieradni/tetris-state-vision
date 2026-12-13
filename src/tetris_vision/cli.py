"""Single finite entry point for state validation, synthetic data, reads and evaluation.

Every nonzero status this command line can produce is owned by
`tetris_vision.reasons.READ_REASONS`: a usage rejection raises `SystemExit` with
`usage-invalid`'s status, a missing optional dependency is `read-unavailable`, an
unusable request is one of the input reasons, and anything the registry cannot
classify is `internal-failure` with its exception named in `detail`. No path fires
a bare traceback, so a caller always gets an identifier to branch on.
"""
import argparse
import hashlib
import json
import sys
from pathlib import Path

from . import __version__
from .reasons import (DependencyMissing, InputError, REASON_EXITS, ReadError, reason_table)
from .state import VisionState, check


class _Parser(argparse.ArgumentParser):
    """A usage rejection is a documented reason, not argparse's bare exit `2`."""

    def error(self, message):
        self.print_usage(sys.stderr)
        print(f"{self.prog}: usage-invalid: {message}", file=sys.stderr)
        raise SystemExit(REASON_EXITS["usage-invalid"])


def _report(command, reason, detail):
    print(f"tetris-vision {command}: {reason}: {detail}", file=sys.stderr)
    return REASON_EXITS[reason]


def build_parser():
    """The one parser: a documented command line and the command line are the same text."""
    parser = _Parser(prog="tetris-vision")
    parser.add_argument("--version", action="version", version=f"%(prog)s {__version__}",
                        help="print the package version and exit")
    commands = parser.add_subparsers(dest="command", required=True)
    validate = commands.add_parser("validate", help="validate a rich state JSON")
    validate.add_argument("state", type=Path)
    read = commands.add_parser("read", help="read one image or a batch; documents need review, never accepted",
                               epilog=reason_table(), formatter_class=argparse.RawDescriptionHelpFormatter)
    read.add_argument("inputs", type=Path, nargs="+", metavar="INPUT",
                      help="an image, or a directory or several inputs for a batch")
    read.add_argument("--checkpoint", type=Path, required=True, metavar="CHECKPOINT",
                      help="a checkpoint artifact directory (its manifest.json and weights.pt), or "
                           "`example` for the small synthetic artifact the wheel carries "
                           "(a deterministic fit of the shipped generator, rebuilt by "
                           "scripts/build_example_checkpoint.py; no capture, no real image "
                           "and no accuracy claim), which needs no external file")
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
    picture = commands.add_parser("draw", help="draw a read document, or its state, as a PNG for a person")
    picture.add_argument("--input", type=Path, required=True, metavar="INPUT",
                         help="a read document, or a state JSON file")
    picture.add_argument("--out", type=Path, required=True, metavar="PNG",
                         help="the PNG file to write; parent folders are created")
    picture.add_argument("--cell", type=int, default=28, metavar="PIXELS",
                         help="cell edge in pixels, 8..64 (default 28)")
    update = commands.add_parser("update", help="check a wheel feed for a newer release, and apply it",
                                 epilog="A feed is a folder, a file:// URL or an http(s) URL that holds "
                                        "feed.json, the wheels it lists and a simple/ index; "
                                        "scripts/release.py feed writes one. The command installs the "
                                        "newest wheel the feed lists into this environment, then reports "
                                        "the version the environment holds. Exit 2 means the feed or the "
                                        "request is unusable and nothing was applied; exit 1 means the "
                                        "installer failed.",
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    update.add_argument("--feed", default=None, metavar="SOURCE",
                        help="a feed folder or URL; default: $TETRIS_VISION_FEED, then the saved "
                             "configuration")
    update.add_argument("--check", action="store_true",
                        help="report what the feed offers and change nothing")
    update.add_argument("--save", action="store_true",
                        help="remember --feed in the per-user configuration")
    update.add_argument("--config", type=Path, default=None, metavar="PATH",
                        help="the configuration file (default: the per-user one)")
    update.add_argument("--out", type=Path, default=None, metavar="PATH",
                        help="write the JSON result here as well")
    commands.add_parser("version", help="print tool, API, document and state versions as JSON")
    return parser


def main(argv=None):
    parser = build_parser()
    args = parser.parse_args(argv)
    try:
        return _dispatch(args)
    except ReadError as error:
        return _report(args.command, error.reason, error.detail)
    except Exception as error:
        return _report(args.command, "internal-failure", f"{type(error).__name__}: {error}")


def _dispatch(args):
    if args.command == "validate":
        try:
            state = VisionState.from_json(args.state.read_text(encoding="utf-8"))
        except (ValueError, OSError) as error:
            raise InputError(f"state is not a valid document: {error}") from error
        print(json.dumps({"valid": True, "schema_version": state.schema_version, "decision": state.decision}))
    elif args.command == "read":
        try:
            from .example import resolve_checkpoint
            from .runtime import ImageParser
            from .tool import (batch_document, batch_exit, exit_code, open_image, read_image,
                               write_document)
        except ImportError as error:
            raise DependencyMissing(f"optional train dependency required ({error})") from error
        checkpoint = resolve_checkpoint(args.checkpoint)
        single = len(args.inputs) == 1 and not args.inputs[0].is_dir()
        if single:
            image_parser = ImageParser.from_checkpoint(checkpoint)
            document = read_image(image_parser, open_image(args.inputs[0]),
                                  solver_hold=args.solver_hold, threads=args.threads)
            code = exit_code(document)
        else:
            document = batch_document(args.inputs, checkpoint=checkpoint,
                                      solver_hold=args.solver_hold, threads=args.threads)
            code = batch_exit(document)
        if args.out is None:
            print(json.dumps(document, indent=2, allow_nan=False))
        else:
            write_document(args.out, document)
        return code
    elif args.command == "update":
        from . import update as releases
        configuration = Path(args.config) if args.config else releases.config_path()
        try:
            source = releases.feed_of(args.feed, args.config)
            if args.save:
                releases.save_feed(source, args.config)
            record = configuration.parent / "last-update.json"
            result = (releases.check(source) if args.check
                      else releases.apply(source, report=record))
            if args.check:
                done = releases.last_update(record)
                if done is not None:
                    result["last_update"] = done
            if args.save:
                result["saved"] = configuration.as_posix()
        except releases.UpdateError as error:
            raise InputError(str(error)) from error
        text = json.dumps(result, indent=2)
        print(text)
        if args.out is not None:
            args.out.parent.mkdir(parents=True, exist_ok=True)
            args.out.write_text(text + "\n", encoding="utf-8")
    elif args.command == "version":
        from .api import version_info
        print(json.dumps(version_info()))
    elif args.command == "draw":
        from .draw import draw
        try:
            document = json.loads(args.input.read_text(encoding="utf-8"))
        except (OSError, ValueError) as error:
            raise InputError(f"document is not readable JSON: {error}") from error
        try:
            image = draw(document, cell=args.cell, path=args.out)
        except ValueError as error:
            raise InputError(f"document cannot be drawn: {error}") from error
        print(json.dumps({"out": args.out.as_posix(), "size": list(image.size), "cell": args.cell}))
    elif args.command == "generate":
        from .dataset import generate
        try:
            summary = generate(args.output, count=args.count, seed=args.seed, profile=args.profile)
        except ValueError as error:
            raise InputError(str(error)) from error
        print(json.dumps(summary))
    else:
        from .evaluate import Example, evaluate
        examples = []
        predictions = {}
        try:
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
            for line in args.predictions.read_text(encoding="utf-8").splitlines():
                record = json.loads(line)
                check(record["sample_id"] not in predictions, "duplicate prediction id")
                predictions[record["sample_id"]] = VisionState.from_dict(record["state"])
        except (ValueError, OSError, KeyError, TypeError) as error:
            raise InputError(f"manifest or predictions are unusable: {error}") from error
        print(json.dumps(evaluate(examples, predictions), indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
