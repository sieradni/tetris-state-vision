"""Prove the built artifact: build the wheel, install it clean, drive every documented path.

A user who has only the wheel has no source tree on the import path, so this
instrument builds from the committed tree, creates one environment with the
`train` extra and one with only the base install, and drives the console script
and the in-process library from a scratch directory. Every documented exit code,
the document's schema and `review` guidance, `validate` and batch mode are checked
against what the docs say, and any disagreement fails the run with its name.

    python scripts/run_bounded.py --memory-mib 2048 --wall-seconds 900 --work-items 40 \
        --threads 1 --unpriced "<written reason>" --receipt runs/artifact-check-r1-job.json -- \
        .venv/Scripts/python.exe -X utf8 scripts/verify_artifact.py \
        --report docs/artifact-check-r1.json

The report carries the wheel's name, size and digest, the installed versions, the
two flows' facts, the exit matrix and the base install's `read-unavailable`.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import pathlib
import shutil
import subprocess
import sys
import tempfile
import zipfile

ROOT = pathlib.Path(__file__).resolve().parents[1]
EXIT_DOCS = {"needs-review": 0, "input-invalid": 2, "no-board-pixels": 3, "solver-refused": 4,
             "decode-failed": 5, "checkpoint-missing": 6, "usage-invalid": 9}
# A reason that writes a document says it in the document; the rest print it on standard error.
DOCUMENT_REASONS = frozenset({"needs-review", "no-board-pixels", "solver-refused"})
DEFAULT_CHECKPOINT = ROOT / "runs/attempts/m20-two-path-gate/m20-two-path-control-r1/checkpoint"


def run(arguments, *, cwd, env=None):
    done = subprocess.run([str(item) for item in arguments], cwd=cwd, capture_output=True,
                          text=True, env=env)
    return done.returncode, done.stdout.strip(), done.stderr.strip()


def check(condition, message):
    if not condition:
        raise SystemExit(f"artifact check failed: {message}")


def wheel_version(wheel: pathlib.Path) -> tuple[str, str]:
    with zipfile.ZipFile(wheel) as archive:
        names = archive.namelist()
        metadata = [name for name in names if name.endswith(".dist-info/METADATA")]
        check(len(metadata) == 1, "the wheel needs exactly one METADATA file")
        entries = [name for name in names if name.endswith(".dist-info/entry_points.txt")]
        check(len(entries) == 1, "the wheel needs exactly one entry_points.txt")
        check(archive.read(metadata[0]).decode().count("Name: tetris-state-vision") == 1,
              "the wheel's name is tetris-state-vision")
        scripts = [line.split(" = ")[0] for line in
                   archive.read(entries[0]).decode().splitlines() if " = " in line]
        data = [name for name in names
                if name.startswith("tetris_vision/") and not name.endswith(".py")]
        check(not data, f"the wheel carries files the code does not read: {data[:3]}")
        version = [line.split(": ")[1] for line in archive.read(metadata[0]).decode().splitlines()
                   if line.startswith("Version: ")][0]
    check(scripts == ["tetris-vision"], f"the console script is tetris-vision, got {scripts}")
    return version, scripts[0]


def python_of(environment: pathlib.Path) -> pathlib.Path:
    return environment / ("Scripts/python.exe" if os.name == "nt" else "bin/python")


def script_of(environment: pathlib.Path, name: str) -> pathlib.Path:
    return environment / ("Scripts" if os.name == "nt" else "bin") / (
        name + (".exe" if os.name == "nt" else ""))


def install(environment: pathlib.Path, target: str) -> None:
    executable = python_of(environment)
    code, out, err = run([sys.executable, "-m", "venv", environment], cwd=environment.parent)
    check(code == 0, f"the clean environment could not be created: {err}")
    code, out, err = run(["uv", "pip", "install", "--python", executable, target],
                         cwd=environment.parent)
    check(code == 0, f"the artifact did not install: {err[-600:]}")
    print(f"installed {target} into {environment.name}")


def fact(document: dict) -> dict:
    return {"exit": document["exit"], "schema_version": document["schema_version"],
            "decision": document["decision"], "reason": document["reason"],
            "review_status": document["review"]["status"],
            "review_rows": len(document["review"]["unresolved"]),
            "review_writes": sorted({row["write"] for row in document["review"]["unresolved"]}),
            "state_schema": document["state"]["schema_version"],
            "tool_version": document["tool_version"]}


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--report", type=pathlib.Path, required=True)
    parser.add_argument("--checkpoint", type=pathlib.Path, default=DEFAULT_CHECKPOINT)
    parser.add_argument("--keep", action="store_true", help="keep the scratch directory")
    args = parser.parse_args(argv)
    scratch = pathlib.Path(tempfile.mkdtemp(prefix="tetris-vision-artifact-"))
    try:
        wheel_dir = scratch / "dist"
        code, out, err = run(["uv", "build", "--wheel", "-o", wheel_dir], cwd=ROOT)
        check(code == 0, f"the wheel could not be built: {err[-600:]}")
        wheels = sorted(wheel_dir.glob("*.whl"))
        check(len(wheels) == 1, f"one wheel expected, got {[item.name for item in wheels]}")
        wheel = wheels[0]
        version, script = wheel_version(wheel)
        print("wheel", wheel.name, "version", version, "script", script)

        full = scratch / "full"
        install(full, f"{wheel}[train]")
        base = scratch / "base"
        install(base, str(wheel))

        cli = script_of(full, script)
        full_python = python_of(full)
        base_python = python_of(base)
        here = dict(cwd=scratch)

        generated = scratch / "input"
        code, out, err = run([cli, "generate", "--count", 1, "--seed", 20261202,
                              "--output", generated], **here)
        check(code == 0, f"generate failed from the install: {err[-600:]}")
        summary = json.loads(out)
        check(summary["generator_version"] == version,
              f"generate reports {summary['generator_version']}, wheel is {version}")
        image = generated / "state-20261202-empty-diverse-clean/image.png"
        check(image.is_file(), f"generate wrote no clean render at {image}")

        module = run([full_python, "-c", "import tetris_vision; print(tetris_vision.__file__)"],
                     **here)[1]
        check(("site-packages" in module or "dist-packages" in module),
              f"the import resolved outside the install: {module}")
        installed = run([full_python, "-c",
                         "import tetris_vision; print(tetris_vision.__version__)"], **here)[1]
        check(installed == version, f"code says {installed}, metadata says {version}")

        document_path = scratch / "cli.json"
        code, out, err = run([cli, "read", image, "--checkpoint", args.checkpoint,
                              "--out", document_path], **here)
        document = json.loads(document_path.read_text(encoding="utf-8"))
        document["exit"] = code
        check(code == EXIT_DOCS["needs-review"],
              f"read on a readable render exited {code}, docs say 0")
        check(document["schema_version"] == "1.4",
              f"the document schema is {document['schema_version']}, docs say 1.4")
        check(document["decision"] == "needs_review" and document["reason"] == "needs-review",
              f"the read decided {document['decision']} / {document['reason']}")
        check(document["review"]["status"] == "required",
              f"a review request carries review {document['review']['status']}")
        check(all(row["write"] in document["state"] for row in document["review"]["unresolved"]),
              "a review row names a field the state does not carry")
        check(document["tool_version"] == version,
              f"the document says {document['tool_version']}, wheel is {version}")
        print("cli", code, document["schema_version"], document["decision"],
              document["review"]["status"], len(document["review"]["unresolved"]))

        library_path = scratch / "library.json"
        program = (
            "import json, pathlib\n"
            "from tetris_vision import tool\n"
            "from tetris_vision.runtime import ImageParser\n"
            f"image = pathlib.Path({str(image)!r})\n"
            f"parser = ImageParser.from_checkpoint(pathlib.Path({str(args.checkpoint)!r}))\n"
            "document = tool.read_image(parser, tool.open_image(image))\n"
            "document['exit'] = tool.exit_code(document)\n"
            f"pathlib.Path({str(library_path)!r}).write_text(json.dumps(document), encoding='utf-8')\n")
        code, out, err = run([full_python, "-c", program], **here)
        check(code == 0, f"the library flow failed: {err[-600:]}")
        library = json.loads(library_path.read_text(encoding="utf-8"))
        for field in ("state", "review", "abstentions", "reason", "decision", "schema_version",
                      "tool_version"):
            check(library[field] == document[field], f"the library's {field} differs from the CLI's")
        print("library", library["exit"], library["review"]["status"], "matches the CLI")

        valid = scratch / "state.json"
        valid.write_text(json.dumps(document["state"]), encoding="utf-8")
        code, out, err = run([cli, "validate", valid], **here)
        check(code == 0 and json.loads(out)["valid"] is True,
              f"validate failed on the document's own state: {code} {err[-300:]}")
        validate_fact = json.loads(out)

        cases = scratch / "cases"
        cases.mkdir()
        (cases / "text.png").write_text("not an image", encoding="utf-8")
        (cases / "clear.png").write_bytes(transparent_png())
        (cases / "empty-checkpoint").mkdir()
        matrix = {}
        for reason, arguments in (
                ("input-invalid", ["read", cases / "missing.png", "--checkpoint", args.checkpoint]),
                ("decode-failed", ["read", cases / "text.png", "--checkpoint", args.checkpoint]),
                ("checkpoint-missing", ["read", image, "--checkpoint", cases / "empty-checkpoint"]),
                ("no-board-pixels", ["read", cases / "clear.png", "--checkpoint", args.checkpoint]),
                ("solver-refused", ["read", image, "--checkpoint", args.checkpoint,
                                    "--solver-hold", "available"]),
                ("usage-invalid", ["read", image, "--checkpoint", args.checkpoint, "--bogus"])):
            code, out, err = run([cli, *arguments], **here)
            check(code == EXIT_DOCS[reason], f"{reason} exited {code}, docs say {EXIT_DOCS[reason]}")
            check("Traceback" not in err and "Traceback" not in out,
                  f"{reason} fired a bare traceback")
            if reason in DOCUMENT_REASONS:
                printed = json.loads(out)
                check(printed["reason"] == reason,
                      f"{reason} wrote a document whose reason is {printed['reason']}")
                check(printed["schema_version"] == "1.4", f"{reason} wrote another schema")
                check(not err.strip(), f"{reason} wrote to stderr as well: {err[:200]}")
            else:
                check(f": {reason}:" in err, f"{reason} did not print its identifier: {err[:200]}")
                check(not out.strip(), f"{reason} printed a document it never wrote")
            matrix[reason] = code
        print("exit matrix", matrix)

        batch_path = scratch / "batch.json"
        code, out, err = run([cli, "read", generated, "--checkpoint", args.checkpoint,
                              "--out", batch_path], **here)
        batch = json.loads(batch_path.read_text(encoding="utf-8"))
        check(code == 0, f"the batch exited {code}")
        check(batch["schema_version"] == "1.4", "the batch document schema is not 1.4")
        check(batch["summary"]["excluded"] == 21,
              f"the batch excluded {batch['summary']['excluded']} pages, expected 21")
        check(sum(batch["summary"]["by_review"].values()) == batch["summary"]["images"],
              "every batch record's review status is counted")
        print("batch", batch["summary"]["images"], batch["summary"]["excluded"],
              batch["summary"]["by_review"])

        code, out, err = run([base_python, "-c", "import tetris_vision; "
                                                 "print(tetris_vision.__version__)"], **here)
        check(code == 0 and out == version, f"the base install does not import: {err[-300:]}")
        code, out, err = run([script_of(base, script), "read", image,
                              "--checkpoint", args.checkpoint], **here)
        check(code == 8, f"a base install without the extra exited {code}, docs say 8")
        check("read-unavailable" in err, f"a base install did not name read-unavailable: {err[:200]}")
        code, out, err = run([script_of(base, script), "generate", "--count", 1,
                              "--seed", 20261202, "--output", scratch / "base-demo"], **here)
        check(code == 0, f"a base install cannot generate: {err[-300:]}")
        print("base install", 8, "read-unavailable", "generate", "complete")

        report = {
            "check": "artifact",
            "wheel": {"name": wheel.name, "version": version,
                      "bytes": wheel.stat().st_size,
                      "sha256": hashlib.sha256(wheel.read_bytes()).hexdigest(),
                      "console_script": script},
            "install": {"full": "the wheel with the train extra", "base": "the wheel alone",
                        "import": module.replace(os.sep, "/")},
            "versions": {"metadata": version, "code": installed,
                          "document": document["tool_version"], "generator": summary["generator_version"],
                          "python": sys.version.split()[0]},
            "cli": fact(document),
            "library": {"agrees": True,
                         "fields": ["state", "review", "abstentions", "reason", "decision",
                                     "schema_version", "tool_version"]},
            "document": {"schema_version": document["schema_version"],
                          "state_schema": document["state"]["schema_version"],
                          "review_status": document["review"]["status"],
                          "review_rows": len(document["review"]["unresolved"]),
                          "review_writes": sorted({row["write"]
                                                    for row in document["review"]["unresolved"]}),
                          "abstentions": document["abstentions"]},
            "validate": validate_fact,
            "exit_matrix": matrix,
            "batch": {"images": batch["summary"]["images"],
                       "excluded": batch["summary"]["excluded"],
                       "by_review": batch["summary"]["by_review"]},
            "base_install": {"read": 8, "reason": "read-unavailable", "generate": "complete"},
            "note": "One build on one host; the wheel is a release artifact, not a published release.",
        }
        args.report.parent.mkdir(parents=True, exist_ok=True)
        temporary = args.report.with_suffix(args.report.suffix + ".tmp")
        temporary.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
        temporary.replace(args.report)
        print("report", args.report)
        return 0
    finally:
        if args.keep:
            print("scratch kept at", scratch)
        else:
            shutil.rmtree(scratch, ignore_errors=True)


def transparent_png() -> bytes:
    """A one-colour transparent PNG, built here so the check needs no imaging library."""
    import struct
    import zlib

    def chunk(tag, payload):
        return (struct.pack(">I", len(payload)) + tag + payload
                + struct.pack(">I", zlib.crc32(tag + payload) & 0xFFFFFFFF))

    header = struct.pack(">IIBBBBB", 160, 192, 8, 6, 0, 0, 0)
    rows = b"".join(b"\x00" + bytes((255, 0, 0, 0))*160 for _ in range(192))
    return (b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", header)
            + chunk(b"IDAT", zlib.compress(rows, 9)) + chunk(b"IEND", b""))


if __name__ == "__main__":
    raise SystemExit(main())
