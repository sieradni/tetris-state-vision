"""Prove the built artifact: build the wheel, install it clean, follow the quickstart verbatim.

A user who has only the wheel has no source tree on the import path and no checkpoint
to supply, so this instrument builds from the committed tree, creates one environment
with the `train` extra and one with only the base install, and runs the documented
commands from a scratch directory. Everything is read from the artifact the wheel
carries (`--checkpoint example`); no file from the checkout is copied in. The
documented exits, `validate`, batch mode, the library flow and the base install are
checked against what the docs say, and the packaged data is then removed so the
missing-asset path is proven to be a documented exit rather than an empty read.

    python scripts/run_bounded.py --memory-mib 2048 --wall-seconds 900 --work-items 60 \
        --threads 1 --unpriced "<written reason>" --receipt runs/artifact-check-r4-job.json -- \
        .venv/Scripts/python.exe -X utf8 scripts/verify_artifact.py \
        --report docs/artifact-check-r2.json

The report carries the wheel's name, size and digest, the installed versions, the
packaged artifact's manifest, the two flows' facts, the exit matrix, the base
install's `read-unavailable` and the missing-data exit.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import pathlib
import shutil
import socket
import subprocess
import sys
import tempfile
import time
import urllib.request
import zipfile

ROOT = pathlib.Path(__file__).resolve().parents[1]
EXIT_DOCS = {"needs-review": 0, "input-invalid": 2, "no-board-pixels": 3, "solver-refused": 4,
             "decode-failed": 5, "checkpoint-missing": 6, "usage-invalid": 9}
# A reason that writes a document says it in the document; the rest print it on standard error.
DOCUMENT_REASONS = frozenset({"needs-review", "no-board-pixels", "solver-refused"})
EXAMPLE = "example"
PROVENANCE = "synthetic-example-checkpoint"


def run(arguments, *, cwd):
    done = subprocess.run([str(item) for item in arguments], cwd=cwd, capture_output=True,
                          text=True)
    return done.returncode, done.stdout.strip(), done.stderr.strip()


def check(condition, message):
    if not condition:
        raise SystemExit(f"artifact check failed: {message}")


def wheel_facts(wheel: pathlib.Path) -> dict:
    with zipfile.ZipFile(wheel) as archive:
        names = archive.namelist()
        metadata = [name for name in names if name.endswith(".dist-info/METADATA")]
        entries = [name for name in names if name.endswith(".dist-info/entry_points.txt")]
        check(len(metadata) == 1, "the wheel needs exactly one METADATA file")
        check(len(entries) == 1, "the wheel needs exactly one entry_points.txt")
        manifest = archive.read(metadata[0]).decode()
        check(manifest.count("Name: tetris-state-vision") == 1,
              "the wheel's name is tetris-state-vision")
        version = [line.split(": ")[1] for line in manifest.splitlines()
                   if line.startswith("Version: ")][0]
        scripts = [line.split(" = ")[0] for line in archive.read(entries[0]).decode().splitlines()
                   if " = " in line]
        data = sorted(name for name in names if name.startswith("tetris_vision/")
                      and not name.endswith(".py"))
        example = {name: hashlib.sha256(archive.read(name)).hexdigest()
                   for name in data if name.startswith("tetris_vision/example-checkpoint/")}
        record = json.loads(archive.read("tetris_vision/example-checkpoint/manifest.json")
                            .decode()) if example else {}
    check(scripts == ["tetris-vision"], f"the console script is tetris-vision, got {scripts}")
    check(data == ["tetris_vision/example-checkpoint/manifest.json",
                   "tetris_vision/example-checkpoint/panel-reader/manifest.json",
                   "tetris_vision/example-checkpoint/panel-reader/weights.pt",
                   "tetris_vision/example-checkpoint/weights.pt"],
          f"the wheel carries files the code does not read: {data}")
    metadata = record.get("metadata", {})
    check(metadata.get("provenance") == PROVENANCE,
          "the packaged example artifact is not labelled synthetic")
    check(metadata.get("trained") is True, "the packaged example artifact is not a fit")
    check(type(metadata.get("steps")) is int and metadata["steps"] > 0,
          "the packaged example artifact names no fit steps")
    check(metadata.get("corpus", {}).get("images") == 36,
          "the packaged example artifact names no declared corpus")
    check("no accuracy claim" in metadata.get("note", ""),
          "the packaged example artifact carries no accuracy disclaimer")
    return {"version": version, "script": scripts[0], "data": data, "example": record}


def python_of(environment: pathlib.Path) -> pathlib.Path:
    return environment / ("Scripts/python.exe" if os.name == "nt" else "bin/python")


def script_of(environment: pathlib.Path, name: str) -> pathlib.Path:
    return environment / ("Scripts" if os.name == "nt" else "bin") / (
        name + (".exe" if os.name == "nt" else ""))


def install(environment: pathlib.Path, target: str) -> None:
    code, out, err = run([sys.executable, "-m", "venv", environment], cwd=environment.parent)
    check(code == 0, f"the clean environment could not be created: {err}")
    code, out, err = run(["uv", "pip", "install", "--python", python_of(environment), target],
                         cwd=environment.parent)
    check(code == 0, f"the artifact did not install: {err[-600:]}")
    print(f"installed {target} into {environment.name}")


# The review rows the console check can fill in by itself.
RECORDABLE = frozenset({"untyped_occupied_cells", "hold_status"})


def board_errors(state: dict, truth: dict) -> int:
    """Cells of a read that are not as the generator drew them; an unsettled cell counts."""
    return sum(read["occupied"] is not drawn["occupied"]
               for read_row, drawn_row in zip(state["board"]["rows"], truth["board"]["rows"], strict=True)
               for read, drawn in zip(read_row, drawn_row, strict=True))


def picture_with_work(records: list) -> pathlib.Path | None:
    """The first picture of a batch whose read leaves a person a slot this check can fill in.

    No fixed picture will do: a better read leaves less to review, and may leave nothing (V-518).
    """
    for record in records:
        rows = record.get("review", {}).get("unresolved", ())
        if rows and rows[0]["abstention"] in RECORDABLE:
            return pathlib.Path(record["input"])
    return None


def fact(document: dict) -> dict:
    return {"exit": document["exit"], "schema_version": document["schema_version"],
            "decision": document["decision"], "reason": document["reason"],
            "review_status": document["review"]["status"],
            "review_rows": len(document["review"]["unresolved"]),
            "review_writes": sorted({row["write"] for row in document["review"]["unresolved"]}),
            "state_schema": document["state"]["schema_version"],
            "tool_version": document["tool_version"], "model_id": document["model_id"]}


def free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as probe:
        probe.bind(("127.0.0.1", 0))
        return probe.getsockname()[1]


def http_json(url, payload=None, *, method=None, timeout=120.0):
    data = None if payload is None else json.dumps(payload).encode("utf-8")
    headers = {"Content-Type": "application/json"} if data is not None else {}
    request = urllib.request.Request(url, data=data, headers=headers, method=method)
    with urllib.request.urlopen(request, timeout=timeout) as response:
        return json.loads(response.read()), response


def console_flow(scratch: pathlib.Path, python: pathlib.Path, image: pathlib.Path, version: str) -> dict:
    """Review the installed wheel's read in the console and export a pair the validator accepts.

    The console is started by the clean environment's interpreter, so its own code
    is the wheel it reads with and no checkout source is on the child's path. The
    page is driven over loopback HTTP; the exported read is compared with the
    stored bytes, and the exported review record is validated by the installed
    package.
    """
    state_dir = scratch / "console"
    port = free_port()
    environment = {key: value for key, value in os.environ.items() if key != "PYTHONPATH"}
    process = subprocess.Popen([str(python), str(ROOT / "tools" / "viewer" / "server.py"),
                                "--state-dir", str(state_dir), "--checkpoint", EXAMPLE,
                                "--port", str(port)],
                               cwd=str(scratch), env=environment, stdout=subprocess.PIPE,
                               stderr=subprocess.PIPE, text=True, encoding="utf-8",
                               errors="replace")
    try:
        # The first health call imports the reader and its torch dependency, which can take
        # several seconds on a cold install; a slow cold start is not a console that never
        # started, so the probe waits while the startup budget lasts.
        deadline = time.monotonic() + 120
        while True:
            try:
                urllib.request.urlopen(f"http://127.0.0.1:{port}/api/health", timeout=10)
                break
            except OSError:
                if time.monotonic() > deadline:
                    process.terminate()
                    out, err = process.communicate(timeout=10)
                    raise SystemExit("the review console did not become ready: "
                                     f"stdout={out[-1500:]!r} stderr={err[-1500:]!r}")
                time.sleep(.25)
        console_url = f"http://127.0.0.1:{port}"
        payload, _ = http_json(f"{console_url}/api/read",
                               {"inputs": [str(image)], "checkpoint": EXAMPLE},
                               method="POST", timeout=180)
        check(payload.get("ok") is True, f"the console's read failed: {payload.get('outcome')}")
        check(payload["outcome"]["exit"] == EXIT_DOCS["needs-review"],
              f"the console's read exited {payload['outcome']['exit']}")
        check(payload["document"]["decision"] == "needs_review",
              "the console's read is not a review request")
        session = payload["session"]["id"]
        check(payload["review"]["status"] == "none", "a new session already carries a record")
        rows = payload["worklist"]["rows"]
        check(rows, "the console's worklist is empty")
        work = rows[0]
        entry = {"abstention": work["abstention"], "write": work["write"],
                 "slot": work["slot"], "coordinates": None, "value": None,
                 "source": "reviewer"}
        if work["abstention"] == "untyped_occupied_cells":
            board_rows = payload["document"]["state"]["board"]["rows"]
            found = next(((row, column) for row, cells in enumerate(board_rows)
                          for column, cell in enumerate(cells)
                          if cell.get("occupied") is True
                          and cell.get("semantic") is None), None)
            check(found is not None, "the worklist names no untyped occupied cell")
            entry["coordinates"] = {"row": found[0], "column": found[1]}
            entry["value"] = "I"
        elif work["abstention"] == "hold_status":
            entry["value"] = {"status": "empty", "piece": None}
        else:
            raise SystemExit("artifact check failed: the console worklist names an "
                             f"abstention this check cannot record: {work['abstention']}")
        record = payload["skeleton"]
        record["entries"] = [entry]
        saved, _ = http_json(f"{console_url}/api/session/{session}/review", record,
                              method="PUT")
        check(saved.get("ok") is True, "the console refused the review record")
        stored, _ = http_json(f"{console_url}/api/session/{session}")
        check(stored["review"]["status"] == "valid",
              f"the stored record is not valid: {stored['review'].get('errors')}")
        exported_read = scratch / "exported-read.json"
        with urllib.request.urlopen(f"{console_url}/api/session/{session}/export/read.json") as body:
            exported_read.write_bytes(body.read())
        exported_review = scratch / "exported-review.json"
        with urllib.request.urlopen(f"{console_url}/api/session/{session}/export/review.json") as body:
            exported_review.write_bytes(body.read())
        check(exported_read.read_bytes() == pathlib.Path(payload["read"]["path"]).read_bytes(),
              "the console's exported read differs from the stored read")
        validator = str(ROOT / "tools" / "viewer" / "review_record.py")
        code, out, err = run([str(python), validator, "--read", str(exported_read),
                              "--review", str(exported_review)], cwd=scratch)
        check(code == 0, f"the exported pair was refused: {err[-600:]}")
        check(json.loads(out)["valid"] is True, "the exported pair has no valid fact")
        return {"url": "http://127.0.0.1:<port>", "session": session,
                "exit": payload["outcome"]["exit"], "tool_version": version,
                "review_rows": len(rows), "recorded_entries": 1,
                "exported_read": exported_read.name, "exported_review": exported_review.name,
                "exported_read_matches_stored": True, "validator_exit": code,
                "review_status": stored["review"]["status"]}
    finally:
        if process.poll() is None:
            process.terminate()
        try:
            process.wait(timeout=30)
        except subprocess.TimeoutExpired:
            process.kill()


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--report", type=pathlib.Path, required=True)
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
        facts = wheel_facts(wheel)
        version = facts["version"]
        print("wheel", wheel.name, "version", version, "script", facts["script"],
              "data", facts["data"])

        full = scratch / "full"
        install(full, f"{wheel}[train]")
        base = scratch / "base"
        install(base, str(wheel))

        cli = script_of(full, facts["script"])
        full_python = python_of(full)
        base_python = python_of(base)
        packaged = full / "Lib/site-packages/tetris_vision/example-checkpoint"
        if os.name != "nt":
            packaged = next(full.glob("lib/python*/site-packages/tetris_vision/example-checkpoint"))
        check(packaged.is_dir(), f"the installed package carries no example checkpoint at {packaged}")
        check((packaged/"weights.pt").is_file(), "the installed example checkpoint has no weights")
        installed_example = json.loads((packaged/"manifest.json").read_text(encoding="utf-8"))
        check(installed_example == facts["example"],
              "the installed manifest differs from the wheel's")
        print("packaged example", packaged.as_posix().replace(scratch.as_posix(), "<scratch>"),
              installed_example["architecture"], installed_example["parameters"], "parameters")

        module = run([full_python, "-c", "import tetris_vision; print(tetris_vision.__file__)"],
                     cwd=scratch)[1]
        check(("site-packages" in module or "dist-packages" in module),
              f"the import resolved outside the install: {module}")
        installed = run([full_python, "-c",
                         "import tetris_vision; print(tetris_vision.__version__)"],
                        cwd=scratch)[1]
        check(installed == version, f"code says {installed}, metadata says {version}")

        generated = scratch / "input"
        code, out, err = run([cli, "generate", "--count", 3, "--seed", 20261202,
                              "--output", generated], cwd=scratch)
        check(code == 0, f"generate failed from the install: {err[-600:]}")
        summary = json.loads(out)
        check(summary["generator_version"] == version,
              f"generate reports {summary['generator_version']}, wheel is {version}")
        check(summary["images"] == 15, f"generate wrote {summary['images']} images, 15 expected")
        image = generated / "state-20261204-dense-diverse-clean/image.png"
        check(image.is_file(), f"generate wrote no dense render at {image}")

        document_path = scratch / "cli.json"
        code, out, err = run([cli, "read", image, "--checkpoint", EXAMPLE,
                              "--out", document_path], cwd=scratch)
        document = json.loads(document_path.read_text(encoding="utf-8"))
        document["exit"] = code
        check(code == EXIT_DOCS["needs-review"],
              f"the quickstart read exited {code}, docs say 0: {err[:300]}")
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
        check(document["model_id"] == installed_example["weights_sha256"],
              "the read's model_id is not the packaged artifact's digest")
        state = document["state"]
        check(state["board"] is not None and state["board"]["lattice"] is not None,
              "the shipped demo read carries no image-supported lattice")
        cells = [cell for row in state["board"]["rows"] for cell in row]
        settled = sum(cell["occupied"] is not None for cell in cells)
        typed = sum(cell["semantic"] is not None for cell in cells)
        check(settled > 0, "the shipped demo read settled no cell")
        check(typed > 0, "the shipped demo read named no occupied cell's type")
        check(not any(cell["occupied"] is None and cell["semantic"] is not None
                      for cell in cells), "a refused cell was given a type")
        truth = json.loads((image.parent / "state.json").read_text(encoding="utf-8"))
        errors = board_errors(state, truth)
        check(errors == 0, f"the shipped demo read has {errors} cells unlike the picture")
        print("cli", code, document["schema_version"], document["decision"],
              document["review"]["status"], len(document["review"]["unresolved"]),
              "settled", settled, "typed", typed, "board exact")

        batch_path = scratch / "batch.json"
        code, out, err = run([cli, "read", generated, "--checkpoint", EXAMPLE,
                              "--out", batch_path], cwd=scratch)
        batch = json.loads(batch_path.read_text(encoding="utf-8"))
        check(code == 0, f"the batch exited {code}")
        check(batch["schema_version"] == "1.4", "the batch document schema is not 1.4")
        check(batch["summary"]["excluded"] == 61,
              f"the batch excluded {batch['summary']['excluded']} pages, expected 61")
        check(sum(batch["summary"]["by_review"].values()) == batch["summary"]["images"],
              "every batch record's review status is counted")
        print("batch", batch["summary"]["images"], batch["summary"]["excluded"],
              batch["summary"]["by_review"])

        to_review = picture_with_work(batch["records"])
        check(to_review is not None, "no read of the batch names a slot to review")
        console_facts = console_flow(scratch, full_python, to_review, version)
        console_facts["picture"] = to_review.parent.name
        print("console", console_facts["exit"], console_facts["review_rows"], "rows,",
              "1 reviewed, exported pair valid")

        library_path = scratch / "library.json"
        program = (
            "import json, pathlib\n"
            "from tetris_vision import example, tool\n"
            "from tetris_vision.runtime import ImageParser\n"
            "from PIL import Image\n"
            f"image = pathlib.Path({str(image)!r})\n"
            "parser = ImageParser.from_checkpoint(example.example_checkpoint())\n"
            "document = tool.read_image(parser, tool.open_image(image))\n"
            "document['exit'] = tool.exit_code(document)\n"
            f"pathlib.Path({str(library_path)!r}).write_text(json.dumps(document), encoding='utf-8')\n")
        code, out, err = run([full_python, "-c", program], cwd=scratch)
        check(code == 0, f"the library flow failed: {err[-600:]}")
        library = json.loads(library_path.read_text(encoding="utf-8"))
        for field in ("state", "review", "abstentions", "reason", "decision", "schema_version",
                      "tool_version", "model_id"):
            check(library[field] == document[field], f"the library's {field} differs from the CLI's")
        print("library", library["exit"], library["review"]["status"], "matches the CLI")

        valid = scratch / "state.json"
        valid.write_text(json.dumps(document["state"]), encoding="utf-8")
        code, out, err = run([cli, "validate", valid], cwd=scratch)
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
                ("input-invalid", ["read", cases / "missing.png", "--checkpoint", EXAMPLE]),
                ("decode-failed", ["read", cases / "text.png", "--checkpoint", EXAMPLE]),
                ("checkpoint-missing", ["read", image, "--checkpoint", cases / "empty-checkpoint"]),
                ("no-board-pixels", ["read", cases / "clear.png", "--checkpoint", EXAMPLE]),
                ("solver-refused", ["read", image, "--checkpoint", EXAMPLE,
                                    "--solver-hold", "available"]),
                ("usage-invalid", ["read", image, "--checkpoint", EXAMPLE, "--bogus"])):
            code, out, err = run([cli, *arguments], cwd=scratch)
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

        code, out, err = run([base_python, "-c", "import tetris_vision; "
                                                 "print(tetris_vision.__version__)"], cwd=scratch)
        check(code == 0 and out == version, f"the base install does not import: {err[-300:]}")
        code, out, err = run([script_of(base, facts["script"]), "read", image,
                              "--checkpoint", EXAMPLE], cwd=scratch)
        check(code == 8, f"a base install without the extra exited {code}, docs say 8")
        check("read-unavailable" in err, f"a base install did not name read-unavailable: {err[:200]}")
        code, out, err = run([script_of(base, facts["script"]), "generate", "--count", 1,
                              "--seed", 20261202, "--output", scratch / "base-demo"], cwd=scratch)
        check(code == 0, f"a base install cannot generate: {err[-300:]}")
        print("base install", 8, "read-unavailable", "generate", "complete")

        (packaged/"weights.pt").unlink()
        code, out, err = run([cli, "read", image, "--checkpoint", EXAMPLE], cwd=scratch)
        check(code == EXIT_DOCS["checkpoint-missing"],
              f"a missing packaged artifact exited {code}, docs say 6")
        check("checkpoint-missing" in err and "weights.pt" in err,
              f"a missing packaged artifact did not name itself: {err[:300]}")
        check(not out.strip(), "a missing packaged artifact still wrote a document")
        print("missing packaged artifact", code, "checkpoint-missing")

        report = {
            "check": "artifact",
            "wheel": {"name": wheel.name, "version": version,
                      "bytes": wheel.stat().st_size,
                      "sha256": hashlib.sha256(wheel.read_bytes()).hexdigest(),
                      "console_script": facts["script"], "package_data": facts["data"]},
            "install": {"full": "the wheel with the train extra", "base": "the wheel alone",
                        "import": module.replace(os.sep, "/")},
            "versions": {"metadata": version, "code": installed,
                          "document": document["tool_version"],
                          "generator": summary["generator_version"],
                          "python": sys.version.split()[0]},
            "example_checkpoint": {
                "path": "tetris_vision/example-checkpoint", "provenance": PROVENANCE,
                "trained": installed_example["metadata"]["trained"],
                "seed": installed_example["metadata"]["seed"],
                "kind": installed_example["kind"],
                "architecture": installed_example["architecture"],
                "parameters": installed_example["parameters"],
                "weights_sha256": installed_example["weights_sha256"],
                "manifest_sha256": hashlib.sha256(
                    (packaged/"manifest.json").read_bytes()).hexdigest(),
                "note": installed_example["metadata"]["note"]},
            "cli": fact(document),
            "console": console_facts,
            "library": {"agrees": True, "fields": ["state", "review", "abstentions", "reason",
                                                   "decision", "schema_version", "tool_version",
                                                   "model_id"]},
            "validate": validate_fact,
            "exit_matrix": matrix,
            "batch": {"images": batch["summary"]["images"],
                       "excluded": batch["summary"]["excluded"],
                       "by_review": batch["summary"]["by_review"]},
            "base_install": {"read": 8, "reason": "read-unavailable", "generate": "complete"},
            "missing_package_data": {"removed": "example-checkpoint/weights.pt", "exit": code,
                                      "reason": "checkpoint-missing"},
            "note": "One build on one host, with no file from the checkout supplied; the packaged "
                    "artifact is a deterministic fit on the shipped synthetic generator "
                    "(seed 20261202, 600 CPU steps) and carries no capture, no real image and "
                    "no accuracy claim; the bundle is built locally rather than a published release.",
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
