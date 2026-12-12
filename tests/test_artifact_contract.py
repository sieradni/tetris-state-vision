"""The wheel is the release artifact: version, entry point, data and documented commands."""
import contextlib
import hashlib
import importlib
import io
import json
from pathlib import Path
import shlex
import tempfile
import tomllib
import unittest
from unittest import mock

import tetris_vision
from tetris_vision import example, tool
from tetris_vision.cli import build_parser, main
from tetris_vision.reasons import CheckpointMissing

ROOT = Path(__file__).resolve().parents[1]
PYPROJECT = ROOT / "pyproject.toml"
README = ROOT / "README.md"
READ_TOOL = ROOT / "docs" / "READ_TOOL.md"
DOCUMENTS = {"README.md": README, "docs/READ_TOOL.md": READ_TOOL}
STATE_SCHEMA = "1.1"
PACKAGE_DATA = ["example-checkpoint/manifest.json",
                "example-checkpoint/panel-reader/manifest.json",
                "example-checkpoint/panel-reader/weights.pt",
                "example-checkpoint/weights.pt"]


def project():
    return tomllib.loads(PYPROJECT.read_text(encoding="utf-8"))


def documented_commands(path: Path):
    """Every console-script line inside a fenced block: what a reader would type."""
    commands, fenced = [], False
    for line in path.read_text(encoding="utf-8").splitlines():
        if line.strip().startswith("```"):
            fenced = not fenced
            continue
        if fenced and line.strip().startswith("tetris-vision "):
            commands.append(line.strip())
    return commands


class ArtifactContractTests(unittest.TestCase):
    def test_the_version_agrees_across_metadata_code_and_the_docs(self):
        version = project()["project"]["version"]
        self.assertEqual(version, tetris_vision.__version__)
        self.assertEqual(version, tool.__version__)
        text = README.read_text(encoding="utf-8")
        self.assertIn(f"dist/tetris_state_vision-{version}-py3-none-any.whl", text)
        self.assertIn(f"`{version}`", text)

    def test_the_read_tool_documents_the_current_schemas(self):
        text = READ_TOOL.read_text(encoding="utf-8")
        self.assertIn(f"the document schema, `{tool.DOCUMENT_SCHEMA}`", text)
        self.assertIn(f"the `state` schema is `{STATE_SCHEMA}`", text)
        self.assertIn(f"`{tool.DOCUMENT_SCHEMA}`", README.read_text(encoding="utf-8"))

    def test_the_console_script_names_an_importable_callable(self):
        scripts = project()["project"]["scripts"]
        self.assertEqual(list(scripts), ["tetris-vision"])
        module, _, attribute = scripts["tetris-vision"].partition(":")
        self.assertTrue(callable(getattr(importlib.import_module(module), attribute)))

    def test_the_package_ships_modules_and_the_example_checkpoint_only(self):
        package = Path(tetris_vision.__file__).parent
        data = sorted(path.relative_to(package).as_posix() for path in package.rglob("*")
                      if path.is_file() and path.suffix != ".py" and "__pycache__" not in path.parts)
        self.assertEqual(data, PACKAGE_DATA,
                         "a new package data file needs wheel metadata and an artifact check")
        wheel = project()["tool"]["hatch"]["build"]["targets"]["wheel"]
        self.assertEqual(wheel["packages"], ["src/tetris_vision"])

    def test_the_example_checkpoint_is_synthetic_and_labels_itself(self):
        manifest_path = example.EXAMPLE_DIRECTORY/"manifest.json"
        weights_path = example.EXAMPLE_DIRECTORY/"weights.pt"
        self.assertEqual(example.example_checkpoint(), example.EXAMPLE_DIRECTORY)
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        metadata = manifest["metadata"]
        self.assertEqual(metadata["provenance"], "synthetic-example-checkpoint")
        self.assertIs(metadata["trained"], True)
        self.assertEqual(metadata["seed"], 20261202)
        self.assertGreater(metadata["steps"], 0)
        self.assertEqual(metadata["corpus"]["images"], 36)
        self.assertEqual(len(metadata["corpus"]["seeds"]), 12)
        self.assertIn("shipped synthetic generator", metadata["note"])
        self.assertIn("no accuracy claim", metadata["note"])
        self.assertEqual(metadata["training_losses"][-1]["step"], metadata["steps"])
        self.assertEqual(manifest["kind"], "uncalibrated-synthetic-prototype")
        self.assertEqual(manifest["format_version"], 1)
        self.assertEqual(manifest["weights_sha256"],
                         hashlib.sha256(weights_path.read_bytes()).hexdigest())
        self.assertIn(f"[example-checkpoint-r2.json](example-checkpoint-r2.json)",
                      READ_TOOL.read_text(encoding="utf-8"))

    def test_the_example_checkpoint_is_rebuilt_by_a_documented_script(self):
        script = ROOT/"scripts"/"build_example_checkpoint.py"
        self.assertTrue(script.is_file(), "the example checkpoint has no build instrument")
        report = json.loads((ROOT/"docs"/"example-checkpoint-r2.json").read_text(encoding="utf-8"))
        manifest = json.loads((example.EXAMPLE_DIRECTORY/"manifest.json").read_text(encoding="utf-8"))
        metadata = manifest["metadata"]
        self.assertEqual(report["check"], "example-checkpoint")
        self.assertIs(report["trained"], True)
        self.assertEqual(report["weights_sha256"], manifest["weights_sha256"])
        self.assertEqual(report["bytes"], (example.EXAMPLE_DIRECTORY/"weights.pt").stat().st_size)
        self.assertEqual(report["seed"], metadata["seed"])
        self.assertEqual(report["steps"], metadata["steps"])
        self.assertEqual(report["corpus"], metadata["corpus"])
        self.assertEqual(report["source_digest"], metadata["source_digest"])
        self.assertIs(report["demo_read"]["board"], True)
        self.assertIs(report["demo_read"]["lattice"], True)
        self.assertGreater(report["demo_read"]["settled_cells"], 0)
        self.assertGreater(report["demo_read"]["typed_cells"], 0)
        self.assertEqual(report["demo_read"]["decision"], "needs_review")
        text = README.read_text(encoding="utf-8")
        self.assertIn("scripts/build_example_checkpoint.py", text)
        self.assertIn("docs/example-checkpoint-r2.json", text)
        read_tool = READ_TOOL.read_text(encoding="utf-8")
        self.assertIn("scripts/build_example_checkpoint.py", read_tool)
        self.assertIn("deterministically", read_tool)

    def test_a_missing_example_checkpoint_is_a_documented_exit_not_an_empty_read(self):
        self.assertEqual(example.resolve_checkpoint("example"), example.EXAMPLE_DIRECTORY)
        self.assertEqual(example.resolve_checkpoint("some/artifact"), Path("some/artifact"))
        with tempfile.TemporaryDirectory() as scratch:
            empty = Path(scratch)/"example-checkpoint"
            empty.mkdir()
            with mock.patch.object(example, "EXAMPLE_DIRECTORY", empty):
                with self.assertRaises(CheckpointMissing) as refused:
                    example.example_checkpoint()
            self.assertEqual(refused.exception.reason, "checkpoint-missing")
            self.assertIn(empty.as_posix(), refused.exception.detail)
            self.assertIn("weights.pt", refused.exception.detail)
            stderr = io.StringIO()
            with mock.patch.object(example, "EXAMPLE_DIRECTORY", empty), \
                    contextlib.redirect_stderr(stderr):
                code = main(["read", str(Path(scratch)/"board.png"), "--checkpoint", "example"])
            self.assertEqual(code, 6)
            self.assertIn("checkpoint-missing", stderr.getvalue())
            self.assertIn(empty.as_posix(), stderr.getvalue())

    def test_the_read_path_needs_only_the_declared_extra(self):
        data = project()["project"]
        self.assertEqual(data["dependencies"], ["Pillow>=11,<13"])
        pins = data["optional-dependencies"]["train"]
        self.assertTrue(any(pin.startswith("torch") for pin in pins), pins)
        text = README.read_text(encoding="utf-8")
        self.assertIn("[train]", text)
        self.assertIn("`read-unavailable`", text)
        self.assertIn("base install", text)
        self.assertIn("--checkpoint example", text)

    def test_every_documented_command_line_parses_in_the_installed_parser(self):
        parser = build_parser()
        for name, path in DOCUMENTS.items():
            commands = documented_commands(path)
            self.assertTrue(commands, f"{name} documents no console-script line")
            for command in commands:
                with self.subTest(document=name, command=command):
                    parser.parse_args(shlex.split(command)[1:])


if __name__ == "__main__":
    unittest.main()
