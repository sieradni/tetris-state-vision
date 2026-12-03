"""The wheel is the release artifact: its version, entry point, data and documented commands."""
import importlib
import shlex
from pathlib import Path
import tomllib
import unittest

import tetris_vision
from tetris_vision import tool
from tetris_vision.cli import build_parser

ROOT = Path(__file__).resolve().parents[1]
PYPROJECT = ROOT / "pyproject.toml"
README = ROOT / "README.md"
READ_TOOL = ROOT / "docs" / "READ_TOOL.md"
DOCUMENTS = {"README.md": README, "docs/READ_TOOL.md": READ_TOOL}
STATE_SCHEMA = "1.1"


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
        self.assertIn(f'dist/tetris_state_vision-{version}-py3-none-any.whl', text)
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

    def test_the_package_ships_modules_and_no_data_file(self):
        package = Path(tetris_vision.__file__).parent
        extra = sorted(path.name for path in package.iterdir()
                       if path.is_file() and path.suffix != ".py")
        self.assertEqual(extra, [], "package data needs wheel metadata and an artifact check")
        wheel = project()["tool"]["hatch"]["build"]["targets"]["wheel"]
        self.assertEqual(wheel["packages"], ["src/tetris_vision"])

    def test_the_read_path_needs_only_the_declared_extra(self):
        data = project()["project"]
        self.assertEqual(data["dependencies"], ["Pillow>=11,<13"])
        pins = data["optional-dependencies"]["train"]
        self.assertTrue(any(pin.startswith("torch") for pin in pins), pins)
        text = README.read_text(encoding="utf-8")
        self.assertIn("[train]", text)
        self.assertIn("`read-unavailable`", text)
        self.assertIn("base install", text)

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
