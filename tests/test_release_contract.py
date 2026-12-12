"""The release surface: one version, a stable API, an update path that a test holds.

The wheel is the artifact a user installs, so the tree must agree with itself before
one is built: metadata, code, changelog, README and the release page name the same
version, and the same four identifiers. The API must import without the optional
`train` extra, because a base install is a supported release. The release script is
the thing a release does, so its check is run here rather than trusted.
"""
import contextlib
import hashlib
import importlib.util
import io
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import tomllib
import unittest

import tetris_vision
from tetris_vision import api, contract
from tetris_vision.cli import main

ROOT = Path(__file__).resolve().parents[1]
CHANGELOG = ROOT / "CHANGELOG.md"
RELEASES = ROOT / "docs" / "RELEASES.md"
README = ROOT / "README.md"


def release_module():
    spec = importlib.util.spec_from_file_location("release_tool", ROOT / "scripts" / "release.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def project():
    return tomllib.loads((ROOT / "pyproject.toml").read_text(encoding="utf-8"))


class VersionAgreementTests(unittest.TestCase):
    def test_metadata_code_and_api_state_one_version(self):
        version = project()["project"]["version"]
        self.assertEqual(version, tetris_vision.__version__)
        self.assertEqual(version, api.version_info()["tool_version"])

    def test_the_api_states_the_contract_constants(self):
        info = api.version_info()
        self.assertEqual(info["tool"], contract.TOOL)
        self.assertEqual(info["api_version"], contract.API_VERSION)
        self.assertEqual(info["document_schema"], contract.DOCUMENT_SCHEMA)
        self.assertEqual(info["state_schema"], api.STATE_SCHEMA)
        self.assertEqual(api.EXIT_CODES["needs-review"], 0)
        self.assertEqual(api.EXIT_CODES["usage-invalid"], 9)

    def test_the_changelog_has_the_current_release_and_an_open_section(self):
        version = tetris_vision.__version__
        text = CHANGELOG.read_text(encoding="utf-8")
        self.assertIn("## [Unreleased]", text)
        self.assertIn(f"## [{version}]", text)

    def test_the_readme_names_the_current_wheel_and_the_release_page(self):
        version = tetris_vision.__version__
        text = README.read_text(encoding="utf-8")
        self.assertIn(f"dist/tetris_state_vision-{version}-py3-none-any.whl", text)
        self.assertIn("docs/RELEASES.md", text)
        self.assertIn("tetris-vision version", text)

    def test_the_release_page_states_the_live_identifiers(self):
        text = RELEASES.read_text(encoding="utf-8")
        for value in (api.API_VERSION, api.DOCUMENT_SCHEMA, api.STATE_SCHEMA):
            self.assertIn(value, text, value)
        for function in ("api.read", "api.read_many", "api.load", "api.version_info"):
            self.assertIn(function, text, function)


class ApiImportTests(unittest.TestCase):
    def test_the_supported_api_imports_without_the_train_extra(self):
        # A base install is supported: importing the package must not import torch.
        script = "\n".join([
            "import sys",
            "class Block:",
            "    def find_spec(self, name, path=None, target=None):",
            "        if name == 'torch' or name.startswith('torch.'):",
            "            raise ImportError('torch is not installed')",
            "        return None",
            "sys.meta_path.insert(0, Block())",
            "import tetris_vision",
            "from tetris_vision import api",
            "assert 'torch' not in sys.modules, sorted(m for m in sys.modules if 'torch' in m)",
            "print(api.version_info()['api_version'])",
        ])
        environment = os.environ.copy()
        environment["PYTHONPATH"] = str(ROOT / "src")
        done = subprocess.run([sys.executable, "-c", script], cwd=ROOT, env=environment,
                              capture_output=True, text=True)
        self.assertEqual(done.returncode, 0, done.stderr)
        self.assertEqual(done.stdout.strip(), api.API_VERSION)

    def test_a_missing_image_is_a_reason_not_a_traceback(self):
        with tempfile.TemporaryDirectory() as scratch:
            missing = Path(scratch) / "absent.png"
            with self.assertRaises(api.ReadError) as refused:
                api.read(missing)
        self.assertEqual(refused.exception.reason, "input-invalid")
        self.assertIn("absent.png", refused.exception.detail)

    def test_an_object_that_is_neither_a_path_nor_an_image_is_refused(self):
        with self.assertRaises(api.ReadError) as refused:
            api.read(object())
        self.assertEqual(refused.exception.reason, "input-invalid")


class VersionCommandTests(unittest.TestCase):
    def test_the_version_command_is_the_api_contract(self):
        out = io.StringIO()
        with contextlib.redirect_stdout(out):
            code = main(["version"])
        self.assertEqual(code, 0)
        self.assertEqual(json.loads(out.getvalue()), api.version_info())

    def test_the_top_level_version_flag_prints_and_exits_zero(self):
        out = io.StringIO()
        with contextlib.redirect_stdout(out), self.assertRaises(SystemExit) as stopped:
            main(["--version"])
        self.assertEqual(stopped.exception.code, 0)
        self.assertIn(tetris_vision.__version__, out.getvalue())


class ReleaseToolTests(unittest.TestCase):
    def test_the_release_check_passes_on_this_tree(self):
        done = subprocess.run([sys.executable, str(ROOT / "scripts" / "release.py"), "check"],
                              cwd=ROOT, capture_output=True, text=True)
        self.assertEqual(done.returncode, 0, done.stderr)
        report = json.loads(done.stdout)
        self.assertEqual(report["status"], "ok")
        self.assertEqual(report["version"], tetris_vision.__version__)

    def test_a_bad_or_lower_version_is_refused_before_anything_is_written(self):
        release = release_module()
        before = (ROOT / "pyproject.toml").read_bytes()
        for candidate in ("0.0.1", "not-a-version", tetris_vision.__version__):
            with self.assertRaises(release.ReleaseError, msg=candidate):
                release.bump(candidate)
        self.assertEqual((ROOT / "pyproject.toml").read_bytes(), before)

    def test_the_manifest_hashes_the_artifact_it_names(self):
        release = release_module()
        version = tetris_vision.__version__
        with tempfile.TemporaryDirectory() as scratch:
            dist = Path(scratch) / "dist"
            dist.mkdir()
            wheel = dist / f"tetris_state_vision-{version}-py3-none-any.whl"
            wheel.write_bytes(b"wheel bytes")
            document = release.manifest(dist=dist, output=dist / "release.json")
            written = json.loads((dist / "release.json").read_text(encoding="utf-8"))
        self.assertEqual(document["version"], version)
        self.assertEqual(written["api_version"], api.API_VERSION)
        self.assertEqual(written["artifacts"], [{
            "name": wheel.name, "bytes": len(b"wheel bytes"),
            "sha256": hashlib.sha256(b"wheel bytes").hexdigest()}])

    def test_the_manifest_and_check_keep_older_wheels_for_the_feed(self):
        release = release_module()
        version = tetris_vision.__version__
        with tempfile.TemporaryDirectory() as scratch:
            dist = Path(scratch) / "dist"
            dist.mkdir()
            (dist / "tetris_state_vision-0.4.9-py3-none-any.whl").write_bytes(b"old")
            (dist / f"tetris_state_vision-{version}-py3-none-any.whl").write_bytes(b"new")
            document = release.manifest(dist=dist, output=dist / "release.json")
        self.assertEqual([item["name"] for item in document["artifacts"]],
                         ["tetris_state_vision-0.4.9-py3-none-any.whl",
                          f"tetris_state_vision-{version}-py3-none-any.whl"])

    def test_the_manifest_refuses_a_directory_with_no_artifact(self):
        release = release_module()
        with tempfile.TemporaryDirectory() as scratch:
            with self.assertRaises(release.ReleaseError):
                release.manifest(dist=Path(scratch))

    def test_the_feed_lists_every_wheel_with_its_digest(self):
        release = release_module()
        version = tetris_vision.__version__
        with tempfile.TemporaryDirectory() as scratch:
            dist = Path(scratch) / "dist"
            dist.mkdir()
            older = dist / "tetris_state_vision-0.4.9-py3-none-any.whl"
            older.write_bytes(b"old wheel")
            current = dist / f"tetris_state_vision-{version}-py3-none-any.whl"
            current.write_bytes(b"new wheel")
            document = release.feed(dist=dist, output=dist / "feed")
            page = (dist / "feed" / "simple" / "tetris-state-vision" / "index.html")
            page_text = page.read_text(encoding="utf-8")
            root = (dist / "feed" / "simple" / "index.html").read_text(encoding="utf-8")
            feed = json.loads((dist / "feed" / "feed.json").read_text(encoding="utf-8"))
            copied = (dist / "feed" / current.name).read_bytes()
        self.assertEqual([item["name"] for item in document["packages"]],
                         [older.name, current.name])
        self.assertEqual(copied, b"new wheel")
        self.assertIn(f'../../{current.name}#sha256={hashlib.sha256(b"new wheel").hexdigest()}',
                      page_text)
        self.assertIn("tetris-state-vision/", root)
        self.assertEqual(feed["format"], "tetris-vision-feed")
        self.assertEqual(feed["version"], version)

    def test_the_feed_refuses_without_the_current_version(self):
        release = release_module()
        with tempfile.TemporaryDirectory() as scratch:
            dist = Path(scratch) / "dist"
            dist.mkdir()
            (dist / "tetris_state_vision-0.4.9-py3-none-any.whl").write_bytes(b"old")
            with self.assertRaises(release.ReleaseError):
                release.feed(dist=dist, output=dist / "feed")


if __name__ == "__main__":
    unittest.main()
