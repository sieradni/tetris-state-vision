"""The update channel: a feed is read the same way from a folder and from a URL.

The tool updates itself from the wheel feed, so the feed's discovery and the install
command are a contract, not a convenience. These tests pin the parts that a user would
notice: the feed's newest wheel is chosen by version, a saved feed lives in the user's
configuration beside any other key, a folder, a `file://` URL and an `http://` URL give
the same answer, an install that fails is an error rather than a claim, and the version
the tool reports afterwards is asked of a fresh interpreter.
"""
import json
import os
from pathlib import Path
import tempfile
import threading
import unittest
from unittest import mock
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
import contextlib
import io

from tetris_vision import update
from tetris_vision.cli import main

FEED = {"format": "tetris-vision-feed", "tool": "tetris-state-vision", "version": "0.9.9",
        "packages": [
            {"name": "tetris_state_vision-0.9.8-py3-none-any.whl", "bytes": 10, "sha256": "a"*64},
            {"name": "tetris_state_vision-0.9.9-py3-none-any.whl", "bytes": 11, "sha256": "b"*64},
            {"name": "something-else-1.0.tar.gz", "bytes": 12, "sha256": "c"*64},
        ]}


def write_feed(directory: Path, document=FEED) -> Path:
    (directory / "feed.json").write_text(json.dumps(document), encoding="utf-8")
    return directory


class FeedTests(unittest.TestCase):
    def test_every_wheel_named_py_version_is_listed_with_its_version(self):
        found = update.releases(FEED)
        self.assertEqual([item["version"] for item in found], ["0.9.8", "0.9.9"])
        self.assertEqual(found[-1]["sha256"], "b"*64)

    def test_the_newest_wheel_is_chosen_by_version_not_by_order(self):
        shuffled = {"format": update.FEED_FORMAT,
                    "packages": list(reversed(FEED["packages"]))}
        with tempfile.TemporaryDirectory() as scratch:
            feed = write_feed(Path(scratch), shuffled)
            reported = update.check(feed, "0.9.7")
        self.assertEqual((reported["available"], reported["status"]),
                         ("0.9.9", "update-available"))
        self.assertIs(reported["newer"], True)

    def test_the_running_version_is_never_treated_as_older(self):
        with tempfile.TemporaryDirectory() as scratch:
            feed = write_feed(Path(scratch))
            same = update.check(feed, "0.9.9")
            newer = update.check(feed, "0.9.10")
        self.assertEqual((same["status"], same["newer"]), ("up-to-date", False))
        self.assertEqual((newer["status"], newer["newer"]), ("up-to-date", False))

    def test_a_feed_with_no_wheel_of_this_project_is_refused(self):
        with tempfile.TemporaryDirectory() as scratch:
            feed = write_feed(Path(scratch), {"format": update.FEED_FORMAT,
                                              "packages": [{"name": "other-1.0.whl"}]})
            with self.assertRaises(update.UpdateError) as refused:
                update.check(feed, "0.1.0")
        self.assertIn("no wheel", str(refused.exception))

    def test_a_document_that_is_not_a_feed_is_refused(self):
        with tempfile.TemporaryDirectory() as scratch:
            feed = write_feed(Path(scratch), {"format": "something-else", "packages": []})
            with self.assertRaises(update.UpdateError) as refused:
                update.check(feed, "0.1.0")
        self.assertIn("not a tetris-vision-feed", str(refused.exception))

    def test_an_absent_feed_names_the_path_it_looked_in(self):
        with tempfile.TemporaryDirectory() as scratch:
            missing = Path(scratch) / "nowhere"
            with self.assertRaises(update.UpdateError) as refused:
                update.check(missing, "0.1.0")
        self.assertIn(missing.as_posix(), str(refused.exception))

    def test_a_file_url_and_a_folder_give_the_same_answer(self):
        with tempfile.TemporaryDirectory() as scratch:
            feed = write_feed(Path(scratch))
            from_folder = update.check(feed, "0.9.8")
            from_url = update.check(Path(feed).as_uri(), "0.9.8")
        self.assertEqual(from_folder["available"], from_url["available"])
        self.assertEqual(from_folder["wheel"], from_url["wheel"])

    def test_an_http_feed_is_read_by_the_same_code_path(self):
        with tempfile.TemporaryDirectory() as scratch:
            write_feed(Path(scratch))
            handler = lambda *args, **kwargs: SimpleHTTPRequestHandler(  # noqa: E731
                *args, directory=scratch, **kwargs)
            server = ThreadingHTTPServer(("127.0.0.1", 0), handler)
            thread = threading.Thread(target=server.serve_forever, daemon=True)
            thread.start()
            try:
                url = f"http://127.0.0.1:{server.server_address[1]}/"
                reported = update.check(url, "0.9.8")
            finally:
                server.shutdown()
                server.server_close()
        self.assertEqual(reported["available"], "0.9.9")
        self.assertEqual(reported["status"], "update-available")


class ConfigurationTests(unittest.TestCase):
    def test_an_absent_configuration_is_empty_not_an_error(self):
        with tempfile.TemporaryDirectory() as scratch:
            self.assertEqual(update.load_config(Path(scratch) / "none.json"), {})

    def test_a_saved_feed_keeps_every_other_key_in_the_file(self):
        with tempfile.TemporaryDirectory() as scratch:
            target = Path(scratch) / "nested" / "config.json"
            target.parent.mkdir(parents=True)
            target.write_text(json.dumps({"feed": "old", "checkpoint": "mine"}), encoding="utf-8")
            update.save_feed("C:/feed", target)
            document = json.loads(target.read_text(encoding="utf-8"))
        self.assertEqual(document, {"feed": "C:/feed", "checkpoint": "mine"})

    def test_the_feed_comes_from_the_argument_then_the_environment_then_the_file(self):
        with tempfile.TemporaryDirectory() as scratch:
            target = Path(scratch) / "config.json"
            update.save_feed("saved-feed", target)
            self.assertEqual(update.feed_of("argument", target), "argument")
            with mock.patch.dict(os.environ, {update.FEED_ENVIRONMENT: "env-feed"}):
                self.assertEqual(update.feed_of(None, target), "env-feed")
            with mock.patch.dict(os.environ, {}, clear=False):
                os.environ.pop(update.FEED_ENVIRONMENT, None)
                self.assertEqual(update.feed_of(None, target), "saved-feed")

    def test_no_feed_anywhere_says_how_to_give_one(self):
        with tempfile.TemporaryDirectory() as scratch:
            with mock.patch.dict(os.environ, {}, clear=False):
                os.environ.pop(update.FEED_ENVIRONMENT, None)
                with self.assertRaises(update.UpdateError) as refused:
                    update.feed_of(None, Path(scratch) / "none.json")
        self.assertIn("--feed", str(refused.exception))

    def test_the_configuration_path_follows_the_documented_environment_variable(self):
        with mock.patch.dict(os.environ, {update.CONFIG_ENVIRONMENT: "/tmp/chosen.json"}):
            self.assertEqual(update.config_path().as_posix(), "/tmp/chosen.json")


class ApplyTests(unittest.TestCase):
    def _feed(self, scratch):
        return write_feed(Path(scratch))

    def test_the_install_command_points_the_installer_at_the_feed(self):
        with mock.patch.object(update, "shutil_which", return_value="/usr/bin/uv"), \
                mock.patch.object(update, "_extras", return_value="[train]"):
            command = update.installer_command("C:/feed", "/venv/python")
        self.assertEqual(command[:5], ["/usr/bin/uv", "pip", "install", "--python", "/venv/python"])
        self.assertIn("--upgrade", command)
        self.assertEqual(command[command.index("--find-links") + 1], "C:/feed")
        self.assertEqual(command[-1], "tetris-state-vision[train]")

    def test_without_uv_the_running_interpreter_runs_pip(self):
        with mock.patch.object(update, "shutil_which", return_value=None), \
                mock.patch.object(update, "_extras", return_value=""):
            command = update.installer_command("file:///feeds/current", "/venv/python")
        self.assertEqual(command[:4], ["/venv/python", "-m", "pip", "install"])
        self.assertEqual(command[-1], "tetris-state-vision")
        self.assertEqual(command[command.index("--find-links") + 1], "file:///feeds/current")

    def test_an_https_feed_installs_the_named_wheel_by_its_url(self):
        """A release page serves files by name; it lists no folder for `--find-links`."""
        with mock.patch.object(update, "shutil_which", return_value="/usr/bin/uv"), \
                mock.patch.object(update, "_extras") as extras:
            command = update.installer_command(
                "https://github.com/o/r/releases/latest/download", "/venv/python",
                "tetris_state_vision-0.5.3-py3-none-any.whl")
        extras.assert_not_called()
        self.assertNotIn("--find-links", command)
        self.assertEqual(command[:5], ["/usr/bin/uv", "pip", "install", "--python", "/venv/python"])
        self.assertEqual(command[-1], "https://github.com/o/r/releases/latest/download/"
                                      "tetris_state_vision-0.5.3-py3-none-any.whl")

    def test_an_https_feed_without_a_wheel_name_still_names_the_feed(self):
        with mock.patch.object(update, "shutil_which", return_value=None), \
                mock.patch.object(update, "_extras", return_value=""):
            command = update.installer_command("https://host/feed", "/venv/python")
        self.assertEqual(command[command.index("--find-links") + 1], "https://host/feed")
        self.assertEqual(command[-1], "tetris-state-vision")

    def test_a_folder_feed_is_never_addressed_by_wheel_url(self):
        self.assertIsNone(update.wheel_url("C:/feed", "tetris_state_vision-0.5.3-py3-none-any.whl"))
        self.assertIsNone(update.wheel_url("file:///C:/feed", "x.whl"))
        self.assertEqual(update.wheel_url("https://host/feed/", "x.whl"),
                         "https://host/feed/x.whl")

    def test_an_up_to_date_install_runs_no_installer(self):
        with tempfile.TemporaryDirectory() as scratch:
            feed = self._feed(scratch)
            with mock.patch.object(update.subprocess, "run") as launched:
                reported = update.apply(feed, "0.9.9", defer=False)
        launched.assert_not_called()
        self.assertEqual((reported["status"], reported["applied"]), ("up-to-date", False))

    def test_a_failed_installer_is_an_error_and_never_a_claim(self):
        done = mock.Mock(returncode=1, stdout="", stderr="No solution found")
        with tempfile.TemporaryDirectory() as scratch:
            feed = self._feed(scratch)
            with mock.patch.object(update.subprocess, "run", return_value=done):
                with self.assertRaises(update.UpdateError) as refused:
                    update.apply(feed, "0.9.8", defer=False)
        self.assertIn("No solution found", str(refused.exception))

    def test_the_reported_version_after_an_install_is_asked_of_a_fresh_interpreter(self):
        probe = mock.Mock(returncode=0, stdout="0\n", stderr="")  # the optional-extra question
        installed = mock.Mock(returncode=0, stdout="0.9.9\n", stderr="")
        installer = mock.Mock(returncode=0, stdout="Installed", stderr="")
        with tempfile.TemporaryDirectory() as scratch:
            feed = self._feed(scratch)
            with mock.patch.object(update.subprocess, "run",
                                   side_effect=[probe, installer, installed]) as run:
                reported = update.apply(feed, "0.9.8", python="/venv/python", defer=False)
            self.assertEqual(run.call_count, 3)
            self.assertEqual(run.call_args_list[2].args[0][0], "/venv/python")
        self.assertEqual((reported["status"], reported["installed"]), ("updated", "0.9.9"))
        self.assertIs(reported["applied"], True)

    def test_an_install_that_leaves_the_old_version_is_an_error(self):
        probe = mock.Mock(returncode=0, stdout="0\n", stderr="")
        installed = mock.Mock(returncode=0, stdout="0.9.8\n", stderr="")
        installer = mock.Mock(returncode=0, stdout="", stderr="")
        with tempfile.TemporaryDirectory() as scratch:
            feed = self._feed(scratch)
            with mock.patch.object(update.subprocess, "run",
                                   side_effect=[probe, installer, installed]):
                with self.assertRaises(update.UpdateError) as refused:
                    update.apply(feed, "0.9.8", defer=False)
        self.assertIn("not 0.9.9", str(refused.exception))


class DeferredTests(unittest.TestCase):
    """Windows keeps a running launcher locked, so that case is handed to a helper."""

    def test_a_launcher_hands_the_install_to_a_detached_helper(self):
        with tempfile.TemporaryDirectory() as scratch:
            feed = write_feed(Path(scratch))
            record = Path(scratch) / "state" / "last-update.json"
            with mock.patch.object(update.subprocess, "Popen") as started:
                reported = update.apply(feed, "0.9.8", python="/venv/python", defer=True,
                                        report=record)
        started.assert_called_once()
        helper = started.call_args.args[0]
        self.assertEqual(helper[:4], ["/venv/python", "-m", "tetris_vision.update", "apply"])
        self.assertEqual(helper[helper.index("--expect") + 1], "0.9.9")
        self.assertEqual(reported["status"], "scheduled")
        self.assertIs(reported["applied"], False)
        self.assertEqual(reported["report"], record.as_posix())

    def test_the_helper_installs_and_writes_its_completion_record(self):
        probe = mock.Mock(returncode=0, stdout="0\n", stderr="")
        installer = mock.Mock(returncode=0, stdout="", stderr="")
        installed = mock.Mock(returncode=0, stdout="0.9.9\n", stderr="")
        with tempfile.TemporaryDirectory() as scratch:
            feed = write_feed(Path(scratch))
            record = Path(scratch) / "last-update.json"
            with mock.patch.object(update.subprocess, "run",
                                   side_effect=[probe, installer, installed]):
                code = update.main(["apply", "--feed", str(feed), "--expect", "0.9.9",
                                    "--report", str(record)])
            written = json.loads(record.read_text(encoding="utf-8"))
        self.assertEqual(code, 0)
        self.assertEqual((written["status"], written["installed"]), ("updated", "0.9.9"))
        self.assertIn("finished", written)

    def test_the_helper_records_a_failure_instead_of_raising_it(self):
        probe = mock.Mock(returncode=0, stdout="0\n", stderr="")
        installer = mock.Mock(returncode=2, stdout="", stderr="Access is denied")
        with tempfile.TemporaryDirectory() as scratch:
            feed = write_feed(Path(scratch))
            record = Path(scratch) / "last-update.json"
            with mock.patch.object(update, "SETTLE_SECONDS", 0.0),                     mock.patch.object(update.subprocess, "run",
                                      side_effect=[probe, installer]):
                code = update.main(["apply", "--feed", str(feed), "--expect", "0.9.9",
                                    "--report", str(record)])
            written = json.loads(record.read_text(encoding="utf-8"))
        self.assertEqual(code, 1)
        self.assertEqual((written["status"], written["applied"]), ("failed", False))
        self.assertIn("Access is denied", written["detail"])

    def test_the_completion_record_is_read_back_for_the_next_command(self):
        with tempfile.TemporaryDirectory() as scratch:
            record = Path(scratch) / "last-update.json"
            self.assertIsNone(update.last_update(record))
            record.write_text(json.dumps({"status": "updated", "installed": "0.9.9"}),
                              encoding="utf-8")
            reported = update.last_update(record)
        self.assertEqual(reported["installed"], "0.9.9")


class CommandTests(unittest.TestCase):
    def _run(self, argv):
        out, err = io.StringIO(), io.StringIO()
        with contextlib.redirect_stdout(out), contextlib.redirect_stderr(err):
            code = main(argv)
        return code, out.getvalue(), err.getvalue()

    def test_the_check_prints_the_feed_versions_and_changes_nothing(self):
        with tempfile.TemporaryDirectory() as scratch:
            feed = write_feed(Path(scratch))
            code, out, err = self._run(["update", "--feed", str(feed), "--check"])
        self.assertEqual(code, 0, err)
        reported = json.loads(out)
        self.assertEqual((reported["available"], reported["status"]), ("0.9.9", "update-available"))
        self.assertNotIn("saved", reported)

    def test_saving_remembers_the_feed_in_the_named_configuration(self):
        with tempfile.TemporaryDirectory() as scratch:
            feed = write_feed(Path(scratch))
            target = Path(scratch) / "config.json"
            code, out, err = self._run(["update", "--feed", str(feed), "--check",
                                        "--save", "--config", str(target)])
            saved = json.loads(target.read_text(encoding="utf-8"))
            again = self._run(["update", "--check", "--config", str(target)])
        self.assertEqual(code, 0, err)
        self.assertEqual(saved["feed"], str(feed))
        self.assertEqual(json.loads(out)["saved"], target.as_posix())
        self.assertEqual(json.loads(again[1])["available"], "0.9.9")

    def test_a_missing_feed_is_exit_two_with_the_reason_named(self):
        with tempfile.TemporaryDirectory() as scratch:
            code, out, err = self._run(["update", "--feed", str(Path(scratch) / "absent"),
                                        "--check"])
        self.assertEqual(code, 2)
        self.assertIn("input-invalid", err)
        self.assertNotIn("Traceback", err)


if __name__ == "__main__":
    unittest.main()
