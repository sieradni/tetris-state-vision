"""The launch budget's contract: a declaration is priced against measured stage costs (V-317, V-318).

The two cases are the record's own, not synthetic. EXP-104 declared `1,280` MiB and `3,300` s and lost one pass to
`MemoryError` at a `1,282.7` MiB peak and another to its wall with the fit unfinished; EXP-105 declared `3,072` MiB
and `5,400` s and carried the same question to `exp104-carries` in `2,862.492` s at a `2,069,757,952` B peak. Both
declarations are priced here against the receipts and the report that recorded those costs, so the refusal and the
admission are reproduced from the record rather than from a case written to fit the rule.
"""

import json
import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "scripts"), str(ROOT / "src"), str(ROOT / "src" / "tetris_vision")]

import launch_budget as budget  # noqa: E402

SCORE_RECEIPTS = [ROOT / "runs" / f"exp104-score-r{index}-job.json" for index in (1, 2, 3)]
REPORT = ROOT / "docs" / "exp104-enlarged-fit.json"
LEDGER = ROOT / "docs" / "exp104-stage-costs.json"

# The record's own figures, restated here so a silently swapped receipt fails the test rather than the rule.
CENSUS_PEAK_BYTES = 1_345_028_096
LARGEST_PEAK_BYTES = 2_089_988_096
PASSING_PEAK_BYTES = 2_069_757_952
PASSING_SECONDS = 2_862.492
FIT_SECONDS = 2_015.682


def load(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


class TheRecordItselfTests(unittest.TestCase):
    """The guard prices what the artifacts measured, so the artifacts are read here first."""

    def test_the_receipts_still_carry_the_numbers_the_defects_name(self):
        first, second, third = (load(path) for path in SCORE_RECEIPTS)
        self.assertEqual(first["peak_job_commit_bytes"], CENSUS_PEAK_BYTES)
        self.assertEqual(first["status"], "failed")
        self.assertEqual(second["peak_job_commit_bytes"], LARGEST_PEAK_BYTES)
        self.assertEqual(second["status"], "wall_timeout")
        self.assertEqual(third["peak_job_commit_bytes"], PASSING_PEAK_BYTES)
        self.assertEqual(third["status"], "passed")
        self.assertEqual(third["elapsed_seconds"], PASSING_SECONDS)
        self.assertEqual(load(REPORT)["read"]["fit_seconds"], FIT_SECONDS)

    def test_the_record_reads_those_numbers_from_the_artifacts(self):
        record = budget.record([*SCORE_RECEIPTS, REPORT], stages=LEDGER)
        self.assertEqual(record["peak_bytes"], LARGEST_PEAK_BYTES)
        self.assertEqual(record["pass"]["seconds"], PASSING_SECONDS)
        self.assertEqual(record["pass"]["receipt"], "runs/exp104-score-r3-job.json")
        self.assertEqual(record["stages"]["fit"], FIT_SECONDS)
        # Every receipt that measured a peak is in the record, failures included.
        self.assertEqual(sorted(record["peaks"]), sorted(
            "runs/exp104-score-r1-job.json runs/exp104-score-r2-job.json runs/exp104-score-r3-job.json".split()))

    def test_the_ledger_agrees_with_the_artifacts_it_quotes(self):
        ledger = load(LEDGER)
        for entry in ledger["stages"]:
            self.assertTrue((ROOT / entry["source"]).exists(), entry["source"])
            if entry["stage"] == "treatment fit":
                self.assertEqual(entry["seconds"], FIT_SECONDS)
                continue
            # The stage's own log line carries its seconds, so the ledger cannot drift from the run.
            text = (ROOT / entry["source"]).read_text(encoding="utf-8", errors="replace")
            self.assertIn(f"{entry['seconds']}", text, entry["source"])
        for quoted, note in ledger["receipt_notes"].items():
            self.assertTrue((ROOT / quoted).exists(), quoted)
            self.assertTrue(note.strip(), quoted)


class Exp104Tests(unittest.TestCase):
    """The declaration that lost two passes must be refused, in the numbers that would have caught it."""

    def setUp(self):
        self.record = budget.record([*SCORE_RECEIPTS, REPORT], stages=LEDGER)

    def test_the_exp104_declaration_is_refused(self):
        verdict = budget.price(1280, 3300, self.record)
        self.assertEqual(verdict["verdict"], budget.REFUSED)
        self.assertEqual(verdict["memory"]["verdict"], budget.REFUSED)
        self.assertEqual(verdict["wall"]["verdict"], budget.REFUSED)

    def test_the_memory_refusal_names_the_peak_that_raised_the_memory_error(self):
        reason = budget.price(1280, 3300, self.record)["memory"]["reason"]
        self.assertIn("1,282.7", reason)          # the census-build peak, in MiB
        self.assertIn("1,345,028,096", reason)    # the same peak, in bytes
        self.assertIn("MemoryError", reason)
        self.assertIn("runs/exp104-score-r1-job.json", reason)
        self.assertIn("2,491.5", reason)          # what 1.25x the largest recorded peak requires

    def test_the_wall_refusal_names_the_fit_that_overran_the_3300_s_wall(self):
        reason = budget.price(1280, 3300, self.record)["wall"]["reason"]
        self.assertIn("2,015.682", reason)        # the fit, as the passing pass measured it
        self.assertIn("runs/exp104-score-r2-job.json", reason)
        self.assertIn("wall_timeout", reason)
        self.assertIn("3,578.1", reason)          # what 1.25x the measured pass requires
        self.assertIn("2,862.492", reason)


class Exp105Tests(unittest.TestCase):
    """The declaration that carried the question must be admitted."""

    def setUp(self):
        self.record = budget.record([*SCORE_RECEIPTS, REPORT], stages=LEDGER)

    def test_the_exp105_declaration_is_admitted(self):
        verdict = budget.price(3072, 5400, self.record)
        self.assertEqual(verdict["verdict"], budget.ADMITTED)
        self.assertEqual(verdict["memory"]["verdict"], budget.ADMITTED)
        self.assertEqual(verdict["wall"]["verdict"], budget.ADMITTED)

    def test_the_admission_quotes_the_measured_peak_and_pass(self):
        verdict = budget.price(3072, 5400, self.record)
        self.assertIn("2,069,757,952", verdict["memory"]["reason"])
        self.assertIn("2,862.492", verdict["wall"]["reason"])
        self.assertEqual(verdict["memory"]["declared_bytes"], 3072 * 1024 ** 2)
        self.assertGreater(verdict["memory"]["headroom_bytes"], 0)
        self.assertGreater(verdict["wall"]["headroom_seconds"], 0)


class TheRuleTests(unittest.TestCase):
    """The margin is a named constant, and the boundary is exact rather than approximate."""

    def record(self, peak_bytes=1_000_000_000, seconds=1000.0):
        return {"peak_bytes": peak_bytes, "peaks": {"runs/x-job.json": peak_bytes},
                "pass": {"seconds": seconds, "receipt": "runs/x-job.json"},
                "stages": {"fit": seconds / 2, "secs": {}}, "notes": {"runs/x-job.json": "passed"},
                "receipts": {"runs/x-job.json": {"status": "passed", "seconds": seconds}}}

    def test_the_margins_are_the_named_ones(self):
        self.assertEqual(budget.MEMORY_MARGIN, 1.25)
        self.assertEqual(budget.WALL_MARGIN, 1.25)

    def test_exactly_the_required_budget_admits_and_one_unit_less_refuses(self):
        record = self.record()
        required_bytes = int(1_000_000_000 * budget.MEMORY_MARGIN)
        required_wall = 1000.0 * budget.WALL_MARGIN
        at_margin = budget.price(required_bytes / 1024 ** 2, required_wall, record)
        self.assertEqual(at_margin["verdict"], budget.ADMITTED)
        below = budget.price((required_bytes - 1) / 1024 ** 2, required_wall - 0.001, record)
        self.assertEqual(below["verdict"], budget.REFUSED)

    def test_a_record_with_no_measured_cost_refuses_rather_than_guessing(self):
        empty = budget.record([], stages=None)
        verdict = budget.price(3072, 5400, empty)
        self.assertEqual(verdict["verdict"], budget.REFUSED)
        self.assertTrue(verdict["reasons"])


class TheCommandLineTests(unittest.TestCase):
    """A launch asks the pre-flight and gets an exit status, not a paragraph to read past."""

    def test_refuses_with_a_non_zero_status_and_prints_the_reason(self):
        import contextlib
        import io
        stream = io.StringIO()
        with contextlib.redirect_stdout(stream):
            code = budget.main(["--memory-mib", "1280", "--wall-seconds", "3300",
                                "--record", *[str(path) for path in SCORE_RECEIPTS],
                                "--report", str(REPORT), "--stages", str(LEDGER)])
        self.assertEqual(code, 1)
        self.assertIn("launch-budget-refused", stream.getvalue())
        self.assertIn("1,282.7", stream.getvalue())

    def test_admits_with_a_zero_status(self):
        import contextlib
        import io
        stream = io.StringIO()
        with contextlib.redirect_stdout(stream):
            code = budget.main(["--memory-mib", "3072", "--wall-seconds", "5400",
                                "--record", *[str(path) for path in SCORE_RECEIPTS],
                                "--report", str(REPORT), "--stages", str(LEDGER)])
        self.assertEqual(code, 0)
        self.assertIn("launch-budget-admitted", stream.getvalue())


class TheDefaultRuleTests(unittest.TestCase):
    """Pricing is the default: no flag, no silence."""

    def setUp(self):
        # The argv the receipts themselves record: this is the launch an operator repeats.
        self.recorded = json.loads(SCORE_RECEIPTS[0].read_text(encoding="utf-8"))["command"]

    def test_a_recorded_command_is_priced_with_no_pricing_flag(self):
        refused = budget.admission(self.recorded, 1280, 3300)
        self.assertEqual(refused["verdict"], budget.REFUSED)
        self.assertIn("1,282.7", " ".join(refused["reasons"]))
        admitted = budget.admission(self.recorded, 3072, 5400)
        self.assertEqual(admitted["verdict"], budget.ADMITTED)
        self.assertIn("runs/exp104-score-r3-job.json", json.dumps(admitted))

    def test_the_command_identity_survives_the_flags_an_attempt_changes(self):
        keys = [budget.command_key(json.loads(path.read_text(encoding="utf-8"))["command"])
                for path in SCORE_RECEIPTS]
        self.assertEqual(len(set(keys)), 1, "r1, r2 and r3 are the same command attempted three times")
        other = list(self.recorded)
        other[other.index("--fit-groups") + 1] = "64"
        self.assertNotEqual(budget.command_key(other), keys[0], "a different population is a different command")

    def test_a_recordless_command_records_that_no_record_existed(self):
        verdict = budget.admission([sys.executable, "-c", "raise SystemExit(0)"], 1280, 3300)
        self.assertEqual(verdict["verdict"], budget.UNPRICED)
        self.assertIn("no measured record", verdict["reason"])

    def test_an_opt_out_is_explicit_and_recorded(self):
        verdict = budget.admission(self.recorded, 1280, 3300, unpriced="a first run of a repaired command")
        self.assertEqual(verdict["verdict"], budget.BYPASSED)
        self.assertEqual(verdict["reason"], "a first run of a repaired command")

    def test_the_runner_refuses_a_recorded_command_with_no_pricing_flag(self):
        import subprocess
        import tempfile
        with tempfile.TemporaryDirectory() as scratch:
            receipt = Path(scratch) / "default-refusal.json"
            command = [sys.executable, str(ROOT / "scripts" / "run_bounded.py"),
                       "--memory-mib", "1280", "--wall-seconds", "3300", "--work-items", "446",
                       "--receipt", str(receipt), "--", *self.recorded]
            result = subprocess.run(command, cwd=ROOT, capture_output=True, text=True)
            self.assertEqual(result.returncode, 126, result.stdout + result.stderr)
            body = json.loads(receipt.read_text(encoding="utf-8"))
            self.assertEqual(body["status"], "underpriced")
            self.assertEqual(body["launch_budget"]["verdict"], budget.REFUSED)
            text = json.dumps(body["launch_budget"])
            self.assertIn("1,282.7", text)
            self.assertIn("runs/exp104-score-r1-job.json", text)
            self.assertIn("3,578.115", text)
            self.assertIn("2,862.492", text)
            # The child was never armed, so the receipt carries no admission at all.
            self.assertNotIn("admitted", body["status"])
            self.assertNotIn("child_pid", body)

    def test_the_runner_launches_a_recordless_command_with_the_verdict_recorded(self):
        import subprocess
        import tempfile
        with tempfile.TemporaryDirectory() as scratch:
            receipt = Path(scratch) / "unpriced.json"
            command = [sys.executable, str(ROOT / "scripts" / "run_bounded.py"),
                       "--memory-mib", "1536", "--wall-seconds", "120", "--work-items", "1",
                       "--receipt", str(receipt), "--",
                       sys.executable, "-c", "raise SystemExit(0)"]
            result = subprocess.run(command, cwd=ROOT, capture_output=True, text=True)
            body = json.loads(receipt.read_text(encoding="utf-8"))
            self.assertEqual(body["launch_budget"]["verdict"], budget.UNPRICED)
            self.assertIn("no measured record", body["launch_budget"]["reason"])
            if body["status"] == "memory_pressure":
                # The price admitted the launch; the host's own commit charge did not.
                self.skipTest("the host cannot carry the declared job: "
                              + str(body["system_pressure"]["reason"]))
            self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
            self.assertEqual(body["status"], "passed")


class TheRunnerTests(unittest.TestCase):
    """The launch point asks the pre-flight, so the gate cannot be walked past."""

    def test_an_underpriced_launch_is_refused_before_the_job_is_armed(self):
        import subprocess
        import tempfile
        with tempfile.TemporaryDirectory() as scratch:
            receipt = Path(scratch) / "underpriced.json"
            command = [sys.executable, str(ROOT / "scripts" / "run_bounded.py"),
                       "--memory-mib", "1280", "--wall-seconds", "3300", "--work-items", "1",
                       "--receipt", str(receipt),
                       "--price-against", *[str(path) for path in SCORE_RECEIPTS],
                       "--price-report", str(REPORT), "--price-stages", str(LEDGER),
                       "--", sys.executable, "-c", "raise SystemExit(9)"]
            result = subprocess.run(command, cwd=ROOT, capture_output=True, text=True)
            self.assertEqual(result.returncode, 126, result.stdout + result.stderr)
            body = json.loads(receipt.read_text(encoding="utf-8"))
            self.assertEqual(body["status"], "underpriced")
            self.assertEqual(body["launch_budget"]["verdict"], budget.REFUSED)
            self.assertIn("1,282.7", result.stdout)
            # The child never ran: a refusal is not a failed job.
            self.assertNotIn("admitted", body["status"])

    def test_a_priced_launch_still_admits_and_runs(self):
        import subprocess
        import tempfile
        with tempfile.TemporaryDirectory() as scratch:
            receipt = Path(scratch) / "admitted.json"
            command = [sys.executable, str(ROOT / "scripts" / "run_bounded.py"),
                       "--memory-mib", "3072", "--wall-seconds", "5400", "--work-items", "1",
                       "--receipt", str(receipt),
                       "--price-against", *[str(path) for path in SCORE_RECEIPTS],
                       "--price-report", str(REPORT), "--price-stages", str(LEDGER),
                       "--", sys.executable, "-c", "raise SystemExit(0)"]
            result = subprocess.run(command, cwd=ROOT, capture_output=True, text=True)
            body = json.loads(receipt.read_text(encoding="utf-8"))
            # An admitted launch records the price that admitted it, so the receipt is its own defence;
            # that verdict is asserted before the host's own pressure can refuse the job.
            self.assertEqual(body["launch_budget"]["verdict"], budget.ADMITTED)
            if body["status"] == "memory_pressure":
                self.skipTest("the host cannot carry the declared job: "
                              + str(body["system_pressure"]["reason"]))
            self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
            self.assertEqual(body["status"], "passed")


if __name__ == "__main__":
    unittest.main()
