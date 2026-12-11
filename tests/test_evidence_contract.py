"""Gate evidence is one head, one clean tree, one card.

Three failures cost this campaign turns by hand, and none of them was visible to the suite:

1. the corpus gate ran at one commit, the full suite at another, and the receipts were committed at a
   third, so no single head ever satisfied the mission's done condition;
2. a job JSON was cited from a tree that was dirty at admission, so the number could not be attributed
   to the code that produced it;
3. an experiment card drifted from its registration commit and nothing noticed until much later.

`check_evidence` refuses each of them, and `collect` is the only part that reads the repository.  The
rule for one head is stated per *closing group*: a verification block (the gate receipts that close an
experiment) must cite exactly one head, and so must any group of run receipts that stands in for it.
Profile, fit and read receipts of a multi-day experiment are separate groups because they are separate
runs - the thing that must not drift is the evidence that closes the card.

The card rule compares the *numerals* of the gate lines against the commit that registered the card.
EXP-035's kill bullet gained the numeral `0` when its wording was repaired after the run, so its
allowance is explicit, keyed to V-252, and is itself asserted here: the defect id must exist in
BUG_LOG, it must be OPEN, the registration commit must be the one this module computes, and the added
and removed numeral sets must be exactly what the allowance declares.  A blanket skip would have hidden
the drift; this does not.
"""
import json
import re
import subprocess
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
CARDS = "docs/EXPERIMENT_CARDS.md"
BUG_LOG = ROOT / "docs" / "BUG_LOG.md"
TRIAL = re.compile(r"^EXP-\d+[A-Z]?$")
NUMERAL = re.compile(r"\d[\d,\.]*")
GATE_LINE = re.compile(r"^- (Kill|Admission|Population|Cost|Disk)|\*\*(null|Null|refutation|Refutation)")

# Card-prose deviations that a reviewer has seen and recorded.  Every field is checked against the
# repository, so an allowance cannot outlive the defect it excuses or cover a different change.
CARD_ALLOWANCES = {
    "EXP-035": {"defect": "V-252", "registration": "8d45e69",
                "added": frozenset({"0"}), "removed": frozenset()},
    # EXP-046's cost addendum was committed before the fit (5658273) and its Result must report
    # measured cost; both lines begin with `- Cost`, so the gate-line rule reads their numerals as
    # card gates. No gate, population, kill or bar numeral moved (V-280).
    # EXP-055's kill line named its two negative bands without a numeral, which the workflow
    # contract requires; the repaired line states the 3.55x floor it would have to beat. Nothing
    # else in the card moved (V-288).
    "EXP-055": {"defect": "V-288", "registration": "ec4be39", "added": frozenset({"3.55"}),
                "removed": frozenset()},
    "EXP-046": {"defect": "V-280", "registration": "f7b0456",
                "added": frozenset({"0.862637", "1", "1,161.5", "11", "182.802", "2,601.03",
                                    "2.540", "2026", "24", "240", "4,096", "4.482"}),
                "removed": frozenset()},
}


class EvidenceViolation(AssertionError):
    """A gate's evidence is not attributable to one clean head, or its card drifted."""


def gate_words(text):
    out = set()
    for line in text.splitlines():
        if GATE_LINE.match(line):
            out |= {value.strip(".,") for value in NUMERAL.findall(line)}
    return out


def card_section(text, trial):
    head = f"## {trial} "
    if head not in text:
        return None
    start = text.index(head)
    rest = text[start+len(head):]
    following = re.search(r"\n## EXP-", rest)
    return text[start:start+len(head)+(following.start() if following else len(rest))]


HISTORY = re.compile(r"^(superseded_|failed_att|.*_attempts?$)")


def check_evidence(experiments, is_ancestor=None):
    """Refuse split heads, dirty receipts, unattributable receipts and drifted card gates.

    `experiments` is `{trial: {"groups": {role: [receipt dicts]}, "holder": commit}}` where a receipt
    dict carries `path`, `head`, `dirty`, `status` and `exit_code`.  `is_ancestor(a, b)` answers whether
    `a` is reachable from `b`; it is injected so the rule can be tested without a repository.
    """
    is_ancestor = (lambda a, b: a == b) if is_ancestor is None else is_ancestor
    for trial, block in sorted(experiments.items()):
        if not block["groups"]:
            # An experiment with no receipt this module can resolve has no gate evidence to attribute;
            # it is out of scope rather than a pass, and the guard below keeps it that way.
            continue
        for role, receipts in sorted(block["groups"].items()):
            if role == "history":
                # Receipts the aggregate keeps as a superseded or failed attempt are history, not
                # closing evidence: they may be dirty, but each one must be recorded in BUG_LOG, so an
                # exemption is a documented defect rather than a free pass.
                for receipt in receipts:
                    failed = receipt["status"] != "passed" or receipt["exit_code"] != 0
                    recorded = Path(receipt["path"]).name in block.get("bug_log", "")
                    if receipt["dirty"] and not recorded:
                        raise EvidenceViolation(
                            f"{trial}: {receipt['path']} is a dirty receipt kept as history and "
                            "BUG_LOG never records it")
                    if not failed and not recorded:
                        raise EvidenceViolation(
                            f"{trial}: {receipt['path']} is exempted from the clean-receipt rule as "
                            "history, but it neither failed nor is recorded in BUG_LOG")
                continue
            heads = {receipt["head"] for receipt in receipts}
            if len(heads) != 1:
                raise EvidenceViolation(
                    f"{trial}/{role}: receipts cite {len(heads)} different heads {sorted(heads)}; "
                    "closing evidence must come from one clean head")
            head = heads.pop()
            for receipt in receipts:
                if receipt["dirty"]:
                    raise EvidenceViolation(
                        f"{trial}/{role}: {receipt['path']} reports git_dirty true, so its number "
                        "cannot be attributed to the code it names")
                if role == "gate" and (receipt["status"] != "passed" or receipt["exit_code"] != 0):
                    raise EvidenceViolation(
                        f"{trial}/{role}: {receipt['path']} is {receipt['status']} with exit "
                        f"{receipt['exit_code']}; a gate that did not pass is not closing evidence")
            if not is_ancestor(head, block["holder"]):
                raise EvidenceViolation(
                    f"{trial}/{role}: the cited head {head} is not an ancestor of the commit that "
                    f"holds the receipts ({block['holder']})")


def check_card(trial, registered, current, allowance=None, bug_log=""):
    """The gate numerals of a card must be the ones it was registered with, or an asserted deviation."""
    if registered is None:
        raise EvidenceViolation(f"{trial}: no registration commit carries this card")
    was, now = gate_words(registered), gate_words(current)
    if was == now:
        return
    if allowance is None:
        raise EvidenceViolation(
            f"{trial}: the card's gate numerals moved away from their registration "
            f"(added {sorted(now-was)}, removed {sorted(was-now)}) with no recorded allowance")
    added, removed = frozenset(now-was), frozenset(was-now)
    if allowance["added"] != added or allowance["removed"] != removed:
        raise EvidenceViolation(
            f"{trial}: the allowance for {allowance['defect']} declares added "
            f"{sorted(allowance['added'])} and removed {sorted(allowance['removed'])}, but the card "
            f"actually added {sorted(added)} and removed {sorted(removed)}")
    if removed:
        raise EvidenceViolation(
            f"{trial}: an allowance may excuse added prose, never the loss of a registered numeral "
            f"({sorted(removed)})")
    if allowance["defect"] not in bug_log:
        raise EvidenceViolation(
            f"{trial}: the allowance is keyed to {allowance['defect']}, which BUG_LOG does not record")
    entry = bug_log[bug_log.index(allowance["defect"]):]
    entry = entry[:entry.find("\n## ")] if "\n## " in entry else entry
    if "OPEN" not in entry.splitlines()[0]:
        raise EvidenceViolation(
            f"{trial}: the allowance is keyed to {allowance['defect']}, which is not recorded as OPEN "
            "on its own heading, so the deviation has been closed or never existed")


def git(*arguments):
    # Two historical card commits carry a Windows-1252 byte (0x92) in prose.  Decoding with
    # text=True made the reader thread die, so that commit's 459 KB body silently became "",
    # and any trial whose card first appeared there lost its registration.  Undecodable bytes
    # become U+FFFD instead of taking the whole body with them; no valid UTF-8 is dropped.
    result = subprocess.run(("git",)+arguments, cwd=ROOT, capture_output=True,
                            encoding="utf-8", errors="replace")
    if result.returncode != 0:
        raise EvidenceViolation("git " + " ".join(arguments) + " failed: " + result.stderr.strip())
    return result.stdout


def is_ancestor(head, holder):
    return subprocess.run(("git", "merge-base", "--is-ancestor", head, holder), cwd=ROOT,
                          capture_output=True, text=True).returncode == 0


def load_receipt(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def receipt(cited, directory=None):
    """Resolve a cited receipt: a path string, or the aggregate's own embedded receipt dict.

    Older aggregates embed the runner's fields under the receipt's key, newer ones cite a path; both
    are evidence, so both are read.  When a cited dict also exists on disk, the two must agree - a
    committed claim that disagrees with the file it names is the worst case this contract can catch.
    """
    if isinstance(cited, dict):
        if not cited.get("path") or not cited.get("git_head"):
            return None
        found = {"path": cited["path"], "head": cited["git_head"],
                 "dirty": bool(cited.get("git_dirty")), "status": cited.get("status"),
                 "exit_code": cited.get("exit_code")}
        on_disk = ROOT/cited["path"]
        if on_disk.is_file():
            body = load_receipt(on_disk)
            if body.get("git_head") and body["git_head"] != found["head"]:
                raise EvidenceViolation(
                    f"{cited['path']}: the aggregate says {found['head']}, the receipt says "
                    f"{body['git_head']}")
            if "git_dirty" in body and bool(body["git_dirty"]) != found["dirty"]:
                raise EvidenceViolation(
                    f"{cited['path']}: the aggregate and the receipt disagree about git_dirty")
        return found
    candidates = [ROOT/cited]
    if directory:
        candidates.insert(0, ROOT/"docs"/"evidence"/directory/Path(cited).name)
    for candidate in candidates:
        if candidate.is_file():
            body = load_receipt(candidate)
            if "git_head" not in body:
                return None
            return {"path": cited, "head": body["git_head"],
                    "dirty": bool(body.get("git_dirty")), "status": body.get("status"),
                    "exit_code": body.get("exit_code")}
    return None


def collect(root=ROOT, cards=None):
    """Every closed experiment's receipts grouped by role, plus the commit that holds its aggregate."""
    experiments = {}
    for aggregate in sorted(Path(root, "docs", "evidence").glob("*/result.json")):
        body = load_receipt(aggregate)
        trial = body.get("trial")
        if trial and TRIAL.match(str(trial)):
            key = str(trial)
        elif body.get("verification"):
            # A verification-only aggregate (the contract's own gate run) is policed the same way;
            # only cards are experiment-shaped, so it has none to check.
            key = aggregate.parent.name
        else:
            continue
        directory = aggregate.parent.name
        # One group per declared receipt: a profile and a read of the same experiment are separate
        # runs, and only a *group* that closes the experiment has to share a head.
        groups = {}
        for role, value in (body.get("receipts") or {}).items():
            found = receipt(value, directory) if isinstance(value, (str, dict)) else None
            if found:
                name = "history" if HISTORY.match(str(role)) else str(role)
                groups.setdefault(name, []).append(found)
        verification = body.get("verification") or {}
        for value in verification.values():
            if isinstance(value, dict) and value.get("path"):
                found = receipt(value["path"], directory)
                if found:
                    groups.setdefault("gate", []).append(found)
        holder = git("log", "-1", "--format=%H", "--",
                     str(aggregate.relative_to(root)).replace("\\", "/")).strip()
        experiments[key] = {"groups": groups, "holder": holder, "aggregate": aggregate,
                            "bug_log": ""}

    cards = CARDS if cards is None else cards
    text = Path(root, cards).read_text(encoding="utf-8")
    commits = git("log", "--reverse", "--format=%H", "--", cards).split()
    bodies = {commit: git("show", f"{commit}:{cards}") for commit in commits}
    bug_log = BUG_LOG.read_text(encoding="utf-8")
    for trial, block in experiments.items():
        block["bug_log"] = bug_log
        if not TRIAL.match(trial):
            block["registration"] = None
            continue
        registered = None
        for commit in commits:
            if card_section(bodies[commit], trial):
                registered = commit
                break
        check_card(trial, card_section(bodies[registered], trial) if registered else None,
                   card_section(text, trial), CARD_ALLOWANCES.get(trial), bug_log)
        block["registration"] = registered
    return experiments


def arm_receipts(body):
    """Every run an aggregate cites for an arm, whatever shape its `arms` block takes."""
    found = []

    def walk(node):
        if isinstance(node, dict):
            for key, value in node.items():
                if key == "receipt" and isinstance(value, str):
                    found.append(value)
                else:
                    walk(value)
        elif isinstance(node, list):
            for item in node:
                walk(item)

    walk(body.get("arms") or {})
    return found


def check_arm_receipts(body, aggregate, root=ROOT):
    """Refuse an arm whose citation is missing, failed, dirty or unanchored.

    A clean aggregate can still name the wrong run: EXP-045 first cited the receipt of a re-issued
    attempt that had failed, because the arm's path was typed rather than derived from the job the
    numbers came from.  The group rule above never saw it - `receipts` held the passing run - so an
    arm's own citation is checked here.
    """
    seen = 0
    for path in arm_receipts(body):
        receipt_path = Path(root)/path
        if not path.startswith("runs/") or not receipt_path.is_file():
            raise EvidenceViolation(f"{aggregate}: arm receipt {path} is not a run under runs/")
        data = load_receipt(receipt_path)
        seen += 1
        if "job_name" not in data and "supervisor_pid" not in data:
            continue  # a harness receipt proves its run through its tree block
        if data.get("status") != "passed" or data.get("exit_code") != 0:
            raise EvidenceViolation(
                f"{aggregate}: arm receipt {path} is {data.get('status')}, exit {data.get('exit_code')}")
        if data.get("git_dirty") is not False or not data.get("git_head"):
            raise EvidenceViolation(
                f"{aggregate}: arm receipt {path} is not anchored to a clean head")
    return seen


class ArmReceiptTests(unittest.TestCase):
    """An arm's cited receipt must be the run behind the number, and that run must have passed."""

    def test_every_aggregate_cites_passing_arm_receipts(self):
        cited = 0
        for aggregate in sorted((ROOT/"docs"/"evidence").glob("*/result.json")):
            cited += check_arm_receipts(load_receipt(aggregate), aggregate.relative_to(ROOT))
        self.assertGreater(cited, 0, "no arm receipt was checked")

    def test_a_failed_arm_receipt_is_refused(self):
        with tempfile.TemporaryDirectory() as scratch:
            runs = Path(scratch)/"runs"
            runs.mkdir()
            (runs/"failed.json").write_text(json.dumps(
                {"status": "failed", "exit_code": 1, "git_dirty": False,
                 "git_head": "0"*40, "job_name": "Local\\fixture"}), encoding="utf-8")
            body = {"arms": {"lever": {"receipt": "runs/failed.json"}}}
            with self.assertRaises(EvidenceViolation):
                check_arm_receipts(body, "fixture", Path(scratch))

    def test_a_missing_arm_receipt_is_refused(self):
        body = {"arms": {"lever": {"receipt": "runs/absent.json"}}}
        with self.assertRaises(EvidenceViolation):
            check_arm_receipts(body, "fixture")


class EvidenceContractTests(unittest.TestCase):
    """The repository's own evidence satisfies the rule, and each way of breaking it is refused."""

    @classmethod
    def setUpClass(cls):
        cls.experiments = collect()

    def test_every_closed_experiment_cites_one_clean_ancestral_head_per_group(self):
        check_evidence(self.experiments, is_ancestor)

    def test_the_exp035_gates_are_the_ones_the_record_quotes(self):
        block = self.experiments["EXP-035"]
        gates = {receipt["path"]: receipt for receipt in block["groups"]["gate"]}
        self.assertEqual(len(gates), 2, gates)
        suite = [r for p, r in gates.items() if "suite" in p]
        corpus = [r for p, r in gates.items() if "audit" in p]
        self.assertEqual(len(suite), 1)
        self.assertEqual(len(corpus), 1)
        self.assertEqual(suite[0]["status"], "passed")
        self.assertEqual(suite[0]["exit_code"], 0)
        self.assertFalse(suite[0]["dirty"])
        self.assertFalse(corpus[0]["dirty"])
        self.assertEqual(suite[0]["head"], corpus[0]["head"])
        self.assertTrue(is_ancestor(suite[0]["head"], block["holder"]))

    def test_the_exp035_gate_claims_match_the_artifacts_at_their_head(self):
        """corpus-valid and the test count are re-derived at the head the gates cite, not remembered."""
        body = json.loads((ROOT/"docs/evidence/exp035-decode/result.json").read_text(
            encoding="utf-8"))
        verification = body["verification"]
        head, suite, corpus = verification["head"], verification["suite"], verification["corpus_gate"]
        self.assertEqual(verification["git_dirty"], False)
        self.assertEqual(suite["status"], "passed")
        self.assertEqual(corpus["status"], "passed")
        committed = json.loads((ROOT/"docs/evidence/exp035-decode" /
                                Path(corpus["path"]).name).read_text(encoding="utf-8"))
        self.assertEqual(committed["git_head"][:len(head)], head)
        self.assertEqual(committed["git_dirty"], False)
        receipt = json.loads(git("show", f"{head}:docs/corpus-v4-audit-receipt.json"))
        self.assertEqual(corpus["verdict"], receipt["verdict"])
        self.assertEqual(corpus["defects"], len(receipt["defects"]))
        self.assertEqual(corpus["cases"], receipt["cases"])
        log = ROOT/"runs"/Path(suite["path"]).with_suffix(".log")
        if log.is_file():
            found = re.search(r"^Ran (\d+) tests", log.read_text(encoding="utf-8"), re.M)
            self.assertIsNotNone(found, "the suite log no longer records a test count")
            self.assertEqual(int(found.group(1)), suite["tests"])

    def test_the_allowance_is_the_only_card_prose_deviation_and_it_is_asserted(self):
        for trial, allowance in CARD_ALLOWANCES.items():
            self.assertIn(trial, self.experiments)
            self.assertEqual(self.experiments[trial]["registration"][:len(allowance["registration"])],
                             allowance["registration"],
                             f"{trial} allowance names the wrong registration commit")
            self.assertIn(allowance["defect"], BUG_LOG.read_text(encoding="utf-8"))
        text = BUG_LOG.read_text(encoding="utf-8")
        self.assertIn("## V-252 - OPEN", text)

    def test_the_superseded_attempt_is_history_named_in_the_bug_log(self):
        history = [r for block in self.experiments.values()
                   for r in block["groups"].get("history", [])]
        self.assertTrue(history, "the dirty EXP-031 profile should be kept as history")
        log = BUG_LOG.read_text(encoding="utf-8")
        for entry in history:
            if entry["dirty"]:
                self.assertIn(Path(entry["path"]).name, log)
        self.assertIn("runs/exp031-profile-job.json", log)
        self.assertIn("exp034-read-job.json", {Path(r["path"]).name for r in history})

    def test_history_that_neither_failed_nor_is_recorded_is_refused(self):
        block = {"EXP-000": {"holder": "b"*40, "bug_log": "nothing here", "groups": {
            "history": [{"path": "runs/x-job.json", "head": "a"*40, "dirty": False,
                         "status": "passed", "exit_code": 0}]}}}
        with self.assertRaises(EvidenceViolation) as caught:
            check_evidence(block)
        self.assertIn("neither failed nor is recorded", str(caught.exception))

    def test_a_dirty_archived_receipt_must_be_recorded(self):
        block = {"EXP-000": {"holder": "b"*40, "bug_log": "nothing here", "groups": {
            "history": [{"path": "runs/x-job.json", "head": "a"*40, "dirty": True,
                         "status": "passed", "exit_code": 0}]}}}
        with self.assertRaises(EvidenceViolation) as caught:
            check_evidence(block)
        self.assertIn("BUG_LOG never records it", str(caught.exception))

    def test_a_failed_attempt_is_exempt_without_a_bug_log_entry(self):
        block = {"EXP-000": {"holder": "b"*40, "bug_log": "nothing here", "groups": {
            "history": [{"path": "runs/x-job.json", "head": "a"*40, "dirty": False,
                         "status": "failed", "exit_code": 1}]}}}
        check_evidence(block)

    def test_the_campaign_failure_is_refused_on_this_repositorys_own_shapes(self):
        """The EXP-035 gate group, split the way the corpus gate and the suite actually were."""
        block = {"EXP-035": {"holder": self.experiments["EXP-035"]["holder"],
                             "groups": {"gate": [dict(r) for r in
                                                 self.experiments["EXP-035"]["groups"]["gate"]]}}}
        block["EXP-035"]["groups"]["gate"][1]["head"] = \
            "1f23e2a3f7e8d5b2c9a4e6f8d0b1c3a5e7f9a1b3"
        with self.assertRaises(EvidenceViolation) as caught:
            check_evidence(block, is_ancestor)
        self.assertIn("different heads", str(caught.exception))

    def test_split_heads_are_refused(self):
        block = {"EXP-000": {"holder": "b"*40, "groups": {"gate": [
            {"path": "a", "head": "a"*40, "dirty": False, "status": "passed", "exit_code": 0},
            {"path": "b", "head": "c"*40, "dirty": False, "status": "passed", "exit_code": 0}]}}}
        with self.assertRaises(EvidenceViolation) as caught:
            check_evidence(block, is_ancestor)
        self.assertIn("different heads", str(caught.exception))

    def test_a_dirty_receipt_is_refused(self):
        block = {"EXP-000": {"holder": "b"*40, "groups": {"gate": [
            {"path": "a", "head": "a"*40, "dirty": True, "status": "passed", "exit_code": 0}]}}}
        with self.assertRaises(EvidenceViolation) as caught:
            check_evidence(block, is_ancestor)
        self.assertIn("git_dirty true", str(caught.exception))

    def test_a_failed_gate_is_refused(self):
        block = {"EXP-000": {"holder": "b"*40, "groups": {"gate": [
            {"path": "a", "head": "a"*40, "dirty": False, "status": "failed", "exit_code": 1}]}}}
        with self.assertRaises(EvidenceViolation) as caught:
            check_evidence(block, is_ancestor)
        self.assertIn("not closing evidence", str(caught.exception))

    def test_a_receipt_from_an_uncited_head_is_refused(self):
        block = {"EXP-000": {"holder": "b"*40, "groups": {"run": [
            {"path": "a", "head": "c"*40, "dirty": False, "status": "passed", "exit_code": 0}]}}}
        with self.assertRaises(EvidenceViolation) as caught:
            check_evidence(block, lambda a, b: False)
        self.assertIn("not an ancestor", str(caught.exception))

    def test_an_experiment_with_no_resolvable_receipts_is_out_of_scope(self):
        check_evidence({"EXP-000": {"holder": "b"*40, "groups": {}}})

    def test_an_unrecorded_card_drift_is_refused(self):
        with self.assertRaises(EvidenceViolation) as caught:
            check_card("EXP-000", "- Kill: `0` cells.\n", "- Kill: `1` cells.\n")
        self.assertIn("no recorded allowance", str(caught.exception))

    def test_a_registered_numeral_cannot_be_dropped_by_an_allowance(self):
        allowance = {"defect": "V-252", "registration": "0"*40,
                     "added": frozenset(), "removed": frozenset({"2"})}
        with self.assertRaises(EvidenceViolation) as caught:
            check_card("EXP-000", "- Kill: `2` cells.\n", "- Kill: cells.\n",
                       allowance, "## V-252 - OPEN\n")
        self.assertIn("never the loss of a registered numeral", str(caught.exception))

    def test_an_allowance_that_does_not_match_the_drift_is_refused(self):
        allowance = {"defect": "V-252", "registration": "0"*40,
                     "added": frozenset({"9"}), "removed": frozenset()}
        with self.assertRaises(EvidenceViolation) as caught:
            check_card("EXP-000", "- Kill: `2` cells.\n", "- Kill: `2` cells and `0`.\n",
                       allowance, "## V-252 - OPEN\n")
        self.assertIn("actually added", str(caught.exception))

    def test_an_allowance_for_a_closed_defect_is_refused(self):
        allowance = {"defect": "V-252", "registration": "0"*40,
                     "added": frozenset({"0"}), "removed": frozenset()}
        with self.assertRaises(EvidenceViolation) as caught:
            check_card("EXP-000", "- Kill: `2`.\n", "- Kill: `2` and `0`.\n",
                       allowance, "## V-252 - CLOSED\n")
        self.assertIn("not recorded as OPEN", str(caught.exception))

    def test_each_result_block_sits_under_its_own_cards_heading(self):
        text = Path(CARDS).read_text(encoding="utf-8")
        heading = None
        placed = 0
        for line in text.splitlines():
            if line.startswith("## EXP-"):
                heading = line[3:].split(" ")[0]
                continue
            match = re.match(r"- \*\*Result \(.*?report `docs/(exp\d+)-", line)
            if not match:
                continue
            numeral = "EXP-" + match.group(1)[3:]
            placed += 1
            self.assertEqual(
                numeral,
                heading,
                f"a result for {numeral} sits under {heading}: an insertion anchored on a line that also appears "
                f"in the previous card put it in the wrong card",
            )
        self.assertGreaterEqual(placed, 5)

    def test_an_allowance_for_an_unknown_defect_is_refused(self):
        allowance = {"defect": "V-999", "registration": "0"*40,
                     "added": frozenset({"0"}), "removed": frozenset()}
        with self.assertRaises(EvidenceViolation) as caught:
            check_card("EXP-000", "- Kill: `2`.\n", "- Kill: `2` and `0`.\n",
                       allowance, "## V-252 - OPEN\n")
        self.assertIn("BUG_LOG does not record", str(caught.exception))


if __name__ == "__main__":
    unittest.main()
