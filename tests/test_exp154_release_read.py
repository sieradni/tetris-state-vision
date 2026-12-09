"""EXP-154's record must be the run its card pre-registered, and nothing more.

The card fixed the two claims, their bars, the four gates and the verdict rule before the run. This module keeps
the report honest: the bars are the card's numerals, the population is the declared block, the queue and hold
claim is about settlement and not about a lucky match with an `unknown` truth, and the run cannot become a
deployable read or a product claim by a later edit.
"""
import json
from pathlib import Path
import unittest

ROOT = Path(__file__).resolve().parents[1]
CARDS = ROOT / "docs" / "EXPERIMENT_CARDS.md"
REPORT = ROOT / "docs" / "exp154-release-read.json"
STATE = ROOT / "docs" / "CONTINUATION_STATE.md"
ARTIFACTS = ("example", "m20-two-path-control-r1")


def read(path):
    return path.read_text(encoding="utf-8")


def card_block():
    text = read(CARDS)
    start = text.index("## EXP-154")
    end = text.find("\n## EXP-", start+1)
    return text[start:end if end > 0 else len(text)]


class ReleaseReadTests(unittest.TestCase):
    def setUp(self):
        self.card = card_block()
        self.report = json.loads(read(REPORT))

    def test_the_card_states_both_claims_and_the_verdict_rule_before_the_run(self):
        for phrase in ("Committed before execution", "`document_matches_the_instrument`",
                       "`queue_and_hold_are_refused`", "`release-read-scored` iff all four gates hold",
                       "no averaging across boards or clients"):
            self.assertIn(phrase, self.card, phrase)

    def test_every_bar_is_the_card_numeral(self):
        claim = self.report["bar"]["claims"]["document_matches_the_instrument"]
        for value in (claim["lower"], claim["upper"]):
            self.assertIn("%.6f" % value, self.card, "bar %.6f must be the card's" % value)
        self.assertIn("%.6f" % claim["lower"], self.card)
        self.assertEqual(claim["lower"], self.report["bar"]["instrument_own_frame"]
                         -self.report["bar"]["margin"])

    def test_the_control_artifact_is_the_packaged_one(self):
        # V-381: the first card named the latency receipt's artifact as the figure's own instrument. The
        # instrument the read-side cards quote is the packaged checkpoint, so the claim is pinned to it and
        # `m20` stays a second reported artifact.
        claim = self.report["claims"]["document_matches_the_instrument"]
        self.assertEqual(claim["artifact"], "example")
        self.assertEqual(sorted(self.report["board"]), sorted(ARTIFACTS))
        self.assertGreater(self.report["board"]["m20-two-path-control-r1"]["pooled_f1_refusals_as_failures"],
                           self.report["board"]["example"]["pooled_f1_refusals_as_failures"])
        self.assertIn("V-381", self.card)

    def test_the_population_is_the_declared_block(self):
        population = self.report["population"]
        self.assertEqual(population["boards_per_client"], 40)
        self.assertEqual(population["boards"], 120)
        self.assertEqual(sorted(population["clients"]),
                         ["realmatch_blueprint", "realmatch_fourtris", "realmatch_fourwide"])
        self.assertEqual(sorted(a["name"] for a in population["artifacts"]), sorted(ARTIFACTS))
        self.assertIn("700000", population["seed_rule"])

    def test_the_refusal_rule_is_the_release_rule(self):
        rule = self.report["bar"]["refusal_rule"]
        self.assertIn("failure in both", rule)
        self.assertIn("false positive where the truth is empty", rule)
        self.assertIn("CORE_GOALS goal 6", rule)
        self.assertIn("`null` cells", self.card)

    def test_every_gate_holds_unless_the_run_is_void(self):
        gates = self.report["gates"]
        self.assertEqual(sorted(gates), ["abstentions_are_the_documents_own", "every_artifact_loads",
                                         "every_document_is_a_review_request",
                                         "population_is_the_declared_block"])
        self.assertEqual(self.report["void"], not all(gates.values()))
        self.assertEqual(self.report["verdict"], "void" if self.report["void"] else "release-read-scored")

    def test_the_queue_and_hold_claim_is_about_settlement(self):
        claim = self.report["claims"]["queue_and_hold_are_refused"]
        self.assertEqual(sorted(claim["settled_queue_slots"]), sorted(ARTIFACTS))
        self.assertEqual(sorted(claim["hold_settled_boards"]), sorted(ARTIFACTS))
        expected = all(claim["settled_queue_slots"][name] == 0 and claim["hold_settled_boards"][name] == 0
                       for name in ARTIFACTS)
        self.assertEqual(claim["met"], expected)
        self.assertIn("Settled means a definite read", self.card)
        # an exact match with an `unknown` truth is not a read, and the report keeps the two counts apart
        for name in ARTIFACTS:
            self.assertIn("hold_exact_boards", self.report["board"][name])
            self.assertNotIn("hold_exact_boards", claim)

    def test_the_arm_is_not_a_deployable_read(self):
        self.assertFalse(self.report["deployable"])
        self.assertEqual(self.report["verdicts"].get("document_matches_the_instrument"),
                         "void" if self.report["void"] else
                         ("met" if self.report["claims"]["document_matches_the_instrument"]["met"]
                          else "refused"))

    def test_the_state_page_carries_the_result_and_its_report(self):
        state = read(STATE)
        self.assertIn("EXP-154", state)
        self.assertIn("docs/exp154-release-read.json", state)


if __name__ == "__main__":
    unittest.main()
