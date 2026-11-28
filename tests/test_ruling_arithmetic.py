"""Every published price must be one derivable chain: groups -> board cap -> cells -> seconds -> ceiling -> cache.

The ruling request's first version put a declared board count beside a cell count that belonged to a different board
count (3,072 boards with 614,200 cells; 6,144 with 1,228,600). These tests make that class of drift a failure: the
committed JSON must close the chain, and every document that quotes a price must quote a pair the lattice permits.
"""

import json
import re
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
ADJUDICATION = ROOT / "docs" / "exp103-adjudication.json"
CELLS = 200
FEATURES = 158

EXP103_DOCS = [
    "docs/RULING_REQUEST_STAGE_CONTROL.md",
    "docs/EXP103_ADJUDICATION.md",
    "docs/EXP103_ENLARGED_FIT.md",
]

QUOTING_DOCS = [
    "docs/RULING_REQUEST_STAGE_CONTROL.md",
    "docs/EXP103_ADJUDICATION.md",
    "docs/EXP103_ENLARGED_FIT.md",
    "docs/DIRECTION.md",
    "docs/CONTINUATION_STATE.md",
    "docs/PLAN.md",
    "docs/SESSION_HANDOFF.md",
    "README.md",
]


def load():
    return json.loads(ADJUDICATION.read_text(encoding="utf-8"))


def text(relative):
    return (ROOT / relative).read_text(encoding="utf-8", errors="replace")


class OptionChainTests(unittest.TestCase):
    def setUp(self):
        self.adj = load()
        self.options = self.adj["options"]
        self.measured = self.adj["measured"]

    def test_every_option_closes_its_own_chain(self):
        feature_rate = self.measured["feature_rate_seconds_per_board"]
        fit_rate = self.measured["fit_rate_seconds_per_board"]
        census = self.measured["census_seconds"]
        for name, option in self.options.items():
            with self.subTest(option=name):
                self.assertEqual(option["boards_cap"], option["groups"] * 3)
                self.assertEqual(option["cells_cap"], option["boards_cap"] * CELLS)
                self.assertAlmostEqual(option["feature_seconds"],
                                       round(option["boards_cap"] * feature_rate, 2), places=2)
                self.assertAlmostEqual(option["fit_seconds"],
                                       round(option["boards_cap"] * fit_rate, 2), places=2)
                self.assertAlmostEqual(
                    option["total_seconds"],
                    round(option["feature_seconds"] + option["fit_seconds"] + census, 2), places=2)
                self.assertEqual(option["declared_ceiling"] % 300, 0)
                self.assertGreaterEqual(option["declared_ceiling"], option["total_seconds"])
                self.assertLess(option["declared_ceiling"], option["total_seconds"] + 300)
                self.assertAlmostEqual(option["cache_mib_cap_f64"],
                                       option["cells_cap"] * FEATURES * 8 / 2 ** 20, places=1)
                self.assertAlmostEqual(option["cache_mib_cap_f32"],
                                       option["cells_cap"] * FEATURES * 4 / 2 ** 20, places=1)
                self.assertAlmostEqual(option["cache_mib_cap_f64"], 2 * option["cache_mib_cap_f32"], places=0)
                # the cap is the price; the population is a projection, and it can only come in under it
                self.assertLess(option["boards_projected_from_last_run"], option["boards_cap"])

    def test_the_ruling_quotes_the_options_exactly(self):
        ruling = text("docs/RULING_REQUEST_STAGE_CONTROL.md")
        for name, option in self.options.items():
            with self.subTest(option=name):
                self.assertIn(f"`{option['groups']:,}` groups", ruling)
                self.assertIn(f"`{option['boards_cap']:,}`", ruling)
                self.assertIn(f"`{option['cells_cap']:,}`", ruling)
                self.assertIn(f"`{option['total_seconds']}`", ruling)
                self.assertIn(f"`{option['declared_ceiling']}` s", ruling)
                self.assertIn(f"`{option['cache_mib_cap_f64']}` MiB", ruling)
                self.assertIn(f"`{option['cache_mib_cap_f32']}` MiB", ruling)

    def test_every_quoting_document_closes_its_board_cell_pair(self):
        """A board count and a cell count printed together must satisfy cells == 200 x boards."""
# `N boards / M cells` also describes capture strata (e.g. `11` boards / `1,199` captures), so the slash
        # form is checked only in the EXP-103 documents, whose every board is a lattice board of `200` cells.
        cap_pair = re.compile(r"board cap `([\d,]+)`,\s*`([\d,]+)` cells")
        slash_pair = re.compile(r"`([\d,]+)` boards? /\s*`([\d,]+)` cells")
        seen = 0
        for relative in QUOTING_DOCS:
            body = text(relative)
            patterns = [cap_pair]
            if relative in EXP103_DOCS:
                patterns.append(slash_pair)
            for pattern in patterns:
                for boards, cells in pattern.findall(body):
                    with self.subTest(document=relative, boards=boards, cells=cells):
                        self.assertEqual(int(cells.replace(",", "")),
                                         int(boards.replace(",", "")) * CELLS)
                        seen += 1
        self.assertGreaterEqual(seen, 4, "the ruling's board/cell pairs should still be readable")

    def test_no_document_prints_the_projected_population_as_the_cap(self):
        """3 x groups - 1 boards beside a cap's cells is the drift that voided the first request."""
        for name, option in self.options.items():
            projected = option["boards_projected_from_last_run"]
            for relative in QUOTING_DOCS:
                body = text(relative)
                with self.subTest(option=name, document=relative):
                    self.assertNotIn(f"`{projected:,}` boards / `{option['cells_cap']:,}` cells", body)

    def test_the_census_construction_price_is_carried_from_the_measured_census(self):
        census = self.measured["census_seconds"]
        for name, option in self.options.items():
            with self.subTest(option=name):
                self.assertAlmostEqual(option["census_seconds"], census, places=1)
                self.assertLess(option["census_seconds"], option["total_seconds"])


if __name__ == "__main__":
    unittest.main()
