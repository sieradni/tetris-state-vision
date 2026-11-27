"""Contracts for the local-evidence read path (EXP-078).

The declared change is narrow and testable without a fit: `0` must be exactly the published model,
`1` must add a raster patch the head can actually differentiate through, and the value must survive
the three gates every declared field passes - the model's own validation, the parser, and the
resource-admission join. The declaration-propagation class (V-141, V-142, V-145) is exactly the
failure this module exists to catch: a field carried by two of the three and refused by the third.
"""
import sys
import unittest
from dataclasses import replace
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT/"scripts"))

from tetris_vision.losses import CELL_EVIDENCE_ARMS, require_cell_evidence  # noqa: E402
from tetris_vision.model import (CELL_EVIDENCE_TAPS, ModelConfig,  # noqa: E402
                                 TetrisStateNet)


def tiny(evidence):
    return replace(ModelConfig.pilot(), cell_evidence=evidence)


def forward(model, seed=7):
    generator = torch.Generator().manual_seed(seed)
    pixels = torch.rand(1, 3, 64, 96, generator=generator)
    valid = torch.ones(1, 1, 64, 96, dtype=torch.bool)
    return model(pixels, valid)


class PublishedIdentityTests(unittest.TestCase):
    def test_zero_adds_no_tensor_parameter_or_head_width(self):
        model = TetrisStateNet(tiny(0))
        state = model.state_dict()
        self.assertFalse(any(key.startswith("cell_evidence") for key in state))
        self.assertEqual(model.occupancy.in_features, model.config.dimension)
        published = TetrisStateNet(ModelConfig.pilot())
        self.assertEqual(list(state), list(published.state_dict()))
        self.assertEqual(sum(p.numel() for p in model.parameters()),
                         sum(p.numel() for p in published.parameters()))

    def test_zero_matches_the_published_forward_bitwise(self):
        torch.manual_seed(11)
        with_off = TetrisStateNet(tiny(0))
        torch.manual_seed(11)
        published = TetrisStateNet(ModelConfig.pilot())
        self.assertEqual(with_off.state_dict().keys(), published.state_dict().keys())
        for name, value in published.state_dict().items():
            self.assertTrue(torch.equal(value, with_off.state_dict()[name]), name)
        self.assertEqual(forward(with_off)["final"]["occupancy"].tolist(),
                         forward(published)["final"]["occupancy"].tolist())


class EvidenceHeadTests(unittest.TestCase):
    def test_the_grid_is_five_by_five_inside_the_cell_and_not_in_the_state(self):
        model = TetrisStateNet(tiny(1))
        offsets = model.cell_evidence_offsets
        self.assertEqual(tuple(offsets.shape), (1, 1, CELL_EVIDENCE_TAPS*CELL_EVIDENCE_TAPS, 2))
        self.assertAlmostEqual(float(offsets.max()), 0.45, places=6)
        self.assertAlmostEqual(float(offsets.min()), -0.45, places=6)
        self.assertFalse(any(key.startswith("cell_evidence_offsets")
                             for key in model.state_dict()))

    def test_the_head_widens_to_take_both_paths(self):
        model = TetrisStateNet(tiny(1))
        self.assertIsNotNone(model.cell_evidence)
        self.assertEqual(model.occupancy.in_features, 2*model.config.dimension)
        self.assertEqual(model.cell_evidence[0].in_features,
                         CELL_EVIDENCE_TAPS*CELL_EVIDENCE_TAPS*3)

    def test_every_published_tensor_keeps_the_control_initialization(self):
        torch.manual_seed(13)
        control = TetrisStateNet(tiny(0)).state_dict()
        torch.manual_seed(13)
        arm = TetrisStateNet(tiny(1)).state_dict()
        shared = [key for key in control if not key.startswith(("occupancy.",))]
        self.assertTrue(shared)
        for key in shared:
            self.assertIn(key, arm)
            self.assertTrue(torch.equal(control[key], arm[key]), key)

    def test_the_evidence_path_reaches_the_decision_with_gradient(self):
        model = TetrisStateNet(tiny(1))
        output = forward(model)
        logits = output["final"]["occupancy"]
        self.assertEqual(tuple(logits.shape), (1, 26, 10))
        self.assertTrue(bool(torch.isfinite(logits).all()))
        logits.sum().backward()
        gradient = model.cell_evidence[0].weight.grad
        self.assertIsNotNone(gradient)
        self.assertTrue(bool(gradient.abs().sum() > 0))


class DeclarationPropagationTests(unittest.TestCase):
    def test_the_model_accepts_exactly_the_declared_arms(self):
        modes = []
        for value in (-1, 0, 1, 2):
            try:
                ModelConfig(cell_evidence=value)
            except ValueError:
                continue
            modes.append(value)
        self.assertEqual(tuple(modes), CELL_EVIDENCE_ARMS)

    def test_the_parser_and_the_join_carry_both_arms(self):
        from train_m2_stream import arguments
        base = ["--output", "runs/exp078-propagation-probe", "--model", "accuracy",
                "--steps", "2", "--profile-square"]
        for value in CELL_EVIDENCE_ARMS:
            parsed = arguments(base+["--cell-evidence", str(value)])
            self.assertEqual(parsed.cell_evidence, value)
            summary = {"arguments": {"cell_evidence": value},
                       "recovery_contract": {"cell_evidence": value}}
            self.assertIsNone(require_cell_evidence(value, summary), value)
        with self.assertRaises(SystemExit):
            arguments(base+["--cell-evidence", "2"])

    def test_the_join_refuses_a_summary_that_did_not_declare_it(self):
        summary = {"arguments": {"cell_evidence": 1},
                   "recovery_contract": {"cell_evidence": 0}}
        with self.assertRaisesRegex(ValueError, "cell evidence differs"):
            require_cell_evidence(1, summary)
        with self.assertRaisesRegex(ValueError, "cell evidence differs"):
            require_cell_evidence(0, {"arguments": {"cell_evidence": 1},
                                      "recovery_contract": {"cell_evidence": 1}})

    def test_a_second_head_form_is_refused_beside_it(self):
        from train_m2_stream import arguments
        base = ["--output", "runs/exp078-propagation-probe", "--model", "accuracy",
                "--steps", "2", "--profile-square", "--cell-evidence", "1"]
        with self.assertRaises(SystemExit):
            arguments(base+["--head-hidden", "64"])


if __name__ == "__main__":
    unittest.main()
