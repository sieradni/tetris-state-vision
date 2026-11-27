"""Contracts for the frozen-trunk discriminator (EXP-079).

The arm exists only if the freeze is real: the trunk must receive no gradient, must not move by a
single bit, and the head-side path must still learn. These are asserts in the run itself
(`frozen_trunk_report` refuses to publish a moved or gradient-carrying trunk) and here, the way the
flag-off guarantee is asserted rather than assumed.
"""
import contextlib
import io
import sys
import tempfile
import unittest
from dataclasses import replace
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT/"scripts"))

from tetris_vision.model import ModelConfig, TetrisStateNet  # noqa: E402
from train_m2_stream import (HEAD_SIDE_PREFIXES, arguments, freeze_trunk,  # noqa: E402
                             frozen_trunk_report)


def tiny(evidence=1):
    return replace(ModelConfig.pilot(), cell_evidence=evidence)


def forward(model, seed=7):
    generator = torch.Generator().manual_seed(seed)
    pixels = torch.rand(1, 3, 64, 96, generator=generator)
    valid = torch.ones(1, 1, 64, 96, dtype=torch.bool)
    return model(pixels, valid)["final"]["occupancy"]


def one_step(model):
    """One honest update through the head-side parameters only."""
    torch.manual_seed(0)
    trainable = [p for p in model.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW(trainable, lr=1e-3)
    optimizer.zero_grad()
    forward(model).sum().backward()
    optimizer.step()


COMMON = ["--model", "accuracy", "--steps", "2", "--output", "runs/tmp", "--profile-square"]
BASE = [*COMMON, "--cell-evidence", "1"]


def refusal(argv):
    """The declared refusal itself, not any incidental exit: its message is what is checked."""
    buffer = io.StringIO()
    with contextlib.redirect_stderr(buffer), unittest.TestCase().assertRaises(SystemExit):
        arguments(argv)
    return buffer.getvalue()


class ParserTests(unittest.TestCase):
    def test_the_arm_is_refused_without_the_read_path_it_discriminates(self):
        # Without --cell-evidence 1 there is no patch to abstract over, so the arm would measure
        # nothing; without a declared trunk there is no freeze to hold.
        self.assertIn("frozen-trunk", refusal(
            COMMON + ["--freeze-trunk", "1", "--init-weights-from", "runs/x"]))
        self.assertIn("frozen-trunk", refusal(BASE + ["--freeze-trunk", "1"]))

    def test_the_arm_is_refused_beside_a_mode_that_would_move_the_trunk(self):
        self.assertIn("frozen-trunk", refusal(
            BASE + ["--freeze-trunk", "1", "--init-weights-from", "runs/x",
                    "--resume-from", "runs/y"]))
        # Each staged or separately scheduled mode has its own guard; either way the pair cannot run.
        for extra in (["--freeze-backbone"], ["--type-head-rate-factor", "4"],
                      ["--accumulation-policy", "balanced-eight-v1"]):
            refusal(BASE + ["--freeze-trunk", "1", "--init-weights-from", "runs/x", *extra])

    def test_the_arm_parses_alone_and_defaults_off(self):
        self.assertEqual(arguments(BASE).freeze_trunk, 0)
        parsed = arguments(BASE + ["--freeze-trunk", "1", "--init-weights-from", "runs/x"])
        self.assertEqual(parsed.freeze_trunk, 1)


class FreezeTests(unittest.TestCase):
    def test_only_the_head_side_paths_stay_trainable(self):
        model = TetrisStateNet(tiny())
        before = {name: value.clone() for name, value in model.state_dict().items()}
        trainable = freeze_trunk(model)
        self.assertTrue(trainable)
        for name in trainable:
            self.assertTrue(name.startswith(HEAD_SIDE_PREFIXES), name)
        for name, parameter in model.named_parameters():
            self.assertEqual(parameter.requires_grad, name.startswith(HEAD_SIDE_PREFIXES), name)
            if not parameter.requires_grad:
                self.assertTrue(torch.equal(before[name], model.state_dict()[name]), name)

    def test_a_model_without_the_read_path_is_refused(self):
        with self.assertRaises(ValueError):
            freeze_trunk(TetrisStateNet(tiny(0)))

    def test_a_fit_leaves_the_trunk_bit_identical_and_grad_free(self):
        model = TetrisStateNet(tiny())
        freeze_trunk(model)
        with tempfile.TemporaryDirectory() as directory:
            initial = Path(directory)/"initial-weights.pt"
            torch.save(model.state_dict(), initial)
            started = frozen_trunk_report(model, initial)
            self.assertEqual(started["moved"], [])
            self.assertEqual(started["gradients"], [])
            one_step(model)
            report = frozen_trunk_report(model, initial)
        self.assertEqual(report["moved"], [], "the frozen trunk moved during the fit")
        self.assertEqual(report["gradients"], [], "a frozen tensor carried a gradient")
        self.assertEqual(report["trainable"], started["trainable"])
        self.assertGreater(report["frozen"], 0)
        head = dict(model.named_parameters())
        self.assertTrue(all(head[name].grad is not None for name in report["trainable"]))

    def test_the_report_names_a_trunk_tensor_that_moved(self):
        model = TetrisStateNet(tiny())
        freeze_trunk(model)
        with tempfile.TemporaryDirectory() as directory:
            initial = Path(directory)/"initial-weights.pt"
            torch.save(model.state_dict(), initial)
            moved_name = next(name for name, parameter in model.named_parameters()
                              if not parameter.requires_grad)
            with torch.no_grad():
                dict(model.named_parameters())[moved_name].add_(1.0)
            report = frozen_trunk_report(model, initial)
        self.assertEqual(report["moved"], [moved_name])


if __name__ == "__main__":
    unittest.main()
