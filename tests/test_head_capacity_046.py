"""The head lever is one tensor set, and the paired initialization is exact.

EXP-046's claim is a *head* comparison: the 64-unit hidden layer is the only difference between
the lever's initial state and the control's. The model builds the published `Linear(dim, 1)`
first, so it draws the control's own tensors, and draws the hidden layer from a rewound stream.
These tests pin that property before any fit spends a second.
"""
import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT/"src"), str(ROOT/"src"/"tetris_vision")]

import torch  # noqa: E402
from tetris_vision.model import ModelConfig, TetrisStateNet, architecture_name  # noqa: E402


def hidden_config():
    return ModelConfig(dimension=240, component_capacity=64, head_hidden=64)


class HeadArchitectureTests(unittest.TestCase):
    def test_the_published_name_is_unchanged_at_zero(self):
        self.assertEqual(architecture_name(ModelConfig()), "TetrisStateNet-M2")
        self.assertEqual(architecture_name(ModelConfig(dimension=240, component_capacity=64)),
                         "TetrisStateNet-M3-W48x96x192x256-D240")

    def test_a_hidden_width_is_part_of_the_derived_identity(self):
        self.assertEqual(architecture_name(hidden_config()),
                         "TetrisStateNet-M3-W48x96x192x256-D240-H64")

    def test_the_published_head_has_no_hidden_tensor_at_zero(self):
        model = TetrisStateNet(ModelConfig(dimension=240, component_capacity=64))
        self.assertIsNone(model.occupancy_hidden)
        keys = model.state_dict()
        self.assertEqual(keys["occupancy.weight"].shape, (1, 240))
        self.assertFalse([key for key in keys if key.startswith("occupancy.0.")])

    def test_the_hidden_head_replaces_the_linear_layer_at_the_declared_width(self):
        model = TetrisStateNet(hidden_config())
        keys = model.state_dict()
        self.assertEqual(keys["occupancy.0.weight"].shape, (64, 240))
        self.assertEqual(keys["occupancy.2.weight"].shape, (1, 64))
        self.assertNotIn("occupancy.weight", keys)

    def test_every_non_head_tensor_keeps_the_paired_initialization(self):
        torch.manual_seed(20261026)
        control = TetrisStateNet(ModelConfig(dimension=240, component_capacity=64))
        torch.manual_seed(20261026)
        lever = TetrisStateNet(hidden_config())
        left = {key: value for key, value in control.state_dict().items()
                if not key.startswith("occupancy.")}
        right = {key: value for key, value in lever.state_dict().items()
                 if not key.startswith("occupancy.")}
        self.assertEqual(set(left), set(right))
        differing = [key for key in left if not torch.equal(left[key], right[key])]
        self.assertEqual(differing, [])


if __name__ == "__main__":
    unittest.main()
