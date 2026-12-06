"""V-365: a refit installed into the published head must be the function that was fitted.

`fit_logistic` returns weights in the design it was given, and every card in this line gives it a
standardised design. Installing those weights unchanged into `model.occupancy` evaluates
`w . (x - mean)/sd + b` as though it were `w . x + b`, so the header's held-out numbers would describe a
head nobody fitted. EXP-139 and EXP-140 did exactly that, and EXP-141's gate caught it by demanding that
a cell-only arm reproduce EXP-140's own figure. These tests keep the repair.
"""
import sys
import unittest
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
sys.path.insert(0, str(ROOT / "src"))
from exp139_surface_distillation import fit_logistic, install


def fitted(dimension=5, cells=400, seed=7):
    rng = np.random.default_rng(seed)
    features = rng.normal(size=(cells, dimension))+np.linspace(-2, 2, dimension)
    labels = (features @ rng.normal(size=dimension) > 0.5).astype(np.float64)
    mean, deviation = features.mean(0), features.std(0)+1e-9
    weight, bias, _ = fit_logistic((features-mean)/deviation, labels)
    return features, labels, weight, bias, mean, deviation


class InstallTests(unittest.TestCase):
    def test_the_installed_head_equals_the_standardised_fit(self):
        features, _, weight, bias, mean, deviation = fitted()
        module = SimpleNamespace(occupancy=torch.nn.Linear(features.shape[1], 1).double())
        install(module, weight, bias, mean, deviation)
        with torch.no_grad():
            installed = module.occupancy(torch.tensor(features, dtype=torch.float64)).squeeze(-1).numpy()
        offline = ((features-mean)/deviation) @ weight+bias
        self.assertLess(float(np.max(np.abs(installed-offline))), 1e-9)

    def test_installing_the_standardised_weights_unchanged_is_a_different_head(self):
        features, _, weight, bias, mean, deviation = fitted()
        module = SimpleNamespace(occupancy=torch.nn.Linear(features.shape[1], 1).double())
        install(module, weight, bias)
        with torch.no_grad():
            wrong = module.occupancy(torch.tensor(features, dtype=torch.float64)).squeeze(-1).numpy()
        offline = ((features-mean)/deviation) @ weight+bias
        self.assertGreater(float(np.max(np.abs(wrong-offline))), 1.0)
        self.assertGreater(float(np.mean((wrong > 0) != (offline > 0))), 0.01)

    def test_a_raw_fit_still_installs_without_a_scaling(self):
        rng = np.random.default_rng(3)
        features = rng.normal(size=(200, 4))
        labels = (features @ np.array([1.0, -1.0, 0.5, 0.0]) > 0).astype(np.float64)
        weight, bias, _ = fit_logistic(features, labels)
        module = SimpleNamespace(occupancy=torch.nn.Linear(4, 1).double())
        install(module, weight, bias)
        with torch.no_grad():
            installed = module.occupancy(torch.tensor(features, dtype=torch.float64)).squeeze(-1).numpy()
        self.assertLess(float(np.max(np.abs(installed-(features @ weight+bias)))), 1e-9)

    def test_the_cards_no_longer_install_standardised_weights_unscaled(self):
        source = (ROOT / "scripts" / "exp139_surface_distillation.py").read_text(encoding="utf-8")
        self.assertIn("install(model, weight, bias, mean, deviation)", source)
        source = (ROOT / "scripts" / "exp140_fit_ladder.py").read_text(encoding="utf-8")
        self.assertIn("install(model, weights[0], weights[1], weights[2], weights[3])", source)


if __name__ == "__main__":
    unittest.main()
