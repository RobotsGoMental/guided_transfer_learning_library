"""Regression tests for the bugs fixed in v2."""
import os
import tempfile
import unittest
import warnings

import torch
import guided_transfer_learning as gtl


def skewed_matrix(n=10000, seed=0):
    """Like real scout differences: most values tiny, a few large."""
    g = torch.Generator().manual_seed(seed)
    return torch.rand(n, generator=g).pow(8)


class TestIcy(unittest.TestCase):
    def test_icy_keeps_values_above_the_mean(self):
        w = skewed_matrix()
        out = gtl.adjust_guidance_matrix({"w": w.clone()}, "zero_enforced_and_normalized", "icy")["w"]
        normalized = (w - w.min()) / (w.max() - w.min())
        self.assertTrue(torch.equal(out > 0, normalized > normalized.mean()))
        self.assertAlmostEqual(out.max().item(), 1.0, places=5)
        self.assertEqual(out.min().item(), 0.0)

    def test_icy_midrange_is_the_v1_behaviour(self):
        w = skewed_matrix()
        out = gtl.adjust_guidance_matrix({"w": w.clone()}, "zero_enforced_and_normalized", "icy_midrange")["w"]
        normalized = (w - w.min()) / (w.max() - w.min())
        self.assertTrue(torch.allclose(out, torch.clamp(2 * normalized - 1, min=0)))

    def test_icy_constant_layer_becomes_zero(self):
        out = gtl.adjust_guidance_matrix({"w": torch.full((10,), 3.0)}, "raw", "icy")["w"]
        self.assertTrue(torch.equal(out, torch.zeros(10)))


if __name__ == "__main__":
    unittest.main()
