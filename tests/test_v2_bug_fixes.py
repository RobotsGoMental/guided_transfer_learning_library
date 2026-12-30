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


class TestFreezing(unittest.TestCase):
    def test_exactly_top_one_percent(self):
        w = torch.randperm(1000).float()
        out = gtl.adjust_guidance_matrix({"w": w}, "raw", "freezing")["w"]
        self.assertEqual(out.sum().item(), 10)
        self.assertTrue(torch.equal(out.bool(), w >= 990))

    def test_mostly_zero_matrix_is_not_all_ones(self):
        w = torch.zeros(10000)
        w[:50] = torch.rand(50) + 0.1          # 0.5% non-zero
        out = gtl.adjust_guidance_matrix({"w": w}, "raw", "freezing")["w"]
        self.assertEqual(out.sum().item(), 50)  # only the non-zero values (fewer than 1%)
        self.assertTrue(torch.equal(out.bool(), w > 0))

    def test_constant_layer_becomes_zero(self):
        out = gtl.adjust_guidance_matrix({"w": torch.zeros(100)}, "raw", "freezing")["w"]
        self.assertEqual(out.sum().item(), 0)

    def test_keeps_shape(self):
        out = gtl.adjust_guidance_matrix({"w": torch.rand(20, 30)}, "raw", "freezing")["w"]
        self.assertEqual(tuple(out.shape), (20, 30))
        self.assertEqual(out.sum().item(), 6)


class TestAdjustInPlace(unittest.TestCase):
    def test_default_is_in_place_like_v1(self):
        m = {"w": skewed_matrix()}
        out = gtl.adjust_guidance_matrix(m, "zero_enforced_and_normalized", "icy")
        self.assertIs(out, m)

    def test_inplace_false_leaves_input_untouched(self):
        w = skewed_matrix()
        m = {"w": w.clone()}
        out = gtl.adjust_guidance_matrix(m, "zero_enforced_and_normalized", "icy", inplace=False)
        self.assertTrue(torch.equal(m["w"], w))
        self.assertIsNot(out, m)

    def test_warns_when_adjusted_twice(self):
        m = {"w": skewed_matrix()}
        gtl.adjust_guidance_matrix(m, "zero_enforced_and_normalized", "icy")
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            gtl.adjust_guidance_matrix(m, "zero_enforced_and_normalized", "freezing")
        self.assertTrue(any("already adjusted" in str(w.message) for w in caught))

    def test_no_warning_first_time(self):
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            gtl.adjust_guidance_matrix({"w": skewed_matrix()}, "zero_enforced_and_normalized", "icy")
        self.assertFalse(any("already adjusted" in str(w.message) for w in caught))

    def test_no_file_written_by_default(self):
        old = os.getcwd()
        with tempfile.TemporaryDirectory() as d:
            os.chdir(d)
            try:
                gtl.adjust_guidance_matrix({"w": torch.rand(5)}, "raw", "room")
                self.assertFalse(os.path.exists("guidance_matrix.pt"))
            finally:
                os.chdir(old)


if __name__ == "__main__":
    unittest.main()
