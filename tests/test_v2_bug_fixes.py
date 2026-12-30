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


class TestGuidedUpdate(unittest.TestCase):
    def _train(self, optimizer_name, use_update):
        torch.manual_seed(0)
        model = torch.nn.Linear(3, 1, bias=False)
        with torch.no_grad():
            model.weight.fill_(1.0)
        guidance = {"weight": torch.tensor([[0.0, 0.01, 1.0]])}
        if optimizer_name == "adamw":
            opt = torch.optim.AdamW(model.parameters(), lr=1e-2, weight_decay=0.01)
        else:
            opt = torch.optim.SGD(model.parameters(), lr=1e-2)
        for _ in range(50):
            opt.zero_grad()
            model(torch.ones(1, 3)).sum().backward()
            if use_update:
                before = gtl.snapshot_parameters(model, guidance)
                opt.step()
                gtl.apply_guidance_to_update(model, guidance, before)
            else:
                gtl.apply_guidance(model, guidance)
                opt.step()
        return (1.0 - model.weight.detach()).abs()[0]

    def test_adamw_update_mode_follows_guidance(self):
        moved = self._train("adamw", use_update=True)
        self.assertEqual(moved[0].item(), 0.0)                       # frozen, even with weight decay
        self.assertAlmostEqual((moved[1] / moved[2]).item(), 0.01, places=3)

    def test_adamw_gradient_mode_ignores_guidance_size(self):
        moved = self._train("adamw", use_update=False)
        self.assertGreater(moved[0].item(), 0.0)                     # weight decay moves the "frozen" weight
        self.assertGreater((moved[1] / moved[2]).item(), 0.5)        # 0.01 moves about as much as 1.0

    def test_sgd_both_modes_agree(self):
        self.assertTrue(torch.allclose(self._train("sgd", True), self._train("sgd", False), atol=1e-6))

    def test_apply_guidance_dtype(self):
        model = torch.nn.Linear(2, 1).to(torch.bfloat16)
        model(torch.ones(1, 2, dtype=torch.bfloat16)).sum().backward()
        gtl.apply_guidance(model, {n: torch.ones_like(p, dtype=torch.float32) for n, p in model.named_parameters()})
        self.assertEqual(model.weight.grad.dtype, torch.bfloat16)

    def test_apply_guidance_missing_name(self):
        model = torch.nn.Linear(2, 1)
        model(torch.ones(1, 2)).sum().backward()
        with self.assertRaises(KeyError):
            gtl.apply_guidance(model, {"weight": torch.ones(1, 2)})


class TestScoutsV2(unittest.TestCase):
    def test_base_is_copied_for_cpu_models(self):
        base = torch.nn.Linear(4, 4)
        scouts = gtl.create_scouts(base, should_save_guidance=False)
        with torch.no_grad():
            base.weight += 1.0                       # train the model after creating the scouts
        scouts.add_scout(base)
        g = scouts.create_raw_guidance()
        self.assertTrue(torch.allclose(g["weight"], torch.ones(4, 4)))

    def test_float32_sum_for_bfloat16_models(self):
        base = torch.nn.Linear(4, 4).to(torch.bfloat16)
        scouts = gtl.create_scouts(base, should_save_guidance=False)
        scout = torch.nn.Linear(4, 4).to(torch.bfloat16)
        scout.load_state_dict(base.state_dict())
        with torch.no_grad():
            scout.weight += 0.5
        scouts.add_scout(scout)
        g = scouts.create_raw_guidance()
        self.assertEqual(g["weight"].dtype, torch.float32)
        expected = (scout.weight.float() - base.weight.float()).pow(2)
        self.assertTrue(torch.equal(g["weight"], expected))

    def test_create_raw_guidance_twice_gives_same_result(self):
        base = torch.nn.Linear(3, 3)
        scouts = gtl.create_scouts(base, should_save_guidance=False)
        for _ in range(2):
            s = torch.nn.Linear(3, 3)
            scouts.add_scout(s)
        a = scouts.create_raw_guidance()
        b = scouts.create_raw_guidance()
        self.assertTrue(all(torch.equal(a[k], b[k]) for k in a))

    def test_no_scouts_raises(self):
        scouts = gtl.create_scouts(torch.nn.Linear(2, 2), should_save_guidance=False)
        with self.assertRaises(ValueError):
            scouts.create_raw_guidance()


if __name__ == "__main__":
    unittest.main()
