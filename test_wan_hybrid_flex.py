import unittest

import torch

from saswa import SASWAConfig, StageConfig
from saswa_flex import saswa_flex_attention
from wan_hybrid_flex import hybrid_wan13b_flex_attention
from wan_sta_flex import sta_wan13b_flex_attention


class HybridFlexTest(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(41)
        self.grid = (6, 10, 8)
        self.length = 6 * 10 * 8
        self.q, self.k, self.v = [
            torch.randn(1, self.length, 12, 128) for _ in range(3)]

    def strategy(self, masks):
        return {"model": "Wan2.1-T2V-1.3B", "total_steps": 1,
                "tile_size": [3, 5, 4], "calibrated": True,
                "masks": [[masks] + [["full"] * 12 for _ in range(29)]]}

    def test_static_mix_matches_sta_flex(self):
        masks = ["full", [1, 1, 1], [2, 2, 2], [1, 1, 1]] * 3
        strategy = self.strategy(masks)
        expected, sta = sta_wan13b_flex_attention(
            self.q, self.k, self.v, step=0, layer=0,
            strategy=strategy, token_grid=self.grid)
        actual, hybrid = hybrid_wan13b_flex_attention(
            self.q, self.k, self.v, step=0, layer=0,
            strategy=strategy, token_grid=self.grid, dynamic_settings=())
        self.assertEqual(hybrid["final_qk_pairs"], sta["final_qk_pairs"])
        self.assertEqual(sum(hybrid["head_qk_pairs"]), sta["final_qk_pairs"])
        self.assertEqual(hybrid["full_heads"], 3)
        self.assertEqual(hybrid["fixed_heads"], 9)
        self.assertEqual(hybrid["dynamic_heads"], 0)
        self.assertGreater(hybrid["executed_qk_pairs"], hybrid["final_qk_pairs"])
        self.assertEqual(hybrid["padding_qk_pairs"],
                         hybrid["executed_qk_pairs"] - hybrid["final_qk_pairs"])
        torch.testing.assert_close(actual, expected, rtol=1e-5, atol=1e-5)

    def test_dynamic_small_heads_match_saswa_flex(self):
        stage = StageConfig(
            base=(1, 1, 1), time=(2, 1, 1), height=(1, 2, 1),
            width=(1, 1, 2), expand_fraction=1.0, detail_lambda=0.0)
        strategy = self.strategy([[1, 1, 1]] * 12)
        actual, hybrid = hybrid_wan13b_flex_attention(
            self.q, self.k, self.v, step=0, layer=0,
            strategy=strategy, token_grid=self.grid,
            dynamic_settings=((1, 1, 1),), dynamic_stage=stage)
        qv, kv, vv = [x.permute(0, 2, 1, 3).reshape(1, 12, *self.grid, 128)
                      for x in (self.q, self.k, self.v)]
        features = torch.zeros(1, *self.grid, 1)
        expected, saswa = saswa_flex_attention(
            qv, kv, vv, features,
            SASWAConfig((3, 5, 4), (stage,), routing_mode="pooled"), 0, 1)
        expected = expected.reshape(1, 12, self.length, 128).permute(0, 2, 1, 3)
        self.assertEqual(hybrid["dynamic_heads"], 12)
        self.assertEqual(hybrid["candidate_qk_pairs"], saswa["candidate_qk_pairs"])
        self.assertEqual(hybrid["final_qk_pairs"], saswa["final_qk_pairs"])
        self.assertEqual(hybrid["executed_qk_pairs"], hybrid["final_qk_pairs"])
        self.assertEqual(hybrid["padding_qk_pairs"], 0)
        torch.testing.assert_close(actual, expected, rtol=1e-5, atol=1e-5)


if __name__ == "__main__":
    unittest.main()
