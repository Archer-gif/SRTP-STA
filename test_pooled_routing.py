"""Checks that pooled routing changes cost while preserving exact final attention."""

from dataclasses import replace
import unittest

import torch

from saswa import SASWAConfig, StageConfig, _window_tile_ids, fixed_tile_attention, saswa_attention
from saswa_progressive import ProgressiveConfig, ProgressiveStage, progressive_attention
from wan13b_progressive import make_progressive_wan13b_config


class PooledRoutingTest(unittest.TestCase):
    def test_wan_progressive_default_is_10_8_7_25_steps(self) -> None:
        config = make_progressive_wan13b_config()
        stages = [config.stage_for_step(step, 50)[0] for step in range(50)]
        self.assertEqual([stages.count(index) for index in range(4)], [10, 8, 7, 25])

    def test_default_expands_every_eligible_tile(self) -> None:
        torch.manual_seed(13)
        q, k, v = (torch.randn(1, 1, 4, 6, 6, 8) for _ in range(3))
        features = torch.randn(1, 4, 6, 6, 16)
        stage = StageConfig((1, 1, 1), (2, 1, 1), (1, 2, 1), (1, 1, 2),
                            detail_lambda=1.0)
        self.assertEqual(stage.expand_fraction, 1.0)
        output, info = saswa_attention(q, k, v, features,
                                       SASWAConfig((1, 2, 2), (stage,)), 0, 1)
        self.assertEqual(int((info["chosen"] != 0).sum()), 35)
        self.assertTrue(torch.equal(info["detail_weight"],
                                    torch.ones_like(info["detail_weight"])))
        changed, _ = saswa_attention(q, k, v, 10 * features,
                                     SASWAConfig((1, 2, 2), (stage,)), 0, 1)
        self.assertTrue(torch.equal(output, changed))

    def test_border_window_is_clipped_without_translation(self) -> None:
        self.assertEqual(_window_tile_ids((0, 0, 0), (3, 1, 1), (3, 1, 1)), [0, 1])
        self.assertEqual(_window_tile_ids((1, 0, 0), (3, 1, 1), (3, 1, 1)), [0, 1, 2])
        self.assertEqual(_window_tile_ids((2, 0, 0), (3, 1, 1), (3, 1, 1)), [1, 2])
        q = torch.ones(1, 1, 3, 1, 1, 2)
        _, pairs = fixed_tile_attention(q, q, q, (1, 1, 1), (3, 1, 1))
        self.assertEqual(pairs, 7)

    def test_multi_token_tile_cost_and_final_attention(self) -> None:
        torch.manual_seed(11)
        q, k, v = (torch.randn(1, 2, 4, 6, 6, 8) for _ in range(3))
        features = torch.randn(1, 4, 6, 6, 16)
        tile = (1, 2, 2)  # Four token positions per tile.
        stage = StageConfig((1, 1, 1), (2, 1, 1), (1, 2, 1), (1, 1, 2), 0.0)
        pooled = SASWAConfig(tile, (stage,), routing_mode="pooled")
        exact = replace(pooled, routing_mode="exact")
        out_pooled, info_pooled = saswa_attention(q, k, v, features, pooled, 0, 1)
        out_exact, info_exact = saswa_attention(q, k, v, features, exact, 0, 1)
        # Exact routing does four query by four key comparisons per tile pair.
        self.assertEqual(info_exact["candidate_qk_pairs"],
                         16 * info_pooled["candidate_qk_pairs"])
        self.assertEqual(info_exact["final_qk_pairs"], info_pooled["final_qk_pairs"])
        self.assertTrue(torch.allclose(out_pooled, out_exact, atol=1e-6))

    def test_progressive_adaptive_stage_uses_pooled_routing(self) -> None:
        torch.manual_seed(12)
        q, k, v = (torch.randn(1, 1, 4, 6, 6, 8) for _ in range(3))
        features = torch.randn(1, 4, 6, 6, 16)
        stage = StageConfig((1, 1, 1), (2, 1, 1), (1, 2, 1), (1, 1, 2), 0.25)
        config = ProgressiveConfig((1, 2, 2), (
            ProgressiveStage(0.5, "full"), ProgressiveStage(1.0, "adaptive", adaptive=stage)
        ))
        _, info = progressive_attention(q, k, v, features, config, 1, 2)
        self.assertEqual(info["routing_mode"], "pooled")
        self.assertEqual(info["stage"], 1)
        self.assertGreater(info["final_qk_pairs"], 0)


if __name__ == "__main__":
    unittest.main()
