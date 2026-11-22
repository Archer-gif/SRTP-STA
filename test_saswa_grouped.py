"""Grouped SDPA must preserve the SASWA reference routing and attention."""

import unittest

import torch

from saswa import SASWAConfig, StageConfig, saswa_attention
from saswa_grouped import saswa_grouped_attention
from saswa_progressive import ProgressiveConfig, ProgressiveStage, progressive_attention


class GroupedAttentionTest(unittest.TestCase):
    def test_progressive_adaptive_stage_uses_same_selected_windows(self):
        torch.manual_seed(9)
        q = torch.randn(1, 2, 2, 4, 4, 8)
        k, v = torch.randn_like(q), torch.randn_like(q)
        features = torch.randn(1, 2, 4, 4, 16)
        adaptive = StageConfig((1, 1, 1), (2, 1, 1), (1, 2, 1), (1, 1, 2))
        schedule = ProgressiveConfig((1, 2, 2), (
            ProgressiveStage(0.5, "full"),
            ProgressiveStage(1.0, "adaptive", adaptive=adaptive)))
        expected, ref = progressive_attention(q, k, v, features, schedule, 1, 2)
        actual, grouped = progressive_attention(
            q, k, v, features, schedule, 1, 2,
            adaptive_attention=saswa_grouped_attention)
        self.assertEqual(ref["stage"], grouped["stage"])
        self.assertTrue(torch.equal(ref["chosen"], grouped["chosen"]))
        torch.testing.assert_close(actual, expected, rtol=1e-5, atol=1e-5)

    def test_matches_reference_at_clipped_edges_and_all_stages(self):
        torch.manual_seed(21)
        q = torch.randn(2, 2, 4, 4, 4, 8)
        k = torch.randn_like(q)
        v = torch.randn_like(q)
        features = torch.randn(2, 4, 4, 4, 16)
        config = SASWAConfig(
            (1, 2, 2), (
                StageConfig((1, 1, 1), (2, 1, 1), (1, 2, 1), (1, 1, 2)),
                StageConfig((2, 1, 1), (4, 1, 1), (2, 2, 1), (2, 1, 2)),
            ), routing_mode="pooled")
        for step in (0, 1):
            with self.subTest(step=step):
                expected, ref = saswa_attention(q, k, v, features, config, step, 2)
                actual, grouped = saswa_grouped_attention(
                    q, k, v, features, config, step, 2, groups_per_call=3)
                self.assertTrue(torch.equal(ref["chosen"], grouped["chosen"]))
                self.assertEqual(ref["candidate_qk_pairs"], grouped["candidate_qk_pairs"])
                self.assertEqual(ref["final_qk_pairs"], grouped["final_qk_pairs"])
                torch.testing.assert_close(actual, expected, rtol=1e-5, atol=1e-5)


if __name__ == "__main__":
    unittest.main()
