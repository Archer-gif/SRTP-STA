"""Compare whole-layer block-sparse attention with the tile reference."""

import unittest

import torch

from saswa import SASWAConfig, StageConfig, fixed_tile_attention, saswa_attention
from saswa_flex import fixed_flex_attention, saswa_flex_attention


class FlexAttentionTest(unittest.TestCase):
    def test_fixed_clipped_windows_and_padding(self):
        torch.manual_seed(29)
        q = torch.randn(1, 2, 6, 10, 8, 8)
        k, v = torch.randn_like(q), torch.randn_like(q)
        for window in ((1, 1, 1), (2, 2, 2)):
            with self.subTest(window=window):
                expected, expected_pairs = fixed_tile_attention(
                    q, k, v, (3, 5, 4), window)
                actual, actual_pairs = fixed_flex_attention(
                    q, k, v, (3, 5, 4), window)
                self.assertEqual(actual_pairs, expected_pairs)
                torch.testing.assert_close(actual, expected, rtol=1e-5, atol=1e-5)

    def test_adaptive_keeps_selected_window_and_output(self):
        torch.manual_seed(31)
        q = torch.randn(1, 2, 6, 10, 8, 8)
        k, v = torch.randn_like(q), torch.randn_like(q)
        features = torch.randn(1, 6, 10, 8, 16)
        config = SASWAConfig((3, 5, 4), (
            StageConfig((1, 1, 1), (2, 1, 1), (1, 2, 1), (1, 1, 2)),
        ), routing_mode="pooled")
        expected, reference = saswa_attention(q, k, v, features, config, 0, 1)
        actual, flex = saswa_flex_attention(q, k, v, features, config, 0, 1)
        self.assertTrue(torch.equal(reference["chosen"], flex["chosen"]))
        self.assertEqual(reference["candidate_qk_pairs"], flex["candidate_qk_pairs"])
        self.assertEqual(reference["final_qk_pairs"], flex["final_qk_pairs"])
        torch.testing.assert_close(actual, expected, rtol=1e-5, atol=1e-5)


if __name__ == "__main__":
    unittest.main()
