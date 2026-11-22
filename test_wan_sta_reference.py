import json
import tempfile
import unittest
from pathlib import Path

import torch
from torch.nn.functional import scaled_dot_product_attention

from wan_sta_reference import load_sta_strategy, sta_wan13b_flat_attention
from wan_sta_flex import sta_wan13b_flex_attention


class STAReferenceTest(unittest.TestCase):
    def test_flex_batches_mixed_searched_heads_for_whole_layer(self):
        torch.manual_seed(5)
        grid = (6, 10, 8)
        length = 6 * 10 * 8
        q, k, v = [torch.randn(1, length, 12, 128) for _ in range(3)]
        masks = ["full", [1, 1, 1], [2, 2, 2], [1, 1, 1]] * 3
        strategy = {"model": "Wan2.1-T2V-1.3B", "total_steps": 1,
                    "tile_size": [3, 5, 4], "calibrated": True,
                    "masks": [[masks] + [["full"] * 12 for _ in range(29)]]}
        expected, reference = sta_wan13b_flat_attention(
            q, k, v, step=0, layer=0, strategy=strategy, token_grid=grid)
        actual, flex = sta_wan13b_flex_attention(
            q, k, v, step=0, layer=0, strategy=strategy, token_grid=grid)
        self.assertEqual(reference["final_qk_pairs"], flex["final_qk_pairs"])
        self.assertEqual(flex["attention_kernel_calls"], 2)
        self.assertEqual(flex["full_heads"], 3)
        self.assertEqual(flex["local_heads"], 9)
        torch.testing.assert_close(actual, expected, rtol=1e-5, atol=1e-5)

    def test_full_and_local_mask_dispatch(self):
        torch.manual_seed(3)
        grid = (3, 5, 4)
        q, k, v = [torch.randn(1, 60, 12, 128) for _ in range(3)]
        strategy = {"model": "Wan2.1-T2V-1.3B", "total_steps": 1,
                    "tile_size": [3, 5, 4], "calibrated": True,
                    "masks": [[["full"] * 12 for _ in range(30)] for _ in range(1)]}
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "masks.json"
            path.write_text(json.dumps(strategy))
            loaded = load_sta_strategy(path, steps=1)
        output, diagnostics = sta_wan13b_flat_attention(
            q, k, v, step=0, layer=0, strategy=loaded, token_grid=grid)
        expected = scaled_dot_product_attention(
            q.permute(0, 2, 1, 3), k.permute(0, 2, 1, 3),
            v.permute(0, 2, 1, 3)).permute(0, 2, 1, 3)
        self.assertTrue(torch.allclose(output, expected, atol=1e-5, rtol=1e-5))
        self.assertEqual(diagnostics["final_qk_pairs"], 12 * 60 * 60)
        loaded["masks"][0][0][0] = [1, 1, 1]
        local, diagnostics = sta_wan13b_flat_attention(
            q, k, v, step=0, layer=0, strategy=loaded, token_grid=grid)
        self.assertEqual(local.shape, q.shape)
        self.assertEqual(diagnostics["final_qk_pairs"], 12 * 60 * 60)


if __name__ == "__main__":
    unittest.main()
