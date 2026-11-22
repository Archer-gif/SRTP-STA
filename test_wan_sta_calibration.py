import csv
import tempfile
import unittest
from pathlib import Path

import torch
from torch.nn.functional import scaled_dot_product_attention

from wan_sta_calibration import (DEFAULT_CANDIDATES,
                                 sampled_candidate_errors, select_strategy)


class STACalibrationTest(unittest.TestCase):
    def test_sampled_full_tile_matches_teacher(self):
        q, k, v = [torch.randn(1, 60, 12, 128) for _ in range(3)]
        teacher = scaled_dot_product_attention(
            q.permute(0, 2, 1, 3), k.permute(0, 2, 1, 3),
            v.permute(0, 2, 1, 3)).permute(0, 2, 1, 3)
        errors = sampled_candidate_errors(q, k, v, teacher,
                                           token_grid=(3, 5, 4),
                                           candidates=((1, 1, 1),), sample_tiles=1)
        self.assertLess(float(errors[(1, 1, 1)][:, 0].max()), 1e-6)

    def test_strategy_requires_complete_search(self):
        with tempfile.TemporaryDirectory() as directory:
            csv_path = Path(directory) / "search.csv"
            with csv_path.open("w", newline="") as file:
                writer = csv.writer(file)
                writer.writerow(("step", "layer", "head", "window", "sse",
                                 "teacher_energy", "prompt_count"))
                for layer in range(30):
                    for head in range(12):
                        for window in DEFAULT_CANDIDATES:
                            writer.writerow((0, layer, head,
                                             ",".join(map(str, window)),
                                             0.01, 1, 1))
            out = Path(directory) / "strategy.json"
            strategy = select_strategy([csv_path], total_steps=1,
                                       keep_full_steps=0,
                                       max_relative_mse=0.02, out=out)
            self.assertEqual(strategy["masks"][0][0][0], [1, 2, 2])
            self.assertTrue(out.is_file())


if __name__ == "__main__":
    unittest.main()
