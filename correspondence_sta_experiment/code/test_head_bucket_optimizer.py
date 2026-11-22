"""Unit tests for strategy-frequency-aware head-bucket selection."""

from __future__ import annotations

import unittest

from head_bucket_optimizer import (
    head_count_histogram,
    optimize_head_buckets,
    padding_slots,
)


class HeadBucketOptimizerTests(unittest.TestCase):
    def test_histogram_counts_non_full_heads_per_layer(self) -> None:
        strategy = {"masks": [[
            ["full", "full", [1, 2, 2]],
            [[1, 2, 2], [2, 2, 2], [3, 3, 3]],
        ]]}
        self.assertEqual(head_count_histogram(strategy), {1: 1, 3: 1})

    def test_optimizer_matches_frequency_weighted_solution(self) -> None:
        histogram = {0: 10, 1: 10, 2: 1, 3: 10, 4: 1, 5: 10, 6: 1}
        buckets = optimize_head_buckets(histogram, max_buckets=2, fallback_bucket=8)
        self.assertEqual(buckets, (3, 6, 8))
        self.assertLess(padding_slots(histogram, buckets),
                        padding_slots(histogram, (4, 8)))

    def test_fallback_covers_unseen_local_head_counts(self) -> None:
        buckets = optimize_head_buckets({2: 4, 4: 2, 6: 3}, max_buckets=2)
        self.assertEqual(buckets, (2, 6, 12))

    def test_calibrated_strategy_bucket_choice(self) -> None:
        histogram = {1: 99, 2: 186, 3: 109, 4: 123, 5: 149,
                     6: 146, 7: 105, 8: 34, 9: 24}
        self.assertEqual(optimize_head_buckets(histogram), (2, 4, 6, 9, 12))

    def test_empty_local_histogram_returns_fallback(self) -> None:
        self.assertEqual(optimize_head_buckets({0: 20}), (12,))

    def test_rejects_unrepresentable_counts(self) -> None:
        with self.assertRaises(ValueError):
            optimize_head_buckets({13: 1})


if __name__ == "__main__":
    unittest.main()
