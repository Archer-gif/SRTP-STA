"""Small deterministic mechanics check for original and progressive schedules.

Run: python compare_schedules.py [--device cpu|cuda]
This does not load Wan weights or evaluate generated video quality.
"""

from __future__ import annotations

import argparse

import torch
from torch.nn.functional import scaled_dot_product_attention

from saswa import SASWAConfig, StageConfig, saswa_attention
from saswa_progressive import ProgressiveConfig, ProgressiveStage, progressive_attention
from wan13b_progressive import compare_wan13b_schedule_costs


def rel_mse(a: torch.Tensor, b: torch.Tensor) -> float:
    return float((a.float() - b.float()).square().mean() / b.float().square().mean())


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    args = parser.parse_args()
    if args.device == "cuda" and not torch.cuda.is_available():
        parser.error("CUDA is unavailable")
    device = torch.device(args.device)
    torch.manual_seed(7)
    q, k, v = (torch.randn(1, 2, 4, 8, 8, 16, device=device) for _ in range(3))
    features = torch.randn(1, 4, 8, 8, 32, device=device)
    tile = (1, 2, 2)
    old = SASWAConfig(tile, (
        StageConfig((2, 2, 2), (4, 2, 2), (2, 4, 2), (2, 2, 4), 1.0),
        StageConfig((1, 2, 2), (2, 2, 2), (1, 4, 2), (1, 2, 4), 1.0, 0.5),
        StageConfig((1, 1, 1), (2, 1, 1), (1, 2, 1), (1, 1, 2), 1.0, 1.0),
    ))
    new = ProgressiveConfig(tile, (
        ProgressiveStage(0.25, "full"),
        ProgressiveStage(0.5, "fixed", window=(3, 3, 3)),
        ProgressiveStage(0.75, "fixed", window=(2, 2, 2)),
        ProgressiveStage(1.0, "adaptive", adaptive=old.stages[-1]),
    ))
    dense = scaled_dot_product_attention(
        q.reshape(1, 2, 256, 16), k.reshape(1, 2, 256, 16),
        v.reshape(1, 2, 256, 16),
    ).reshape_as(q)
    print("schedule     step stage mode      score_QK final_QK total_QK rel_MSE_to_full")
    results = {}
    for name, config in (("original", old), ("progressive", new)):
        outputs = []
        for step in range(4):
            if name == "original":
                output, info = saswa_attention(q, k, v, features, config, step, 4)
                mode = "adaptive"
            else:
                output, info = progressive_attention(q, k, v, features, config, step, 4)
                mode = info["mode"]
            score = info["candidate_qk_pairs"]
            final = info["final_qk_pairs"]
            print(f"{name:12s} {step:4d} {info['stage']:5d} {mode:9s} "
                  f"{score:8d} {final:8d} {score + final:8d} {rel_mse(output, dense):.6f}")
            outputs.append(output)
        results[name] = outputs
    if not torch.allclose(results["progressive"][0], dense, atol=1e-5, rtol=1e-5):
        raise AssertionError("progressive full stage differs from dense SDPA")
    print("Same-input transition relative MSE (progressive steps 0->1, 1->2, 2->3):")
    print([round(rel_mse(b, a), 6) for a, b in zip(
        results["progressive"], results["progressive"][1:]
    )])
    report = compare_wan13b_schedule_costs()
    print("Wan 1.3B, 50-step analytical QK upper estimates per query/head:")
    print("original:", round(report["original_weighted_keys_upper"]))
    print("progressive:", round(report["progressive_weighted_keys_upper"]))
    print("progressive/original:", round(report["progressive_to_original_qk_upper_ratio"], 3))
    print("This tests attention mechanics only; synthetic tensors cannot measure video quality or kernel latency.")


if __name__ == "__main__":
    main()
