"""Small correctness/cost probe. Run: python local_probe.py --repeats 1"""

from __future__ import annotations

import argparse
from statistics import median
from time import perf_counter

import torch

from saswa import SASWAConfig, StageConfig, fixed_tile_attention, saswa_attention


def timed(fn, repeats: int, device: torch.device):
    samples = []
    result = None
    for _ in range(repeats):
        if device.type == "cuda":
            torch.cuda.synchronize(device)
        start = perf_counter()
        result = fn()
        if device.type == "cuda":
            torch.cuda.synchronize(device)
        samples.append(perf_counter() - start)
    return result, median(samples)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    parser.add_argument("--repeats", type=int, default=1)
    parser.add_argument("--rho", type=float, nargs="+", default=[0.0, 0.25, 0.5, 1.0])
    args = parser.parse_args()
    if args.repeats < 1:
        parser.error("--repeats must be positive")
    if args.device == "cuda" and not torch.cuda.is_available():
        parser.error("CUDA is unavailable in this Python environment")
    device = torch.device(args.device)

    # 4x4x4 is intentionally tiny: it checks the pipeline, not Wan quality.
    torch.manual_seed(0)
    q = torch.randn(1, 2, 4, 4, 4, 16, device=device)
    k = torch.randn_like(q)
    v = torch.randn_like(q)
    features = torch.randn(1, 4, 4, 4, 32, device=device)
    base = (1, 1, 1)
    tile = (1, 1, 1)

    (fixed, fixed_pairs), fixed_seconds = timed(
        lambda: fixed_tile_attention(q, k, v, tile, base), args.repeats, device
    )
    flat_q = q.reshape(1, 2, 64, 16).float()
    flat_k = k.reshape(1, 2, 64, 16).float()
    flat_v = v.reshape(1, 2, 64, 16).float()
    dense_prob = torch.matmul(flat_q, flat_k.transpose(-1, -2)).div(4).softmax(-1)
    dense = torch.matmul(dense_prob, flat_v).reshape_as(q)
    full_pairs = 2 * 64 * 64
    print("mode       rho  seconds  score_QK  final_QK  total_QK  rel_MSE_to_full")
    fixed_error = (fixed.float() - dense).square().mean() / dense.square().mean()
    print(f"fixed      0.00 {fixed_seconds:8.3f} {0:9d} {fixed_pairs:9d} "
          f"{fixed_pairs:9d} {fixed_error.item():.4f}")
    for rho in args.rho:
        cfg = SASWAConfig(tile, (StageConfig(base, (3, 1, 1), (1, 3, 1),
                                             (1, 1, 3), rho, 0.5),))
        (out, info), seconds = timed(
            lambda: saswa_attention(q, k, v, features, cfg, 0, 1),
            args.repeats, device,
        )
        error = (out.float() - dense).square().mean() / dense.square().mean()
        score_pairs = info["candidate_qk_pairs"]
        final_pairs = info["final_qk_pairs"]
        print(f"adaptive  {rho:4.2f} {seconds:8.3f} {score_pairs:9d} "
              f"{final_pairs:9d} {score_pairs + final_pairs:9d} {error.item():.4f}")
    print(f"full attention QK pairs: {full_pairs}")
    print("Synthetic random tensors test mechanics only; use real Wan activations for tuning.")


if __name__ == "__main__":
    main()
