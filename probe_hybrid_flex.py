"""A800 full-geometry compilation and finiteness probe for hybrid attention."""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import torch

from wan_hybrid_flex import hybrid_wan13b_flex_attention


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--strategy", type=Path, required=True)
    parser.add_argument("--step", type=int, default=12)
    args = parser.parse_args()
    if not torch.cuda.is_available():
        parser.error("CUDA is required")
    strategy = json.loads(args.strategy.read_text(encoding="utf-8"))
    torch.manual_seed(47)
    shape = (1, 32760, 12, 128)
    q, k, v = [torch.randn(shape, device="cuda", dtype=torch.bfloat16)
               for _ in range(3)]
    rows = []
    for layer in range(30):
        torch.cuda.synchronize()
        started = time.perf_counter()
        output, info = hybrid_wan13b_flex_attention(
            q, k, v, step=args.step, layer=layer, strategy=strategy,
            token_grid=(21, 30, 52))
        torch.cuda.synchronize()
        if not torch.isfinite(output).all():
            raise ValueError(f"layer {layer} produced NaN/Inf")
        rows.append({
            "layer": layer, "seconds": time.perf_counter() - started,
            "full_heads": info["full_heads"],
            "fixed_heads": info["fixed_heads"],
            "dynamic_heads": info["dynamic_heads"],
            "qk_ratio": info["final_qk_pairs"] / (12 * 32760**2),
        })
        del output
    print(json.dumps({"device": torch.cuda.get_device_name(),
                      "step": args.step, "layers": rows,
                      "peak_memory_gib": torch.cuda.max_memory_allocated() / 2**30},
                     indent=2))


if __name__ == "__main__":
    main()
