"""Compare exact PyTorch SDPA backends on Wan-sized attention tensors."""

from __future__ import annotations

import argparse
import json
import math
import statistics
import time

import torch
import torch.nn.functional as F
from torch.nn.attention import SDPBackend, sdpa_kernel
from torch.profiler import ProfilerActivity, profile


def make_call(q, k, v, backend):
    def call():
        if backend is None:
            return F.scaled_dot_product_attention(q, k, v)
        with sdpa_kernel(backend):
            return F.scaled_dot_product_attention(q, k, v)
    return call


def first_call_ms(call):
    torch.cuda.synchronize()
    start = time.perf_counter()
    output = call()
    torch.cuda.synchronize()
    elapsed = (time.perf_counter() - start) * 1000
    del output
    return elapsed


def paired_samples(call_a, call_b, samples, warmup):
    first_a, first_b = first_call_ms(call_a), first_call_ms(call_b)
    for index in range(warmup):
        for call in ((call_a, call_b) if index % 2 == 0 else (call_b, call_a)):
            output = call()
            del output
    torch.cuda.synchronize()
    values_a, values_b = [], []
    for index in range(samples):
        start = torch.cuda.Event(enable_timing=True)
        middle = torch.cuda.Event(enable_timing=True)
        end = torch.cuda.Event(enable_timing=True)
        start.record()
        if index % 2 == 0:
            output = call_a()
            del output
            middle.record()
            output = call_b()
            del output
            end.record()
        else:
            output = call_b()
            del output
            middle.record()
            output = call_a()
            del output
            end.record()
        end.synchronize()
        first_ms = start.elapsed_time(middle)
        second_ms = middle.elapsed_time(end)
        if index % 2 == 0:
            values_a.append(first_ms)
            values_b.append(second_ms)
        else:
            values_b.append(first_ms)
            values_a.append(second_ms)

    def p95(values):
        return sorted(values)[math.ceil(0.95 * len(values)) - 1]

    return {
        "a_first_ms": first_a,
        "b_first_ms": first_b,
        "a_median_ms": statistics.median(values_a),
        "b_median_ms": statistics.median(values_b),
        "a_p95_ms": p95(values_a),
        "b_p95_ms": p95(values_b),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--heads", type=int, default=6)
    parser.add_argument("--warmup", type=int, default=4)
    parser.add_argument("--repeats", type=int, default=20)
    args = parser.parse_args()
    if args.heads < 1 or args.warmup < 0 or args.repeats < 1:
        parser.error("heads and repeats must be positive; warmup cannot be negative")
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is unavailable in this Python environment")

    torch.manual_seed(20261109)
    shape = (1, args.heads, 32760, 128)
    q, k, v = [torch.randn(shape, device="cuda", dtype=torch.bfloat16)
               for _ in range(3)]
    candidates = {
        "auto": None,
        "flash": SDPBackend.FLASH_ATTENTION,
        "efficient": SDPBackend.EFFICIENT_ATTENTION,
    }
    calls = {name: make_call(q, k, v, backend)
             for name, backend in candidates.items()}

    outputs = {"auto": calls["auto"]()}
    torch.cuda.synchronize()
    results = []
    for name in ("flash", "efficient"):
        try:
            output = calls[name]()
            torch.cuda.synchronize()
            diff = (outputs["auto"].float() - output.float()).abs()
            result = {
                "backend": name,
                "supported": True,
                "max_abs_error_vs_auto": float(diff.max().item()),
                "mean_abs_error_vs_auto": float(diff.mean().item()),
            }
            del diff, output
            timing = paired_samples(calls["auto"], calls[name],
                                    args.repeats, args.warmup)
            result.update({
                "auto_median_ms": timing["a_median_ms"],
                "backend_median_ms": timing["b_median_ms"],
                "auto_p95_ms": timing["a_p95_ms"],
                "backend_p95_ms": timing["b_p95_ms"],
                "backend_speedup_percent": 100 * (
                    1 - timing["b_median_ms"] / timing["a_median_ms"]),
            })
        except Exception as exc:  # unsupported backend/device combinations
            result = {"backend": name, "supported": False,
                      "error": f"{type(exc).__name__}: {str(exc)[:240]}"}
        print(json.dumps(result), flush=True)
        results.append(result)

    try:
        with profile(activities=[ProfilerActivity.CPU, ProfilerActivity.CUDA]) as prof:
            output = calls["auto"]()
            torch.cuda.synchronize()
        del output
        operators = []
        for event in prof.key_averages():
            device_us = getattr(event, "device_time_total",
                                getattr(event, "cuda_time_total", 0.0))
            if device_us > 0:
                operators.append({"operator": event.key,
                                  "gpu_ms": float(device_us) / 1000})
        operators.sort(key=lambda item: item["gpu_ms"], reverse=True)
    except Exception as exc:
        operators = [{"error": f"{type(exc).__name__}: {exc}"}]

    print(json.dumps({
        "gpu": torch.cuda.get_device_name(0),
        "torch": torch.__version__,
        "shape": shape,
        "operators": operators[:12],
        "comparisons": results,
    }, indent=2), flush=True)


if __name__ == "__main__":
    main()
