"""Seed-level comparison of the two candidate configurations.

Each generation is compared against the Full sample of the *same* seed; mixing
seeds makes the pixel metrics meaningless (different samples), which is the
first thing this script guards against.

scipy is not installed, so the paired t two-sided p-value uses a hand-rolled
Student-t survival function on top of the regularized incomplete beta.
"""

from __future__ import annotations

import json
import math
import statistics
import sys
from pathlib import Path

sys.path.insert(0, "/root/wan_srtp/correspondence_sta_experiment/code")
from analyze_benchmark import quality, read_frames

BASE = Path("/root/wan_srtp/adaptive_multiroute_experiment")
PROMPTS = ("sports_car", "station_walk", "ocean_lighthouse")

# seed -> tag -> (folder template, video name, attention name)
RUNS = {
    "1234": {
        "anchors": ("benchmark_cap/mse002/{prompt}", "cap_clean.mp4", "cap_clean.attention.json"),
        "noanchor": ("benchmark_cap/dynonly/{prompt}", "cap.mp4", "cap.attention.json"),
    },
    "5678": {
        "anchors": ("benchmark_seeds/anchors/{prompt}", "seed.mp4", "seed.attention.json"),
        "noanchor": ("benchmark_seeds/noanchor/{prompt}", "seed.mp4", "seed.attention.json"),
    },
}

FULL = {
    "1234": "benchmark_multi_prompt/{prompt}/full.mp4",
    "5678": "benchmark_seeds/full_5678/{prompt}/full.mp4",
}


def beta_continued_fraction(a: float, b: float, x: float) -> float:
    tiny = 1e-30
    qab, qap, qam = a + b, a + 1.0, a - 1.0
    c, d = 1.0, 1.0 - qab * x / qap
    d = 1.0 / (d if abs(d) > tiny else tiny)
    h = d
    for iteration in range(1, 201):
        m2 = 2 * iteration
        aa = iteration * (b - iteration) * x / ((qam + m2) * (a + m2))
        d = 1.0 + aa * d
        d = 1.0 / (d if abs(d) > tiny else tiny)
        c = 1.0 + aa / c
        c = c if abs(c) > tiny else tiny
        h *= d * c
        aa = -(a + iteration) * (qab + iteration) * x / ((a + m2) * (qap + m2))
        d = 1.0 + aa * d
        d = 1.0 / (d if abs(d) > tiny else tiny)
        c = 1.0 + aa / c
        c = c if abs(c) > tiny else tiny
        delta = d * c
        h *= delta
        if abs(delta - 1.0) < 3e-12:
            break
    return h


def incomplete_beta(a: float, b: float, x: float) -> float:
    if x <= 0.0:
        return 0.0
    if x >= 1.0:
        return 1.0
    front = math.exp(math.lgamma(a + b) - math.lgamma(a) - math.lgamma(b)
                     + a * math.log(x) + b * math.log1p(-x))
    if x < (a + 1.0) / (a + b + 2.0):
        return front * beta_continued_fraction(a, b, x) / a
    return 1.0 - front * beta_continued_fraction(b, a, 1.0 - x) / b


def two_sided_p(t: float, df: int) -> float:
    return incomplete_beta(df / 2.0, 0.5, df / (df + t * t))


def collect(seed: str, tag: str) -> dict:
    rows = {}
    template, video, attention = RUNS[seed][tag]
    full_template = FULL[seed]
    for prompt in PROMPTS:
        directory = BASE / template.format(prompt=prompt)
        path = directory / video
        if not path.exists():
            continue
        full = read_frames(BASE / full_template.format(prompt=prompt))
        rows[prompt] = {
            **quality(read_frames(path), full),
            "denoise": json.loads((directory / attention).read_text())["denoise_seconds"],
        }
    return rows


def main() -> None:
    report = {seed: {tag: collect(seed, tag) for tag in ("anchors", "noanchor")}
              for seed in RUNS}

    print(f"{'seed':>6} {'prompt':>17} {'SSIM anchors':>13} {'SSIM noanchor':>14} "
          f"{'dSSIM':>8} {'dPSNR':>7}")
    deltas = []
    for seed, data in report.items():
        for prompt in PROMPTS:
            left = data["anchors"].get(prompt)
            right = data["noanchor"].get(prompt)
            if not left or not right:
                continue
            delta = right["ssim_to_full"] - left["ssim_to_full"]
            deltas.append(delta)
            print(f"{seed:>6} {prompt:>17} {left['ssim_to_full']:13.4f} "
                  f"{right['ssim_to_full']:14.4f} {delta:+8.4f} "
                  f"{right['psnr_db'] - left['psnr_db']:+7.3f}")

    if len(deltas) >= 2:
        mean = statistics.mean(deltas)
        sd = statistics.stdev(deltas)
        standard_error = sd / math.sqrt(len(deltas))
        t_stat = mean / standard_error if standard_error else float("inf")
        p_value = two_sided_p(t_stat, len(deltas) - 1)
        print(f"\npaired dSSIM (noanchor - anchors), n={len(deltas)}: "
              f"mean {mean:+.4f}, sd {sd:.4f}, t {t_stat:+.2f}, p {p_value:.3f}")

    summary = {}
    for tag in ("anchors", "noanchor"):
        values = [row["ssim_to_full"] for seed in report for row in report[seed][tag].values()]
        if not values:
            continue
        summary[tag] = {
            "ssim_mean": statistics.mean(values),
            "ssim_sd": statistics.stdev(values) if len(values) > 1 else 0.0,
            "ssim_min": min(values),
            "ssim_max": max(values),
            "n": len(values),
        }
        print(f"{tag:>9}: SSIM {summary[tag]['ssim_mean']:.4f} ± "
              f"{summary[tag]['ssim_sd']:.4f} (min {min(values):.4f}, "
              f"max {max(values):.4f}, n={len(values)})")

    target = BASE / "benchmark_seeds" / "seed_report.json"
    target.write_text(json.dumps({"per_seed": report, "summary": summary,
                                  "paired_deltas": deltas}, indent=2) + "\n",
                      encoding="utf-8")
    print(f"wrote {target}")


if __name__ == "__main__":
    main()
