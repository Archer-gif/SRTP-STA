"""Aggregate every configuration that shares the same 3-prompt benchmark."""

from __future__ import annotations

import json
import sys
from pathlib import Path

sys.path.insert(0, "/root/wan_srtp/correspondence_sta_experiment/code")
from analyze_benchmark import quality, read_frames

ROOT = Path("/root/wan_srtp/adaptive_multiroute_experiment")
NAMES = ("sports_car", "station_walk", "ocean_lighthouse")
SOURCES = {
    "sta": (ROOT / "benchmark_multi_prompt", "sta_production.mp4", "sta_production.attention.json"),
    "tcsta": (ROOT / "benchmark_multi_prompt", "tcsta_production.mp4", "tcsta_production.attention.json"),
    "adaptive": (ROOT / "benchmark_multi_prompt", "adaptive_production.mp4", "adaptive_production.attention.json"),
    "fast": (ROOT / "benchmark_multi_prompt", "fast_production.mp4", "fast_production.attention.json"),
    "multiroute": (ROOT / "benchmark_ablation", "multiroute_production.mp4", "multiroute_production.attention.json"),
    "final": (ROOT / "benchmark_final", "final.mp4", "final.attention.json"),
}


def collect(method, directory, video, attention):
    rows = {}
    for name in NAMES:
        folder = directory / name
        if not (folder / video).exists() or not (folder / attention).exists():
            return None
        metrics = quality(read_frames(folder / video), read_frames(folder / "full.mp4"))
        wall_file = folder / video.replace(".mp4", ".wall_seconds.txt")
        rows[name] = {
            **metrics,
            "denoise": json.loads((folder / attention).read_text())["denoise_seconds"],
            "wall": float(wall_file.read_text()) if wall_file.exists() else float("nan"),
        }
    return rows


def main() -> None:
    data = {}
    for method, args in SOURCES.items():
        result = collect(method, *args)
        if result:
            data[method] = result

    keys = ("rmse_8bit", "psnr_db", "ssim_to_full", "temporal_ssim", "denoise", "wall")
    header = "".join(f"{label:>10}" for label in ("method",) + keys)
    print(header)
    summary = {}
    for method, rows in data.items():
        means = {key: sum(row[key] for row in rows.values()) / len(rows) for key in keys}
        summary[method] = means
        print("".join(f"{label:>10}" for label in (method,)) +
              f"{means['rmse_8bit']:10.3f}{means['psnr_db']:10.3f}"
              f"{means['ssim_to_full']:10.5f}{means['temporal_ssim']:10.5f}"
              f"{means['denoise']:10.2f}{means['wall']:10.2f}")

    out = ROOT / "benchmark_final" / "analysis_all.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps({"summary": summary,
                               "per_prompt": {m: {n: {k: r[k] for k in keys}
                                                  for n, r in rows.items()}
                                              for m, rows in data.items()}},
                              indent=2) + "\n", encoding="utf-8")
    print(f"\nwrote {out}")


if __name__ == "__main__":
    main()
