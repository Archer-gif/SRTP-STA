"""Analyze paired Full / STA / TC-STA / Adaptive production prompts."""

from __future__ import annotations

import argparse
import csv
import json
import statistics
import sys
from pathlib import Path

experiment_root = Path(__file__).resolve().parents[1] / "correspondence_sta_experiment"
sys.path.insert(0, str(experiment_root / "code" if
                       (experiment_root / "code").is_dir() else experiment_root))
from analyze_benchmark import make_contact_sheet, quality, read_frames

METHODS = ("sta", "tcsta", "adaptive", "fast")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--benchmark-dir", type=Path, required=True)
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--suffix", default="_production")
    args = parser.parse_args()
    args.out_dir.mkdir(parents=True, exist_ok=True)

    names = ("sports_car", "station_walk", "ocean_lighthouse")
    rows = []
    videos = {}
    for name in names:
        directory = args.benchmark_dir / name
        full = read_frames(directory / "full.mp4")
        row = {
            "name": name,
            "prompt": (directory / "prompt.txt").read_text(encoding="utf-8").strip(),
            "full_wall_seconds": float(
                (directory / "full.wall_seconds.txt").read_text()),
        }
        videos[f"{name} - Full"] = full
        for method in METHODS:
            frames = read_frames(directory / f"{method}{args.suffix}.mp4")
            metrics = quality(frames, full)
            attention = json.loads(
                (directory / f"{method}{args.suffix}.attention.json").read_text(
                    encoding="utf-8"))
            row[f"{method}_rmse_8bit"] = metrics["rmse_8bit"]
            row[f"{method}_psnr_db"] = metrics["psnr_db"]
            row[f"{method}_ssim_to_full"] = metrics["ssim_to_full"]
            row[f"{method}_temporal_ssim"] = metrics["temporal_ssim"]
            row[f"{method}_wall_seconds"] = float(
                (directory / f"{method}{args.suffix}.wall_seconds.txt").read_text())
            row[f"{method}_denoise_seconds"] = float(attention["denoise_seconds"])
            row[f"{method}_wall_vs_full_percent"] = 100 * (
                row[f"{method}_wall_seconds"] / row["full_wall_seconds"] - 1)
            videos[f"{name} - {method.upper()}"] = frames

        row["tcsta_ssim_minus_sta"] = row["tcsta_ssim_to_full"] - row["sta_ssim_to_full"]
        row["adaptive_ssim_minus_sta"] = (
            row["adaptive_ssim_to_full"] - row["sta_ssim_to_full"])
        row["adaptive_ssim_minus_tcsta"] = (
            row["adaptive_ssim_to_full"] - row["tcsta_ssim_to_full"])
        row["adaptive_rmse_vs_tcsta_percent"] = 100 * (
            1 - row["adaptive_rmse_8bit"] / row["tcsta_rmse_8bit"])
        row["adaptive_denoise_vs_tcsta_percent"] = 100 * (
            row["adaptive_denoise_seconds"] / row["tcsta_denoise_seconds"] - 1)
        row["fast_denoise_vs_adaptive_percent"] = 100 * (
            row["fast_denoise_seconds"] / row["adaptive_denoise_seconds"] - 1)
        row["fast_ssim_minus_adaptive"] = (
            row["fast_ssim_to_full"] - row["adaptive_ssim_to_full"])
        rows.append(row)

    metric_names = [key for key in rows[0] if key not in ("name", "prompt")]
    aggregate = {
        metric: {
            "mean": statistics.mean(row[metric] for row in rows),
            "min": min(row[metric] for row in rows),
            "max": max(row[metric] for row in rows),
        }
        for metric in metric_names
    }
    (args.out_dir / "multi_prompt_metrics.json").write_text(
        json.dumps({"samples": rows, "aggregate": aggregate}, indent=2) + "\n",
        encoding="utf-8")
    with (args.out_dir / "multi_prompt_metrics.csv").open(
            "w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)
    make_contact_sheet(videos, args.out_dir / "multi_prompt_comparison.png")

    header = (f"{'method':>10} {'RMSE':>8} {'PSNR':>8} {'SSIM':>8} "
              f"{'tSSIM':>8} {'denoise':>9} {'wall':>9}")
    print(header)
    for method in METHODS:
        print(f"{method:>10} "
              f"{aggregate[f'{method}_rmse_8bit']['mean']:8.3f} "
              f"{aggregate[f'{method}_psnr_db']['mean']:8.3f} "
              f"{aggregate[f'{method}_ssim_to_full']['mean']:8.5f} "
              f"{aggregate[f'{method}_temporal_ssim']['mean']:8.5f} "
              f"{aggregate[f'{method}_denoise_seconds']['mean']:9.2f} "
              f"{aggregate[f'{method}_wall_seconds']['mean']:9.2f}")
    print(f"fast vs adaptive: SSIM "
          f"{aggregate['fast_ssim_minus_adaptive']['mean']:+.5f}, "
          f"denoise {aggregate['fast_denoise_vs_adaptive_percent']['mean']:+.2f}%")
    print(f"\nAdaptive vs TC-STA: SSIM {aggregate['adaptive_ssim_minus_tcsta']['mean']:+.5f}, "
          f"RMSE {aggregate['adaptive_rmse_vs_tcsta_percent']['mean']:+.2f}%, "
          f"denoise {aggregate['adaptive_denoise_vs_tcsta_percent']['mean']:+.2f}%")


if __name__ == "__main__":
    main()
