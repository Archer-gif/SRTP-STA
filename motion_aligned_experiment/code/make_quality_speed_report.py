"""Create paired quality metrics and a compact speed/quality chart."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import cv2
import matplotlib.pyplot as plt
import numpy as np
from skimage.metrics import structural_similarity


def frames(path: Path) -> list[np.ndarray]:
    capture = cv2.VideoCapture(str(path))
    result = []
    while True:
        ok, frame = capture.read()
        if not ok:
            break
        result.append(frame)
    capture.release()
    if len(result) != 81:
        raise RuntimeError(f"expected 81 frames in {path}, found {len(result)}")
    return result


def mean_ssim(a: list[np.ndarray], b: list[np.ndarray]) -> float:
    return float(np.mean([
        structural_similarity(x, y, data_range=255, channel_axis=2)
        for x, y in zip(a, b)
    ]))


def temporal_ssim(video: list[np.ndarray]) -> float:
    return mean_ssim(video[:-1], video[1:])


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--full", type=Path, required=True)
    parser.add_argument("--progressive", type=Path, required=True)
    parser.add_argument("--motion", type=Path, required=True)
    parser.add_argument("--out-dir", type=Path, required=True)
    args = parser.parse_args()
    full, progressive, motion = map(frames, (args.full, args.progressive, args.motion))

    def pixel_metrics(candidate: list[np.ndarray]) -> dict:
        mse = np.mean([
            np.mean((image.astype(np.float32) - teacher.astype(np.float32)) ** 2)
            for image, teacher in zip(candidate, full)
        ])
        return {
            "rmse_8bit": float(np.sqrt(mse)),
            "psnr_db": float(10 * np.log10(255.0 ** 2 / mse)),
            "ssim_to_full": mean_ssim(candidate, full),
            "temporal_ssim": temporal_ssim(candidate),
        }

    metrics = {
        "progressive": pixel_metrics(progressive),
        "motion_plus_spatial": pixel_metrics(motion),
        "motion_vs_progressive_ssim": mean_ssim(motion, progressive),
        "denoise_seconds": {"progressive": 127.0, "motion_plus_spatial": 124.0},
        "late_hot_seconds_per_step": {"progressive": 1.93, "motion_plus_spatial": 1.96},
        "qk_percent_of_full": {"progressive": 22.6318, "motion_plus_spatial": 22.6327},
    }
    args.out_dir.mkdir(parents=True, exist_ok=True)
    (args.out_dir / "quality_speed_metrics.json").write_text(
        json.dumps(metrics, indent=2) + "\n", encoding="utf-8")

    labels = ["Progressive", "Motion + spatial"]
    colors = ["#6b7280", "#0f766e"]
    panels = [
        ("PSNR to full (dB)", [metrics["progressive"]["psnr_db"],
                               metrics["motion_plus_spatial"]["psnr_db"]]),
        ("SSIM to full", [metrics["progressive"]["ssim_to_full"],
                          metrics["motion_plus_spatial"]["ssim_to_full"]]),
        ("Denoising time (s)", [127.0, 124.0]),
        ("Late hot step (s)", [1.93, 1.96]),
    ]
    fig, axes = plt.subplots(2, 2, figsize=(10, 7), constrained_layout=True)
    for axis, (title, values) in zip(axes.flat, panels):
        bars = axis.bar(labels, values, color=colors, width=0.58)
        axis.set_title(title)
        axis.grid(axis="y", alpha=0.25)
        axis.tick_params(axis="x", rotation=8)
        span = max(values) - min(values)
        low = min(values) - max(span * 1.5, max(values) * 0.005)
        high = max(values) + max(span * 1.5, max(values) * 0.005)
        axis.set_ylim(max(0, low), high)
        for bar, value in zip(bars, values):
            axis.text(bar.get_x() + bar.get_width() / 2, value,
                      f"{value:.4g}", ha="center", va="bottom", fontsize=10)
    fig.suptitle("Motion-aligned expansion: one paired Wan2.1-1.3B sample")
    fig.savefig(args.out_dir / "quality_speed_report.png", dpi=180)


if __name__ == "__main__":
    main()
