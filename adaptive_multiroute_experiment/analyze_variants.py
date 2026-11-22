"""Compare sparse variants on one prompt against Full and the all-full bridge."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, "/root/wan_srtp/correspondence_sta_experiment/code")
from analyze_benchmark import quality, read_frames

BASE = Path("/root/wan_srtp/adaptive_multiroute_experiment")
VARIANTS = [
    ("allfull", BASE / "benchmark_control/allfull/sports_car/allfull.mp4"),
    ("nocap", BASE / "benchmark_final/sports_car/final.mp4"),
    ("cap8", BASE / "benchmark_cap/cap8/sports_car/cap.mp4"),
    ("cap6", BASE / "benchmark_cap/cap6/sports_car/cap.mp4"),
    ("cap4", BASE / "benchmark_cap/cap4/sports_car/cap.mp4"),
    ("mse002", BASE / "benchmark_cap/mse002/sports_car/cap.mp4"),
    ("dynfix", BASE / "benchmark_cap/dynfix/sports_car/cap.mp4"),
    ("late002", BASE / "benchmark_cap/late002/sports_car/cap.mp4"),
    ("th003", BASE / "benchmark_cap/th003/sports_car/cap.mp4"),
    ("th004", BASE / "benchmark_cap/th004/sports_car/cap.mp4"),
]


def frame(video: Path, index: int = 40) -> np.ndarray:
    capture = cv2.VideoCapture(str(video))
    frames = []
    while True:
        ok, value = capture.read()
        if not ok:
            break
        frames.append(value)
    capture.release()
    return frames[index]


def main() -> None:
    full = read_frames(BASE / "benchmark_multi_prompt/sports_car/full.mp4")
    print(f"{'variant':>9}{'RMSE':>8}{'PSNR':>8}{'SSIM':>9}{'tSSIM':>8}"
          f"{'seamL2R':>9}{'denoise':>9}")
    rows = []
    for label, video in VARIANTS:
        if not video.exists():
            print(f"{label:>9}  missing")
            continue
        frames = read_frames(video)
        metrics = quality(frames, full)
        attention = video.with_name(video.stem + ".attention.json")
        denoise = (json.loads(attention.read_text())["denoise_seconds"]
                   if attention.exists() else float("nan"))
        first = frame(video).astype(np.float32)
        # vertical seam energy: mean |dx| in the last 8 latent columns vs interior
        edge = np.abs(np.diff(first[:, -96:], axis=1)).mean()
        interior = np.abs(np.diff(first[:, 200:600], axis=1)).mean()
        print(f"{label:>9}{metrics['rmse_8bit']:8.2f}{metrics['psnr_db']:8.2f}"
              f"{metrics['ssim_to_full']:9.5f}{metrics['temporal_ssim']:8.4f}"
              f"{edge / interior:9.2f}{denoise:9.1f}")
        rows.append((label, frame(video)))
    if rows:
        cv2.imwrite("/tmp/variants.png", np.vstack([row[1] for row in rows]))
        print("stacked frames -> /tmp/variants.png (order: " +
              ", ".join(row[0] for row in rows) + ")")


if __name__ == "__main__":
    main()
