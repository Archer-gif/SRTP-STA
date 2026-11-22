"""Compare local-head-cap variants against Full on the sports_car prompt."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, "/root/wan_srtp/correspondence_sta_experiment/code")
from analyze_benchmark import quality, read_frames

BASE = Path("/root/wan_srtp/adaptive_multiroute_experiment")
REF = BASE / "benchmark_final" / "sports_car"
CONFIGS = [("nocap", REF / "final.mp4", REF / "final.attention.json")]
for cap in (8, 6, 4):
    folder = BASE / f"benchmark_cap/cap{cap}/sports_car"
    CONFIGS.append((f"cap{cap}", folder / "cap.mp4", folder / "cap.attention.json"))


def main() -> None:
    full = read_frames(REF / "full.mp4")
    header = "".join(f"{label:>9}" for label in
                     ("config", "RMSE", "PSNR", "SSIM", "tSSIM", "denoise"))
    print(header)
    for label, video, attention in CONFIGS:
        if not video.exists() or not attention.exists():
            print(f"{label:>9}  missing")
            continue
        frames = read_frames(video)
        metrics = quality(frames, full)
        denoise = json.loads(attention.read_text())["denoise_seconds"]
        print(f"{label:>9}{metrics['rmse_8bit']:9.2f}{metrics['psnr_db']:9.2f}"
              f"{metrics['ssim_to_full']:9.5f}{metrics['temporal_ssim']:9.4f}"
              f"{denoise:9.1f}")
        difference = np.abs(frames[40].astype(np.float32) -
                            full[40].astype(np.float32)).mean(2)
        samples = [round(float(difference[:, i * 4:(i + 1) * 4].mean()), 1)
                   for i in (0, 10, 20, 30, 40, 46, 48, 49, 50, 51)]
        print(f"{'':>9}  w-token err: {samples}")


if __name__ == "__main__":
    main()
