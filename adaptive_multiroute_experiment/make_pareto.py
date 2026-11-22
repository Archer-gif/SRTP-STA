"""Draw the quality/denoise Pareto chart from the sparse-variant sweep with cv2."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import cv2
import numpy as np

BASE = Path("/root/wan_srtp/adaptive_multiroute_experiment")
ENTRIES = [
    ("dense", Path("benchmark_control/allfull/sports_car/allfull_clean.attention.json"), 0.9056, None),
    ("mse_0p02", Path("benchmark_cap/mse002/sports_car/cap_clean.attention.json"), 0.7301, None),
    ("no-fixed-anchor", Path("benchmark_cap/dynonly/sports_car/cap.attention.json"), 0.7319, None),
    ("mse_0p1*", Path("benchmark_final/sports_car/final.attention.json"), 0.6015, "broken"),
]
# the 0p1 run predates the fast path; its denoise is the measured 158.85 s
EXTRA_DENOISE = {"mse_0p1*": 158.85}

WIDTH, HEIGHT = 1000, 640
MARGIN = 90


def main() -> None:
    points = []
    for label, attention, ssim, flag in ENTRIES:
        if label in EXTRA_DENOISE:
            denoise = EXTRA_DENOISE[label]
        else:
            path = BASE / attention
            if not path.exists():
                print(f"skip {label}: missing {path}")
                continue
            denoise = json.loads(path.read_text())["denoise_seconds"]
        points.append((label, denoise, ssim, flag))

    canvas = np.full((HEIGHT, WIDTH, 3), 255, np.uint8)
    x_min, x_max = 150.0, 200.0
    y_min, y_max = 0.55, 0.95

    def to_px(x, y):
        px = MARGIN + int((x - x_min) / (x_max - x_min) * (WIDTH - 2 * MARGIN))
        py = HEIGHT - MARGIN - int((y - y_min) / (y_max - y_min) * (HEIGHT - 2 * MARGIN))
        return px, py

    cv2.rectangle(canvas, (MARGIN, MARGIN), (WIDTH - MARGIN, HEIGHT - MARGIN), (0, 0, 0), 1)
    for value in range(160, 201, 10):
        px, _ = to_px(float(value), y_min)
        cv2.line(canvas, (px, HEIGHT - MARGIN), (px, HEIGHT - MARGIN + 6), (0, 0, 0), 1)
        cv2.putText(canvas, str(value), (px - 14, HEIGHT - MARGIN + 26),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 0), 1, cv2.LINE_AA)
    for value in np.arange(0.55, 0.96, 0.05):
        _, py = to_px(x_min, float(value))
        cv2.line(canvas, (MARGIN - 6, py), (MARGIN, py), (0, 0, 0), 1)
        cv2.putText(canvas, f"{value:.2f}", (18, py + 5),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 0), 1, cv2.LINE_AA)
    cv2.putText(canvas, "denoise seconds (sports_car, 50 steps)", (WIDTH // 2 - 210, HEIGHT - 28),
                cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 0), 1, cv2.LINE_AA)
    cv2.putText(canvas, "SSIM vs Full  (higher is better)", (14, 40),
                cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 0), 1, cv2.LINE_AA)
    cv2.putText(canvas, "clean", (WIDTH - 190, MARGIN + 24),
                cv2.FONT_HERSHEY_SIMPLEX, 0.6, (30, 140, 30), 2, cv2.LINE_AA)
    cv2.putText(canvas, "broken", (WIDTH - 190, MARGIN + 52),
                cv2.FONT_HERSHEY_SIMPLEX, 0.6, (30, 30, 200), 2, cv2.LINE_AA)

    for index, (label, denoise, ssim, flag) in enumerate(
            sorted(points, key=lambda item: item[1])):
        px, py = to_px(denoise, ssim)
        color = (30, 30, 200) if flag == "broken" else (30, 140, 30)
        cv2.circle(canvas, (px, py), 7, color, -1)
        offset = -14 if index % 2 == 0 else 26
        cv2.putText(canvas, f"{label} ({denoise:.0f}s)", (px - 30, py + offset),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 1, cv2.LINE_AA)

    out = BASE / "benchmark_clean_default" / "pareto.png"
    out.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(out), canvas)
    print(f"wrote {out}")
    for label, denoise, ssim, flag in sorted(points, key=lambda item: item[1]):
        print(f"  {label:>6}  {denoise:7.2f}s  SSIM {ssim:.4f}  {flag or 'clean'}")


if __name__ == "__main__":
    main()
