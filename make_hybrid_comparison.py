"""Create paired visual and pixel comparisons for the hybrid Wan experiment."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import cv2
import numpy as np


def read_video(path: Path) -> list[np.ndarray]:
    capture = cv2.VideoCapture(str(path))
    frames = []
    while True:
        ok, frame = capture.read()
        if not ok:
            break
        frames.append(frame)
    capture.release()
    if len(frames) != 81:
        raise RuntimeError(f"expected 81 frames in {path}, found {len(frames)}")
    return frames


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--full", type=Path,
                        default=Path(__file__).parent / "artifacts/wan_flex_pilot/full50_pilot.mp4")
    parser.add_argument("--sta", type=Path,
                        default=Path(__file__).parent / "artifacts/wan_flex_pilot/sta_reference50_pilot.mp4")
    parser.add_argument("--progressive", type=Path,
                        default=Path(__file__).parent / "artifacts/progressive10/progressive10.mp4")
    parser.add_argument("--hybrid", type=Path, required=True)
    parser.add_argument("--hybrid-label", default="Hybrid")
    parser.add_argument("--hybrid-secondary", type=Path)
    parser.add_argument("--hybrid-secondary-label", default="Hybrid secondary")
    parser.add_argument("--hybrid-tertiary", type=Path)
    parser.add_argument("--hybrid-tertiary-label", default="Hybrid tertiary")
    parser.add_argument("--out-dir", type=Path, required=True)
    args = parser.parse_args()
    sources = [
        ("Full attention", args.full),
        ("STA 0.1 reference", args.sta),
        (args.hybrid_label, args.hybrid),
    ]
    if args.hybrid_secondary:
        sources.append((args.hybrid_secondary_label, args.hybrid_secondary))
    if args.hybrid_tertiary:
        sources.append((args.hybrid_tertiary_label, args.hybrid_tertiary))
    sources.append(("Progressive 10/8/7/25", args.progressive))
    videos = [(label, read_video(path)) for label, path in sources]
    args.out_dir.mkdir(parents=True, exist_ok=True)

    samples = (0, 20, 40, 60, 80)
    cell_width, image_height, header = 416, 240, 30
    cell_height = image_height + header
    sheet = np.full((len(videos) * cell_height, len(samples) * cell_width, 3),
                    255, dtype=np.uint8)
    for row, (label, frames) in enumerate(videos):
        for column, frame_number in enumerate(samples):
            image = cv2.resize(frames[frame_number], (cell_width, image_height),
                               interpolation=cv2.INTER_AREA)
            top, left = row * cell_height, column * cell_width
            sheet[top + header:top + cell_height, left:left + cell_width] = image
            cv2.putText(sheet, f"{label} | frame {frame_number}",
                        (left + 6, top + 21), cv2.FONT_HERSHEY_SIMPLEX,
                        0.53, (0, 0, 0), 1, cv2.LINE_AA)
    output = args.out_dir / "comparison.png"
    if not cv2.imwrite(str(output), sheet):
        raise RuntimeError(f"failed to write {output}")

    baseline = videos[0][1]
    metrics = {}
    for label, frames in videos[1:]:
        mse = [float(np.mean((frame.astype(np.float32) - reference) ** 2))
               for frame, reference in zip(frames, baseline)]
        mean_mse = float(np.mean(mse))
        metrics[label] = {
            "mean_rmse_8bit": float(np.sqrt(mean_mse)),
            "mean_psnr_db": float(10 * np.log10(255.0 ** 2 / mean_mse)),
            "sample_rmse_8bit": {
                str(index): float(np.sqrt(mse[index])) for index in samples
            },
        }
    (args.out_dir / "paired_metrics.json").write_text(
        json.dumps(metrics, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(metrics, indent=2))


if __name__ == "__main__":
    main()
