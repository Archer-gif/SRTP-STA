"""Summarize a completed run_wan13b_baseline50.sh result directory."""

from __future__ import annotations

import argparse
import csv
import json
import re
from pathlib import Path


def number(value: str) -> float:
    return float(re.search(r"[-+]?\d+(?:\.\d+)?", value).group())


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("run_dir", type=Path)
    args = parser.parse_args()
    directory = args.run_dir
    log = (directory / "generate.log").read_text(errors="replace")
    manifest = dict(line.split("=", 1) for line in
                    (directory / "manifest.txt").read_text().splitlines() if "=" in line)
    video_info = dict(line.split("=", 1) for line in
                      (directory / "video_info.txt").read_text().splitlines() if "=" in line)
    with (directory / "gpu.csv").open(newline="") as f:
        samples = list(csv.DictReader(f))
    metrics = {
        "complete": (directory / "video.mp4").is_file() and "end_utc" in manifest,
        "settings": {key: manifest.get(key) for key in
                     ("start_utc", "end_utc", "hostname", "repo", "checkpoint",
                      "seed", "sample_shift", "prompt")},
        "video": video_info,
        "gpu_samples": len(samples),
        "gpu_peak_memory_mib": max(number(row[" memory.used [MiB]"]) for row in samples),
        "gpu_mean_utilization_percent": sum(number(row[" utilization.gpu [%]"])
                                             for row in samples) / len(samples),
    }
    match = re.search(r"Elapsed \(wall clock\) time \(h:mm:ss or m:ss\):\s*(\S+)", log)
    metrics["elapsed_wall_clock"] = match.group(1) if match else None
    match = re.search(r"Maximum resident set size \(kbytes\):\s*(\d+)", log)
    metrics["peak_process_ram_kib"] = int(match.group(1)) if match else None
    output = directory / "metrics.json"
    output.write_text(json.dumps(metrics, indent=2, ensure_ascii=False) + "\n")
    print(json.dumps(metrics, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
