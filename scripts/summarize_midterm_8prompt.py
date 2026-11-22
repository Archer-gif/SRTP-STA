"""Aggregate the eight-prompt Blackwell comparison into CSV and JSON."""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--results", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--repeats-root", type=Path, default=None)
    args = parser.parse_args()

    rows = []
    methods = ("full", "sta", "tc_sta", "adaptive")
    for line in args.manifest.read_text(encoding="utf-8").splitlines()[1:]:
        if not line.strip():
            continue
        prompt_id, category, prompt, seed = line.split("\t", 3)
        result_dir = args.results / prompt_id
        metrics_path = result_dir / "comparison_metrics.json"
        if not metrics_path.is_file():
            raise SystemExit(f"Missing completed metrics: {metrics_path}")
        metrics = json.loads(metrics_path.read_text(encoding="utf-8"))
        repeat_dirs = []
        if args.repeats_root is not None and args.repeats_root.is_dir():
            repeat_dirs = sorted(
                p for p in args.repeats_root.glob(f"{prompt_id}_*") if p.is_dir())
        sample_dirs = [result_dir, *repeat_dirs]
        full_walls = [float((p / "full.wall_seconds.txt").read_text().strip())
                      for p in sample_dirs if (p / "full.wall_seconds.txt").is_file()]
        full_wall = sum(full_walls) / len(full_walls)
        row = {
            "prompt_id": prompt_id,
            "category": category,
            "prompt": prompt,
            "seed": int(seed),
        }
        for method in methods:
            wall_values = [
                float((p / f"{method}.wall_seconds.txt").read_text().strip())
                for p in sample_dirs if (p / f"{method}.wall_seconds.txt").is_file()]
            wall = sum(wall_values) / len(wall_values) if wall_values else full_wall
            data = metrics.get(method, {})
            row[f"{method}_wall_seconds"] = wall
            row[f"{method}_wall_samples"] = wall_values
            row[f"{method}_speedup_percent"] = (full_wall - wall) / full_wall * 100
            denoise_values = []
            for sample_dir in sample_dirs:
                attention_path = sample_dir / f"{method}.attention.json"
                if attention_path.is_file():
                    denoise_values.append(json.loads(
                        attention_path.read_text(encoding="utf-8"))["denoise_seconds"])
            row[f"{method}_denoise_seconds"] = (
                sum(denoise_values) / len(denoise_values)
                if denoise_values else data.get("denoise_seconds"))
            for key in ("rmse_8bit", "psnr_db", "ssim_to_full", "temporal_ssim"):
                row[f"{method}_{key}"] = data.get(key)
        rows.append(row)

    args.out.parent.mkdir(parents=True, exist_ok=True)
    csv_path = args.out.with_suffix(".csv")
    fields = list(rows[0]) if rows else []
    with csv_path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)

    summary = {"prompts": rows, "count": len(rows), "methods": {}}
    for method in methods:
        values = [row for row in rows]
        def mean(key: str) -> float | None:
            numbers = [float(row[key]) for row in values if row[key] is not None]
            return sum(numbers) / len(numbers) if numbers else None
        summary["methods"][method] = {
            "mean_wall_seconds": mean(f"{method}_wall_seconds"),
            "mean_speedup_percent": mean(f"{method}_speedup_percent"),
            "mean_denoise_seconds": mean(f"{method}_denoise_seconds"),
            "mean_rmse_8bit": mean(f"{method}_rmse_8bit"),
            "mean_psnr_db": mean(f"{method}_psnr_db"),
            "mean_ssim_to_full": mean(f"{method}_ssim_to_full"),
            "mean_temporal_ssim": mean(f"{method}_temporal_ssim"),
        }
    args.out.write_text(json.dumps(summary, ensure_ascii=False, indent=2) + "\n",
                        encoding="utf-8")
    print(csv_path)
    print(args.out)


if __name__ == "__main__":
    main()
