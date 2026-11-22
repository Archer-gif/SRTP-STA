"""Summarize observed per-step/layer/head attention ratios for hybrid runs."""

from __future__ import annotations

import argparse
import csv
import json
from collections import defaultdict
from pathlib import Path


TOKENS = 32760
HEADS = 12
LAYERS = 30


def write_csv(path: Path, fieldnames: list[str], rows: list[dict]) -> None:
    with path.open("w", encoding="utf-8", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--strategy", type=Path, required=True)
    parser.add_argument("--metrics", type=Path, required=True)
    parser.add_argument("--out-dir", type=Path, required=True)
    args = parser.parse_args()
    strategy = json.loads(args.strategy.read_text(encoding="utf-8"))
    metrics = json.loads(args.metrics.read_text(encoding="utf-8"))
    steps = strategy["total_steps"]
    if steps != metrics["total_steps"] or len(strategy["masks"]) != steps:
        parser.error("strategy and metrics step counts differ")
    args.out_dir.mkdir(parents=True, exist_ok=True)

    detail = []
    aggregate = defaultdict(lambda: {
        "ratio_sum": 0.0, "full_steps": 0, "dynamic_steps": 0,
        "fixed_steps": 0, "direction_counts": [0, 0, 0]})
    step_rows = []
    for step in range(steps):
        step_metric = metrics["steps"].get(str(step), metrics["steps"].get(step))
        if not step_metric or len(step_metric.get("layers", {})) != LAYERS:
            raise ValueError(f"step {step} lacks complete per-layer metrics")
        full_count = 0
        ratio_sum = 0.0
        for layer in range(LAYERS):
            layer_metric = step_metric["layers"][str(layer)]
            calls = int(layer_metric["calls"])
            if calls <= 0:
                raise ValueError(f"step {step} layer {layer} has no calls")
            for head in range(HEADS):
                setting = strategy["masks"][step][layer][head]
                mode = layer_metric["head_modes"][head]
                ratio = (int(layer_metric["head_qk_pairs"][head]) /
                         (calls * TOKENS * TOKENS))
                directions = [int(value) for value in
                              layer_metric["chosen_histograms"][head]]
                if setting == "full":
                    full_count += 1
                ratio_sum += ratio
                key = layer, head
                aggregate[key]["ratio_sum"] += ratio
                aggregate[key]["full_steps"] += int(setting == "full")
                aggregate[key]["dynamic_steps"] += int(mode == "dynamic_small")
                aggregate[key]["fixed_steps"] += int(mode.startswith("fixed_"))
                aggregate[key]["direction_counts"] = [
                    old + new for old, new in
                    zip(aggregate[key]["direction_counts"], directions)]
                detail.append({
                    "step": step, "layer": layer, "head": head,
                    "source_setting": (setting if isinstance(setting, str)
                                       else "x".join(map(str, setting))),
                    "runtime_mode": mode,
                    "attention_ratio": f"{ratio:.10f}",
                    "attention_percent": f"{100 * ratio:.6f}",
                    "time_choices": directions[0],
                    "height_choices": directions[1],
                    "width_choices": directions[2],
                })
        step_rows.append({
            "step": step, "full_heads": full_count,
            "full_head_percent": f"{100 * full_count / (LAYERS * HEADS):.6f}",
            "mean_attention_percent": f"{100 * ratio_sum / (LAYERS * HEADS):.6f}",
            "executed_attention_percent": f"{100 * int(step_metric.get('executed_qk_pairs', step_metric['final_qk_pairs'])) / (int(step_metric['attention_calls']) * HEADS * TOKENS * TOKENS):.6f}",
            "padding_attention_percent": f"{100 * int(step_metric.get('padding_qk_pairs', 0)) / (int(step_metric['attention_calls']) * HEADS * TOKENS * TOKENS):.6f}",
        })

    head_rows = []
    matrix = []
    for layer in range(LAYERS):
        matrix_row = []
        for head in range(HEADS):
            item = aggregate[layer, head]
            ratio = item["ratio_sum"] / steps
            matrix_row.append(100 * ratio)
            head_rows.append({
                "layer": layer, "head": head,
                "mean_attention_ratio": f"{ratio:.10f}",
                "mean_attention_percent": f"{100 * ratio:.6f}",
                "full_steps": item["full_steps"],
                "dynamic_steps": item["dynamic_steps"],
                "fixed_steps": item["fixed_steps"],
                "time_choices": item["direction_counts"][0],
                "height_choices": item["direction_counts"][1],
                "width_choices": item["direction_counts"][2],
            })
        matrix.append(matrix_row)

    write_csv(args.out_dir / "step_layer_head_attention.csv", list(detail[0]), detail)
    write_csv(args.out_dir / "layer_head_summary.csv", list(head_rows[0]), head_rows)
    write_csv(args.out_dir / "step_summary.csv", list(step_rows[0]), step_rows)
    overall_ratio = sum(float(row["attention_ratio"]) for row in detail) / len(detail)
    executed_ratio = sum(
        int(metrics["steps"][str(step)].get(
            "executed_qk_pairs", metrics["steps"][str(step)]["final_qk_pairs"]))
        for step in range(steps)) / (
            sum(int(metrics["steps"][str(step)]["attention_calls"])
                for step in range(steps)) * HEADS * TOKENS * TOKENS)
    summary = {
        "steps": steps,
        "layers": LAYERS,
        "heads": HEADS,
        "overall_attention_ratio": overall_ratio,
        "overall_attention_percent": 100 * overall_ratio,
        "executed_attention_ratio": executed_ratio,
        "executed_attention_percent": 100 * executed_ratio,
        "full_head_settings": sum(int(row["source_setting"] == "full") for row in detail),
        "total_head_settings": len(detail),
        "matrix_percent": matrix,
    }
    (args.out_dir / "summary.json").write_text(
        json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    lines = [
        "# Hybrid attention summary", "",
        f"Overall observed attention: {100 * overall_ratio:.2f}% of full QK.",
        f"Full settings: {summary['full_head_settings']}/{len(detail)}.", "",
        "| Layer | " + " | ".join(f"H{head}" for head in range(HEADS)) + " |",
        "|---:" + "|---:" * HEADS + "|",
    ]
    for layer, values in enumerate(matrix):
        lines.append("| " + str(layer) + " | " +
                     " | ".join(f"{value:.2f}%" for value in values) + " |")
    (args.out_dir / "layer_head_matrix.md").write_text(
        "\n".join(lines) + "\n", encoding="utf-8")
    print(json.dumps({key: value for key, value in summary.items()
                      if key != "matrix_percent"}, indent=2))


if __name__ == "__main__":
    main()
