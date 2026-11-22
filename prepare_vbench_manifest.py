"""Build the official VBench prompt/seed manifest shared by all four methods.

This only prepares jobs. It does not generate or score videos.
"""

from __future__ import annotations

import argparse
import csv
import json
from collections import defaultdict
from pathlib import Path


def build_rows(info: list[dict], *, samples: int, flicker_samples: int,
               seed_start: int) -> list[dict[str, str | int]]:
    prompt_dimensions: dict[str, set[str]] = defaultdict(set)
    for item in info:
        prompt_dimensions[item["prompt_en"]].update(item["dimension"])
    rows = []
    for prompt in sorted(prompt_dimensions):
        dims = sorted(prompt_dimensions[prompt])
        count = flicker_samples if "temporal_flickering" in dims else samples
        if "/" in prompt or "\\" in prompt or len(prompt) > 220:
            raise ValueError(f"VBench prompt cannot safely be a video filename: {prompt!r}")
        for index in range(count):
            rows.append({
                "prompt": prompt,
                "dimensions": ",".join(dims),
                "sample_index": index,
                "seed": seed_start + index,
                "video_name": f"{prompt}-{index}.mp4",
            })
    return rows


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--full-info", type=Path, required=True,
                        help="official VBench_full_info.json")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--samples", type=int, default=5)
    parser.add_argument("--flicker-samples", type=int, default=25)
    parser.add_argument("--seed-start", type=int, default=1234)
    args = parser.parse_args()
    if args.samples < 1 or args.flicker_samples < args.samples:
        parser.error("require 1 <= samples <= flicker-samples")
    info = json.loads(args.full_info.read_text(encoding="utf-8"))
    rows = build_rows(info, samples=args.samples,
                      flicker_samples=args.flicker_samples,
                      seed_start=args.seed_start)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open("w", encoding="utf-8", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=("prompt", "dimensions",
                                                   "sample_index", "seed",
                                                   "video_name"), delimiter="\t")
        writer.writeheader()
        writer.writerows(rows)
    print(f"jobs={len(rows)}, unique_prompts={len({r['prompt'] for r in rows})}, "
          f"manifest={args.out}")


if __name__ == "__main__":
    main()
