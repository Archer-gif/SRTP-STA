"""Build a one-video-per-dimension execution probe for six standard-only dimensions.

The resulting scores are diagnostic and must never be reported as standard
VBench scores. The file names and metadata follow the pinned VBench parser.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path


DIMENSIONS = ("object_class", "multiple_objects", "scene",
              "appearance_style", "color", "spatial_relationship")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--full-json", type=Path, required=True)
    parser.add_argument("--source-video", type=Path, required=True)
    parser.add_argument("--color-video", type=Path,
                        help="red-car video to exercise the color detector")
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    records = json.loads(args.full_json.read_text(encoding="utf-8"))
    args.out.mkdir(parents=True, exist_ok=True)
    used = set()
    selected = []
    for dimension in DIMENSIONS:
        record = next((item for item in records
                       if dimension in item["dimension"] and
                       item["prompt_en"] not in used and
                       (dimension != "color" or not args.color_video or
                        item["prompt_en"] == "a red car") and
                       not any(ch in item["prompt_en"] for ch in "/\\")), None)
        if record is None:
            raise RuntimeError(f"no safe prompt for {dimension}")
        prompt = record["prompt_en"]
        used.add(prompt)
        path = args.out / f"{prompt}-0.mp4"
        if path.is_symlink():
            path.unlink()
        if not path.exists():
            source = (args.color_video if dimension == "color" and args.color_video
                      else args.source_video)
            path.symlink_to(source.resolve())
        item = dict(record)
        item["dimension"] = [dimension]
        selected.append(item)
    metadata = args.out / "smoke_info.json"
    metadata.write_text(json.dumps(selected, ensure_ascii=False, indent=2) + "\n",
                        encoding="utf-8")
    print(metadata)
    for record in selected:
        print(record["dimension"][0], record["prompt_en"])


if __name__ == "__main__":
    main()
