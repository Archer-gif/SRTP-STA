"""Score completed four-method videos with the pinned official VBench code.

Dry-run by default. Standard scoring requires every job in the shared
manifest, including 25 samples for temporal_flickering prompts.
"""

from __future__ import annotations

import argparse
import csv
import json
import subprocess
from pathlib import Path


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--mode", choices=("full", "sta", "base", "progressive"), required=True)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--eval-root", type=Path, required=True)
    parser.add_argument("--vbench-repo", type=Path, default=Path("/root/wan_srtp/VBench"))
    parser.add_argument("--python", type=Path,
                        default=Path("/root/wan_srtp/vbench_env/bin/python"))
    parser.add_argument("--dimension", action="append",
                        help="repeat to score selected dimensions; default all 16")
    parser.add_argument("--execute", action="store_true")
    args = parser.parse_args()
    with args.manifest.open(encoding="utf-8", newline="") as file:
        rows = list(csv.DictReader(file, delimiter="\t"))
    if not rows:
        parser.error("empty VBench manifest")
    dimensions = sorted({item for row in rows for item in row["dimensions"].split(",")})
    selected = args.dimension or dimensions
    if any(item not in dimensions for item in selected):
        parser.error("dimension not present in manifest")
    videos = args.eval_root / args.mode / "videos"
    result_root = args.eval_root / args.mode / "vbench_scores"
    missing = [row["video_name"] for row in rows if not (videos / row["video_name"]).is_file()]
    print(f"mode={args.mode} total_jobs={len(rows)} missing={len(missing)} "
          f"dimensions={len(selected)} execute={args.execute}")
    if args.execute and missing:
        raise SystemExit("standard VBench scoring requires every manifest video; "
                         f"first missing: {missing[0]}")
    if args.execute and (not args.python.is_file() or
                         not args.vbench_repo.joinpath("evaluate.py").is_file()):
        raise SystemExit("VBench Python or evaluate.py missing")
    for dimension in selected:
        output = result_root / dimension
        scoring_videos = videos
        if dimension == "temporal_flickering":
            # Official VBench asks for 25 source videos per flickering prompt;
            # static_filter selects five suitable clips before evaluation.
            scoring_videos = output / "static_filter" / "filtered_videos"
            filter_command = [str(args.python.parent / "vbench"), "static_filter",
                              "--videos_path", str(videos), "--result_path",
                              str(output / "static_filter"), "--filter_scope",
                              "temporal_flickering"]
            print("filter command:", subprocess.list2cmdline(filter_command))
            if args.execute:
                output.mkdir(parents=True, exist_ok=True)
                with (output / "static_filter.log").open("w", encoding="utf-8") as log:
                    code = subprocess.run(filter_command, cwd=args.vbench_repo,
                                          stdout=log, stderr=subprocess.STDOUT).returncode
                if code:
                    raise RuntimeError("VBench temporal static filter failed; "
                                       f"see {output / 'static_filter.log'}")
                flicker_prompts = {
                    row["prompt"] for row in rows
                    if "temporal_flickering" in row["dimensions"].split(",")
                }
                filter_report = json.loads(
                    (output / "static_filter/filtered_static_video.json")
                    .read_text(encoding="utf-8"))
                incomplete = [prompt for prompt in flicker_prompts
                              if filter_report.get(prompt, {}).get("static_count", 0) < 5 or
                              any(not (scoring_videos / f"{prompt}-{index}.mp4").is_file()
                                  for index in range(5))]
                if incomplete:
                    raise RuntimeError("VBench static filter returned fewer than five "
                                       f"videos for {len(incomplete)} prompts; "
                                       f"first: {incomplete[0]}")
        command = [str(args.python), str(args.vbench_repo / "evaluate.py"),
                   "--mode", "vbench_standard", "--videos_path", str(scoring_videos),
                   "--full_json_dir", str(args.vbench_repo / "vbench/VBench_full_info.json"),
                   "--output_path", str(output), "--dimension", dimension]
        print("command:", subprocess.list2cmdline(command))
        if not args.execute:
            continue
        output.mkdir(parents=True, exist_ok=True)
        with (output / "evaluate.log").open("w", encoding="utf-8") as log:
            code = subprocess.run(command, cwd=args.vbench_repo,
                                  stdout=log, stderr=subprocess.STDOUT).returncode
        results = sorted(output.glob("*_eval_results.json"),
                         key=lambda path: path.stat().st_mtime, reverse=True)
        result_path = results[0] if results else None
        if code == 0 and result_path is None:
            raise RuntimeError(f"VBench returned success without result JSON: {output}")
        (output / "run.json").write_text(
            json.dumps({"mode": args.mode, "dimension": dimension,
                        "exit_code": code, "manifest_jobs": len(rows),
                        "result_json": str(result_path) if result_path else None},
                       indent=2) + "\n")
        if code:
            raise RuntimeError(f"VBench {dimension} failed; see {output / 'evaluate.log'}")


if __name__ == "__main__":
    main()
