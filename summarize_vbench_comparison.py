"""Combine four complete VBench score sets using the pinned official formula."""

from __future__ import annotations

import argparse
import csv
import json
import subprocess
import sys
from pathlib import Path


MODES = ("full", "sta", "base", "progressive")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--eval-root", type=Path, required=True)
    parser.add_argument("--vbench-repo", type=Path,
                        default=Path("/root/wan_srtp/VBench"))
    parser.add_argument("--out", type=Path)
    args = parser.parse_args()
    scripts = args.vbench_repo.resolve() / "scripts"
    sys.path.insert(0, str(scripts))
    from cal_final_score import (  # type: ignore
        get_final_score, get_nomalized_score, get_quality_score,
        get_semantic_score)
    from constant import TASK_INFO  # type: ignore

    data = {}
    for mode in MODES:
        raw = {}
        for label in TASK_INFO:
            dimension = label.replace(" ", "_")
            folder = args.eval_root / mode / "vbench_scores" / dimension
            record_path = folder / "run.json"
            if not record_path.is_file():
                raise SystemExit(f"missing completed VBench run: {record_path}")
            record = json.loads(record_path.read_text(encoding="utf-8"))
            if (record.get("mode") != mode or record.get("dimension") != dimension or
                    record.get("exit_code") != 0 or record.get("manifest_jobs") != 6220):
                raise SystemExit(f"invalid VBench run metadata: {record_path}")
            result_path = Path(record["result_json"])
            if result_path.parent.resolve() != folder.resolve():
                raise SystemExit(f"result JSON outside expected dimension folder: {result_path}")
            payload = json.loads(result_path.read_text(encoding="utf-8"))
            raw[label] = float(payload[dimension][0])
        normalized = get_nomalized_score(raw)
        quality = get_quality_score(normalized)
        semantic = get_semantic_score(normalized)
        data[mode] = {"raw_dimensions": raw, "quality_score": quality,
                      "semantic_score": semantic,
                      "total_score": get_final_score(quality, semantic)}
    vbench_commit = subprocess.check_output(
        ["git", "-C", str(args.vbench_repo), "rev-parse", "HEAD"],
        text=True).strip()
    summary = {"vbench_commit": vbench_commit, "jobs_per_method": 6220,
               "methods": data}
    target = args.out or args.eval_root / "vbench_comparison.json"
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(json.dumps(summary, ensure_ascii=False, indent=2) + "\n",
                      encoding="utf-8")
    csv_path = target.with_suffix(".csv")
    with csv_path.open("w", encoding="utf-8", newline="") as file:
        writer = csv.writer(file)
        writer.writerow(["mode", "quality_score", "semantic_score", "total_score",
                         *TASK_INFO])
        for mode in MODES:
            row = data[mode]
            writer.writerow([mode, row["quality_score"], row["semantic_score"],
                             row["total_score"],
                             *(row["raw_dimensions"][label] for label in TASK_INFO)])
    print(target)
    print(csv_path)


if __name__ == "__main__":
    main()
