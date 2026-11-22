"""Read-only gate for the four-method Wan/VBench evaluation workspace."""

from __future__ import annotations

import argparse
import csv
import json
import shutil
from pathlib import Path


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", type=Path, default=Path("/root/wan_srtp"))
    parser.add_argument("--checkpoint", type=Path,
                        default=Path("/model/HuggingFace/Wan-AI/Wan2.1-T2V-1.3B"))
    args = parser.parse_args()
    root = args.root.resolve()
    jobs = root / "vbench_jobs.tsv"
    strategy = root / "sta_calibration_50/sta_wan13b_strategy.json"
    with jobs.open(encoding="utf-8", newline="") as file:
        rows = list(csv.DictReader(file, delimiter="\t"))
    calibration_prompts = {
        line.strip() for line in (root / "sta_calibration_prompts.txt")
        .read_text(encoding="utf-8").splitlines() if line.strip()
    }
    sta = json.loads(strategy.read_text(encoding="utf-8")) if strategy.is_file() else {}
    free = shutil.disk_usage(root).free
    # Planning only: measured smoke outputs span roughly 5-7 MB/video.
    estimated_method_bytes = len(rows) * 7_000_000
    cache = Path.home() / ".cache/vbench"
    dimensions = {name for row in rows for name in row["dimensions"].split(",")}
    probed = set()
    for folder in ("vbench_smoke_imaging", "vbench_smoke_visual",
                   "vbench_smoke_motion", "vbench_smoke_semantic",
                   "vbench_smoke_spatial", "vbench_smoke_color"):
        for result_file in (root / folder).glob("*_eval_results.json"):
            probed.update(json.loads(result_file.read_text(encoding="utf-8")))
    checks = {
        "official_wan": (root / "Wan2.1/generate.py").is_file(),
        "wan_weights": args.checkpoint.is_dir(),
        "wan_python": Path("/usr/local/miniconda3/envs/py312/bin/python").is_file(),
        "nvidia_smi": shutil.which("nvidia-smi") is not None,
        "attention_bridge": (root / "run_wan13b_saswa.py").is_file(),
        "saswa_grouped": (root / "saswa_grouped.py").is_file(),
        "vbench_code": (root / "VBench/evaluate.py").is_file(),
        "vbench_python": (root / "vbench_env/bin/python").is_file(),
        "manifest_6220": len(rows) == 6220,
        "calibration_separate_from_vbench": len(calibration_prompts) == 16 and
            not calibration_prompts.intersection(row["prompt"] for row in rows),
        "disk_for_one_method_at_7mb": free >= estimated_method_bytes,
        "vbench_scoring_smoke_16": len(probed & dimensions) == 16,
        "vbench_static_filter_smoke": (root / "vbench_smoke_static_filter/filtered_static_video.json").is_file(),
        "sta_50step_calibrated": sta.get("calibrated") is True and
                                 sta.get("total_steps") == 50 and
                                 len(sta.get("calibration_files", [])) == 16,
    }
    result = {"checks": checks, "all_launch_prerequisites": all(checks.values()),
              "free_disk_gib": round(free / 2**30, 1),
              "estimated_video_gib_per_method_at_7mb": round(estimated_method_bytes / 2**30, 1),
              "space_for_one_method_at_7mb": free >= estimated_method_bytes,
              "space_for_four_methods_at_7mb": free >= 4 * estimated_method_bytes,
              "jobs_per_method": len(rows),
              "sta_prompt_count": len(sta.get("calibration_files", [])),
              "sta_completed_csv_count": len(list((root / "sta_calibration_50").glob("prompt_*.csv"))),
              "vbench_dimension_smoke": {"passed": len(probed & dimensions),
                                           "required": len(dimensions)},
              "vbench_static_filter_smoke": (root / "vbench_smoke_static_filter/filtered_static_video.json").is_file(),
              "vbench_explicit_weight_cache": {
                  name: (cache / relative).is_file()
                  for name, relative in {
                      "raft": "raft_model/models/raft-things.pth",
                      "musiq": "pyiqa_model/musiq_spaq_ckpt-358bb6af.pth",
                      "amt": "amt_model/amt-s.pth",
                      "grit": "grit_model/grit_b_densecap_objectdet.pth",
                      "umt": "umt_model/l16_ptk710_ftk710_ftk400_f16_res224.pth",
                      "viclip": "ViCLIP/ViClip-InternVid-10M-FLT.pth",
                      "tag2text": "caption_model/tag2text_swin_14m.pth",
                  }.items()
              },
              "note": "Full video suite and sufficient storage are separate gates."}
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
