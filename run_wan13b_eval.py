"""Reproducible four-method Wan generation runner; dry-run is the default.

Use the same TSV manifest and arguments for all methods. Execution requires
--execute; STA additionally requires a calibrated Wan 1.3B strategy.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import os
import shutil
import subprocess
import time
from pathlib import Path


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as file:
        for chunk in iter(lambda: file.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def video_info(path: Path) -> dict | None:
    import cv2
    capture = cv2.VideoCapture(str(path))
    if not capture.isOpened():
        return None
    info = {"frames": int(capture.get(cv2.CAP_PROP_FRAME_COUNT)),
            "width": int(capture.get(cv2.CAP_PROP_FRAME_WIDTH)),
            "height": int(capture.get(cv2.CAP_PROP_FRAME_HEIGHT)),
            "fps": float(capture.get(cv2.CAP_PROP_FPS))}
    decoded = 0
    while decoded < 81:
        ok, frame = capture.read()
        if not ok or frame is None:
            break
        decoded += 1
    info["decoded_frames"] = decoded
    capture.release()
    return info


def gpu_samples(path: Path) -> dict:
    with path.open(encoding="utf-8", newline="") as file:
        rows = list(csv.DictReader(file))
    samples = []
    for row in rows:
        try:
            samples.append((float(row["memory.used"]),
                            float(row["utilization.gpu"]),
                            float(row["power.draw"])))
        except (ValueError, KeyError):
            continue
    if not samples:
        return {"gpu_samples": 0}
    return {"gpu_samples": len(samples),
            "gpu_peak_memory_mib": max(item[0] for item in samples),
            "gpu_mean_utilization_percent": sum(item[1] for item in samples) / len(samples),
            "gpu_peak_utilization_percent": max(item[1] for item in samples),
            "gpu_mean_power_watts": sum(item[2] for item in samples) / len(samples)}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--mode", choices=("full", "sta", "base", "progressive", "hybrid"), required=True)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--out-root", type=Path, required=True)
    parser.add_argument("--wan-repo", type=Path, default=Path("/root/wan_srtp/Wan2.1"))
    parser.add_argument("--checkpoint", type=Path,
                        default=Path("/model/HuggingFace/Wan-AI/Wan2.1-T2V-1.3B"))
    parser.add_argument("--python", type=Path,
                        default=Path("/usr/local/miniconda3/envs/py312/bin/python"))
    parser.add_argument("--bridge", type=Path,
                        default=Path("/root/wan_srtp/run_wan13b_saswa.py"))
    parser.add_argument("--saswa-backend", choices=("reference", "grouped", "flex"),
                        default="flex")
    parser.add_argument("--gpu-id", default="0",
                        help="physical GPU index or UUID used by this single-GPU job")
    parser.add_argument("--sta-strategy", type=Path)
    parser.add_argument("--steps", type=int, default=50)
    parser.add_argument("--shift", type=float, default=8.0)
    parser.add_argument("--guide", type=float, default=6.0)
    parser.add_argument("--limit", type=int, default=0,
                        help="0 means every manifest row")
    parser.add_argument("--execute", action="store_true",
                        help="without this, only validate and print planned commands")
    args = parser.parse_args()
    if args.steps < 1 or args.limit < 0:
        parser.error("invalid steps or limit")
    if not args.wan_repo.joinpath("generate.py").is_file():
        parser.error("official Wan generate.py missing")
    if not args.checkpoint.is_dir() or not args.python.is_file():
        parser.error("checkpoint or Python executable missing")
    if args.mode != "full" and not args.bridge.is_file():
        parser.error("SASWA/STA bridge missing")
    if args.execute and not shutil.which("nvidia-smi"):
        parser.error("nvidia-smi is required for GPU telemetry")
    if args.execute and subprocess.run(
            ["nvidia-smi", "-i", args.gpu_id, "--query-gpu=uuid",
             "--format=csv,noheader"], capture_output=True).returncode:
        parser.error(f"GPU {args.gpu_id!r} is not visible to nvidia-smi")
    if args.mode in ("sta", "hybrid"):
        if not args.sta_strategy or not args.sta_strategy.is_file():
            parser.error("STA and hybrid modes require --sta-strategy")
        strategy = json.loads(args.sta_strategy.read_text(encoding="utf-8"))
        if (not strategy.get("calibrated") or
                strategy.get("total_steps") != args.steps or
                len(strategy.get("calibration_files", [])) < 16):
            parser.error("strategy needs 16 calibration prompts at the selected step count")
    with args.manifest.open(encoding="utf-8", newline="") as file:
        rows = list(csv.DictReader(file, delimiter="\t"))
    if not rows or any(not row.get("prompt") or not row.get("video_name") for row in rows):
        parser.error("manifest is empty or malformed")
    if args.limit:
        rows = rows[:args.limit]
    repo_commit = subprocess.check_output(
        ["git", "-C", str(args.wan_repo), "rev-parse", "HEAD"], text=True).strip()
    out = args.out_root / args.mode
    video_dir, log_dir = out / "videos", out / "logs"
    print(f"mode={args.mode} jobs={len(rows)} steps={args.steps} shift={args.shift} "
          f"guide={args.guide} Wan={repo_commit} execute={args.execute}")
    for index, row in enumerate(rows):
        name = row["video_name"]
        if Path(name).name != name or not name.endswith(".mp4"):
            raise ValueError(f"unsafe video filename: {name!r}")
        video = video_dir / name
        job_id = hashlib.sha256((row["prompt"] + "\0" + str(row["seed"])).encode()).hexdigest()[:16]
        record_path = log_dir / f"{job_id}.json"
        if args.execute and record_path.is_file() and video.is_file():
            previous = json.loads(record_path.read_text(encoding="utf-8"))
            if previous.get("complete") and previous.get("sha256") == sha256(video):
                print(f"skip complete {index + 1}/{len(rows)} {job_id}")
                continue
        common = ["--task", "t2v-1.3B", "--size", "832*480",
                  "--frame_num", "81", "--sample_steps", str(args.steps),
                  "--sample_guide_scale", str(args.guide),
                  "--sample_shift", str(args.shift),
                  "--base_seed", row["seed"], "--offload_model", "True",
                  "--t5_cpu", "--ckpt_dir", str(args.checkpoint),
                  "--prompt", row["prompt"], "--save_file", str(video)]
        if args.mode == "full":
            command = [str(args.python), str(args.wan_repo / "generate.py"), *common]
        else:
            command = [str(args.python), str(args.bridge), "--saswa-mode", args.mode,
                       "--wan-repo", str(args.wan_repo)]
            if args.mode in ("base", "progressive", "sta", "hybrid"):
                command += ["--saswa-backend", args.saswa_backend]
            command += ["--attention-metrics-out",
                        str(log_dir / f"{job_id}.attention.json")]
            if args.mode in ("sta", "hybrid"):
                command += ["--sta-strategy", str(args.sta_strategy)]
            command += common
        if not args.execute:
            if index == 0:
                print("first command:", subprocess.list2cmdline(command))
            continue
        video_dir.mkdir(parents=True, exist_ok=True)
        log_dir.mkdir(parents=True, exist_ok=True)
        environment = os.environ.copy()
        environment["CUDA_VISIBLE_DEVICES"] = args.gpu_id
        environment["PYTHONPATH"] = os.pathsep.join(
            [str(args.bridge.parent), str(args.wan_repo),
             environment.get("PYTHONPATH", "")])
        started = time.time()
        gpu_log = log_dir / f"{job_id}.gpu.csv"
        with gpu_log.open("w", encoding="utf-8") as telemetry:
            telemetry.write("timestamp,memory.used,utilization.gpu,power.draw\n")
            telemetry.flush()
            monitor = subprocess.Popen(
                ["nvidia-smi", "-i", args.gpu_id,
                 "--query-gpu=timestamp,memory.used,utilization.gpu,power.draw",
                 "--format=csv,noheader,nounits", "-l", "1"],
                stdout=telemetry, stderr=subprocess.DEVNULL)
            try:
                with (log_dir / f"{job_id}.log").open("w", encoding="utf-8") as log:
                    status = subprocess.run(command, cwd=args.wan_repo, env=environment,
                                            stdout=log, stderr=subprocess.STDOUT).returncode
            finally:
                monitor.terminate()
                try:
                    monitor.wait(timeout=10)
                except subprocess.TimeoutExpired:
                    monitor.kill()
                    monitor.wait()
        info = video_info(video) if status == 0 and video.is_file() else None
        attention_path = log_dir / f"{job_id}.attention.json"
        attention_info = (json.loads(attention_path.read_text(encoding="utf-8"))
                          if args.mode != "full" and attention_path.is_file() and
                          attention_path.stat().st_mtime >= started - 2 else None)
        expected_attention_calls = args.steps * 2 * 30
        attention_ok = (args.mode == "full" or
                        (attention_info is not None and
                         attention_info.get("model_calls") == args.steps * 2 and
                         attention_info.get("attention_calls") == expected_attention_calls))
        complete = (status == 0 and info is not None and info["frames"] == 81
                    and info["decoded_frames"] == 81
                    and info["width"] == 832 and info["height"] == 480 and
                    abs(info["fps"] - 16.0) < 0.01 and
                    attention_ok)
        if args.mode == "full":
            candidate_pairs = 0
            final_pairs = expected_attention_calls * 12 * 32760**2
        elif attention_info is not None:
            candidate_pairs = sum(int(item["candidate_qk_pairs"])
                                  for item in attention_info["steps"].values())
            final_pairs = sum(int(item["final_qk_pairs"])
                              for item in attention_info["steps"].values())
        else:
            candidate_pairs = final_pairs = None
        record = {"mode": args.mode, "prompt": row["prompt"], "seed": row["seed"],
                  "dimensions": row["dimensions"], "sample_index": row["sample_index"],
                  "video": str(video), "complete": complete,
                  "video_info": info,
                  "exit_code": status, "wall_seconds": time.time() - started,
                  "sha256": sha256(video) if complete else None,
                  "gpu_telemetry": str(gpu_log),
                  "attention_metrics": (str(log_dir / f"{job_id}.attention.json")
                                        if args.mode != "full" else None),
                  "attention_calls_expected": expected_attention_calls,
                  "attention_verified": attention_ok,
                  "candidate_qk_pairs": candidate_pairs,
                  "final_qk_pairs": final_pairs,
                  "wan_commit": repo_commit, "steps": args.steps,
                  "gpu_id": args.gpu_id,
                  "shift": args.shift, "guide": args.guide,
                  "sta_strategy": str(args.sta_strategy) if args.sta_strategy else None}
        record["saswa_backend"] = (args.saswa_backend
                                   if args.mode in ("base", "progressive", "hybrid")
                                   else None)
        record.update(gpu_samples(gpu_log))
        record_path.write_text(json.dumps(record, ensure_ascii=False, indent=2) + "\n",
                               encoding="utf-8")
        print(f"{index + 1}/{len(rows)} complete={complete} seconds={record['wall_seconds']:.1f} "
              f"job={job_id}", flush=True)
        if not complete:
            raise RuntimeError(f"generation failed: {log_dir / (job_id + '.log')}")


if __name__ == "__main__":
    main()
