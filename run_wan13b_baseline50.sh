#!/usr/bin/env bash
set -euo pipefail

# Reproducible full-attention Wan2.1-T2V-1.3B run on the prepared A800 host.
# Run inside tmux: bash /root/wan_srtp/run_wan13b_baseline50.sh

RUN_DIR="${RUN_DIR:-/root/wan_srtp/results/full50_seed1234}"
WAN_REPO="${WAN_REPO:-/root/wan_srtp/Wan2.1}"
CKPT_DIR="${CKPT_DIR:-/model/HuggingFace/Wan-AI/Wan2.1-T2V-1.3B}"
PYTHON_BIN="${PYTHON_BIN:-/usr/local/miniconda3/envs/py312/bin/python}"
SAMPLE_SHIFT="${SAMPLE_SHIFT:-8}"
SEED="${SEED:-1234}"
PROMPT="${PROMPT:-A red car driving slowly through a city street on a sunny day.}"

mkdir -p "$RUN_DIR"
cd "$WAN_REPO"

{
  date -u '+start_utc=%Y-%m-%dT%H:%M:%SZ'
  printf 'hostname=%s\n' "$(hostname)"
  printf 'repo=%s\ncheckpoint=%s\nseed=%s\nsample_shift=%s\n' \
    "$WAN_REPO" "$CKPT_DIR" "$SEED" "$SAMPLE_SHIFT"
  printf 'prompt=%s\n' "$PROMPT"
  git rev-parse HEAD 2>/dev/null || true
  "$PYTHON_BIN" -c 'import torch, flash_attn; print("torch=", torch.__version__, "cuda=", torch.version.cuda, "flash_attn=", flash_attn.__version__)'
  nvidia-smi --query-gpu=name,driver_version,memory.total --format=csv,noheader
} > "$RUN_DIR/manifest.txt"

nvidia-smi \
  --query-gpu=timestamp,utilization.gpu,memory.used,memory.total,power.draw \
  --format=csv -l 1 > "$RUN_DIR/gpu.csv" &
MONITOR_PID=$!
cleanup() {
  kill "$MONITOR_PID" 2>/dev/null || true
  wait "$MONITOR_PID" 2>/dev/null || true
}
trap cleanup EXIT

/usr/bin/time -v "$PYTHON_BIN" generate.py \
  --task t2v-1.3B \
  --size '832*480' \
  --frame_num 81 \
  --sample_steps 50 \
  --base_seed "$SEED" \
  --sample_guide_scale 6 \
  --sample_shift "$SAMPLE_SHIFT" \
  --ckpt_dir "$CKPT_DIR" \
  --offload_model True \
  --t5_cpu \
  --prompt "$PROMPT" \
  --save_file "$RUN_DIR/video.mp4" \
  > "$RUN_DIR/generate.log" 2>&1

"$PYTHON_BIN" - "$RUN_DIR/video.mp4" "$RUN_DIR/video_info.txt" <<'PY'
import sys
import cv2

video = cv2.VideoCapture(sys.argv[1])
if not video.isOpened():
    raise RuntimeError("Generated video could not be opened")
with open(sys.argv[2], "w", encoding="utf-8") as f:
    f.write(f"frames={int(video.get(cv2.CAP_PROP_FRAME_COUNT))}\n")
    f.write(f"width={int(video.get(cv2.CAP_PROP_FRAME_WIDTH))}\n")
    f.write(f"height={int(video.get(cv2.CAP_PROP_FRAME_HEIGHT))}\n")
    f.write(f"fps={video.get(cv2.CAP_PROP_FPS)}\n")
video.release()
PY
sha256sum "$RUN_DIR/video.mp4" > "$RUN_DIR/video.sha256"
date -u '+end_utc=%Y-%m-%dT%H:%M:%SZ' >> "$RUN_DIR/manifest.txt"
printf 'DONE %s\n' "$RUN_DIR"
