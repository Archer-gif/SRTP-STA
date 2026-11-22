#!/usr/bin/env bash
set -euo pipefail

# One-command Full/STA/TC-STA baseline plus Adaptive extension comparison for the prepared
# STA-Blackwell environment.  All paths and runtime variables are internal so
# the caller does not need to activate conda or export anything.
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
PYTHON_BIN="/home/wyq/miniconda3/envs/STA-Blackwell/bin/python"
WAN_REPO="$ROOT/Wan2.1"
CKPT_DIR="$ROOT/models/Wan2.1-T2V-1.3B"
PROMPT="${1:-A 3D model of a 1800s victorian house.}"
SEED="${2:-1234}"
OUT_DIR="${3:-$ROOT/results/compare_$(date +%Y%m%d_%H%M%S)}"
CACHE_DIR="/tmp/sta-blackwell-inductor"
GPU_ID_OVERRIDE="${GPU_ID_OVERRIDE:-}"

if [[ ! -x "$PYTHON_BIN" ]]; then
  echo "STA-Blackwell Python not found: $PYTHON_BIN" >&2
  exit 2
fi
if [[ ! -f "$WAN_REPO/generate.py" ]]; then
  echo "Wan2.1 generate.py not found: $WAN_REPO" >&2
  exit 2
fi
if [[ ! -d "$CKPT_DIR" ]]; then
  echo "Wan checkpoint directory not found: $CKPT_DIR" >&2
  exit 2
fi
if ! command -v nvidia-smi >/dev/null 2>&1; then
  echo "nvidia-smi is required to select an idle GPU." >&2
  exit 2
fi

# Pick the GPU with the most currently free memory unless a batch worker was
# assigned a specific card.  The selected index is passed through
# CUDA_VISIBLE_DEVICES, so all four runs use the same card.
if [[ -n "$GPU_ID_OVERRIDE" ]]; then
  GPU_LINE="$(nvidia-smi --query-gpu=index,memory.free --format=csv,noheader,nounits \
    | awk -F', *' -v wanted="$GPU_ID_OVERRIDE" '$1 == wanted { print; exit }')"
else
  GPU_LINE="$(nvidia-smi --query-gpu=index,memory.free --format=csv,noheader,nounits \
    | sort -t, -k2,2nr | head -n1)"
fi
GPU_ID="$(printf '%s' "$GPU_LINE" | cut -d, -f1 | tr -d '[:space:]')"
FREE_MIB="$(printf '%s' "$GPU_LINE" | cut -d, -f2 | tr -d '[:space:]')"
if [[ -z "$GPU_ID" || -z "$FREE_MIB" ]]; then
  echo "Could not determine a free GPU from nvidia-smi." >&2
  exit 2
fi
if (( FREE_MIB < 20000 )); then
  echo "The freest GPU has only ${FREE_MIB} MiB free; need at least 20000 MiB." >&2
  echo "nvidia-smi --query-gpu=index,name,memory.used,memory.free --format=csv" >&2
  nvidia-smi --query-gpu=index,name,memory.used,memory.free --format=csv >&2
  exit 2
fi

export PYTHON_BIN WAN_REPO CKPT_DIR PROMPT SEED OUT_DIR
# Keep the published comparison protocol deterministic.  Optional experiments
# can still call run_reproduction.sh directly with T5_CPU=0 or CFG_BATCHED=1.
export T5_CPU=1
export CFG_BATCHED=0
export CUDA_VISIBLE_DEVICES="$GPU_ID"
export TORCHINDUCTOR_CACHE_DIR="$CACHE_DIR"
export PYTHONPATH="$ROOT:$ROOT/correspondence_sta_experiment/code${PYTHONPATH:+:$PYTHONPATH}"
mkdir -p "$OUT_DIR"

# Fail before loading model weights when a dependency is missing.  In
# particular, installing flash-attn after PyTorch can pull Triton 3.3 back in;
# that combination is not valid for Blackwell.
"$PYTHON_BIN" - <<'PY'
import importlib
import sys
import torch
import triton

required = ("diffusers", "accelerate", "easydict", "ftfy", "dashscope",
            "flash_attn")
missing = []
for name in required:
    try:
        importlib.import_module(name)
    except Exception as error:
        missing.append(f"{name}: {type(error).__name__}: {error}")
if missing:
    raise SystemExit("Missing STA-Blackwell dependencies:\n" + "\n".join(missing))
version = tuple(int(part) for part in triton.__version__.split(".")[:2])
if version < (3, 5):
    raise SystemExit(
        f"Triton {triton.__version__} is too old for RTX PRO 6000 Blackwell; "
        "expected >= 3.5.1")
print(f"STA dependencies OK: torch={torch.__version__}, triton={triton.__version__}")
PY

echo "GPU: $GPU_ID (${FREE_MIB} MiB free)"
echo "Output: $OUT_DIR"
echo "Prompt: $PROMPT"
echo "Seed: $SEED"

"$PYTHON_BIN" scripts/check_environment.py

for method in full sta tc_sta adaptive; do
  echo "===== running $method ====="
  bash "$ROOT/scripts/run_reproduction.sh" "$method"
done

echo "===== computing quality metrics ====="
"$PYTHON_BIN" scripts/compare_outputs.py \
  --result-dir "$OUT_DIR" \
  --out "$OUT_DIR/comparison_metrics.json"

{
  echo "gpu_index=$GPU_ID"
  echo "gpu_free_mib_at_start=$FREE_MIB"
  echo "python=$PYTHON_BIN"
  echo "prompt=$PROMPT"
  echo "seed=$SEED"
  echo "output_dir=$OUT_DIR"
} > "$OUT_DIR/experiment_config.txt"

echo
echo "===== wall-clock time (seconds) ====="
for file in "$OUT_DIR"/*.wall_seconds.txt; do
  printf '%-35s ' "$(basename "$file")"
  cat "$file"
done
echo
echo "===== quality metrics ====="
cat "$OUT_DIR/comparison_metrics.json"
echo
echo "Completed. Results: $OUT_DIR"

