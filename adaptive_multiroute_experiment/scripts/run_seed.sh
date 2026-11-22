#!/usr/bin/env bash
# One generation for the seed study: TAG (anchors|noanchor) PROMPT SEED ANCHOR_COUNT
set -euo pipefail
ROOT=/root/wan_srtp
TAG=$1; PROMPT=$2; SEED=$3; ANCHORS=$4
STRATEGY="$ROOT/sta_calibration_50/strategies/sta_strategy_mse_0p02.json"
PYTHON=/usr/local/miniconda3/envs/py312/bin/python
d="$ROOT/adaptive_multiroute_experiment/benchmark_seeds/$TAG/$PROMPT"
mkdir -p "$d"
cp "$ROOT/adaptive_multiroute_experiment/benchmark_multi_prompt/$PROMPT/prompt.txt" "$d/prompt.txt"
ln -sf "$ROOT/adaptive_multiroute_experiment/benchmark_multi_prompt/$PROMPT/full.mp4" "$d/full.mp4"
cd "$ROOT"
export PYTHONPATH="$ROOT:$ROOT/correspondence_sta_experiment/code"
"$PYTHON" -u "$ROOT/correspondence_sta_experiment/code/run_correspondence_wan.py" \
  --wan-repo "$ROOT/Wan2.1" --sta-strategy "$STRATEGY" \
  --dynamic-anchor-count 4 --fixed-anchor-count "$ANCHORS" \
  --route-policy adaptive --route-margin-high 0.35 --route-margin-low 0.15 \
  --production-optimized --fast-path \
  --sample_steps 50 --attention-metrics-out "$d/seed.attention.json" \
  --task t2v-1.3B --size "832*480" --frame_num 81 \
  --sample_guide_scale 6 --sample_shift 8 --base_seed "$SEED" \
  --offload_model True --t5_cpu --ckpt_dir /model/HuggingFace/Wan-AI/Wan2.1-T2V-1.3B \
  --prompt "$(<"$d/prompt.txt")" --save_file "$d/seed.mp4" > "$d/seed.log" 2>&1
echo "DONE $TAG/$PROMPT/$SEED"
