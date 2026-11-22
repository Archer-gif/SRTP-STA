#!/usr/bin/env bash
# Local-head cap sweep on sports_car: caps 8, 6, 4 (mse_0p02 + fast path).
set -euo pipefail
ROOT=/root/wan_srtp
PYTHON=/usr/local/miniconda3/envs/py312/bin/python
STRATEGY="$ROOT/sta_calibration_50/strategies/sta_strategy_mse_0p02.json"
SRC="$ROOT/adaptive_multiroute_experiment/benchmark_multi_prompt/sports_car"
cd "$ROOT"; export PYTHONPATH="$ROOT:$ROOT/correspondence_sta_experiment/code"
for cap in 8 6 4; do
  d="$ROOT/adaptive_multiroute_experiment/benchmark_cap/cap$cap/sports_car"
  mkdir -p "$d"
  cp "$SRC/prompt.txt" "$d/prompt.txt"
  ln -sf "$SRC/full.mp4" "$d/full.mp4"
  ln -sf "$SRC/full.wall_seconds.txt" "$d/full.wall_seconds.txt"
  "$PYTHON" -u "$ROOT/correspondence_sta_experiment/code/run_correspondence_wan.py" \
    --wan-repo "$ROOT/Wan2.1" --sta-strategy "$STRATEGY" --local-head-cap "$cap" \
    --sample_steps 50 --attention-metrics-out "$d/cap.attention.json" \
    --dynamic-anchor-count 4 --dynamic-temporal-lags 2 --dynamic-radius 1 \
    --fixed-anchor-count 8 --fixed-temporal-lags 3 --fixed-radius 2 \
    --fixed-gate-sigma 0.5 --late-guard-step 35 --late-guard-layer 25 \
    --route-policy adaptive --route-margin-high 0.35 --route-margin-low 0.15 \
    --production-optimized --fast-path \
    --task t2v-1.3B --size "832*480" --frame_num 81 \
    --sample_guide_scale 6 --sample_shift 8 --base_seed 1234 \
    --offload_model True --t5_cpu --ckpt_dir /model/HuggingFace/Wan-AI/Wan2.1-T2V-1.3B \
    --prompt "$(<"$d/prompt.txt")" --save_file "$d/cap.mp4" > "$d/cap.log" 2>&1
  echo "[done] cap$cap"
done
echo "ALL_DONE"
