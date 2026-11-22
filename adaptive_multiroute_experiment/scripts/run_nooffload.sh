#!/usr/bin/env bash
# Same recommended config but with --offload_model False (80 GB card sanity check).
set -euo pipefail
ROOT=/root/wan_srtp
d="$ROOT/adaptive_multiroute_experiment/benchmark_cap/nooffload/sports_car"
mkdir -p "$d"
cp "$ROOT/adaptive_multiroute_experiment/benchmark_multi_prompt/sports_car/prompt.txt" "$d/prompt.txt"
ln -sf "$ROOT/adaptive_multiroute_experiment/benchmark_multi_prompt/sports_car/full.mp4" "$d/full.mp4"
PYTHON=/usr/local/miniconda3/envs/py312/bin/python
cd "$ROOT"; export PYTHONPATH="$ROOT:$ROOT/correspondence_sta_experiment/code"
/usr/bin/time -f "%e" -o "$d/cap.wall_seconds.txt" "$PYTHON" -u correspondence_sta_experiment/code/run_correspondence_wan.py \
  --wan-repo "$ROOT/Wan2.1" --sta-strategy sta_calibration_50/strategies/sta_strategy_mse_0p02.json \
  --dynamic-anchor-count 4 --dynamic-temporal-lags 2 --dynamic-radius 1 \
  --fixed-anchor-count 8 --fixed-temporal-lags 3 --fixed-radius 2 --fixed-gate-sigma 0.5 \
  --late-guard-step 35 --late-guard-layer 25 \
  --route-policy adaptive --route-margin-high 0.35 --route-margin-low 0.15 \
  --production-optimized --fast-path --sample_steps 50 \
  --attention-metrics-out "$d/cap.attention.json" \
  --task t2v-1.3B --size "832*480" --frame_num 81 --sample_guide_scale 6 --sample_shift 8 \
  --base_seed 1234 --offload_model False --t5_cpu \
  --ckpt_dir /model/HuggingFace/Wan-AI/Wan2.1-T2V-1.3B \
  --prompt "$(<"$d/prompt.txt")" --save_file "$d/cap.mp4" > "$d/cap.log" 2>&1
echo "NOOFFLOAD_DONE"
