#!/usr/bin/env bash
# Serial, uncontended timing: dense (all-full bridge) then mse_0p02 on sports_car.
set -euo pipefail
ROOT=/root/wan_srtp
PYTHON=/usr/local/miniconda3/envs/py312/bin/python
cd "$ROOT"; export PYTHONPATH="$ROOT:$ROOT/correspondence_sta_experiment/code"

d="$ROOT/adaptive_multiroute_experiment/benchmark_control/allfull/sports_car"
mkdir -p "$d"
cp "$ROOT/adaptive_multiroute_experiment/benchmark_multi_prompt/sports_car/prompt.txt" "$d/prompt.txt" 2>/dev/null || true
"$PYTHON" -u correspondence_sta_experiment/code/run_correspondence_wan.py \
  --wan-repo "$ROOT/Wan2.1" --sta-strategy sta_calibration_50/strategies/sta_strategy_mse_0p02.json \
  --all-full --production-optimized --fast-path \
  --sample_steps 50 --attention-metrics-out "$d/allfull_clean.attention.json" \
  --dynamic-anchor-count 0 --fixed-anchor-count 0 \
  --task t2v-1.3B --size "832*480" --frame_num 81 --sample_guide_scale 6 --sample_shift 8 \
  --base_seed 1234 --offload_model True --t5_cpu \
  --ckpt_dir /model/HuggingFace/Wan-AI/Wan2.1-T2V-1.3B \
  --prompt "$(<"$d/prompt.txt")" --save_file "$d/allfull_clean.mp4" > "$d/allfull_clean.log" 2>&1
echo "dense done"

d="$ROOT/adaptive_multiroute_experiment/benchmark_cap/mse002/sports_car"
"$PYTHON" -u correspondence_sta_experiment/code/run_correspondence_wan.py \
  --wan-repo "$ROOT/Wan2.1" --sta-strategy sta_calibration_50/strategies/sta_strategy_mse_0p02.json \
  --dynamic-anchor-count 4 --dynamic-temporal-lags 2 --dynamic-radius 1 \
  --fixed-anchor-count 8 --fixed-temporal-lags 3 --fixed-radius 2 --fixed-gate-sigma 0.5 \
  --late-guard-step 35 --late-guard-layer 25 \
  --route-policy adaptive --route-margin-high 0.35 --route-margin-low 0.15 \
  --production-optimized --fast-path \
  --sample_steps 50 --attention-metrics-out "$d/cap_clean.attention.json" \
  --task t2v-1.3B --size "832*480" --frame_num 81 --sample_guide_scale 6 --sample_shift 8 \
  --base_seed 1234 --offload_model True --t5_cpu \
  --ckpt_dir /model/HuggingFace/Wan-AI/Wan2.1-T2V-1.3B \
  --prompt "$(<"$d/prompt.txt")" --save_file "$d/cap_clean.mp4" > "$d/cap_clean.log" 2>&1
echo "mse002 done"
