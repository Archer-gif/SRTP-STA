#!/usr/bin/env bash
# Bridge control: every head full attention (should reproduce a clean video).
set -euo pipefail
ROOT=/root/wan_srtp
d="$ROOT/adaptive_multiroute_experiment/benchmark_control/allfull/sports_car"
mkdir -p "$d"
cp "$ROOT/adaptive_multiroute_experiment/benchmark_multi_prompt/sports_car/prompt.txt" "$d/prompt.txt"
PYTHON=/usr/local/miniconda3/envs/py312/bin/python
cd "$ROOT"; export PYTHONPATH="$ROOT:$ROOT/correspondence_sta_experiment/code"
"$PYTHON" -u "$ROOT/correspondence_sta_experiment/code/run_correspondence_wan.py" \
  --wan-repo "$ROOT/Wan2.1" --sta-strategy "$ROOT/sta_calibration_50/strategies/sta_strategy_mse_0p02.json" \
  --all-full --production-optimized --fast-path \
  --sample_steps 50 --attention-metrics-out "$d/allfull.attention.json" \
  --dynamic-anchor-count 0 --fixed-anchor-count 0 \
  --task t2v-1.3B --size "832*480" --frame_num 81 \
  --sample_guide_scale 6 --sample_shift 8 --base_seed 1234 \
  --offload_model True --t5_cpu --ckpt_dir /model/HuggingFace/Wan-AI/Wan2.1-T2V-1.3B \
  --prompt "$(<"$d/prompt.txt")" --save_file "$d/allfull.mp4" > "$d/allfull.log" 2>&1
echo "ALLFULL_DONE"
