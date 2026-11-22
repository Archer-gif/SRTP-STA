#!/usr/bin/env bash
# Recommended configuration (2026-10-25): visually clean sparse attention.
#   strategy mse_0p02 + adaptive multi-route routing + fast path
# Quality on 3 prompts: SSIM 0.710 / PSNR 18.64 / RMSE 30.55 (vs Full)
# Denoise 178.0 s vs 185.8 s for the dense bridge (-4.1%).
# ANCHORS=speed drops the redundant fixed-head anchors: 174.8 s (-1.75% denoise,
# quality within run-to-run noise, wall within noise).
set -euo pipefail
ROOT=/root/wan_srtp
OUT="$ROOT/adaptive_multiroute_experiment/benchmark_clean_default"
PYTHON=/usr/local/miniconda3/envs/py312/bin/python
STRATEGY="$ROOT/sta_calibration_50/strategies/sta_strategy_mse_0p02.json"
MODEL=/model/HuggingFace/Wan-AI/Wan2.1-T2V-1.3B
# ANCHORS=quality (default) keeps the fixed-head anchors; ANCHORS=speed drops them
# (-1.8% denoise, quality within run-to-run noise, wall difference ~0).
ANCHORS="${ANCHORS:-quality}"
if [[ "$ANCHORS" == "speed" ]]; then
  FIXED_ANCHORS=0
else
  FIXED_ANCHORS=8
fi
names=(sports_car station_walk ocean_lighthouse)
mkdir -p "$OUT"
cd "$ROOT"; export PYTHONPATH="$ROOT:$ROOT/correspondence_sta_experiment/code"
for name in "${names[@]}"; do
  src="$ROOT/adaptive_multiroute_experiment/benchmark_multi_prompt/$name"
  d="$OUT/$name"; mkdir -p "$d"
  cp "$src/prompt.txt" "$d/prompt.txt"
  cp "$src/full.mp4" "$d/full.mp4" 2>/dev/null || ln -sf "$src/full.mp4" "$d/full.mp4"
  [[ -s "$d/clean.mp4" ]] && { echo "[skip] $name"; continue; }
  echo "[run ] $name"
  /usr/bin/time -f "%e" -o "$d/clean.wall_seconds.txt" \
    "$PYTHON" -u "$ROOT/correspondence_sta_experiment/code/run_correspondence_wan.py" \
    --wan-repo "$ROOT/Wan2.1" --sta-strategy "$STRATEGY" \
    --sample_steps 50 --attention-metrics-out "$d/clean.attention.json" \
    --dynamic-anchor-count 4 --dynamic-temporal-lags 2 --dynamic-radius 1 \
    --fixed-anchor-count "$FIXED_ANCHORS" --fixed-temporal-lags 3 --fixed-radius 2 \
    --fixed-gate-sigma 0.5 --late-guard-step 35 --late-guard-layer 25 \
    --route-policy adaptive --route-margin-high 0.35 --route-margin-low 0.15 \
    --production-optimized --fast-path \
    --task t2v-1.3B --size "832*480" --frame_num 81 \
    --sample_guide_scale 6 --sample_shift 8 --base_seed 1234 \
    --offload_model True --t5_cpu --ckpt_dir "$MODEL" --prompt "$(<"$d/prompt.txt")" \
    --save_file "$d/clean.mp4" > "$d/clean.log" 2>&1
  echo "[done] $name"
done
echo ALL_DONE
