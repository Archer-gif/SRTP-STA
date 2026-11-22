#!/usr/bin/env bash
# Official generate.py baseline for a given seed and prompt.
set -euo pipefail
ROOT=/root/wan_srtp
PROMPT=$1; SEED=$2
MODEL=/model/HuggingFace/Wan-AI/Wan2.1-T2V-1.3B
d="$ROOT/adaptive_multiroute_experiment/benchmark_seeds/full_$SEED/$PROMPT"
mkdir -p "$d"
cp "$ROOT/adaptive_multiroute_experiment/benchmark_multi_prompt/$PROMPT/prompt.txt" "$d/prompt.txt"
cd "$ROOT/Wan2.1"
/usr/bin/time -f "%e" -o "$d/full.wall_seconds.txt" \
  /usr/local/miniconda3/envs/py312/bin/python -u generate.py \
  --task t2v-1.3B --size "832*480" --frame_num 81 --sample_steps 50 \
  --sample_guide_scale 6 --sample_shift 8 --base_seed "$SEED" \
  --offload_model True --t5_cpu --ckpt_dir "$MODEL" \
  --prompt "$(<"$d/prompt.txt")" --save_file "$d/full.mp4" > "$d/full.log" 2>&1
echo "FULL_DONE $PROMPT"
