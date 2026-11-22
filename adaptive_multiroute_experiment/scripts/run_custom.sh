#!/usr/bin/env bash
# One experiment variant on one prompt: NAME PROMPT STRATEGY [extra flags...]
# Extra flags are appended verbatim, so flags given here override nothing that is
# hard-coded below -- this runner deliberately does NOT set the anchor counts.
set -euo pipefail
ROOT=/root/wan_srtp
NAME=$1; PROMPT=$2; STRATEGY=$3; shift 3
d="$ROOT/adaptive_multiroute_experiment/benchmark_cap/$NAME/$PROMPT"
mkdir -p "$d"
cp "$ROOT/adaptive_multiroute_experiment/benchmark_multi_prompt/$PROMPT/prompt.txt" "$d/prompt.txt"
ln -sf "$ROOT/adaptive_multiroute_experiment/benchmark_multi_prompt/$PROMPT/full.mp4" "$d/full.mp4"
PYTHON=/usr/local/miniconda3/envs/py312/bin/python
cd "$ROOT"
export PYTHONPATH="$ROOT:$ROOT/correspondence_sta_experiment/code"
"$PYTHON" -u "$ROOT/correspondence_sta_experiment/code/run_correspondence_wan.py" \
  --wan-repo "$ROOT/Wan2.1" --sta-strategy "$STRATEGY" "$@" \
  --sample_steps 50 --attention-metrics-out "$d/cap.attention.json" \
  --task t2v-1.3B --size "832*480" --frame_num 81 \
  --sample_guide_scale 6 --sample_shift 8 --base_seed 1234 \
  --offload_model True --t5_cpu --ckpt_dir /model/HuggingFace/Wan-AI/Wan2.1-T2V-1.3B \
  --prompt "$(<"$d/prompt.txt")" --save_file "$d/cap.mp4" > "$d/cap.log" 2>&1
echo "DONE $NAME/$PROMPT"
