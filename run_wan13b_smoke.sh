#!/usr/bin/env bash
set -euo pipefail

cd /root/wan_srtp/Wan2.1
/usr/bin/time -v python generate.py \
  --task t2v-1.3B \
  --size '832*480' \
  --frame_num 81 \
  --sample_steps 4 \
  --base_seed 1234 \
  --sample_guide_scale 6 \
  --sample_shift 8 \
  --ckpt_dir /model/HuggingFace/Wan-AI/Wan2.1-T2V-1.3B \
  --offload_model True \
  --t5_cpu \
  --prompt 'A red car driving slowly through a city street on a sunny day.' \
  --save_file /root/wan_srtp/smoke_81f_4steps.mp4
