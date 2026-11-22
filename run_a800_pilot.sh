#!/usr/bin/env bash
set -euo pipefail

cd /root/wan_srtp
python=/usr/local/miniconda3/envs/py312/bin/python
pilot_dir=/root/wan_srtp/pilot_50step
mkdir -p "$pilot_dir"

"$python" check_eval_readiness.py > "$pilot_dir/readiness.json"
"$python" -c 'import json; assert json.load(open("/root/wan_srtp/pilot_50step/readiness.json"))["all_launch_prerequisites"]'

# One complete 50-step video per method, using the first shared VBench job.
# The 1-step SASWA base pilot was already much slower; run it after reviewing
# the other three timing records and deciding whether to optimize its backend.
for mode in full progressive sta; do
    printf '%s START %s\n' "$(date -Is)" "$mode" | tee -a "$pilot_dir/status.log"
    extra=()
    if [[ "$mode" == sta ]]; then
        extra=(--sta-strategy /root/wan_srtp/sta_calibration_50/sta_wan13b_strategy.json)
    fi
    if "$python" -u run_wan13b_eval.py \
        --mode "$mode" --gpu-id 0 \
        --manifest /root/wan_srtp/vbench_jobs.tsv \
        --out-root /root/wan_srtp/evaluation \
        --limit 1 --execute "${extra[@]}" \
        > "$pilot_dir/$mode.log" 2>&1; then
        printf '%s DONE %s\n' "$(date -Is)" "$mode" | tee -a "$pilot_dir/status.log"
    else
        printf '%s FAILED %s; see %s\n' "$(date -Is)" "$mode" "$pilot_dir/$mode.log" \
            | tee -a "$pilot_dir/status.log"
        exit 1
    fi
done

printf '%s PILOT_DONE\n' "$(date -Is)" | tee -a "$pilot_dir/status.log"
