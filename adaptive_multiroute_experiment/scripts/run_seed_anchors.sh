#!/usr/bin/env bash
for p in sports_car station_walk ocean_lighthouse; do
  bash /root/wan_srtp/adaptive_multiroute_experiment/scripts/run_seed.sh anchors "$p" 5678 8
done
echo A_DONE
