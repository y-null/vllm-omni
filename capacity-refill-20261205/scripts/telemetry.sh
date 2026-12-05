#!/bin/bash
set -eu
campaign_pid="$1"
out="$2"
gpu_id="$3"
while kill -0 "$campaign_pid" 2>/dev/null; do
 nvidia-smi --id="$gpu_id" --query-gpu=timestamp,power.draw,clocks.sm,clocks.mem,utilization.gpu,utilization.memory,memory.used,temperature.gpu --format=csv,noheader >>"$out"
 sleep 2
done
