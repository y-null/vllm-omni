#!/usr/bin/env bash
set -euo pipefail
R=${RUN_ROOT}
cd "$R/pr-policy-retained-default-20261205"
export PYTHONPATH="$PWD:$R/scripts"
test -e "$R/runs/tiered-defaults-20261205/finished.json"
test -e "$R/runs/tiered-defaults-nvml-retry-20261205/preflight/completed"
bash "$R/scripts/telemetry.sh" "$$" "$R/artifacts/tiered-duplex-retry-gpu1-20261205.csv" 1 > /dev/null 2>&1 &
telemetry_pid=$!
trap 'kill "$telemetry_pid" 2>/dev/null || true' EXIT
python "$R/scripts/tiered_duplex_retry_20261205.py"
