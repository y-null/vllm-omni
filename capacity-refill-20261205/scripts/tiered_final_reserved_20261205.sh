#!/usr/bin/env bash
set -euo pipefail
R=${RUN_ROOT}
cd "$R/pr-policy-retained-default-20261205"
export PYTHONPATH="$PWD:$R/scripts"
test -e "$R/runs/tiered-defaults-20261205/finished.json"
test -e "$R/runs/tiered-defaults-nvml-retry-20261205/duplex-budget/completed"
for attempt in $(seq 1 180); do
    test ! -e "$R/runs/tiered-final-decision-20261205.json" || break
    sleep 1
done
test -e "$R/runs/tiered-final-decision-20261205.json"
test -e "$R/runs/tiered-final-validation-20261205/preflight/completed"
bash "$R/scripts/telemetry.sh" "$$" "$R/artifacts/tiered-final-gpu1-20261205.csv" 1 > /dev/null 2>&1 &
telemetry_pid=$!
trap 'kill "$telemetry_pid" 2>/dev/null || true' EXIT
python "$R/scripts/tiered_final_validation_20261205.py"
test -e "$R/runs/tiered-h200-recovery-20261205/preflight/completed"
python "$R/scripts/tiered_h200_recovery_20261205.py"
