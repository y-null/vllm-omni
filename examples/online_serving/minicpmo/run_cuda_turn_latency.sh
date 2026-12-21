#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
set -euo pipefail

model=${1:?Usage: run_cuda_turn_latency.sh MODEL}
root=$(cd "$(dirname "$0")/../../.." && pwd)
base="$root/vllm_omni/deploy/minicpmo_4_5_turn.yaml"
test -r "$base"
if [[ -n ${LD_PRELOAD:-} ]]; then
    echo "Use a clean environment without LD_PRELOAD." >&2
    exit 1
fi
LD_PRELOAD=libjemalloc.so.2 python -c 'import ctypes; ctypes.CDLL("libjemalloc.so.2")'

tmp=$(mktemp -d)
trap 'rm -f "$tmp/turn.yaml" "$tmp/sitecustomize.py"; rmdir "$tmp"' EXIT
python - "$base" "$tmp/turn.yaml" <<'PY'
import json
import sys

stage = {"stage_id": 0, "attention_backend": "FLASH_ATTN"}
with open(sys.argv[2], "w") as output:
    json.dump({"base_config": sys.argv[1], "platforms": {"cuda": {"stages": [stage]}}}, output)
PY
cat > "$tmp/sitecustomize.py" <<'PY'
import gc
import os
import sys
from importlib.machinery import PathFinder

paths = [p for p in sys.path if os.path.realpath(p) != os.path.dirname(os.path.realpath(__file__))]
original = PathFinder.find_spec("sitecustomize", paths)
if original and original.loader:
    module = sys.modules[__name__]
    module.__file__ = original.origin
    module.__spec__ = original
    original.loader.exec_module(module)

gc.set_threshold(20000, 15, 15)
sys.setswitchinterval(0.001)
PY

export PYTHONPATH="$tmp${PYTHONPATH:+:$PYTHONPATH}"
export PYTHONDONTWRITEBYTECODE=1
export LD_PRELOAD=libjemalloc.so.2
export MALLOC_CONF=background_thread:true,dirty_decay_ms:10000,muzzy_decay_ms:10000
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
export VLLM_LOGGING_LEVEL=WARNING
vllm serve "$model" --omni --trust-remote-code --host 127.0.0.1 --port 8091 \
    --stage-init-timeout 1200 --init-timeout 2400 --deploy-config "$tmp/turn.yaml" \
    --disable-uvicorn-access-log
