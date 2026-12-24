#!/usr/bin/env bash
set -eo pipefail
source "$(dirname "$0")/env.sh"
ops=${OPS_TRANSFORMER_ROOT:?Set OPS_TRANSFORMER_ROOT to the ops-transformer 9.3.0 source directory}
out="$REPO_ROOT/build/ep8"
cmake -S "$REPO_ROOT/csrc/mc2/relief_ep8" -B "$out" \
    -DPython3_EXECUTABLE="$(command -v python)" -DOPS_TRANSFORMER_ROOT="$ops"
cmake --build "$out" --parallel 4
cmake --install "$out"
