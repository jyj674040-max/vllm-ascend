#!/usr/bin/env bash
set -eo pipefail
ulimit -c 0
source "$(dirname "$0")/env.sh"
cd "$REPO_ROOT"
: "${DATASET:?Set DATASET to the GSM8K test.jsonl file}"
export DATASET="$(realpath "$DATASET")"
run_dir=$(mktemp -d "$REPO_ROOT/build/ep8/run.XXXXXXXX")
echo "$run_dir"
cd "$run_dir"
npu-smi info > npu_start.log
python -u -m benchmarks.relief.run8 "$@" 2>&1 | tee engine.log
if [[ -f counts_7.npy ]]; then
    python -m benchmarks.relief.layout
else
    bash "$REPO_ROOT/tools/relief/analyze8.sh" "$run_dir"
fi
