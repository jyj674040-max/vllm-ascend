#!/usr/bin/env bash
set -eo pipefail
source tools/relief/env.sh
export MASTER_ADDR=127.0.0.1 MASTER_PORT=29478 WORLD_SIZE=8
pids=()
for r in {0..7}; do
    LOCAL_RANK=$r RANK=$r timeout -k 8 185 python -u -m benchmarks.relief.check8 &
    pids+=("$!")
done
rc=0
for p in "${pids[@]}"; do wait "$p" || rc=1; done
exit "$rc"
