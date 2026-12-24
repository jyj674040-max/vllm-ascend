#!/usr/bin/env bash
set -eo pipefail
analysis=$(cd "$(dirname "$0")/../../benchmarks/relief/analysis" && pwd)
cd "${1:?Pass a run directory}"
python "$analysis/compare_probability.py"
python "$analysis/audit.py" .
if [[ -f exam.jsonl ]]; then
    python "$analysis/score_exam.py"
    python "$analysis/aggregate.py"
fi
