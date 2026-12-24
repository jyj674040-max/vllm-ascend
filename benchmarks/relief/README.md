# One-round Relief inside EP8 MC2 Dispatch

This experimental benchmark targets a single Ascend950DT host with eight ranks,
CANN 9.3.0, vLLM 0.35.0, and Qwen3-30B-A3B in eager BF16. It assumes TP8,
EP8, 48 MoE layers, hidden size 2048, top-8 routing, 128 logical experts and
16 redundant slots. The scheduler admits up to 64 sequences. Each MC2 shard
supports 1–64 rows. The kernel depends on the CANN 9.3 MC2 context ABI.

The default `eplb_config.relief_passes=0` keeps native MC2. The benchmark sets
the field to 1 and switches modes at request boundaries through the worker
RPC `set_relief_mode`. Both arms use the same frozen static placement and
the same routing path. Expert migration during serving is outside this test.

## Build and run

Build vLLM Ascend from this checkout for A5, including its generated build
metadata and native extensions. Activate that Python environment and source
the CANN and ATB environment scripts. Use a matching ops-transformer 9.3.0
source checkout, CMake, GNU patch, a C++ compiler and Bisheng. The standalone
build applies the MC2 changes in the build directory and leaves the external
checkout untouched.

Run the following commands from the repository root with eight idle devices.
Use absolute paths. The scripts use devices 0–7 and a single HCCL domain.

```bash
export OPS_TRANSFORMER_ROOT=/path/to/ops-transformer-9.3.0
export DATASET=/path/to/gsm8k/test.jsonl
weights=/path/to/Qwen3-30B-A3B
bash tools/relief/build8.sh
bash tools/relief/check8.sh
bash tools/relief/run8.sh --weights "$weights" --suite smoke
bash tools/relief/run8.sh --weights "$weights" --suite full
```

The operator check compares physical IDs, expert counts, and masked Combine
outputs for 48 layouts, four modes and eight ranks. The smoke suite runs
paired generations, routing audits and top-5 logprob comparisons. The full
suite adds fixed-length generation, natural EOS and queued GSM8K evaluation.
The input digest, batch indices and lengths live in `configs/prompts.json`.
The dataset and model must be provided locally.

Each invocation prints a separate run directory under `build/ep8`.
Inspect `metrics/summary.json`, `metrics/differences.csv`, `metrics/audit.json`
and `exam_scores.json` after the full suite. A positive TPS change and
negative latency changes indicate improvement. Use the following command to
reanalyze saved records. Only complete paired cohorts enter queued metrics.

```bash
bash tools/relief/analyze8.sh /path/to/run
```

## Placement and dispatch

The default snapshot in `configs/placement8.json` preserves the measured
per-layer slot order. To recalibrate, place GSM8K train.jsonl next to
test.jsonl and run the following commands.

```bash
bash tools/relief/run8.sh --weights "$weights" --suite calibrate
bash tools/relief/run8.sh --weights "$weights" --suite full --placement /path/to/calibration/run/hot.json
```

Calibration starts from `configs/initial.json`, samples 512 training prompts
after excluding test questions, and records native MC2 expert counts.
The vLLM default EPLB policy selects replicas. Pairwise swaps remove duplicates
on each card while preserving per-expert replica counts. Recomputing the
layout can change slot order across environments. Use the frozen layout for
controlled comparisons.

* `hotplan.py` colors transfers between ranks so edges in a color share no
  endpoints. Each logical expert connects its first physical copy to the others.
* `native8.py` binds to the HCCL group's existing MC2 context and checks its
  eight peer windows. The process must keep the group alive through Combine.
* `csrc/mc2/relief_ep8` uses AIV 0 for distributed counts and integer quotas.
  Other AIVs send fixed routes, then send remapped replica routes. Native MC2
  handles reception and Combine consumes the new physical IDs in top-k order.
* `default` uses native dispatch. `fast` runs staged dispatch. The instrumented
  `serial` and `parallel` variants isolate overlap with the second fixed-route
  send wave. `audit` saves data for an independent CPU routing check.
