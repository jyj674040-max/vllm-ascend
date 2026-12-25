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
bash tools/relief/run8.sh --weights "$weights" --suite compare
bash tools/relief/run8.sh --weights "$weights" --suite full
```

The operator check compares physical IDs, expert counts, and masked Combine
outputs for 48 layouts, seven modes and eight ranks. The smoke suite runs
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
* `default` uses the native op. `legacy` runs the previous 144-count staged
  kernel. `fast` runs the compact kernel. Neither Relief timing arm writes
  a trace. `audit` and `parallel` instrument the compact schedule. The
  diagnostic `serial` retains a barrier after each fixed send wave, with
  the first wave still overlapping count exchange.

## Compact exchange and comparison

Rebuild the library and use the updated Python code together on **all eight
ranks**. Do not mix binaries or schedules in one group. The first 1,024 plan
words retain the old layout. The 1,120-word plan adds indices for gathering
the local histogram and scattering global totals into solver order.

With 16 extras at most 32 physical slots can be replicated. Each source
publishes 32 slot counts and the eight destination loads, including all
singleton routes. Distinct singleton slots fill unused vector lanes. Each
peer gets 160 bytes of counts and a separate 32-byte readiness block. The
data writes complete before the flags are posted. Every source still
contributes to the solve. Native reception completes before a bank is
reused. Independent fixed sends can progress through both waves while AIV
0 exchanges counts and computes the map. The remaining local barrier
precedes the read of mapped IDs. Each source slot advances a private
cursor over its own logical expert's quotas, in the original stable order.

The `compare` suite checks token equality during warmup, runs the audit
and logprob checks, then alternates `legacy` and `fast` on 12 fixed-length
paired batches. Inspect `metrics/compact.json` for aggregated TPS, TPOT and
TTFT, paired bootstrap intervals and token matches. The full suite also
compares native dispatch and the compact kernel on natural and queued
requests. The compact audit reports per-rank median cycles for packing,
publication, flag polling, receive/clear and mapping synchronization in
`metrics/audit.json`. These are local elapsed cycles, including waiting.
Earlier fixed sends may reduce the measured intersection with the solver.

## Local correctness replay on one device

After configuring the build, select one free device and run the optional
test target from the repository root. Each optional audit directory must
contain `placement8.json` and all eight `audit_*.npz` files.

```bash
cmake --build build/ep8 --target replay8
python -m benchmarks.relief.replay8
python -m benchmarks.relief.replay8 --audit /path/to/saved/run
```

Eight AIVs emulate the sources in local device memory using the same
packing, flag exchange, quota and remapping code. The test compares IDs
with a CPU implementation and any recorded outputs. It checks the final
packets and cleared flags. Only an EP8 run can validate remote visibility,
native dispatch, Combine and end-to-end performance.
