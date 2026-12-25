# SPDX-License-Identifier: Apache-2.0
"""Run from an isolated output directory created by tools/relief/run8.sh."""

import argparse
import json
import shutil
from pathlib import Path

from .prepare import prepare_model


def run(suite, weights, placement):
    import importlib.util
    import os
    import platform
    import sys

    root = Path(__file__).resolve().parents[2]
    assert Path(importlib.util.find_spec("vllm_ascend").origin).resolve().parent == root / "vllm_ascend"
    print("RUN_INFO", platform.node(), sys.version, root, os.environ["ASCEND_RT_VISIBLE_DEVICES"], flush=True)

    from vllm import LLM

    from .workloads import Benchmark, dataset_inputs

    configs = Path(__file__).parent / "configs"
    shutil.copy2(configs / "prompts.json", "prompts.json")
    if placement is None:
        placement = configs / ("initial.json" if suite == "calibrate" else "placement8.json")
    shutil.copy2(placement, "placement8.json")
    questions, batches = dataset_inputs()
    prepare_model(weights.resolve())
    llm = LLM(
        model=str(Path("model").resolve()),
        dtype="bfloat16",
        tensor_parallel_size=8,
        enable_expert_parallel=True,
        enable_eplb=True,
        eplb_config=dict(num_redundant_experts=16),
        additional_config=dict(
            eplb_config=dict(
                mode="static", expert_placement_path=str(Path("placement8.json").resolve()), relief_passes=1
            )
        ),
        gpu_memory_utilization=0.42,
        max_model_len=1024,
        max_num_seqs=64,
        max_num_batched_tokens=8192,
        async_scheduling=False,
        enforce_eager=True,
        enable_prefix_caching=False,
        disable_log_stats=False,
        seed=42,
    )
    print("ENGINE READY", flush=True)
    bench = Benchmark(llm, questions, batches)
    if suite == "calibrate":
        from .calibrate import calibrate

        calibrate(llm, bench, questions)
        return
    warm = {}
    for m in ("default", "audit", "legacy", "fast", "serial", "parallel"):
        t = bench.timed(10, m, 8)
        warm[m] = t
        print("SMOKE", m, t["workers"][0], flush=True)
        assert t["ids"] == warm["default"]["ids"]
    Path("warm.json").write_text(json.dumps(warm))
    bench.probability()
    if suite in ("compare", "full"):
        bench.experiment(
            "compact",
            32,
            [1, 5, 9, 13, 17, 21, 25, 29, 33, 37, 39, 40],
            ["legacy", "fast"],
            87375,
        )
    if suite == "full":
        bench.experiment(
            "ablation",
            32,
            [1, 5, 9, 13, 17, 21, 25, 29, 33, 37, 39, 40],
            ["default", "fast", "serial", "parallel"],
            87374,
        )
        bench.natural()
        bench.exam()
    print("EP8 COMPLETE", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--suite", choices=["smoke", "compare", "full", "calibrate"], default="full")
    parser.add_argument("--weights", type=Path, required=True)
    parser.add_argument("--placement", type=Path)
    run(**vars(parser.parse_args()))
