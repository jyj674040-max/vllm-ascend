# SPDX-License-Identifier: Apache-2.0
"""Collect physical expert counts on a disjoint training sample."""

import json
import os
from pathlib import Path


def calibrate(llm, bench, questions):
    import hashlib
    import random

    import numpy as np
    from vllm import SamplingParams

    from .workloads import solution_prompt

    train = Path(os.environ["DATASET"]).with_name("train.jsonl")
    corpus = [json.loads(s)["question"] for s in train.read_text().splitlines() if s.strip()]
    test = {q.strip() for q in questions}
    index = random.Random(87373).sample([i for i, q in enumerate(corpus) if q.strip() not in test], 512)
    assert len({corpus[i] for i in index}) == 512
    Path("calibration.json").write_text(
        json.dumps(dict(train_sha=hashlib.sha256(train.read_bytes()).hexdigest(), index=index, seed=87373, steps=32))
    )
    tok = llm.get_tokenizer()
    for k in range(8):
        prompts = [solution_prompt(tok, corpus[i]) for i in index[k * 64 : k * 64 + 64]]
        bench.switch("calibrate")
        out = llm.generate(prompts, SamplingParams(temperature=0, max_tokens=32, ignore_eos=True), use_tqdm=False)
        w = bench.switch("default")
        h = np.concatenate([np.array(z[1]["profile"]) for z in w], axis=1)
        print("STATS", k, h.shape, h.min(), h.sum(1).tolist(), w[0][1]["steps"], flush=True)
        assert (
            h.shape == (48, 144) and h.min() >= 0 and len(set(h.sum(1))) == 1 and h[0].sum() > 0 and h[0].sum() % 8 == 0
        )
        np.save(f"counts_{k}.npy", h)
        print("TRAIN", k, len(out), int(h.sum()), w[0][1]["steps"], flush=True)
    print("CALIBRATED", flush=True)
