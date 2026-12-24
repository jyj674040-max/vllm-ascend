# SPDX-License-Identifier: Apache-2.0
import hashlib
import json
import os
import random
import statistics as st
import time
from pathlib import Path

from vllm import SamplingParams


def dataset_inputs():
    meta = json.loads(Path("prompts.json").read_text())
    dataset = Path(os.environ["DATASET"])
    assert hashlib.sha256(dataset.read_bytes()).hexdigest() == meta["sha256"]
    questions = [json.loads(line)["question"] for line in dataset.read_text().splitlines() if line]
    batches = meta["batches"]
    assert len(questions) == len(set(questions)) == 1319
    assert sorted(i for b in batches for i in b["rows"]) == list(range(1319))
    return questions, batches


def solution_prompt(tokenizer, question):
    text = (
        question + "\nShow a concise solution. End with a separate line containing #### "
        "followed by only the final numeric answer."
    )
    return tokenizer.apply_chat_template(
        [{"role": "user", "content": text}], tokenize=False, add_generation_prompt=True, enable_thinking=False
    )


class Benchmark:
    def __init__(self, llm, questions, batches):
        self.llm = llm
        self.questions = questions
        self.batches = batches

    def call(self, i, mode, length):
        sparams = SamplingParams(temperature=0, max_tokens=length, ignore_eos=True)
        entry = self.batches[i]
        inputs = [self.questions[j] for j in entry["rows"]]
        begin = time.perf_counter()
        outputs = self.llm.generate(inputs, sparams, use_tqdm=False)
        seconds = time.perf_counter() - begin
        ids = [list(x.outputs[0].token_ids) for x in outputs]
        lengths = [len(x.prompt_token_ids) for x in outputs]
        assert lengths == entry["lengths"], (i, lengths, entry["lengths"])
        assert all(len(x) == length for x in ids)
        ttft = [x.metrics.first_token_latency * 1e3 for x in outputs]
        tpot = [(x.metrics.last_token_ts - x.metrics.first_token_ts) * 1e3 / (length - 1) for x in outputs]
        assert all(0 < k < seconds * 1000 for k in ttft + tpot)
        print(
            "BATCH", i, mode, len(ids), round(seconds, 5), round(st.mean(ttft), 2), round(st.mean(tpot), 3), flush=True
        )
        return dict(
            batch=i, output_len=length, mode=mode, sec=seconds, ids=ids, ttft_ms=ttft, tpot_ms=tpot, inputs=lengths
        )

    def switch(self, mode):
        stats = self.llm.collective_rpc("set_relief_mode", args=(mode,))
        assert len(stats) == 8 and all(r[0] == 48 for r in stats), stats
        return stats

    def timed(self, i, mode, length=8):
        self.switch(mode)
        value = self.call(i, mode, length)
        stats = self.switch("default")
        value["workers"] = stats
        if mode != "default":
            assert all(r[1].get("calls", 0) > 0 and r[1]["calls"] % 48 == 0 for r in stats), stats
        return value

    def experiment(self, name, steps, indices, modes, seed):
        rng = random.Random(seed)
        order = [[0, 1, 3, 2], [1, 2, 0, 3], [2, 3, 1, 0], [3, 0, 2, 1]] if len(modes) == 4 else [[0, 1], [1, 0]]
        rng.shuffle(indices)
        for m in modes:
            self.timed(21, m, steps)
        with open(name + ".jsonl", "x") as fp:
            for j, i in enumerate(indices):
                if j % len(order) == 0:
                    rng.shuffle(order)
                for k in order[j % len(order)]:
                    row = self.timed(i, modes[k], steps)
                    fp.write(json.dumps(row) + "\n")
                    fp.flush()
        print("COMPLETE", name, flush=True)

    def exam(self):
        llm = self.llm
        switch = self.switch
        questions = self.questions
        tok = llm.get_tokenizer()

        order = list(range(1319))
        random.Random(739).shuffle(order)
        # Keep each input queue full while bounding the effect of scheduling differences.
        with open("exam.jsonl", "x") as f:
            for j, start in enumerate(range(0, 1319, 264)):
                idx = order[start : start + 264]
                prompts = [solution_prompt(tok, questions[k]) for k in idx]
                parts = {}
                for mode in ["default", "fast"] if j % 2 == 0 else ["fast", "default"]:
                    switch(mode)
                    params = SamplingParams(temperature=0, max_tokens=512)
                    t0 = time.perf_counter()
                    outputs = llm.generate(prompts, params, use_tqdm=False)
                    seconds = time.perf_counter() - t0
                    workers = switch("default")
                    with open("exam_metrics.jsonl", "a") as m:
                        metrics = dict(
                            batch=j,
                            mode=mode,
                            sec=seconds,
                            rows=idx,
                            workers=workers,
                            lengths=[len(r.outputs[0].token_ids) for r in outputs],
                            prompt_tokens=[len(r.prompt_token_ids) for r in outputs],
                            ttft_ms=[r.metrics.first_token_latency * 1000 for r in outputs],
                            tpot_ms=[
                                1000
                                * (r.metrics.last_token_ts - r.metrics.first_token_ts)
                                / max(1, len(r.outputs[0].token_ids) - 1)
                                for r in outputs
                            ],
                        )
                        m.write(json.dumps(metrics) + "\n")
                    parts[mode] = [
                        dict(text=a.outputs[0].text, ids=list(a.outputs[0].token_ids), stop=a.outputs[0].finish_reason)
                        for a in outputs
                    ]
                    assert len(parts[mode]) == len(idx)
                    assert (
                        all(w[1].get("calls", 0) > 0 for w in workers)
                        if mode == "fast"
                        else all(not w[1].get("calls", 0) for w in workers)
                    )
                    print(
                        "EXAM",
                        j,
                        mode,
                        len(idx),
                        workers[0][1].get("calls", 0),
                        sum(len(p["ids"]) for p in parts[mode]),
                        flush=True,
                    )
                for k, a, b in zip(idx, parts["default"], parts["fast"]):
                    f.write(json.dumps(dict(row=k, batch=j, default=a, fast=b)) + "\n")
                f.flush()
                print(
                    "EXAM MATCH",
                    j,
                    sum(a["ids"] == b["ids"] for a, b in zip(parts["default"], parts["fast"])),
                    len(idx),
                    flush=True,
                )
        print("COMPLETE exam", flush=True)

    def probability(self):
        llm = self.llm
        switch = self.switch
        questions = self.questions
        batches = self.batches
        param = SamplingParams(temperature=0, max_tokens=8, ignore_eos=True, logprobs=5)
        with open("probability.jsonl", "x") as f:
            for j in [1, 10, 38, 40, 41]:
                inputs = [questions[i] for i in batches[j]["rows"]]
                for m in ["default", "fast"]:
                    switch(m)
                    gen = llm.generate(inputs, param, use_tqdm=False)
                    workers = switch("default")
                    responses = []
                    for item in gen:
                        out = item.outputs[0]
                        top = [[[int(k), float(v.logprob), v.rank] for k, v in sorted(z.items())] for z in out.logprobs]
                        responses.append(dict(ids=list(out.token_ids), top=top))
                    print("PROBABILITY", j, m, len(gen), workers[0][1].get("calls", 0), flush=True)
                    f.write(json.dumps(dict(batch=j, mode=m, workers=workers, responses=responses)) + "\n")
                    f.flush()
        print("COMPLETE probability", flush=True)

    def natural(self):
        llm = self.llm
        switch = self.switch
        questions = self.questions
        tok = llm.get_tokenizer()
        rng = random.Random(8824)
        selection = rng.sample(range(len(questions)), 512)
        orders = [["default", "fast"], ["fast", "default"]] * 4
        rng.shuffle(orders)
        with open("natural.jsonl", "x") as out:
            for j, modes in enumerate(orders):
                idx = selection[j * 64 : (j + 1) * 64]
                prompts = [solution_prompt(tok, questions[k]) for k in idx]
                params = SamplingParams(temperature=0, max_tokens=512)
                for mode in modes:
                    switch(mode)
                    start = time.perf_counter()
                    result = llm.generate(prompts, params, use_tqdm=False)
                    elapsed = time.perf_counter() - start
                    workers = switch("default")
                    ids = [list(r.outputs[0].token_ids) for r in result]
                    assert len(ids) == 64 and min(map(len, ids)) > 1
                    row = dict(
                        batch=j,
                        mode=mode,
                        rows=idx,
                        ids=ids,
                        sec=elapsed,
                        workers=workers,
                        ttft_ms=[r.metrics.first_token_latency * 1000 for r in result],
                        tpot_ms=[
                            1000 * (r.metrics.last_token_ts - r.metrics.first_token_ts) / (len(a) - 1)
                            for r, a in zip(result, ids)
                        ],
                    )
                    out.write(json.dumps(row) + "\n")
                    out.flush()
                    print(
                        "NATURAL",
                        j,
                        mode,
                        len(ids),
                        sum(map(len, ids)),
                        elapsed,
                        workers[0][1].get("calls", 0),
                        flush=True,
                    )
        print("COMPLETE natural", flush=True)
