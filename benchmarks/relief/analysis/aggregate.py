# SPDX-License-Identifier: Apache-2.0
"""Recompute pooled and per-batch performance from recorded EP8 model requests."""

import csv
import json
from pathlib import Path

import numpy as np

RUN = Path.cwd()
OUT = RUN / "metrics"
OUT.mkdir(exist_ok=True)


def read(name):
    return json.loads((RUN / (name + ".json")).read_text())


def rows(name):
    return [json.loads(s) for s in (RUN / (name + ".jsonl")).read_text().splitlines()]


def write_csv(name, data):
    with (OUT / (name + ".csv")).open("w", encoding="utf-8-sig", newline="") as f:
        z = csv.DictWriter(f, fieldnames=list(data[0]))
        z.writeheader()
        z.writerows(data)


def lengths(r):
    return r["lengths"] if "lengths" in r else list(map(len, r["ids"]))


def detail(r):
    output_lengths = lengths(r)
    stats = r["workers"][0][1]
    assert len(r["workers"]) == 8 and all(w[0] == 48 and w[1] == stats for w in r["workers"])
    calls = stats.get("calls", 0)
    assert (calls == 0) == (r["mode"] == "default")
    assert (
        len(output_lengths) == len(r["ttft_ms"]) == len(r["tpot_ms"])
        and min(output_lengths) > 1
        and min(r["ttft_ms"]) > 0
        and min(r["tpot_ms"]) > 0
    )
    return dict(
        requests=len(output_lengths),
        tokens=sum(output_lengths),
        seconds=r["sec"],
        native=stats.get("native", 0),
        tps=sum(output_lengths) / r["sec"],
        calls=calls,
        ttft_ms=float(np.median(r["ttft_ms"])),
        tpot_ms=float(np.median(r["tpot_ms"])),
        max_output=max(output_lengths),
    )


def metrics(group):
    d = [detail(r) for r in group]
    v = {k: sum(e[k] for e in d) for k in ("requests", "tokens", "seconds", "calls", "native")}
    v["tps"] = v["tokens"] / v["seconds"]
    v["rps"] = v["requests"] / v["seconds"]
    v["mean_length"] = v["tokens"] / v["requests"]
    lens = np.concatenate([lengths(r) for r in group])
    f = np.concatenate([r["ttft_ms"] for r in group])
    p = np.concatenate([r["tpot_ms"] for r in group])
    for k, arr in [("ttft", f), ("tpot", p), ("completion", f + p * (lens - 1)), ("length", lens)]:
        for n in [50, 95, 99]:
            v[f"{k}_{n}"] = float(np.percentile(arr, n))
        v[f"{k}_mean"] = float(np.mean(arr))
    return v


def compare(key, parts, seed, ns=5000, m0="default", m1="fast"):
    groups = {m: [] for m in [m0, m1]}
    ndiff = matched = 0
    for label, data in parts:
        lookup = {(r["mode"], r["batch"]): r for r in data}
        assert len(lookup) == len(data)
        for m in groups:
            groups[m].append([lookup[m, i] for i in sorted({r["batch"] for r in data})])
        for a, b in zip(groups[m0][-1], groups[m1][-1], strict=True):
            for k in ["rows", "inputs", "prompt_tokens"]:
                assert a.get(k) == b.get(k)
            if "ids" in a:
                matched += sum(x == y for x, y in zip(a["ids"], b["ids"], strict=True))
            else:
                matched += sum(r[m0]["ids"] == r[m1]["ids"] for r in exam if r["batch"] == a["batch"])
            shapes = lambda r: {u: v for u, v in r["workers"][0][1].items() if u.isdigit()}
            ndiff += int(shapes(a) != shapes(b))
    n = len(groups[m0][0])
    samples = np.random.default_rng(seed).integers(0, n, size=(ns, n))
    result = dict(matches=matched, shape_mismatches=ndiff, batches=n, rounds=len(parts))
    boot = {}
    for mode, rounds in groups.items():
        group = [r for batch in rounds for r in batch]
        result[mode] = metrics(group)
        times = np.array([[r["sec"] for r in batch] for batch in rounds]).sum(0)
        outputs = np.array([[sum(lengths(r)) for r in batch] for batch in rounds]).sum(0)
        boot[mode] = {"tps": outputs[samples].sum(1) / times[samples].sum(1)}
        for metric in ("ttft", "tpot"):
            qs = [sum([b[i][metric + "_ms"] for b in rounds], []) for i in range(n)]
            a = np.full((n, max(map(len, qs))), np.nan)
            for i, row in enumerate(qs):
                a[i, : len(row)] = row
            boot[mode][metric + "_50"] = np.concatenate(
                [np.nanmedian(a[k].reshape(len(k), -1), axis=1) for k in np.array_split(samples, 100)]
            )
    result["change_pct"] = {}
    for k in (
        "tps",
        "rps",
        "ttft_50",
        "tpot_50",
        "ttft_95",
        "tpot_95",
        "completion_50",
        "completion_95",
        "ttft_99",
        "tpot_99",
        "seconds",
    ):
        value = 100 * (result[m1][k] / result[m0][k] - 1)
        values = [value]
        if k in boot[m0]:
            values += np.percentile(100 * (boot[m1][k] / boot[m0][k] - 1), [2.5, 97.5]).tolist()
        result["change_pct"][k] = values
    print(key, result["matches"], result[m1]["requests"], result["change_pct"]["tps"], flush=True)
    return result


def compact_comparison():
    records = rows("compact")
    result = compare("compact", [("compact", records)], 87375, m0="legacy", m1="fast")
    assert result["batches"] == 12 and result["matches"] == 384 and result["shape_mismatches"] == 0
    write_csv("compact_batches", [dict(batch=r["batch"], mode=r["mode"], **detail(r)) for r in records])
    (OUT / "compact.json").write_text(json.dumps(result, indent=2))


def main():
    global exam
    if (RUN / "compact.jsonl").exists():
        compact_comparison()
        if not (RUN / "exam.jsonl").exists():
            return
    exam = rows("exam")
    assert len(exam) in (264, 528, 792, 1056, 1319)
    nbatches = len(set(r["batch"] for r in exam))
    assert len(set(r["row"] for r in exam)) == len(exam)
    by_id = {r["row"]: r for r in exam}
    data = {k: rows(k) for k in ("ablation", "natural", "exam_metrics")}
    data["exam_metrics"] = [r for r in data["exam_metrics"] if r["batch"] < nbatches]
    assert len(data["exam_metrics"]) == 2 * nbatches
    details = []
    queue = []
    for key, records in data.items():
        for i, r in enumerate(records):
            if key == "exam_metrics":
                assert r["lengths"] == [len(by_id[j][r["mode"]]["ids"]) for j in r["rows"]]
                for pos, k in enumerate(r["rows"]):
                    queue.append(
                        dict(
                            row=k,
                            cohort=r["batch"],
                            position=pos + 1,
                            mode=r["mode"],
                            length=r["lengths"][pos],
                            ttft=r["ttft_ms"][pos],
                            tpot=r["tpot_ms"][pos],
                        )
                    )
            s = detail(r)
            assert (s["native"] > 0) == (r["mode"] == "default")
            assert s["native"] % 48 == s["calls"] % 48 == 0
            details.append(dict(scenario=key, order=i, batch=r["batch"], mode=r["mode"], **s))
    write_csv("batches", details)
    write_csv("queue", queue)
    stats = {}
    scenarios = []
    for k, seed in [("natural", 557), ("exam_metrics", 739), ("ablation", 87373), ("overlap", 8722)]:
        m0, m1 = ("serial", "parallel") if k == "overlap" else ("default", "fast")
        rec = [r for r in data["ablation" if k == "overlap" else k] if r["mode"] in (m0, m1)]
        v = compare(k, [(k, rec)], seed, m0=m0, m1=m1)
        v["wins"] = sum(
            a["tps"] < b["tps"]
            for a in details
            for b in details
            if a["scenario"] == b["scenario"] == ("ablation" if k == "overlap" else k)
            and a["batch"] == b["batch"]
            and a["mode"] == m0
            and b["mode"] == m1
        )
        assert v["batches"] == dict(natural=8, exam_metrics=nbatches, ablation=12, overlap=12)[k]
        stats[k] = v
        for mode in [m0, m1]:
            scenarios.append(dict(scenario=k, mode=mode, **v[mode]))
    write_csv("scenarios", scenarios)
    write_csv(
        "differences",
        [
            dict(
                scenario=k,
                metric=j,
                change_pct=z[0],
                ci_low=z[1] if len(z) > 1 else "",
                ci_high=z[2] if len(z) > 1 else "",
            )
            for k, v in stats.items()
            for j, z in v["change_pct"].items()
        ],
    )
    stats["queue"] = {
        str(lo): {
            m: float(np.median([q["ttft"] for q in queue if q["mode"] == m and lo <= q["position"] < hi]))
            for m in ("default", "fast")
        }
        for lo, hi in [(1, 65), (65, 129), (129, 193), (193, 300)]
    }
    stats["prob"] = read("probability_stats")
    stats["exam"] = read("exam_scores")
    stats["audit"] = json.loads((OUT / "audit.json").read_text())
    (OUT / "summary.json").write_text(json.dumps(stats, indent=2))


if __name__ == "__main__":
    main()
