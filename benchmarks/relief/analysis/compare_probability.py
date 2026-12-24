# SPDX-License-Identifier: Apache-2.0
import json
import math
from pathlib import Path

records = list(map(json.loads, Path("probability.jsonl").read_text().splitlines()))
assert len(records) == 10
pairs = {(r["batch"], r["mode"]): r for r in records}
requests = tokens = same_ids = same_set = same_top = entries = 0
max_error = 0.0
for j in [1, 10, 38, 40, 41]:
    a = pairs[j, "default"]
    b = pairs[j, "fast"]
    assert len(a["responses"]) == len(b["responses"]) == (7 if j == 41 else 32)
    assert all(w[1].get("calls", 0) > 0 for w in b["workers"]) and all("calls" not in w[1] for w in a["workers"])
    for x, y in zip(a["responses"], b["responses"]):
        requests += 1
        assert len(x["ids"]) == len(y["ids"]) == len(x["top"]) == len(y["top"]) == 8
        same_ids += int(x["ids"] == y["ids"])
        for r, s in zip(x["top"], y["top"]):
            tokens += 1
            assert len(s) == len(r) == 5
            same_top += int(r == s)
            baseline = {k: v for k, v, _ in r}
            optimized = {k: v for k, v, _ in s}
            same_set += int(baseline.keys() == optimized.keys())
            for k in baseline.keys() & optimized.keys():
                assert math.isfinite(baseline[k]) and math.isfinite(optimized[k])
                max_error = max(max_error, abs(baseline[k] - optimized[k]))
                entries += 1
result = dict(
    requests=requests,
    same_ids=same_ids,
    tokens=tokens,
    same_set=same_set,
    same_top=same_top,
    entries=entries,
    max_error=max_error,
)
print(result)
Path("probability_stats.json").write_text(json.dumps(result, indent=2))
