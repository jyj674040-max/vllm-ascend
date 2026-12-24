# SPDX-License-Identifier: Apache-2.0
import json
import random
from collections import Counter
from pathlib import Path

from score import data, parse

rows = list(map(json.loads, Path("exam.jsonl").read_text().splitlines()))

order = list(range(1319))
random.Random(739).shuffle(order)
assert len(rows) in (264, 528, 792, 1056, 1319)
assert [r["row"] for r in rows] == order[: len(rows)] and all(r["batch"] == i // 264 for i, r in enumerate(rows))
stats = Counter()
for r in rows:
    target = parse(data[r["row"]]["answer"].rsplit("####", 1)[1])
    assert target is not None
    stats["total"] += 1
    stats["same_tokens"] += int(r["default"]["ids"] == r["fast"]["ids"])
    for key in ("text", "stop"):
        stats["same_" + key] += int(r["default"][key] == r["fast"][key])
    for m in ("default", "fast"):
        text = r[m]["text"].strip()
        answer = parse(text.rsplit("####", 1)[1]) if "####" in text else None
        stats[m + "_correct"] += int(answer == target)
        stats[m + "_unparsed"] += int(answer is None)
        stats[m + "_truncated"] += int(r[m]["stop"] == "length")
        stats[m + "_tokens"] += len(r[m]["ids"])
print(stats)
Path("exam_scores.json").write_text(json.dumps(dict(stats), indent=2))
