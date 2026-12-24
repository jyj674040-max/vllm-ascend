# SPDX-License-Identifier: Apache-2.0
"""Use vLLM's installed EPLB planner, without reading evaluation prompts or routes."""

import hashlib
import inspect
import json
from pathlib import Path

import numpy as np
import torch
from vllm.distributed.eplb.policy.default import DefaultEplbPolicy, EplbStats

cal = Path.cwd()
data = json.loads((cal / "placement8.json").read_text())
old = np.array(data["target"]["physical_to_logical_map"])
phys = sum(np.load(cal / f"counts_{k}.npy") for k in range(8))
loads = np.array([np.bincount(row, weights=p, minlength=128) for row, p in zip(old, phys)], dtype=np.int64)
assert loads.shape == (48, 128) and loads.sum() == phys.sum()
np.save(cal / "logical.npy", loads)
stats = EplbStats(torch.from_numpy(loads), num_replicas=144, num_groups=1, num_nodes=1, num_gpus=8)
policy = DefaultEplbPolicy()
initial = policy.rebalance_experts(stats, torch.from_numpy(old)).cpu().numpy()
np.save(cal / "eplb_raw.npy", initial)
layout = initial.copy()
changes = []
# vLLM-Ascend static snapshots disallow two local slots for one logical expert.
# If necessary exchange a duplicate with the closest expected load on another card.
for layer, row in enumerate(layout):
    count = np.bincount(row, minlength=128)
    expect = loads[layer] / count
    assert count.max() <= 8 and count.min() >= 1
    for i, e in enumerate(row):
        r = i // 18
        if e not in row[r * 18 : i]:
            continue
        choices = [
            j
            for j, f in enumerate(row)
            if j // 18 != r and e not in row[j // 18 * 18 : j // 18 * 18 + 18] and f not in row[r * 18 : r * 18 + 18]
        ]
        j = min(choices, key=lambda j: (abs(expect[e] - expect[row[j]]), j))
        changes.append([layer, i, j, int(e), int(row[j])])
        row[i], row[j] = row[j], row[i]
    assert np.array_equal(count, np.bincount(row))
    assert all(len(set(v)) == 18 for v in row.reshape(8, 18))
data["target"]["physical_to_logical_map"] = layout.tolist()
(cal / "hot.json").write_text(json.dumps(data))
rep = np.array([np.bincount(row, minlength=128) for row in layout])
info = dict(
    algorithm=type(policy).__name__,
    policy_sha=hashlib.sha256(Path(inspect.getfile(type(policy))).read_bytes()).hexdigest(),
    routes=int(loads.sum()),
    swaps=changes,
    distinct_layers=len(np.unique(layout, axis=0)),
    distinct_replicated=(rep > 1).sum(1).tolist(),
    maximum_copies=int(rep.max()),
    copies_histogram=np.bincount(rep.ravel()).tolist(),
    calibration_coverage=float(loads[rep > 1].sum() / loads.sum()),
    original_coverage=float(loads[:, :16].sum() / loads.sum()),
)
(cal / "placement_stats.json").write_text(json.dumps(info, indent=2))
print(info)
