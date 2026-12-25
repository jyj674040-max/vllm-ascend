# SPDX-License-Identifier: Apache-2.0
"""Offline EP8 audit. No communication or device operations."""

import json
import sys
from pathlib import Path

import numpy as np

run = Path(sys.argv[1]).resolve()
layout = np.array(json.loads((run / "placement8.json").read_text())["target"]["physical_to_logical_map"])
assert layout.shape == (48, 144)
root = run
(root / "metrics").mkdir(exist_ok=True)
plans = np.load(run / "plans.npy")


def reference(src, index):
    row = layout[index]
    plan = plans[index]
    slots = np.argsort(row, kind="stable")
    assert np.array_equal(slots, plan[144:288])
    flat = src.ravel()
    dst = flat.copy()
    state = np.bincount(flat, minlength=145)[slots]
    load = np.bincount(flat[flat < 144] // 18, minlength=8)
    pairs = []
    for color in plan[720:976].reshape(16, 4, 4)[: plan[992]]:
        used = set()
        for a, b, uu, vv in color.T:
            if a >= 144:
                continue
            u, v = slots[a] // 18, slots[b] // 18
            assert u != v and not used.intersection([u, v]) and (u, v) == (uu - 144, vv - 144)
            used.update([u, v])
            assert row[slots[a]] == row[slots[b]]
            pairs.append((a, b))
            delta = min(state[a], max(-state[b], int((load[u] - load[v]) / 2)))
            state[a] -= delta
            state[b] += delta
            load[u] -= delta
            load[v] += delta
    assert len(set(pairs)) == len(pairs) == 16
    for e in np.where(np.bincount(row) > 1)[0]:
        positions = np.flatnonzero(row[slots] == e)
        physical = slots[positions]
        indices = np.concatenate([np.flatnonzero(flat == x) for x in physical])
        dst[indices] = np.repeat(physical, state[positions])
    assert np.array_equal(np.r_[row, 128][dst], np.r_[row, 128][flat])
    return dst.reshape(src.shape)


raw = [dict(np.load(run / f"audit_{r}.npz")) for r in range(8)]


def get(k):
    return np.stack([i[k] for i in raw], axis=1)


valid = get("valid")
ids = np.where(valid[..., None], get("ids"), 144)
mapped = np.where(valid[..., None], get("mapped"), 144)
assert np.array_equal(np.stack([reference(i, j % 48) for j, i in enumerate(ids)]), mapped)


def counts(arr):
    return np.array([np.bincount(a.ravel(), minlength=145)[:144].reshape(8, 18) for a in arr])


before = counts(ids)
after = counts(mapped)
assert np.array_equal(after.cumsum(-1), get("counts"))
peak0 = before.sum(-1).max(-1)
peak1 = after.sum(-1).max(-1)
assert (peak1 <= peak0).all()
trace = get("trace")
t = trace[..., :12]
solver = t[:, :, 0, :]
send = t[:, :, 1:, :]
fixed = np.stack([np.r_[np.bincount(row)[row] == 1, False][x] for row, x in zip(layout[np.arange(len(ids)) % 48], ids)])
remote = fixed & (ids // 18 != np.arange(8)[None, :, None, None])
assert np.array_equal(remote.sum((-1, -2)), (send[:, :, :, 8] + send[:, :, :, 4]).sum(-1))
assert np.array_equal(fixed.sum((-1, -2)), t[:, :, :, 10].sum(-1))
assert np.array_equal(((ids < 144) & ~fixed).sum((-1, -2)), t[:, :, :, 11].sum(-1))
exchange = solver[:, :, 3] - solver[:, :, 1]
s = dict(
    exchange_median=float(np.median(exchange)),
    exchange_min_rank_median=float(np.median(exchange.min(1))),
    layers_per_rank=len(ids),
    rank_calls=int(solver.size // 12),
    valid=int((ids < 144).sum()),
    moves=int((mapped != ids).sum()),
    peak_before=int(peak0.sum()),
    peak_after=int(peak1.sum()),
    improved=int((peak1 < peak0).sum()),
    same=int((peak1 == peak0).sum()),
    fixed=int(fixed.sum()),
    fixed_remote=int(remote.sum()),
    replicated=int(((ids < 144) & ~fixed).sum()),
)
if trace.shape[-1] == 16:
    # Use intervals on each individual device. Cross-rank clocks need not agree.
    times = trace[:, :, 0, :]
    s["compact_cycles"] = {}
    for name, start, stop in [
        ("histogram_pack", 1, 12),
        ("publish", 12, 13),
        ("wait_ready", 13, 14),
        ("receive_clear", 14, 15),
        ("before_solve", 15, 3),
        ("mapping_publish", 4, 2),
        ("after_publish_to_send", 2, 5),
    ]:
        elapsed = times[:, :, stop] - times[:, :, start]
        assert np.all(elapsed >= 0)
        s["compact_cycles"][name] = {
            "p50": float(np.median(elapsed)),
            "p95": float(np.percentile(elapsed, 95)),
            "rank_p50": np.median(elapsed, axis=0).tolist(),
        }
s["color_histogram"] = np.bincount(plans[:, 992]).tolist()
s["replicated_fraction"] = s["replicated"] / s["valid"]
s["migration_fraction"] = s["moves"] / s["valid"]
for name, hist in [("before", before), ("after", after)]:
    loads = hist.sum(-1)
    s[name] = dict(
        cv=float((loads.std(1) / loads.mean(1)).mean()),
        peak_avg=float((loads.max(1) / loads.mean(1)).mean()),
        gap=float(np.ptp(loads, axis=1).mean()),
        peak=float(loads.max(1).mean()),
    )
np.savetxt(
    root / "metrics/rank_loads.csv",
    np.column_stack([np.arange(len(ids)), np.arange(len(ids)) % 48, before.sum(-1), after.sum(-1)]),
    fmt="%d",
    delimiter=",",
    comments="",
    header="call,layer," + ",".join(f"{k}_{i}" for k in ["before", "after"] for i in range(8)),
)
# Intersect AIV-0 intervals with the union of sender intervals on the SAME device only.
for name, i, j in [("distributed", 1, 2), ("quota_remap", 3, 4), ("quota_only", 8, 9)]:
    records = []
    for row, ss in zip(solver.reshape(-1, 12), send.reshape(-1, 63, 12)):
        ranges = sorted((int(a[lo]), int(a[h])) for a in ss for lo, h, c in [(0, 3, 4), (1, 2, 8)] if a[c] > 0)
        if not ranges:
            continue
        start, end = int(row[i]), int(row[j])
        assert end >= start
        prev = start
        overlap = duration = 0
        last = 0
        for a, b in ranges:
            assert b >= a
            duration += max(0, b - max(a, last))
            last = max(b, last)
            overlap += max(0, min(b, end) - max(a, prev))
            prev = max(prev, b)
        records.append((overlap, duration, end - start))
    x, y, z = np.array(records).T
    s[name] = dict(
        calls=len(x),
        nonzero=int((x > 0).sum()),
        frac_sender=float(x.sum() / y.sum()),
        frac_solve=float(x.sum() / z.sum()),
        median_cycles=float(np.median(z)),
        median_intersection=float(np.median(x)),
    )
print(json.dumps(s, indent=2))
(root / "metrics/audit.json").write_text(json.dumps(s, indent=2))
