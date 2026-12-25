# SPDX-License-Identifier: Apache-2.0
"""One EP8 static map per layer. The first packed copy anchors the transfer star."""

import numpy as np


def plan_cpu(layout):
    layout = np.asarray(layout)
    assert layout.shape == (144,) and set(layout.tolist()) == set(range(128))
    assert all(len(set(x)) == 18 for x in layout.reshape(8, 18))
    slots = np.argsort(layout, kind="stable")
    inv = slots.argsort()
    sizes = np.bincount(layout)
    end = sizes.cumsum()
    start = end - sizes
    colors = []
    used = []
    extra = []
    for first, stop in zip(start, end):
        u = slots[first] // 18
        for second in range(first + 1, stop):
            v = slots[second] // 18
            assert u != v
            c = next((i for i, s in enumerate(used) if u not in s and v not in s), len(used))
            if c == len(used):
                used.append(set())
                colors.append([])
            used[c].update((u, v))
            colors[c].append([first, second, 144 + u, 144 + v])
            extra.append(second)
    assert len(extra) == 16 and 4 <= len(colors) <= 16
    plan = np.zeros(1120, dtype=np.int32)
    plan[:720] = np.r_[sizes[layout] > 1, slots, inv, start[layout[slots]], end[layout[slots]]]
    groups = plan[720:976].reshape(16, 4, 4)
    groups[:] = np.arange(152, 168).reshape(4, 4)
    for c, rows in enumerate(colors):
        groups[c, :, : len(rows)] = np.array(rows).T
    plan[976:992] = extra
    plan[992] = len(colors)
    # At most 32 physical slots belong to replicated experts. Fill the unused
    # lanes with distinct singleton slots so vector scatters never alias.
    hot = np.flatnonzero(sizes[layout] > 1)
    cold = np.flatnonzero(sizes[layout] == 1)
    physical = np.r_[hot, cold[: 32 - len(hot)]]
    plan[1024:1056] = physical
    plan[1056:1096] = np.r_[inv[physical], 144 + np.arange(8)]
    return plan


def reference(shards, layout):
    plan = plan_cpu(layout)
    slots, inv = plan[144:288], plan[288:432]
    ids = np.concatenate(shards).reshape(-1)
    active = ids < 144
    p = inv[ids[active]]
    count = np.bincount(p, minlength=144)
    state = np.r_[count, count[inv].reshape(8, 18).sum(1)]
    for row in plan[720:976].reshape(16, 4, 4)[: plan[992]]:
        for a, b, u, v in row.T:
            if a >= 144:
                continue
            d = min(state[a], max(-state[b], int((state[u] - state[v]) / 2)))
            state[[a, b, u, v]] += [-d, d, -d, d]
    out = ids.copy()
    out[np.flatnonzero(active)[np.argsort(p, kind="stable")]] = np.repeat(slots, state[:144])
    return out.reshape(8, -1, 8)
