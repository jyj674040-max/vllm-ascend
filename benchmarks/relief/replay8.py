# SPDX-License-Identifier: Apache-2.0
"""Replay eight sources on one Ascend device, without HCCL or a model."""

import argparse
import ctypes
import json
import runpy
from pathlib import Path

import numpy as np
import torch
import torch_npu  # noqa: F401

ROOT = Path(__file__).resolve().parents[2]


def replay(lib, hp, layouts, ids, lengths, expected=None):
    cases, ranks, rows, k = ids.shape
    assert (ranks, k) == (8, 8) and 1 <= rows <= 64
    assert layouts.shape == (cases, 144) and lengths.shape == (cases, 8)
    assert (lengths >= 0).all() and (lengths <= rows).all()
    active = np.arange(rows) < lengths[..., None]
    assert ((ids[active] >= 0) & (ids[active] < 144)).all()
    plans = np.stack([hp["plan_cpu"](row) for row in layouts])
    masked = np.where(active[..., None], ids, 144)
    ref = np.stack([hp["reference"](x, layout) for x, layout in zip(masked, layouts)])
    if expected is not None:
        np.testing.assert_array_equal(ref[active], expected[active])
    x, n, plan = [torch.from_numpy(np.ascontiguousarray(a, dtype=np.int32)).npu() for a in (ids, lengths * k, plans)]
    workspace = torch.zeros((8, 1216), dtype=torch.int32, device="npu")
    out = torch.empty_like(x)
    torch.npu.synchronize()
    run = lib.replay_run
    run.argtypes = [ctypes.c_void_p] * 6 + [ctypes.c_int] * 2
    run.restype = None
    run(
        torch.npu.current_stream(),
        x.data_ptr(),
        n.data_ptr(),
        plan.data_ptr(),
        workspace.data_ptr(),
        out.data_ptr(),
        cases,
        rows * k,
    )
    torch.npu.synchronize()
    result = out.cpu().numpy()
    np.testing.assert_array_equal(result, np.where(active[..., None], ref, ids))
    # All destinations must see the same final eight packets and cleared flags.
    window = workspace.cpu().numpy()
    np.testing.assert_array_equal(window[:, 1152::8], 0)
    hist = np.stack([np.bincount(x.ravel(), minlength=145)[:144] for x in masked[-1]])
    packet = np.column_stack((hist[:, plans[-1, 1024:1056]], hist.reshape(8, 8, 18).sum(-1)))
    np.testing.assert_array_equal(window[:, :320], np.tile(packet.reshape(1, -1), (8, 1)))
    print(f"PASS cases={cases} width={rows} routes={int(active.sum()) * k} moves={(result != ids).sum()}", flush=True)


def history(lib, hp, folder):
    layout = np.array(json.loads((folder / "placement8.json").read_text())["target"]["physical_to_logical_map"])
    shards = [np.load(folder / f"audit_{r}.npz") for r in range(8)]
    ids, valid, mapped = (np.stack([s[key] for s in shards], axis=1) for key in ("ids", "valid", "mapped"))
    lengths = valid.sum(-1)
    np.testing.assert_array_equal(valid, np.arange(ids.shape[2]) < lengths[..., None])
    print(folder, flush=True)
    replay(lib, hp, layout[np.arange(len(ids)) % len(layout)], ids, lengths, mapped)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--library", type=Path, default=ROOT / "build/ep8/replay8.so")
    parser.add_argument("--audit", type=Path, action="append", default=[])
    args = parser.parse_args()
    hp = runpy.run_path(str(ROOT / "vllm_ascend/ops/fused_moe/relief/hotplan.py"))
    lib = ctypes.CDLL(str(args.library.resolve()))
    path = ROOT / "benchmarks/relief/configs/placement8.json"
    layouts = np.array(json.loads(path.read_text())["target"]["physical_to_logical_map"])
    rng = np.random.default_rng(87373)
    for rows in (1, 4, 7, 16, 32, 64):
        ids = rng.integers(144, size=(len(layouts), 8, rows, 8), dtype=np.int32)
        lengths = rng.integers(rows + 1, size=(len(layouts), 8))
        lengths[0] = 0
        lengths[1:5] = rows
        for j, row in enumerate(layouts):
            hot = np.flatnonzero(np.bincount(row)[row] > 1)
            if j == 1:
                ids[j] = hot[0]
            elif j == 2:
                ids[j] = hot[-1]
            elif j == 3:
                ids[j] = np.flatnonzero(np.bincount(row)[row] == 1)[0]
            elif j % 2 == 0:
                ids[j] = rng.choice(hot, size=ids[j].shape)
        replay(lib, hp, layouts, ids, lengths)
    # Two full eight-way stars, plus two extra copies. Rotate the physical
    # slots and include repeated IDs to cross several empty quotas per cursor.
    star = np.arange(128).reshape(8, 16)
    star[0, 0], star[0, 1] = 16, 17
    star = np.column_stack((np.tile([0, 1], (8, 1)), star)).ravel()
    shuffled = np.stack([rng.permutation(star.reshape(8, 18), axis=0).ravel() for _ in range(16)])
    ids = np.stack([rng.choice(np.flatnonzero(row < 2), (8, 64, 8)) for row in shuffled])
    lengths = rng.integers(65, size=(len(shuffled), 8))
    lengths[-1] = 64
    replay(lib, hp, shuffled, ids, lengths)
    for folder in args.audit:
        history(lib, hp, folder)


if __name__ == "__main__":
    main()
