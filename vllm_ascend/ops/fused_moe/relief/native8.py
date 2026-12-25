# SPDX-License-Identifier: Apache-2.0
"""Single-process-per-rank EP8. Bound to CANN 9.3 on Ascend950DT."""

import ctypes as c
import runpy
from collections import Counter
from functools import lru_cache
from pathlib import Path

import numpy as np
import torch
import torch_npu

plan_cpu = runpy.run_path(str(Path(__file__).with_name("hotplan.py")))["plan_cpu"]
plans = None
calib = []


@lru_cache(None)
def buffers(group, rank):
    # Same entry, op name and UB_MEM protocol as aclnnMoeDistributeDispatchV4.
    # Copy only the POD prefix used by Mc2MoeContextHolder. The original HCCL
    # domain owns all peer windows and must stay alive until the last combine.
    torch.ops.load_library(str(Path(__file__).resolve().parents[3] / "_relief_ops/dispatch8.so"))
    lib = c.CDLL("libopapi_transformer.so")
    api = lib._ZN8Mc2Aclnn10Mc2Context19GetMc2ContextTensorEPKcS2_RmRP9aclTensor12CommProtocol
    nn = c.CDLL("libnnopbase.so")
    get = nn._ZNK9aclTensor14GetStorageAddrEv
    get.restype = c.c_void_p
    ctx = c.c_void_p()
    sz = c.c_uint64()
    torch.npu.synchronize()
    ret = api(group.encode(), b"moe_distribute_v2", c.byref(sz), c.byref(ctx), 6)
    if ret or not ctx.value:
        raise RuntimeError(f"GetMc2ContextTensor failed {ret}")
    try:
        head = (c.c_uint64 * 10)()
        status = c.CDLL("libascendcl.so").aclrtMemcpy(head, 80, c.c_void_p(get(ctx)), 80, 2)
        if status or head[0] != (8 << 32) | rank or not all(head[2:]) or len(set(head[2:])) != 8:
            raise RuntimeError("Unexpected CANN MC2 context, require EP8 UB_MEM in one domain")
        header = torch.frombuffer(bytearray(head), dtype=torch.int32).npu()
    finally:
        nn.aclDestroyTensor(ctx)
    print(f"NATIVE_CONTEXT rank={rank} peers=8 size={sz.value}", flush=True)
    return header, torch.empty(4194304, dtype=torch.int32, device="npu"), sz.value


def launch(x, ids, group, rank, mode, mask, plan):
    ctx, ws, size = buffers(group, rank)
    return torch.ops.relief_ep8.dispatch(x, ids, ctx, plan, ws, rank, x.shape[0], mode, size, 64, mask)


mode = "init"
stats = Counter()
samples = []


@lru_cache(None)
def dummy(n, rank):
    return (
        torch.empty(n * 64, dtype=torch.float32, device="npu"),
        torch.empty(1, dtype=torch.int32, device="npu"),
        torch.empty(n * 64, dtype=torch.float32, device="npu"),
    )


def prepare(rows, ep_size):
    """Pack the same validated static rows that the loader uses for the weights."""
    global mode, plans
    if ep_size != 8 or len(rows) != 48:
        raise ValueError("Relief requires 48 layers and eight ranks")
    host = np.stack([plan_cpu(row) for row in rows])
    plans = list(torch.from_numpy(host).npu().unbind(0))
    stats.clear()
    samples.clear()
    calib.clear()
    mode = "init"


def switch(name):
    global mode
    if plans is None:
        raise RuntimeError("Enable relief_passes=1 and load a static placement first")
    if name not in ("calibrate", "default", "legacy", "fast", "audit", "serial", "parallel"):
        raise ValueError(name)
    if calib:
        result = torch.stack(calib).cpu().numpy().reshape(-1, 48, 18)
        calib.clear()
        stats["profile"] = np.diff(result, axis=-1, prepend=0).sum(0).tolist()
        stats["steps"] = len(result)
    if name == "audit" and torch.npu.current_device() == 0:
        np.save("plans.npy", torch.stack(plans).cpu().numpy())
    if samples:
        rank = torch.npu.current_device()

        def padded(col):
            width = max(map(len, col))
            return np.stack([np.pad(x.cpu().numpy(), [(0, width - len(x))] + [(0, 0)] * (x.ndim - 1)) for x in col])

        np.savez_compressed(
            f"audit_{rank}.npz",
            **{k: padded(col) for k, col in zip(("ids", "mapped", "valid", "counts", "trace"), zip(*samples))},
        )
        samples.clear()
    mode = name
    prev = dict(stats)
    stats.clear()
    return [len(plans), prev]


def dispatch(kw, layer):
    x, ids, rank = kw["x"], kw["expert_ids"], kw["ep_rank_id"]
    n = len(x)
    if mode != "init":
        assert layer == stats["layers"] % 48, (layer, stats["layers"])
        stats["layers"] += 1
    stats[str(n)] += 1
    if mode == "calibrate":
        assert kw["expert_token_nums_type"] == 0
        out = torch_npu.npu_moe_distribute_dispatch_v2(**kw)
        calib.append(out[3])
        return out, ids
    if mode in ("default", "init"):
        stats["native"] += 1
        return torch_npu.npu_moe_distribute_dispatch_v2(**kw), ids
    assert kw["ep_world_size"] == 8 and kw["moe_expert_num"] == 144 and kw["quant_mode"] == 0
    assert kw["expert_token_nums_type"] == 0 and kw["global_bs"] in (0, 8 * n)
    assert not kw["comm_alg"] and 1 <= n <= 64
    mask = kw.get("x_active_mask")
    stats["calls"] += 1
    variant = {"legacy": 4, "audit": 5, "fast": 6, "serial": 7, "parallel": 5}[mode]
    z, aux, cnt, ep, mapped, trace = launch(x, ids, kw["group_ep"], rank, variant, mask, plans[layer])
    if mode == "audit":
        valid = mask.clone() if mask is not None else torch.ones(n, dtype=torch.bool, device=x.device)
        samples.append((ids, mapped, valid, cnt, trace))
    scale, tp, expand = dummy(n, rank)
    return (z, scale, aux, cnt, ep, tp, expand), mapped
