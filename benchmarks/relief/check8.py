# SPDX-License-Identifier: Apache-2.0
import json
import os
import runpy
from pathlib import Path

import numpy as np
import torch
import torch.distributed as dist
import torch_npu

r = int(os.environ["LOCAL_RANK"])
torch.npu.set_device(r)
dist.init_process_group("hccl")
group = dist.distributed_c10d._get_default_group()
name = group._get_backend(torch.device("npu")).get_hccl_comm_name(r)


def dispatch(x, ids):
    return torch_npu.npu_moe_distribute_dispatch_v2(
        x=x,
        expert_ids=ids,
        expert_shard_type=0,
        shared_expert_rank_num=0,
        moe_expert_num=144,
        global_bs=0,
        expert_token_nums_type=0,
        quant_mode=0,
        group_ep=name,
        ep_world_size=8,
        ep_rank_id=r,
        tp_world_size=1,
        tp_rank_id=0,
        group_tp=name,
        comm_alg="",
        x_active_mask=mask,
    )


def combine(x, ids, w, out):
    return torch_npu.npu_moe_distribute_combine_v2(
        expand_x=x,
        expert_ids=ids,
        expert_scales=w,
        expert_shard_type=0,
        shared_expert_rank_num=0,
        moe_expert_num=144,
        global_bs=0,
        ep_send_counts=out[4],
        group_ep=name,
        ep_world_size=8,
        ep_rank_id=r,
        tp_world_size=1,
        tp_rank_id=0,
        group_tp=name,
        comm_alg="",
        x_active_mask=mask,
        assist_info_for_combine=out[2],
        tp_send_counts=out[5],
        expand_scales=out[6],
    )


ns = runpy.run_path("vllm_ascend/ops/fused_moe/relief/native8.py")

hp = runpy.run_path("vllm_ascend/ops/fused_moe/relief/hotplan.py")
layouts = np.array(
    json.loads(Path("benchmarks/relief/configs/placement8.json").read_text())["target"]["physical_to_logical_map"]
)


def project(out):
    counts = out[3].cpu().numpy()
    scale = np.repeat(layout[18 * r : 18 * r + 18] + 1, np.diff(np.r_[0, counts]))
    z = torch.zeros_like(out[0])
    z[: len(scale)] = out[0][: len(scale)] * torch.tensor(scale[:, None], dtype=z.dtype).npu()
    return z


for step, n in enumerate([8, 1, 2, 4, 7, 9, 16, 32, 8, 1, 8, 1, 4, 3, 7, 8, 1, 8, 8, 64] + [8, 4, 8, 16] * 7):
    torch.manual_seed(step)
    data = torch.randn(8, n, 2048, dtype=torch.bfloat16)
    x = data[r].npu()
    logical = torch.rand(8, n, 128).topk(8).indices.numpy()
    layout = layouts[step]
    plan = torch.from_numpy(hp["plan_cpu"](layout)).npu()
    sizes = np.bincount(layout)
    if step >= 20:
        logical = torch.rand(8, n, 128).mul_(torch.from_numpy(sizes**3)).topk(8).indices.numpy()
    slots = layout.argsort(kind="stable")
    copy = np.random.default_rng(step).integers(sizes[logical])
    ids_cpu = slots[(sizes.cumsum() - sizes)[logical] + copy].astype("int32")
    ids = torch.from_numpy(ids_cpu[r].copy()).npu()
    total = 8 * n if step < 11 else 1 + (step * 7) % (8 * n)
    active = np.arange(8 * n).reshape(8, n) < total
    mask = torch.from_numpy(active[r]).npu()
    ids_cpu[~active] = 144
    ref = hp["reference"](ids_cpu, layout)
    w = torch.randn(n, 8).softmax(-1).npu()
    out = dispatch(x, ids)
    y = combine(project(out), ids, w, out)
    torch.npu.synchronize()
    if r == 0:
        print(f"NATIVE {step} {n} {out[3].tolist()}")
    for mode in [0, 2, 1, 4, 5, 7, 6]:
        z, aux, cnt, ep, mapped, trace = ns["launch"](x, ids, name, r, mode, mask, plan)
        torch.npu.synchronize()
        print(f"LAUNCH rank={r} step={step} mode={mode} cnt={cnt[-1].item()}")
        gold = ref if mode else ids_cpu
        assert np.array_equal(mapped.cpu().numpy()[active[r]], gold[r][active[r]]), (r, step, mapped, gold[r])
        assert np.array_equal(
            cnt.cpu().numpy(), np.bincount(gold.flatten(), minlength=144)[r * 18 : r * 18 + 18].cumsum()
        ), (r, step, cnt)
        arr = (z, out[1], aux, cnt, ep, out[5], out[6])
        val = combine(project(arr), mapped, w, arr)
        assert torch.equal(val[: sum(active[r])], y[: sum(active[r])]), (r, step, mode, (val - y).abs().max())
        if mode == 6:
            assert trace.numel() == 0
        if mode in (5, 7):
            stamps = trace[0].cpu().numpy()[[1, 12, 13, 14, 15, 3, 8, 9, 4, 2]]
            assert (np.diff(stamps) >= 0).all(), stamps
        if mode in (1, 2, 5, 7):
            times = trace.cpu().numpy()
            a, b = times[0, 8:10]
            hit = any(row[8] > 0 and min(b, row[2]) > max(a, row[1]) for row in times[1:])
            print(f"WINDOW rank={r} step={step} mode={mode} overlap={int(hit)}")
            assert trace[:, 7].sum().item() == sum(active[r]) * 8
            if r == 0:
                print(f"TRACE {mode} {trace[0].tolist()} {trace[:, 10:].sum(0).tolist()}")
        print(f"PASS rank={r} step={step} mode={mode} n={n} moves={int((ref[r] != ids_cpu[r]).sum())}")
dist.destroy_process_group()
