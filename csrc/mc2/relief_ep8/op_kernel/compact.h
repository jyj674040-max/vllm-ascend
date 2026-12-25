// SPDX-License-Identifier: Apache-2.0
#pragma once
#include "mc2/common/op_kernel/mc2_kernel_utils.h"

// Shared by the native dispatch and the single-device protocol replay.
namespace ReliefCompact {
using namespace AscendC;
using ReliefVF::I;
using ReliefVF::U;

constexpr int PLAN = 1120;
constexpr int RANKS = 8;
constexpr int WORDS = 40; // 32 physical replica counts followed by eight destination totals
constexpr int FLAGS = 8 * 144; // keep legacy acknowledgement addresses
constexpr int HIST = 1152;
constexpr int PACKET = 1344;
constexpr int RECEIVED = 1408;
constexpr int READY = 1728;
constexpr int ACK = 1792;
constexpr int STATE = 2304;
constexpr int PRIOR = 2496;
constexpr int IDS = 3072;

__simd_vf__ __aicore__ inline void pack(__ubuf__ int32_t* w)
{
    uint32_t slots = 32, local = 18, one = 1;
    auto active = Reg::UpdateMask<int32_t>(slots);
    auto group = Reg::UpdateMask<int32_t>(local);
    auto first = Reg::UpdateMask<int32_t>(one);
    U physical;
    Reg::LoadAlign(physical, reinterpret_cast<__ubuf__ uint32_t*>(w + 1024));
    I counts, lane;
    Reg::Gather(counts, w + HIST, physical, active);
    Reg::StoreAlign(w + PACKET, counts, active);
    Reg::Arange(lane, 0);
    for (uint32_t d = 0; d < RANKS; ++d) {
        U index, offset;
        I values, sum;
        Reg::Adds(index, reinterpret_cast<U&>(lane), d * 18u, group);
        Reg::Gather(values, w + HIST, index, group);
        Reg::Reduce<Reg::ReduceType::SUM>(sum, values, group);
        Reg::Duplicate(offset, d);
        Reg::Scatter(w + PACKET + 32, sum, offset, first);
    }
}

// Each lane retains its global count and prefix over lower source ranks.
// Solver edges only read the packed replica slots and rank totals.
__simd_vf__ __aicore__ inline void totals(__ubuf__ int32_t* w, uint32_t rank)
{
    uint32_t width = WORDS;
    auto mask = Reg::UpdateMask<int32_t>(width);
    U target;
    Reg::LoadAlign(target, reinterpret_cast<__ubuf__ uint32_t*>(w + 1056));
    I total, prior;
    Reg::Duplicate(total, 0);
    Reg::Duplicate(prior, 0);
    for (uint32_t src = 0; src < RANKS; ++src) {
        I packet;
        Reg::LoadAlign(packet, w + RECEIVED + src * WORDS);
        Reg::Add(total, total, packet, mask);
        if (src < rank) Reg::Add(prior, prior, packet, mask);
    }
    Reg::Scatter(w + STATE, total, target, mask);
    Reg::Scatter(w + PRIOR, prior, target, mask);
    Reg::LocalMemBar<Reg::MemType::VEC_STORE, Reg::MemType::VEC_LOAD>();
}

__aicore__ inline void exchange(LocalTensor<int32_t> w, int rank, int n,
                                GlobalTensor<int32_t>* windows, uint64_t* ticks)
{
    auto base = (__ubuf__ int32_t*)w.GetPhyAddr();
    auto flags = w[READY];
    auto ack = w[ACK];
    ticks[1] = GetSystemCycle();
    asc_vf_call<ReliefVF::histogram>(base + IDS, base + HIST, uint32_t(n));
    PipeBarrier<PIPE_V>();
    asc_vf_call<pack>(base);
    for (int i = 0; i < 8; ++i) ack.SetValue(i, 1);
    PipeBarrier<PIPE_ALL>();
    ticks[12] = GetSystemCycle();
    // Rotate destinations across ranks. Include local data in the contiguous
    // receive block, but no local doorbell is needed after MTE3 completion.
    for (int i = 1; i <= RANKS; ++i) {
        DataCopy(windows[(rank + i) % RANKS][rank * WORDS], w[PACKET], WORDS);
    }
    SyncFunc<HardEvent::MTE3_S>();
    for (int i = 1; i < RANKS; ++i) {
        DataCopy(windows[(rank + i) % RANKS][FLAGS + rank * 8], ack, 8);
    }
    SyncFunc<HardEvent::MTE3_S>();
    ticks[13] = GetSystemCycle();
    int ready;
    do {
        DataCopy(flags, windows[rank][FLAGS], RANKS * 8);
        SyncFunc<HardEvent::MTE2_S>();
        ready = 1;
        for (int r = 0; r < RANKS; ++r) {
            if (r != rank) ready &= flags.GetValue(8 * r);
        }
        SyncFunc<HardEvent::S_MTE2>();
    } while (ready != 1);
    ticks[14] = GetSystemCycle();
    DataCopy(w[RECEIVED], windows[rank], RANKS * WORDS);
    for (int r = 0; r < RANKS; ++r) flags.SetValue(8 * r, 0);
    SyncFunc<HardEvent::S_MTE3>();
    DataCopy(windows[rank][FLAGS], flags, RANKS * 8);
    PipeBarrier<PIPE_ALL>();
    ticks[15] = GetSystemCycle();
}

__aicore__ inline void remap(LocalTensor<int32_t> w, int rank, int n, uint64_t* ticks)
{
    auto base = (__ubuf__ int32_t*)w.GetPhyAddr();
    auto state = w[STATE];
    auto prior = w[PRIOR];
    asc_vf_call<totals>(base, uint32_t(rank));
    SyncFunc<HardEvent::V_S>();
    // Secondary slots are consecutive and sorted by logical expert.
    // Count lower physical slots once, before quotas are mutated.
    int carry = 0;
    for (int j = 0; j < 16; ++j) {
        int p = w.GetValue(976 + j);
        if (w.GetValue(432 + p) == p - 1) carry = 0;
        carry += state.GetValue(p - 1);
        prior.SetValue(p, prior.GetValue(p) + carry);
    }
    for (int j = 152; j < 168; ++j) state.SetValue(j, 0);
    SyncFunc<HardEvent::S_V>();
    ticks[8] = GetSystemCycle();
    asc_vf_call<ReliefVF::solve>(base + STATE, (__ubuf__ uint32_t*)(base + 720),
                                uint32_t(w.GetValue(992)), 2048);
    SyncFunc<HardEvent::V_S>();
    ticks[9] = GetSystemCycle();
    // Reuse each input slot's private UB start entry as a monotone cursor.
    // The offset is now relative to that cursor, including across zero quotas.
    for (int i = 0; i < n; ++i) {
        unsigned id = w.GetValue(IDS + i);
        if (id >= 144 || !w.GetValue(id)) continue;
        int p = w.GetValue(288 + id);
        int q = w.GetValue(432 + p);
        int pos = prior.GetValue(p);
        int limit = w.GetValue(576 + p);
        int start = q;
        while (q < limit && pos >= state.GetValue(q)) {
            pos -= state.GetValue(q++);
        }
        if (q != start) w.SetValue(432 + p, q);
        prior.SetValue(p, pos + 1);
        w.SetValue(IDS + i, w.GetValue(144 + q));
    }
}
} // namespace ReliefCompact
