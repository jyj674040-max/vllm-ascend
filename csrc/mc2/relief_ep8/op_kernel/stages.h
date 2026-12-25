// Included in Mc2Kernel::MoeDistributeDispatchV2. The original status protocol,
// local copy and combine triples are shared with the unmodified A5 path.
public:
    __aicore__ inline void ConfigureRelief(GM_ADDR plan, GM_ADDR mapped, GM_ADDR cycles, int mode, TBuf<>& buf)
    {
        reliefMode_ = mode;
        reliefPlan_.SetGlobalBuffer((__gm__ int32_t*)plan);
        mapped_.SetGlobalBuffer((__gm__ int32_t*)mapped);
        if (mode) {
            if (mode != 6) trace_.SetGlobalBuffer((__gm__ int64_t*)cycles + (mode >= 5 ? 16 : 12)*aivId_);
            planLocal_ = buf.Get<int32_t>();
        }
    }
private:
    int reliefMode_{0};
    int phase_{0};
    // Legacy UB word offsets: 0..1023 plan, 1024..2175 eight histograms, 2176..2247
    // flags, 2304..2471 quotas/loads, 2496..2639 cursors, 3072..5119 IDs.
    LocalTensor<int32_t> planLocal_;
    GlobalTensor<int32_t> reliefPlan_, mapped_;
    GlobalTensor<int64_t> trace_;
    uint64_t ticks_[16]{};
    __aicore__ inline void SolveAndRemap(int n,int rank) {
        auto w=planLocal_;
        auto state=w[2304];
        auto prior=w[2496];
        asc_vf_call<ReliefVF::totals>((__ubuf__ int32_t*)w.GetPhyAddr(),uint32_t(rank));
        SyncFunc<AscendC::HardEvent::V_S>();

        // Prefix within each logical expert, in stable physical slot order.
        for(int j=0;j<16;j++) {
            int second=w.GetValue(976+j);
            int carry=0;
            for (int k=w.GetValue(432+second);k<second;k++) carry+=state.GetValue(k);
            prior.SetValue(second,prior.GetValue(second)+carry);
        }
        SyncFunc<AscendC::HardEvent::S_V>();
        // Each inactive vector lane has four distinct zero scratch words.
        for (int j=152;j<168;j++) state.SetValue(j,0);
        SyncFunc<AscendC::HardEvent::S_V>();
        ticks_[8]=GetSystemCycle();
        asc_vf_call<ReliefVF::solve>((__ubuf__ int32_t*)state.GetPhyAddr(),
            (__ubuf__ uint32_t*)w[720].GetPhyAddr(),uint32_t(w.GetValue(992)),2048);
        SyncFunc<AscendC::HardEvent::V_S>();
        ticks_[9]=GetSystemCycle();
        for(int i=0;i<n;i++) {
            unsigned id=w.GetValue(3072+i);
            if(id>=144 || w.GetValue(id)==0)continue;
            int p=w.GetValue(288+id);
            int pos=prior.GetValue(p);
            prior.SetValue(p,pos+1);
            int q=w.GetValue(432+p);
            while(q<w.GetValue(576+p) && pos>=state.GetValue(q)) {pos-=state.GetValue(q);q++;}
            w.SetValue(3072+i,w.GetValue(144+q));
        }
    }

    // EP8 uses [0,4608) in each 384 KiB status bank for dispatch and
    // [64 KiB,...) for combine. Reserve [32 KiB,37 KiB) for histograms.
    __aicore__ inline void ExchangeCounts()
    {
        constexpr int S=144, R=8, OFF=32768;
        if (reliefMode_ >= 5) {
            GlobalTensor<int32_t> windows[R];
            for (int d = 0; d < R; ++d) {
                windows[d].SetGlobalBuffer((__gm__ int32_t*)(GetWindStateAddrByRankId(d) + OFF));
            }
            ReliefCompact::exchange(planLocal_, epRankId_, sendToMoeExpTokenCnt_, windows, ticks_);
            return;
        }
        auto temp=planLocal_[1024];
        auto workIds=planLocal_[3072];

        auto hist=temp[0];
        auto flags=temp[R*S];
        auto ack=temp[R*S+R*8];

        ticks_[1]=GetSystemCycle();
        asc_vf_call<ReliefVF::histogram>((__ubuf__ int32_t*)workIds.GetPhyAddr(),
            (__ubuf__ int32_t*)hist.GetPhyAddr(),uint32_t(sendToMoeExpTokenCnt_));
        PipeBarrier<PIPE_ALL>();
        // The flag is released after all histogram writes are complete.
        GlobalTensor<int32_t> remote[R];
        for (int d=0;d<R;d++) {
            remote[d].SetGlobalBuffer((__gm__ int32_t*)(GetWindStateAddrByRankId(d)+OFF));
            DataCopy(remote[d][S*epRankId_],hist,S);
        }
        SyncFunc<AscendC::HardEvent::MTE3_S>();
        for (int i=0;i<8;i++) ack.SetValue(i,1);
        SyncFunc<AscendC::HardEvent::S_MTE3>();
        for (int d=0;d<R;d++) DataCopy(remote[d][R*S+8*epRankId_],ack,8);
        SyncFunc<AscendC::HardEvent::MTE3_S>();
        int ready=0;
        do {
            DataCopy(flags,remote[epRankId_][R*S],R*8);
            SyncFunc<AscendC::HardEvent::MTE2_S>();
            ready=1; for (int r=0;r<R;r++) ready&=flags.GetValue(8*r);
            SyncFunc<AscendC::HardEvent::S_MTE2>();
        } while (ready!=1);
        DataCopy(hist,remote[epRankId_],R*S);
        SyncFunc<AscendC::HardEvent::MTE2_S>();
        for (int r=0;r<R;r++) flags.SetValue(8*r,0);
        SyncFunc<AscendC::HardEvent::S_MTE3>();
        DataCopy(remote[epRankId_][R*S],flags,R*8);
        PipeBarrier<PIPE_ALL>();
    }

    __aicore__ inline void SolveAndPublish()
    {
        auto workIds=planLocal_[3072];
        ticks_[3]=GetSystemCycle();
        if (reliefMode_ >= 5) {
            ReliefCompact::remap(planLocal_, epRankId_, sendToMoeExpTokenCnt_, ticks_);
        } else {
            SolveAndRemap(sendToMoeExpTokenCnt_,epRankId_);
        }
        PipeBarrier<PIPE_ALL>();
        ticks_[4]=GetSystemCycle();
        DataCopy(mapped_,workIds,expertIdsCnt_);
        SyncFunc<AscendC::HardEvent::MTE3_S>();
        ticks_[2]=GetSystemCycle();
    }

    // First half of each token is independent of all other tokens.
    // Distribute both halves by token to coalesce reads of each 4 KiB row.
    // SendToMoeExpertLoop filters replicated IDs in both waves.
    __aicore__ inline void FixedSend(bool first)
    {
        if (aivId_==0) return;
        phase_=1;
        uint32_t lane=aivId_-1;
        uint32_t start=first ? 0 : 4;
        if (first) ticks_[0]=GetSystemCycle();
        else ticks_[1]=GetSystemCycle();
        for (uint32_t row=lane; row<activeMaskBsCnt_; row+=aivNum_-1) {
            uint32_t lo=row*8+start;
            SendToMoeExpertLoop(lo,lo+4,false);
        }
        PipeBarrier<PIPE_ALL>();
        if (first) {
            ticks_[3]=GetSystemCycle();
            ticks_[4]=ticks_[8];
            ticks_[8]=0;
        } else {
            ticks_[2]=GetSystemCycle();
            ticks_[10]=ticks_[7];
        }
    }

    __aicore__ inline void StagedDispatch()
    {
        activeMaskBsCnt_=axisBS_;
        sendToMoeExpTokenCnt_=expertIdsCnt_;
        if (isTokenMaskFlag_) TokenActiveMaskCal();
        int planWords = reliefMode_ >= 5 ? ReliefCompact::PLAN : 1024;
        DataCopy(planLocal_, reliefPlan_, aivId_ == 0 ? planWords : 144);
        if (aivId_==0) DataCopy(planLocal_[3072],expertIdsGMTensor_,expertIdsCnt_);
        else if (reliefMode_!=3) DataCopy(expertIdsTensor_,expertIdsGMTensor_,expertIdsCnt_);
        PipeBarrier<PIPE_ALL>();
        ticks_[0]=GetSystemCycle();
        // Fixed routes read only the original IDs. In compact parallel mode
        // both waves can proceed independently of the counter and solver.
        bool independent = reliefMode_ == 5 || reliefMode_ == 6;
        if (aivId_ == 0) ExchangeCounts();
        else if (reliefMode_ != 3) FixedSend(true);
        if (!independent) {
            PipeBarrier<PIPE_ALL>();
            SyncAll<true>();
        }
        if (reliefMode_ == 1 || reliefMode_ == 7) {
            FixedSend(false);
            SyncAll<true>();
        }
        if (aivId_ == 0) SolveAndPublish();
        else if (independent || reliefMode_ == 2 || reliefMode_ == 4) FixedSend(false);
        // Publish mapped IDs only after fixed sends and the GM write finish.
        PipeBarrier<PIPE_ALL>();
        SyncAll<true>();
        DataCopy(expertIdsTensor_,mapped_,expertIdsCnt_);
        PipeBarrier<PIPE_ALL>();
        phase_=(reliefMode_==3) ? 0 : 2;
        ticks_[5]=GetSystemCycle();
        SendToMoeExpert();
        PipeBarrier<PIPE_ALL>();
        ticks_[6]=GetSystemCycle();
        ticks_[11]=ticks_[7]-ticks_[10];
        if (reliefMode_ == 4 || reliefMode_ == 6) return;
        int width = reliefMode_ >= 5 ? 16 : 12;
        auto t=gatherMaskTBuf_.template Get<int64_t>();
        for (int j=0;j<width;j++) t.SetValue(j,ticks_[j]);
        SyncFunc<AscendC::HardEvent::S_MTE3>();
        DataCopy(trace_,t,width);
        SyncFunc<AscendC::HardEvent::MTE3_S>();
    }
