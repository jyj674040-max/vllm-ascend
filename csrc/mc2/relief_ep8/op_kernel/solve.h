namespace ReliefVF {
using namespace AscendC;
using I=Reg::RegTensor<int32_t>;
using U=Reg::RegTensor<uint32_t>;

// IDs are physical slots. Count one byte per valid int32 and widen the
// three occupied 64-bin groups. At most 2048 assignments per shard.
__simd_vf__ __aicore__ inline void histogram(__ubuf__ int32_t* ids, __ubuf__ int32_t* out,uint32_t n)
{
    using H=Reg::RegTensor<uint16_t>;
    using B=Reg::RegTensor<uint8_t>;
    H low,high,zero,p,q;
    Reg::Duplicate(zero,uint16_t(0));
    Reg::Duplicate(low,uint16_t(0));
    Reg::Duplicate(high,uint16_t(0));
    uint32_t remain=n;
    for(uint32_t i=0;i<n;i+=64) {
        I id;
        Reg::LoadAlign(id,ids+i);
        auto active=Reg::UpdateMask<uint32_t>(remain);
        Reg::MaskReg valid;
        Reg::Compares<uint32_t,CMPMODE::LT>(valid,reinterpret_cast<U&>(id),144u,active);
        Reg::Histograms<uint8_t,uint16_t,Reg::HistogramsBinType::BIN0,Reg::HistogramsType::FREQUENCY>(
            low,reinterpret_cast<B&>(id),valid);
        Reg::Histograms<uint8_t,uint16_t,Reg::HistogramsBinType::BIN1,Reg::HistogramsType::FREQUENCY>(
            high,reinterpret_cast<B&>(id),valid);
    }
    auto all=Reg::CreateMask<int32_t>();
    Reg::Interleave(p,q,low,zero);
    Reg::StoreAlign(out,reinterpret_cast<I&>(p),all);
    Reg::StoreAlign(out+64,reinterpret_cast<I&>(q),all);
    Reg::Interleave(p,q,high,zero);
    uint32_t tail=16;
    auto last=Reg::UpdateMask<int32_t>(tail);
    Reg::StoreAlign(out+128,reinterpret_cast<I&>(p),last);
}

// Each row covers 18 local physical experts. Scatter their totals and
// the prefix over source ranks into the packed order used by Relief.
__simd_vf__ __aicore__ inline void totals(__ubuf__ int32_t* w, uint32_t rank)
{
    uint32_t n=18, one=1;
    auto mask=Reg::UpdateMask<int32_t>(n);
    auto first=Reg::UpdateMask<int32_t>(one);
    I lane;
    Reg::Arange(lane,0);
    for(uint32_t dst=0;dst<8;dst++) {
        U index,packed;
        I total,before,value,sum;
        Reg::Adds(index,reinterpret_cast<U&>(lane),dst*18u,mask);
        Reg::Gather(packed,(__ubuf__ uint32_t*)(w+288),index,mask);
        Reg::Duplicate(total,0);
        Reg::Duplicate(before,0);
        for(uint32_t r=0;r<8;r++) {
            Reg::Gather(value,w+1024+144*r,index,mask);
            Reg::Add(total,total,value,mask);
            if(r<rank) Reg::Add(before,before,value,mask);
        }
        Reg::Reduce<Reg::ReduceType::SUM>(sum,total,mask);
        Reg::Scatter(w+2304,total,packed,mask);
        Reg::Scatter(w+2496,before,packed,mask);
        U off;
        Reg::Duplicate(off,dst);
        Reg::Scatter(w+2304+144,sum,off,first);
    }
    Reg::LocalMemBar<Reg::MemType::VEC_STORE, Reg::MemType::VEC_LOAD>();
}

// EP8 has up to four independent edges per color for the supported layout.
__simd_vf__ __aicore__ inline void solve(__ubuf__ int32_t* state,
                                         __ubuf__ uint32_t* edges, uint32_t colors, int32_t budget)
{
    uint32_t lanes=4;
    auto mask=Reg::UpdateMask<int32_t>(lanes);
    I lane;
    Reg::Arange(lane,0);
    for(uint32_t c=0;c<colors;c++) {
        U a,b,u,v;
        auto indices=edges+16*c;
        Reg::Gather(a,indices,reinterpret_cast<U&>(lane),mask);
        Reg::Gather(b,indices+4,reinterpret_cast<U&>(lane),mask);
        Reg::Gather(u,indices+8,reinterpret_cast<U&>(lane),mask);
        Reg::Gather(v,indices+12,reinterpret_cast<U&>(lane),mask);
        I ca,cb,lu,lv,diff,sign,delta,lo;
        Reg::Gather(ca,state,a,mask);
        Reg::Gather(cb,state,b,mask);
        Reg::Gather(lu,state,u,mask);
        Reg::Gather(lv,state,v,mask);
        Reg::Sub(diff,lu,lv,mask);
        // Signed division by two with truncation towards zero.
        Reg::ShiftRights(sign,diff,static_cast<int16_t>(31),mask);
        Reg::Sub(diff,diff,sign,mask);
        Reg::ShiftRights(delta,diff,static_cast<int16_t>(1),mask);
        Reg::Muls(lo,cb,-1,mask);
        Reg::Min(delta,delta,ca,mask);
        Reg::Max(delta,delta,lo,mask);
        I bound;
        Reg::Duplicate(bound,budget);
        Reg::Min(delta,delta,bound,mask);
        Reg::Duplicate(bound,-budget);
        Reg::Max(delta,delta,bound,mask);
        Reg::Sub(ca,ca,delta,mask);
        Reg::Add(cb,cb,delta,mask);
        Reg::Sub(lu,lu,delta,mask);
        Reg::Add(lv,lv,delta,mask);
        Reg::LocalMemBar<Reg::MemType::VEC_LOAD, Reg::MemType::VEC_STORE>();
        Reg::Scatter(state,ca,a,mask);
        Reg::Scatter(state,cb,b,mask);
        Reg::Scatter(state,lu,u,mask);
        Reg::Scatter(state,lv,v,mask);
        Reg::LocalMemBar<Reg::MemType::VEC_STORE, Reg::MemType::VEC_LOAD>();
    }
}
}
