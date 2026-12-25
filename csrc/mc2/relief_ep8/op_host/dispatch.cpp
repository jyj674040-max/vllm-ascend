#include <ATen/ATen.h>
#include <torch/library.h>
#include <c10/core/DeviceGuard.h>
#include "torch_npu/csrc/core/npu/NPUStream.h"
#include "torch_npu/csrc/framework/OpCommand.h"
#include "abi.h"

namespace {
using at::Tensor;
using Output=std::tuple<Tensor,Tensor,Tensor,Tensor,Tensor,Tensor>;
Output execute(const Tensor& x, const Tensor& ids, const Tensor& ctx, const Tensor& plan,
               const Tensor& workspace, int64_t rank, int64_t capacity, int64_t mode, int64_t bytes, int64_t blocks, const c10::optional<Tensor>& mask)
{
    const c10::DeviceGuard guard(x.device());
    auto i32=[&](const Tensor& t) {
        TORCH_CHECK(t.is_contiguous() && t.device()==x.device() && t.scalar_type()==at::kInt, "bad MC2 buffer");
    };
    i32(ids); i32(ctx); i32(plan); i32(workspace);
    constexpr int nr=1;
    if (mask) TORCH_CHECK(mask->device()==x.device() && mask->scalar_type()==at::kBool && mask->is_contiguous() && mask->numel()==x.size(0));
    TORCH_CHECK(rank>=0 && rank<8 && blocks==64 && mode>=0 && mode<=7);
    TORCH_CHECK(capacity>0 && capacity<=64 && x.size(0)>0 && x.size(0)/nr<=capacity);
    TORCH_CHECK(x.dim()==2 && x.size(1)==2048 && x.scalar_type()==at::kBFloat16 && x.is_contiguous());
    TORCH_CHECK(ids.dim()==2 && ids.size(0)==x.size(0) && ids.size(1)==8);
    TORCH_CHECK((plan.numel()==1120 || (mode<5 && plan.numel()==1024)) && ctx.numel()>=20 && workspace.numel()>=nr*4*1024*1024);
    TORCH_CHECK(bytes>=2*(1052672L+capacity*152*4608L) && bytes<=INT32_MAX && bytes%1024==0,
                "MC2 window does not fit this capacity");
    int64_t maxRows=nr*capacity*64;
    auto expanded=at::empty({maxRows,2048},x.options());
    auto assist=at::empty({maxRows*128},ids.options());
    auto counts=at::empty({18*nr},ids.options().dtype(at::kLong));
    auto ep=at::empty({144*nr},ids.options());
    auto mapped=mode>0?at::empty_like(ids):ids;
    auto cycles=at::empty({mode>0 && mode!=6?blocks*nr:0,mode>=5?16:12},counts.options());
    auto ptr=[](const Tensor& t){return static_cast<uint8_t*>(t.data_ptr());};
    Args a={ptr(x),ptr(ids),ptr(ctx),ptr(plan),ptr(expanded),ptr(assist),ptr(counts),ptr(ep),ptr(workspace),
            ptr(mapped),ptr(cycles),mask ? ptr(*mask) : nullptr,int(rank),int(x.size(0)/nr),int(capacity),int(mode),int(bytes),int(blocks)};
    auto stream=c10_npu::getCurrentNPUStream(x.get_device()).stream(false);
    at_npu::native::OpCommand::RunOpApiV2("ReliefMC2Dispatch", [=](){
        dispatch_run(stream,a);
        return 0;
    });
    return {expanded,assist,counts,ep,mapped,cycles};
}
TORCH_LIBRARY_FRAGMENT(relief_ep8,m) {
    m.def("dispatch(Tensor x, Tensor ids, Tensor ctx, Tensor plan, Tensor workspace, int rank, int capacity, "
          "int mode, int bytes, int blocks, Tensor? mask=None) -> (Tensor,Tensor,Tensor,Tensor,Tensor,Tensor)");
    m.impl("dispatch",c10::DispatchKey::PrivateUse1,TORCH_FN(execute));
}
}
