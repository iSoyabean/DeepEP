#include <cassert>
#include "kernels/mega_moe/common/mega_moe_shared_bf16_args.hpp"

int main()
{
    using MegaMoeImpl::SharedBackwardWaveCounters;
    MegaMoeImpl::SharedBF16Args args{};
    args.m = 257;
    assert(SharedBackwardWaveCounters(args) == 0);
    args.f = 64;
    args.w1 = 1;
    assert(SharedBackwardWaveCounters(args) == 6);
    args.w1 = 0;
    args.mxDy.data = 1;
    assert(SharedBackwardWaveCounters(args) == 4);
    args.mxDy.data = 0;
    args.useRoutedQuantizedInput = 1;
    assert(SharedBackwardWaveCounters(args) == 6);
    args.mxDy.data = 1;
    assert(SharedBackwardWaveCounters(args) == 6);
    args.m = 256;
    assert(SharedBackwardWaveCounters(args) == 3);
}
