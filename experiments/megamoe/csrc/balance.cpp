// Copyright (c) 2026, FlexBal contributors

#include "balance.hpp"
#include "kernels/mega_moe/common/moonep_rank_layout.hpp"

#include <algorithm>
#include <array>
#include <limits>

#include "check.hpp"
#include "plan.hpp"
#include "kernels/mega_moe/mc2_common/mc2_moe_context.hpp"
#include "torch_npu/csrc/core/npu/NPUCachingAllocator.h"
#include "torch_npu/csrc/core/npu/NPUStream.h"

extern "C" void mega_moe_balance_kernel_do(uint32_t block_dim, void* stream, uint8_t* context, uint8_t* first,
                                           uint8_t* second, uint8_t* mapping, uint8_t* output1, uint8_t* output2,
                                           const MegaMoeBalance::KernelConfig* config, bool reduce);

extern "C" void moonep_placement_do(void* stream, uint8_t* counts, uint8_t* destination, uint8_t* copies,
                                     int32_t home, int32_t capacity);

extern "C" void moonep_rank_do(uint32_t blocks, void* stream, uint8_t* ids, uint8_t* peers, uint8_t* mapped,
                               uint8_t* slots, uint8_t* work, int32_t rank, int32_t world, int32_t routes, int32_t home,
                               int32_t capacity, uint64_t offset, bool capture, bool proportional, bool fixed_owner);
extern "C" void moonep_weight_rendezvous_do(uint32_t blocks, void* stream, uint8_t* peers, int32_t rank,
                                            int32_t world, int32_t home, uint64_t offset);

namespace deepep::megamoe::bf16 {
namespace {

void CheckDimensions(int64_t world, int64_t hidden, int64_t intermediate, int64_t home, int64_t replicas)
{
    TORCH_CHECK(MegaMoeBalance::SupportsWorldSize(world), "FlexBal requires EP in [2, 128]");
    TORCH_CHECK(home > 0 && home <= MegaMoeBalance::kMaxHomeExperts && replicas >= 0 &&
                    replicas <= MegaMoeBalance::kMaxReplicaSlots,
                "FlexBal requires 1..32 home experts and 0..32 replica slots");
    TORCH_CHECK(hidden > 0 && hidden <= 131072 && hidden % 256 == 0 && intermediate > 0 &&
                    intermediate <= 131072 && intermediate % 256 == 0,
                "FlexBal H and F must be multiples of 256 in [256,131072]");

}

uint8_t* Ptr(const torch::Tensor& tensor)
{
    return static_cast<uint8_t*>(tensor.data_ptr());
}

}  // namespace

int64_t balance_buffer_size(int64_t world, int64_t hidden, int64_t intermediate, int64_t home_experts,
                            int64_t replica_slots)
{
    CheckDimensions(world, hidden, intermediate, home_experts, replica_slots);
    const MegaMoeBalance::WindowLayout layout(world, hidden, intermediate, home_experts, replica_slots);
    TORCH_CHECK(layout.totalBytes <= uint64_t(std::numeric_limits<int64_t>::max()), "balance window overflow");
    return static_cast<int64_t>(layout.totalBytes);
}

int64_t rank_planner_window_size(int64_t world, int64_t home_experts)
{
    TORCH_CHECK(MegaMoeBalance::SupportsWorldSize(world) &&
                    home_experts > 0 && home_experts <= MegaMoeBalance::kMaxHomeExperts,
                "Invalid FlexBal rank planner layout");
    return MegaMoeBalance::RankWindow(world, home_experts).bytes;
}

BalancePlan::BalancePlan(uintptr_t address, int64_t bytes, int64_t base_offset, int rank, int world,
                          torch::Tensor like, int64_t hidden, int64_t intermediate, int64_t home_experts,
                          int64_t replica_slots)
    : address_(address), capacity_bytes_(bytes),
      platform_(GetPlatformInfo()),
      config_{static_cast<uint64_t>(base_offset), static_cast<uint32_t>(rank), static_cast<uint32_t>(world),
              static_cast<uint32_t>(hidden), static_cast<uint32_t>(intermediate),
              static_cast<uint32_t>(home_experts), static_cast<uint32_t>(replica_slots)},
      layout_(world, hidden, intermediate, home_experts, replica_slots)
{
    CheckDimensions(world, hidden, intermediate, home_experts, replica_slots);
    CheckTensor(like, 2, "balance reference input");
    TORCH_CHECK(like.scalar_type() == torch::kBFloat16, "balance reference input must be BF16");
    TORCH_CHECK(address != 0 && rank >= 0 && rank < world && base_offset >= 0 && base_offset % 512 == 0,
                "invalid balance window address, rank or offset");
    TORCH_CHECK(bytes > 0 && uint64_t(bytes) <= std::numeric_limits<uintptr_t>::max() - address,
                "balance window address range overflow");
    TORCH_CHECK(bytes >= base_offset && uint64_t(bytes - base_offset) >= layout_.totalBytes,
                "symmetric buffer is too small for balance weights and gradient scratch");
    TORCH_CHECK(aclshmem_my_pe() == rank && aclshmem_n_pes() == world,
                "balance identity disagrees with the root Session");
    TORCH_CHECK(platform_.aic * 2 <= MegaMoeBalance::kMaxVectorCores, "too many AIV workers for balance counters");

    Mc2Aclnn::Bf16MoeContext host{};
    host.epRankId = rank;
    host.rankSizePerServer = world;
    FillPeerAddresses(host.epHcclBuffer, reinterpret_cast<void*>(address), world);
    context_ = torch::empty({static_cast<int64_t>(sizeof(host))}, like.options().dtype(torch::kUInt8));
    ASCEND_DEEPEP_CHECK_ACL(aclrtMemcpy(context_.data_ptr(), sizeof(host), &host, sizeof(host),
                                       ACL_MEMCPY_HOST_TO_DEVICE));
    // Construction is followed by the wrapper's collective barrier. Only the
    // control suffix is initialized; every payload byte is overwritten before use.
    ASCEND_DEEPEP_CHECK_ACL(aclrtMemset(reinterpret_cast<uint8_t*>(address) + base_offset, layout_.controlBytes,
                                       0, layout_.controlBytes));
}

void BalancePlan::CheckAlive() const
{
    TORCH_CHECK(address_ != 0, "balance plan has been closed");
}

void BalancePlan::CheckWeights(const torch::Tensor& first, const torch::Tensor& second, uint32_t experts) const
{
    CheckTensor(first, 3, "balance weight1/gradient1");
    CheckTensor(second, 3, "balance weight2/gradient2");
    TORCH_CHECK(first.device() == context_.device() && second.device() == context_.device(),
                "balance operands must be on the plan device");
    TORCH_CHECK(first.scalar_type() == torch::kBFloat16 && second.scalar_type() == torch::kBFloat16,
                "balance operands must be BF16");
    TORCH_CHECK(first.size(0) == experts && first.size(1) == 2 * config_.ffn && first.size(2) == config_.hidden &&
                    second.size(0) == experts && second.size(1) == config_.hidden && second.size(2) == config_.ffn,
                "balance operands must use canonical [E,2F,H]/[E,H,F] layout");
}

void BalancePlan::CheckMap(const torch::Tensor& mapping) const
{
    CheckTensor(mapping, 2, "physical_to_logical");
    TORCH_CHECK(mapping.device() == context_.device() && mapping.scalar_type() == torch::kInt32 &&
                    mapping.size(0) == config_.world && mapping.size(1) == config_.home + config_.replicas,
                "physical_to_logical must be int32 [world, home+replicas] on the plan device");
}

void BalancePlan::Record(const torch::Tensor& tensor) const
{
    c10_npu::NPUCachingAllocator::recordStream(tensor.storage().data_ptr(), c10_npu::getCurrentNPUStream());
}

std::tuple<torch::Tensor, torch::Tensor> BalancePlan::moonep_plus(torch::Tensor counts, int64_t capacity)
{
    CheckAlive();
    CheckTensor(counts, 1, "expert counts");
    TORCH_CHECK(config_.world == 8 && config_.replicas == config_.home, "MoonEP+ requires EP8 and S=L");
    TORCH_CHECK(counts.device() == context_.device() && counts.scalar_type() == torch::kInt32 &&
                counts.numel() == 8 * config_.home && capacity > 0 && capacity <= INT32_MAX,
                "invalid MoonEP+ input shape, dtype, device or capacity");
    auto destinations = torch::empty({counts.numel(), 8}, counts.options());
    auto copies = torch::empty({8, config_.home}, counts.options());
    moonep_placement_do(c10_npu::getCurrentNPUStream().stream(), Ptr(counts), Ptr(destinations),
                        Ptr(copies), config_.home, static_cast<int32_t>(capacity));
    Record(counts);
    return {destinations, copies};
}

void BalancePlan::enable_rank_planner()
{
    CheckAlive();
    const uint64_t offset = config_.baseOffset + layout_.totalBytes;
    const auto bytes = rank_planner_window_size(config_.world, config_.home);
    TORCH_CHECK(!rank_enabled_ && config_.home == config_.replicas &&
                offset + bytes <= uint64_t(capacity_bytes_), "invalid rank planner window");
    ASCEND_DEEPEP_CHECK_ACL(aclrtMemset(reinterpret_cast<void*>(address_ + offset),
                                       bytes, 0, bytes));
    rank_enabled_ = true;
}

std::tuple<torch::Tensor, torch::Tensor, torch::Tensor> BalancePlan::rank_outputs(torch::Tensor ids, bool capture)
{
    CheckAlive();
    CheckTensor(ids, 2, "logical IDs");
    TORCH_CHECK(rank_enabled_ && ids.device() == context_.device() && ids.scalar_type() == torch::kInt32 &&
                ids.numel() > 0 && ids.numel() <= INT32_MAX / config_.world, "invalid rank planner input");
    const auto stride = MegaMoeBalance::RankExpertStride(config_.world, config_.home);
    const MegaMoeBalance::RankWorkspace ws(stride, config_.world);
    #ifndef DEEPEP_MEGAMOE_TIMER
    TORCH_CHECK(!capture, "rank planner capture requires a Timer wheel");
#endif
    // Planner outputs are invocation-owned, including mapping retained for replay.
    // Keep separate, DMA-aligned views without three device allocations.
    const int64_t physicalWords = ids.numel();
    const int64_t mapWords = int64_t{config_.world} * 2 * config_.home;
    const int64_t mapStart = MegaMoeBalance::Align(physicalWords, 128);
    const int64_t workStart = mapStart + MegaMoeBalance::Align(mapWords, 128);
    const int64_t workWords = ws.size + (capture ? MegaMoeBalance::kRankTimerInts : 0);
    auto scratch = torch::empty({workStart + workWords}, ids.options());
    return {scratch.narrow(0, 0, physicalWords).view(ids.sizes()),
            scratch.narrow(0, mapStart, mapWords).view({config_.world, 2 * config_.home}),
            scratch.narrow(0, workStart, workWords)};
}

void BalancePlan::rank_plan(torch::Tensor ids, torch::Tensor physical, torch::Tensor map, torch::Tensor work,
                            int64_t capacity, bool proportional, bool fixed_owner)
{
    CheckAlive();
    CheckTensor(ids, 2, "logical IDs");
    CheckTensor(physical, 2, "physical IDs");
    CheckMap(map);
    CheckTensor(work, 1, "planner workspace");
    const auto stride = MegaMoeBalance::RankExpertStride(config_.world, config_.home);
    const MegaMoeBalance::RankWorkspace ws(stride, config_.world);
    bool capture = false;
#ifdef DEEPEP_MEGAMOE_TIMER
    capture = work.numel() == ws.size + MegaMoeBalance::kRankTimerInts;
#endif
    TORCH_CHECK(rank_enabled_ && capacity >= ids.numel() && capacity <= INT32_MAX && ids.numel() > 0 &&
                ids.numel() <= INT32_MAX / config_.world && ids.size(1) > 0 && ids.size(1) <= 32 &&
                ids.sizes() == physical.sizes() && (work.numel() == ws.size || capture),
                "invalid rank planner dimensions or insufficient capacity");
    for (const auto* t : {&ids, &physical, &work})
        TORCH_CHECK(t->device() == context_.device() && t->scalar_type() == torch::kInt32, "invalid rank tensor");
    const auto stream = c10_npu::getCurrentNPUStream();
    for (const auto* t : {&ids, &physical, &map, &work, &context_}) Record(*t);
    moonep_rank_do(MegaMoeBalance::kRankBlocks, stream.stream(), Ptr(ids), Ptr(context_), Ptr(physical),
                   Ptr(map), Ptr(work), config_.rank, config_.world, ids.numel(), config_.home, capacity,
                   config_.baseOffset + layout_.totalBytes, capture, proportional, fixed_owner);
}

void BalancePlan::publish_and_acquire_weights()
{
    CheckAlive();
    TORCH_CHECK(rank_enabled_, "FlexBal weight rendezvous requires an initialized rank control window");
    const auto stream = c10_npu::getCurrentNPUStream();
    moonep_weight_rendezvous_do(MegaMoeBalance::kRankBlocks, stream.stream(), Ptr(context_),
                                config_.rank, config_.world, config_.home, config_.baseOffset + layout_.totalBytes);
    Record(context_);
}

void BalancePlan::publish_mx(torch::Tensor w1, torch::Tensor w2, torch::Tensor s1, torch::Tensor s2,
                             torch::Tensor mapping, uint64_t publication_epoch)
{
    CheckAlive();
    CheckMap(mapping);
    const auto dataType = c10::ScalarType::Float8_e4m3fn;
    const auto scaleType = c10::ScalarType::Float8_e8m0fnu;
    for (const auto* t : {&w1, &w2, &s1, &s2}) {
        CheckNpuContiguous(*t, "MX plane");
        TORCH_CHECK(t->device() == context_.device() && t->size(0) == config_.home, "Invalid MX plane");
        Record(*t);
    }
    TORCH_CHECK(w1.scalar_type() == dataType && w2.scalar_type() == dataType &&
                s1.scalar_type() == scaleType && s2.scalar_type() == scaleType &&
                w1.numel() == int64_t(config_.home * layout_.weight1Elements) &&
                w2.numel() == int64_t(config_.home * layout_.weight2Elements) &&
                s1.numel() * 32 == w1.numel() && s2.numel() * 32 == w2.numel(), "Invalid MX weight/scale layout");
    auto cfg = config_;
    cfg.publicationEpoch = publication_epoch;
    mega_moe_balance_kernel_do(platform_.aic, c10_npu::getCurrentNPUStream().stream(), Ptr(context_),
                               Ptr(w1), Ptr(w2), Ptr(mapping), Ptr(s1), Ptr(s2), &cfg, false);
    Record(mapping);
    Record(context_);
}

torch::Tensor BalancePlan::read_mx_publication() const
{
    CheckAlive();
    auto state = torch::empty({2}, context_.options().dtype(torch::kInt64));
    constexpr size_t bytes = 2 * sizeof(uint64_t);
    const auto* publication = reinterpret_cast<const void*>(address_ + config_.baseOffset + layout_.publicationOffset);
    const auto stream = c10_npu::getCurrentNPUStream();
    ASCEND_DEEPEP_CHECK_ACL(aclrtMemcpyAsync(Ptr(state), bytes, publication, bytes,
                                            ACL_MEMCPY_DEVICE_TO_DEVICE, stream.stream()));
    Record(state);
    return state;
}

void BalancePlan::CheckReplicaReady(const torch::Tensor& ready) const
{
    CheckTensor(ready, 4, "replica ready");
    TORCH_CHECK(ready.device() == context_.device() && ready.scalar_type() == torch::kInt32 && ready.size(0) == 2 &&
                    ready.size(1) == config_.home + config_.replicas && ready.size(2) == platform_.aic &&
                    ready.size(3) == MegaMoeBalance::kReadyLineInts,
                "replica ready must be int32 [2, physical_experts, aic_workers, 16]");
}

MegaMoeBalance::ReplicaDescriptor BalancePlan::make_forward_descriptor(torch::Tensor physical_to_logical, torch::Tensor ready, bool owner_push,
                                                    c10::optional<torch::Tensor> replica_cache, bool staged_udma_pull,
                                                    const std::vector<uint64_t>& symmetric_weights)
{
    CheckAlive();
    CheckMap(physical_to_logical);
    CheckReplicaReady(ready);
    if (replica_cache) {
        CheckTensor(*replica_cache, 4, "resident replica cache");
        TORCH_CHECK(!owner_push && replica_cache->device() == context_.device() &&
                    replica_cache->scalar_type() == torch::kInt64 &&
                    replica_cache->sizes() == at::IntArrayRef({2, config_.replicas, platform_.aic,
                                                                MegaMoeBalance::kReplicaCacheLineWords}),
                    "resident replica cache must be int64 [2, replica_slots, aic_workers, 8]");
        Record(*replica_cache);
    }
    TORCH_CHECK(symmetric_weights.empty() || (symmetric_weights.size() == 4 && !owner_push && !replica_cache),
                "Symmetric MXFP8 planes require receiver Pull and independent replica weights");
    MegaMoeBalance::ReplicaDescriptor descriptor{{
        static_cast<int64_t>(config_.baseOffset),
        owner_push ? -static_cast<int64_t>(layout_.grad1Offset) : static_cast<int64_t>(layout_.weight1Offset),
        static_cast<int64_t>(owner_push ? layout_.grad2Offset : layout_.weight2Offset), reinterpret_cast<int64_t>(physical_to_logical.data_ptr()),
        reinterpret_cast<int64_t>(ready.data_ptr()), static_cast<int64_t>(config_.home),
        static_cast<int64_t>(config_.home + config_.replicas), static_cast<int64_t>(platform_.aic),
        replica_cache ? reinterpret_cast<int64_t>(replica_cache->data_ptr()) : 0,
        static_cast<int64_t>(layout_.publicationOffset), static_cast<int64_t>(staged_udma_pull)}};
    for (size_t i = 0; i < symmetric_weights.size(); ++i)
        descriptor.words[MegaMoeBalance::kSymW1 + i] = static_cast<int64_t>(symmetric_weights[i]);
    Record(physical_to_logical);
    Record(ready);
    return descriptor;
}

void BalancePlan::close()
{
    address_ = 0;
    context_ = torch::Tensor();
}

}  // namespace deepep::megamoe::bf16
