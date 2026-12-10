// Copyright (c) 2026, FlexBal contributors

#include "balance.hpp"
#include "kernels/mega_moe/common/moonep_rank_layout.hpp"

#include <array>
#include <limits>

#include "check.hpp"
#include "plan.hpp"
#include "kernels/mega_moe/common/mega_moe_replica_forward.hpp"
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
                               int32_t capacity, uint64_t offset, bool capture, bool proportional, bool rank_prefix, bool admit, uint64_t signature, uint8_t* probabilities, int32_t topk, bool fp32);

extern "C" void moonep_control_do(uint32_t, void*, uint8_t*, uint8_t*, int, int, int, uint64_t, uint64_t, int);

namespace deepep::megamoe::bf16 {
namespace {

void CheckDimensions(int64_t world, int64_t hidden, int64_t intermediate, int64_t home, int64_t replicas)
{
    TORCH_CHECK(MegaMoeBalance::SupportsWorldSize(world),
                "balanced BF16 supports EP=2, 4, 8, 16, 32 or 64");
    TORCH_CHECK(home > 0 && home <= MegaMoeBalance::kMaxHomeExperts && replicas >= 0 &&
                    replicas <= MegaMoeBalance::kMaxReplicaSlots,
                "balanced BF16 requires 1..32 home experts and 0..32 replica slots");
    TORCH_CHECK(world * (home + replicas) <= 2048, "at most 2048 global physical expert slots");
    TORCH_CHECK(hidden > 0 && hidden <= 131072 && hidden % 256 == 0 && intermediate > 0 &&
                    intermediate <= 131072 && intermediate % 256 == 0,
                "balanced BF16 H and F must be multiples of 256 in [256,131072]");
    // Reject before any weight-publication collective is launched. A later
    // forward-only failure can otherwise leave peer ranks waiting for it.
    TORCH_CHECK(MegaMoeReplicaForward::ScratchFits(hidden, world, home + replicas),
                "balanced BF16 replica copy scratch does not fit in AIV1 UB");
}

uint8_t* Ptr(const torch::Tensor& tensor)
{
    return static_cast<uint8_t*>(tensor.data_ptr());
}

}  // namespace

int64_t balance_buffer_size(int64_t world, int64_t hidden, int64_t intermediate, int64_t home_experts,
                            int64_t replica_slots, bool zero_copy_weights)
{
    CheckDimensions(world, hidden, intermediate, home_experts, replica_slots);
    const MegaMoeBalance::WindowLayout layout(world, hidden, intermediate, home_experts, replica_slots,
                                              zero_copy_weights);
    TORCH_CHECK(layout.totalBytes <= uint64_t(std::numeric_limits<int64_t>::max()), "balance window overflow");
    return static_cast<int64_t>(layout.totalBytes);
}

BalancePlan::BalancePlan(uintptr_t address, int64_t bytes, int64_t base_offset, int rank, int world,
                          torch::Tensor like, int64_t hidden, int64_t intermediate, int64_t home_experts,
                          int64_t replica_slots, bool zero_copy_weights)
    : address_(address), capacity_bytes_(bytes),
      platform_(GetPlatformInfo()),
      config_{static_cast<uint64_t>(base_offset), static_cast<uint32_t>(rank), static_cast<uint32_t>(world),
              static_cast<uint32_t>(hidden), static_cast<uint32_t>(intermediate),
              static_cast<uint32_t>(home_experts), static_cast<uint32_t>(replica_slots)},
      layout_(world, hidden, intermediate, home_experts, replica_slots, zero_copy_weights)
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
    TORCH_CHECK(config_.world == MegaMoeBalance::kMoonEpWorld && config_.replicas == config_.home,
                "MoonEP+ requires EP8 and S=L");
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
    const MegaMoeBalance::RankWindow window(config_.world, config_.world == 8 ? MegaMoeBalance::kMaxHomeExperts : config_.home);
    TORCH_CHECK(!rank_enabled_ && (config_.world == 8 || config_.world == 32 || config_.world == 64) && config_.home == config_.replicas &&
                offset + window.bytes <= uint64_t(capacity_bytes_), "invalid rank planner window");
    ASCEND_DEEPEP_CHECK_ACL(aclrtMemset(reinterpret_cast<void*>(address_ + offset),
                                       window.bytes, 0, window.bytes));
    admission_result_ = torch::empty({1}, context_.options().dtype(torch::kInt32));
    rank_enabled_ = true;
}

std::tuple<torch::Tensor, torch::Tensor, torch::Tensor> BalancePlan::rank_outputs(torch::Tensor ids, bool capture)
{
    CheckAlive();
    CheckTensor(ids, 2, "logical IDs");
    TORCH_CHECK(rank_enabled_ && ids.device() == context_.device() && ids.scalar_type() == torch::kInt32 &&
                ids.numel() > 0 && ids.numel() <= INT32_MAX / config_.world, "invalid rank planner input");
    const MegaMoeBalance::RankWorkspace ws(config_.world * config_.home, config_.world);
    #ifndef DEEPEP_MEGAMOE_TIMER
    TORCH_CHECK(!capture, "rank planner capture requires a Timer wheel");
#endif
    return {torch::empty_like(ids), torch::empty({config_.world, 2 * config_.home}, ids.options()),
            torch::empty({ws.size + (capture ? MegaMoeBalance::kRankTimerInts : 0)}, ids.options())};
}

torch::Tensor BalancePlan::rank_control(uint64_t signature, bool error)
{
    CheckAlive();
    TORCH_CHECK(rank_enabled_, "rank planner is not initialized");
    const auto stream = c10_npu::getCurrentNPUStream();
    moonep_control_do(MegaMoeBalance::kRankBlocks, stream.stream(), Ptr(context_), Ptr(admission_result_),
                      config_.rank, config_.world, config_.home, config_.baseOffset + layout_.totalBytes, signature, error);
    Record(admission_result_);
    Record(context_);
    return admission_result_;
}

void BalancePlan::rank_plan(torch::Tensor ids, torch::Tensor physical, torch::Tensor map, torch::Tensor work,
                            int64_t capacity, bool proportional, c10::optional<uint64_t> signature,
                            c10::optional<torch::Tensor> probabilities, bool rank_prefix)
{
    CheckAlive();
    CheckTensor(ids, 2, "logical IDs");
    CheckTensor(physical, 2, "physical IDs");
    CheckMap(map);
    CheckTensor(work, 1, "planner workspace");
    const MegaMoeBalance::RankWorkspace ws(config_.world * config_.home, config_.world);
    TORCH_CHECK(config_.world == 8 || proportional, "large EP requires proportional source quotas");
    TORCH_CHECK(!rank_prefix || (config_.world == 8 && proportional), "rank-prefix requires EP8 and proportional source quotas");
    bool capture = false;
#ifdef DEEPEP_MEGAMOE_TIMER
    capture = work.numel() == ws.size + MegaMoeBalance::kRankTimerInts;
#endif
    TORCH_CHECK(rank_enabled_ && capacity >= ids.numel() && capacity <= INT32_MAX && ids.numel() > 0 &&
                ids.numel() <= INT32_MAX / config_.world && ids.sizes() == physical.sizes() && (work.numel() == ws.size || capture),
                "invalid rank planner dimensions or insufficient capacity");
    for (const auto* t : {&ids, &physical, &work})
        TORCH_CHECK(t->device() == context_.device() && t->scalar_type() == torch::kInt32, "invalid rank tensor");
    const auto stream = c10_npu::getCurrentNPUStream();
    TORCH_CHECK(signature.has_value() == probabilities.has_value(), "admission requires route weights and signature");
    if (probabilities) {
        CheckTensor(*probabilities, 2, "rank route weights");
        TORCH_CHECK(probabilities->device() == ids.device() && probabilities->sizes() == ids.sizes() &&
                    (probabilities->scalar_type() == torch::kBFloat16 || probabilities->scalar_type() == torch::kFloat),
                    "invalid rank route weights");
        Record(*probabilities);
    }
    moonep_rank_do(MegaMoeBalance::kRankBlocks, stream.stream(), Ptr(ids), Ptr(context_), Ptr(physical),
                   Ptr(map), Ptr(work), config_.rank, config_.world, ids.numel(), config_.home, capacity,
                   config_.baseOffset + layout_.totalBytes, capture, proportional, rank_prefix, signature.has_value(), signature.value_or(0),
                   probabilities ? Ptr(*probabilities) : nullptr, ids.size(1),
                   probabilities && probabilities->scalar_type() == torch::kFloat);
    for (const auto* t : {&ids, &physical, &map, &work, &context_}) Record(*t);
}

void BalancePlan::publish_weights(torch::Tensor weight1, torch::Tensor weight2, c10::optional<torch::Tensor> map)
{
    CheckAlive();
    CheckWeights(weight1, weight2, config_.home);
    if (map) { CheckMap(*map); Record(*map); }
    const auto stream = c10_npu::getCurrentNPUStream();
    mega_moe_balance_kernel_do(platform_.aic, stream.stream(), Ptr(context_), Ptr(weight1), Ptr(weight2),
                               map ? Ptr(*map) : nullptr, nullptr, nullptr, &config_, false);
    Record(weight1);
    Record(weight2);
    Record(context_);
}

void BalancePlan::restore_replica_weights(torch::Tensor weight1, torch::Tensor weight2,
                                          torch::Tensor physical_to_logical, torch::Tensor output1,
                                          torch::Tensor output2)
{
    CheckAlive();
    CheckWeights(weight1, weight2, config_.home);
    CheckMap(physical_to_logical);
    TORCH_CHECK(config_.replicas > 0, "restore_replica_weights requires replica_slots > 0");
    const bool compact = output1.size(0) == config_.replicas;
    CheckWeights(output1, output2, compact ? config_.replicas : config_.home + config_.replicas);
    torch::Tensor replicaOut1 = output1;
    torch::Tensor replicaOut2 = output2;
    if (!compact) {
        output1.narrow(0, 0, config_.home).copy_(weight1);
        output2.narrow(0, 0, config_.home).copy_(weight2);
        replicaOut1 = output1.narrow(0, config_.home, config_.replicas);
        replicaOut2 = output2.narrow(0, config_.home, config_.replicas);
    }
    const auto stream = c10_npu::getCurrentNPUStream();
    mega_moe_balance_kernel_do(platform_.aic, stream.stream(), Ptr(context_), Ptr(weight1), Ptr(weight2),
                               Ptr(physical_to_logical), Ptr(replicaOut1), Ptr(replicaOut2), &config_, false);
    for (const auto* tensor : {&weight1, &weight2, &physical_to_logical, &output1, &output2, &context_}) {
        Record(*tensor);
    }
}

torch::Tensor BalancePlan::make_forward_descriptor(torch::Tensor physical_to_logical, torch::Tensor ready,
                                                   bool stream_weights, c10::optional<torch::Tensor> peer_home_weights)
{
    CheckAlive();
    TORCH_CHECK(!stream_weights || rank_enabled_, "streamed weight publication requires an online planner");
    CheckMap(physical_to_logical);
    CheckTensor(ready, 4, "replica ready");
    TORCH_CHECK(ready.device() == context_.device() && ready.scalar_type() == torch::kInt32 && ready.size(0) == 2 &&
                    ready.size(1) == config_.home + config_.replicas && ready.size(2) == platform_.aic &&
                    ready.size(3) == MegaMoeBalance::kReadyLineInts,
                "replica ready must be zero-initialized int32 [2, physical_experts, aic_workers, 16]");
    int64_t peerWeightsPtr = 0;
    if (peer_home_weights.has_value()) {
        CheckTensor(*peer_home_weights, 2, "peer_home_weights");
        TORCH_CHECK(peer_home_weights->device() == context_.device() &&
                        peer_home_weights->scalar_type() == torch::kInt64 && peer_home_weights->size(0) == 2 &&
                        peer_home_weights->size(1) == static_cast<int64_t>(MegaMoeBalance::kMaxWorld),
                    "peer_home_weights must be int64 [2, kMaxWorld] on the plan device");
        peerWeightsPtr = reinterpret_cast<int64_t>(peer_home_weights->data_ptr());
        Record(*peer_home_weights);
    }
    const std::array<int64_t, MegaMoeBalance::kForwardDescriptorWords> words{
        static_cast<int64_t>(config_.baseOffset),
        static_cast<int64_t>(stream_weights ? layout_.grad1Offset : layout_.weight1Offset),
        static_cast<int64_t>(stream_weights ? layout_.grad2Offset : layout_.weight2Offset),
        reinterpret_cast<int64_t>(physical_to_logical.data_ptr()),
        reinterpret_cast<int64_t>(ready.data_ptr()),
        static_cast<int64_t>(config_.home),
        static_cast<int64_t>(config_.home + config_.replicas),
        static_cast<int64_t>(platform_.aic),
        static_cast<int64_t>(stream_weights ? layout_.inboxReadyOffset : 0),
        peerWeightsPtr};
    auto descriptor = torch::empty({MegaMoeBalance::kForwardDescriptorWords}, context_.options().dtype(torch::kInt64));
    ASCEND_DEEPEP_CHECK_ACL(aclrtMemcpy(descriptor.data_ptr(), sizeof(words), words.data(), sizeof(words),
                                       ACL_MEMCPY_HOST_TO_DEVICE));
    // The wrapper retains all three tensors through forward launch. Record
    // their current stream as well for allocator-safe cross-stream destruction.
    Record(physical_to_logical);
    Record(ready);
    return descriptor;
}

std::tuple<torch::Tensor, torch::Tensor> BalancePlan::reduce_gradients(torch::Tensor grad1, torch::Tensor grad2,
                                                                    torch::Tensor physical_to_logical)
{
    CheckAlive();
    CheckWeights(grad1, grad2, config_.home + config_.replicas);
    CheckMap(physical_to_logical);
    auto output1 = torch::empty({config_.home, 2 * config_.ffn, config_.hidden}, grad1.options());
    auto output2 = torch::empty({config_.home, config_.hidden, config_.ffn}, grad2.options());
    const auto stream = c10_npu::getCurrentNPUStream();
    mega_moe_balance_kernel_do(platform_.aic, stream.stream(), Ptr(context_), Ptr(grad1), Ptr(grad2),
                               Ptr(physical_to_logical), Ptr(output1), Ptr(output2), &config_, true);
    for (const auto* tensor : {&grad1, &grad2, &physical_to_logical, &context_}) Record(*tensor);
    return {output1, output2};
}

void BalancePlan::close()
{
    address_ = 0;
    context_ = torch::Tensor();
}

}  // namespace deepep::megamoe::bf16
