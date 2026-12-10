// Copyright (c) 2026, Lu Lu
// Modified by SimpleBright_Man 2026

#include <torch/extension.h>
#include "plan.hpp"
#include "balance.hpp"
#include "kernels/mega_moe/common/moonep_rank_layout.hpp"
#include "shmem.h"
#include "kernels/mega_moe/common/ascend_timer_v2.hpp"
#include "kernels/mega_moe/common/mega_moe_constants.hpp"
#include "kernels/mega_moe/common/mega_moe_transport.hpp"

namespace py = pybind11;

PYBIND11_MODULE(_C, module)
{
    module.attr("api_protocol") = 6;
    module.attr("bf16_default_udma_stages") = MegaMoeTransport::kBF16Default;
#ifdef DEEPEP_MEGAMOE_UDMA
    module.def("training_udma_qps", [] { return deepep::megamoe::GetPlatformInfo().aic; });
#endif
    module.attr("quantized_enabled") = true;
    using deepep::megamoe::Plan;
    module.attr("small_batch_max_tokens") = MegaMoeImpl::W4A8_SMALL_BATCH_MAX_TOKENS;
    module.def("buffer_size", &deepep::megamoe::buffer_size);
    module.def("_inference_max_recv_tokens", &deepep::megamoe::InferenceMaxRecvTokens);
    py::class_<Plan>(module, "Plan")
        .def(py::init<torch::Tensor, int64_t, int64_t, int64_t, int64_t, int64_t, bool, int64_t, int64_t, uint64_t,
                      uint64_t, int64_t>())
        .def("forward", &Plan::forward)
        .def_property_readonly("workspace_bytes", &Plan::workspace_bytes);
    module.attr("bf16_enabled") = true;
    module.attr("rank_planner_window_bytes") = MegaMoeBalance::kRankWindowBytes;
#ifdef DEEPEP_MEGAMOE_TIMER
#define DEEPEP_RANK_LABEL(name) #name,
    module.attr("rank_timer_marks") = std::vector<std::string>{DEEPEP_RANK_MARKS(DEEPEP_RANK_LABEL)};
#undef DEEPEP_RANK_LABEL
    module.attr("rank_timer_lanes") = MegaMoeBalance::kRankBlocks;
#endif
    module.attr("balance_protocol") = 4;
    module.def("rank_window_size", [](uint32_t world, uint32_t home) {
        return MegaMoeBalance::RankWindow(world, world == 8 ? MegaMoeBalance::kMaxHomeExperts : home).bytes;
    });
    module.attr("max_balance_ep_ranks") = MegaMoeBalance::kMaxWorld;
    module.attr("bf16_forward_schedule") = DEEPEP_MEGAMOE_BF16_FORWARD_SCHEDULE;
    module.def("vmm_bf16_tensor",
               [](uintptr_t address, const std::vector<int64_t>& shape, const torch::Tensor& like) {
                   TORCH_CHECK(address != 0, "vmm_bf16_tensor requires a non-null device address");
                   return torch::from_blob(reinterpret_cast<void*>(address), shape,
                                           like.options().dtype(torch::kBFloat16));
               },
               py::arg("address"), py::arg("shape"), py::arg("like"));
    module.def("bf16_balance_buffer_size", &deepep::megamoe::bf16::balance_buffer_size, py::arg("world"),
               py::arg("hidden"), py::arg("intermediate"), py::arg("home_experts"), py::arg("replica_slots"),
               py::arg("zero_copy_weights") = false);
    using deepep::megamoe::bf16::BalancePlan;
    py::class_<BalancePlan>(module, "BalancePlan")
        .def(py::init<uintptr_t, int64_t, int64_t, int, int, torch::Tensor, int64_t, int64_t, int64_t, int64_t, bool>(),
             py::arg("address"), py::arg("bytes"), py::arg("base_offset"), py::arg("rank"), py::arg("world"),
             py::arg("like"), py::arg("hidden"), py::arg("intermediate"), py::arg("home_experts"),
             py::arg("replica_slots"), py::arg("zero_copy_weights") = false)
        .def("enable_rank_planner", &BalancePlan::enable_rank_planner)
        .def("rank_control", &BalancePlan::rank_control)
        .def("rank_outputs", &BalancePlan::rank_outputs, py::arg("ids"), py::arg("capture") = false)
        .def("rank_plan", &BalancePlan::rank_plan, py::arg("ids"), py::arg("physical"), py::arg("mapping"),
             py::arg("work"), py::arg("capacity"), py::arg("proportional") = false,
             py::arg("signature") = c10::nullopt, py::arg("probabilities") = c10::nullopt, py::arg("rank_prefix") = false)
        .def("moonep_plus", &BalancePlan::moonep_plus)
        .def("publish_weights", &BalancePlan::publish_weights, py::arg("weight1"), py::arg("weight2"), py::arg("map") = c10::nullopt)
        .def("restore_replica_weights", &BalancePlan::restore_replica_weights, py::arg("weight1"), py::arg("weight2"),
             py::arg("physical_to_logical"), py::arg("output1"), py::arg("output2"))
        .def("make_forward_descriptor", &BalancePlan::make_forward_descriptor, py::arg("physical_to_logical"),
             py::arg("ready"), py::arg("stream_weights") = false, py::arg("peer_home_weights") = c10::nullopt)
        .def("reduce_gradients", &BalancePlan::reduce_gradients, py::arg("grad1"), py::arg("grad2"),
             py::arg("physical_to_logical"))
        .def_property_readonly("aic_workers", &BalancePlan::aic_workers)
        .def_property_readonly("base_offset", &BalancePlan::base_offset)
        .def_property_readonly("buffer_bytes", &BalancePlan::buffer_bytes)
        .def("close", &BalancePlan::close);
    module.def("bf16_buffer_size", &deepep::megamoe::bf16::buffer_size, py::arg("max_tokens"), py::arg("hidden"),
               py::arg("intermediate"), py::arg("topk"), py::arg("world"), py::arg("local_experts"),
               py::arg("max_recv"), py::arg("need_grad") = true);
    using deepep::megamoe::bf16::BackwardResult;
    using deepep::megamoe::bf16::BF16Plan;
    using deepep::megamoe::bf16::ForwardResult;
    py::class_<ForwardResult>(module, "ForwardResult")
        .def_readonly("y", &ForwardResult::y)
        .def_readonly("counts", &ForwardResult::counts)
        .def_readonly("saved_state", &ForwardResult::saved_state)
        .def_readonly("dispatch_output", &ForwardResult::dispatch_output)
        .def_readonly("timer", &ForwardResult::timer);
    py::class_<BackwardResult>(module, "BackwardResult")
        .def_readonly("dx", &BackwardResult::dx)
        .def_readonly("dtopk_weights", &BackwardResult::dtopk_weights)
        .def_readonly("dw1", &BackwardResult::dw1)
        .def_readonly("dw2", &BackwardResult::dw2)
        .def_readonly("timer", &BackwardResult::timer);
    py::class_<BF16Plan>(module, "BF16Plan")
        .def(py::init<uintptr_t, int64_t, int, int, torch::Tensor, bool, int, uint32_t, uint32_t>(), py::arg("address"), py::arg("bytes"),
             py::arg("rank"), py::arg("world_size"), py::arg("like"), py::arg("weight_before_gmm2"),
             py::arg("ranks_per_node") = 0, py::arg("udma_stages") = 0U, py::arg("udma_qps") = 0U)
        .def("prepare", &BF16Plan::prepare)
        .def_property_readonly("workspace_bytes", &BF16Plan::workspace_bytes)
        .def("forward", &BF16Plan::forward, py::arg("out"), py::arg("x"), py::arg("topk_ids"), py::arg("topk_weights"),
             py::arg("weight1"), py::arg("weight2"), py::arg("max_recv_tokens"), py::arg("swiglu_limit"),
             py::arg("save_gmm1_output"), py::arg("capture_timer"), py::arg("save_dispatched_x") = true,
             py::arg("replica_descriptor") = c10::nullopt, py::arg("shared") = std::vector<torch::Tensor>{},
             py::arg("home_weights") = std::vector<torch::Tensor>{}, py::arg("planner_status") = c10::nullopt,
             py::arg("compact_replica_weights") = false)
        .def("backward", &BF16Plan::backward, py::arg("grad_y"), py::arg("topk_weights"), py::arg("weight1"),
             py::arg("weight2"), py::arg("counts"), py::arg("saved_state"), py::arg("dispatch_output"),
             py::arg("max_recv_tokens"), py::arg("swiglu_limit"), py::arg("save_gmm1_output"), py::arg("capture_timer"),
             py::arg("physical_map") = c10::nullopt, py::arg("balance_offset") = 0, py::arg("home_experts") = 0,
             py::arg("shared") = std::vector<torch::Tensor>{}, py::arg("recompute_shared") = false,
             py::arg("source_replay") = false, py::arg("home_weights") = std::vector<torch::Tensor>{},
             py::arg("compact_replica_weights") = false, py::arg("restore_replicas_in_kernel") = false,
             py::arg("peer_home_weights") = c10::nullopt)
        .def("close", &BF16Plan::close);
    module.def("ffts_config", [] { return shmemx_get_ffts_config(); });
    module.attr("timer_numel") = AscendTimer::TOTAL_BUFFER_SIZE;
#ifdef DEEPEP_MEGAMOE_TIMER
    module.attr("timer_enabled") = true;
#else
    module.attr("timer_enabled") = false;
#endif
}
