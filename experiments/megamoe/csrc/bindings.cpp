// Copyright (c) 2026, Lu Lu
// Modified by SimpleBright_Man 2026

#include <torch/extension.h>
#include <torch_npu/csrc/aten/common/from_blob.h>
#include "plan.hpp"
#include "balance.hpp"
#include "kernels/mega_moe/common/moonep_rank_layout.hpp"
#ifdef DEEPEP_MEGAMOE_BENCH_LAUNCH_BARRIER
#include "bench_launch_barrier.hpp"
#endif
#include "shmem.h"
#include "kernels/mega_moe/common/ascend_timer_v2.hpp"
#include "kernels/mega_moe/common/mega_moe_constants.hpp"
#include "kernels/mega_moe/quantized/common/mega_moe_constants.hpp"

namespace py = pybind11;

PYBIND11_MODULE(_C, module)
{
#ifdef DEEPEP_MEGAMOE_BENCH_LAUNCH_BARRIER
    module.def("_set_bench_launch_barrier", [](bool enabled) {
        return deepep::megamoe::bench::enabled.exchange(enabled, std::memory_order_relaxed);
    });
#endif
    module.attr("api_protocol") = 15;
    module.attr("quantized_enabled") = true;
    module.def("_symmetric_weight_view", [](const torch::Tensor& like, uintptr_t address,
                                           const std::vector<int64_t>& shape, torch::ScalarType dtype,
                                           const py::capsule& capsule) {
        auto owner = *capsule.get_pointer<std::shared_ptr<void>>();
        return at_npu::native::from_blob(reinterpret_cast<void*>(address), shape,
                                        [owner = std::move(owner)](void*) {}, like.options().dtype(dtype));
    });
    module.attr("bf16_default_udma_stages") = MegaMoeTransport::kBF16Default;
    module.attr("w8a8_default_udma_stages") = MegaMoeTransport::kW8A8Default;
#ifdef DEEPEP_MEGAMOE_UDMA
    module.def("training_udma_qps", [] { return deepep::megamoe::GetPlatformInfo().aic; });
#endif
    module.attr("rank_planner_window_bytes") = MegaMoeBalance::kRankWindowBytes;
    module.def("rank_planner_window_size", &deepep::megamoe::bf16::rank_planner_window_size);
#ifdef DEEPEP_MEGAMOE_TIMER
#define DEEPEP_RANK_LABEL(name) #name,
    module.attr("rank_timer_marks") = std::vector<std::string>{DEEPEP_RANK_MARKS(DEEPEP_RANK_LABEL)};
#undef DEEPEP_RANK_LABEL
    module.attr("rank_timer_lanes") = MegaMoeBalance::kRankBlocks;
#endif
    module.attr("w8a8_balance_protocol") = 4;
    module.def("bf16_balance_buffer_size", &deepep::megamoe::bf16::balance_buffer_size, py::arg("world"),
               py::arg("hidden"), py::arg("intermediate"), py::arg("home_experts"), py::arg("replica_slots"));
    using deepep::megamoe::bf16::BalancePlan;
    py::class_<MegaMoeBalance::ReplicaDescriptor>(module, "_ReplicaDescriptor");
    py::class_<BalancePlan>(module, "BalancePlan")
        .def(py::init<uintptr_t, int64_t, int64_t, int, int, torch::Tensor, int64_t, int64_t, int64_t, int64_t>(),
             py::arg("address"), py::arg("bytes"), py::arg("base_offset"), py::arg("rank"), py::arg("world"),
             py::arg("like"), py::arg("hidden"), py::arg("intermediate"), py::arg("home_experts"),
             py::arg("replica_slots"))
        .def("enable_rank_planner", &BalancePlan::enable_rank_planner)
        .def("rank_outputs", &BalancePlan::rank_outputs, py::arg("ids"), py::arg("capture") = false)
        .def("rank_plan", &BalancePlan::rank_plan, py::arg("ids"), py::arg("physical"), py::arg("mapping"),
             py::arg("work"), py::arg("capacity"), py::arg("proportional") = false,
             py::arg("fixed_owner") = false)
        .def("publish_and_acquire_weights", &BalancePlan::publish_and_acquire_weights)
        .def("publish_mx", &BalancePlan::publish_mx, py::arg("w1"), py::arg("w2"), py::arg("s1"),
             py::arg("s2"), py::arg("mapping"), py::arg("publication_epoch") = 0)
        .def("make_forward_descriptor", &BalancePlan::make_forward_descriptor,
             py::arg("mapping"), py::arg("ready"), py::arg("owner_push") = false,
             py::arg("replica_cache") = c10::nullopt, py::arg("staged_udma_pull") = false,
             py::arg("symmetric_weights") = std::vector<uint64_t>{})
        .def("_read_mx_publication", &BalancePlan::read_mx_publication)
        .def_property_readonly("aic_workers", &BalancePlan::aic_workers)
        .def("close", &BalancePlan::close);
    using deepep::megamoe::Plan;
    module.attr("small_batch_max_tokens") = MegaMoeImpl::W4A8_SMALL_BATCH_MAX_TOKENS;
    module.attr("paired_gate_up_max_tokens") = MegaMoeOptimizedImpl::W4A8_PAIRED_GATE_UP_MAX_TOKENS;
    module.def("buffer_size", &deepep::megamoe::buffer_size, py::arg("world"), py::arg("experts"), py::arg("tokens"),
               py::arg("topk"), py::arg("hidden"), py::arg("require_optimized") = false);
    module.def("w8a8_training_buffer_size", &deepep::megamoe::w8a8_training_buffer_size, py::arg("ep"),
               py::arg("experts"), py::arg("tokens"), py::arg("topk"), py::arg("hidden"),
               py::arg("save_dispatched_x") = true);
    using deepep::megamoe::StreamAllocations;
    using deepep::megamoe::W8A8ForwardState;
    py::class_<StreamAllocations>(module, "_StreamAllocations")
        .def(py::init<>())
        .def("remember", [](StreamAllocations& owner, const std::vector<torch::Tensor>& tensors) {
            for (const auto& tensor : tensors) owner.RememberAllocation(tensor);
        });
    py::class_<W8A8ForwardState>(module, "W8A8ForwardState")
        .def_readonly("counts", &W8A8ForwardState::counts)
        .def_readonly("offsets", &W8A8ForwardState::offsets)
        .def_readonly("dispatch", &W8A8ForwardState::dispatch)
        .def_readonly("scales", &W8A8ForwardState::scales)
        .def_readonly("routes", &W8A8ForwardState::routes)
        .def_readonly("gate_up", &W8A8ForwardState::gate_up)
        .def_readonly("timer", &W8A8ForwardState::timer);
    module.def("_inference_max_recv_tokens", &deepep::megamoe::InferenceMaxRecvTokens);
    module.def("quantize_shared_w8a8_2d", &deepep::megamoe::QuantizeSharedW8A8);
    py::class_<Plan>(module, "Plan")
        .def(py::init<torch::Tensor, int64_t, int64_t, int64_t, int64_t, int64_t, bool, int64_t, int64_t, uint64_t,
                      uint64_t, int64_t, int64_t, bool, bool, c10::optional<torch::Tensor>, bool, int64_t>(),
             py::arg("example"), py::arg("intermediate"), py::arg("topk"), py::arg("experts"), py::arg("world"),
             py::arg("max_tokens"), py::arg("is_a8w4"), py::arg("shared_experts"), py::arg("ranks_per_node"),
             py::arg("ffts"), py::arg("symmetric_address"), py::arg("symmetric_bytes"), py::arg("local_rank") = -1,
             py::arg("route_weight_before_quant") = false, py::arg("variable_token_counts") = false,
             py::arg("workspace_hint") = py::none(), py::arg("w8a8_training") = false, py::arg("max_recv_tokens") = 0)
        .def("forward", &Plan::forward, py::arg("x"), py::arg("x_scales"), py::arg("topk_ids"), py::arg("topk_weights"),
             py::arg("weight1"), py::arg("weight2"), py::arg("weight_scales1"), py::arg("weight_scales2"),
             py::arg("timer"), py::arg("shared_weight1"), py::arg("shared_weight2"), py::arg("shared_weight_scales1"),
             py::arg("shared_weight_scales2"), py::arg("out"), py::arg("use_optimized") = false,
             py::arg("activation_clamp") = py::none(), py::arg("shared_mx") = std::vector<torch::Tensor>{},
             py::arg("udma_stages") = 0)
        .def("training_forward", &Plan::training_forward, py::arg("x"), py::arg("ids"), py::arg("p"), py::arg("w1"),
             py::arg("w2"), py::arg("s1"), py::arg("s2"), py::arg("out"), py::arg("limit"), py::arg("save_gate_up"),
             py::arg("save_dispatched_x"), py::arg("capture_timer"), py::arg("fp32_topk"),
             py::arg("inputs") = StreamAllocations{}, py::arg("shared") = std::vector<torch::Tensor>{},
             py::arg("dispatch_bf16") = false, py::arg("udma_stages") = MegaMoeTransport::kW8A8Default, py::arg("replica") = c10::nullopt,
             py::arg("home") = std::vector<torch::Tensor>{}, py::arg("planner") = nullptr,
             py::arg("planner_inputs") = std::vector<torch::Tensor>{},
             py::arg("proportional") = false, py::arg("fixed_owner") = false)
        .def("enable_compute_replay", &Plan::enable_compute_replay)
        .def("disable_compute_replay", &Plan::disable_compute_replay)
        .def_property_readonly("compute_replay_enabled", &Plan::compute_replay_enabled)
        .def("prepare_local_compute", &Plan::prepare_local_compute, py::arg("data"), py::arg("scales"),
             py::arg("counts"))
        .def("local_compute_output", &Plan::local_compute_output)
        .def_property_readonly("optimized_available", &Plan::optimized_available)
        .def_property_readonly("workspace_bytes", &Plan::workspace_bytes)
        .def_property_readonly("workspace_tensor", &Plan::workspace_tensor);
    using deepep::megamoe::W8A8BackwardPlan;
    module.def("w8a8_backward_buffer_size", &deepep::megamoe::w8a8_backward_buffer_size, py::arg("world"),
               py::arg("experts"), py::arg("tokens"), py::arg("topk"), py::arg("hidden"), py::arg("replay") = false);
    py::class_<W8A8BackwardPlan>(module, "W8A8BackwardPlan")
        .def(py::init<uintptr_t, int64_t, int64_t, int64_t, int64_t, int64_t, int64_t, int64_t, const torch::Tensor&,
                      uint64_t, int64_t, const std::vector<int64_t>&>(),
             py::arg("address"), py::arg("bytes"), py::arg("max_tokens"), py::arg("hidden"), py::arg("ffn"),
             py::arg("topk"), py::arg("experts"), py::arg("world"), py::arg("like"), py::arg("ffts"),
             py::arg("ranks_per_node") = 0, py::arg("dispatch_qp_weights") = std::vector<int64_t>{})
        .def("backward", &W8A8BackwardPlan::backward, py::arg("dy"), py::arg("packed_p"), py::arg("dispatch"),
             py::arg("scales"), py::arg("maps"), py::arg("offsets"), py::arg("compressed"), py::arg("weight_pairs"),
             py::arg("limit"), py::arg("capture_timer"), py::arg("inputs") = StreamAllocations{},
             py::arg("shared") = std::vector<torch::Tensor>{}, py::arg("recompute_shared") = false,
             py::arg("source_replay") = false, py::arg("token_pair") = std::vector<torch::Tensor>{},
             py::arg("dispatch_bf16") = false, py::arg("udma_stages") = MegaMoeTransport::kW8A8Default,
             py::arg("transpose_weight_grad") = false, py::arg("fp32_weight_grad") = true,
             py::arg("weight_grad_out") = std::vector<torch::Tensor>{},
             py::arg("balance_map") = c10::nullopt, py::arg("balance_offset") = 0, py::arg("balance_epoch") = 0,
             py::arg("replica") = c10::nullopt, py::arg("home_weights") = std::vector<torch::Tensor>{},
             py::arg("flexbal_fast_path") = false, py::arg("route_weights_from_maps") = false);
    module.attr("bf16_enabled") = true;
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
        .def(py::init<uintptr_t, int64_t, int, int, torch::Tensor, bool, int, uint32_t>(), py::arg("address"),
             py::arg("bytes"), py::arg("rank"), py::arg("world_size"), py::arg("like"), py::arg("weight_before_gmm2"),
             py::arg("ranks_per_node") = 0, py::arg("udma_stages") = MegaMoeTransport::kBF16Default)
        .def("prepare", &BF16Plan::prepare)
        .def_property_readonly("workspace_bytes", &BF16Plan::workspace_bytes)
        .def("forward", &BF16Plan::forward, py::arg("out"), py::arg("x"), py::arg("topk_ids"), py::arg("topk_weights"),
             py::arg("weight1"), py::arg("weight2"), py::arg("max_recv_tokens"), py::arg("swiglu_limit"),
             py::arg("save_gmm1_output"), py::arg("capture_timer"), py::arg("save_dispatched_x") = true,
             py::arg("shared") = std::vector<torch::Tensor>{})
        .def("backward", &BF16Plan::backward, py::arg("grad_y"), py::arg("topk_weights"), py::arg("weight1"),
             py::arg("weight2"), py::arg("counts"), py::arg("saved_state"), py::arg("dispatch_output"),
             py::arg("max_recv_tokens"), py::arg("swiglu_limit"), py::arg("save_gmm1_output"), py::arg("capture_timer"),
             py::arg("shared") = std::vector<torch::Tensor>{}, py::arg("recompute_shared") = false,
             py::arg("source_replay") = false, py::arg("fp32_weight_grad") = true,
             py::arg("weight_grad_out") = std::vector<torch::Tensor>{})
        .def("close", &BF16Plan::close);
    module.def("ffts_config", [] { return shmemx_get_ffts_config(); });
    module.attr("timer_numel") = AscendTimer::TOTAL_BUFFER_SIZE;
#ifdef DEEPEP_MEGAMOE_TIMER
    module.attr("timer_enabled") = true;
#else
    module.attr("timer_enabled") = false;
#endif
}
