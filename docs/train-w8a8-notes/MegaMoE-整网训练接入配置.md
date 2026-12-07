# MegaMoE 整网训练接入配置

整网训练使用 `xixing-321/DeepEP` 的 `train-w8a8`。**编进 UDMA，测试启动对齐和设备打点设为 OFF，W8A8 B7 调优项用常规值。** 同一训练作业的所有节点使用同一个 wheel。

## 1. 构建正式 wheel

在 Linux / Ascend 950 上，先激活整网实际使用的 Python ≥ 3.11、Torch 和 torch_npu 环境，再加载 **CANN 9.2.0**。

```bash
git clone --branch train-w8a8 https://github.com/xixing-321/DeepEP.git
cd DeepEP
git rev-parse HEAD  # 记录本次构建的提交
source /path/to/cann/set_env.sh

env \
  DEEPEP_BUILD_MEGAMOE=ON \
  DEEPEP_MEGAMOE_UDMA=ON \
  DEEPEP_MEGAMOE_BENCH_LAUNCH_BARRIER=OFF \
  DEEPEP_MEGAMOE_TIMER=OFF \
  DEEPEP_MEGAMOE_TIMER_DETAIL=OFF \
  DEEPEP_MEGAMOE_BF16_FORWARD_SCHEDULE=0 \
  DEEPEP_MEGAMOE_W8A8_PIPELINED_UNPERMUTE=0 \
  DEEPEP_MEGAMOE_W8A8_INDEPENDENT_SCALE=0 \
  DEEPEP_MEGAMOE_W8A8_WEIGHT_PREFETCH=0 \
  DEEPEP_MEGAMOE_W8A8_WEIGHT_ORDER=0 \
  DEEPEP_MEGAMOE_W8A8_FORWARD_ORDER=0 \
  DEEPEP_MEGAMOE_W8A8_PERSISTENT_WGRAD=0 \
  DEEPEP_MEGAMOE_W8A8_DATA_STAGES=2 \
  DEEPEP_MEGAMOE_W8A8_SCALE_K_BLOCKS=2 \
  PYTHON="$(command -v python)" \
  bash experiments/megamoe/scripts/build.sh
```

- `DEEPEP_MEGAMOE_BENCH_LAUNCH_BARRIER` 只供单算子测试 wheel 使用。整网沿用框架正常的流和调度，跳过 `--kernel-benchmark device` 的测试入口。
- 需要在整网定位 BF16 或 W8A8 训练入核偏差时，启动前为所有 EP rank 设置 `DEEPEP_MEGAMOE_LAUNCH_BARRIER=1`，在前反向 kernel 发射前把 SHMEM barrier 加到同一计算流。此开关默认关闭，正式 wheel 可直接使用。启用时各 rank 必须按相同顺序调用算子。
- `build.sh` 会构建并安装 `dist/build-*/ascend_deepep-*.whl`，以日志里的 `[BUILD] Installed` 为准。脚本默认开启 Timer，正式构建需按上面的命令显式设为 `OFF`。
- 脚本按依赖锁准备 **SHMEM `89b76a2` 及双 QP 补丁**和 **CATLASS `2b4bd7c`**。升级时重新构建 SHMEM SDK 和 wheel。选择外部 SDK 时，`SHMEM_ROOT` 须指向含同一锁定补丁的 SDK，`CATLASS_ROOT` 指向锁定版本。训练进程统一加载 wheel 自带的 SHMEM。

## 2. 确认训练 worker 加载的 wheel

在实际启动训练的 Python 环境执行。脚本只加载扩展和读取构建信息。

```bash
python -I - <<'PY'
import json
from pathlib import Path

import deep_ep
import torch
import torch_npu
from deep_ep_experimental.megamoe.api import _extension

C = _extension()
info = json.loads(Path(deep_ep.__file__).with_name('_build_info.json').read_text())
build = info['megamoe']

assert build['enabled'] and build['udma']
assert not build['bench_launch_barrier'] and not build['timer'] and not build['timer_detail']
assert str(build['bf16_forward_schedule']) == '0'
assert str(build['w8a8_pipelined_unpermute']) == '0'
assert all(value == (2 if name in ('DATA_STAGES', 'SCALE_K_BLOCKS') else 0)
           for name, value in build['w8a8_tuning'].items())
assert hasattr(C, 'training_udma_qps')
assert not hasattr(C, '_set_bench_launch_barrier') and not C.timer_enabled
assert (C.bf16_default_udma_stages, C.w8a8_default_udma_stages) == (19, 31)
assert info['shmem']['revision'] == '89b76a211a5229c55f14b86c3f90499c56d98885'
assert any(patch['kind'] == 'deepep-release' for patch in info['shmem']['source_patches'])
assert build['catlass'] == '2b4bd7cbf7e67ebab23d7d5a99d472c83f90d9a1'

print('MegaMoE:', C.__file__)
print('Torch / torch_npu:', torch.__version__, torch_npu.__version__)
print('SHMEM / CATLASS:', info['shmem']['revision'], build['catlass'])
print('Training masks, BF16 / W8A8:', C.bf16_default_udma_stages, C.w8a8_default_udma_stages)
PY
```

## 3. 整网运行参数

构造 `SymmBuffer` 时省略五个通信参数，即采用以下正式训练默认值。框架配置里已有这些字段时，核对是否覆盖了默认值。各 EP rank 使用一致的配置。

| 训练类型 | 默认 mask | 前向 Dispatch X | 前向 Combine Y | 反向重传 X | 反向 Dispatch dY | 反向 Combine dX |
|---|---:|---|---|---|---|---|
| BF16 | 19 | UDMA | UDMA | MTE | MTE | UDMA |
| W8A8 | 31 | UDMA | UDMA | UDMA | UDMA | UDMA |

以上是远端传输。`DEEPEP_MEGAMOE_UDMA=OFF` 的构建对应全 MTE。

P1 W8A8 EP64 跑分入口也默认用 mask 31。训练实例自动按双端实际可用端口分配独占 QP。例如 32 个 QP、6 口和 2 口的双 CLOS 拓扑会分成 24 和 8。其他拓扑沿用 SHMEM 原路由。

### W8A8 反向 dY 行量分配

`SymmBuffer(backward_dispatch_qp_weights="auto")` 在 SHMEM 建链后自动读取本进程选中的物理 QP 路由，并为反向计划保留权重。只在已设置 `ranks_per_node`、EP 大于本地 QP 数、dY 走 UDMA、`gmm1_save_type="mxfp8"` 且 `dispatch_bf16=False` 时生效。同节点 dY 仍均分。

在各节点启动训练进程前，给锁定版本的 SHMEM 配置本机独立日志目录。框架侧传 `"auto"` 即可，独立验证入口用 `--backward-dispatch-qp-weights auto`。

```bash
export SHMEM_LOG_LEVEL=INFO
export SHMEM_LOG_TO_STDOUT=0
export SHMEM_LOG_PATH="$(mktemp -d)"
```

自动模式按端口数估算平面相对带宽，再均分给使用该平面的 QP。因此端口数只能作为初始权重，实际吞吐仍需验证。缺少路由记录、同一 rank 的跨机 peer 映射不一致、权重全等或配置不适用时，该 rank 沿用原调度。开启 Python INFO 日志可查看本 rank 是否获得权重。也可以直接传入按物理 QP 编号排列的已核验权重，长度为 `training_udma_qps()`。省略参数时沿用原调度。

要复现已测的 P1 训练路径，使用下列运行参数。整网按模型实际 shape、保存策略和路由负载配容量。

| 项目 | BF16 | W8A8 |
|---|---|---|
| 训练入口 | `bf16_mega_moe` | `fp8_fp4_mega_moe` |
| `SymmBuffer` | `mma_type="bf16xbf16", need_grad=True` | `mma_type="fp8xfp8", need_grad=True` |
| 路由 Gate/Up | `gmm1_save_type="bf16"` | `gmm1_save_type="mxfp8"` |
| 共享专家 | `num_shared_experts=1`，传共享 W1/W2 | `num_shared_experts=1, shared_precision="mxfp8"`，传共享 W1/W2 |
| 共享 Gate/Up 与 X 重传 | `save_shared_gate_up=True, save_dispatched_x=False` | `save_shared_gate_up=True, save_dispatched_x=False, dispatch_bf16=False` |

- 按 P1 的全融合路径接入时，`shared_backward` 和 `dispatch_rebuilder` 留空，由反向 kernel 处理共享梯度和 X 重传。框架侧若已有共享反向或重传流程，按该 microbatch 登记相应回调，由回调提供结果，避免重复执行。
- `max_recv_tokens` 要覆盖最繁忙 EP rank 的实际接收行数。P1 均衡、每卡 4096 token、TopK8 时为 32768 行。真实路由下用整网的接收峰值配置。
- 每机 8 个 EP rank 且按节点连续编号时，传 `ranks_per_node=8`。其他分组布局用 `0`。
- W8A8 路由权重用 `prepare_w8a8_weights(w1, w2, weight_quant="2d")` 准备，通过 `prepared_weights=` 传给算子。框架可在同一权重版本内复用量化结果，参数更新后重新准备。

构建与运行依据见 [MegaMoE README](../../experiments/megamoe/README.md) 和 [依赖锁](../../dependencies.lock.json)。
