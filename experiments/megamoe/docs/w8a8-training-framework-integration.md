# MegaMoE W8A8 训练框架接入

适用版本为 `train-w8a8@1d9941ad`。框架通过 `SymmBuffer(mma_type="fp8xfp8", need_grad=True)` 选择 W8A8 训练，再调用 `fp8_fp4_mega_moe`。

要走「共享专家前反向融合 + 算子内 X 重传」，创建 buffer 时指定 `num_shared_experts=1`、`save_dispatched_x=False`，每次前向传入两份共享 BF16 权重。`shared_forward`、`shared_backward` 和 `dispatch_rebuilder` 均保留默认值 `None`。

## 共享反向与 X 重传

| 设置 | 实际行为 |
| --- | --- |
| `num_shared_experts=0`（默认） | 只计算路由专家，调用时省略共享权重。 |
| `num_shared_experts=1`，传 `sw1/sw2`，共享前反向回调均为 `None` | 共享专家前向和反向分别融合在对应的 MegaMoE kernel 中。 |
| `num_shared_experts=1`，传 `sw1/sw2`，设置 `buf.shared_backward` | 框架回调计算共享 `dX/dW1/dW2`，算子将共享 `dX` 与路由 `dX` 合并。`shared_forward` 仍可保留 `None`，继续使用融合前向。 |
| `save_dispatched_x=True`（默认） | 反向复用前向保留的专家侧 X。 |
| `save_dispatched_x=False`，`buf.dispatch_rebuilder=None` | 反向 kernel 按本次前向的路由表，从源卡重传 X。 |
| `save_dispatched_x=False`，设置 `buf.dispatch_rebuilder` | 反向调用框架回调，取得已重建的专家侧 X、对应 `p` 和适用的 scale。 |

`backward_redispatch` 选择重传所用的 `"udma"` 或 `"mte"`。开启重传由 `save_dispatched_x=False` 控制。发布 UDMA 构建的五段训练通信默认走 UDMA。

`gmm1_save_type="mxfp8"`（W8A8 默认）保存路由 Gate/Up，`"none"` 在反向重算路由 GMM1。`save_shared_gate_up=True`（默认）独立地将共享 Gate/Up 保存为 BF16。改成 `False` 后，共享反向从本地 X 和共享 W1 重算。这两项都可以和算子内 X 重传一起用。

框架接管时，应在对应 microbatch 的前向前设置回调。共享反向回调接收 `(x, sw1, sw2, gate_up, dy, limit)`，返回一个无参等待函数，取出 `(shared_dx, shared_dw1, shared_dw2)`。X 重建回调是无参函数，可返回 `(x_bf16, p)`、`(x_h, scale_h, p)` 或 `(x_h, scale_h, x_token, scale_token, p)`。`dispatch_bf16=True` 时应返回 BF16 原值或带 token 向操作数的五元组。五元组在保存路由 Gate/Up 时允许两项 H 向输入都为 `None`。重建行序按本地专家、源 rank、源 token／TopK slot 排列，`p` 保持前向 dtype。异步回调在交付结果前应把等待事件排到消费流上。

## 路由权重与 `prepared_weights`

| 输入 | 框架怎么传 | 用途 |
| --- | --- | --- |
| 路由原权重 `w1/w2` | 作为算子位置参数传入。省略 `prepared_weights` 时传连续 BF16 权重。使用 `prepared_weights` 时原权重可为 BF16 或 FP32。 | 保留模型参数的 autograd 连接，梯度按原权重的布局返回。 |
| 路由预量化权重 `prepared_weights` | 调用 `prepare_w8a8_weights(w1, w2, weight_quant="2d")`，将返回的两份对象作为关键字参数传入。 | 每份对象携带正向和 dgrad 两个布局的 MXFP8 数据与 E8M0 scale，以及准备流和就绪事件。 |
| 共享权重 `sw1/sw2` | 传连续 BF16 原权重，形状为 `[1, 2F_shared, H]` 和 `[1, H, F_shared]`。 | `shared_precision="mxfp8"`（默认）由封装准备共享投影的量化操作数，`"bf16"` 使用 BF16 投影。 |

`prepared_weights` 与位置参数 `w1/w2` 一起传。它覆盖路由专家的 MXFP8 计算操作数，当前公开训练接口没有独立的共享 `prepared_weights` 参数。裸 `(FP8 数据, scale)` 权重对属于量化推理入口的传法。

默认 `weight_quant="2d"` 从 BF16 数值做 `32×32` 块量化，正向和转置方向使用同一份 FP8 数值。`"1d"` 分别沿两个方向的 K 轴量化。预量化结果可跨同一权重版本的多个 microbatch 复用，优化器更新后由框架重新准备。使用 `gmm1_save_type="none"` 时，反向重算还需要前向方向的 W1 操作数。

路由权重支持标准布局 `[E_local, 2F, H]` / `[E_local, H, F]`，也支持 Megatron 布局 `[E_local, H, 2F]` / `[E_local, F, H]`。W1 的输出通道按 Gate、Up 排列，`E_local = E_global / EP`。

## 框架调用示例

下面配置一个本地共享专家，保存路由和共享 Gate/Up，并在反向由算子重传 X。

```python
import torch
from deep_ep_experimental.megamoe import (
    SymmBuffer,
    fp8_fp4_mega_moe,
    prepare_w8a8_weights,
)

# 每个 EP rank 用一致的配置创建 buffer。ep_group 是已初始化的 EP 组。
buf = SymmBuffer(
    ep_group,
    num_experts=E_global,
    num_max_tokens_per_rank=max_tokens_per_rank,
    num_topk=K,
    hidden=H,
    intermediate_hidden=F,
    mma_type="fp8xfp8",
    need_grad=True,
    num_shared_experts=1,
    shared_precision="mxfp8",
    save_shared_gate_up=True,
    gmm1_save_type="mxfp8",
    save_dispatched_x=False,
)

# 每个权重版本准备一次。w1/w2 保持为框架原参数。
prepared = prepare_w8a8_weights(w1, w2, weight_quant="2d")

# 每个 microbatch 绑定路由输入和输出。
buf.topk_idx = ids        # 连续 int32 [B, K]，元素为全局专家 ID
buf.topk_weights = p     # 连续 BF16 或 FP32 [B, K]
y = torch.empty((x.shape[0], H), device=x.device, dtype=torch.bfloat16)

fp8_fp4_mega_moe(
    y, w1, w2, buf, sw1, sw2,
    x=x,                 # 连续 BF16 [B, H]
    prepared_weights=prepared,
)
```

- `x` 也可绑定到 `buf.x`，随后省略 `x=`。同一次调用的所有张量都应位于 buffer 所在的 NPU。`y` 使用独立的新输出存储，接口原地写入并返回 `None`。
- `ranks_per_node` 默认是 `8`。不同的等量、按节点连续编号布局可显式传入实际值。`max_recv_tokens` 可省略以使用自动容量，也可按最忙专家卡的接收行数显式指定。
- `cumulative_local_expert_recv_stats` 可选，接收一个 int32 `[E_local]` 张量，并按调用累加专家接收计数。`activation_clamp` 可选，默认无裁剪。`recipe=(1, 1, 32)`、`activation="swiglu"` 和 `fast_math=True` 使用默认值。
- 原生 dW 默认 FP32。框架要直接获取时，在前向传 `weight_grad_out=(dw1, dw2)`，融合共享反向时也可传四项 `(dw1, dw2, dsw1, dsw2)`。每项与对应权重同形、同设备，连续且互不重叠。反向覆盖写这些缓冲，对应参数的 autograd 梯度由框架从缓冲取用。省略 `weight_grad_out` 时，按普通 autograd 路径取梯度，`.grad` 跟随参数 dtype。也可用 `weight_grad_dtype=torch.bfloat16` 显式选择原生 BF16 写回。

## 源码入口

- [SymmBuffer 构造及默认值](https://github.com/xixing-321/DeepEP/blob/1d9941ad94491b54700efcc9b9ead0f09bc214f8/experiments/megamoe/python/deep_ep_experimental/megamoe/api.py#L118)
- [权重准备函数和公开前向签名](https://github.com/xixing-321/DeepEP/blob/1d9941ad94491b54700efcc9b9ead0f09bc214f8/experiments/megamoe/python/deep_ep_experimental/megamoe/api.py#L1192)
- [W8A8 autograd 的共享专家和重传选路](https://github.com/xixing-321/DeepEP/blob/1d9941ad94491b54700efcc9b9ead0f09bc214f8/experiments/megamoe/python/deep_ep_experimental/megamoe/_w8a8.py#L307)
