# MegaMoE W8A8 训练框架接入

框架通过 `SymmBuffer(mma_type="fp8xfp8", need_grad=True)` 选择 W8A8 训练，再调用 `fp8_fp4_mega_moe`。框架已有共享专家的 MXFP8 权重时，通过 `prepared_shared_weights` 传入。

要走「共享专家前反向融合 + 算子内 X 重传」，创建 buffer 时指定 `num_shared_experts=1`、`save_dispatched_x=False`，每次前向传入两份共享权重。框架自量化时可额外传入预量化操作数。`shared_forward`、`shared_backward` 和 `dispatch_rebuilder` 均保留默认值 `None`。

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

对于每节点 8 rank 的 W8A8 EP16 和 EP32，走 MXFP8 Dispatch 时，发布包默认仅在 `hidden_size < 4096` 启用小 hidden UDMA 调优。可在每个训练 rank 的启动环境中设置 `DEEPEP_MEGAMOE_W8A8_SMALL_H_UDMA=0` 关闭，或设为 `1` 跳过 hidden 门槛。省略该变量或设为 `auto` 使用自动规则。五段传输各自的 UDMA/MTE 选择继续由接口参数决定。

`gmm1_save_type="mxfp8"`（W8A8 默认）保存路由 Gate/Up，`"none"` 在反向重算路由 GMM1。`save_shared_gate_up=True`（默认）独立地将共享 Gate/Up 保存为 BF16。改成 `False` 后，共享反向从本地 X 和共享 W1 重算。这两项都可以和算子内 X 重传一起用。

框架接管时，应在对应 microbatch 的前向前设置回调。共享反向回调接收 `(x, sw1, sw2, gate_up, dy, limit)`，返回一个无参等待函数，取出 `(shared_dx, shared_dw1, shared_dw2)`。X 重建回调是无参函数，可返回 `(x_bf16, p)`、`(x_h, scale_h, p)` 或 `(x_h, scale_h, x_token, scale_token, p)`。`dispatch_bf16=True` 时应返回 BF16 原值或带 token 向操作数的五元组。五元组在保存路由 Gate/Up 时允许两项 H 向输入都为 `None`。重建行序按本地专家、源 rank、源 token／TopK slot 排列，`p` 保持前向 dtype。异步回调在交付结果前应把等待事件排到消费流上。

## 路由权重与 `prepared_weights`

| 输入 | 框架怎么传 | 用途 |
| --- | --- | --- |
| 路由权重位置参数 `w1/w2` | 省略 `prepared_weights` 时传连续 BF16 原权重。使用 `prepared_weights` 时可传 BF16 或 FP32 原权重，也可由框架传同形占位 Tensor 并接管路由 dW。 | 提供 autograd 输入，并确定 dW 的形状和布局。 |
| 路由预量化权重 `prepared_weights` | 传 `prepare_w8a8_weights(w1, w2, weight_quant="2d")` 的结果，或传框架包装好的两份对象。 | 每份对象携带正向和 dgrad 两个布局的 MXFP8 数据与 E8M0 scale，以及准备流和就绪事件。 |
| 共享权重 `sw1/sw2` | 形状为 `[1, 2F_shared, H]` 和 `[1, H, F_shared]`。默认传连续 BF16 原权重。传 `prepared_shared_weights` 时，也可传 BF16 或 FP32 原权重或同形占位 Tensor。 | 提供共享权重的 autograd 输入。框架预量化时，融合 kernel 读取 `prepared_shared_weights` 中的数据。 |

传入 `prepared_weights=(prep_w1, prep_w2)` 时，路由计算读取这两份 MXFP8 操作数。位置参数 `w1/w2` 要与操作数对应同一层、同一权重布局。通常它们是框架的原参数。框架自量化时也可以传占位 Tensor，把 `dW1/dW2` 接回对应的参数。`prepared_weights` 覆盖路由专家，共享专家使用独立的 `prepared_shared_weights`。

### 框架用 DeepEP 准备 MXFP8

优化器更新后执行 `prepared = prepare_w8a8_weights(w1, w2, weight_quant="2d")`。其后每个 microbatch 都将原参数 `w1/w2` 与这对 `prepared` 对象一起传给前向，直到下次权重更新。

每份对象都有 `forward_pair=(数据, scale)` 和 `dgrad_pair=(数据, scale)`。前向读前者，反向用后者计算 `dX` 和 `dHp`。使用 `gmm1_save_type="none"` 时，反向重算 GMM1 还会读取 `prep_w1.forward_pair`。以标准权重布局为例：

| 对象 | `forward_pair` 的 MXFP8 数据 | `dgrad_pair` 的 MXFP8 数据 |
| --- | --- | --- |
| `prep_w1` | `[E_local, 2F, H]` | `[E_local, H, 2F]` |
| `prep_w2` | `[E_local, H, F]` | `[E_local, F, H]` |

两套数据各自配 E8M0 scale。对任一方向的数据形状 `[E_local, N, K]`，该方向的 scale 布局为 `[E_local, N, K/64, 2]`。这里的 `K` 是该方向 GEMM 的归约维。默认 `weight_quant="2d"` 从 BF16 数值做 `32×32` 块量化，正向和转置方向使用同一份 FP8 数值，scale 随布局重新排列。`"1d"` 分别沿两个方向的归约维量化。

### 框架已有自己量化的 MXFP8

框架为 W1、W2 各交付 `forward_pair=(q, scale)` 和 `dgrad_pair=(q, scale)`，共四对。每对都按上表准备成同一 NPU 上的连续 E4M3（`torch.float8_e4m3fn`）数据和 E8M0（`torch.float8_e8m0fnu`）scale 张量。scale 要按各自方向的归约维 K 展开为 `[E_local, N, K/64, 2]`。如果来源是单方向的 `32×32` 块量化，框架可以转置已有 FP8 值并重排块 scale，得到 dgrad 布局。

当前公开的 `prepare_w8a8_weights` 从浮点权重生成这两套布局。下面的框架自量化示例直接使用版本内的 `PreparedW8A8Weight` 封装已有数据。四对操作数在同一个 `weight_stream` 上准备好后记录 `ready`，MegaMoE 在不同流消费时会等这个事件。每个权重版本包装一次，同版本的 microbatch 可以复用。

示例沿用下节的 `buf`、`x`、`ids`、`p` 和共享权重 `sw1/sw2`，使用标准路由布局，由框架通过 `weight_grad_out` 接管路由 dW。`w1_main_grad` 和 `w2_main_grad` 是框架为两个路由参数提供的同形 FP32 累加缓冲区，在梯度累积开始前清零。

```python
import torch
from deep_ep_experimental.megamoe import fp8_fp4_mega_moe
from deep_ep_experimental.megamoe._w8a8 import PreparedW8A8Weight

# 每个权重版本执行一次。四对 (q, scale) 的写入已提交到 weight_stream。
ready = weight_stream.record_event()
prepared = (
    PreparedW8A8Weight(w1_forward_pair, w1_dgrad_pair, weight_stream, ready),
    PreparedW8A8Weight(w2_forward_pair, w2_dgrad_pair, weight_stream, ready),
)

# 占位 Tensor 有标准形状，每个只占一个 BF16 元素的存储。
# requires_grad 让训练调用保留 autograd 边，即使本次 x/p 均不求导。
def weight_placeholder(forward_pair):
    q, _ = forward_pair
    scalar = torch.empty((), dtype=torch.bfloat16, device=q.device)
    return scalar.expand(q.shape).requires_grad_()


w1 = weight_placeholder(w1_forward_pair)  # [E_local, 2F, H]
w2 = weight_placeholder(w2_forward_pair)  # [E_local, H, F]

# 每个 microbatch 执行以下前反向。两个路由 dW 缓冲各自独立。
buf.topk_idx = ids
buf.topk_weights = p
y = torch.empty(x.shape, dtype=torch.bfloat16, device=x.device)
dw1 = torch.empty(w1.shape, dtype=torch.float32, device=w1.device)
dw2 = torch.empty(w2.shape, dtype=torch.float32, device=w2.device)

fp8_fp4_mega_moe(
    y, w1, w2, buf, sw1, sw2,
    x=x,
    prepared_weights=prepared,
    weight_grad_out=(dw1, dw2),
)

# dy 是上游的 BF16 梯度。在完整训练图里由 loss.backward() 触发该反向。
y.backward(dy)

# 在同一流取出 dW，累加到框架对应路由参数的梯度缓冲。
with torch.no_grad():
    w1_main_grad.add_(dw1)
    w2_main_grad.add_(dw2)
```

有 `prepared_weights` 时，路由前向、dgrad 和 GMM1 重算都读取 MXFP8 数据。`w1/w2` 只提供训练图的输入和权重元数据。当前训练入口要求传入这两个位置参数。显式传了 `weight_grad_out` 后，backward 覆盖写 `dw1/dw2`，并继续沿 autograd 返回 `dX/dP`。框架从缓冲取出 dW，按对应参数交给后续梯度归约和优化器。跨流读取时先等待写入完成。本例共享权重 `sw1/sw2` 传真实 BF16 参数，两项 `weight_grad_out` 只接管路由 dW。

如果框架走普通 autograd 梯度返回，可以省略 `weight_grad_out`，从独立占位叶子的 `.grad` 或 hook 接走 dW，再显式交给对应的模型参数。占位叶子的梯度跟随叶子 dtype。需要原始 FP32 dW 时使用上面的显式输出缓冲。

此示例按当前分支源码整理，框架自量化加占位输入的完整链路尚未在 NPU 联跑。

路由权重支持标准布局 `[E_local, 2F, H]` / `[E_local, H, F]`，也支持 Megatron 布局 `[E_local, H, 2F]` / `[E_local, F, H]`。W1 的输出通道按 Gate、Up 排列，`E_local = E_global / EP`。

## 框架自量化共享专家

融合共享前反向使用 `shared_precision="mxfp8"`。框架为共享 W1/W2 提供与标准路由权重相同的双向格式，其中 `E_local=1`，`F=F_shared`。每个方向提供 E4M3 数据、E8M0 scale、生产流和就绪事件。`prepare_shared_w8a8_weights` 在准备时拆分共享 W1 的 Gate 和 Up，将两者的 dgrad 矩阵沿行拼接成 kernel 的 `[2H, F_shared]` 布局，并同步重排 scale。每个参数版本准备一次。

沿用路由示例中的 `weight_placeholder` 和 `PreparedW8A8Weight`。下面的 `shared_w1_mx` 和 `shared_w2_mx` 是框架包好的两份共享操作数，`dsw1/dsw2` 是分别与 `sw1/sw2` 同形的连续 FP32 输出缓冲。

```python
from deep_ep_experimental.megamoe import prepare_shared_w8a8_weights

prepared_shared = prepare_shared_w8a8_weights(shared_w1_mx, shared_w2_mx)
sw1 = weight_placeholder(shared_w1_mx.forward_pair)
sw2 = weight_placeholder(shared_w2_mx.forward_pair)

fp8_fp4_mega_moe(
    y, w1, w2, buf, sw1, sw2,
    x=x,
    prepared_weights=prepared,
    prepared_shared_weights=prepared_shared,
    weight_grad_out=(dw1, dw2, dsw1, dsw2),
)
```

反向完成后，框架从 `dsw1/dsw2` 取出共享 dW，并按对应参数接入梯度累加、归约和优化器。共享 Gate/Up 重算时复用预量化的正向 W1。`prepared_shared_weights` 用于算子内融合共享，外部共享回调沿用各自的输入契约。

W8A8 训练内置的路由和共享权重均默认按 `32×32` 块量化。激活、激活梯度等操作数仍沿各自 GEMM 的归约维分组。

框架也可以传独立量化的两方向权重。以原始权重 `W[N,K]` 为坐标，前向使用 `1×32` 分组，dgrad 使用 `32×1` 分组。dgrad 的值要按 `W.T[K,N]` 的顺序存放，对应 scale 的形状为 `[E_local, K, N/64, 2]`。这样两个方向都沿各自 GEMM 的 K 维每 32 个元素共用一个 scale，现有接口可以直接消费。只有原始 W 的 `32×1` 结果时，还需从源权重准备前向需要的 `1×32` 结果，或由框架改用 `32×32` 块量化派生两向布局。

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
