# MegaMoE 固定 Owner 负载均衡

## BF16 UDMA 合入与八卡验收（2026-12-10）

带 UDMA 的 BF16 训练 wheel 默认使用 `udma_stages=31`。五个位依次选择前向 Dispatch（1）、前向 Combine（2）、反向 X/p Redispatch（4）、反向 dY Dispatch（8）和反向 dX Combine（16）。显式设置 `udma_stages=0` 可走 MTE 对照。

`BalancedBF16Buffer` 的 `replica_weight_udma=False` 默认使用 MTE 预取副本权重。设置 `replica_weight_udma=True` 可请求前向异步 UDMA GET，需要副本槽、前向 Dispatch UDMA、备用 QP 和普通 Home 镜像。32 group 的实测配置使用 QP 0–31 传输 Token，QP 32–55 拉取副本权重。VMM 外部 Home 权重读取与反向副本权重恢复继续走 MTE。调整默认值的提交沿用验收 wheel 的 `api_protocol=6`、`balance_protocol=4` 和 10-word 前向描述符。

### 合入来源

- `Gff0323/DeepEP_xx@f70f22d` 的 18 个 BF16 优化提交，加上 VMM 参数校验和紧凑副本缓冲、核内反向恢复、WideM 调度。保留本分支的 Rank Prefix planner 和 65,536 源 token 上限。
- `xixing-321/DeepEP` 的 `train-w8a8@f90ad02`。适配 BF16 五阶段 UDMA、port-weighted QP、整行 Combine（`6eece21`）、Unpermute 提前退出修复（`8327dbf`），以及 `1d9941a` 的 BF16 `UnpermuteBackward` 双缓冲写回与两槽预取。
- 前向副本权重 GET 参考本仓 W8A8 的 `9adabfc`、`9f04a75` 和 `546db7e`。同时修复 `Aiv0CrossRankSync`，发跨 rank 完成信号前先汇合本卡所有 AIV0 生产者。

### 实测结果

单机 8 张 Ascend 950DT，P1 每卡 4096 token，`H=7168, F=2560, E=64, TopK=8`。三档复用冻结路由、Rank Prefix planner、BF16 Gate/Up 保存、共享专家融合和 X/p replay。源码 `e41b2df`，验收 wheel SHA256 为 `7dad4b88cf4517dddaca2f6a33dc5e2596b13be26b8d8322041e6401d4983efc`。下表为 12 个样本的 P50，配对耗时先在同 rank、同 microbatch 相加，再取八卡最大。

| 配置 | 数值及路由 | 前向 ms（墙钟 / Event） | 反向 ms（墙钟 / Event） | 配对 ms（墙钟 / Event） | 配对 MFU（墙钟 / Event） |
| --- | ---: | ---: | ---: | ---: | ---: |
| `mask=0` | 552/552 | 11.380 / 11.179 | 23.084 / 22.980 | 34.601 / 34.317 | 81.46% / 82.13% |
| `mask=31` + MTE 权重 | 552/552 | 11.358 / 11.172 | 22.944 / 22.772 | 34.356 / 33.969 | 82.04% / 82.98% |
| `mask=31` + 前向 GET | 552/552 | 11.833 / 11.627 | 22.990 / 22.801 | 34.837 / 34.396 | 80.91% / 81.95% |

前向 GET 缩短了副本权重就绪区间，但首个副本 GEMM 的 W1 等待中位数仍约 7.14 µs。代表帧中，GET 在前向主核前新增约 0.553 ms 的 Home 镜像发布。两批 GET 正式测时都收齐八卡样本，进程随后在退出阶段触及 75 秒时限。P1 按实测最快的 MTE 权重路径设为默认。

- PR #1 在 `M=49,152` 下完成前反向，两档接收容量和历史参考的 40/40 项摘要逐位一致。65,536 源容量查询通过，65,537 被拒绝。
- VMM 外部 Home 权重与 `mask=31` 共存，552/552 通过，每卡对称窗口减少 840 MiB。
- `seq=129` 和 `seq=257` 的直通、单热点和逆序 microbatch 反向均通过。

完整拆解、原始日志和六份八卡 Perfetto JSON 归档在实验目录 `p1-1t-ep8-flexbal/bf16-udma-mask31-20261210`。

## 初始实现记录

本分支在上游 `19eadebe3529f7af1a04319b5bc20ee545afeaae` 的 BF16 MegaMoE 前反向上增加动态副本执行。
迁移的是 FlexBal 的固定 Owner、`copies / source_quota / physical_ids` 和梯度归主契约。
模型的逻辑路由、参数形状和优化器归属保持不变；当前不接 FSDP。

**EP32/64 待测版本**已覆盖 CPU 路由、窗口布局和屏障协议。EP32/64 的跨机 SHMEM 通信、BF16 数值和性能需在分配机时后验收。

## 1. 本版范围

| 项目 | 当前实现 |
| --- | --- |
| 计算 | BF16 训练，Gate/Up → SwiGLU 与路由权重相乘 → GMM2 |
| 分组 | Host `tile` 支持 EP2/4/8/16/32/64，在线比例 planner 支持 EP8/32/64，所有 rank 同序调用 |
| 专家 | 每 rank `L=1..32` 个固定 Home，`S=0..32` 个额外副本槽，`P=L+S<=64` |
| 参数 | 连续 canonical BF16 `W1[L,2F,H]`、`W2[L,H,F]` |
| 路由 | 逻辑 int32 ID，token 内 TopK 不重复；原 token/TopK 顺序与概率不变 |
| 保存 | `bf16`、`mxfp8`、`none`；`mxfp8` 只改变保存的激活，GEMM 仍为 BF16 |
| 前向 | AIV1 拉取 W1，AIV0 拉取 W2，每 256 个输出通道放行对应 GMM tile |
| 反向 | `gradient_return="tile"` 在融合核内发布 dW tile、按 tile 归主，`"staged"` 使用独立归主核 |
| 自动微分 | 返回原输入形状 dX/dP，原 Home 参数形状 dW；支持多前向后逆序反向和梯度累加 |
| 空执行 | 空 Home、无副本、未启用槽位均可；Owner 没有本地 token 仍接收远端 dW |

`need_grad=True` 是首版的必要配置。`torch.no_grad()` 可以只跑前向，但仍使用训练的前乘路由权重语义，不切换到原推理的后乘语义。前向调度 1 可通过 `fuse_shared_and_redispatch=True` 接入一个 BF16 共享专家和反向 X/p 重派发。权重须使用 canonical 布局。
H/F 仍须满足原 BF16 对齐与 UB 约束；新增 8 KiB copy scratch 会使少数原本刚好占满 AIV1 UB 的 H 不再合法，构造阶段会检查。

## 2. 逻辑路由如何映射

`source_counts[source, logical_expert]` 是本次调用真实路由的计数，只有这个小表需要复制到 CPU 并交换。
不会 all-gather 全部 TopK 或 token。确定性 Host planner 产生：

| 字段 | 含义 |
| --- | --- |
| `copies[rank,S]` | 副本的逻辑专家 ID，未启用位置为 `-1` |
| `source_quota[source,expert,destination]` | 源 rank 发给目标执行 rank 的精确 route 数 |
| `execution_counts[rank,P]` | 每个物理槽实际执行的 route 数 |
| `physical_to_logical[rank,P]` | 前 L 槽固定 Home，后 S 槽为副本 |
| `contributors[expert]` | 有正配额的 `(rank,slot)` 集合，空 Home 不计作贡献者 |
| `digest` | 包含布局、容量、源计数和配额的校验摘要 |

源 rank 对展平后的逻辑 ID 做稳定排序，得到每个专家的源内 ordinal，再用 quota 前缀决定目标。
最终物理 ID 为 `destination * P + slot`，scatter 回原 token/TopK 顺序。
新版 MegaMoE 的 Dispatch/Combine 因此可以直接沿物理专家工作，dX/dP 仍经保存的 route 元数据回到原 token/TopK slot。

planner 优先把热 Owner 的热点专家按 `tile_rows` 搬给轻载 rank，新副本至少获得 `min_transfer_rows` 行。
尾数精确保留，不能截断以适配 `max_recv_tokens`。
当 identity 已满足容量时，迁移同时需要降低峰值接收行数，并严格降低
`max_rank sum_slot ceil(execution_rows / tile_rows)`。这防止“行数更平衡、计算 tile 反而更多”的退化。
当 identity 超容量时，先尝试平衡和容量修复，收益门槛不能阻止合法的容量修复。

这仍是启发式策略，不保证找到所有存在的可行分配，也不是旧版经过标定的 step-time 成本模型。
目前不预测权重传输、HBM 竞争和梯度归主耗时。调用者也可用 `plan_from_quota` 提交自己的合法策略。
所有 plan 数组为独立的、不可解冻的只读存储；每次执行重新验证真实 counts、digest、容量及资源一致性。

### MoonEP+ 与 X/p 重建

`BalancedBF16Buffer(..., planner="moonep_plus", replica_slots=L)` 在 EP8 上运行历史 MoonEP 放置算法。默认策略名为 `tile`。两种策略共用源卡计数收集、源配额校验、物理 ID 重映射以及同一执行器。MoonEP+ 在 AIV 上判断固定归属峰值是否超过均值的 1.15 倍，容量允许时低偏斜直通。设备输出目标卡配额与副本顺序，Host 对源卡／目标卡的专家行区间求交并生成精确 source quota。完整调用耗时包含这些步骤。

设置 `save_dispatched_x=False` 时，每次训练前向先设置 `buffer.dispatch_rebuilder` 为接收本次物理 ID 张量的函数。回调返回与原生 BF16 相同布局的 UInt8 缓冲，依次为按物理专家、源 rank、源内 token/slot 排列的 X 和 p，每段按 512 字节对齐。框架可以闭包捕获本 microbatch 的输入；算子为每次前向独立保留回调和物理 ID。调用完成后 `buffer.last_counts` 可查看本 rank 的设备实收行数，顺序为物理专家槽。上卡验证直接比较此值和 `last_plan.execution_counts[rank]`。

## 3. 模式 1 和实际权重流水

本版建议先使用 **模式 1**：它先发 GMM1，再发 GMM2，与本版“全部副本 W1，再全部副本 W2”的复制顺序一致。
模式 0 的代码路径也保留同一个 copy service，但首个 GMM2 可能等待其他专家 W1 搬完才能轮到自己的 W2。
因此不能根据“模式 0 可执行”推导其效率与模式 1 相同；须用独立构建作对照。
仓库原默认仍是模式 0，下面的构建命令显式选择模式 1。

每次有副本的前向按以下依赖执行：

1. 原始 Home 参数复制到本次调用私有的 execution weights 的前 L 槽。
2. 独立 native publication kernel 把 Home W1/W2 发布到 SHMEM 后缀镜像，并完成跨 rank 发布屏障。
3. 融合 MegaMoE 开始。AIV1 原有循环同时推进 Dispatch、Combine、GMM2 completion credit 和副本复制。
4. 每个 AIV1 负责不重叠的 strided 8 KiB 权重块。每次 copy 都等待其 MTE3 目标写入完成后返回，随后再 poll GMM2 completion，避免占住单个 completion credit。
5. AIV0 在调度 1 的 SwiGLU 完成后搬 W2。在交错调度 0 中提前搬 W2，保证 GMM2 进度独立于下一次 Gate/Up 交接。两个投影均在各自条带的最后一次写入完成后更新本 worker 的 64 字节 ready line。
6. CopyService 不等待 token ring 的 slot credit。即使第一波就是副本，或者 Dispatch 的环槽等待 AIC 消费，权重服务仍能推进；循环退出条件也包含 pending copies。

因此权重搬完后，等待就绪位的 AIC 会在**同一次融合 kernel 内**继续计算。
Dispatch/Combine 的原协议仍然负责 token 通信，不需要在 Python 中暂停算子、搬完权重再重新启动 GMM。
每个 worker 用递增计数发布本槽连续完成的 256 通道条带。W1 同一条带覆盖 Gate 和 Up 两段，AIC 的 128 通道配对 tile 等待它所属的条带。W2 的计算 tile 与发布粒度均为 256 个输出通道。

整次计划没有副本时，跳过 publication、ready allocation、AIV1 copy 和梯度归主 kernel；S=0 时也直接借用原参数。
配置了 S>0 但本次回退 identity 时，仍分配 P 槽 execution tensors 并复制 Home，保留物理槽布局。
Host 统计、校验和重映射开销仍然存在。

## 4. 反向与跨 microbatch 生命周期

反向使用本次前向保存的物理执行权重和槽位映射。`gradient_return` 选项在 buffer 构造时跨卡核对，每个 microbatch 随前向记录自己的配置。
`gmm1_save_type=none` 的重算也读取这些 execution weights，不依赖后来一次前向的副本缓存。

默认的 `gradient_return="tile"` 在同一个融合反向核内完成归主。

1. P0 复用原有的跨 rank 同步，发布本次反向的 epoch 和各槽位是否有有效输入行。epoch 随实际反向执行顺序递增。
2. AIC 将有副本的 Home 梯度 tile 写入最终输出，将副本梯度 tile 直接写入执行卡的 SHMEM partial 区。dW1 和 dW2 都在完整 K 维计算及 Fixpipe 写回后发布各自的 128 × 256 tile 标记。
3. 各 AIV1 完成本地 P1 的 SwiGLU 反向并发布 dZ/Hp 后即可归主。每个 worker 独占一组输出 tile，在同一专家、同一投影内最多查看八个待办位置。对应 Home 和所有有行副本都发布后，按 rank、slot 顺序用 FP32 求和，一次舍入回 BF16。空 Home 从零开始，空副本跳过。AIC 可继续做其他 GEMM，AIV0 继续回传 dX。
4. P5 前的既有屏障保护本次梯度读取及下一次窗口复用。有副本的 tile 模式只分配 Home 大小的梯度输出。直通计划走原物理反向。

`gradient_return="staged"` 保留原实现，供同 wheel 对照。融合核计算 P 个物理槽的 dW，随后独立归主核依次执行以下步骤。

1. entry barrier 等所有 rank 的本次物理反向完成。
2. 把副本槽 partial dW 写到本 rank SHMEM scratch；publication barrier 保证可读。
3. Owner 以本地 Home partial 为初值，按固定 rank/slot 顺序拉取其逻辑专家的副本 partial，在 FP32 中求和，再写 BF16 Home dW。
4. exit barrier 确保每个 Owner 读完后，scratch 才能被下一次调用复用。

这是 **SUM，不除副本数或 EP 大小**。原 native GEMM 的 partial dW 已是 BF16；FP32 归并并不恢复 GEMM 的未舍入 FP32 累加器。
拆分专家会改变归约分组并增加 partial 舍入，设备结果应做容差比较，不能要求与未拆分专家逐位一致。

权重镜像、梯度 scratch 和屏障 counter 使用与原 token 窗口分离的后缀。
连续屏障使用 uint32 模序号与半区间比较，允许快 rank 的下一阶段到达覆盖上一阶段信号，并处理序号回绕。

每次 autograd context 独立保留 execution weights、physical map、路由保存状态及 dispatched X。
原始参数也保留在 `save_for_backward` 中，用于检测错误的中途 optimizer update。
各 rank 须按相同顺序调用前向和反向；调用序号检查可在 native collective 前发现不同 microbatch 的反向次序。
同一 buffer 切换 NPU 调用流仍沿用原 runtime 的 stream wait；所有反向完成后才能销毁 buffer。

Python preflight 能集体传播输入、plan 和准备阶段错误，但不承诺恢复任意设备异常。
native 内部分配 OOM、进程退出等仍按分布式作业失败处理。

## 5. 内存与性能边界

一个 BF16 专家的 W1/W2 总字节数为 `B_weight = 6*H*F`。
除原参数、原 token 窗口和激活保存外，本版每 rank 主要新增：

| 项目 | 近似字节数 |
| --- | --- |
| SHMEM Home 权重镜像 | `L * B_weight` |
| SHMEM 副本 partial dW scratch | `S * B_weight` |
| 每个尚未反向的 execution weights（S>0） | `(L+S) * B_weight` |
| 前向 ready | `2 * (L+S) * AIC数量 * 64` |
| 独立物理 partial dW | staged 或直通调用为 `(L+S) * B_weight`，有副本的 tile 调用直接写归主输出与 SHMEM |
| 有副本时的归主输出 | `L * B_weight` |
| tile 标记区（配置 S>0） | 每个物理槽、每个 dW1/dW2 输出 tile 各 64 字节，另计有效行标记和 epoch |

控制区、2 MiB 对齐、plan 元数据及原反向 scratch 另计。
例如 H=7168、F=2048 时，每专家权重为 84 MiB；L=S=32 时，SHMEM 权重/梯度后缀约 5.25 GiB，单个未反向 context 的 execution weights 另需约 5.25 GiB。
不要只根据空闲副本槽数选择 S，必须同时预算多 microbatch 保存和反向峰值。

### FlexBal 流水覆盖范围

| 位置 | 当前分支 | 对重叠的影响 |
| --- | --- | --- |
| 前向副本权重 | 核前复制并发布 Home 权重，核内 AIV1 搬 W1，AIV0 搬 W2，各按 256 个输出通道放行 | 调度 1 下 AIV0 完成本组 SwiGLU 并释放输入后搬 W2，AIC 可以消费已经发布的条带 |
| 反向副本权重 | autograd 持有每次前向的 execution weights，直接供 dHp/dX 使用 | FlexBal 的反向按块拉取 W2/W1 是节省镜像驻留的另一种路径，本配置无需二次搬权重 |
| 反向 X/p | OpenPangu 的 `save_dispatched_x=False` 在进入融合反向前调用框架 redispatch | 这项开销仍在完整反向内，FlexBal V4 的该保存策略也有核外重派发 |
| 权重梯度 | 有副本时按 tile 归主。保存 Gate/Up 的 tile 模式对被复制的 Home 和对应副本依次计算 dW2、dW1、dX，其余专家在 P3 计算 dW1 | 保留原来的 dO 读者释放屏障。无副本、staged 归主及不保存激活的路径沿用原排程 |
| Owner 工作者 | 每个核组用 AIV1 归并，AIV0 负责 dX Combine，P5 等本地和远端完成 | FlexBal 中可选的双 AIV 分摊归主工作未接入。单纯增加 worker 可能与 dX 通信竞争 |

对照来源为 [FlexBal 反向流水和 V4 配置](https://github.com/WanhaoZhang/FlexBal/blob/1f7c9c5fec2a4b5e5abf65ded0b0d98364aea8e2/docs/report.md)。

Timer 的 `AIC_BW_DW1/2` 包含需要发布的 tile 的 Fixpipe 完成及标记写入。逐 tile 明细的 `gradient_tile_published` 标识这次 WGrad 是否发布了归主信号。`AIV_BW_OWNER_DW1_WAIT`、`AIV_BW_OWNER_DW2_WAIT` 记录所选 tile 的就绪确认及等待，候选查找发生在该区间之前。`AIV_BW_OWNER_DW1_SUM`、`AIV_BW_OWNER_DW2_SUM` 覆盖实际搬运、累加和回写。EP8 导出器在同一份反向 all-rank JSON 保留这些区间。不同 lane 的时间可重叠，性能以每次八卡最大完整反向时间为准。下文历史数据对应 staged 实现，tile 路径尚待编译和设备验收。

## 6. API 示例

```python
import os
import torch
import torch_npu
from deep_ep_experimental.megamoe import (
    StoreGroup, BalancedBF16Buffer, balanced_bf16_mega_moe,
)

torch.npu.set_device(int(os.environ["LOCAL_RANK"]))
group = StoreGroup.from_env(bf16=True)
buffer = BalancedBF16Buffer(
    group, num_experts=group.size() * 4,
    num_max_tokens_per_rank=4096, num_topk=4,
    hidden=7168, intermediate_hidden=2048,
    replica_slots=2, max_recv_tokens=32768,
    need_grad=True, gmm1_save_type="bf16",
)

# x: BF16 [B,H]; ids: int32 [B,K] logical IDs; p: BF16/FP32 [B,K].
# w1/w2 are the original local Parameters, [4,2F,H] and [4,H,F].
buffer.x, buffer.topk_idx, buffer.topk_weights = x, ids, p
buffer.prepare(x.shape[0])
y = torch.empty_like(x, requires_grad=False)
balanced_bf16_mega_moe(y, w1, w2, buffer)
y.backward(dy)
print(buffer.last_plan.receive_counts)

buffer.destroy()
group.close()
```

示例容量不是任意路由的上界。实际分配无法落入接收容量/副本预算时，调用会明确失败，不能丢 token。
可以先调用 `plan = buffer.make_plan(B)` 查看 counts/copies，再以 `plan=plan` 固定本次策略；真实 counts 不匹配时拒绝执行。

## 7. 构建和验收

在本分支的仓库根目录、已有 CANN/SHMEM 环境中运行。负载均衡 planner 额外需要 NumPy（测试版本 1.26.4）；普通接口保持延迟加载，不要求导入时加载 planner。

```bash
export DEEPEP_MEGAMOE_BF16_FORWARD_SCHEDULE=1
bash experiments/megamoe/scripts/build.sh

export DEEPEP_SHMEM_ENDPOINT=tcp://127.0.0.1:29862
torchrun --standalone --nproc-per-node=2 \
  experiments/megamoe/tests/bf16/test_balanced_mega_moe.py \
  --expect-schedule 1 --save bf16 --loops 10
```

同一入口比较原 `SymmBuffer/bf16_mega_moe` 与新接口，先销毁原 runtime 再创建新 runtime。
覆盖 identity、热点、空 Owner、多 microbatch 前向/逆序反向，并比较 Y/dX/dP/Home dW。
`--loops` 报告各 rank 最大的完整公开前反向墙钟时间，包含动态 planner、Host 交换、重映射、权重准备和梯度归主。
脚本输出误差指标和阈值；它是 smoke gate，不代替原有 ATK 与大模型精度验收。

建议 NPU 验收矩阵：

| 维度 | 配置 |
| --- | --- |
| EP | `--nproc-per-node=2/4/8` |
| 保存 | `--save bf16/mxfp8/none` |
| p | `--probability-dtype bf16/fp32` |
| 容量边界 | 默认 B=257；补 B=1、256、8193（显存允许） |
| 物理槽位 | 默认 L=2/S=2；`--home 32 --replica-slots 32`；S=0 |
| clipping | `--clamp 0` 和 `--clamp 0.5` |
| 调度 | 分别以环境变量 1、0 重建，运行时对应 `--expect-schedule` |

CPU 验证可在无 NPU 环境执行：

```bash
python -m pytest -q \
  experiments/megamoe/tests/bf16/test_balancing_plan.py \
  experiments/megamoe/tests/bf16/test_balancing_semantics.py \
  experiments/megamoe/tests/bf16/test_balanced_public_api.py \
  experiments/megamoe/tests/bf16/test_balance_layout.py \
  experiments/megamoe/tests/bf16/test_balance_barrier.py \
  experiments/megamoe/tests/bf16/test_replica_forward_protocol.py \
  experiments/megamoe/tests/bf16/test_megamoe_peer_rows.py
```

CPU suite 分别验证：独立 float64 数学对照、真实稳定重映射、真实 PyTorch autograd 状态所有权、C++ 实际共享布局/复制游标、异步屏障模型。
原生代码采用上游 AscendC/CATLASS 原语，但仍须以上述 NPU gate 确认编译、可见性、进展和舍入行为。

2026-11-30 的本地集成验证连同原 BF16/public API、packaging、Store、runtime 回归共 **164 passed、150 subtests passed、1 skipped**；唯一 skip 为缺少 `torch_npu` 的框架兼容性检查。
共享 C++ 布局覆盖 288 组配置，屏障模型覆盖 576 个异步调度；P64 peer-row 测试分别以 fast-path 0/1 编译执行。
`git diff --check`、Python compileall 和 NPU 验收入口 `--help` 通过。没有运行 NPU 编译或设备测试。

<a id="large-ep-bf16"></a>

### BF16 多机 EP32/64 验收

EP 是进程组的总 rank 数。每节点使用 8 卡时，EP32 使用 4 个节点，EP64 使用 8 个节点。`ranks_per_node=8` 描述连续的节点内 rank 编号。所有节点须在同一 SHMEM 可直接访问的通信域内，能解析组内每个 peer 的对称窗口。每个节点使用同一 Ascend950 wheel、CANN、SHMEM 和前向调度 1。

| 路径 | EP | 容量和槽位条件 |
| --- | --- | --- |
| Host `tile` | 2、4、8、16、32、64 | Home 数 L 为 1 到 32，副本槽 S 为 0 到 32 |
| 在线 `moonep_rank_proportional` | 8、32、64 | S=L，每个 rank 的输入路由数一致，单卡接收容量须覆盖规划结果 |
| 历史 `moonep_plus`、`moonep_rank` | 8 | S=L |

EP16 可继续用两台八卡节点运行 `test_balanced_mega_moe.py --ranks-per-node 8` 验收 Host `tile`。

三条路径均要求全组物理槽数 `EP × (L+S) ≤ 2048`。H/F 的对齐和 UB 约束在创建 buffer 时检查。接收容量按物理路由行计，三次前向后逆序反向会同时保留三个微批的状态。

从仓库根目录运行以下 CPU 命令可重建路由，也可直接使用交付的 `ep32/routes.npz` 或 `ep64/routes.npz`：

```bash
python3 experiments/megamoe/tests/bf16/p1_large_ep_routes.py --ep 32 --out "$PROJECT/ep32"
python3 experiments/megamoe/tests/bf16/p1_large_ep_routes.py --ep 64 --out "$PROJECT/ep64"
```

在分配的每个节点使用本次运行专用的 `OUT` 共享目录，设置可达的 `MASTER_ADDR` 和唯一的 `NODE_RANK`（从 0 开始）。为此次作业预留不同的 `MASTER_PORT`、`SHMEM_PORT` 和 `SHMEM_PORT+2`。在无其他作业使用这些端口时，示例如下：

```bash
export NNODES=4 MASTER_PORT=29600 SHMEM_PORT=29700
export ROUTES="$PROJECT/ep$((8 * NNODES))/routes.npz"
export OUT="$PROJECT/runs/$RUN_ID/ep$((8 * NNODES))"
bash experiments/megamoe/scripts/run_large_ep_bf16.sh
```

EP64 将 `NNODES` 设为 8 后重新设置 `ROUTES` 和 `OUT`。脚本先比较小形状的 Y、dX、dP、路由和共享权重梯度，覆盖跨节点副本、空 Home、1.15 倍阈值及三次前向后逆序反向。随后运行 P1 单层门禁。全局 64 个路由专家，H=7168、F=2560、TopK=8，每卡 4096 个 token 和一个共享专家。三种策略回放相同输入，固定归属峰值为 71107 行，均值 32768 行，共用容量 71168。门禁逐项比对物理 ID、配额、实际接收量及每个 Home 的权重梯度。

计时使用三种带共享专家融合和反向 X/p 重派发的公开调用。`fixed-fused` 使用 Host tile 接口和零副本槽，其耗时含 Host 校验和映射。`tile-fused` 启用 Host 放置及副本。`C-fused` 启用设备在线比例放置及副本。各执行正序和逆序两批，每批每种策略 6 个样本。汇总先取每个前、反向阶段最慢 rank 的墙钟时间，再按微批配对相加，输出 P50/P95 和各 rank 的 PyTorch 峰值分配字节。原始数值和每卡计时在 `OUT/{gate,first,reverse}`，汇总在 `OUT/summary.json`。

### OpenPangu 2.0-Pro 的 EP8 BF16 对照

使用前向调度 1 的同一个 wheel。每卡 4,096 token，H=5,120、F=1,792、48 个路由专家、TopK=8、无共享专家。两组都保存 BF16 Gate/Up，反向按对应物理路由重派发 X/p，接收容量为 71,168 行。固定归属下的最忙卡为 71,107 行，卡间 max/mean 为 2.170013。单专家 MaxVio 定义为最大行数除以平均行数再减一，在此 shape 取到上限 5。

将输出目录设为 `OUT`。将 FlexBal 提交 `1f7c9c5f` 的历史参考实现 `experiments/framework/v4/project/comparisons/matched-chain-policy-v1/planner_contract.py` 的路径设为 `ORACLE`，将一组空闲八卡可用的 SHMEM TCP 地址设为 `DEEPEP_SHMEM_ENDPOINT`。以下命令从仓库根目录运行。

```bash
t=experiments/megamoe/tests/bf16
python "$t/prepare_openpangu_ep8.py" --oracle "$ORACLE" --out "$OUT"
torchrun --standalone --nproc-per-node=8 "$t/test_balanced_mega_moe.py" \
    --online-moonep-plus --seq 96 --home 6 --replica-slots 6 --topk 8 --probability-dtype bf16 --clamp 10
torchrun --standalone --nproc-per-node=8 "$t/openpangu_ep8.py" \
    --phase gate --routes "$OUT/routes.npz" --out "$OUT/results/gate"
for pair in first/off first/on second/on second/off; do
    torchrun --standalone --nproc-per-node=8 "$t/openpangu_ep8.py" \
        --phase performance --arm "${pair#*/}" --routes "$OUT/routes.npz" --out "$OUT/results/$pair" || exit 1
done
python "$t/summarize_openpangu_ep8.py" "$OUT/results"
```

主 kernel 计时在每个方向开始前做设备同步与跨 rank 对齐，避免上一轮反向的尾部等待进入下一轮前向。汇总先取每次八卡最大值，再取 12 次中位数。完整调用另用同步墙钟采样。planner、权重发布、X/p 重建和 Owner SUM 使用独立的同步诊断轮次，各项中位数不能直接相加。

#### Planner 与核内分段打点

使用同一份 routes.npz 和上述 EP8 torchrun 配置启动 `openpangu_ep8_diagnostics.py --routes "$OUT/routes.npz" --arm on --phase host --out "$OUT/host"`。每种 phase 写到单独目录。

| phase | 采样内容 |
|---|---|
| host | 12 次主机轻量打点，保留每个 rank 的 planner、校验／计数通信、主机配额、物理重映射时间区间。 |
| linked | 同一步的两次 CPU/NPU profiler 采样，可在 Chrome trace 里关联 MoonEP/ 标记、Gloo 集合通信、AIV 放置和融合 kernel。 |
| ablate | 轮换实测在线、回放三个控制通信结果、传入已计算的 plan、直接复用 plan、再复用物理 IDs，各 10 次。回放仅用于同一份冻结输入。 |
| control | 实际发起定长张量集合通信，分别替换 planner 的三处或整条调用的七处对象收集。三种模式各 12 次，并测 8 次对象打包、长度收集、载荷收集和解包。 |
| timer | 使用相同 schedule 1 的 `DEEPEP_MEGAMOE_TIMER=ON` wheel，分别指定 `--arm off` 和 `--arm on`，写出各 rank 前反向的原生 Timer 缓冲。 |

host、linked、ablate 和 control 使用正式性能 wheel。timer 的二进制可用 `deep_ep_experimental.megamoe.timer.bf16.trace_parser.export_rank(directory, rank)` 从 0 到 7 逐卡解码为按 AIC/AIV、wave 和专家显示的 trace。所有诊断都先执行正式路径并检查逐物理槽实收。ablate 和 control 还对照在线路径的 Y、dX、dP、dW1、dW2。
### Ascend/MoonEP rank 设备规划

`planner="moonep_rank"` 适用于 EP8，要求每卡候选副本槽数等于 Home 专家数。通过原有 BF16 调用入口使用，每个 microbatch 在 AIV 上根据本次 TopK 做直方图、跨卡计数汇总、MoonEP 分配和稳定物理路由映射。Home 峰值不超过平均值的 1.15 倍且容量足够时直通。执行缓冲及路由映射随 microbatch 保存，反向沿前向的物理映射重建并对 Owner 求和。前向先校验输入和调用顺序，在权重发布前统一确认执行准备。Gloo 用单轮定长张量传成功状态，发生错误时再交换诊断。

在线执行后可读取 `buffer.last_plan.physical_ids`、`buffer.last_plan.mapping` 和 `buffer.last_plan.status_words`。这些设备张量和 `buffer.last_counts` 都在读取时返回独立副本。跨流读取或显式调用 `buffer.last_plan.check_status()` 时，当前流先等待生产流。显式读取 `buffer.last_plan.snapshot` 才同步计数、配额和副本表到主机。传入显式 `FixedOwnerPlan` 时，`buffer.last_plan` 返回已验证的不可变计划。

设备实现源自 [Ascend/MoonEP rank planner d8495c4](https://gitcode.com/Ascend/MoonEP/blob/d8495c4745ba6310b40eddbdb9e3e9ef7b2c2b5d/npu_patch/native/kernels/planning.cpp)，适配了 DeepEP 的对称窗口、1.15 倍直通和物理专家槽输出。

#### 按来源比例分配副本行数

`BalancedBF16Buffer(..., planner="moonep_rank_proportional")` 启用 EP8/32/64 在线设备配额。阈值、专家副本位置和各目的地的专家行数沿用 `moonep_rank`。对于在多个 rank 执行的专家，每个目的地按各来源剩余行数占比分配其需求，先取整数部分，再按小数余数从大到小补齐，同余数按来源 rank 升序处理。最后一个目的地接收剩余行。每个来源的行数、每个副本的行数都严格守恒。核内 `SOURCE_QUOTA` 记录这一步。来源高度集中的专家能分散的程度受实际来源分布约束。

`planner="moonep_rank_prefix_proportional"` 在同一 EP8 AIV 核中按 Owner 供需前缀生成目的配额，再按目的 rank 升序选择剩余行数最多的本地专家。保留 1.15 倍直通、按来源比例分配和固定 Owner 梯度归主。P1 对照可在 `p1_ep8.py` 传入 `--planner` 选择两种策略。

在冻结路由上，`openpangu_ep8.py --phase gate --gate-arms off rank proportional` 核对五项数值、每个 Home 专家的权重梯度、物理 IDs、来源配额和逐槽实收。性能采样用 `--phase performance --arms off rank proportional`，第二批反序。两批各六步，汇总用 `summarize_openpangu_ep8.py RESULTS --arms off rank proportional`。

用 Timer wheel 运行 `openpangu_ep8_quota_trace.py --routes ROUTES --out RAW --arms off rank proportional`。对每组执行 `export_ep8_quota_trace.py RAW/ARM OUT/ARM`，输出 `bf16_all_ranks_forward_trace.json` 和 `bf16_all_ranks_backward_trace.json`。前向含同一次调用的设备 planner 和融合前向，反向含融合反向。每个 rank 使用本卡设备周期作为时间基准。

## BF16 共享专家与输入重传

训练场景可在构造 `BalancedBF16Buffer` 时设置 `fuse_shared_and_redispatch=True`，调用 `balanced_bf16_mega_moe` 时通过 `shared_l1_weights` 和 `shared_l2_weights` 传入本地的两份连续 BF16 权重。权重形状分别为 [1, 2F_shared, H] 和 [1, H, F_shared]，F_shared 为 64 的倍数。

开启后，在线 planner 先提交物理路由与准入状态。前向主核依赖 planner 的设备流事件，首个 AIC 阶段计算共享 Gate/Up，AIV 同时准备首波物理行。AIV1 推进首波 token dispatch 与副本 W1 拉取。AIV0 完成路由 SwiGLU 并排空副本 W2 搬运后，复用 UB 执行共享 SwiGLU。AIC 在路由 GEMM 后计算共享 Down，按行组发布结果供 Unpermute 消费。反向与共享 dHp、dX 和 dW 计算并行发布及收取 X/p。重传按本次前向保存的物理行序恢复输入，所有 EP 卡完成收取后才复用对称窗口发送 dY。

默认关闭时沿用 `save_dispatched_x` 和框架 dispatch_rebuilder 的调用方式。开启时由算子重传，框架应保持 `dispatch_rebuilder=None`。路由权重的副本梯度继续归到各自参数 Owner，共享权重返回本地梯度。
