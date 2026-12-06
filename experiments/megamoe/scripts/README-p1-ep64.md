# P1 W8A8 EP64 跑分与打点

用 8 台 Ascend 950、每台 8 张卡。脚本固定 P1（1T）均衡输入，每卡 `M4096/H7168/F2560/TopK8`，8 个路由专家加 1 个共享专家，前反向融合共享专家，权重用 2D MXFP8，反向由算子重传 X。此脚本默认使用 mask 14。前向 X Dispatch 和反向 dX Combine 用 MTE，前向 Y Combine、反向 X 重传及 dY Dispatch 用 UDMA。可用 `P1_UDMA_MASK` 覆盖，例如传 `12` 可复现前向全 MTE 的基线。

## 1. 在节点 0 放好已编译的 wheel

八台都进入对应的 Torch/torch_npu 环境并加载 CANN。源码使用包含 `run_p1_ep64.sh` 的同一个 `train-w8a8` 提交。下面假设源码目录和结果目录在八台可访问的 Share 上。

需要两份 wheel。性能版编译时 `DEEPEP_MEGAMOE_TIMER=OFF`，打点版用 `DEEPEP_MEGAMOE_TIMER=ON`。两份都开启 `DEEPEP_BUILD_MEGAMOE`、`DEEPEP_MEGAMOE_UDMA` 和 `DEEPEP_MEGAMOE_BENCH_LAUNCH_BARRIER`，`DEEPEP_MEGAMOE_TIMER_DETAIL=OFF`。两个 wheel 可以同名，脚本按目录区分。已编好这两份就直接执行下方命令。

先在节点 0 改这五个值，然后整段复制执行。两个 wheel 路径可从各自构建日志的 `[BUILD] Installed:` 查到。

```bash
export DEEPEP_REPO="/mnt/share/你的目录/DeepEP"
export P1_SHARED_DIR="/mnt/share/你的目录/p1-ep64"
export MASTER_ADDR="节点0的通信IPv4"
PERF_WHEEL="/绝对路径/性能版/ascend_deepep-版本.whl"
TIMER_WHEEL="/绝对路径/打点版/ascend_deepep-版本.whl"

export MASTER_PORT=29571 P1_RUN_ID=p1-w8a8-ep64-01
(
  set -euo pipefail
  test -f "$DEEPEP_REPO/experiments/megamoe/scripts/run_p1_ep64.sh"
  test -f "$PERF_WHEEL"
  test -f "$TIMER_WHEEL"
  commit=$(git -C "$DEEPEP_REPO" rev-parse HEAD)
  wheels="$P1_SHARED_DIR/wheels/$commit"
  mkdir -p "$wheels/perf" "$wheels/timer"
  if [[ -f "$wheels/SHA256SUMS" ]]; then
    # 已有发布记录时，确认与本次指定的两个文件一致。
    cmp -s -- "$PERF_WHEEL" "$wheels/perf/$(<"$wheels/perf/wheel.txt")"
    cmp -s -- "$TIMER_WHEEL" "$wheels/timer/$(<"$wheels/timer/wheel.txt")"
  else
    cp -- "$PERF_WHEEL" "$wheels/perf/"
    cp -- "$TIMER_WHEEL" "$wheels/timer/"
    printf '%s\n' "${PERF_WHEEL##*/}" > "$wheels/perf/wheel.txt"
    printf '%s\n' "${TIMER_WHEEL##*/}" > "$wheels/timer/wheel.txt"
    (
      cd "$wheels"
      sha256sum -- "perf/$(<perf/wheel.txt)" "timer/$(<timer/wheel.txt)" > SHA256SUMS.tmp
      mv -- SHA256SUMS.tmp SHA256SUMS
    )
  fi
  (cd "$wheels" && sha256sum -c SHA256SUMS)
  printf 'export DEEPEP_REPO=%q\nexport P1_SHARED_DIR=%q\nexport MASTER_ADDR=%q\nexport MASTER_PORT=%q\nexport P1_RUN_ID=%q\n' \
    "$DEEPEP_REPO" "$P1_SHARED_DIR" "$MASTER_ADDR" "$MASTER_PORT" "$P1_RUN_ID" \
    > "$P1_SHARED_DIR/ep64.env"
)
```

如果构建时已经执行过 `run_p1_ep64.sh build`，上面两个 wheel 路径直接填 Share 的 `wheels/<commit>/perf/` 和 `wheels/<commit>/timer/` 下的文件。

<details>
<summary>只编好一份时，补齐缺的版本</summary>

在跑分专用 Python 环境中执行。缺打点版就用 `ON`，缺性能版就把第一行改为 `TIMER=OFF`。构建结束后，把日志中的新 wheel 路径填回上面的命令。

```bash
TIMER=ON
DEEPEP_BUILD_MEGAMOE=ON DEEPEP_MEGAMOE_UDMA=ON \
  DEEPEP_MEGAMOE_BENCH_LAUNCH_BARRIER=ON DEEPEP_MEGAMOE_TIMER="$TIMER" \
  DEEPEP_MEGAMOE_TIMER_DETAIL=OFF \
  bash "$DEEPEP_REPO/experiments/megamoe/scripts/build.sh"
```

</details>

## 2. 八台各启动一次

在每台机器的 Bash 终端执行下面三行。第一行用第 1 步实际的 Share 路径。第二行只在每台改两个值，节点编号依次为 `0` 到 `7`，IP 填本机与其他节点互通的通信 IPv4。节点 0 的 IP 要与 `MASTER_ADDR` 相同。八台使用同一个 `ep64.env`，并在同一时段启动。

```bash
source /mnt/share/你的目录/p1-ep64/ep64.env
NODE_RANK=0 LOCAL_IPV4=本机通信IPv4
bash "$DEEPEP_REPO/experiments/megamoe/scripts/run_p1_ep64.sh" run "$NODE_RANK" "$LOCAL_IPV4"
```

默认占用主节点 TCP 29571–29576。遇到端口冲突，在第 1 步改 `MASTER_PORT`，并换一个新的 `P1_RUN_ID`。两份 wheel 校验一致时会直接复用。

## 3. 看结果

节点 0 显示 `EP64 report and traces` 后，用下面的命令查看性能摘要。

```bash
cat "$P1_SHARED_DIR/runs/$P1_RUN_ID/summary.json"
```

- `summary.json` 记录实际使用的通信 mask，以及前反向和配对的 kernel、完整 Event P50 与 MFU。计时关 Timer，每轮取 64 卡最慢值。
- `perfetto/all_rank_forward_trace.json` 和 `perfetto/all_rank_backward_trace.json` 是默认 rank 0–7 的 Perfetto 图。最慢 rank 的图在 `perfetto-slowest/`，64 卡原始打点在 `capture/timer/`。合并图各 rank 用自己的相对时间起点。
- `node-0/` 到 `node-7/` 下的 `kernel.log`、`event.log`、`capture.log` 是各节点启动日志。打点只采一对前反向，用于看流水和核对输出，正式 P50 取自性能版。
