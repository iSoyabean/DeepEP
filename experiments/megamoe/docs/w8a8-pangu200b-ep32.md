# Pangu200B W8A8 EP32 qualification

## Changes under test

The EP32 build combines seven `train-w8a8` changes for expert-zero replay scheduling, prepared shared MXFP8 weights, training wave alignment, small-hidden UDMA, and raw FP32 weight-gradient validation. The first local change aligns the unclipped shared MXFP8 backward with CANN SwiGLUGrad before BF16 writeback. Both the generic and double-buffered shared MXFP8 paths preserve that operation order. The shared metadata fix identifies the MX path before the routed dY address is bound.

Expert-zero replay prepares X while dZ producers are still running. The regular and opportunistic dW2 consumers both check `D_WGRAD_READY` for each worker. For physical slot 0 they also check `DZ_DONE`. The FlexBal fast path with nonzero stripes publishes one `DZ_DONE` counter with a worker-count threshold, while the ordinary layout uses a flag per vector worker. Both consumers use the same [readiness contract](../csrc/kernels/mega_moe/common/mega_moe_w8a8_dz_ready.hpp). The dY worker count comes from the same launch dimension as the CANN kernel, which reports it as `int64_t`.

## Measured EP32 scope

The device comparison used baseline `790786be01453b1ebaab7cc3588c0487bfac25d3` and synchronized source `7137ed2a18ce27379a4ddd85e30587a3c80481d8`. The latter has Git tree `de6bd3e00d35addd6259e60ccc66b7e47034164d`, also the tree of the reviewable [production revision `76e1db2`](https://github.com/iSoyabean/DeepEP/commit/76e1db280b72c35e65be62ff4eb62cc73ac2077d). The two arms each ran once on the same four Ascend 950DT nodes with eight ranks per node and 32 AIC per device. Both used CANN 9.2.1, Python 3.12, PyTorch 2.10.0 with torch_npu 2.10.0.post7, all five UDMA stages, and `TIMER=OFF`.

The fixture has 4,096 tokens per rank, H3584/F1792, TopK8, 256 routed experts, one same-width shared expert per rank, and receive capacity 78,080. The route fixture is a frozen projection of aggregate expert counts. The high-skew route has a 2.377× max-to-mean receive ratio under the original expert ownership. Token co-selection and tensor values are synthetic. Both arms use source-proportional FlexBal, native BF16 dW, BF16-rounded TopK weights, 32×32 MXFP8 weights, no SwiGLU clipping, and routed scale 1.

| High-skew ON, ms | Baseline P50 / P95 | Synchronized P50 / P95 | P50 reduction |
| --- | ---: | ---: | ---: |
| Complete F+B Event | 11.706 / 12.213 | 10.479 / 10.701 | 10.48% |
| Independent F+B main kernels | 11.123 / 11.312 | 9.947 / 10.160 | 10.57% |

Each arm used five warm-up calls and 30 samples. For each series, pair forward and backward within the same sample and rank, take the maximum over all 32 ranks, then compute P50 and P95. Main-kernel MFU uses the same modeled operation count for both arms and a peak of 864 TFLOP/s per device. It rose from 44.35% to 49.59% (+5.24 percentage points). The measured delta covers the synchronized tree as a whole. Each individual contribution remains unisolated.

Separate strict precision launches passed 256/256 fields per bucket for balanced ON and high-skew ON on both arms. The eight fields per rank were Y, logical counts, dX, dP, routed dW1/dW2, and shared dW1/dW2. Each bucket also matched the 256 output hashes and all 32 rank placements across revisions. Middle-skew synchronization, other placement modes, and FP32 dW on this EP32 fixture still need device validation.

## Repeat the qualification

Build in separate clean checkouts using the same locked SDKs and runtime. Set `DEEPEP_BUILD_MEGAMOE=ON`, `DEEPEP_NPU_ARCH=Ascend950`, `DEEPEP_MEGAMOE_UDMA=ON`, `DEEPEP_MEGAMOE_BENCH_LAUNCH_BARRIER=ON`, `DEEPEP_MEGAMOE_TIMER=OFF`, and `DEEPEP_MEGAMOE_TIMER_DETAIL=OFF`. Reproducing the table requires the original high-skew benchmark route. Make its `int32` `[32,4096,8]` NPY file available to all ranks and check its SHA-256 against `a5094967e6ff29e4471c0ee4222ecb324318b4f91cc52a2ed8a6b0547bd1ed81`. The command below shows the precision settings for each node. [MegaMoE build instructions](../README.md#2-编译安装) · [FlexBal training runner](../tests/w8a8/run_flexbal_training.py)

```bash
export DEEPEP_SHMEM_ENDPOINT="tcp://${MASTER_ADDR}:${SHMEM_PORT}"
torchrun --nnodes=4 --nproc-per-node=8 --node-rank="$NODE_RANK" \
  --master-addr="$MASTER_ADDR" --master-port="$MASTER_PORT" --max-restarts=0 \
  experiments/megamoe/tests/w8a8/run_flexbal_training.py \
  --seq 4096 --hidden 3584 --ffn 1792 --topk 8 --expert-per-rank 8 \
  --routes "$ROUTES_NPY" --max-recv-tokens 78080 --seed 20260825 \
  --data-profile random --weight-quant 2d --routed-master-dtype bf16 \
  --weight-grad-dtype bf16 --weight-grad-out --topk-weight-dtype bf16 \
  --fuse-shared-and-redispatch --shared-precision mxfp8 --save-shared-gate-up \
  --save-gmm1-output mxfp8 --shared-activation swiglu --swiglu-limit 0 \
  --forward-dispatch udma --forward-combine udma --backward-redispatch udma \
  --backward-dispatch udma --backward-combine udma --flexbal --flexbal-proportional \
  --skip performance --compare-fixed-dw --output "$PRECISION_OUT"
```

The measured worker additionally supplied prepared 2D shared weights outside the timed region and used the corresponding 2D shared reference, imported the installed wheel first, and logged output dtype, shape and hashes. Hold those worker adaptations fixed for a matched replay. The checked-in runner now passes the selected native dW dtype to both routed references, which matches the dedicated dtype adaptation used in the device runs.

Use a separate launch with `--skip precision --warmup 5 --loops 30` for timing, with its own output directory and ports. Keep the rendezvous and SHMEM ports distinct for each launch. Collect both Event and profiler arrays from the matched wheel and route. Qualify timing against an independent precision launch with the same settings. The final PR checkout adds CPU-tested verification changes and documentation after the measured production tree. It still needs an end-to-end device run with its checked-in driver.
