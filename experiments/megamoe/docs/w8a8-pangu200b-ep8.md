# Pangu200B W8A8 Full EP8 device qualification

## Padded offsets

The backward pipeline publishes one rank-local table of 64-row-padded expert offsets for a FlexBal balance map with more than 32 physical expert slots. Consumers read the prefix by index after the existing pipeline barrier. Smaller tables and calls without a balance map keep the existing offset paths. Padding, route order, gradient layout and reduction order follow the existing implementation. See [the prefix helper](../csrc/kernels/mega_moe/common/mega_moe_w8a8_pad_prefix.hpp) and [the CPU regression](../tests/w8a8/pad_prefix_test.cpp).

## 28-AIC result

The device comparison tested `9231dc4e0a1e1eb71d41a42989ed4a300d8e7801` against the single-change `7508c5ba3a415c58af88bea1cbc995e3d0fd2c2c`. Use one Ascend 950DT node with 28 AIC per device, EP8, Full E256 with 32 home experts per rank, 4,096 tokens per rank, H3584/F1792/TopK8, and a same-width fused shared expert. Both builds used CANN 9.2.1, Python 3.11.6, PyTorch `2.10.0+cpu`, torch_npu `2.10.0.post7`, all five UDMA stages and `TIMER=OFF`. Both used ordinary prepared routed weights, shared MXFP8 2D, native BF16 dW and BF16-rounded TopK. The route fixture projects training-log expert counts. Token co-selection, weights and activations are synthetic. The fixture uses SwiGLU limit 0 and routed scale 1.

Full dev P90 `on` used three process-launch pairs in AB/BA/AB order. Each launch had five warmup calls and 30 samples. Each complete Event takes the maximum same-rank forward-plus-backward duration over all eight ranks. The profiler collects an independent main-kernel series. The table shows the median of the three launch quantiles, in ms.

| Metric | `9231dc4` P50 / P95 | `7508c5b` P50 / P95 |
| --- | ---: | ---: |
| Full F+B Event | 16.242 / 17.119 | 15.162 / 15.785 |
| Backward main kernel | 11.796 / 12.320 | 10.025 / 10.660 |

The median-of-launch Event P50 decreased by 6.65%. Each launch pair improved, by 0.925, 1.279 and 1.075 ms, respectively. Pooling the 90 samples per arm, P50 improved by 1.079 ms (6.62%) with a descriptive 95% interval of [0.823, 1.303] ms. Full Event P95 improved by 1.263 ms. Independent backward-kernel P50 improved by 1.692 ms, and the forward P50 interval crossed zero. These results cover the two tested wheels and this fixture. The integrated PR binary needs its own device run. Candidate protection on equal and P50 routes, holdout performance, and the full three-mode rotation remain open. The separate Owner queue-stagger candidate `c1cecd2` has a same-stack build and import check. Its device timing is pending.

## Reproduce the scoped gate

Use the [W8A8 builder instructions](w8a8-flexbal-validation.md#reproduce) to build each revision in its own environment. Keep `DEEPEP_MEGAMOE_BENCH_LAUNCH_BARRIER=ON`, `DEEPEP_MEGAMOE_TIMER=OFF`, and the same device mapping, host and runtime for both arms. The supplied `Pangu200B_EP8_Benchmark.zip` has SHA-256 `d20f3ae2bde7fd59f3d19fb69f04787b59a8705fedfb932bf03f3f1a28a4da6a`. Keep its `e256_dev_p90` route unchanged. The `routes/e256_dev_p90.npy` SHA-256 is `b9e58e7ef350fcbb45f3d0c7f2f1051dc9df8ca89679a7c5165df5c100b3ebd4` and its receive capacity is 47,104.

For the historical pair, set `BENCH_PACKAGE` to the extracted bundle, `DEEPEP_REPO` to the exact clean checkout and `WHEEL_FILE` to that checkout's installed wheel. The package source lock is for `9231dc4`. For `7508c5b`, use a separate `BENCH_SOURCE_LOCK` recording that exact revision and the SHA-256 of each of the five listed source files from its clean checkout. Leave the original source lock intact. On both wheels the public FlexBal path takes 2D shared weights, while ordinary prepared routed weights stay outside the timing loop.

```bash
export PYTHON="$(command -v python)"
export MASTER_ADDR=127.0.0.1 MASTER_PORT=29500
export WARMUP=5 LOOPS=30 INPUT_SEED=20260825
export SWIGLU_LIMIT=0 ROUTED_SCALING=1 SHARED_ACTIVATION=swiglu
wheel_libs=$("$PYTHON" -I -c 'from pathlib import Path; import deep_ep; print(Path(deep_ep.__file__).parent / ".libs")') || exit 1
test -f "$wheel_libs/libshmem.so" || exit 1
export LD_LIBRARY_PATH="$wheel_libs${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
"$PYTHON" "$BENCH_PACKAGE/preflight.py" --case e256_dev_p90 --mode on \
  --phase precision --cpu-only --output "$OUT_ROOT/cpu-preflight"
# Use the runner from this PR checkout with DEEPEP_REPO set to the measured checkout.
"$PYTHON" experiments/megamoe/tests/w8a8/run_pangu_ordered_precision.py \
  "$BENCH_PACKAGE" e256_dev_p90 on || exit 1
export MASTER_PORT=$((MASTER_PORT + 2))
bash "$BENCH_PACKAGE/run_case.sh" e256_dev_p90 on perf
```

Use a fresh `OUT_ROOT` and two adjacent free ports on each launch. The [ordered precision runner](../tests/w8a8/run_pangu_ordered_precision.py) accepts the two measured source SHAs and freezes the bundle launcher and its source adapter. It writes the reference revision and actual runner SHA to `report.json`. Host verification matched its arithmetic functions and transformed driver to the device-run oracle (worker SHA-256 `7cee168ef5713b0131665d3fafb5afe075136685de46f629e5aae8799222b5af`). The original package's `precision` phase remains an independent diagnostic, with its original verdict preserved. On the tested pair it reported differences in dX and shared dW1 under the standalone SwiGLU derivative. The `pangu-unclipped-shared-mxfp8-ordered-v1` reference recomputes Gate, Up and dHp from the original BF16 inputs with separate quantization and GEMMs. It computes the following in FP32 before rounding dGate and dUp to BF16:

```python
denom = 1 + exp(-gate)
sig = 1 / denom
silu = gate / denom
dgate = ((dhp * up) * sig) * (1 + gate * (1 - sig))
dup = dhp * silu
```

Use the rounded gradients to recompute dX and shared dW1 independently. Preserve the original forward, shared dW2, and routed reference, strict equality for all eight outputs on each rank, and the unsplit dW error report. Qualify timing only after both arms pass on their actual physical plan. The tested wheels matched 64/64 actual output hashes, the physical plan with eight replicas and 32,768 received rows on every rank, and the unsplit dW statistics. Bind each timing run to the checked route and wheel SHA. Keep the independent precision, launch logs, per-rank Event and profiler arrays, and all three launch orders.
