# W8A8 FlexBal validation and reproduction

## Execution changes

- W8A8 training rounds its paired Gate/Up wave budget to the two-group Combine turn. On the measured 28-AIC P1 workload the wave grows from three to four 256-row groups. The budget follows the existing device and shape calculation.
- The prepared MXFP8 shared-weight API accepts the framework's forward and dgrad planes. Shared backward workspace accounting uses the configured shared width and counts, including when the BF16 weight addresses are absent.
- In peerwise backward (B0), an Owner acquires each contributing helper's phase-0 publication before reading activity for that generation. This includes helpers without a token or weight edge into that Owner.
- D1 freezes ordered physical assignments for testing and keeps per-call routes, offsets and mapping alive through backward. D2 can use a separate weight rendezvous for an explicit replay. Production online calls still use MoonEP. Reading a plan's public diagnostics returns an isolated tensor snapshot on demand.
- Wide FlexBal backward publishes one table of padded expert offsets per rank. The [Pangu200B Full E256 P90 qualification](w8a8-pangu200b-ep8.md) covers the original single-change device result and its separate precision runner.

FlexBal uses the existing EP and shape guards. The explicit plan checks the ordered EP group, fixed homes, valid active guests, per-rank capacity, and actual logical-to-physical assignments before launch. CPU checks cover EP2/4 and EP16/32/64/128, including non-eight-aligned local expert counts, zero homes, rank IDs above 63 and across eight-rank groups. The tested device configuration is eight ranks on one Ascend 950 node. Larger EP and other queue/topology combinations still need multi-node device qualification.

## Historical EP8 device results

The matched comparison used node 56, 28 AIC, 4096 tokens/rank, H7168, F2560, TopK8, eight home experts, public 2D fused MXFP8 shared weights, registered routed weights, native BF16 dW, and all five UDMA stages. Both wheels used CANN 9.2.1 with `TIMER=OFF`. The tested source was `08c61b1` with test-only oracle `00829cd`, against `628cfa29`. On the measured FlexBal path, the tested source's alternate dZ wait was disabled by the balance map. The original PR retained the target's non-FlexBal dZ wait protocol. The current integrated PR has separate source provenance and requires its own device qualification.

| Routes | Full F+B Event P50, ms | Full F+B Event P95, ms | Forward kernel P50, ms | Backward kernel P50, ms |
| --- | ---: | ---: | ---: | ---: |
| Skew | 23.700 → 23.273 | 24.436 → 24.041 | 7.319 → 7.179 | 15.709 → 15.742 |
| Equal | 21.109 → 20.694 | 21.835 → 21.399 | 7.002 → 6.804 | 14.986 → 15.555 |
| Dual-role | 27.511 → 27.618 | 28.215 → 28.554 | 8.466 → 8.391 | 16.318 → 16.442 |

Each bucket had four launch pairs with 30 timed calls per arm and pair. Full F+B takes the maximum of the same-rank F+B duration for each sample. Independent main-kernel timing is reported separately. The skew candidate reached 74.69% forward and 68.13% backward P50 MFU, using 756.9408 TFLOP/s per rank. The dual-role full Event P50 increased by 0.39%. Three reverse-order microbatches across each of the three buckets matched the independent reference and baseline for Y, dX, dP, logical counts, routed dW1/dW2 and shared dW1/dW2, for 576 bitwise matches. FP32 dW is checked in the CPU reference suite and has no result in this three-bucket device comparison.

### Single-variable device checks

These separate skew comparisons on node 56 used public 2D, registered VMM, native BF16 dW and `TIMER=OFF`. Changes are candidate minus control in full F+B Event, in ms. A screen has 30 or 60 calls per arm and supports a keep-or-defer decision for this workload.

| Control → test | Launch pairs / calls per arm | P50 Δ | P95 Δ | Decision |
| --- | --- | ---: | ---: | --- |
| Four groups `c2867c1` → three groups `a8b2ec5` | 4 / 120, both orders | +0.646 | +0.638 | Keep four groups. Three groups were slower in all four pairs, with P50 95% interval [+0.319, +0.925] ms. |
| `c2867c1` → B2 private dW2 range `9aafdd0` | 4 / 120, both orders | +0.104 | +0.114 | Defer. P50 95% interval [−0.118, +0.444] ms ruled out the 0.3 ms improvement threshold. The early main-kernel improvement did not persist. |
| `c2867c1` → B4a paired BF16 publication `79ee8ce` | 1 / 30, screen | +0.105 | +0.213 | Defer. Strict precision passed and a separate Timer capture verified fewer fences. Full Event did not improve in the screen. |
| B4a `79ee8ce` → B4b dW2 publication range `83b2a2a` | 2 / 60, screen, both orders | −0.113 | −0.409 | Defer. Ranges were exercised and P1 precision passed. P50 changed by −0.231 and +0.095 ms in the two pairs. |
| `c2867c1` → F3 replica GMM2 batching `481eeff` | 1 / 30, screen | +0.271 | −0.071 | Defer. Strict skew and equal precision passed. The full Event median regressed in the screen. |
| `c2867c1` → B5 owner last-round sharing `42ad292` | 1 / 30, screen | −0.121 | +0.130 | Defer. Precision passed and the P50 interval [−0.461, +0.343] ms crossed zero. |
| `c2867c1` → B5.2 packed BF16 guest partials `678f487` | 1 / 30, screen | +0.127 | −0.072 | Defer. The packed path passed its device poison and strict precision checks. The screen showed no full Event median gain. |

Two launch orders used the same `44563a0` wheel, with 30 calls per mode. D1 and D2 loaded the same explicit skew plan, and online planning produced the same ordered assignments. Online / D1 / D2 full Event P50 was 23.312 / 36.156 / 35.332 ms and 23.106 / 37.174 / 36.307 ms. D2 saved 0.824 and 0.868 ms relative to D1, while adding 12.019 and 13.201 ms relative to normal online execution. Setup was outside these warm measurements and per-call validation remained inside. The extra time appeared outside the native forward interval. Online remains the production default.

The earlier B1 backward weight pulls and resident-cache guard at `f97307f`, and the earlier B4 automatic dY QP parser at `191829e`, were validated on a separate branch using CPU tests and a CANN 9.2.0 build and import without devices. That lineage is outside this PR's device qualification. B4a and B4b in the table refer to BF16 gradient publication.

## Reproduce

Build each source checkout in its own Python environment on Linux/aarch64. Use the same Torch and torch_npu versions for both arms. The measured setup used Python 3.11.6, Torch `2.10.0+cpu`, torch_npu `2.10.0.post7` and CANN 9.2.1. The repository builder checks compatibility against its minimum CANN version and locks CATLASS and SHMEM through [dependencies.lock.json](../../../dependencies.lock.json). Run the following in each activated environment with the selected CANN environment sourced. The builder installs its wheel into that environment.

```bash
source "$CANN_ROOT/set_env.sh"
export PYTHON="$(command -v python)"
export DEEPEP_BUILD_MEGAMOE=ON DEEPEP_MEGAMOE_UDMA=ON
export DEEPEP_MEGAMOE_TIMER=OFF DEEPEP_MEGAMOE_TIMER_DETAIL=OFF
export DEEPEP_MEGAMOE_BENCH_LAUNCH_BARRIER=ON
bash experiments/megamoe/scripts/build.sh
python -m pip install -r experiments/megamoe/tests/requirements.txt
```

Use the same test checkout and activate each wheel's environment in turn. Execute from the PR checkout root. Generate the fixtures once and use separate result directories for each arm. All three generated fixtures reproduce the historical ordered logical routes from synthetic inputs. The CPU tests verify the logical int32 SHA256 for each case and require no route archive.

```bash
python experiments/megamoe/tests/w8a8/prepare_flexbal_p1.py p1-routes

runner=experiments/megamoe/tests/w8a8/run_flexbal_training.py
common=(--seq 4096 --hidden 7168 --ffn 2560 --topk 8 --expert-per-rank 8
        --flexbal --flexbal-proportional --fuse-shared-and-redispatch --public-2d-vmm
        --weight-quant 2d --routed-master-dtype bf16 --weight-grad-dtype bf16
        --save-gmm1-output mxfp8 --no-save-dispatched-x --save-shared-gate-up
        --seed 20260825 --topk-weight-dtype bf16 --swiglu-limit 10 --routed-scaling-factor 2.5
        --forward-dispatch udma --forward-combine udma --backward-redispatch udma
        --backward-dispatch udma --backward-combine udma)
case=skew
capacity=71168  # equal: 32768; dual: 51200
fixture=(--routes "p1-routes/$case.npz" --max-recv-tokens "$capacity")
out="p1-results/${ARM:?set ARM to baseline or candidate}/$case"
python -m torch.distributed.run --standalone --nproc-per-node=8 "$runner" \
  "${common[@]}" "${fixture[@]}" --reverse-check --skip performance --output "$out/precision"
python -m torch.distributed.run --standalone --nproc-per-node=8 "$runner" \
  "${common[@]}" "${fixture[@]}" --microbatches 1 --warmup 5 --loops 30 --skip precision --output "$out/event"
python -m torch.distributed.run --standalone --nproc-per-node=8 "$runner" \
  "${common[@]}" "${fixture[@]}" --kernel-benchmark device --warmup 5 --loops 30 --skip precision --output "$out/kernel"
```

The fused clipped reference uses CANN `cann_ops_nn`. Check `report.json` for per-rank bitwise precision, plan hashes, VMM registration and the per-sample and rank-max timing arrays. Keep the route and plan fingerprints identical across the A/B arms. Use both launch orders on dedicated devices. For host-only regressions, install PyTorch, NumPy and pytest in a CPU environment and run:

```bash
PYTHONPATH=experiments/megamoe/python:. python -m pytest -q experiments/megamoe/tests
```

The runner's optional `--plan-mode replay --execution-plan plan.npz` uses explicit validated assignments after online control. The archive requires `physical_ids[EP, tokens, TopK]` and `mapping[EP, 2 * home]` int32 arrays. Mapping rows keep the home experts first, followed by active guest expert IDs or `-1` for unused slots. Add `--replay-control independent` to test the independent rendezvous. These test-only controls preserve ordered assignments and compare independently from the online timing runs.
