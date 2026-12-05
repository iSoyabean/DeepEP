#!/usr/bin/env bash
# P1 MegaMoE W8A8 training on 8 nodes x 8 Ascend 950 cards.
set -euo pipefail

usage() {
    cat <<'EOF'
Usage:
  bash run_p1_ep64.sh build
  bash run_p1_ep64.sh run NODE_RANK LOCAL_IPV4

Set DEEPEP_REPO to the matching train-w8a8 checkout on each node.
Set P1_SHARED_DIR to a directory writable and visible on all eight nodes.
Use the same MASTER_ADDR (node 0 IPv4), MASTER_PORT and P1_RUN_ID on all nodes.
Run build once, then run on all eight nodes with NODE_RANK 0 through 7.
Activate a Torch/torch_npu Python environment and source the CANN environment first.
Optional: PYTHON, P1_UDMA_MASK (overrides the wheel default), P1_TRACE_RANKS (default 0-7).
The base port and the following five ports are reserved for this run.
EOF
}

die() { printf 'ERROR: %s\n' "$*" >&2; exit 1; }
case ${1:-help} in
    help|-h|--help) usage; exit 0 ;;
    build) [[ $# == 1 ]] || die "usage: $0 build" ;;
    run) [[ $# == 3 ]] || die "usage: $0 run NODE_RANK LOCAL_IPV4" ;;
    *) usage >&2; exit 2 ;;
esac
action=$1
repo=$(cd "${DEEPEP_REPO:?Set DEEPEP_REPO}" && pwd -P)
mkdir -p "${P1_SHARED_DIR:?Set P1_SHARED_DIR to a common shared directory}"
shared=$(cd "$P1_SHARED_DIR" && pwd -P)
commit=$(git -C "$repo" rev-parse HEAD)
git -C "$repo" diff --quiet HEAD -- || die "Source checkout has tracked changes"
base_python=$(command -v "${PYTHON:-python3}") || die "Python executable unavailable"
export PYTHONNOUSERSITE=1 PYTHONUNBUFFERED=1 OMP_NUM_THREADS="${OMP_NUM_THREADS:-1}"
unset PYTHONPATH

make_env() {
    "$base_python" -m venv --system-site-packages "$1"
    # A venv made from another venv only inherits the original system packages.
    # Include the supplied environment's site-packages, where torch_npu may live.
    "$base_python" -c 'import site; print("\n".join(site.getsitepackages()))' |
        "$1/bin/python" -c 'import pathlib,sys,sysconfig; p=pathlib.Path(sysconfig.get_path("purelib")); (p / "p1_parent_env.pth").write_text(sys.stdin.read())'
}

if [[ $action == run ]]; then
    node_rank=$2
    local_ip=$3
    [[ $node_rank =~ ^[0-7]$ ]] || die "NODE_RANK must be 0 through 7"
    master=${MASTER_ADDR:?Set MASTER_ADDR to the IPv4 on node 0}
    [[ $node_rank != 0 || $local_ip == "$master" ]] || die "Node 0 LOCAL_IPV4 must equal MASTER_ADDR"
    port=${MASTER_PORT:-29571}
    [[ $port =~ ^[1-9][0-9]{0,4}$ ]] && (( port >= 1024 && port <= 65530 )) || die "Invalid MASTER_PORT"
    run_id=${P1_RUN_ID:?Set the same new P1_RUN_ID on all nodes}
    [[ $run_id =~ ^[a-zA-Z0-9][a-zA-Z0-9_.-]*$ ]] || die "Invalid P1_RUN_ID"
    mask=${P1_UDMA_MASK:-}
    if [[ -n $mask ]]; then
        [[ $mask =~ ^(0|[1-9][0-9]?)$ ]] && (( mask <= 31 )) || die "P1_UDMA_MASK must be an integer in 0..31"
    fi
    iface=$(ip -o -4 addr show | awk -v addr="$local_ip" 'index($4,addr"/")==1 {sub(/@.*/,"",$2); print $2; exit}')
    [[ -n $iface ]] || die "LOCAL_IPV4 $local_ip is not configured on this node"
fi

local_work=$(mktemp -d "${TMPDIR:-/tmp}/p1-ep64-w8a8.XXXXXXXX")
trap 'rm -rf -- "$local_work"' EXIT
cd "$local_work"
wheel_root=$shared/wheels/$commit

if [[ $action == build ]]; then
    mkdir -p "$wheel_root"
    [[ ! -e $wheel_root/SHA256SUMS ]] || die "Wheels already published at $wheel_root"
    make_env "$local_work/build"
    for mode in perf timer; do
        case $mode in perf) timer=OFF ;; timer) timer=ON ;; esac
        mkdir -p "$wheel_root/$mode"
        log=$wheel_root/$mode/build.log
        env DEEPEP_BUILD_MEGAMOE=ON DEEPEP_MEGAMOE_UDMA=ON \
            DEEPEP_MEGAMOE_TIMER="$timer" DEEPEP_MEGAMOE_TIMER_DETAIL=OFF \
            DEEPEP_MEGAMOE_BENCH_LAUNCH_BARRIER=ON \
            DEEPEP_MEGAMOE_W8A8_PIPELINED_UNPERMUTE=0 DEEPEP_MEGAMOE_W8A8_INDEPENDENT_SCALE=0 \
            DEEPEP_MEGAMOE_W8A8_WEIGHT_PREFETCH=0 DEEPEP_MEGAMOE_W8A8_WEIGHT_ORDER=0 \
            DEEPEP_MEGAMOE_W8A8_FORWARD_ORDER=0 DEEPEP_MEGAMOE_W8A8_PERSISTENT_WGRAD=0 \
            DEEPEP_MEGAMOE_W8A8_DATA_STAGES=2 DEEPEP_MEGAMOE_W8A8_SCALE_K_BLOCKS=2 \
            PYTHON="$local_work/build/bin/python" \
            bash "$repo/experiments/megamoe/scripts/build.sh" 2>&1 | tee "$log"
        built=$(sed -n 's/^\[BUILD\] Installed: //p' "$log" | tail -n 1)
        [[ -f $built ]] || die "Could not find the $mode wheel from $log"
        cp -- "$built" "$wheel_root/$mode/"
        printf '%s\n' "${built##*/}" > "$wheel_root/$mode/wheel.txt"
    done
    (
        cd "$wheel_root"
        sha256sum -- "perf/$(<perf/wheel.txt)" "timer/$(<timer/wheel.txt)" > SHA256SUMS.tmp
        mv -- SHA256SUMS.tmp SHA256SUMS
    )
    printf 'Published both wheels for %s in %s\n' "$commit" "$wheel_root"
    exit 0
fi

[[ -f $wheel_root/SHA256SUMS ]] || die "Run build first for this commit: $commit"
(cd "$wheel_root" && sha256sum --quiet -c SHA256SUMS)
run=$shared/runs/$run_id
mkdir -p "$run"
node_out="$run/node-$node_rank"
mkdir "$node_out" || die "Use a new P1_RUN_ID for all eight nodes"
mkdir -p "$run"/{kernel,event,capture}
cp -- "$wheel_root/SHA256SUMS" "$node_out/wheel-sha256.txt"

export HCCL_IF_IP="$local_ip" GLOO_SOCKET_IFNAME="$iface"
unset HCCL_SOCKET_IFNAME
export HCCL_CONNECT_TIMEOUT="${HCCL_CONNECT_TIMEOUT:-300}"
export SHMEM_UDMA_CONNECT_TIMEOUT_MS="${SHMEM_UDMA_CONNECT_TIMEOUT_MS:-300000}"
export TORCH_GLOO_LAZY_INIT="${TORCH_GLOO_LAZY_INIT:-1}"
export ASCEND_RT_VISIBLE_DEVICES="${ASCEND_RT_VISIBLE_DEVICES:-0,1,2,3,4,5,6,7}"
export P1_DEEPEP_REPO="$repo"
printf 'commit=%s\nmask=%s\nmaster=%s\nport=%s\n' "$commit" "${mask:-wheel-default}" "$master" "$port" > "$node_out/config.txt"

for mode in perf timer; do
    make_env "$local_work/$mode"
    py="$local_work/$mode/bin/python"
    "$py" -m pip install --no-deps --force-reinstall "$wheel_root/$mode/$(<"$wheel_root/$mode/wheel.txt")"
    "$py" - "$mode" <<'PY' | tee "$node_out/$mode-env.txt"
from pathlib import Path
import sys
import torch
import torch_npu
from deep_ep_experimental.megamoe import _C

mode = sys.argv[1]
if not Path(_C.__file__).resolve().is_relative_to(Path(sys.prefix).resolve()):
    raise RuntimeError(f"Wrong MegaMoE wheel: {_C.__file__}")
if bool(_C.timer_enabled) != (mode == "timer"):
    raise RuntimeError(f"Wrong Timer setting for {mode}")
if not callable(getattr(_C, "_set_bench_launch_barrier", None)):
    raise RuntimeError("Build with DEEPEP_MEGAMOE_BENCH_LAUNCH_BARRIER=ON")
if not hasattr(_C, "training_udma_qps") or not _C.w8a8_default_udma_stages:
    raise RuntimeError("Expected a UDMA-capable W8A8 wheel")
if torch.npu.device_count() != 8:
    raise RuntimeError("Expected exactly eight visible NPUs per node")
print(f"Python {sys.version.split()[0]}, torch {torch.__version__}, torch_npu {torch_npu.__version__}")
print(f"Timer={bool(_C.timer_enabled)} default_mask={_C.w8a8_default_udma_stages} native={_C.__file__}")
PY
done

# Append only the checkout's test sources. The installed wheel supplies the runtime.
cat > "$local_work/worker.py" <<'PY'
import os
from pathlib import Path
import runpy
import sys

import torch_npu

if (os.environ["WORLD_SIZE"], os.environ["LOCAL_WORLD_SIZE"]) != ("64", "8"):
    raise RuntimeError("P1 EP64 requires eight nodes with eight ranks each")
repo = Path(os.environ["P1_DEEPEP_REPO"])
sys.path.append(str(repo))
runpy.run_path(str(repo / "experiments/megamoe/tests/w8a8/run_training.py"), run_name="__main__")
PY

args=(
    --seq 4096 --hidden 7168 --ffn 2560 --topk 8 --expert-per-rank 8 --seed 20260825
    --routing-mode balanced --data-profile random --max-recv-tokens 32768
    --weight-quant 2d --save-gmm1-output mxfp8 --no-save-dispatched-x
    --shared-expert fused --shared-backward fused --shared-precision mxfp8
    --shared-activation fsdpturbo-clipped --save-shared-gate-up
    --topk-weight-dtype bf16 --topk-weight-values bf16-rounded
    --swiglu-limit 10 --routed-scaling-factor 2.5 --skip precision
)
if [[ -n $mask ]]; then
    stages=(forward-dispatch forward-combine backward-redispatch backward-dispatch backward-combine)
    for i in "${!stages[@]}"; do
        engine=mte
        if (( mask & (1 << i) )); then engine=udma; fi
        args+=("--${stages[i]}" "$engine")
    done
fi

launch() {
    local phase=$1 mode=$2 phase_port=$3
    shift 3
    export DEEPEP_SHMEM_ENDPOINT="tcp://$master:$((phase_port + 1))"
    printf 'EP64 %s: node=%s mask=%s output=%s\n' "$phase" "$node_rank" "${mask:-wheel-default}" "$run/$phase"
    "$local_work/$mode/bin/python" -m torch.distributed.run \
        --nnodes=8 --nproc-per-node=8 --node-rank="$node_rank" \
        --master-addr="$master" --master-port="$phase_port" --max-restarts=0 \
        "$local_work/worker.py" "${args[@]}" --output "$run/$phase" "$@" \
        2>&1 | tee "$node_out/$phase.log"
}

launch kernel perf "$port" --kernel-benchmark device --warmup 2 --loops 12
launch event perf "$((port + 2))" --microbatches 3 --warmup 2 --loops 4
launch capture timer "$((port + 4))" --kernel-benchmark device --warmup 0 --loops 1 --timer

if [[ $node_rank == 0 ]]; then
    py="$local_work/timer/bin/python"
    "$py" - "$run" "$commit" "$mask" <<'PY'
import json
from pathlib import Path
from statistics import median
import sys

import torch_npu
from deep_ep_experimental.megamoe import _C

root = Path(sys.argv[1])
ideal = 6 * 4096 * 7168 * 2560 * 9 / (864 * 1e9)
expected_mask = int(sys.argv[3]) if sys.argv[3] else _C.w8a8_default_udma_stages
summary = dict(commit=sys.argv[2], ep=64, udma_mask=expected_mask,
               peak_tflops_per_rank=864, samples=12, ideal_forward_ms=ideal)
expected_ranks = list(range(64))
for phase in ("kernel", "event", "capture"):
    report = json.loads((root / phase / "report.json").read_text())
    ranks = report["ranks"]
    if report["ep"] != 64 or not report["passed"] or sorted(r["rank"] for r in ranks) != expected_ranks:
        raise RuntimeError(f"{phase}: incomplete or failed EP64 run")
    masks = {r["udma_stages"] for r in ranks}
    if masks != {expected_mask}:
        raise RuntimeError(f"{phase}: ranks used transport masks {masks}, expected {expected_mask}")
    if phase == "capture":
        if not all(r.get("timer_exact") is True for r in ranks):
            raise RuntimeError("Timer changed the results or exactness is missing")
        for rank in expected_ranks:
            for direction in ("forward", "backward"):
                raw = root / phase / "timer" / f"rank_{rank}_{direction}_time.bin"
                if not raw.is_file() or raw.stat().st_size == 0:
                    raise RuntimeError(f"Missing raw Timer buffer: {raw}")
        summary["timer_exact_ranks"] = len(ranks)
        continue
    rows = sorted(ranks, key=lambda r: r["rank"])
    timings = [r[f"{phase}_ms"] for r in rows]
    by_direction = [list(zip(*(t[d] for t in timings), strict=True)) for d in ("forward", "backward")]
    if any(len(samples) != 12 for samples in by_direction):
        raise RuntimeError(f"{phase}: expected 12 samples per rank and direction")
    forward, backward = by_direction
    paired = [tuple(f + b for f, b in zip(fw, bw, strict=True)) for fw, bw in zip(forward, backward, strict=True)]
    summary[phase] = {}
    for name, samples, scale in (("forward", forward, 1), ("backward", backward, 2), ("paired", paired, 3)):
        maxima = [max(sample) for sample in samples]
        if min(maxima) <= 0:
            raise RuntimeError(f"{phase}: non-positive duration")
        p50 = median(maxima)
        sample = min(range(len(maxima)), key=lambda i: abs(maxima[i] - p50))
        slowest = samples[sample].index(maxima[sample])
        summary[phase][name] = dict(p50_ms=p50, mfu_pct=100 * ideal * scale / p50,
                                    near_p50_sample=sample, near_p50_slowest_rank=slowest)
path = root / "summary.json"
path.write_text(json.dumps(summary, indent=2) + "\n")
print(path.read_text(), end="")
PY
    "$py" -m deep_ep_experimental.megamoe.timer.bf16 "$run/capture/timer" \
        --ranks "${P1_TRACE_RANKS:-0-7}" --no-include-wait --output-dir "$run/perfetto"
    slow_ranks=$("$py" -c 'import json,sys; k=json.load(open(sys.argv[1]))["kernel"]; print(",".join(str(r) for r in sorted({k[d]["near_p50_slowest_rank"] for d in k})))' "$run/summary.json")
    "$py" -m deep_ep_experimental.megamoe.timer.bf16 "$run/capture/timer" \
        --ranks "$slow_ranks" --no-include-wait --output-dir "$run/perfetto-slowest"
    printf 'EP64 report and traces: %s\n' "$run"
fi
