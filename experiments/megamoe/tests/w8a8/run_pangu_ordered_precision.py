"""Run the frozen Pangu200B bundle with its qualified unclipped precision oracle."""

import argparse
import hashlib
from importlib import import_module
import os
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory


REFERENCE_REVISION = "pangu-unclipped-shared-mxfp8-ordered-v1"
TESTED_REVISIONS = {
    "9231dc4e0a1e1eb71d41a42989ed4a300d8e7801",
    "7508c5ba3a415c58af88bea1cbc995e3d0fd2c2c",
}
LAUNCHER_SHA = "ad0b44f5d23965719966486b2dcc83bc643eeb7845e5ee26743c4db71273ad90"
ADAPTER_SHA = "af65e8b84315af7cd17d836b424b59256a878270198e6a947c3a76ad4a85d5fe"
WITNESS_SHA = "831ec823013453ce7d5e5e1bfec02725a89f505f530c3e2f1326001642fa5910"


def sha256(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def replace_once(source, original, revised):
    if source.count(original) != 1:
        raise ValueError(f"Unexpected pinned Pangu source at {original.strip()}")
    return source.replace(original, revised)


def ordered_dz(gate, up, dh):
    import torch

    gate, up, dh = gate.float(), up.float(), dh.float()
    denominator = torch.exp(-gate).add(1.0)
    sigmoid = torch.ones_like(denominator) / denominator
    silu = gate / denominator
    slope = (1.0 - sigmoid).mul(gate).add(1.0)
    return (dh * up * sigmoid * slope).bfloat16(), (dh * silu).bfloat16()


def reference_shared_backward(args, x, dy, weights, quant):
    import torch
    import torch_npu

    from experiments.megamoe.tests.w8a8.training_reference import (
        feature_quant,
        mx_matmul,
        token_quant,
    )

    if (
        args.swiglu_limit != 0 or args.shared_activation != "swiglu"
        or args.skip != "performance" or args.timer or args.kernel_benchmark or args.reverse_check
        or args.weight_quant != "2d" or args.shared_precision != "mxfp8"
        or args.shared_expert != "fused" or args.shared_backward != "fused" or not args.save_shared_gate_up
        or args.weight_grad_dtype != "bf16" or args.dispatch_bf16 or not args.weight_grad_out
    ):
        raise ValueError("Ordered oracle requires strict unclipped fused shared MXFP8/BF16 precision")

    with torch.no_grad():
        gate_weight, up_weight = weights[0][0].chunk(2)
        down_weight = weights[1][0]
        xq = feature_quant(x)
        gate, up = (mx_matmul(xq, quant(w)) for w in (gate_weight, up_weight))
        hp = torch_npu.npu_swiglu(torch.cat((gate, up), dim=-1).float(), dim=-1).bfloat16()
        y = mx_matmul(feature_quant(hp), quant(down_weight))
        dh = mx_matmul(feature_quant(dy), quant(down_weight.T))
        dgate, dup = ordered_dz(gate, up, dh)
        dgate_x, dup_x = (mx_matmul(feature_quant(dz), quant(w.T))
                         for dz, w in ((dgate, gate_weight), (dup, up_weight)))
        dx = (dgate_x.float() + dup_x.float()).bfloat16()
        x_token = token_quant(x)
        dw1 = torch.cat([mx_matmul(token_quant(dz), x_token) for dz in (dgate, dup)]).unsqueeze(0)
        dw2 = mx_matmul(token_quant(dy), token_quant(hp)).unsqueeze(0)
    return y, dx, dw1, dw2


def staged_driver(package, repo):
    revision = subprocess.check_output(["git", "-C", repo, "rev-parse", "HEAD"], text=True).strip()
    if revision not in TESTED_REVISIONS or sha256(package / "driver_adapter.py") != ADAPTER_SHA:
        raise ValueError("Use the frozen Pangu bundle and one of the two measured checkouts")
    sys.path.insert(0, str(package))
    path, source = import_module("driver_adapter").adapted_source(repo)
    original = (
        '                    sy = local_mlp(x, *shared_weights, reference=True)\n'
        '                    sdx, sdw1, sdw2 = torch.autograd.grad(sy, (x, *shared_weights), dy)\n'
    )
    revised = (
        '                    sy, sdx, sdw1, sdw2 = reference_shared_backward(\n'
        '                        args, x, dy, shared_weights, reference_weight_quant)\n'
    )
    source = replace_once(source, original, revised)
    original = '            (args.output / "report.json").write_text(json.dumps(output, default=str, indent=2) + "\\n")\n'
    proof = (
        '            output["reference_revision"] = reference_proof["revision"]\n'
        '            output["precision_reference"] = reference_proof\n'
    )
    source = replace_once(source, original, proof + original)
    return path, compile(source, str(path), "exec")


def main():
    runner = Path(__file__).resolve()
    if os.environ.get("PANGU_ORDERED_WORKER") == str(runner):
        if (os.environ.get("WORLD_SIZE"), os.environ.get("LOCAL_WORLD_SIZE")) != ("8", "8"):
            raise ValueError("Expected one node with eight ranks")
        repo = Path(os.environ["DEEPEP_REPO"]).resolve()
        package = Path(os.environ["PANGU_ORDERED_PACKAGE"])
        import_module("torch")
        import_module("torch_npu")
        sys.path.append(str(repo))
        path, code = staged_driver(package, repo)
        proof = dict(revision=REFERENCE_REVISION, worker_sha256=sha256(runner), math_witness_worker_sha256=WITNESS_SHA)
        exec(code, dict(__name__="__main__", __file__=str(path), reference_proof=proof,
                        reference_shared_backward=reference_shared_backward))
        return

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("package", type=Path)
    parser.add_argument("case")
    parser.add_argument("mode", choices=("native", "fixed", "on"))
    args = parser.parse_args()
    repo = Path(os.environ["DEEPEP_REPO"]).resolve()
    package = args.package.resolve()
    staged_driver(package, repo)
    launcher = package / "run_case.sh"
    if sha256(launcher) != LAUNCHER_SHA:
        raise ValueError("Use the frozen Pangu launcher")
    source = replace_once(launcher.read_text(), 'root=$(cd "$(dirname "$0")" && pwd -P)',
                          'root="$PANGU_ORDERED_PACKAGE"')
    source = replace_once(source, '"$root/worker.py"', '"$PANGU_ORDERED_WORKER"')
    environment = dict(os.environ, PYTHON=sys.executable, PYTHONDONTWRITEBYTECODE="1",
                       PANGU_ORDERED_PACKAGE=str(package), PANGU_ORDERED_WORKER=str(runner))
    with TemporaryDirectory(prefix="pangu-ordered-") as scratch:
        path = Path(scratch) / "run_case.sh"
        path.write_text(source)
        subprocess.run(["bash", path, args.case, args.mode, "precision"], env=environment, check=True)


if __name__ == "__main__":
    main()
