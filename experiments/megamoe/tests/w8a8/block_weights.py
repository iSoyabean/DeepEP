# Copyright (c) 2026, Lu Lu
"""Prepare fixed 32x32 MXFP8 weights in the two layouts consumed by the training benchmark."""

from unittest.mock import patch

import torch


def block_quant(weight):
    import torch_npu

    return torch_npu.npu_dynamic_block_mx_quant(weight.contiguous(), dst_type=torch.float8_e4m3fn, round_mode="rint")


class BlockWeights:
    def __init__(self):
        self.operands = {}
        self.shared_transpose = None

    @staticmethod
    def key(w):
        # The shared weight packer drops the singleton expert dimension.
        return (w.data_ptr(), w.numel(), w.shape[-2:], w.stride()[-2:])

    def register(self, w, q, scale):
        self.operands[self.key(w)] = q, scale

    def prepare(self, w, *, shared_gate_up=False):
        q, scale, scale_t = block_quant(w)
        wt = w.transpose(-2, -1)
        qt = q.view(torch.uint8).transpose(-2, -1).contiguous().view(q.dtype)
        st = scale_t.transpose(-3, -2).contiguous()
        self.register(w, q, scale)
        self.register(wt, qt, st)
        if shared_gate_up:
            gate, up = w[0].chunk(2)
            f = gate.size(0)
            for i, half in enumerate((gate, up)):
                self.register(half, q[0].narrow(0, i * f, f), scale[0].narrow(0, i * f, f))
                self.register(
                    half.T, qt[0].narrow(1, i * f, f).contiguous(), st[0].narrow(1, i * (f // 64), f // 64).contiguous()
                )
            # The shared dX kernel consumes gate.T stacked above up.T.
            self.shared_transpose = tuple(
                torch.cat([self.operands[self.key(half.T)][j].view(torch.uint8) for half in (gate, up)]) for j in (0, 1)
            )
            data, scales = self.shared_transpose
            self.shared_transpose = data.view(q.dtype), scales.flatten(1)

    def get(self, w):
        q, scale = self.operands[self.key(w)]
        return q.view_as(w), scale.view(*w.shape[:-1], w.size(-1) // 64, 2)

    def install(self, stack):
        from deep_ep_experimental.megamoe import _w8a8

        row_quant = _w8a8._quantize

        def quantize(value):
            if self.key(value) in self.operands:
                q, scale = self.get(value)
                return q, scale.view(torch.float8_e8m0fnu)
            return row_quant(value)

        if hasattr(_w8a8, "_shared_weight_operand"):
            block_operand = _w8a8._shared_weight_operand

            def weight_operand(weight):
                matrix = weight.reshape(-1, weight.shape[-1])
                if self.key(matrix) not in self.operands:
                    return block_operand(matrix)
                q, scale = self.get(matrix)
                return q, scale.view(torch.uint8).flatten(1)

            stack.enter_context(patch.object(_w8a8, "_shared_weight_operand", weight_operand))
        else:
            stack.enter_context(patch.object(_w8a8, "_quantize", quantize))
        if self.shared_transpose is not None:
            stack.enter_context(patch.object(_w8a8, "_shared_w1_transposed", lambda w: self.shared_transpose))
