"""MXFP8 × MXFP4 TP8 MoE. The mailbox holds one BF16 part per sender.

The down rounds each route to BF16 before weighting. Local sums follow slot
order with separate FP32 products/adds and round to BF16. Direct delivery
uses either a fixed BF16 tree (strides 4, 2, 1) or the verified native fold.
No inter-CTA or peer polling:
the current stream joins the shared RS, then RCCL rendezvous brackets the
mailbox read, including after the last layer before the next use.
"""

import ctypes
import hashlib
import os
import subprocess
from pathlib import Path

import torch
import torch.distributed as dist

from sgl_amd_mono.common.hip_ext import cache_dir
from sgl_amd_mono.common.peer import PeerBuffer

SGLANG_READS = {
    "kernels/ops/moe/k3_a8w4_gfx950.py": (
        "_aiter_stage1_shuffled", "_down", "_module", "_gateup", "_sort_routes",
    ),
    "srt/distributed/parallel_state.py": ("device_group", "cpu_group", "rank_in_group"),
}


# Contraction would fuse the separate products and adds that the reduction order relies on.
_FLAGS = ("-O3", "-ffp-contract=off", "--offload-arch=gfx950", "-fPIC", "-shared")


def binary_path(name="prefill_experts"):
    """The library of ``name``.hip in the cache; the first rank to need it builds it, the rest wait."""
    source = Path(__file__).with_name(name + ".hip")
    digest = hashlib.sha256(source.read_bytes()).hexdigest()[:20]
    library = cache_dir() / "hip" / f"k31_prefill_gfx950_{digest}.so"
    if not library.is_file():
        import filelock

        library.parent.mkdir(parents=True, exist_ok=True)
        with filelock.FileLock(f"{library}.lock"):
            if not library.is_file():
                _build(source, library)
    return library


def _build(source, library):
    from torch.utils import cpp_extension

    hipcc = Path(cpp_extension.ROCM_HOME or "/opt/rocm") / "bin" / "hipcc"
    partial = library.with_suffix(f".{os.getpid()}.tmp")
    try:
        done = subprocess.run(
            [str(hipcc), *_FLAGS, str(source), "-o", str(partial)], capture_output=True, text=True
        )
        if done.returncode:
            raise RuntimeError(f"K31 prefill: {source.name} does not build: {done.stderr[-2000:]}")
        partial.replace(library)
    finally:
        partial.unlink(missing_ok=True)


def load():
    lib = ctypes.CDLL(str(binary_path()))
    address, integer = ctypes.c_void_p, ctypes.c_int
    lib.reorder.argtypes = [address, address, address, integer, integer, address, address]
    lib.send_parts_to_owners.argtypes = [
        address, integer, integer, address, address, address, integer, integer, address,
    ]
    lib.collect.argtypes = [address, address, integer, address]
    return lib


def checked(status):
    if status:
        raise RuntimeError(f"K31 prefill expert HIP error {status}")


class RoutedPrefill:
    def __init__(self, group, device, owner, experts):
        self.group = group
        self.rank = group.rank_in_group
        self.owner = owner
        self.experts = experts
        self.lib = load()
        self.orders = None
        if owner:
            with torch.device("cpu"):
                self.peer = PeerBuffer(16384 * 7168, group.cpu_group, self.rank, 8, device)
            self.sync = torch.zeros(1, dtype=torch.bfloat16, device=device)

    def match_native_order(self, device):
        from .prefill_order import calibrate

        self.reducer = ctypes.CDLL(str(binary_path("prefill_order")))
        self.reducer.same_order.argtypes = [
            ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_int, ctypes.c_void_p,
        ]
        widths = tuple(range(512, 2049))
        self.orders = calibrate(self.group, device, widths, self.ordered_sum)
        if not self.orders:
            raise RuntimeError("K31 prefill: no reduce-scatter plan matched the active collective")
        if not self.rank:
            excluded = sorted(set(widths) - self.orders.keys())
            print(f"K31 prefill: {len(self.orders)} verified owner folds; native rows {excluded}", flush=True)

    def ordered_sum(self, parts, order, output):
        checked(
            self.reducer.same_order(
                parts.data_ptr(), order.data_ptr(), output.data_ptr(), len(output),
                torch.cuda.current_stream().cuda_stream,
            )
        )

    def rendezvous(self):
        dist.all_reduce(self.sync, group=self.group.device_group)

    def deliver(self, values, positions, weights, output, side_stream=None, waves=7):
        current = torch.cuda.current_stream()
        checked(
            self.lib.send_parts_to_owners(
                self.peer.addresses.data_ptr(), self.rank, len(weights), values.data_ptr(),
                positions.data_ptr(), weights.data_ptr(), len(values), waves, current.cuda_stream,
            )
        )
        if side_stream is not None:
            current.wait_stream(side_stream)
        self.rendezvous()
        if self.orders is not None:
            self.ordered_sum(self.peer.bytes, self.orders[len(output)], output)
        else:
            checked(
                self.lib.collect(
                    self.peer.bytes.data_ptr(), output.data_ptr(), len(output), current.cuda_stream
                )
            )
        self.rendezvous()

    def gate(self, hidden, ids, quant, params, block=64, poison=False, xor=False):
        from aiter.ops.flydsl.mxfp4_gemm1_kernels import flydsl_mxfp4_gemm1
        from sglang.kernels.ops.moe.k3_a8w4_gfx950 import _sort_routes

        tokens = len(ids)
        indices, experts, valid = _sort_routes(ids, num_experts=896, block_m=block)
        rows = len(indices)
        inter = ids.new_empty((rows, 384), dtype=torch.uint8)
        scales = ids.new_empty((rows, 16), dtype=torch.uint8)
        if poison:
            for tensor in (inter, scales):
                tensor.view(torch.uint8).fill_(255)
        ordered = ids.new_empty((rows, 112), dtype=torch.uint8)
        if poison:
            ordered.fill_(255)
        checked(
            self.lib.reorder(
                quant[1].data_ptr(), indices.data_ptr(), valid.data_ptr(), tokens, rows,
                ordered.data_ptr(), torch.cuda.current_stream().cuda_stream,
            )
        )
        flydsl_mxfp4_gemm1(
            a_quant=quant[0], a_scale_sorted_shuffled=ordered,
            w1_u8=params[0].view(torch.uint8), w1_scale_u8=params[1].view(torch.uint8),
            sorted_expert_ids=experts, cumsum_tensor=valid, m_indices=indices,
            inter_sorted_quant=inter, inter_sorted_shuffled_scale=scales,
            hidden_states=hidden, n_tokens=tokens, BM=block, use_nt=False,
            inline_quant=False, NE=896, D_HIDDEN=3584, D_INTER=384, topk=16,
            interleave=True, xcd_swizzle=2, a_dtype="fp8", out_dtype="fp8",
            act="situv2", situ_beta=4.0, situ_linear_beta=25.0,
            **({"fp8_row_xor": True} if xor else {}),
        )
        return inter, scales, indices, experts, valid, block

    def __call__(self, wrapper, quant, ids, weights, normed, group, side_stream, *, capturing):
        from sglang.kernels.ops.moe.k3_a8w4_gfx950 import (
            _aiter_stage1_shuffled,
            _down,
            _gateup,
            _module,
            _sort_routes,
        )

        tokens = len(ids)
        if not (self.owner or self.experts) or not 4096 <= tokens <= 16384:
            return None
        if self.orders is not None and len(normed) not in self.orders:
            return None
        if capturing and not (self.owner and tokens == 4096):
            return None
        experts = wrapper.moe.experts
        config = experts.moe_runner_config
        params = (experts.w13_weight, experts.w13_weight_scale, experts.w2_weight, experts.w2_weight_scale)
        if not (
            group is self.group and ids.shape == weights.shape == (tokens, 16)
            and ids.is_contiguous() and ids.dtype == torch.int32 and weights.is_contiguous()
            and weights.dtype == torch.float32 and normed.shape[0] == (tokens + 7) // 8
            and params[0].shape == (896, 768, 1792) and params[1].shape == (896 * 768, 112)
            and params[2].shape == (896, 3584, 192) and params[3].shape == (896 * 3584, 16)
            and all(tensor.is_contiguous() and tensor.element_size() == 1 for tensor in (*params, *quant))
            and quant[0].shape == (tokens, 3584) and quant[1].shape == (tokens, 112)
            and config.gemm1_alpha == 4.0 and config.gemm1_clamp_limit == 25.0
        ):
            raise RuntimeError("Unsupported K31 expert shard or activation")
        hidden = normed.new_empty(1).expand(tokens, 3584)
        if capturing:
            block = 64
            route = _sort_routes(ids, num_experts=896, block_m=block)
            inter, scales = _gateup(*quant, *params[:2], *route, block_m=block, beta=4.0, linear_beta=25.0)
            stage = inter, scales, *route, block
        elif self.experts:
            stage = self.gate(hidden, ids, quant, params, xor=True)
        else:
            stage = _aiter_stage1_shuffled(
                hidden, ids, weights, *params, beta=4.0, linear_beta=25.0, a_mx=quant
            )
            if stage is None:
                raise RuntimeError("K31 owner delivery requires shuffled MXFP8 gate/up")
        inter, scales, indices, expert_ids, valid, block = stage
        values, positions = _down(
            inter, scales, *params[2:], indices, expert_ids, valid, weights,
            block_m=block, seg_blocks=8, shuffled_scale=not capturing,
        )
        output = normed.new_empty(len(normed), 3584)
        if self.owner:
            self.deliver(values, positions, weights, output, side_stream)
        else:
            local = normed.new_empty(len(output) * 8, 3584)
            _module().reduce(values, weights, positions, local[:tokens], 512)
            local[tokens:].zero_()
            torch.cuda.current_stream().wait_stream(side_stream)
            group.reduce_scatter_tensor(output, local)
        return output
