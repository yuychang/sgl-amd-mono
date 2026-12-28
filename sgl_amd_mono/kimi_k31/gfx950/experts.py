# SPDX-License-Identifier: Apache-2.0
"""The routed experts of a wide step in one launch: gate/up tiles, then down tiles (``stages.experts``).

The grid holds every gate/up slot first. Workgroups are placed in launch order, so each gate/up tile is resident
or done before the first down tile can wait for it. The launch reads the sort of ``dsa_post`` / ``kda_layer``
("aux16") and adds into the output rows they zeroed.
"""

import functools
import os

import flydsl.compiler as flyc
import flydsl.expr as fx
import msgspec
import torch
from flydsl.expr import const_expr, gpu, rocdl
from flydsl.expr.typing import Int32, Int64, T

from sgl_amd_mono.common.launch import _run_compiled
from sgl_amd_mono.common.plan import kernel_sources
from sgl_amd_mono.kimi_k31.gfx950.stages import experts as ex

# The SGLang names this module reads (test/unit/test_contract.py).
SGLANG_READS = {
    "srt/layers/moe/fused_moe_triton/layer.py": ("moe_runner_config",),
    "srt/layers/quantization/mxfp4.py": ("w13_weight", "w2_weight"),
    "srt/layers/moe/moe_runner/base.py": (
        "activation",
        "gemm1_alpha",
        "gemm1_clamp_limit",
    ),
}

SOURCES = kernel_sources(__name__)
_MODE = os.environ.get("SGLANG_AMD_MONO_K31_SMALL_EXPERTS", "0")
PACK_SCALES = _MODE == "packed"
JOINED = os.environ.get("SGLANG_AMD_MONO_K31_JOINED", "0") == "1"  # see wide.py
assert PACK_SCALES or not JOINED, "SGLANG_AMD_MONO_K31_JOINED needs SGLANG_AMD_MONO_K31_SMALL_EXPERTS=packed"
SMALL_ROWS = ((12, 18, 24, 30) if JOINED else ()) + (36, 42, 48, 54, 60, 66, 72)


def small_enabled(rows):
    return _MODE in ("1", "packed") and rows in SMALL_ROWS


def tile_order(rows):
    """(blocks an XCD's gate/up tiles go round at a time, x loaded a K step ahead) for a step of ``rows`` rows, as
    AITER's tuning table has them. 0: tiles in slot order, an XCD every eighth."""
    if 16 < rows <= 32:
        return 4, False
    if 32 < rows <= 64:
        return 2, False
    if 128 < rows <= 256:
        return 0, True
    return 4, True


def grid(rows, topk):
    """(gate/up slots, all workgroups) for ``rows`` token rows. Down slots start at a multiple of the XCDs, so a slot's
    XCD is its index % 8."""
    blocks = ex.max_blocks(rows, topk)
    first = -(-blocks * ex.N1 // ex.NXCD) * ex.NXCD
    return first, first + blocks * ex.N2


@functools.cache
def build(group, ahead, sources=SOURCES, *, small=False, packed_scales=False):
    """The launcher of one ``tile_order``."""
    name = f"k31_experts_xcd{group}{'_ahead' if ahead else ''}"
    if small:
        name += "_small"
    if packed_scales:
        name += "_packed"

    @fx.struct
    class Lds1:
        raw: fx.Array[fx.Uint8, ex.LDS1, 16]

    @fx.struct
    class Lds2:
        buf: fx.Array[fx.Int8, ex.LDS2, 16]

    @flyc.kernel(name=name, known_block_size=[ex.TILE_THREADS, 1, 1])
    def experts_kernel(
        x: Int64,
        x_stride: Int32,
        unused: Int64,  # keeps the argument offsets, and so the machine code, of the kernel this was ported from
        w13: Int64,
        w13_scale: Int64,
        eids: Int64,
        num_valid: Int64,
        row_of: Int64,
        ids: Int64,
        weights: Int64,
        inter: Int64,
        inter_scale: Int64,
        w2: Int64,
        w2_scale: Int64,
        out: Int64,
        ready: Int64,
        rows: Int32,
        max_blocks: Int32,
        k: Int32,
        n: Int32,
        slots1: Int32,
    ):
        _ = sources
        tid, slot = Int32(gpu.thread_id("x")), Int32(gpu.block_id("x"))
        lane, wave = tid % 64, rocdl.readfirstlane(T.i32, tid // 64)
        blocks = ex._udiv(ex._global(num_valid, T.i32)[Int32(0)], ex.BM)
        smem = fx.SharedAllocator()
        lds1, lds2 = smem.allocate(Lds1).peek(), smem.allocate(Lds2).peek()
        if slot < slots1:
            tiles = blocks * Int32(ex.N1)
            share = ex.xcd_share(tiles)
            if slot < tiles:
                tile = slot
                if const_expr(group > 0):
                    tile = ex.gate_up_slot(slot, blocks, share, group)
                ex.gate_up_tile(
                    lds1.raw.ptr,
                    x,
                    x_stride,
                    rows,
                    w13,
                    w13_scale,
                    eids,
                    row_of,
                    inter,
                    inter_scale,
                    blocks,
                    tile,
                    lane,
                    wave,
                    ahead,
                    packed_scales,
                )
                ex.gate_up_done(tid, ready, tile)
        else:
            slot2 = slot - slots1
            if slot2 < blocks * Int32(ex.N2):
                block, ncol = ex.down_slot(slot2, blocks)
                at, top_up = ex.ready_at(ready, block), ex.top_up(ncol)
                if const_expr(small):
                    source_row = (
                        block * Int32(ex.BM)
                        + (wave % Int32(2)) * Int32(8)
                        + lane // Int32(8)
                    )
                    active = ex._global(row_of, T.i32)[source_row] < rows
                else:
                    active = None
                ex.wait_ready(at)
                ex.down_tile(
                    Int32(fx.ptrtoint(lds2.buf.ptr)),
                    inter,
                    inter_scale,
                    w2,
                    w2_scale,
                    eids,
                    ids,
                    weights,
                    out,
                    block,
                    ncol,
                    lane,
                    wave,
                    rows,
                    max_blocks,
                    k,
                    n,
                    active,
                    small,
                    packed_scales,
                )
                ex.down_done(tid, at, top_up)

    def launch(
        x: Int64,
        x_stride: Int32,
        unused: Int64,
        w13: Int64,
        w13_scale: Int64,
        eids: Int64,
        num_valid: Int64,
        row_of: Int64,
        ids: Int64,
        weights: Int64,
        inter: Int64,
        inter_scale: Int64,
        w2: Int64,
        w2_scale: Int64,
        out: Int64,
        ready: Int64,
        rows: Int32,
        max_blocks: Int32,
        k: Int32,
        n: Int32,
        slots1: Int32,
        workgroups: Int32,
        stream: fx.Stream,
    ):
        experts_kernel(
            x,
            x_stride,
            unused,
            w13,
            w13_scale,
            eids,
            num_valid,
            row_of,
            ids,
            weights,
            inter,
            inter_scale,
            w2,
            w2_scale,
            out,
            ready,
            rows,
            max_blocks,
            k,
            n,
            slots1,
        ).launch(
            grid=(Int64(workgroups), 1, 1),
            block=(ex.TILE_THREADS, 1, 1),
            stream=stream,
        )

    launch.__name__ = f"launch_{name}"
    launch = flyc.jit(launch)
    launch.compile_hints["llvm_options"] = {
        "greedy-reverse-local-assignment": True,
        "enable-post-misched": False,
    }
    return launch


TOPK = 16
MIN_ROWS, MAX_ROWS = (12 if JOINED else 16), 288


class Buffers(msgspec.Struct, frozen=True):
    """What the launches of one device share: the intermediate and the ready counters. Every launch leaves the counters'
    low bits 0 again, so they are zeroed once; two launches on one ``Buffers`` must never overlap."""

    inter: torch.Tensor
    inter_scale: torch.Tensor
    ready: torch.Tensor


def alloc(rows, device):
    """``Buffers`` for steps of up to ``rows`` rows."""
    blocks = ex.max_blocks(rows, TOPK)
    kw = dict(dtype=torch.uint8, device=device)
    return Buffers(
        inter=torch.empty(blocks * ex.BM, ex.INTER, **kw),
        inter_scale=torch.empty(blocks, 512, **kw),
        ready=torch.zeros(blocks * ex.READY_STRIDE, dtype=torch.int32, device=device),
    )


def weights(moe):
    """(W13, its scales, W2, its scales) of an SGLang K3.1 MoE as the tiles read them, or a ``ValueError`` that says
    what does not fit."""
    e = moe.experts
    w = (e.w13_weight, e.w13_weight_scale, e.w2_weight, e.w2_weight_scale)
    cfg = e.moe_runner_config
    checks = {
        "layout": all(getattr(t, "is_shuffled", False) for t in (w[0], w[2])),
        "w13": tuple(w[0].shape) == (ex.E, 2 * ex.INTER, ex.LAT // 2),
        "w2": tuple(w[2].shape) == (ex.E, ex.LAT, ex.INTER // 2),
        "contiguous": all(t.is_contiguous() for t in w),
        "situ": cfg.activation == "situ"
        and (cfg.gemm1_alpha, cfg.gemm1_clamp_limit)
        == (ex.SITU_BETA, ex.SITU_LINEAR_BETA),
    }
    bad = [k for k, ok in checks.items() if not ok]
    if bad:
        raise ValueError(f"the routed experts do not fit the launch: {bad}")
    return w


def _pack_scale_words(matrix, destination):
    words = matrix.view(torch.int32).reshape(-1)
    destination.copy_((words & 0x0F0F) | ((words >> 12) & 0xF0F0))
    packed = destination.to(torch.int32) & 0xFFFF
    decoded = ((packed | (packed << 12)) & 0x0F0F0F0F) | 0x70707070
    return torch.all(decoded == words)


def pack_scales(operands):
    """Build a second, lossless scale view or flag the layer for the ordinary load."""
    gate, down = operands[1], operands[3]
    sizes = ex.E * ex.WS_WORDS, ex.E * ex.LAT * 4
    for matrix, count in zip((gate, down), sizes):
        if matrix.element_size() != 1 or matrix.numel() != count * 4:
            raise ValueError("expected shuffled K3.1 E8M0 scale storage")
    storage = torch.empty(sum(sizes), device=gate.device, dtype=torch.int16)
    first, second = storage.split(sizes)
    valid = _pack_scale_words(gate, first) & _pack_scale_words(down, second)
    return (*operands, first, second), valid


def launch_args(lat, sort, w, out, bufs):
    """The launcher's arguments but the stream: ``lat`` bf16 [rows, LAT], ``sort`` the wide launch's "aux16" views,
    ``w`` from ``weights``, ``out`` bf16 [rows, LAT], zeroed."""
    rows, w13, w13_scale, w2, w2_scale = lat.shape[0], *w
    assert MIN_ROWS <= rows <= MAX_ROWS and out.shape == lat.shape, (lat.shape, rows)
    assert out.is_contiguous() and lat.dtype == out.dtype == torch.bfloat16
    ids = sort["sorted_token_ids"]
    blocks = ids.shape[0] // ex.BM
    assert blocks == ex.max_blocks(rows, TOPK) <= bufs.inter_scale.shape[0], blocks
    slots1, workgroups = grid(rows, TOPK)
    return (
        lat.data_ptr(),
        lat.stride(0) * lat.element_size(),
        lat.data_ptr(),
        w13.data_ptr(),
        w13_scale.data_ptr(),
        sort["sorted_expert_ids"].data_ptr(),
        sort["num_valid_ids"].data_ptr(),
        sort["m_indices"].data_ptr(),
        ids.data_ptr(),
        sort["sorted_weights"].data_ptr(),
        bufs.inter.data_ptr(),
        bufs.inter_scale.data_ptr(),
        w2.data_ptr(),
        w2_scale.data_ptr(),
        out.data_ptr(),
        bufs.ready.data_ptr(),
        rows,
        blocks,
        ex.INTER,
        ex.LAT,
        slots1,
        workgroups,
    )


def run(lat, sort, w, out, bufs, *, pre_pool=False):
    """The routed experts of the step ``sort`` was made for, added into ``out``."""
    if not pre_pool and small_enabled(lat.shape[0]):
        packed_scales = len(w) == 6
        launch = build(1, True, small=True, packed_scales=packed_scales)
        w = (w[0], w[4], w[2], w[5]) if packed_scales else w
    else:
        launch = build(*tile_order(lat.shape[0]))
        w = w[:4]
    _run_compiled(
        launch, *launch_args(lat, sort, w, out, bufs), torch.cuda.current_stream()
    )
