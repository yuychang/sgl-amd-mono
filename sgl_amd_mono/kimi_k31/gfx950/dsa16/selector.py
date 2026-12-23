# SPDX-License-Identifier: Apache-2.0
"""DCP1 TP8 index select: two requests of eight verify rows, no attention stage."""

import flydsl.compiler as flyc
import flydsl.expr as fx
import torch
from aiter.ops.flydsl.kernels import buffer_ops as bo
from aiter.ops.flydsl.kernels.tensor_shim import _run_compiled
from flydsl.expr.typing import Int32, Int64

from sgl_amd_mono.common import guard
from sgl_amd_mono.common.ops import CM_DEV, ld_i32, load_ptr64, rsrc, uniform
from sgl_amd_mono.common.plan import BLOCKS, THREADS, kernel_sources, key_tuple
from sgl_amd_mono.kimi_k3.gfx950.attention import index_plan as ip
from sgl_amd_mono.kimi_k3.gfx950.attention.index_split import TL_POINTS, stage_score
from sgl_amd_mono.kimi_k3.gfx950.stamps import stamp, stamp_begin, stamp_flush
from sgl_amd_mono.kimi_k31.gfx950.dsa16 import index_plan, index_split as ix

SOURCES = kernel_sources(__name__)
_BUILDS: dict = {}
_STREAM = fx.Stream(None)


def build(key: ip.IndexSplitBuild):
    if key in _BUILDS:
        return _BUILDS[key]
    from sgl_amd_mono.kimi_k3.gfx950.layer import flags_offset

    assert key.rows == 16 and key.pages == 65 and not key.timeline
    assert index_plan.supported(key.rows, key.pages)
    assert ip.TOPK == 4 * THREADS and ip.POS_TOP < ix.NO_POS
    flags = flags_offset()
    hist = index_plan.hist_words(key)

    @fx.struct
    class Smem:
        sk: fx.Array[fx.Int32, ip.ROW_GROUP * key.leaf_keys, 16]
        histograms: fx.Array[fx.Int32, ip.ROW_GROUP * hist, 16]
        ent: fx.Array[fx.Int32, 2 * ip.CAND, 16]
        leaf_tab: fx.Array[fx.Int32, 3 * key.leaves, 16]
        stairs: fx.Array[fx.Int32, ip.ROW_GROUP * (ip.SLOTS + 4), 16]
        win: fx.Array[fx.Int32, ip.ROW_GROUP * 4, 16]
        red: fx.Array[fx.Int32, 48, 16]
        tls: fx.Array[fx.Int64, 1, 16]

    keyed = (*key_tuple(key, SOURCES), ("flags", flags))

    # Keep the tested selector's kernarg offsets. The 13 reserved arguments
    # are zero, not pointers to live attention buffers.
    @flyc.kernel(name="k3_mono_index_b2_p65_t0", known_block_size=[THREADS, 1, 1])
    def select(
        q: Int64, qs: Int64, w: Int64, ik: Int64, iks: Int64, table: Int64, row_ends: Int64,
        cap: Int32, slots_out: Int64, exchange: Int64, r0: Int64, r1: Int64, r2: Int64,
        r3: Int64, r4: Int64, r5: Int64, r6: Int64, r7: Int64, r8: Int64,
        r9: Int64, r10: Int64, r11: Int32, r12: Int64, peers: Int64, rank: Int32,
        epoch: Int64, counts: Int64, stride: Int32, tl: Int64,
    ):  # fmt: skip
        _ = keyed
        tid, bid = fx.thread_idx.x, fx.block_idx.x
        with guard.scope(
            guard.Guard(
                epoch, own=load_ptr64(peers, rank), peers=peers, rank=rank, npes=ip.RANKS,
                flags_offset=flags, fault_site=key.fault_site or None,
                fault_after=key.fault_after,
            )
        ):  # fmt: skip
            lds = fx.SharedAllocator().allocate(Smem).peek()
            on, tls = key.timeline, lds.tls.ptr
            stamp_begin(on, tls, tid, TL_POINTS)
            # Only this CTA advances its generation. A replay need not have a new forward epoch.
            generation = uniform(ld_i32(counts, bid)) + 1
            tag = (generation << 4) | 8
            c = ix.context(
                key,
                {
                    "sk": lds.sk.ptr, "hist": lds.histograms.ptr, "ent": lds.ent.ptr,
                    "leaf_tab": lds.leaf_tab.ptr, "stairs": lds.stairs.ptr,
                    "win": lds.win.ptr, "red": lds.red.ptr,
                },
                {"q": q, "qs": qs, "w": w, "kv": ik, "ks": iks, "table": table, "out": slots_out},
                tid=tid, bid=bid, row_ends=row_ends, cap=cap, exchange=exchange, rank=rank,
                stride=stride, on=on, tls=tls,
            )  # fmt: skip
            stage_score(c)
            stamp(on, tls, tid, 1)
            ix.rounds(c, tag)
            stamp(on, tls, tid, 7)
            if tid == 0:
                bo.buffer_store(generation, rsrc(counts), bid, cache_modifier=CM_DEV)
            stamp_flush(on, tls, tl, tid, bid, TL_POINTS)

    @flyc.jit
    def launch(
        q: Int64, qs: Int64, w: Int64, ik: Int64, iks: Int64, table: Int64, row_ends: Int64,
        cap: Int32, slots_out: Int64, exchange: Int64, r0: Int64, r1: Int64, r2: Int64,
        r3: Int64, r4: Int64, r5: Int64, r6: Int64, r7: Int64, r8: Int64,
        r9: Int64, r10: Int64, r11: Int32, r12: Int64, peers: Int64, rank: Int32,
        epoch: Int64, counts: Int64, stride: Int32, tl: Int64, stream: fx.Stream = _STREAM,
    ):  # fmt: skip
        _ = keyed
        select(
            q, qs, w, ik, iks, table, row_ends, cap, slots_out, exchange, r0, r1, r2,
            r3, r4, r5, r6, r7, r8, r9, r10, r11, r12, peers, rank,
            epoch, counts, stride, tl,
        ).launch(grid=(BLOCKS,), block=(THREADS,), stream=stream)  # fmt: skip

    _BUILDS[key] = launch
    return launch


def index_launch(
    key, *, query, scale, weights, payload, pscale, table, row_ends, slots,
    exchange, peers, rank, epoch, counts,
):  # fmt: skip
    cap = ix.check_operands(key, query, scale, weights, payload, pscale, table, row_ends, slots)
    assert counts.dtype == torch.int32 and counts.is_contiguous() and counts.shape == (BLOCKS,)
    _run_compiled(
        build(key),
        query.data_ptr(), scale.data_ptr(), weights.data_ptr(), payload.data_ptr(),
        pscale.data_ptr(), table.data_ptr(), row_ends.data_ptr(), cap, slots.data_ptr(),
        exchange.data_ptr(), *([0] * 13), peers.data_ptr(), rank, epoch.data_ptr(),
        counts.data_ptr(), table.stride(0), 0, torch.cuda.current_stream(),
    )  # fmt: skip
