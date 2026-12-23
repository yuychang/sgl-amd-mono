# SPDX-License-Identifier: Apache-2.0
"""The DSA layer of one request's 8 verify rows from the packed index query to o_proj's input, in
one launch over the 8 GPUs (DCP1): ``index_split``'s top 2048, then ``sparse_core``'s attention.

The stages are those two launches' own. Between them, in place of the slot list in memory: a
row's head hands the 2048 positions to the row's 32 attention CTAs as quads, four a quad, 64 a
CTA, and those look the slots up in the page table. So every CTA attends to 64 keys. If the
CTAs kept the keys their own pages hold, the fullest would have 96 to 142 of a real row's keys
(median; 298 at most) and the launch would wait for it.

A CTA serves the attention once its leaf's rows are selected on this GPU. The heads' positions
are out, behind a barrier, before any of their waves polls again."""

import flydsl.compiler as flyc
import flydsl.expr as fx
import msgspec
from aiter.ops.flydsl.kernels.tensor_shim import _run_compiled
from flydsl.expr.typing import Int32, Int64

from sgl_amd_mono.common import guard
from sgl_amd_mono.common.ops import load_ptr64
from sgl_amd_mono.common.plan import BLOCKS, THREADS, kernel_sources, key_tuple
from sgl_amd_mono.kimi_k3.gfx950.attention import index_plan as ip
from sgl_amd_mono.kimi_k3.gfx950.attention import index_split as ix
from sgl_amd_mono.kimi_k3.gfx950.attention import sparse_core as sc
from sgl_amd_mono.kimi_k3.gfx950.stamps import stamp, stamp_begin, stamp_flush

SOURCES = kernel_sources(__name__)

TL_POINTS = ix.TL_POINTS + sc.TL_POINTS
POS_QUADS = sc.ROWS * THREADS
_BUILDS: dict = {}
_STREAM = fx.Stream(None)

assert ip.TOPK == sc.TOPK == 4 * THREADS and ip.POS_TOP < ix.NO_POS


class DsaCoreBuild(msgspec.Struct, frozen=True):
    """``pages``: as ``IndexSplitBuild``'s."""

    pages: int = 33
    timeline: bool = False
    fault_site: int = 0
    fault_after: int = 0
    one_store: bool = False  # as ``IndexSplitBuild``'s

    @property
    def index(self) -> ip.IndexSplitBuild:
        return ip.IndexSplitBuild(rows=sc.ROWS, pages=self.pages, one_store=self.one_store)


def scratch_bytes() -> int:
    """``sparse_core``'s regions, then the positions."""
    return sc.scratch_bytes() + POS_QUADS * 16


def _attention_lds(lds) -> dict:
    """The attention's words in the select's, which is done with them."""
    out, at = {"q": lds.sk.ptr, "kt": lds.ent.ptr}, 0
    for name, words in (
        ("red", 8 * 256), ("p", sc.HEADS * sc.KEYS // 2), ("stat", 4 * sc.HEADS),
        ("ok", sc.KEYS), ("sc", 4 * sc.SPLITS), ("xl", sc.ROWS * sc.XS),
    ):  # fmt: skip
        out[name] = lds.hist.ptr + at
        at += words
    return out


def attention_words() -> dict:
    """What ``_attention_lds`` puts where: name -> words, for the build's check."""
    return {
        "sk": sc.HEADS * sc.QS,
        "ent": sc.KEYS * sc.KS,
        "hist": 8 * 256 + sc.HEADS * sc.KEYS // 2 + 4 * sc.HEADS + sc.KEYS
        + 4 * sc.SPLITS + sc.ROWS * sc.XS,
    }  # fmt: skip


def build(key: DsaCoreBuild):
    if key in _BUILDS:
        return _BUILDS[key]
    from sgl_amd_mono.kimi_k3.gfx950.layer import flags_offset

    index = key.index
    assert ip.supported(index.rows, index.pages), key
    flags, hist_words = flags_offset(), ip.hist_words(index)
    sizes = {
        "sk": ix.ROW_GROUP * index.leaf_keys,
        "hist": ix.ROW_GROUP * hist_words,
        "ent": 2 * ip.CAND,
    }
    for name, words in attention_words().items():
        assert words <= sizes[name], (name, words, sizes[name])

    @fx.struct
    class Smem:
        sk: fx.Array[fx.Int32, sizes["sk"], 16]
        hist: fx.Array[fx.Int32, sizes["hist"], 16]
        ent: fx.Array[fx.Int32, sizes["ent"], 16]
        leaf_tab: fx.Array[fx.Int32, 3 * index.leaves, 16]
        stairs: fx.Array[fx.Int32, ix.ROW_GROUP * (ip.SLOTS + 4), 16]
        win: fx.Array[fx.Int32, ix.ROW_GROUP * 4, 16]
        red: fx.Array[fx.Int32, 48, 16]
        tls: fx.Array[fx.Int64, TL_POINTS if key.timeline else 1, 16]

    keyed = (*key_tuple(key, SOURCES), ("flags", flags))

    @flyc.kernel(
        name=f"k3_mono_dsa_core_p{key.pages}_t{int(key.timeline)}"
        + ("_st" if key.one_store else ""),
        known_block_size=[THREADS, 1, 1],
    )
    def dsa_core(
        q: Int64, qs: Int64, w: Int64, ik: Int64, iks: Int64, table: Int64, row_ends: Int64,
        cap: Int32, slots_out: Int64, exchange: Int64, qn: Int64, qn_row: Int64, qn_head: Int64,
        qr: Int64, qr_row: Int64, qr_head: Int64, kv: Int64, wv: Int64, gate: Int64,
        gate_row: Int64, out: Int64, qk_scale: Int32, scratch: Int64, peers: Int64, rank: Int32,
        epoch: Int64, layer: Int32, tl: Int64,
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
            positions = scratch + fx.Int64(sc.scratch_bytes())
            c, tag = ix.context(
                index,
                {
                    "sk": lds.sk.ptr, "hist": lds.hist.ptr, "ent": lds.ent.ptr,
                    "leaf_tab": lds.leaf_tab.ptr, "stairs": lds.stairs.ptr,
                    "win": lds.win.ptr, "red": lds.red.ptr,
                },
                {"q": q, "qs": qs, "w": w, "kv": ik, "ks": iks, "table": table, "out": None},
                tid=tid, bid=bid, row_ends=row_ends, cap=cap, exchange=exchange, rank=rank,
                epoch=epoch, layer=layer, on=on, tls=tls, positions=positions,
            )  # fmt: skip
            ix.stage_score(c)
            stamp(on, tls, tid, 1)
            ix.rounds(c, tag)
            stamp(on, tls, tid, 7)
            c = sc.context(
                _attention_lds(lds),
                {
                    "qn": qn, "qn_row": qn_row, "qn_head": qn_head, "qr": qr, "qr_row": qr_row,
                    "qr_head": qr_head, "kv": kv, "table": table, "slots_out": slots_out,
                    "wv": wv, "gate": gate, "gate_row": gate_row, "out": out,
                },
                tid=tid, bid=bid, qk_scale=qk_scale, scratch=scratch, on=on, tls=tls,
                positions=positions, mark0=ix.TL_POINTS,
            )  # fmt: skip
            sc.run(c, tag)
            stamp_flush(on, tls, tl, tid, bid, TL_POINTS)

    @flyc.jit
    def launch(
        q: Int64, qs: Int64, w: Int64, ik: Int64, iks: Int64, table: Int64, row_ends: Int64,
        cap: Int32, slots_out: Int64, exchange: Int64, qn: Int64, qn_row: Int64, qn_head: Int64,
        qr: Int64, qr_row: Int64, qr_head: Int64, kv: Int64, wv: Int64, gate: Int64,
        gate_row: Int64, out: Int64, qk_scale: Int32, scratch: Int64, peers: Int64, rank: Int32,
        epoch: Int64, layer: Int32, tl: Int64, stream: fx.Stream = _STREAM,
    ):  # fmt: skip
        _ = keyed
        dsa_core(
            q, qs, w, ik, iks, table, row_ends, cap, slots_out, exchange, qn, qn_row, qn_head,
            qr, qr_row, qr_head, kv, wv, gate, gate_row, out, qk_scale, scratch, peers, rank,
            epoch, layer, tl,
        ).launch(grid=(BLOCKS,), block=(THREADS,), stream=stream)  # fmt: skip

    _BUILDS[key] = launch
    return launch


def dsa_core_launch(
    key: DsaCoreBuild, *, query, scale, weights, payload, pscale, table, row_ends, slots,
    exchange, q_nope, q_rope, kv, w_vc, gate, out, sm_scale, scratch, peers, rank, epoch,
    layer, tl=None,
):  # fmt: skip
    """``index_split_launch``'s inputs, its slots [8, 2048] (written for whoever reads them after
    the launch), and ``sparse_core_launch``'s. The KV rows of this step's tokens are in ``kv``
    already: a query may select them."""
    import torch

    cap = ix.check_operands(
        key.index, query, scale, weights, payload, pscale, table, row_ends, slots
    )
    sc.check_operands(q_nope, q_rope, kv, w_vc, gate, out)
    assert scratch.numel() * scratch.element_size() >= scratch_bytes()
    _run_compiled(
        build(key),
        query.data_ptr(), scale.data_ptr(), weights.data_ptr(), payload.data_ptr(),
        pscale.data_ptr(), table.data_ptr(), row_ends.data_ptr(), cap, slots.data_ptr(),
        exchange.data_ptr(), q_nope.data_ptr(), 2 * q_nope.stride(0), 2 * q_nope.stride(1),
        q_rope.data_ptr(), 2 * q_rope.stride(0), 2 * q_rope.stride(1), kv.data_ptr(),
        w_vc.data_ptr(), gate.data_ptr(), 2 * gate.stride(0), out.data_ptr(),
        sc.scale_bits(sm_scale), scratch.data_ptr(), peers.data_ptr(), rank, epoch.data_ptr(),
        layer, 0 if tl is None else tl.data_ptr(), torch.cuda.current_stream(),
    )  # fmt: skip
