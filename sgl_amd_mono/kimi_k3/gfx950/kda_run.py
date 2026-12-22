# SPDX-License-Identifier: Apache-2.0
"""Consecutive Kimi-K3 KDA layers in one resident launch: ``kda_layer``'s body in a loop.

The arithmetic and every reduction order are the separate launches': the outputs are theirs bit for
bit. What changes is the boundary between two layers:

    FINAL     the last layer's partials stay where the ranks pushed them; the next layer's attention
              seam sums them into the stream itself (no reduce CTAs, no store, no reload)
    in_proj   a CTA goes on to the next layer as soon as its own last task is done, so its first
              row group's weights are read under the tail, the exchange and the seam (``hold``
              takes that away: a control)

Each layer has its own tag slot (``layer`` + its place), and its operands come from a table the host
fills once (``run_table``). Without a launch end between two layers, what a launch reuses must be safe
by dependence alone:

    mailboxes      a pair of layer i is overwritten in layer i + 1 only after every CTA has done a task
                   (a down or a shared-down) behind its last read of layer i; FINAL waits for all of them
    sentinels      two copies alternate by layer. A copy's re-arming stores drain at its CTA's next
                   ``publish``, which the pushes of the layer after next depend on
    prefix rows    two buffers alternate; a column range is written and read by one CTA only
"""

from types import SimpleNamespace

import flydsl.compiler as flyc
import flydsl.expr as fx
import msgspec
import torch
from aiter.ops.flydsl.kernels.tensor_shim import _run_compiled
from flydsl._mlir.dialects import llvm
from flydsl.expr import const_expr, gpu
from flydsl.expr.typing import Int32, Int64, T

from sgl_amd_mono.common import guard
from sgl_amd_mono.common.ops import fresh, ld_i32, sfresh64, sload64, uniform
from sgl_amd_mono.common.plan import BLOCKS, THREADS, kernel_sources, key_tuple
from sgl_amd_mono.common.sync import Mailbox, preg, shift, sreg
from sgl_amd_mono.kimi_k3.gfx950 import kda_layer as one
from sgl_amd_mono.kimi_k3.gfx950 import layer as k2
from sgl_amd_mono.kimi_k3.gfx950.attention import kda
from sgl_amd_mono.kimi_k3.gfx950.kda_layer import K2_SLOT, KDA_TASKS, TL_POINTS, TP, ColumnSeam, KdaLayerBuild
from sgl_amd_mono.kimi_k3.gfx950.stages import moe as k2b
from sgl_amd_mono.kimi_k3.gfx950.stages import oproj as k2a
from sgl_amd_mono.kimi_k3.gfx950.stages.dims import HIDDEN, NA
from sgl_amd_mono.kimi_k3.gfx950.stamps import stamp_begin, stamp_flush
from sgl_amd_mono.kimi_k3.gfx950.tag import step_tag

SOURCES = kernel_sources(__name__)
MAX_LAYERS = 4
SEAMS = {"columns": ColumnSeam}  # name -> the seam's owner (``kda_layer.ColumnSeam`` says what it owes)

# a layer's operands in the table, 8 bytes each: pointers, then strides
K1_PTRS = (
    "k_prefix", "blocks", "k_ares_nw", "k_ares_qk", "k_in_nw", "w_in", "w_fb", "conv_w", "conv_st",
    "a_log", "dt_bias", "on_w", "rstate", "st_idx", "num_acc", "ring_k", "ring_v", "ring_g", "ring_b",
    "w_ins", "w_in_fab",
)  # fmt: skip
K2_PTRS = (
    "prefix_in", "w_o", "prefix", "ares_nw", "ares_qk", "in_nw", "w_gate", "bias", "w_ld", "w_sgu",
    "w_sd", "w13", "w13s", "w2", "w2s", "ln_w", "w_up", "out",
)  # fmt: skip
K1_INTS = (
    "cs_seq", "cs_dim", "cs_tok", "rs_seq", "st_stride", "rk_seq", "rv_seq", "rg_seq", "rb_seq", "ring_len",
)  # fmt: skip
INTS = ("blk_sm", "blk_sr", *K1_INTS)
FIELDS = (*K1_PTRS, *K2_PTRS, *INTS)
ROW = len(FIELDS) * 8

_STREAM = fx.Stream(None)


class KdaRunBuild(msgspec.Struct, frozen=True):
    k1: kda.KdaPreBuild
    k2: k2.K2Build
    layers: int = 2
    hold: bool = False  # the next layer's in_proj only once its stream is in: a control
    seam: str = "columns"
    # >= 0: no in_proj on the seam's CTAs, which could read theirs only after the seam. All 393 row groups on the
    # others, two each, the second's first ``ahead`` chunks (of 7) read as early as the first group
    ahead: int = -1
    # o_proj's later tasks do not wait for the first one's pushes to be acknowledged (``stage_oproj``)
    loads_done: bool = False


def supported(key: KdaRunBuild) -> bool:
    """Runs of one bank depth: no block-write layer among them yet."""
    return (
        one.supported(key.k1, key.k2) and key.k1.write_idx < 0 and 1 < key.layers <= MAX_LAYERS and key.seam in SEAMS
        and key.ahead <= kda.PER_WAVE and 2 * (BLOCKS - SEAMS[key.seam].ctas) >= kda.GEMV_TASKS
    )


def operands(base, *names):
    """The named operands of the layer whose table row is at ``base``, scalar loads where a stage
    needs them (as ``ops.KernArgs``, whose arguments are in the kernarg segment)."""
    from flydsl._mlir import ir

    ptr4 = ir.Type.parse("!llvm.ptr<4>")
    b = sfresh64(base)
    got = {}
    for n in names:
        nb = 4 if n in INTS else 8
        p = llvm.inttoptr(ptr4, (b + fx.Int64(8 * FIELDS.index(n))).ir_value())
        v = llvm.load(T.i32 if nb == 4 else T.i64, p, alignment=nb, invariant=True)
        got[n] = fx.Int32(v) if nb == 4 else fx.Int64(v)
    return SimpleNamespace(**got)


def _sfresh(v):
    """``ops.sfresh64`` of a wave-uniform i32."""
    return fx.Int32(
        llvm.inline_asm(T.i32, [fx.Int32(v).ir_value()], "s_mov_b32 $0, $1", "=s,s", has_side_effects=True)
    )


@flyc.jit
def _stream_in(c, bid):
    """``hold``: until slice ``bid`` % NA has summed the stream (token 0's prefix pair in PART)."""
    if c["tid"] == 0:
        c["poll"]([(c["part"], ((bid % NA) * c["S"] * c["NS"] + c["NB"]) * 2, 1)])
    gpu.barrier()


@flyc.jit
def _layer(f, key, m, li):
    """Layer ``li`` of the run on this CTA."""
    # opaque copies a layer: whatever depends only on these is the same in every layer, and LLVM
    # hoists it all out of the loop and keeps it live (390 VGPR spills). The masks keep the ranges
    tid, bid = fresh(m.tid) & (THREADS - 1), _sfresh(m.bid) & (BLOCKS - 1)
    scratch, epoch, own, peers = (sfresh64(v) for v in (m.scratch, m.epoch, m.own, m.peers))
    on, tls = f.timeline, m.lds.tls.ptr
    base = m.table + fx.Int64(li) * ROW
    slot = m.layer + li
    tag = step_tag(epoch, slot)
    first = li == 0
    # read before the traced branches
    ctas, attention, deferred = f.seam.ctas, f.seam.attention, f.seam.attention_deferred
    if const_expr(on):
        gpu.barrier()
    stamp_begin(on, tls, tid, TL_POINTS)
    # ---------------------------------------------------- K1
    v = vars(operands(base, *K1_PTRS, *INTS))
    a1 = {n.removeprefix("k_"): x for n, x in v.items()} | {"delta": 0, "x_dbg": 0}
    mb2 = Mailbox(tag + K2_SLOT)
    core = sreg(scratch, f.lay1["core"][0], "core")
    c1 = f.k1_context(
        a1, m.lds, m.st, scratch, Mailbox(tag - 1),
        lambda t, task, e, ys: mb2.put_bf(core, one.core_elem(t, task, e), ys), tid, bid,
    )  # fmt: skip
    c1["delta_lds"] = m.st.attn1.peek().dl.ptr
    finals = k2.sent_offset() + k2.sent_layout()["finals"][0]
    c1["finals_own"] = shift(preg(own, finals, "finals"), fx.Int64((slot + 1) % 2) * k2.sent_half_bytes())
    if bid < ctas:
        if first:
            attention(c1, bid)
        else:
            deferred(c1, bid)
    if const_expr(key.hold):
        if (li > 0) & (bid >= ctas):
            _stream_in(c1, bid)
    if const_expr(key.ahead >= 0):
        rg0 = 2 * (bid - ctas)
        holds = (bid >= ctas) & (rg0 < kda.GEMV_TASKS)
        accs = [fx.Vector.filled(4, 0.0, fx.Float32) for _ in range(2)]
        if holds:
            accs = kda.gemv_ahead(c1, rg0, key.ahead)
        if holds & (bid >= KDA_TASKS):
            kda.gemv_put(c1, rg0, accs)
        c1["one"], c1["put_after"] = 0, (holds, rg0, accs)
    else:
        rg0 = KDA_TASKS + 2 * (bid - KDA_TASKS)
        if (bid >= KDA_TASKS) & (rg0 < kda.GEMV_TASKS):
            kda.gemv_two(c1, rg0)
    kda.kda_tasks(c1, on, c1["tls"])
    # ---------------------------------------------------- K2
    a = operands(base, *K2_PTRS, "blocks", "blk_sm", "blk_sr")
    bases = [sload64(peers + fx.Int64(8 * p)) for p in range(TP)]
    par = uniform(ld_i32(epoch, 0)) % 2
    c = f.k2_context(
        {**vars(a), "x_dbg": 0}, m.lds, m.rl, m.st, scratch, own, bases, par, slot, mb2, m.rank, tid, bid
    )  # fmt: skip
    c["loads_done"] = key.loads_done
    one.k2_half(c, f, a.w_sd)
    if li == key.layers - 1:
        if (bid >= k2b.RED0) & (bid < k2b.RED0 + k2b.RED_TASKS):
            k2b.stage_reduce(c, bid - k2b.RED0)
    stamp_flush(on, tls, m.tl + fx.Int64(li) * (BLOCKS * TL_POINTS * 8), tid, bid, TL_POINTS)


_BUILDS: dict = {}


def build(key: KdaRunBuild):
    if key in _BUILDS:
        return _BUILDS[key]
    assert supported(key), key
    kk = key.k2
    f = one.frame(KdaLayerBuild(k1=key.k1, k2=kk), defer=True, seam=SEAMS[key.seam])
    Smem, RouteLds, StageLds = f.Smem, f.RouteLds, f.StageLds
    keyed = key_tuple(key, SOURCES)
    name = (
        f"k3_mono_kda_run{key.layers}_s{f.s}_nb{kk.nblocks}_t{int(f.timeline)}_w{key.k1.wfmt}_{key.seam}"
        + ("_hold" if key.hold else "")
        + (f"_a{key.ahead}" if key.ahead >= 0 else "")
        + ("_ld" if key.loads_done else "")
        + (f"_o{kk.opt}" if kk.opt != k2.K2_OPT else "")
    )

    @flyc.kernel(name=name, known_block_size=[THREADS, 1, 1])
    def kda_run(
        epoch: Int64, scratch: Int64, peers: Int64, table: Int64, tl: Int64, rank: Int32, layer: Int32,
    ):  # fmt: skip
        _ = keyed
        own = sload64(peers + fx.Int64(rank) * 8)
        with guard.scope(
            guard.Guard(
                epoch, own=own, peers=peers, rank=rank, npes=TP, flags_offset=k2.flags_offset(),
                fault_site=kk.fault_site or None, fault_after=kk.fault_after,
            )  # fmt: skip
        ):
            alloc = fx.SharedAllocator()
            m = SimpleNamespace(
                tid=fx.thread_idx.x, bid=fx.block_idx.x, epoch=epoch, scratch=scratch, peers=peers, own=own,
                table=table, tl=tl, rank=rank, layer=layer, lds=alloc.allocate(Smem).peek(),
                rl=alloc.allocate(RouteLds).peek(), st=alloc.allocate(StageLds),
            )  # fmt: skip
            for li in range(key.layers):
                _layer(f, key, m, li)

    @flyc.jit
    def launch(
        epoch: Int64, scratch: Int64, peers: Int64, table: Int64, tl: Int64, rank: Int32, layer: Int32,
        stream: fx.Stream = _STREAM,
    ):  # fmt: skip
        _ = keyed
        kda_run(epoch, scratch, peers, table, tl, rank, layer).launch(
            grid=(BLOCKS,), block=(THREADS,), stream=stream
        )

    _BUILDS[key] = launch
    return launch


def run_table(key: KdaRunBuild, layers: list, *, stream, prefixes, blocks, out) -> torch.Tensor:
    """The run's operands on the device: once, outside any graph capture, and kept while a graph that
    launches it lives. ``layers``: ``kda_layer_launch``'s (k1_args, k2_args) a layer, without the
    residual's buffers. ``stream``: the first layer's input rows; ``prefixes``: two row buffers the
    layers' updated prefixes alternate in; ``out``: the last layer's output."""
    assert len(layers) == key.layers and blocks.size(1) >= key.k2.nblocks
    rows = []
    for i, (a, b) in enumerate(layers):
        kda.wfmt.check(fmt=key.k1.wfmt, w=a["w_in"], scale=a["w_in_scale"], rows=kda.NPROJ, k=HIDDEN)
        assert b["w_o"].dtype == torch.bfloat16 and b["w_o"].shape == (HIDDEN, k2a.PROJ) and b["w_o"].is_contiguous()
        assert b["w_up"].is_contiguous() and a["conv_state"].dtype == torch.bfloat16
        assert a["rstate"].dtype == kda.state_dtype(key.k1) and a["ring"][0].shape[2] >= key.k1.qlen
        # layer i > 0 completes the stream in the buffer that holds layer i - 1's updated prefix
        came = stream if i == 0 else prefixes[(i - 1) % 2]
        ring = dict(zip(("ring_k", "ring_v", "ring_g", "ring_b"), a["ring"]))
        ptr = {
            "k_prefix": came, "prefix_in": came, "prefix": prefixes[i % 2], "blocks": blocks, "out": out,
            "k_ares_nw": a["ares_nw"], "k_ares_qk": a["ares_qk"], "k_in_nw": a["in_nw"], "conv_st": a["conv_state"],
            "w_ins": a["w_in_scale"], "w_in_fab": a["w_in_fab"], **ring,
            **{n: a[n] for n in ("w_in", "w_fb", "conv_w", "a_log", "dt_bias", "on_w", "rstate", "st_idx", "num_acc")},
            **{n: b[n] for n in K2_PTRS if n not in ("prefix_in", "prefix", "out")},
        }  # fmt: skip
        conv = a["conv_state"]
        val = dict(
            blk_sm=blocks.stride(0), blk_sr=blocks.stride(1), cs_seq=conv.stride(0), cs_dim=conv.stride(1),
            cs_tok=conv.stride(2), rs_seq=a["rstate"].stride(0), st_stride=a["st_idx"].stride(0),
            rk_seq=ring["ring_k"].stride(0), rv_seq=ring["ring_v"].stride(0), rg_seq=ring["ring_g"].stride(0),
            rb_seq=ring["ring_b"].stride(0), ring_len=ring["ring_k"].shape[2],
        )  # fmt: skip
        rows.append([(0 if ptr[n] is None else ptr[n].data_ptr()) if n in ptr else val[n] for n in FIELDS])
    return torch.tensor(rows, dtype=torch.int64, device=blocks.device)


def kda_run_launch(key: KdaRunBuild, table, *, scratch, peers, rank, epoch, layer, tl=None) -> None:
    """``layer``: the first layer's slot; the run takes ``key.layers`` slots from there. ``tl``: int64
    [layers, BLOCKS, TL_POINTS] of a timeline build."""
    assert table.shape == (key.layers, len(FIELDS)) and scratch.numel() >= one.scratch_alloc_bytes()
    assert 0 <= layer and layer + key.layers <= K2_SLOT and k2.SENT_READY
    _run_compiled(
        build(key), epoch.data_ptr(), scratch.data_ptr(), peers.data_ptr(), table.data_ptr(),
        0 if tl is None else tl.data_ptr(), rank, layer, torch.cuda.current_stream(),
    )  # fmt: skip

