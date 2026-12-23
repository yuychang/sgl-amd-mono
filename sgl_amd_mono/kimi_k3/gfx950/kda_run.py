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

``head``: the run starts with a DSA layer's K2 (its attention output in memory), as C1's step is cut: a DSA
layer and the three KDA layers behind it. The seams are then the ones C1 ships, 56 CTAs before K1 and four a
row before K2, so what one stores another CTA reads, mostly on another XCD. Those values are stored and loaded
device-coherent (``stream_dev``, ``bank_dev``), and each reader is behind its writers' drained stores:

    updated prefix    K2's seam -> the next K1 seam, whose CTAs have run an up task: it waits on the shared
                      down, that on H, that on every XRDY flag of the seam
    completed stream  K1's seam -> K2's, whose CTAs have run a KDA task behind every XRDY flag of K1's
    bank row          (``writes``) K1's seam of layer 1 -> every K2 seam from layer 2 on: the same flags

``writes``: layer 1 writes the bank, so the layers from there on read one snapshot more. Only the seams depend
on that; they are the only code a run has twice. Layer 1 keeps the 56 CTAs before K2 too, as C1 ships it.
"""

from functools import partial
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
from sgl_amd_mono.common.ops import KernArgs, fresh, ld_i32, sfresh64, sload64, uniform
from sgl_amd_mono.common.plan import BLOCKS, THREADS, kernel_sources, key_tuple
from sgl_amd_mono.common.sync import Agrees, Mailbox, preg, shift, sreg
from sgl_amd_mono.kimi_k3.gfx950 import kda_layer as one
from sgl_amd_mono.kimi_k3.gfx950 import layer as k2
from sgl_amd_mono.kimi_k3.gfx950.attention import kda
from sgl_amd_mono.kimi_k3.gfx950.kda_layer import K2_SLOT, TL_POINTS, TP, KdaLayerBuild
from sgl_amd_mono.kimi_k3.gfx950.stages import moe as k2b
from sgl_amd_mono.kimi_k3.gfx950.stages import oproj as k2a
from sgl_amd_mono.kimi_k3.gfx950.stages.dims import HIDDEN, NA
from sgl_amd_mono.kimi_k3.gfx950.stages.seams import SEAMS
from sgl_amd_mono.kimi_k3.gfx950.stamps import stamp, stamp_begin, stamp_flush
from sgl_amd_mono.kimi_k3.gfx950.tag import step_tag

SOURCES = kernel_sources(__name__)
MAX_LAYERS = 4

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
# what a ``head`` run takes as arguments and not from its table: a step's own tensors, whose addresses are known only
# while a graph that launches it is captured. ``stream`` and ``core``: layer 0's input rows and attention output;
# ``kept``: layer 0's output, rows that nothing else in the run writes; ``out``: the last layer's output
GIVEN = ("stream", "core", "kept", "out", "blocks", "st_idx")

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
    head: bool = False  # layer 0 is a DSA layer's K2. ``k1`` and ``k2`` are the last layer's builds
    writes: bool = False  # ``head``: layer 1 writes the bank's last row
    x_direct: bool = False  # ``KdaLayerBuild.x_direct``
    twin: bool = False  # timing checks: the same launch with a block that never runs
    # diagnostic only, never served: ``head``'s hand-offs between CTAs without the device-coherent accesses
    plain: bool = False


def supported(key: KdaRunBuild) -> bool:
    """``k1`` and ``k2`` name no bank write: a run has one only at layer 1, by ``writes``."""
    mixed = key.head and key.seam == "columns"
    return (
        one.supported(key.k1, key.k2) and key.k1.write_idx < 0 and 1 < key.layers <= MAX_LAYERS and key.seam in SEAMS
        and (mixed or k2.seam_of(key.k2.opt) in (SEAMS["columns"], SEAMS[key.seam]))
        and (not key.head or mixed and not key.hold and key.ahead < 0 and k2.seam_of(key.k2.opt) is SEAMS["quarters"])
        and (not key.writes or key.head and key.k1.nblocks > 1)
        and (not key.hold or key.seam == "columns") and key.ahead <= kda.PER_WAVE and 2 * (BLOCKS - SEAMS[key.seam].ctas) >= kda.GEMV_TASKS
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
        c["poll"]([(c["part"], ((bid % NA) * c["S"] * c["NS"] + c["NB"]) * 2, 1)], wave_agrees=Agrees.ONE_LANE)
    gpu.barrier()


def _k1_operands(z):
    """K1's operands by its stages' names: the incoming rows ``prefix_in``, the completed stream ``prefix``."""
    a = {n.removeprefix("k_"): x for n, x in vars(operands(z.base, *K1_PTRS, *INTS)).items()}
    g = z.m.ka("kept", "blocks", "st_idx")
    whole = (z.li == 1).select(g.kept, a["prefix"])
    return a | {"prefix_in": a["prefix"], "prefix": whole, "blocks": g.blocks, "st_idx": g.st_idx, "delta": 0, "x_dbg": 0}


def _k2_names(f, key, z):
    """K2's operands and the names its stages read, for the part of the layer that is about to run."""
    m, li, a = z.m, z.li, vars(operands(z.base, *K2_PTRS, "blk_sm", "blk_sr"))
    g = m.ka("stream", "core", "kept", "out", "blocks")
    came = (li == 0).select(g.stream, (li == 1).select(g.kept, a["prefix_in"]))
    a |= {"prefix_in": came, "core": g.core, "out": g.out, "blocks": g.blocks, "x_dbg": 0}
    scratch, own, peers, epoch = (sfresh64(v) for v in (m.scratch, m.own, m.peers, m.epoch))
    bases = [sload64(peers + fx.Int64(8 * p)) for p in range(TP)]
    par = uniform(ld_i32(epoch, 0)) % 2
    tid = fresh(z.tid) & (THREADS - 1)  # off K1's lane math (``kda_layer``)
    c = f.k2_context(
        a, m.lds, m.rl, m.st, scratch, own, bases, par, z.slot, Mailbox(z.tag + K2_SLOT), m.rank, tid, z.bid,
    )  # fmt: skip
    return c | {"loads_done": key.loads_done, "stream_dev": not key.plain}


@flyc.jit
def _head_oproj(f, key, z):
    """The DSA layer's o_proj, from its attention output in memory, where K2 alone has it with this seam."""
    c = _k2_names(f, key, z)
    first = SEAMS["quarters"].ctas
    n = BLOCKS - first
    c |= {"oproj_order": True, "o_place": (n, k2.OTASKS // n)}
    if c["bid"] >= first:
        k2.stage_oproj(c, c["bid"] - first)


@flyc.jit
def _kda_oproj(f, key, z):
    """A KDA layer behind another layer of the run: K1, then o_proj."""
    m, tid, bid, li, on = z.m, z.tid, z.bid, z.li, f.timeline
    scratch, own = sfresh64(m.scratch), sfresh64(m.own)
    mb2 = Mailbox(z.tag + K2_SLOT)
    core = sreg(scratch, f.lay1["core"][0], "core")
    c = f.k1_context(
        _k1_operands(z), m.lds, m.st, scratch, Mailbox(z.tag - 1),
        lambda t, task, e, ys: mb2.put_bf(core, one.core_elem(t, task, e), ys), tid, bid,
    )  # fmt: skip
    finals = k2.sent_offset() + k2.sent_layout()["finals"][0]
    c |= {
        "delta_lds": m.st.attn1.peek().dl.ptr, "stream_dev": not key.plain,
        "finals_own": shift(preg(own, finals, "finals"), fx.Int64((z.slot + 1) % 2) * k2.sent_half_bytes()),
    }  # fmt: skip
    join, nb = SEAMS["columns"].attention_deferred, key.k1.nblocks
    c_write = c | {"NB": nb - 1, "NS": nb, "write_idx": nb - 1, "bank_dev": not key.plain}
    if bid < NA:
        if const_expr(key.writes):
            if li == 1:
                join(c_write, bid)
            else:
                join(c, bid)
        else:
            join(c, bid)
    if const_expr(key.twin):  # noqa: SIM102 (traced: `and` does not combine traced values)
        if m.rank < 0:  # not on ``bid``: LLVM knows its range here and drops the block
            kda.gemv_two(c, 0)
    one.in_proj(c, bid, NA, key.ahead)
    kda.kda_tasks(c, on, c["tls"])
    c2 = _k2_names(f, key, z)
    if bid >= one.O0:
        one.stage_oproj(c2, bid)


@flyc.jit
def _mlp_by_layer(c, bid, li, nb, writes, dev):
    """The seam before K2: four CTAs a row, but in the layer that writes the bank."""
    quarters, columns, ctas = SEAMS["quarters"].mlp, SEAMS["columns"].mlp, SEAMS["quarters"].ctas
    c_head, c_write, c_deep = c | {"NB": nb - 1, "NS": nb}, c | {"reset": True}, c | {"bank_dev": dev}
    if const_expr(writes):
        if li == 1:
            columns(c_write, bid)
        if (li == 0) & (bid < ctas):
            quarters(c_head, bid)
        if (li > 1) & (bid < ctas):
            quarters(c_deep, bid)
    else:
        if bid < ctas:
            quarters(c, bid)


@flyc.jit
def _headed_layer(f, key, m, li):
    """Layer ``li`` of a run that starts with a DSA layer's K2."""
    tid, bid = fresh(m.tid) & (THREADS - 1), _sfresh(m.bid) & (BLOCKS - 1)
    slot = m.layer + li
    z = SimpleNamespace(
        m=m, li=li, tid=tid, bid=bid, slot=slot, base=m.table + fx.Int64(li) * ROW, tag=step_tag(sfresh64(m.epoch), slot)
    )
    on, tls = f.timeline, m.lds.tls.ptr
    if const_expr(on):
        gpu.barrier()
    stamp_begin(on, tls, tid, TL_POINTS)
    if li == 0:
        _head_oproj(f, key, z)
    else:
        _kda_oproj(f, key, z)
    stamp(on, tls, tid, 1)
    c = _k2_names(f, key, z)
    four, wide = SEAMS["quarters"].flags, SEAMS["columns"].flags
    c["xflags"] = (li == 1).select(fx.Int32(wide), fx.Int32(four)) if key.writes else four
    mlp = partial(_mlp_by_layer, li=li, nb=key.k2.nblocks, writes=key.writes, dev=not key.plain)
    one.k2_rest(c, f, c["args"]["w_sd"], SimpleNamespace(ctas=NA, mlp=mlp))
    if li == key.layers - 1:
        if (bid >= k2b.RED0) & (bid < k2b.RED0 + k2b.RED_TASKS):
            k2b.stage_reduce(c, bid - k2b.RED0)
    stamp(on, tls, tid, 7)
    stamp_flush(on, tls, m.tl + fx.Int64(li) * (BLOCKS * TL_POINTS * 8), tid, bid, TL_POINTS)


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
    one.in_proj(c1, bid, ctas, key.ahead)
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
    if key.head:
        f = one.frame(KdaLayerBuild(k1=key.k1, k2=kk, x_direct=key.x_direct, mlp_seam_only=True), defer=True)
    else:
        f = one.frame(KdaLayerBuild(k1=key.k1, k2=kk), defer=True, seam=SEAMS[key.seam])
    layer_of = _headed_layer if key.head else _layer
    Smem, RouteLds, StageLds = f.Smem, f.RouteLds, f.StageLds
    keyed = key_tuple(key, SOURCES)
    name = (
        f"k3_mono_kda_run{key.layers}_s{f.s}_nb{kk.nblocks}_t{int(f.timeline)}_w{key.k1.wfmt}_{key.seam}"
        + ("_hold" if key.hold else "")
        + (f"_a{key.ahead}" if key.ahead >= 0 else "")
        + ("_ld" if key.loads_done else "")
        + ("_dsa" if key.head else "")
        + ("_wr" if key.writes else "")
        + ("_xd" if key.x_direct else "")
        + ("_twin" if key.twin else "")
        + ("_plain" if key.plain else "")
        + (f"_o{kk.opt}" if kk.opt != k2.K2_OPT else "")
    )

    ka = KernArgs([(n, 8) for n in ("epoch", "scratch", "peers", "table", "tl", *GIVEN)] + [("rank", 4), ("layer", 4)])

    @flyc.kernel(name=name, known_block_size=[THREADS, 1, 1])
    def kda_run(
        epoch: Int64, scratch: Int64, peers: Int64, table: Int64, tl: Int64, stream: Int64, core: Int64, kept: Int64,
        out: Int64, blocks: Int64, st_idx: Int64, rank: Int32, layer: Int32,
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
                table=table, tl=tl, rank=rank, layer=layer, ka=ka, lds=alloc.allocate(Smem).peek(),
                rl=alloc.allocate(RouteLds).peek(), st=alloc.allocate(StageLds),
            )  # fmt: skip
            for li in range(key.layers):
                layer_of(f, key, m, li)

    @flyc.jit
    def launch(
        epoch: Int64, scratch: Int64, peers: Int64, table: Int64, tl: Int64, stream: Int64, core: Int64, kept: Int64,
        out: Int64, blocks: Int64, st_idx: Int64, rank: Int32, layer: Int32, queue: fx.Stream = _STREAM,
    ):  # fmt: skip
        _ = keyed
        kda_run(epoch, scratch, peers, table, tl, stream, core, kept, out, blocks, st_idx, rank, layer).launch(
            grid=(BLOCKS,), block=(THREADS,), stream=queue
        )  # fmt: skip

    _BUILDS[key] = launch
    return launch


def table_rows(key: KdaRunBuild, layers: list, *, prefixes, blocks, stream=None, out=None) -> list:
    """The run's operand table as host integers, a row a layer. ``layers``: ``kda_layer_launch``'s (k1_args, k2_args) a
    layer, without the residual's buffers; ``prefixes``: two row buffers the layers' updated prefixes alternate in;
    ``stream`` and ``out``: the first layer's input rows and the last one's output. A ``head`` run has no k1_args for
    layer 0 and takes ``GIVEN`` at the launch: here ``blocks`` and ``st_idx`` give only their strides."""
    assert len(layers) == key.layers and blocks.size(1) >= key.k2.nblocks and (stream is None) == (out is None) == key.head
    address = lambda t: 0 if t is None else t.data_ptr()  # noqa: E731
    rows = []
    for i, (a, b) in enumerate(layers):
        assert (a is None) == (key.head and i == 0)
        assert b["w_o"].dtype == torch.bfloat16 and b["w_o"].shape == (HIDDEN, k2a.PROJ) and b["w_o"].is_contiguous()
        assert b["w_up"].is_contiguous()
        # layer i > 0 completes the stream in the buffer that holds layer i - 1's updated prefix
        came = stream if i == 0 else prefixes[(i - 1) % 2]
        ptr = {n: b[n] for n in K2_PTRS if n not in ("prefix_in", "prefix", "out")}
        ptr |= {"k_prefix": came, "prefix_in": came, "prefix": prefixes[i % 2], "out": out, "blocks": None if key.head else blocks}
        val = dict.fromkeys(INTS, 0) | dict(blk_sm=blocks.stride(0), blk_sr=blocks.stride(1))
        if a is not None:
            kda.wfmt.check(fmt=key.k1.wfmt, w=a["w_in"], scale=a["w_in_scale"], rows=kda.NPROJ, k=HIDDEN)
            assert a["conv_state"].dtype == torch.bfloat16
            assert a["rstate"].dtype == kda.state_dtype(key.k1) and a["ring"][0].shape[2] >= key.k1.qlen
            ring = dict(zip(("ring_k", "ring_v", "ring_g", "ring_b"), a["ring"]))
            conv = a["conv_state"]
            ptr |= {
                "k_ares_nw": a["ares_nw"], "k_ares_qk": a["ares_qk"], "k_in_nw": a["in_nw"], "conv_st": conv,
                "w_ins": a["w_in_scale"], "w_in_fab": a["w_in_fab"], **ring, "st_idx": None if key.head else a["st_idx"],
                **{n: a[n] for n in ("w_in", "w_fb", "conv_w", "a_log", "dt_bias", "on_w", "rstate", "num_acc")},
            }  # fmt: skip
            val |= dict(
                cs_seq=conv.stride(0), cs_dim=conv.stride(1), cs_tok=conv.stride(2), rs_seq=a["rstate"].stride(0),
                st_stride=a["st_idx"].stride(0), rk_seq=ring["ring_k"].stride(0), rv_seq=ring["ring_v"].stride(0),
                rg_seq=ring["ring_g"].stride(0), rb_seq=ring["ring_b"].stride(0), ring_len=ring["ring_k"].shape[2],
            )  # fmt: skip
        rows.append([val[n] if n in val else address(ptr.get(n)) for n in FIELDS])
    return rows


def run_table(key: KdaRunBuild, layers: list, *, blocks, **kw) -> torch.Tensor:
    """``table_rows`` on the device: once, outside any graph capture, and kept while a graph that launches it lives."""
    return torch.tensor(table_rows(key, layers, blocks=blocks, **kw), dtype=torch.int64, device=blocks.device)


def kda_run_launch(key: KdaRunBuild, table, *, scratch, peers, rank, epoch, layer, tl=None, given=None) -> None:
    """``layer``: the first layer's slot; the run takes ``key.layers`` slots from there. ``given``: ``GIVEN``'s tensors
    by name, for a ``head`` run. ``tl``: int64 [layers, BLOCKS, TL_POINTS] of a timeline build."""
    assert table.shape == (key.layers, len(FIELDS)) and scratch.numel() >= one.scratch_alloc_bytes()
    assert 0 <= layer and layer + key.layers <= K2_SLOT and k2.SENT_READY and (given is not None) == key.head
    if key.head:
        rows = key.k2.tokens
        assert set(given) == set(GIVEN) and given["st_idx"].dtype == torch.int32
        assert all(given[n].shape == (rows, HIDDEN) for n in ("stream", "kept", "out")) and given["core"].shape == (rows, k2a.PROJ)
        assert all(given[n].dtype == torch.bfloat16 and given[n].is_contiguous() for n in ("stream", "core", "kept", "out"))
        assert given["blocks"].dtype == torch.bfloat16 and given["blocks"].size(1) >= key.k2.nblocks
    _run_compiled(
        build(key), epoch.data_ptr(), scratch.data_ptr(), peers.data_ptr(), table.data_ptr(),
        0 if tl is None else tl.data_ptr(), *(given[n].data_ptr() if key.head else 0 for n in GIVEN), rank, layer,
        torch.cuda.current_stream(),
    )  # fmt: skip
