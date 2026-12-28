# SPDX-License-Identifier: Apache-2.0
"""One wide-row KDA layer launch: T1 .. T6 (``pre_attn`` -> KDA -> ``chain``).

    MoE tail (L-1) -> attention AttnRes seam -> in_proj -> KDA (a task a (request,
    head)) -> o_proj -> RS + residual -> MLP AttnRes seam -> MoE front (L)

The stages are ``pre_attn``'s and ``chain``'s, joined in one plan: the two halves
keep their region names in two contexts on one peer buffer (the post half's
regions after the pre half's), one tag. New hand-offs inside the launch, all at
device scope because the reader may sit on another XCD: KDA's core_out (each
(request, head) marked done in scratch; an o_proj tile waits for the heads of
its rows and K range), the prefix after the MoE tail (the RS stage's residual
input), and the bank row the attention seam writes (the MLP seam reads it).
"""

import dataclasses

import flydsl.compiler as flyc
import flydsl.expr as fx
from flydsl._mlir.dialects import llvm
from flydsl.expr import const_expr, gpu, range_constexpr, rocdl
from flydsl.expr.typing import Int32, Int64

from sgl_amd_mono.common import buffer_ops, guard
from sgl_amd_mono.common.ops import CM_DEV, CM_NT, KernArgs, load_ptr64, rsrc
from sgl_amd_mono.common.plan import (
    BLOCKS,
    THREADS,
    WAVES,
    first_task,
    kernel_sources,
    key_tuple,
)
from sgl_amd_mono.common.sync import Agrees, sreg
from sgl_amd_mono.kimi_k3.gfx950.attention import kda as k1
from sgl_amd_mono.kimi_k3.gfx950.stages import wfmt
from sgl_amd_mono.kimi_k3.gfx950.stamps import stamp, stamp_begin, stamp_flush
from sgl_amd_mono.kimi_k31.gfx950 import chain as post
from sgl_amd_mono.kimi_k31.gfx950 import pre_attn as pre
from sgl_amd_mono.kimi_k31.gfx950.stages import coll, ip_reg, joined_flow as flow
from sgl_amd_mono.kimi_k31.gfx950 import owner_seams
from sgl_amd_mono.kimi_k31.gfx950.stages import owner_kda_wide as kdaw
from sgl_amd_mono.kimi_k31.gfx950.stages import moe_front as mf
from sgl_amd_mono.kimi_k31.gfx950.stages.attnres import gc_pairs, red_words
from sgl_amd_mono.kimi_k31.gfx950.stages.gemm_coll import (
    _arrive_all,
    _push_band_flag,
    dev_emit,
    peer_ready,
    peer_shuffle,
)
from sgl_amd_mono.kimi_k31.gfx950.stages.tile import atomic_lin, bf16_emit
from sgl_amd_mono.kimi_k31.gfx950.stages.tile_mma import (
    DEPTH,
    RW,
    mma_tile as staged_tile,
    pad_units,
    w_preload,
)
from sgl_amd_mono.kimi_k31.opt import (
    OPT_GRAM_CACHE,
    OPT_HEAD_AHEAD,
    OPT_HEAD_SPLIT2,
    OPT_HEAD_SPLIT4,
    OPT_HEADS_EARLY,
    OPT_IP_REG,
    OPT_POLL_APART,
    OPT_POLL_FENCE,
    OPT_KDA_AHEAD,
    OPT_KDA_FIXED_PEER,
    OPT_KDA_PEER_GATE,
    OPT_NORM_AHEAD,
    OPT_PAD_SKIP,
    OPT_ROUTER_TILES,
    OPT_SDOWN_PLACE,
    OPT_SMALL_ROWS,
    OPT_TAIL_WRAP,
    OPT_X_DIRECT,
    OPT_TOPK_SLIM,
    OPT_TOPK_SLIM_WIDE,
)
from sgl_amd_mono.kimi_k31.plan import Plan


from flydsl.expr import range_constexpr
from flydsl.expr.typing import T
from sgl_amd_mono.common.ops import CM_SYS


@flyc.jit
def arrive(context,tid,bid,rows):
    for item in range_constexpr((rows*8+255)//256):
        task = bid+item*256
        if (task<rows*8) & (tid==64*item):
            context["put"](context["rsf_of"](task%8),context["rank"]*rows+task//8,fx.Int32(1))
    coll.issued(context)


@flyc.jit
def gather(context,tid,row,rows,destination,prefix):
    if tid<8:
        context["poll"]([(context["agf_own"],tid*rows+row,1),(context["capf_own"],tid*rows+row,1)],
                        wave_agrees=Agrees.OWN_ADDRESS)
    gpu.barrier()
    for element in range(tid,896,512):
        at = row*3584+element*4
        norm = fx.Vector(buffer_ops.buffer_load(rsrc(context["ag_own"].value),at,vec_width=4,dtype=T.i32,cache_modifier=CM_SYS))
        raw = fx.Vector(buffer_ops.buffer_load(rsrc(context["cap_own"].value),at,vec_width=4,dtype=T.i32,cache_modifier=CM_SYS))
        buffer_ops.buffer_store(norm,rsrc(destination),at)
        buffer_ops.buffer_store(raw,rsrc(prefix),at)

SOURCES = kernel_sources(__name__)

TP, H, SL, LAT, LSL = coll.TP, pre.H, pre.SL, pre.LAT, pre.LSL
KO = post.KO
# timeline marks: a CTA passes mark k when it has finished its tasks of that stage
MARKS = (
    "start",
    "t1 push",
    "t1 up",
    "t2 seam",
    "t3 in_proj",
    "kda",
    "t4 oproj",
    "t5 rs",
    "t5 seam",
    "t6 front",
    "route",
    "situ",
    "sdown",
    "end",
)
# the tail's finer points (mf.FINE_MARKS) follow the launch's marks in a timeline build's record
TL_FINE = len(MARKS)
TL_POINTS = TL_FINE + len(mf.FINE_MARKS)
GC_NBK = 8  # bank snapshots the Gram cache is laid out for


@dataclasses.dataclass
class LayerCfg:
    """GEMM configs of the five tile GEMMs: latent up, in_proj, o_proj, MoE front, shared down."""

    up: post.Gemm
    inp: post.Gemm
    oproj: post.Gemm
    front: post.Gemm
    sdown: post.Gemm

    def key(self):
        return tuple(
            g.key() for g in (self.up, self.inp, self.oproj, self.front, self.sdown)
        )


def plan(
    m,
    cfg,
    L,
    nvb_a,
    nvb_m,
    nf,
    capture=False,
    timeline=False,
    gram_cache=False,
    tail_groups=False,
    split=1,
    layout_nbk=None,
):
    """(combined Plan, pre plan, post plan). ``layout_nbk`` fixes both scalar exchange capacities so
    a later layer's peer flags never land on an earlier layer's raw tiles in the same half."""
    if layout_nbk is not None:
        assert 0 <= nvb_a <= layout_nbk and 0 <= nvb_m <= layout_nbk
        nvb_a = nvb_m = layout_nbk
    pp = pre.plan(m, cfg.up, cfg.inp, k1.NPROJ, nvb_a, L, True)
    po = post.plan(m, cfg.oproj, cfg.front, nf, nvb_m)
    p = Plan()
    for r in pp.regions:
        p.region(r.name, r.nbytes, r.peer)
    p.region("kdone", (m // L) * k1.NH * 8, peer=False)
    for r in po.regions:
        p.region("o_" + r.name, r.nbytes, r.peer)
    for s in pp.stages:
        p.stage(s.name, s.tasks, s.waits_on, s.all_ranks)
    for s in po.stages:
        waits = tuple(w for w in s.waits_on) + (("kda",) if s.name == "oproj" else ())
        p.stage(
            s.name if s.name != "seam" else "mseam",
            s.tasks,
            tuple(w if w != "seam" else "mseam" for w in waits),
            s.all_ranks,
        )
    gf, gs = cfg.front, cfg.sdown
    nbf = (m + gf.bm // gf.ks - 1) // (gf.bm // gf.ks)
    ft = mf.front_tiles(gf.bn, mf.ROUTER_TILE[gf.bm][0] if tail_groups == 3 else None)
    tnf = ft["tnf"]
    p.region("rgat", m * mf.E * 4)
    p.region("lgat", m * mf.LAT * 2)
    p.region("fgf", TP * nbf * ft["ntg"] * 8)
    p.region("fbuf", m * nf * 4, peer=False)
    p.region("sgu", m * 2 * mf.SI * 2, peer=False)
    p.region("smark", nbf * tnf * 8, peer=False)
    p.region("hbuf", m * mf.SI * 2, peer=False)
    p.region("hmark", m * 8, peer=False)
    p.region("srtmk", 8, peer=False)  # sort builds: sort_rows -> place_codes
    p.stage("route", m, waits_on=("front",), all_ranks=True)
    p.stage("situ", m, waits_on=("front",))
    p.stage(
        "sdown", ((m + gs.bm - 1) // gs.bm) * (H // gs.bn) * gs.ks, waits_on=("situ",)
    )
    if capture:
        p.region("cap", m * H * 2)
        p.region("capf", TP * m * 8)
        p.stage("capture", m, waits_on=("seam",), all_ranks=True)
    if timeline:
        p.region("tl", int(timeline) * BLOCKS * TL_POINTS * 8, peer=False)
    if gram_cache:  # OPT_GRAM_CACHE: a row's Gram entries among its bank snapshots (f32), kept through the step
        p.region("gcache", m * gc_pairs(GC_NBK) * 4, peer=False)
    if tail_groups:  # OPT_TAIL_GROUPS (mf.route_group): the experts' pair counts, their zeroing, a row's top-k
        p.region("ecnt", mf.E * (8 if m <= mf.SORT_MAX_ROWS else 4), peer=False)
        p.region("emark", 8, peer=False)
        p.region("rmark", m * 8, peer=False)
    if split > 1:  # OPT_HEAD_SPLIT*: the outputs of a head's parts past the first, for its norm
        p.region("kdo", m * k1.NH * k1.HD * 8, peer=False)
    return p.check(), pp, po


def in_proj_tiled(m, L, inp, ip_fmt, opt):
    """Whether a build of m rows (L a request) with in_proj config ``inp`` reads ``w_ip`` from Kimi-K3's tiled copy
    (OPT_IP_REG). Not with more KDA heads than CTAs: OPT_HEADS_EARLY's half tiles serve those buckets."""
    return bool(
        opt & OPT_IP_REG
        and ip_fmt == wfmt.BF16
        and m <= min(ip_reg.USE_ROWS, inp.bm)
        and inp.bn == 128
        and (m // L) * k1.NH <= BLOCKS
    )


def head_split(m, L, opt):
    """CTAs a KDA head takes under option word ``opt``."""
    for s, bit in ((4, OPT_HEAD_SPLIT4), (2, OPT_HEAD_SPLIT2)):
        if opt & bit and (m // L) * k1.NH * s <= BLOCKS:
            return s
    return 1


def tail_groups(m, cfg, nf, sort, opt):
    """The build's tail (``mf.tail_mode``): 0 as ever, 1 on group CTAs (the bucket's group bit applies), 3 with
    OPT_ROUTER_TILES' router tiles too; its plan is laid out for it."""
    gf, gs = cfg.front, cfg.sdown
    n_s = ((m + gs.bm - 1) // gs.bm) * (H // gs.bn)
    sort = ("sgl" if sort is True else sort) or None
    return mf.tail_mode(opt, m, sort, gf, nf, n_s)


@flyc.jit
def _heads_wait(c, m0, bm, m, L, h0, nh):
    """Wait for the KDA (request, head) marks of rows m0 .. m0 + bm, heads h0 .. h0 + nh."""
    r0 = m0 // L
    nr = (fx.min(m0 + bm, m) - 1) // L - r0 + 1
    for i in range(c["tid"], nr * nh, THREADS):
        c["poll"]([(c["kdone"], (r0 + i // nh) * k1.NH + h0 + i % nh, 1)], wave_agrees=Agrees.OWN_ADDRESS)
    gpu.barrier()


_BUILDS: dict = {}
EARLY_CNT = (
    16  # counters(): words past the sort's two, for OPT_HEADS_EARLY's half tiles
)
ROUTER_CNT = (
    4  # counters(): front tiles an OPT_ROUTER_TILES build may add (mf.front_tiles)
)
CNT_STRIDE = 32  # int32s between tile counters: one 128 B line each (split-K pieces of many tiles arrive at once)
ROW_OWNER = 7 << 42


def enabled(rows, length, opt, ring, state_bf16):
    return length == 6 and (rows in range(12, 73, 6) or rows == 96) and ring and not state_bf16 and opt == 33243365654399


def _prime_quarter(storage, tid, weight, task):
    column = (task // 4) * 128
    start = (task % 4) * (KO // 4)
    load = flow.issue(tid, rsrc(weight), KO, start, column, 2, CM_NT, H)
    gpu.barrier()
    for step in range_constexpr(6):
        load(storage + (flow.PAGES - 12 + step * 2) * flow.BLOCK, step)
    rocdl.sched_barrier(0)
    gpu.barrier()


def _warm(table, entry, tid, groups):
    weights = rsrc(load_ptr64(table, entry))
    for group in range(groups):
        loaded = [buffer_ops.buffer_load(weights, (tid + (group * 7 + part) * THREADS) * 4) for part in range(7)]
        llvm.inline_asm(None, loaded, "", "v,v,v,v,v,v,v", has_side_effects=True)


@flyc.jit
def _release(context, counter, tile, split):
    rocdl.s_waitcnt(vmcnt=0)
    gpu.barrier()
    if context["tid"] == 0:
        context["put"](sreg(counter, 8, "tickets"), tile * (CNT_STRIDE // 2) + split, fx.Int32(1))
    gpu.barrier()


@flyc.jit
def _join(context, counter, tile, split, count):
    _release(context, counter, tile, split)
    lane = context["tid"] - 64
    if (lane >= 0) & (lane < count):
        context["poll"]([(sreg(counter, 8, "tickets"), tile * (CNT_STRIDE // 2) + lane, 1)], wave_agrees=Agrees.OWN_ADDRESS)
    gpu.barrier()


def kda_layer(
    m,
    cfg,
    L,
    nf,
    nvb_a=0,
    nvb_m=0,
    write_a=False,
    write_m=False,
    nbk=8,
    launches=1,
    eps=1e-5,
    eps_n=1e-5,
    kpt=16,
    capture=False,
    t1=True,
    restart=False,
    half_bytes=0,
    timeline=False,
    front_rows=None,
    up_norm=False,
    sort=False,
    ip_fmt=wfmt.BF16,
    ip_split=False,
    o_fmt=wfmt.BF16,
    state_bf16=False,
    ring=True,
    opt=0,
    gram_cached=None,
    read_ahead=False,
):
    """Build the layer launch; returns (launch, plan). Arguments: the pre half's
    (lat_p, sh_p, w_up (``pre.fold_up``), prefix, cw_a, w_in, w_ip, ip_buf (in_proj
    merge, bf16 [m, 6288] zeroed once), acc_u (bf16 [m, 896] zeroed once)), mid
    (the prefix after the MoE tail, [m, 896]), kda_tab (``pre.kda_table``; its
    core_out is the o_proj input ``core``), the post half's (wo, cw_m, w_ln, wf,
    out (MoE front output), acc_o (o_proj merge, zeroed once)), prefix_out (after
    the attention add; prefix and prefix_out are this rank's columns of full-width
    rows: row stride H, the pointer at the rank's first column; ``pfx_bytes``: bytes
    readable from prefix, later rows read 0: SGLang's prefix holds the step's rows,
    not the bucket's), bank, the T6 tail's (bias f32 [896] (e_score_correction_bias),
    lat_out bf16 [m, 3584] + topk_ids int32 / topk_w f32 [m, 16] (the routed
    experts' input), w_sd [H, 768] (shared down rows of this rank), sh_out bf16
    [m, H] (the shared partial the next layer's MoE tail reads)), cnt (every tile
    counter, zeroed once), scratch, peers, rank, epoch, slot. linbf merges, the
    front in f32 (router logits). ``capture``: DSpark's capture of the previous
    layer -> cap_out [m, H] with row stride cap_ld (True / "attn_res": attention
    seam's pre-norm mixture, gathered; "prefix": raw post-layer prefix ``mid``,
    gathered; False: cap_out is unused). ``t1=False`` (check builds): no MoE tail;
    ``mid`` is an input (the prefix after the previous layer, written by the caller).
    ``restart``: a block-write layer -- its prefix restarts at the attention output
    (SGLang passes no prefix_sum there). ``logits_out`` f32 [m, 896]: the gathered
    router logits, for SGLang's own top-k and experts. ``half_bytes``: lay the peer
    buffer out with at least this half size (every variant sharing one buffer must
    agree on its halves and on where the guard's flags are). ``timeline``: per-CTA clock marks (MARKS) -> the
    scratch region ``tl``, int64 [BLOCKS, TL_POINTS]. ``front_rows`` (router, latent down, shared gate_up): the
    rows of ``wf`` this rank's front rows start at, when ``wf`` is SGLang's merged front weight (no copy); None:
    ``wf`` holds this rank's [router | latent down | shared gate_up] rows contiguously. ``up_norm``: ``w_up`` is
    SGLang's up projection rows as is and ``bias`` continues with the latent norm weight (f32 [LAT]), which the
    MoE tail scales the gathered latent by (else ``w_up`` is ``pre.fold_up``'s copy). ``opt``: OPT_* bits.
    ``gram_cached`` (OPT_GRAM_CACHE builds; else ignored): (a, m), the leading bank snapshots whose Gram
    entries the scratch region ``gcache`` holds for this step when the attention seam / the MLP seam runs
    (an earlier seam on this scratch stored them: ``attnres.attnres_row``). An ``in_proj_tiled``
    build reads ``w_ip`` in Kimi-K3's tiled layout (``wfmt.tile_bf16``)."""
    # sort: False / None (off), True or "sgl" (SGLang's BM32 small sort + mxfp8 quant), "aux16" (aiter's BM16 aux sort)
    sort = ("sgl" if sort is True else sort) or None
    assert sort is None or sort in mf.SORT_KINDS, sort
    capture = "attn_res" if capture is True else (capture or False)
    assert capture in (False, "attn_res", "prefix"), capture
    gram_cached = tuple(gram_cached or (0, 0)) if opt & OPT_GRAM_CACHE else None
    if opt & flow.ENABLE:
        if L != 6 or m not in range(12, 97, 6) or ip_fmt != wfmt.BF16 or o_fmt != wfmt.BF16 or opt & OPT_IP_REG:
            opt &= ~flow.ENABLE
        elif front_rows is not None:
            front_rows = flow.front_layout(front_rows)
    assert opt & flow.ENABLE and (read_ahead or enabled(m, L, opt, ring, state_bf16))
    assert not read_ahead or (m in (66, 96) and L == 6 and gram_cached is not None)
    keyed = key_tuple(
        {
            **locals(),
            "front_rows": str(front_rows),
            "gram_cached": str(gram_cached),
        },
        SOURCES,
    )
    key = (
        m,
        cfg.key(),
        L,
        nf,
        nvb_a,
        nvb_m,
        write_a,
        write_m,
        nbk,
        launches,
        eps,
        eps_n,
        kpt,
        capture,
        t1,
        restart,
        half_bytes,
        timeline,
        front_rows,
        up_norm,
        sort,
        ip_fmt,
        ip_split,
        o_fmt,
        state_bf16,
        ring,
        opt,
        gram_cached,
        read_ahead,
    )
    if key in _BUILDS:
        return _BUILDS[key]
    gu, gi, go, gf, gs = cfg.up, cfg.inp, cfg.oproj, cfg.front, cfg.sdown
    flowing = bool(opt & flow.ENABLE)
    receiver = read_splits = bool(opt & ROW_OWNER)
    header = False
    assert receiver and t1 and capture=="prefix"
    mma_tile = flow.matrix if flowing else staged_tile

    def prefetch(storage, *args):
        if flowing:
            if args[2] == KO and go.ks == 4:
                rocdl.sched_barrier(0)
                gpu.barrier()
                return 6, [], None, 10
            return flow.begin(storage, *args, window=8 if m == 90 or (header and m > 64) else 10)
        return w_preload(*args)
    assert (
        nf == mf.NF
        and gf.ks > 1
        and gs.ks == 1
        and m % L == 0
        and (not write_a or nvb_m <= nvb_a + 1)
        and (not write_m or nvb_m < nbk)
    )
    # sort: the routed experts' sort (+ "sgl": mxfp8 quant) + output zeroing made here (mf.sort_rows), up to
    # mf.sort_max_rows(sort) rows ("sgl": 64, a 64-bit token mask an expert); sort_buf holds mf.sort_layout(m, sort), the MoE output sits right before
    # sh_out (wide's flat ping)
    assert not sort or m <= mf.sort_max_rows(sort), (sort, m)
    # the up and in_proj finishes read and zero linbf tiles
    assert gu.ks > 1 and gi.ks > 1
    assert not ip_split or (ip_fmt != wfmt.BF16 and k1.FA_0 % gi.bn == 0)
    if gram_cached is not None:
        assert nbk == GC_NBK and 0 <= gram_cached[0] <= nvb_a, (nbk, gram_cached)
        assert 0 <= gram_cached[1] <= nvb_m, (gram_cached, nvb_m)
    # opt: the front's column tiles (mf.front_tiles): with OPT_ROUTER_TILES (tail mode 3) the router columns on
    # their own narrow tiles, the first of the front's tasks
    tmode = tail_groups(m, cfg, nf, sort, opt)
    split = head_split(m, L, opt) if ring and not state_bf16 else 1
    router = tmode == 3
    rbn, rwm, rwn = mf.ROUTER_TILE[gf.bm] if router else (0, 0, 0)
    ft = mf.front_tiles(gf.bn, rbn if router else None)
    pl, pp, po = plan(
        m,
        cfg,
        L,
        nvb_a,
        nvb_m,
        nf,
        capture,
        launches if timeline == "slots" else bool(timeline),
        gram_cached is not None,
        tmode,
        split,
        layout_nbk=nbk if opt & OPT_KDA_FIXED_PEER else None,
    )
    offs, half = pl.peer_offsets
    assert half_bytes == 0 or half <= half_bytes, (half, half_bytes)
    half = max(half, half_bytes)
    soffs, _ = pl.scratch_offsets
    pre_offs = {r.name: offs[r.name] for r in pp.regions if r.peer}
    if capture:
        pre_offs.update(cap=offs["cap"], capf=offs["capf"])
    post_offs = {r.name: offs["o_" + r.name] for r in po.regions if r.peer}
    fo = 2 * half
    state_len = L + k1.CONV_W - 1
    nin = 3808
    assert gi.ks==4 and gi.bn==128 and gi.bm>=m
    # pre half
    rb_u, ct_u = gu.bm // gu.ks, SL // gu.bn
    ktu, kti = LAT // gu.ks, H // gi.ks
    nown_u, nown_i = max(ktu // LSL, 1), max(kti // SL, 1)
    tnu, tmu = SL // gu.bn, (m + gu.bm - 1) // gu.bm
    tni, tmi = (nin + gi.bn - 1) // gi.bn, (m + gi.bm - 1) // gi.bm
    n_u, n_i = tmu * tnu * gu.ks, tmi * tni * gi.ks
    # post half
    rb_o, ct_o = go.bm // go.ks, SL // go.bn
    kto, ktf = KO // go.ks, H // gf.ks
    assert kto % k1.HD == 0
    nown_f = max(ktf // SL, 1)
    tno, tmo = H // go.bn, (m + go.bm - 1) // go.bm
    tnf, tmf = ft["tnf"], (m + gf.bm - 1) // gf.bm
    n_o, n_f = tmo * tno * go.ks, tmf * tnf * gf.ks
    cnt_i = tmu * tnu
    cnt_o = cnt_i + tmi * tni
    cnt_f = cnt_o + tmo * tno
    rbf = gf.bm // gf.ks
    nbf = (m + rbf - 1) // rbf
    cnt_end = cnt_f + tmf * tnf
    w_rt, w_lc = (
        cnt_end * CNT_STRIDE,
        (cnt_end + 1) * CNT_STRIDE,
    )  # sort: rows routed / sort launches
    lay_s = mf.sort_layout(m, sort) if sort else None
    sort_q = sort == "sgl"  # the launch also quantizes (place_codes helpers)
    tns, tms = H // gs.bn, (m + gs.bm - 1) // gs.bm
    n_s = tms * tns
    sort_post_situ = bool(
        sort == "aux16" and (m > mf.SORT_MAX_ROWS or BLOCKS - m - 1 < max(m, n_s))
    )
    sort_cta = (BLOCKS - 1) if sort_post_situ else (BLOCKS - m - 1)
    help0 = sort_cta - mf.SORT_HELPERS  # place_codes CTAs: help0 .. sort_cta - 1
    # opt: the first CTA of the shared down tasks (0: as without the bit). The route rows hold CTAs 0 .. m - 1 until
    # their top-k is out, the sort CTA and its helpers sit below the situ rows' CTAs: the tasks go in between
    sd_end = (help0 if sort_q else sort_cta) if sort else BLOCKS - m
    sd_base = (
        m
        if opt & OPT_SDOWN_PLACE
        and m <= OPT_SMALL_ROWS
        and not sort_post_situ
        and m + n_s <= sd_end
        else 0
    )
    topk_bit = OPT_TOPK_SLIM if m <= OPT_SMALL_ROWS else OPT_TOPK_SLIM_WIDE
    topk_slim = bool(opt & topk_bit)
    # opt: the route rows and the sort on group CTAs 0 .. n_g - 1 (mf.route_group; idle since their seam rows: the
    # front's tasks sit on the last n_f CTAs), the shared down tasks on the CTAs after them
    n_g = mf.route_groups(m)
    tail_grp = bool(tmode)
    assert router or tail_grp == mf.groups_apply(
        opt & mf.groups_bit(m), m, sort, n_f, n_s, bool(opt & OPT_TAIL_WRAP)
    )
    sd_place = bool(sd_base)
    if tail_grp:
        sd_base, sd_place, topk_slim = n_g, False, False
    # opt: the head tasks sit on CTAs 0 .. n_k - 1, in_proj's on the last n_i; where they overlap a head starts
    # behind its CTA's in_proj task and only then issues its f_b rows and state (96 KB a head). With the bit
    # the heads sit on CTAs past the up tasks' and the seam rows' (idle from the launch's pushes to their
    # in_proj task) and issue those loads before that task (ring builds with an f32 state: read only)
    n_k = (m // L) * k1.NH
    # its weights take the registers: no head's loads are held across in_proj then
    ip_regs = in_proj_tiled(m, L, gi, ip_fmt, opt)
    # 16 rows take one round of register loads already
    x_direct = ip_regs and bool(opt & OPT_X_DIRECT) and 16 < m <= 24
    kda_base = max(m, n_u, BLOCKS - n_i)
    kda_ahead = bool(
        opt & OPT_KDA_AHEAD
        and m <= OPT_SMALL_ROWS
        and ring
        and not state_bf16
        and not ip_regs
        and split == 1
        and (header or n_k + n_i > BLOCKS)
        and kda_base + n_k <= BLOCKS
    )
    kda_base = kda_base if kda_ahead else 0
    direct = bool(
        opt & OPT_KDA_PEER_GATE
        and L == 6
        and 64 < m <= 108
        and go.ks == 1
        and go.bm * go.bn % (THREADS * 8) == 0
        and o_fmt == wfmt.BF16
        and n_k <= BLOCKS
        and ring
        and not state_bf16
        and not ip_regs
        and split == 1
    )
    if direct:
        kda_ahead = True
        kda_base = 0
    if header:
        assert kda_ahead and split == 1 and ring and not state_bf16
        kda_base = BLOCKS - n_k
    # opt: more head tasks than CTAs (n_k > BLOCKS) put a second head behind the first on CTAs 0 .. n_k - BLOCKS - 1,
    # and o_proj waits for it, while in_proj leaves BLOCKS - n_i CTAs idle. With the bit those CTAs take in_proj
    # tasks too: the column tiles that heads 0 .. n_e - 1 read (q, k, v, g2 of each; f_a and beta, which every head
    # reads) go as two half-row tiles each (same K pieces, same sums an element), so they finish about half an
    # in_proj task early, and the n_e heads a request that read only those run on those tasks' CTAs before the
    # other tiles are in. Every CTA then runs at most one of the remaining heads once in_proj is done.
    n_req = m // L
    ip_ct = k1.PROJ // gi.bn  # column tiles a projection part (q, k, v, g2)
    n_e = ((BLOCKS - n_i) // gi.ks - 2) // 4 if n_i < BLOCKS else 0
    heads_early = bool(
        opt & OPT_HEADS_EARLY
        and n_k > BLOCKS
        and ring
        and ip_fmt == wfmt.BF16
        and not ip_split
        and tmi == 1
        and gi.bm % 32 == 0
        and m > gi.bm // 2
        and k1.PROJ % gi.bn == 0
        and k1.FA_0 == 4 * k1.PROJ
        and tni == 4 * ip_ct + 2
        and 1 <= n_e < k1.NH
        and n_e * n_req <= (2 + 4 * n_e) * 2 * gi.ks
        and (k1.NH - n_e) * n_req <= BLOCKS
    )
    n_e = n_e if heads_early else 0
    # opt: a head part's own reads ahead of its wait for in_proj; beside the tiled in_proj task, whose x leaves the LDS
    head_ahead = bool(opt & OPT_HEAD_AHEAD) and ip_regs and split > 1
    assert not (heads_early and ip_regs), (m, L)  # one of them reads the tiled copy
    ne_tiles = 2 + 4 * n_e  # early column tiles: f_a, beta, then (head, part)
    ne_tasks = ne_tiles * 2 * gi.ks
    nn_ct = ip_ct - n_e  # the other column tiles a part
    w_ec = (
        cnt_end + 2
    ) * CNT_STRIDE  # early tiles' second-half counters (counters(): EARLY_CNT words)
    assert ne_tiles <= EARLY_CNT
    # opt: no MFMA for a tile's 16-row units wholly past row m (mma_tile's pad_skip), a stage whose tiles hold one
    ps_u, ps_i, ps_o, ps_f, ps_s = (
        bool(opt & OPT_PAD_SKIP) and pad_units(m, g.bm) for g in (gu, gi, go, gf, gs)
    )
    opt_tag = (
        (OPT_SDOWN_PLACE if sd_place else 0)
        | (topk_bit if topk_slim else 0)
        | (OPT_KDA_AHEAD if kda_ahead else 0)
        | (opt & OPT_KDA_FIXED_PEER if (nvb_a, nvb_m) != (nbk, nbk) else 0)
        | (OPT_HEADS_EARLY if heads_early else 0)
        | (OPT_GRAM_CACHE if gram_cached is not None else 0)
        | (mf.groups_bit(m) if tail_grp else 0)
        | (OPT_TAIL_WRAP if tail_grp and m > mf.GROUP_MAX_ROWS else 0)
        | (OPT_PAD_SKIP if ps_u or ps_i or ps_o or ps_f or ps_s else 0)
        | (OPT_ROUTER_TILES if router else 0)
        | (OPT_IP_REG if ip_regs else 0)
        | (opt & (OPT_POLL_FENCE | OPT_POLL_APART | OPT_NORM_AHEAD))
        | (OPT_X_DIRECT if x_direct else 0)
        | {1: 0, 2: OPT_HEAD_SPLIT2, 4: OPT_HEAD_SPLIT4}[split]
        | (OPT_HEAD_AHEAD if head_ahead else 0)
    )
    wrow_f = None
    if front_rows is not None:
        n_r, n_l = mf.E_R, mf.L_R
        o_r, o_l, o_s = front_rows

        def wrow_f(row):
            if flowing:
                rank = ka("rank").rank
                return row + (row < n_r).select(
                    rank * n_r + o_r,
                    (row < n_r + n_l).select(
                        rank * n_l + o_l - n_r, fx.Int32(o_s - n_r - n_l)
                    ),
                )
            return row + (row < n_r).select(
                fx.Int32(o_r),
                (row < n_r + n_l).select(
                    fx.Int32(o_l - n_r), fx.Int32(o_s - n_r - n_l)
                ),
            )

    # sort builds: small-m CTAs clear of route/sdown/situ; large-m aux16 runs after situ on BLOCKS-1
    assert (
        not sort or sort_post_situ or BLOCKS - m - 1 - mf.SORT_HELPERS >= max(m, n_s)
    ), (m, n_s)
    gems = (gu, gi, go, gf, gs)
    bmx, bnx = max(g.bm for g in gems), max(g.bn for g in gems)
    cwords = max(g.bm * (g.bn + 4) for g in gems)
    kwl = kdaw.ahead_floats(L, split) if head_ahead else kdaw.lds_floats(L)
    if direct or header:
        kwl += L * k1.HD
    if flowing:
        assert n_u <= BLOCKS and n_i <= BLOCKS and n_o <= BLOCKS
        assert gi.bn == 128 and gi.ks == 4 and tmi == 1 and gu.bn == 64
        if go.ks == 4:
            assert go.bn == 128 and tmo == 1 and kto == 6 * flow.PAGE
            assert kwl <= (flow.PAGES - 12) * flow.BLOCK
        else:
            assert go.bn == 64 and kwl <= flow.output_base(m)
    if receiver:
        assert max(gu.ks, gi.ks, go.ks, gf.ks) < CNT_STRIDE // 2
        assert n_u <= THREADS and tmu == 1 and SL == 896 and H == 8 * SL
    rxw, rww = ip_reg.lds_words(m, gi.bm, kti, x_direct) if ip_regs else (1, 1)

    @fx.struct
    class AbLds:
        xs: fx.Array[fx.Int32, flow.CAPACITY if flowing else 2 * bmx * RW, 16]
        ws: fx.Array[fx.Int32, 4 if flowing else 2 * bnx * RW, 16]

    @fx.struct
    class CLds:
        c: fx.Array[fx.Float32, cwords, 16]

    @fx.struct
    class KdwLds:
        v: fx.Array[fx.Float32, kwl, 16]

    @fx.struct
    class SortLds:
        masks: fx.Array[fx.Int32, 2 * mf.E, 16]
        bb: fx.Array[fx.Int32, mf.E, 16]
        sa: fx.Array[fx.Int32, WAVES, 16]
        sb: fx.Array[fx.Int32, WAVES, 16]

    @fx.struct
    class GrpLds:
        hd: fx.Array[fx.Int32, mf.GROUP_ROWS * 64 * mf.HEAD_SLOTS * 2, 16]
        sg: fx.Array[fx.Int32, mf.GROUP_ROWS * mf.E, 16]
        bb: fx.Array[fx.Int32, mf.E, 16]
        sa: fx.Array[fx.Int32, WAVES, 16]

    @fx.struct
    class RegLds:
        x: fx.Array[fx.Int32, rxw, 16]
        w: fx.Array[fx.Int32, rww, 16]

    if ip_regs:

        @fx.union
        class Smem:
            ab: AbLds
            c: CLds
            kw: KdwLds
            srt: SortLds
            grp: GrpLds
            reg: RegLds

    elif tail_grp:

        @fx.union
        class Smem:
            ab: AbLds
            c: CLds
            kw: KdwLds
            srt: SortLds
            grp: GrpLds

    else:

        @fx.union
        class Smem:
            ab: AbLds
            c: CLds
            kw: KdwLds
            srt: SortLds

    if head_ahead:

        @fx.struct
        class Small:
            slot: fx.Array[fx.Int32, 4, 16]
            rms: fx.Array[fx.Float32, gu.bm, 16]
            red: fx.Array[fx.Float32, max(red_words(nvb_a), red_words(nvb_m)), 16]
            head: fx.Array[fx.Int32, kdaw.META_WORDS, 16]

    else:

        @fx.struct
        class Small:
            slot: fx.Array[fx.Int32, 4, 16]
            rms: fx.Array[fx.Float32, gu.bm, 16]
            red: fx.Array[fx.Float32, max(red_words(nvb_a), red_words(nvb_m)), 16]

    @fx.struct
    class Tls:
        v: fx.Array[fx.Int64, TL_POINTS, 16]

    cap_tag = {False: "0", "attn_res": "1", "prefix": "p"}[capture]
    name = "sluice_" + (
        f"k31_kda_layer_m{m}_{'_'.join('x'.join(map(str, g)) for g in cfg.key())}_L{L}_n{nf}_a{nvb_a}{int(write_a)}"
        f"_m{nvb_m}{int(write_m)}of{nbk}_l{launches}_p{kpt}_c{cap_tag}_t{int(t1)}_r{int(restart)}"
        + (("_tls" if timeline == "slots" else "_tl") if timeline else "")
        + ("_fr" + "x".join(map(str, front_rows)) if front_rows else "")
        + ("_un" if up_norm else "")
        + ({"sgl": "_srt", "aux16": "_srt16"}.get(sort, ""))
        + (f"_iw{ip_fmt}" if ip_fmt != wfmt.BF16 else "")
        + ("_is" if ip_split else "")
        + (f"_ow{o_fmt}" if o_fmt != wfmt.BF16 else "")
        + ("_sb" if state_bf16 else "")
        + ("_nr" if not ring else "")
        + (f"_o{opt_tag}" if opt_tag else "")
        + ("_peer_gate" if direct else "")
        + ("_wavehdr_rowsink_rawip" if receiver else "")
        + ("_gc%d%d" % gram_cached if gram_cached is not None else "")
        + ("_flow" if flowing else "") + "_cs_pH_rp"
        + ("_ahead" if read_ahead else "")
    )

    def front_zone(env, sk, tile, n0, bn_, wm_, wn_, nlim):
        """A front task of an OPT_ROUTER_TILES build (one row tile): K slice ``sk`` of column tile ``tile``, whose
        columns n0 .. n0 + bn_ end at ``nlim`` (a router tile: mf.L0)."""
        tid = env["tid"]
        m0 = fx.Int32(0)
        a6 = ka("wf", "cnt", "scratch")
        wpre = prefetch(
            env["xs"],
            tid, a6.wf, H, nlim, n0, sk * ktf, ktf, gf.bm, bn_, DEPTH, wrow_f
        )
        post._front_wait(
            env["co"], m0, gf.bm, m, (sk * ktf) // SL, nown_f, False, None, False
        )
        mf._fine(env["cf"], "fr x")
        fbuf = env["sp"](a6, "fbuf")
        mma_tile(
            tid,
            env["xm"],
            H,
            m,
            m0,
            a6.wf,
            H,
            nlim,
            n0,
            sk * ktf,
            ktf,
            gf.bm,
            bn_,
            wm_,
            wn_,
            env["xs"],
            env["ws"],
            None,
            DEPTH,
            atomic_lin(fbuf, nf, n0, m, nlim, False),
            env["cl"],
            wrow=wrow_f,
            wpre=wpre,
            pad_skip=ps_f,
        )
        mf._fine(env["cf"], "fr mma")
        if receiver:
            _join(env["cf"], a6.cnt + fx.Int64(4 * CNT_STRIDE * cnt_f), tile, sk, gf.ks)
        else:
            _arrive_all(tid, a6.cnt + fx.Int64(4 * CNT_STRIDE * cnt_f), tile, gf.ks, env["slot"], CNT_STRIDE)
        mf._fine(env["cf"], "fr arr")
        mf.finish_front(
            env["cf"],
            fbuf,
            env["sp"](a6, "sgu"),
            m,
            sk * rbf,
            rbf,
            n0,
            bn_,
            sk,
            tile,
            nbf,
            env["sr"](a6, "smark"),
            tnf,
            ft["ntg"],
            nlim,
        )

    def layer_body(
        lat_p: Int64,
        sh_p: Int64,
        w_up: Int64,
        prefix: Int64,
        mid: Int64,
        prefix_out: Int64,
        bank: Int64,
        cw_a: Int64,
        w_in: Int64,
        w_ip: Int64,
        ip_buf: Int64,
        acc_u: Int64,
        kda_tab: Int64,
        core: Int64,
        wo: Int64,
        cw_m: Int64,
        w_ln: Int64,
        wf: Int64,
        acc_o: Int64,
        bias: Int64,
        lat_out: Int64,
        topk_ids: Int64,
        topk_w: Int64,
        w_sd: Int64,
        sh_out: Int64,
        cap_out: Int64,
        cap_ld: Int32,
        logits_out: Int64,
        cnt: Int64,
        scratch: Int64,
        peers: Int64,
        rank: Int32,
        epoch: Int64,
        slot_i: Int32,
        pfx_bytes: Int64,
        sort_buf: Int64,
    ):
        own = load_ptr64(peers, rank)
        with guard.scope(
            guard.Guard(
                epoch, own=own, peers=peers, rank=rank, npes=TP, flags_offset=fo
            )
        ):
            tid, bid = fx.thread_idx.x, fx.block_idx.x
            alloc = fx.SharedAllocator()
            st = alloc.allocate(Smem)
            small = alloc.allocate(Small).peek()
            slot, rmsl, red = small.slot.ptr, small.rms.ptr, small.red.ptr
            tls = alloc.allocate(Tls).peek().v.ptr if timeline else None
            stamp_begin(timeline, tls, tid, TL_POINTS)
            lds, cl = st.ab.peek(), st.c.peek().c.ptr
            ca = coll.region_context(
                peers, rank, epoch, slot_i, pre_offs, half, tid, bid, launches
            )
            co = coll.region_context(
                peers, rank, epoch, slot_i, post_offs, half, tid, bid, launches
            )
            tail_offs = {k: offs[k] for k in ("rgat", "lgat", "fgf")}
            cf = coll.region_context(
                peers, rank, epoch, slot_i, tail_offs, half, tid, bid, launches
            )
            if const_expr(bool(timeline)):
                cf["tl_fine"] = ca["tl_fine"] = co["tl_fine"] = tls + TL_FINE
                ca["tl_seam"], co["tl_seam"] = "as", "ms"

            ca["fence"] = co["fence"] = cf["fence"] = bool(opt & OPT_POLL_FENCE)
            ca["apart"] = co["apart"] = cf["apart"] = bool(opt & OPT_POLL_APART)
            ca["w_ahead"] = co["w_ahead"] = bool(opt & OPT_NORM_AHEAD)

            def sr(a, region):
                return sreg(a.scratch, soffs[region], region)

            def sp(a, region):
                return a.scratch + fx.Int64(soffs[region])

            # Each stage loads the arguments and scratch regions it uses (ka) instead of keeping all of them
            # live from the kernel entry: the launch is at the SGPR limit.
            # ---- T1: MoE tail
            a = ka(
                "lat_p",
                "sh_p",
                "w_up",
                "acc_u",
                "cnt",
                "prefix",
                "mid",
                "scratch",
                "pfx_bytes",
                *(("bias",) if up_norm else ()),
            )
            shs, pd_a = sp(a, "shs"), sr(a, "pdone")
            if const_expr(t1):
                pre._push_all(ca, bid, m, a.lat_p, a.sh_p)
                if const_expr(flowing):
                    if bid < n_u:
                        flow.prime(lds.xs.ptr, tid, a.w_up, LAT, SL, bid, gu.ks, gu.bm)
            for row in range(bid, m if t1 else 0, BLOCKS):
                pre._lred(
                    ca, row, m, shs, a.bias + fx.Int64(mf.E * 4) if up_norm else None
                )
            stamp(timeline, tls, tid, 1)
            lagx = ca["lag_own"].value
            for task in range(bid, n_u if t1 else 0, BLOCKS):
                sk = task % gu.ks
                tile = task // gu.ks
                m0 = (tile // tnu) * gu.bm
                n0 = (tile % tnu) * gu.bn
                wpre = prefetch(
                    lds.xs.ptr,
                    tid, a.w_up, LAT, SL, n0, sk * ktu, ktu, gu.bm, gu.bn, DEPTH
                )
                pre._rows_wait(ca, "lagf_own", m0, gu.bm, m, (sk * ktu) // LSL, nown_u)
                pre._row_rms(ca, m0, gu.bm, m, eps_n, rmsl)
                mf._fine(cf, "up x")
                e_, add = atomic_lin(a.acc_u, SL, n0, m, SL, True)

                def scaled(row, col, vals, add=add, m0=m0):
                    s = fx.ptr_load(rmsl + fx.min(row - m0, gu.bm - 1))
                    add(row, col, [v * s for v in vals])

                mma_tile(
                    tid,
                    lagx,
                    LAT,
                    m,
                    m0,
                    a.w_up,
                    LAT,
                    SL,
                    n0,
                    sk * ktu,
                    ktu,
                    gu.bm,
                    gu.bn,
                    gu.wm,
                    gu.wn,
                    lds.xs.ptr,
                    lds.ws.ptr,
                    None,
                    DEPTH,
                    (e_, scaled),
                    cl,
                    wpre=wpre,
                    pad_skip=ps_u,
                )
                mf._fine(cf, "up mma")
                if const_expr(receiver):
                    _release(ca, a.cnt, tile, sk)
                else:
                    _arrive_all(tid, a.cnt, tile, gu.ks, slot, CNT_STRIDE)
                    mf._fine(cf, "up arr")
                    r0 = m0 + sk * rb_u
                    pre._finish(
                        ca, a.acc_u, shs, a.prefix, a.mid, m, r0, rb_u, n0,
                        gu.bn, gu.ks, pd_a, (r0 // rb_u) * ct_u + n0 // gu.bn,
                        H, a.pfx_bytes,
                    )
            stamp(timeline, tls, tid, 2)
            if const_expr(read_ahead):
                if bid >= 112:
                    _warm(ka("topk_ids").topk_ids + Int64(m * 64), bid, tid, 8)
            if const_expr(flowing):
                if bid >= BLOCKS - n_i:
                    flow.prime_ip(lds.xs.ptr, tid, ka("w_ip").w_ip, H, nin, bid - (BLOCKS - n_i), m)
            # ---- T2: attention seam
            if const_expr(t1 and receiver):
                ca["up_row"] = (a.acc_u, shs, a.prefix, a.pfx_bytes)
            for row in range(bid, m, BLOCKS):
                a2 = ka("mid", "bank", "cw_a", "w_in", "scratch")
                if const_expr(t1 and receiver):
                    if tid < n_u:
                        target = (tid // gu.ks) * (CNT_STRIDE // 2) + tid % gu.ks
                        ca["poll"]([(sreg(a.cnt, 8, "tickets"), target, 1)], wave_agrees=Agrees.OWN_ADDRESS)
                    gpu.barrier()
                owner_seams._seam(
                    ca,
                    row,
                    m,
                    rb_u,
                    ct_u,
                    nvb_a,
                    nbk,
                    a2.mid,
                    a2.bank,
                    a2.cw_a,
                    a2.w_in,
                    eps,
                    sr(a2, "pdone"),
                    red,
                    write_a,
                    capture,
                    t1 and not receiver,
                    gcache=sp(a2, "gcache")
                    if const_expr(gram_cached is not None)
                    else None,
                    nc=gram_cached[0] if const_expr(gram_cached is not None) else 0,
                )
            stamp(timeline, tls, tid, 3)

            if bid<m:
                copies = ka("lat_out","cap_out")
                gather(ca,tid,bid,m,copies.lat_out,copies.cap_out)
            if bid>=BLOCKS-n_i:
                job = bid-(BLOCKS-n_i)
                part = job%4
                section = job//4
                column = section*128
                inputs = ka("w_ip","ip_buf","cnt","core")
                early = prefetch(lds.xs.ptr,tid,inputs.w_ip,H,nin,column,part*kti,kti,gi.bm,128,DEPTH)
                pre._rows_wait(ca,"agf_own",fx.Int32(0),gi.bm,m,part*nown_i,nown_i)
                mma_tile(tid,ca["ag_own"].value,H,m,fx.Int32(0),inputs.w_ip,H,nin,column,
                         part*kti,kti,gi.bm,128,gi.wm,gi.wn,lds.xs.ptr,lds.ws.ptr,
                         dev_emit(inputs.ip_buf+fx.Int64(part*m*nin*4),nin,column,m,nin,True),
                         DEPTH,None,cl,wpre=early,pad_skip=True)
                _join(ca,inputs.cnt+Int64(4*CNT_STRIDE*cnt_i),section,part,4)
                for offset in range(tid,gi.bm*8,512):
                    target = part*(gi.bm//4)+offset//32
                    feature = column+4*(offset%32)
                    if (target<m) & (feature<nin):
                        at = target*nin+feature
                        partials = [fx.Vector(buffer_ops.buffer_load(rsrc(inputs.ip_buf),at+piece*m*nin,
                                    vec_width=4,dtype=T.f32,cache_modifier=CM_DEV)) for piece in range(4)]
                        total = (partials[0]+partials[1])+(partials[2]+partials[3])
                        buffer_ops.buffer_store(total.to(fx.BFloat16).bitcast(fx.Int32),rsrc(inputs.core),at//2)

    ka = KernArgs(
        [
            (n, 8 if t is Int64 else 4)
            for n, t in layer_body.__annotations__.items()
            if n != "return"
        ]
    )
    layer_kernel = flyc.kernel(name=name, known_block_size=[THREADS, 1, 1])(layer_body)

    @flyc.jit
    def launch(
        lat_p: Int64,
        sh_p: Int64,
        w_up: Int64,
        prefix: Int64,
        mid: Int64,
        prefix_out: Int64,
        bank: Int64,
        cw_a: Int64,
        w_in: Int64,
        w_ip: Int64,
        ip_buf: Int64,
        acc_u: Int64,
        kda_tab: Int64,
        core: Int64,
        wo: Int64,
        cw_m: Int64,
        w_ln: Int64,
        wf: Int64,
        acc_o: Int64,
        bias: Int64,
        lat_out: Int64,
        topk_ids: Int64,
        topk_w: Int64,
        w_sd: Int64,
        sh_out: Int64,
        cap_out: Int64,
        cap_ld: Int32,
        logits_out: Int64,
        cnt: Int64,
        scratch: Int64,
        peers: Int64,
        rank: Int32,
        epoch: Int64,
        slot_i: Int32,
        pfx_bytes: Int64,
        sort_buf: Int64,
        stream: fx.Stream = fx.Stream(None),
    ):  # noqa: B008
        _ = keyed
        layer_kernel(
            lat_p,
            sh_p,
            w_up,
            prefix,
            mid,
            prefix_out,
            bank,
            cw_a,
            w_in,
            w_ip,
            ip_buf,
            acc_u,
            kda_tab,
            core,
            wo,
            cw_m,
            w_ln,
            wf,
            acc_o,
            bias,
            lat_out,
            topk_ids,
            topk_w,
            w_sd,
            sh_out,
            cap_out,
            cap_ld,
            logits_out,
            cnt,
            scratch,
            peers,
            rank,
            epoch,
            slot_i,
            pfx_bytes,
            sort_buf,
        ).launch(grid=(BLOCKS,), block=(THREADS,), stream=stream)

    _BUILDS[key] = (launch, pl)
    return launch, pl


def counters(m, cfg, nf):
    """int32 tile counters a layer build uses (up, in_proj, o_proj tiles)."""
    gu, gi, go, gf = cfg.up, cfg.inp, cfg.oproj, cfg.front
    return (
        (
            ((m + gu.bm - 1) // gu.bm) * (SL // gu.bn)
            + ((m + gi.bm - 1) // gi.bm) * ((k1.NPROJ + gi.bn - 1) // gi.bn)
            + ((m + go.bm - 1) // go.bm) * (H // go.bn)
            + ((m + gf.bm - 1) // gf.bm) * ((nf + gf.bn - 1) // gf.bn)
            + 2  # sort builds: rows routed, sort launches
            + EARLY_CNT  # OPT_HEADS_EARLY builds: the second row half of an early in_proj tile
            + ROUTER_CNT  # OPT_ROUTER_TILES builds: the front's tiles past the uniform ones
        )
        * CNT_STRIDE
    )
