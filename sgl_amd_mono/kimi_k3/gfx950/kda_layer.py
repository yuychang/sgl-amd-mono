# SPDX-License-Identifier: Apache-2.0
"""One Kimi-K3 KDA layer in one launch: K1 (``attention.kda``) and then the layer
launch K2 (``layer``), from the attention-residual seam to the layer's output.

The arithmetic and every reduction order are the two launches': the outputs are
theirs bit for bit. What changes is the boundary. The gated core output goes to
o_proj as tagged pairs (CORE), and o_proj's weights are read while the KDA tasks
still run, by the CTAs that have none:

    CTAs 0 .. 95     K1's seam (0 .. 55) and KDA tasks, a row group of in_proj each;
                     then K2's AttnRes, route and SiTU CTAs (0 .. 55) and shared
                     gate/up (56 .. 95)
    CTAs 96 .. 255   the rest of in_proj, two row groups each; then all of o_proj
                     (448 tasks, three or two a CTA, weights first), then K2's
                     early work as there

From o_proj's all-reduce on, every CTA runs what it runs in K2 at ``K2_OPT``.

Every wave's hand-off stores are issued before a wave of its CTA polls (``order``, barriers the
two launches do not have): a polling wave can keep the others of its CTA from issuing.
"""

from types import SimpleNamespace

import flydsl.compiler as flyc
import flydsl.expr as fx
import msgspec
import torch
from aiter.ops.flydsl.kernels.tensor_shim import _run_compiled
from flydsl.expr import const_expr, gpu, range_constexpr, rocdl
from flydsl.expr.typing import Int32, Int64

from sgl_amd_mono.common import guard
from sgl_amd_mono.common.ops import KernArgs, fresh, ld_i32, sload64, uniform, wait_vmem
from sgl_amd_mono.common.plan import (
    BLOCKS,
    THREADS,
    WAVES,
    kernel_sources,
    key_tuple,
    sel,
)
from sgl_amd_mono.common.sync import Agrees, Mailbox, preg, shift, sreg
from sgl_amd_mono.kimi_k3 import MAX_BLOCKS, MAX_ROWS
from sgl_amd_mono.kimi_k3.gfx950 import layer as k2
from sgl_amd_mono.kimi_k3.gfx950.attention import kda
from sgl_amd_mono.kimi_k3.gfx950.stages import gemv as gemv
from sgl_amd_mono.kimi_k3.gfx950.stages import moe as k2b
from sgl_amd_mono.kimi_k3.gfx950.stages import oproj as k2a
from sgl_amd_mono.kimi_k3.gfx950.stages.dims import (
    COLS,
    HD,
    HIDDEN,
    LDS_PAD,
    NA,
    NH,
    PROJ,
)
from sgl_amd_mono.kimi_k3.gfx950.stages.route8 import stage_route8
from sgl_amd_mono.kimi_k3.gfx950.stamps import mark, stamp, stamp_begin, stamp_flush
from sgl_amd_mono.kimi_k3.gfx950.tag import step_tag

SOURCES = kernel_sources(__name__)

TP = k2b.TP
K2_SLOT = 128  # K2's mailbox slots, past K1's (spec._k2_launch)
KDA_TASKS = NH * kda.NVCH  # 96, one request
O0, O1 = KDA_TASKS, BLOCKS  # o_proj's CTAs: every one without a KDA task
O_N = O1 - O0  # 160
O_ROUNDS = -(-k2a.OTASKS // O_N)  # 3
E_END = k2.E0 + k2b.R_TASKS + k2b.L_TASKS  # 244: past the router / latent CTAs
# the timeline: K2's points, then K1's
TL_POINTS = k2.TL_POINTS + kda.TL_POINTS

assert (O_ROUNDS - 1) * O_N < k2a.OTASKS and k2b.G_TASKS <= k2.E0 - NA <= O_N
assert O0 <= k2.E0 and KDA_TASKS <= kda.MAX_ONE and TL_POINTS <= THREADS

_STREAM = fx.Stream(None)


class KdaLayerBuild(msgspec.Struct, frozen=True):
    k1: kda.KdaPreBuild
    k2: k2.K2Build
    x_direct: bool = False  # the KDA tasks' CTAs take x from memory straight into LDS
    # >= 0: no in_proj on the seam's CTAs, whose weights came only after it (``kda_run.KdaRunBuild.ahead``)
    ahead: int = -1
    twin: bool = False  # timing checks: the same launch with a block that never runs, so another register allocation and layout
    # diagnostic only, never served: two seam types in a bank-writing layer, 1 as the plain store and load left it, 2 with
    # the row stored and loaded device-coherent
    bank_diag: int = 0
    mlp_seam_only: bool = False  # the seam K2's options name before K2 alone; K1's stays the 56 columns, its bits too
    drain: bool = False  # a timeline build that waits for in_proj's weights before x: ``kda.weights_out``


def supported(k1: kda.KdaPreBuild, k2_key: k2.K2Build) -> bool:
    """Whether this launch runs these two builds' work: one request, the ReplaySSM
    ring, a bf16 o_proj and K2's default options, with either routing option."""
    return (
        k1.tokens == k1.qlen == k2_key.tokens
        and k1.ring
        and not (k1.delta or k1.debug or k1.init_committed)
        and k2_key.nblocks == k1.nblocks + int(k1.write_idx >= 0)
        and k2_key.reset == (k1.write_idx >= 0)
        and k2_key.opt & ~(k2.OPT_ROUTE8 | k2.OPT_TABLE_FIRST | k2.OPT_SETTLE | k2.OPT_SEAMS) == k2.K2_OPT
        and k2_key.opt & k2.OPT_SEAMS != k2.OPT_AR_ROWS
        and k2_key.ofmt == k2a.O_BF16
        and k2_key.fold
        and k2_key.reduce
        and not (k2_key.xp or k2_key.probe)
    )


def oproj_first(bid):
    """CTA ``bid``'s (>= O0) first o_proj task; its others follow O_N apart. The first
    128 of this order take three: the shared gate/up CTAs and the CTAs with no early
    task before the router's and the latent's, which x waits on next."""
    late, spare = k2.E0 - O0, BLOCKS - E_END
    return sel(
        bid < k2.E0,
        bid - O0,
        sel(bid >= E_END, bid - E_END + late, bid - k2.E0 + late + spare),
    )


def core_elem(t, task, e):
    """CORE's element of token t and channel e of KDA task ``task`` (head x chunk)."""
    return t * PROJ + task * kda.VCH + e


def scratch_layout() -> dict:
    """K1's regions and CORE, at one offset for every width and bank depth, past
    what the other launches use: both halves' regions are live at once here."""
    base = -(-k2.scratch_alloc_bytes() // 4096) * 4096
    widest = kda.KdaPreBuild(
        tokens=MAX_ROWS,
        qlen=MAX_ROWS,
        nblocks=MAX_BLOCKS,
        delta=False,
        state_len=MAX_ROWS + kda.CONV_W - 1,
    )
    lay = {n: (base + o, b) for n, (o, b) in kda.scratch_layout(widest).items()}
    end = max(o + b for o, b in lay.values())
    lay["core"] = (-(-end // 4096) * 4096, MAX_ROWS * PROJ // 2 * 8)
    return lay


def scratch_alloc_bytes() -> int:
    """The scratch the Kimi-K3 launches on a rank share, this one's included."""
    return max(o + b for o, b in scratch_layout().values())


def _o_flat(c, t):
    return [v for chunk in k2a.o_loads(c, t) for v in chunk]


@flyc.jit
def _o_issue(c, t, zero):
    """o_proj task ``t``'s weights, or ``zero`` past the last task: nothing issued."""
    out = zero
    if t < k2a.OTASKS:
        out = _o_flat(c, t)
    return out


@flyc.jit
def load_core(c):
    """CORE -> LDS rows, as ``oproj.load_core``'s. Until the KDA tasks are done a
    CTA polls one pair of each, not every row: the rows polled by every o_proj CTA
    would flood the fabric under the tasks' own reads."""
    s, tid = c["S"], c["tid"]
    if tid < KDA_TASKS:
        c["poll"]([(c["core"], core_elem(s - 1, tid, kda.VCH - 2) // 2, 1)], wave_agrees=Agrees.OWN_ADDRESS)
    gpu.barrier()
    k2b.poll_rows_to_lds(c, c["core"], PROJ, s, c["xl"], PROJ + LDS_PAD, PROJ, 0)


@flyc.jit
def stage_oproj(c, bid):
    """This CTA's o_proj tasks: every task's weights issued, then the wait on CORE."""
    t0 = oproj_first(bid)
    zero = [fx.Vector.filled(4, 0, fx.Int32) for _ in range(8)]
    ops = [_o_issue(c, t0 + O_N * j, zero) for j in range(O_ROUNDS)]
    load_core(c)
    if const_expr(c.get("loads_done", False)):
        # every load is back: nothing is waited for here, but the compiler otherwise asks for the weights
        # again after the first task's pushes, and on gfx9 that wait counts the pushes too
        wait_vmem()
    mark(c, 25)
    for j in range_constexpr(O_ROUNDS):
        t = t0 + O_N * j
        if t < k2a.OTASKS:
            k2a.stage_o(c, t, [ops[j][:4], ops[j][4:]])
        if const_expr(j == 0):
            mark(c, 26)


def in_proj(c1, bid, ctas, ahead):
    """in_proj's row groups on the CTAs without a KDA task of K1's own placement (``ahead`` < 0), or every
    group on the CTAs past the seam's, two each, the first group and ``ahead`` chunks of the second read at once."""
    if ahead < 0:
        _in_proj_own(c1, bid)
        return
    rg0 = 2 * (bid - ctas)
    holds = (bid >= ctas) & (rg0 < kda.GEMV_TASKS)
    accs = _in_proj_ahead(c1, bid, rg0, holds, ahead)
    c1["one"], c1["put_after"] = 0, (holds, rg0, accs)


@flyc.jit
def _in_proj_own(c1, bid):
    rg0 = KDA_TASKS + 2 * (bid - KDA_TASKS)
    if (bid >= KDA_TASKS) & (rg0 < kda.GEMV_TASKS):
        kda.gemv_two(c1, rg0)


@flyc.jit
def _in_proj_ahead(c1, bid, rg0, holds, ahead):
    accs = [fx.Vector.filled(4, 0.0, fx.Float32) for _ in range(2)]
    if holds:
        accs = kda.gemv_ahead(c1, rg0, ahead)
    if holds & (bid >= KDA_TASKS):
        kda.gemv_put(c1, rg0, accs)
    return accs


@flyc.jit
def k2_half(c, f, w_sd2):
    """K2 from o_proj to the up stage, whose FINAL partials the caller reduces or leaves."""
    if c["bid"] >= O0:
        stage_oproj(c, c["bid"])
    stamp(c["tl_on"], c["tls"], c["tid"], 1)
    k2_rest(c, f, w_sd2, f.seam)


@flyc.jit
def k2_rest(c, f, w_sd2, seam):
    """``k2_half`` behind o_proj, with ``seam`` (its ``ctas`` and ``mlp``) in front of the MoE."""
    tid, bid, s = c["tid"], c["bid"], f.s
    on, tls, route, table_first = c["tl_on"], c["tls"], f.route, f.table_first
    ctas, mlp = seam.ctas, seam.mlp  # read before the traced branches
    eb = bid - k2.E0
    lb = eb - k2b.R_TASKS
    if (bid >= k2.E0) & (eb < k2b.R_TASKS):
        rops = k2b.early_loads(c, 0, eb // k2b.R_PARTS, eb % k2b.R_PARTS)
        k2b.early_compute(c, 0, eb // k2b.R_PARTS, eb % k2b.R_PARTS, rops)
    if (lb >= 0) & (lb < k2b.L_TASKS):
        lops = k2b.early_loads(c, 3, lb // k2b.LQ_PARTS, lb % k2b.LQ_PARTS)
        k2b.early_compute(c, 3, lb // k2b.LQ_PARTS, lb % k2b.LQ_PARTS, lops)
    gi = bid - NA
    if (gi >= 0) & (gi < k2b.G_TASKS):
        k2b.early_compute(c, 2, gi, 0, k2b.early_loads(c, 2, gi, 0))
    if bid < ctas:
        mlp(c, bid)
        if bid < s:
            route(c, bid)
        stamp(on, tls, tid, 10)
        if (bid >= k2.H0) & (bid < k2.H0 + s):
            k2b.stage_h_ordered(c, bid - k2.H0)
    if bid >= NA:
        stamp(on, tls, tid, 2)
    if const_expr(not table_first):
        k2b.load_latq(c)
        stamp(on, tls, tid, 12)
    nu = k2b.load_route2(c)
    stamp(on, tls, tid, 11)
    total = nu * k2b.UG_GROUPS
    last = total - 1
    task = BLOCKS - 1 - bid
    ops = k2b.ug_loads(c, fx.min(task, last), task < total)
    if const_expr(table_first):
        k2b.load_latq(c)
        stamp(on, tls, tid, 12)
    while task + BLOCKS < total:
        ops_b = k2b.ug_loads(c, task + BLOCKS)
        k2b.stage_ug(c, task, ops)
        rocdl.sched_barrier(0)
        nxt = task + 2 * BLOCKS
        ops = k2b.ug_loads(c, fx.min(nxt, last), nxt < total)
        k2b.stage_ug(c, task + BLOCKS, ops_b)
        rocdl.sched_barrier(0)
        task = nxt
    if task < total:
        k2b.stage_ug(c, task, ops)
    stamp(on, tls, tid, 3)
    if bid < k2b.DOWN_TASKS:
        dops = k2b.down_win_loads(c, bid, nu)
        k2b.load_inter(c)
        stamp(on, tls, tid, 15)
        k2b.stage_down_win(c, bid, nu, dops)
        stamp(on, tls, tid, 16)
    k2b.run_sdown_first(c, bid, w_sd2)
    k2b.run_sdown_rest(c, bid, w_sd2)
    stamp(on, tls, tid, 4)
    if (bid >= k2b.LN0) & (bid < k2b.LN0 + k2b.LN_TASKS):
        k2b.stage_lnorm(c, bid - k2b.LN0)
    stamp(on, tls, tid, 5)
    if bid < k2b.UP_TASKS:
        k2b.stage_up(c, bid)
    stamp(on, tls, tid, 6)


def frame(key: KdaLayerBuild, defer=False, seam=None):
    """What a launch of these two builds needs at build time: the sizes, the LDS types and the
    stages' contexts. ``defer``: K1's seam may take the previous layer's FINAL partials."""
    k1, kk = key.k1, key.k2
    s, L, seam = k1.tokens, k1.qlen, seam or k2.seam_of(kk.opt)
    front = k2.seam_of(0) if key.mlp_seam_only else seam  # K1's
    ns1, ns2 = k1.nblocks + 1, kk.nblocks + 1
    lay1, lay2 = scratch_layout(), k2.scratch_layout(kk)
    play, half = k2.peer_layout(s), k2.peer_bytes(s) // 2
    timeline = kk.timeline
    xrow = HIDDEN + LDS_PAD

    @fx.struct
    class Smem:
        red: fx.Array[fx.Float32, WAVES * 64 * 4, 16]
        tls: fx.Array[fx.Int64, TL_POINTS if timeline else 1, 16]

    @fx.struct
    class RouteLds:
        route: fx.Array[fx.Int32, s * 2 * k2b.TOPK, 16]
        flag: fx.Array[fx.Int32, k2b.E, 16]
        expert: fx.Array[fx.Int32, k2b.MAX_U, 16]
        kof: fx.Array[fx.Int32, k2b.MAX_U * 8, 16]
        scan: fx.Array[fx.Int32, WAVES, 16]

    # K1's roles
    @fx.struct
    class Attn1Lds:
        vals: fx.Array[fx.Float32, s * ns1 * COLS, 16]
        dl: fx.Array[fx.Float32, s * COLS if defer else 1, 16]

    @fx.struct
    class GemvLds:
        xl: fx.Array[fx.Int32, s * xrow // 2, 16]
        gacc: fx.Array[fx.Float32, 2 * kda.GACC, 16]

    @fx.struct
    class KdaLds:
        pin: fx.Array[fx.Float32, kda.pin_layout(L)["end"][1], 16]
        qkl: fx.Array[fx.Float32, L * 2 * HD, 16]
        decay: fx.Array[fx.Float32, L * HD, 16]
        vloc: fx.Array[fx.Float32, L * kda.VCH, 16]
        ol: fx.Array[fx.Float32, L * kda.VCH, 16]
        beta: fx.Array[fx.Float32, 16, 16]
        nrm: fx.Array[fx.Float32, L * kda.NVCH, 16]
        gl: fx.Array[fx.Float32, L * HD, 16]

    # K2's stages
    @fx.struct
    class EarlyLds:
        xl: fx.Array[fx.Int32, s * (HIDDEN + gemv.LDS_PAD) // 2, 16]

    @fx.struct
    class Attn2Lds:
        vals: fx.Array[fx.Float32, s * ns2 * COLS, 16]
        dl: fx.Array[fx.Float32, s * COLS, 16]

    @fx.struct
    class UgLds:
        latq: fx.Array[fx.Int32, s * k2b.LAT // 8, 16]
        latsc: fx.Array[fx.Int32, s * k2b.LAT // 32, 16]
        av: fx.Array[fx.Float32, THREADS, 16]
        sc: fx.Array[fx.Int32, WAVES * 512, 16]

    @fx.struct
    class DownLds:
        interq: fx.Array[fx.Int32, s * k2b.TOPK * 48, 16]
        intsc: fx.Array[fx.Int32, s * k2b.TOPK * k2b.UG_GROUPS, 16]
        contrib: fx.Array[fx.Float32, s * k2b.TOPK * k2b.ROWS, 16]

    @fx.struct
    class PartsLds:
        rlp: fx.Array[fx.Float32, k2b.R_PARTS * k2b.E, 16]

    @fx.union
    class StageLds:
        attn1: Attn1Lds
        gemv: GemvLds
        kda: KdaLds
        early: EarlyLds
        attn2: Attn2Lds
        ug: UgLds
        down: DownLds
        parts: PartsLds

    def k1_context(a, lds, st, scratch, mb, put_core, tid, bid):
        """The names ``attention.kda``'s stages read (its ``build``'s dict)."""
        al, gl, kl = st.attn1.peek(), st.gemv.peek(), st.kda.peek()
        c = {
            "S": s, "L": L, "NS": ns1, "NB": k1.nblocks, "SL": k1.state_len,
            "tid": tid, "bid": bid, "lane": tid % 64, "wave": tid // 64,
            "delta": False, "debug": False, "eps": k1.eps, "out_eps": k1.out_eps,
            "onorm_eps": k1.onorm_eps, "lb": k1.lower_bound,
            "tasks": KDA_TASKS, "one": KDA_TASKS, "write_idx": k1.write_idx,
            "ring": True, "init_committed": False, "wfmt": k1.wfmt,
            "state_bf16": k1.state_bf16, "split_fab": k1.split_fab,
            "gate_local": False, "put": mb.put, "poll": mb.poll, "put_core": put_core,
            "order": True, "x_direct": key.x_direct, "x_flags": front.flags, "bank_dev": key.bank_diag == 2,
            "drain": key.drain,
            "red": lds.red.ptr, "vals": al.vals.ptr, "xl": gl.xl.ptr,
            "gacc": gl.gacc.ptr, "fa": kl.pin.ptr, "nrm": kl.nrm.ptr, "gl": kl.gl.ptr,
            "qkl": kl.qkl.ptr, "decay": kl.decay.ptr, "vloc": kl.vloc.ptr,
            "ol": kl.ol.ptr, "beta": kl.beta.ptr,
            "xbuf": scratch + fx.Int64(lay1["x"][0]),
            "args": a, "on": timeline, "tls": lds.tls.ptr + (k2.TL_POINTS if timeline else 0),
        }  # fmt: skip
        for region in ("part", "wgt", "msq", "xrdy", "proj", "onrm"):
            c[region] = sreg(scratch, lay1[region][0], region)
        return c

    def k2_context(a, lds, rl, st, scratch, own, bases, par, layer, mb, rank, tid, bid):
        """The names K2's stages read (``layer.build``'s dict at ``K2_OPT``)."""
        el, al, ul = st.early.peek(), st.attn2.peek(), st.ug.peek()
        dl, pl = st.down.peek(), st.parts.peek()
        peer = {}
        for region in ("rlog", "lat", "latq", "latr", "final", "ar", "rlogp"):
            off = play[region][0]
            peer[region] = [
                shift(preg(b, off, region), fx.Int64(par) * half) for b in bases
            ]
            peer[region + "_own"] = shift(preg(own, off, region), fx.Int64(par) * half)
        c = {
            "S": s, "NS": ns2, "NB": kk.nblocks, "tid": tid, "bid": bid,
            "lane": tid % 64, "wave": tid // 64, "rank": rank, "delta": True,
            "reset": kk.reset, "fold": True, "route_v": 2, "latq_push": True,
            "gate_local": False, "debug": False, "eps": kk.eps, "out_eps": kk.out_eps,
            "ln_eps": kk.ln_eps, "xp": 0, "guint": kk.guint, "ofmt": kk.ofmt,
            "lazy_inter": True, "put": mb.put, "put_bf": mb.put_bf,
            "put_words": mb.put_words, "poll": mb.poll, "red": lds.red.ptr,
            "peer": peer, "ar_peer": peer["ar"], "ar_own": peer["ar_own"],
            "xl": el.xl.ptr, "vals": al.vals.ptr, "delta_lds": al.dl.ptr,
            "latq": ul.latq.ptr, "latsc": ul.latsc.ptr, "av": ul.av.ptr,
            "ugsc": ul.sc.ptr, "ug_scv": True, "interq": dl.interq.ptr,
            "intsc": dl.intsc.ptr, "contrib": dl.contrib.ptr, "scan": rl.scan.ptr,
            "rt": {
                "route": rl.route.ptr, "flag": rl.flag.ptr,
                "expert": rl.expert.ptr, "kof": rl.kof.ptr,
            },
            "xbuf": scratch + fx.Int64(lay2["xrow"][0]), "xflags": seam.flags,
            "tl_on": timeline, "tl_k2": timeline, "tl_fine": False, "sc_nt": True,
            "down_sc": True, "down_tail": True, "down_win": True, "tls": lds.tls.ptr,
            "ln": scratch + fx.Int64(lay2["ln"][0]),
            "shp": scratch + fx.Int64(lay2["shp"][0]),
            "args": a, "rlp": pl.rlp.ptr, "tag_x": True, "rlog_parts": True,
            "batch": True, "lmsq_w1": True, "o_dead": True, "sent_ar": True,
            "sent_latr": True, "sent_final": True,
            "xt": sreg(scratch, k2.tag_offset(), "xt"),
            "core": sreg(scratch, lay1["core"][0], "core"), "settle": bool(kk.opt & k2.OPT_SETTLE),
            "ar_rows": bool(kk.opt & k2.OPT_AR_ROWS), "bank_dev": key.bank_diag == 2,
        }  # fmt: skip
        lpar = fx.Int64(layer % 2) * k2.sent_half_bytes()
        for region, (roff, _) in k2.sent_layout().items():
            off = k2.sent_offset() + roff
            c[region + "_peer"] = [shift(preg(b, off, region), lpar) for b in bases]
            c[region + "_own"] = shift(preg(own, off, region), lpar)
        for region in (
            "part", "wgt", "msq", "xrdy", "sgu", "h", "rpart", "lpart", "route",
            "inter", "isc", "lmsq", "lnrdy", "shrdy",
        ):  # fmt: skip
            c[region] = sreg(scratch, lay2[region][0], region)
        return c

    return SimpleNamespace(
        s=s, lay1=lay1, lay2=lay2, half=half, timeline=timeline,
        Smem=Smem, RouteLds=RouteLds, StageLds=StageLds,
        k1_context=k1_context, k2_context=k2_context, seam=seam, front=front,
        route=stage_route8 if kk.opt & k2.OPT_ROUTE8 else k2b.stage_route,
        table_first=bool(kk.opt & k2.OPT_TABLE_FIRST),
    )  # fmt: skip


_BUILDS: dict = {}
_ARG_NAMES: dict = {}  # a build's parameters in ABI order


def build(key: KdaLayerBuild):
    if key in _BUILDS:
        return _BUILDS[key]
    assert supported(key.k1, key.k2), key
    assert not key.drain or key.k2.timeline, "drain is a stamped build's"
    # a bank-writing layer's K1 seam stores the row its own thread reads back at the MLP seam; the two seams divide
    # the row over CTAs differently, and across XCDs the plain store and load are not coherent
    assert not key.mlp_seam_only or key.k1.write_idx < 0 or key.bank_diag, "one seam type in a bank-writing layer"
    k1, kk = key.k1, key.k2
    f = frame(key)
    s, timeline = f.s, f.timeline
    lay1 = f.lay1
    Smem, RouteLds, StageLds = f.Smem, f.RouteLds, f.StageLds
    k1_context, k2_context = f.k1_context, f.k2_context
    ctas, attention = f.front.ctas, f.front.attention
    keyed = key_tuple(key, SOURCES)
    name = (
        f"k3_mono_kda_layer_s{s}_nb{k1.nblocks}_x{int(kk.reset)}_t{int(timeline)}"
        f"_w{k1.wfmt}"
        + ("_b1" if k1.state_bf16 else "")
        + ("_sf" if k1.split_fab else "")
        + (f"_o{kk.opt}" if kk.opt != k2.K2_OPT else "")
        + ("_xd" if key.x_direct else "")
        + (f"_a{key.ahead}" if key.ahead >= 0 else "")
        + ("_drain" if key.drain else "")
        + ("_mlpseam" if key.mlp_seam_only else "")
        + ("_twin" if key.twin else "")
        + (f"_bank{key.bank_diag}" if key.bank_diag else "")
    )
    def body(
        epoch: Int64, prefix_in: Int64, blocks: Int64, scratch: Int64, peers: Int64,
        k_ares_nw: Int64, k_ares_qk: Int64, k_in_nw: Int64, w_in: Int64, w_fb: Int64,
        conv_w: Int64, conv_st: Int64, a_log: Int64, dt_bias: Int64, on_w: Int64,
        rstate: Int64, st_idx: Int64, num_acc: Int64, ring_k: Int64, ring_v: Int64,
        ring_g: Int64, ring_b: Int64, w_ins: Int64, w_in_fab: Int64,
        # K2's own, read where K2 starts (KernArgs): off K1's scalar registers
        w_o: Int64, prefix: Int64, ares_nw: Int64, ares_qk: Int64, in_nw: Int64,
        w_gate: Int64, bias: Int64, w_ld: Int64, w_sgu: Int64, w_sd: Int64, w13: Int64,
        w13s: Int64, w2: Int64, w2s: Int64, ln_w: Int64, w_up: Int64, out: Int64,
        tl: Int64,
        blk_sm: Int32, blk_sr: Int32, cs_seq: Int32, cs_dim: Int32, cs_tok: Int32,
        rs_seq: Int32, st_stride: Int32, rk_seq: Int32, rv_seq: Int32, rg_seq: Int32,
        rb_seq: Int32, ring_len: Int32, rank: Int32, layer: Int32,
    ):  # fmt: skip
        _ = keyed
        own = sload64(peers + fx.Int64(rank) * 8)
        with guard.scope(
            guard.Guard(
                epoch,
                own=own,
                peers=peers,
                rank=rank,
                npes=TP,
                flags_offset=k2.flags_offset(),
                fault_site=kk.fault_site or None,
                fault_after=kk.fault_after,
            )
        ):
            tid = fx.thread_idx.x
            bid = fx.block_idx.x
            alloc = fx.SharedAllocator()
            lds = alloc.allocate(Smem).peek()
            rl = alloc.allocate(RouteLds).peek()
            st = alloc.allocate(StageLds)
            tag = step_tag(epoch, layer)
            on, tls = timeline, lds.tls.ptr
            stamp_begin(on, tls, tid, TL_POINTS)
            # ---------------------------------------------------- K1
            mb2 = Mailbox(tag + K2_SLOT)
            core = sreg(scratch, lay1["core"][0], "core")
            a1 = {
                "prefix": prefix_in, "delta": 0, "blocks": blocks, "blk_sm": blk_sm,
                "blk_sr": blk_sr, "ares_nw": k_ares_nw, "ares_qk": k_ares_qk,
                "in_nw": k_in_nw, "w_in": w_in, "w_fb": w_fb, "conv_w": conv_w,
                "conv_st": conv_st, "cs_seq": cs_seq, "cs_dim": cs_dim,
                "cs_tok": cs_tok, "a_log": a_log, "dt_bias": dt_bias, "on_w": on_w,
                "rstate": rstate, "rs_seq": rs_seq, "st_idx": st_idx,
                "st_stride": st_stride, "num_acc": num_acc, "ring_k": ring_k,
                "ring_v": ring_v, "ring_g": ring_g, "ring_b": ring_b,
                "rk_seq": rk_seq, "rv_seq": rv_seq, "rg_seq": rg_seq,
                "rb_seq": rb_seq, "ring_len": ring_len, "x_dbg": 0,
                "w_ins": w_ins, "w_in_fab": w_in_fab,
            }  # fmt: skip
            c1 = k1_context(
                a1, lds, st, scratch, Mailbox(tag - 1),
                lambda t, task, e, ys: mb2.put_bf(core, core_elem(t, task, e), ys),
                tid, bid,
            )  # fmt: skip
            if bid < ctas:
                attention(c1, bid)
            if const_expr(key.twin):  # noqa: SIM102 (traced: `and` does not combine traced values)
                if bid < 0:
                    kda.gemv_two(c1, 0)
            in_proj(c1, bid, ctas, key.ahead)
            kda.kda_tasks(c1, on, c1["tls"])
            # ---------------------------------------------------- K2
            a = ka(
                "prefix_in", "blocks", "blk_sm", "blk_sr", "w_o", "prefix", "ares_nw",
                "ares_qk", "in_nw", "w_gate", "bias", "w_ld", "w_sgu", "w_sd", "w13",
                "w13s", "w2", "w2s", "ln_w", "w_up", "out", "scratch", "peers",
            )  # fmt: skip
            bases = [sload64(a.peers + fx.Int64(8 * p)) for p in range(TP)]
            a2 = {**vars(a), "x_dbg": 0}
            par = uniform(ld_i32(epoch, 0)) % 2
            if const_expr(kk.opt & k2.OPT_QUARTERS):
                # K2's lane math apart from K1's: shared, LLVM keeps it in registers under in_proj (a spill)
                tid = fresh(tid) & (THREADS - 1)
            c = k2_context(
                a2, lds, rl, st, a.scratch, own, bases, par, layer, mb2, rank, tid, bid
            )  # fmt: skip
            w_sd2 = a.w_sd
            k2_half(c, f, w_sd2)
            if (bid >= k2b.RED0) & (bid < k2b.RED0 + k2b.RED_TASKS):
                k2b.stage_reduce(c, bid - k2b.RED0)
            stamp(on, tls, tid, 7)
            stamp_flush(on, tls, tl, tid, bid, TL_POINTS)

    names = [n for n in body.__annotations__ if n != "return"]
    ka = KernArgs([(n, 8 if body.__annotations__[n] is Int64 else 4) for n in names])
    kernel = flyc.kernel(name=name, known_block_size=[THREADS, 1, 1])(body)

    @flyc.jit
    def launch(
        epoch: Int64, prefix_in: Int64, blocks: Int64, scratch: Int64, peers: Int64,
        k_ares_nw: Int64, k_ares_qk: Int64, k_in_nw: Int64, w_in: Int64, w_fb: Int64,
        conv_w: Int64, conv_st: Int64, a_log: Int64, dt_bias: Int64, on_w: Int64,
        rstate: Int64, st_idx: Int64, num_acc: Int64, ring_k: Int64, ring_v: Int64,
        ring_g: Int64, ring_b: Int64, w_ins: Int64, w_in_fab: Int64,
        w_o: Int64, prefix: Int64, ares_nw: Int64, ares_qk: Int64, in_nw: Int64,
        w_gate: Int64, bias: Int64, w_ld: Int64, w_sgu: Int64, w_sd: Int64, w13: Int64,
        w13s: Int64, w2: Int64, w2s: Int64, ln_w: Int64, w_up: Int64, out: Int64,
        tl: Int64,
        blk_sm: Int32, blk_sr: Int32, cs_seq: Int32, cs_dim: Int32, cs_tok: Int32,
        rs_seq: Int32, st_stride: Int32, rk_seq: Int32, rv_seq: Int32, rg_seq: Int32,
        rb_seq: Int32, ring_len: Int32, rank: Int32, layer: Int32,
        stream: fx.Stream = _STREAM,
    ):  # fmt: skip
        _ = keyed
        kernel(
            epoch, prefix_in, blocks, scratch, peers, k_ares_nw, k_ares_qk, k_in_nw,
            w_in, w_fb, conv_w, conv_st, a_log, dt_bias, on_w, rstate, st_idx, num_acc,
            ring_k, ring_v, ring_g, ring_b, w_ins, w_in_fab, w_o, prefix, ares_nw,
            ares_qk, in_nw, w_gate, bias, w_ld, w_sgu, w_sd, w13, w13s, w2, w2s, ln_w,
            w_up, out, tl, blk_sm, blk_sr, cs_seq, cs_dim, cs_tok, rs_seq, st_stride,
            rk_seq, rv_seq, rg_seq, rb_seq, ring_len, rank, layer,
        ).launch(grid=(BLOCKS,), block=(THREADS,), stream=stream)  # fmt: skip

    _BUILDS[key] = launch
    _ARG_NAMES[key] = names
    return launch


def kda_layer_launch(
    key: KdaLayerBuild, *, k1_args: dict, k2_args: dict, scratch, peers, rank, epoch,
    layer, tl=None,
) -> None:  # fmt: skip
    """Host launcher. ``k1_args``: ``kda.kda_pre``'s weights and state; ``k2_args``:
    ``layer.k2_launch``'s operands but its ``core``, ``prefix_in`` and ``blocks`` being
    both halves'. ``layer`` is the layer's slot below K2_SLOT; ``scratch`` holds
    ``scratch_alloc_bytes()``."""
    a, b = k1_args, k2_args
    blocks = b["blocks"]
    assert blocks.size(1) >= key.k2.nblocks  # a block-write layer's own row included
    assert 0 <= layer < K2_SLOT and scratch.numel() >= scratch_alloc_bytes()
    assert k2.SENT_READY, "the sentinel regions without init_peer"
    kda.wfmt.check(
        fmt=key.k1.wfmt, w=a["w_in"], scale=a["w_in_scale"], rows=kda.NPROJ, k=HIDDEN
    )
    assert b["w_o"].dtype == torch.bfloat16 and b["w_o"].is_contiguous()
    assert b["w_o"].shape == (HIDDEN, PROJ) and b["w_up"].is_contiguous()
    conv, rstate, st_idx, ring = (
        a["conv_state"], a["rstate"], a["st_idx"], a["ring"],
    )  # fmt: skip
    assert conv.dtype == torch.bfloat16 and rstate.dtype == kda.state_dtype(key.k1)
    assert rstate[0].numel() == NH * HD * HD and rstate[0].is_contiguous()
    assert ring[0].shape[2] >= key.k1.qlen
    p = {n: b[n] for n in (
        "w_o", "prefix", "prefix_in", "blocks", "ares_nw", "ares_qk", "in_nw", "w_gate",
        "bias", "w_ld", "w_sgu", "w_sd", "w13", "w13s", "w2", "w2s", "ln_w", "w_up", "out",
    )}  # fmt: skip
    p.update(
        epoch=epoch, scratch=scratch, peers=peers, tl=tl, k_ares_nw=a["ares_nw"],
        k_ares_qk=a["ares_qk"], k_in_nw=a["in_nw"], w_in=a["w_in"], w_fb=a["w_fb"],
        conv_w=a["conv_w"], conv_st=conv, a_log=a["a_log"], dt_bias=a["dt_bias"],
        on_w=a["on_w"], rstate=rstate, st_idx=st_idx, num_acc=a["num_acc"],
        ring_k=ring[0], ring_v=ring[1], ring_g=ring[2], ring_b=ring[3],
        w_ins=a["w_in_scale"], w_in_fab=a["w_in_fab"],
    )  # fmt: skip
    args = {n: 0 if t is None else t.data_ptr() for n, t in p.items()}
    args.update(
        blk_sm=blocks.stride(0), blk_sr=blocks.stride(1), cs_seq=conv.stride(0),
        cs_dim=conv.stride(1), cs_tok=conv.stride(2), rs_seq=rstate.stride(0),
        st_stride=st_idx.stride(0), rk_seq=ring[0].stride(0), rv_seq=ring[1].stride(0),
        rg_seq=ring[2].stride(0), rb_seq=ring[3].stride(0), ring_len=ring[0].shape[2],
        rank=rank, layer=layer,
    )  # fmt: skip
    f = build(key)
    _run_compiled(
        f, *(args[n] for n in _ARG_NAMES[key]), torch.cuda.current_stream()
    )
