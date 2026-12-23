# SPDX-License-Identifier: Apache-2.0
"""The AttnRes seam with four CTAs a row, for ``seam``'s 56 CTAs of 128 columns of every row.

CTA 4 t + q has columns 1792 q .. of row t, on its waves 0 .. 6 (four columns a thread). The four CTAs of
a row trade one round of scalars, where ``seam`` has three (PART -> gate -> WGT, then MSQ):

    G[r, s] = sum(v_r v_s) and d[s] = sum(v_s w qk) over a CTA's columns, for every pair of sources
    p = softmax(d[s] rsqrt(G[s, s] / H + eps)),   sum(mixed^2) = p' G p,   x = mixed rstd w

so the mixed row's norm is known before the row is mixed. The entries of the bank's snapshots go out while
the prefix is still on its way.

Which wave does what is part of the design. gfx9 counts a wave's loads and stores together, so a wave that
pushed waits, with its next load, until its pushes are acknowledged: wave 7 has no columns, puts the
scalars and re-arms the partials, waves 0 .. 3 poll, and the updated prefix is stored with x, after the
last poll. Every store is issued before a barrier that comes before the CTA's next poll.

Against ``seam``: the updated prefix is the same bits. The scalars are the same products summed in another
order, sum(mixed^2) comes from G instead of the mixed row, and p is divided before the mix, all in fp32;
x is rounded to bf16 once, as there. Every rank computes the same x.
"""

import flydsl.compiler as flyc
import flydsl.expr as fx
from aiter.ops.flydsl.kernels import buffer_ops as bo
from flydsl.expr import const_expr, gpu, range_constexpr, rocdl
from flydsl.expr import math as fmath
from flydsl.expr.typing import T

from sgl_amd_mono.common.ops import (
    CM_DEV,
    CM_SYS,
    bf16_round,
    butterfly,
    fresh,
    hw_exp2,
    hw_rsq,
    rsrc,
    uniform,
    wave_max,
    wave_sum,
)
from sgl_amd_mono.common.plan import THREADS, WAVES
from sgl_amd_mono.common.sync import Agrees, SENT, _spin, publish, sent_ix
from sgl_amd_mono.kimi_k3 import MAX_BLOCKS, MAX_ROWS
from sgl_amd_mono.kimi_k3.gfx950.stages.dims import HIDDEN, LOG2E, NA
from sgl_amd_mono.kimi_k3.gfx950.stages.oproj import ar_ix
from sgl_amd_mono.kimi_k3.gfx950.stages.seam import _f4, bf4_words
from sgl_amd_mono.kimi_k3.gfx950.stamps import mark, stamp

TP = 8
PARTS = 4  # CTAs a row
CTAS = PARTS * MAX_ROWS
Q_COLS = HIDDEN // PARTS  # 1792
Q_THREADS = Q_COLS // 4  # 448: waves 0 .. 6
Q_WAVES = Q_THREADS // 64
PUT0 = Q_THREADS  # wave 7's first thread


def scalars(nb):
    """What a CTA sums for ``nb`` snapshots and the prefix: (of the snapshots alone, in all)."""
    early = nb * (nb + 1) // 2 + nb
    return early, early + nb + 2


def gram_at(nb, r, s):
    """The place of G[r, s], r <= s <= nb (``nb``: the prefix), among a CTA's scalars."""
    early, _ = scalars(nb)
    if isinstance(s, int):
        return early + r if s == nb else s * (s + 1) // 2 + r
    return (s == nb).select(r + early, s * (s + 1) // 2 + r)


def dot_at(nb, s):
    """The place of d[s]."""
    _, n = scalars(nb)
    if isinstance(s, int):
        return n - 1 if s == nb else nb * (nb + 1) // 2 + s
    return (s == nb).select(fx.Int32(n - 1), s + nb * (nb + 1) // 2)


assert CTAS <= NA and Q_WAVES == WAVES - 1 and Q_THREADS % 64 == 0
# a wave puts a round's scalars and solves for the weights; the regions are ``seam``'s
assert all(
    scalars(n)[1] <= 64 and PARTS * scalars(n)[1] <= min(THREADS // 2, NA * (n + 1) * 2)
    for n in range(MAX_BLOCKS + 1)
)


def _dot4(xs, ys):
    acc = xs[0] * ys[0]
    for x, y in zip(xs[1:], ys[1:]):
        acc = fmath.fma(x, y, acc)
    return acc


def _column(c, q):
    return q * Q_COLS + fx.min(c["tid"], Q_THREADS - 1) * 4


def _loads(c, t, q):
    """Everything the seam reads that this launch does not produce, in one go. Zero-range on wave 7: a
    store lands behind the loads its wave issued before it."""
    a, nb = c["args"], c["NB"]
    col = _column(c, q)
    span = (uniform(c["tid"]) < Q_THREADS).select(
        fx.Int64(0xFFFFFFFF), fx.Int64(0)
    )

    def ld(ptr, i, cm=0):
        return fx.Vector(
            bo.buffer_load(
                rsrc(ptr, span), i // 2, vec_width=2, dtype=T.i32, cache_modifier=cm
            )
        )

    dev = c.get("bank_dev", False)  # the bank's last row was written in this launch, by another seam's CTA

    got = {
        "bank": [
            ld(
                a["blocks"],
                t * a["blk_sm"] + s * a["blk_sr"] + col,
                CM_DEV if dev and s == nb - 1 else 0,
            )
            for s in range(nb)
        ],
        "w": ld(a["ares_nw"], col),
        "q": ld(a["ares_qk"], col),
        "nw": ld(a["in_nw"], col),
    }
    if not c.get("reset", False):  # else the prefix restarts at the attention's output
        pre_in = a["prefix_in"] if "prefix_in" in a else a["prefix"]
        got["pre"] = ld(pre_in, t * HIDDEN + col, CM_DEV if c.get("stream_dev", False) else 0)
    # every load is out before the first is waited for: the scheduler keeps to the barrier, and the opaque
    # moves keep the two words only the sums use from being loaded in the sums' branch
    rocdl.sched_barrier(0)
    for n in ("w", "q"):
        got[n] = [fresh(got[n][0]), fresh(got[n][1])]
    return got


@flyc.jit
def _wave_sums(c, terms):
    """Each (place, value)'s sum over this wave -> LDS ``red`` [place][wave]."""
    lane, wave, red = c["lane"], c["wave"], c["red"]
    sums = [(j, wave_sum(v)) for j, v in terms]
    if lane == 0:
        for j, v in sums:
            fx.ptr_store(v, red + (j * WAVES + wave))


@flyc.jit
def _bank_sums(c, ld):
    """The scalars that wait on nothing."""
    nb = c["NB"]
    if c["tid"] < Q_THREADS:
        vs = [_f4(w) for w in ld["bank"]]
        key = [x * y for x, y in zip(_f4(ld["w"]), _f4(ld["q"]))]
        _wave_sums(
            c,
            [
                (gram_at(nb, r, s), _dot4(vs[r], vs[s]))
                for s in range(nb)
                for r in range(s + 1)
            ]
            + [(dot_at(nb, s), _dot4(vs[s], key)) for s in range(nb)],
        )


@flyc.jit
def _prefix_sums(c, ld, pre):
    """The scalars of the prefix ``pre`` (this thread's four columns)."""
    nb = c["NB"]
    if c["tid"] < Q_THREADS:
        vs = [_f4(w) for w in ld["bank"]] + [pre]
        key = [x * y for x, y in zip(_f4(ld["w"]), _f4(ld["q"]))]
        _wave_sums(
            c,
            [(gram_at(nb, r, nb), _dot4(vs[r], pre)) for r in range(nb + 1)]
            + [(dot_at(nb, nb), _dot4(pre, key))],
        )


@flyc.jit
def _put_sums(c, t, q, lo, hi):
    """Scalars ``lo`` .. ``hi`` of this CTA -> PART, by wave 7."""
    tid, red, put, part = c["tid"], c["red"], c["put"], c["part"]
    _, n = scalars(c["NB"])
    gpu.barrier()
    j = tid - PUT0 + lo
    if (tid >= PUT0) & (j < hi):
        acc = fx.ptr_load(red + j * WAVES)
        for w in range_constexpr(1, Q_WAVES):
            acc = acc + fx.ptr_load(red + (j * WAVES + w))
        put(part, (t * PARTS + q) * n + j, acc)
    gpu.barrier()


@flyc.jit
def _solve(c, t):
    """The row's scalars from its four CTAs -> in ``red`` past them, the sources' weights p and x's scale."""
    tid, lane, nb, ns, red = c["tid"], c["lane"], c["NB"], c["NS"], c["red"]
    poll, part = c["poll"], c["part"]
    _, n = scalars(nb)
    p0 = PARTS * n
    if tid < PARTS * n:
        got = poll([(part, t * PARTS * n + tid, 1)], wave_agrees=Agrees.OWN_ADDRESS)[0][0]
        fx.ptr_store(got.bitcast(fx.Float32), red + tid)
    gpu.barrier()
    mark(c, 28)

    def total(j):
        acc = fx.ptr_load(red + j)
        for k in range_constexpr(1, PARTS):
            acc = acc + fx.ptr_load(red + (k * n + j))
        return acc

    if tid < 64:
        s = fx.min(lane, ns - 1)
        rstd = hw_rsq(
            total(gram_at(nb, s, s)) * fx.Float32(1.0 / HIDDEN) + fx.Float32(c["eps"])
        )
        logit = total(dot_at(nb, s)) * rstd * fx.Float32(LOG2E)
        logit = (lane < ns).select(logit, fx.Float32(-3.0e38))
        ex = (lane < ns).select(hw_exp2(logit - wave_max(logit)), fx.Float32(0.0))
        p = ex / butterfly(ex, (32, 16, 8, 4, 2, 1))
        if lane < ns:
            fx.ptr_store(p, red + (p0 + lane))
    gpu.barrier()
    if tid < 64:
        ng = ns * (ns + 1) // 2
        j = fx.min(lane, ng - 1)
        s = fx.Int32(0)
        for k in range_constexpr(1, ns):
            s = s + (j >= k * (k + 1) // 2).select(fx.Int32(1), fx.Int32(0))
        r = j - s * (s + 1) // 2
        g = (
            total(gram_at(nb, r, s))
            * fx.ptr_load(red + (p0 + r))
            * fx.ptr_load(red + (p0 + s))
        )
        g = (r == s).select(g, g + g)
        sq = wave_sum((lane < ng).select(g, fx.Float32(0.0)))
        if lane == 0:
            fx.ptr_store(
                hw_rsq(sq * fx.Float32(1.0 / HIDDEN) + fx.Float32(c["out_eps"])),
                red + (p0 + ns),
            )
    gpu.barrier()


@flyc.jit
def _mix(c, t, q, ld, pre, store_prefix):
    """x of this thread's columns, and the updated prefix where one is owed, then the CTA's XRDY flag."""
    tid, bid, ns, red, a = c["tid"], c["bid"], c["NS"], c["red"], c["args"]
    put, put_words, xrdy = c["put"], c.get("put_words"), c["xrdy"]
    # read before the traced branches (a dict lookup inside one is carried state)
    tag_x, fold, write_idx = c.get("tag_x", False), c.get("fold", False), c.get("write_idx", -1)
    xt = c["xt"] if tag_x else None
    if tid < Q_THREADS:
        p0 = PARTS * scalars(c["NB"])[1]
        ps = [fx.ptr_load(red + (p0 + s)) for s in range(ns)]
        scale = fx.ptr_load(red + (p0 + ns))
        vs = [_f4(w) for w in ld["bank"]] + [pre]
        m = [ps[0] * v for v in vs[0]]
        for s in range_constexpr(1, ns):
            m = [fmath.fma(ps[s], v, y) for v, y in zip(vs[s], m)]
        xw = bf4_words([y * scale * w for y, w in zip(m, _f4(ld["nw"]))])
        col = _column(c, q)
        at = (t * HIDDEN + col) // 2
        if const_expr(tag_x):
            # the router and latent GEMVs poll these pairs, not XRDY
            put_words(xt, at, [xw[0], xw[1]])
        bo.buffer_store(xw, rsrc(c["xbuf"]), at, cache_modifier=CM_DEV)
        pw = bf4_words(pre)
        if const_expr(store_prefix):
            # under ``fold`` the reduce CTAs read it back, from any XCD
            bo.buffer_store(
                pw, rsrc(a["prefix"]), at, cache_modifier=CM_DEV if fold else 0
            )
        if const_expr(write_idx >= 0):
            # a block-write layer's attention seam: the stream is this snapshot
            bo.buffer_store(
                pw,
                rsrc(a["blocks"]),
                (t * a["blk_sm"] + write_idx * a["blk_sr"] + col) // 2,
            )
    mark(c, 32)
    publish(put, xrdy, bid, fx.Int32(1), tid == 0)
    gpu.barrier()


@flyc.jit
def _spare_flag(c):
    """The flags of the CTAs a launch of fewer rows leaves idle: its consumers poll all of them."""
    put, xrdy, bid = c["put"], c["xrdy"], c["bid"]
    if (bid >= PARTS * c["S"]) & (c["tid"] == 0):
        put(xrdy, bid, fx.Int32(1))
    gpu.barrier()


@flyc.jit
def _take(c, own, ix, t, q, zero):
    """The ranks' partials of this thread's columns once all are here, summed in rank order, in bf16."""
    out = zero
    if c["tid"] < Q_THREADS:
        col = _column(c, q)
        at = [ix(src, col, t) for src in range(TP)]

        def load_all():
            words = []
            for i in at:
                w = fx.Vector(
                    bo.buffer_load(
                        rsrc(own.value), i, vec_width=2, dtype=T.i32, cache_modifier=CM_SYS
                    )
                )
                words += [w[0], w[1]]
            return fx.Vector.from_elements(words, fx.Int32)

        def pending(v):
            bad = v[0] == fx.Int32(SENT)
            for e in range_constexpr(1, 2 * TP):
                bad = bad | (v[e] == fx.Int32(SENT))
            return bad

        v = _spin(load_all, pending, wave_agrees=Agrees.OWN_ADDRESS)
        acc = _f4([v[0], v[1]])
        for src in range_constexpr(1, TP):
            acc = [x + y for x, y in zip(acc, _f4([v[2 * src], v[2 * src + 1]]))]
        out = [bf16_round(x) for x in acc]
    return out


@flyc.jit
def _rearm(c, own, ix, t, q):
    """The words ``_take`` read := SENT, by wave 7: the waves that poll next owe no store."""
    tid = c["tid"]
    if tid >= PUT0:
        n = Q_COLS // 8  # 16 B a store: 8 columns of a source
        for k in range_constexpr(TP * n // 64):
            i = tid - PUT0 + 64 * k
            bo.buffer_store(
                fx.Vector.filled(4, SENT, fx.Int32),
                rsrc(own.value),
                ix(i // n, q * Q_COLS + i % n * 8, t),
                cache_modifier=CM_SYS,
            )
    gpu.barrier()


@flyc.jit
def _whole(c, bid):
    """The attention's seam on a stream already in memory: one round, everything in it."""
    s, nb = c["S"], c["NB"]
    on, tls, tid = c["on"], c["tls"], c["tid"]
    if bid < PARTS * s:
        t, q = bid // PARTS, bid % PARTS
        ld = _loads(c, t, q)
        pre = _f4(ld["pre"])
        _bank_sums(c, ld)
        _prefix_sums(c, ld, pre)
        _put_sums(c, t, q, 0, scalars(nb)[1])
        stamp(on, tls, tid, 1)
        _solve(c, t)
        stamp(on, tls, tid, 2)
        _mix(c, t, q, ld, pre, False)
        stamp(on, tls, tid, 3)
    if const_expr(s < MAX_ROWS):
        _spare_flag(c)


@flyc.jit
def _from_partials(c, bid, own, ix, points):
    """The seam whose prefix is still in pieces: the incoming one in memory, the ranks' partials in ``own``."""
    s, nb = c["S"], c["NB"]
    on, tls, tid = points[0], c["tls"], c["tid"]
    reset = c.get("reset", False)
    if bid < PARTS * s:
        t, q = bid // PARTS, bid % PARTS
        early, n = scalars(nb)
        ld = _loads(c, t, q)
        _bank_sums(c, ld)
        _put_sums(c, t, q, 0, early)
        pre = _take(c, own, ix, t, q, [fx.Float32(0.0)] * 4)
        if const_expr(not reset):
            pre = [bf16_round(x + y) for x, y in zip(_f4(ld["pre"]), pre)]
        stamp(on, tls, tid, points[1])
        _prefix_sums(c, ld, pre)
        _put_sums(c, t, q, early, n)
        stamp(on, tls, tid, points[2])
        _solve(c, t)
        stamp(on, tls, tid, points[3])
        _mix(c, t, q, ld, pre, True)
        stamp(on, tls, tid, points[4])
        _rearm(c, own, ix, t, q)
    if const_expr(s < MAX_ROWS):
        _spare_flag(c)


def _deferred(c, bid):
    """The attention's seam in a resident run: the last layer's MoE output still as FINAL partials."""

    def ix(src, col, t):
        return sent_ix(src, col, t, c["S"], HIDDEN)

    _from_partials(c, bid, c["finals_own"], ix, (c["on"], 1, 1, 2, 3))


def _mlp(c, bid):
    """The MLP's seam: o_proj's partials."""

    def ix(src, col, t):
        return ar_ix(c, src, col, t)

    on, tls, tid = c["tl_on"], c["tls"], c["tid"]
    stamp(on, tls, tid, 27)
    _from_partials(c, bid, c["ars_own"], ix, (on, 1, 2, 8, 9))
    stamp(on, tls, tid, 13)


class QuarterSeam:
    """``kda_layer.ColumnSeam``'s duties, by this module's stages. A CTA has the same columns of the same row
    in every form: what one seam stores of the residual, only the same thread reads back."""

    ctas = CTAS
    flags = CTAS
    attention = staticmethod(_whole)
    attention_deferred = staticmethod(_deferred)
    mlp = staticmethod(_mlp)
