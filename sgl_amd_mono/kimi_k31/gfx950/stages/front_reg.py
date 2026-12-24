# SPDX-License-Identifier: Apache-2.0
"""The MoE front's tile GEMM with its weights waiting in registers (``kimi_k31.opt.OPT_FRONT_REG``).

``tile_mma.mma_tile`` streams a task's 224 KB of weights through LDS, the first 3 of its 14 K steps issued before x is
there. A front CTA has nothing to do between its o_proj task and the MLP seam's x, about 10 us in which memory is all
but idle: here it issues every step's weights then, as ``ip_reg`` does for in_proj, and once x lands only x is loaded.
A wave takes 16 columns of the task and all its rows: the same MFMAs in the same K order as ``mma_tile``'s, so the same
partial sums bit for bit, whatever wave grid that one runs on.
"""

import flydsl.compiler as flyc
import flydsl.expr as fx
from aiter.ops.flydsl.kernels import buffer_ops as bo
from flydsl.expr import const_expr, gpu, range_constexpr, rocdl
from flydsl.expr.typing import T

from sgl_amd_mono.common.ops import CM_NT, CM_SYS, mfma_bf16, rsrc
from sgl_amd_mono.common.plan import BLOCKS, THREADS, WAVES
from sgl_amd_mono.kimi_k31.gfx950.stages import ip_reg

KM = ip_reg.KM  # K an MFMA sums
XR = 7  # 16 B x pieces a thread loads of a row in one shot
ONE_SHOT = 64  # rows whose x fits LDS at once; past them it streams through two buffers, as ``ip_reg.mma_stream``


def applies(m, tm, n_f, kt, bns):
    """Whether the ``n_f`` front tasks of a build of m rows (``tm`` row tiles, ``kt`` of K, tiles of ``bns`` columns)
    wait in registers. They run on the last CTAs, the seam's rows on the first m: a CTA with both comes to its front
    task once x is there, and all its weights would then be one wait where ``mma_tile`` streams them (5 us at 60 rows)."""
    fits = kt == 128 * XR and all(b % 16 == 0 and b <= 16 * WAVES for b in bns)
    return tm == 1 and fits and m + n_f <= BLOCKS


def _rows(bm):
    """LDS rows of the one-shot x: the threads load 32 rows a round."""
    per = THREADS // (128 // 8)
    return (bm + per - 1) // per * per


def lds_words(m, bm, kt):
    if m <= ONE_SHOT:
        return _rows(bm) * ip_reg.x_stride(kt)
    _, _, rows, st = ip_reg._stream(m)
    return 2 * rows * st


def load_w(tid, w, k, n, n0, k0, kt, wrow):
    """The wave's operands of columns n0 + 16 wave .. , K k0 .. k0 + kt; a wave past column n reads the last ones again."""
    lane, wave = tid % 64, tid // 64
    row = fx.min(n0 + 16 * wave, n - 16)
    if const_expr(wrow is not None):
        row = wrow(row)
    base = ((row + lane % 16) * k + k0 + lane // 16 * 8) // 2
    r = rsrc(w)
    return [
        fx.Vector(
            bo.buffer_load(
                r,
                base,
                vec_width=4,
                dtype=T.i32,
                cache_modifier=CM_NT,
                soffset_bytes=i * KM * 2,
            )
        )
        for i in range(kt // KM)
    ]


def _load(xr, src, off):
    return fx.Vector(
        bo.buffer_load(
            xr,
            src,
            vec_width=4,
            dtype=T.i32,
            cache_modifier=CM_SYS,
            soffset_bytes=off,
        )
    )


def _shot(tid, xr, ldx, bm, k0, kt, ops, xl):
    """x at once: 16 threads a row, 7 pieces each 256 B apart; then the MFMAs without a barrier between them."""
    per = THREADS // (kt // 8 // XR)
    row, l16, st = tid // (THREADS // per), tid % (THREADS // per), ip_reg.x_stride(kt)
    src = (row * ldx + k0 + l16 * 8) // 2
    dst = xl + row * st + l16 * 4
    got = [
        [_load(xr, src, t * per * ldx * 2 + i * 256) for i in range(XR)]
        for t in range(_rows(bm) // per)
    ]
    rocdl.sched_barrier(0)
    for t, pieces in enumerate(got):
        for i in range(XR):
            fx.ptr_store(pieces[i], dst + (t * per * st + i * 64))
    gpu.barrier()
    units = bm // 16
    lane, vec = tid % 64, fx.Vector.make_type(4, fx.Int32)
    acc = [fx.Vector.filled(4, 0.0, fx.Float32) for _ in range(units)]
    for i in range_constexpr(kt // KM):
        for t in range_constexpr(units):
            at = (t * 16 + lane % 16) * st + i * (KM // 2) + (lane // 16) * 4
            xb = fx.Vector(fx.ptr_load(xl + at, result_type=vec))
            acc[t] = mfma_bf16(
                ops[i].bitcast(fx.BFloat16), xb.bitcast(fx.BFloat16), acc[t]
            )
    return acc


def _stream(tid, xr, ldx, m, k0, kt, ops, xl):
    """``ip_reg.mma_stream``'s x: K steps through two LDS buffers, a barrier each."""
    ck, per, rows, st = ip_reg._stream(m)
    units, steps, xd = (m + 15) // 16, kt // ck, ip_reg._xd(m)
    row, p, lane = tid // (ck // 8), tid % (ck // 8), tid % 64
    src = (row * ldx + k0 + p * 8) // 2
    dst = xl + row * st + p * 4

    def load(j):
        return [_load(xr, src, i * per * ldx * 2 + j * ck * 2) for i in range(rows // per)]

    def store(j, v):
        for i in range(rows // per):
            fx.ptr_store(v[i], dst + ((j % 2) * rows + i * per) * st)

    vec = fx.Vector.make_type(4, fx.Int32)
    pend = {j: load(j) for j in range(min(xd, steps))}
    rocdl.sched_barrier(0)
    store(0, pend.pop(0))
    if xd < steps:
        pend[xd] = load(xd)
    gpu.barrier()
    acc = [fx.Vector.filled(4, 0.0, fx.Float32) for _ in range(units)]
    for j in range_constexpr(steps):
        for q in range_constexpr(ck // KM):
            a = ops[j * (ck // KM) + q].bitcast(fx.BFloat16)
            for t in range_constexpr(units):
                at = ((j % 2) * rows + t * 16 + lane % 16) * st
                xb = fx.Vector(
                    fx.ptr_load(
                        xl + at + q * (KM // 2) + (lane // 16) * 4, result_type=vec
                    )
                )
                acc[t] = mfma_bf16(a, xb.bitcast(fx.BFloat16), acc[t])
        rocdl.sched_barrier(0)
        if j + 1 < steps:
            store(j + 1, pend.pop(j + 1))
            if j + 1 + xd < steps:
                pend[j + 1 + xd] = load(j + 1 + xd)
            rocdl.sched_barrier(0)
            gpu.barrier()
    return acc


@flyc.jit
def _to_lds(tid, acc, bn, cl):
    lane, wave = tid % 64, tid // 64
    if wave < bn // 16:
        for t in range_constexpr(len(acc)):
            fx.ptr_store(
                acc[t],
                cl + (t * 16 + lane % 16) * (bn + 4) + wave * 16 + 4 * (lane // 16),
            )


def mma(tid, x, ldx, m, bm, bn, k0, kt, ops, xl, cl, lin):
    """The task once its x rows have landed; the finished tile goes to ``lin`` as ``mma_tile``'s. A tile of fewer than
    128 columns leaves its last waves without a part."""
    xr = rsrc(x, m * ldx * 2)  # rows past m read 0
    if const_expr(m <= ONE_SHOT):
        acc = _shot(tid, xr, ldx, bm, k0, kt, ops, xl)
    else:
        acc = _stream(tid, xr, ldx, m, k0, kt, ops, xl)
    lane, wave = tid % 64, tid // 64
    e, add = lin
    gpu.barrier()
    _to_lds(tid, acc, bn, cl)
    gpu.barrier()
    # consecutive lanes add consecutive e-element runs of a row, whole runs of ``per`` elements a wave
    per = 64 * e
    assert bm * bn % (per * WAVES) == 0 and bn % e == 0
    for i in range_constexpr(bm * bn // (per * WAVES)):
        idx = (i * WAVES + wave) * per + lane * e
        row, col = idx // bn, idx % bn
        p = cl + row * (bn + 4) + col
        if const_expr(e > 1):
            v = fx.Vector(
                fx.ptr_load(p, result_type=fx.Vector.make_type(e, fx.Float32))
            )
            add(row, col, [v[d] for d in range(e)])
        else:
            add(row, col, [fx.ptr_load(p)])
