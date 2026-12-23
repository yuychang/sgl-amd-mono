# SPDX-License-Identifier: Apache-2.0
"""in_proj of the wide launch with its weights waiting in registers (buckets of up to ``MAX_ROWS`` rows).

A task is ``tile_mma``'s on a 1 x 8 wave grid: 128 columns (a wave 16 of them) x one K slice of the rows' one tile, the
same MFMAs in the same K order, so the same partial sums bit for bit. What differs is where the operands wait:

W   Kimi-K3's tiled copy (``wfmt.tile_bf16``): what a wave-wide 16 B a lane load reads is one MFMA's operand, 1 KB in one
    piece. A task's operands are read before its x is there, while the CTA would only wait: the first ``n_lds`` of
    them into LDS, the others into registers. Row-major rows would give each load 16 pieces of 64 B, half the bandwidth.
x   the peers write it in this launch, so its loads are system-coherent (CM_SYS).
    Up to ``ONE_SHOT`` rows: the whole tile into LDS at once when it lands (one load latency, no barrier a K step).
    More rows do not fit beside the operands: K steps of ``_ck`` through two LDS buffers, ``_xd`` steps in flight.
"""

import flydsl.compiler as flyc
import flydsl.expr as fx
from flydsl.expr import const_expr, gpu, range_constexpr, rocdl
from flydsl.expr.typing import T

from sgl_amd_mono.common import buffer_ops as bo
from sgl_amd_mono.common.ops import (
    CM_NT,
    CM_SYS,
    fresh,
    mfma_bf16,
    rsrc,
    uniform,
    wait_vmem,
)
from sgl_amd_mono.common.plan import THREADS, WAVES
from sgl_amd_mono.kimi_k31.gfx950.stages.tile_mma import _shuffle

KM = 32  # K an MFMA sums
XR = 7  # 16 B x pieces a thread has in flight (one shot): a row of the K slice is 32 threads x 7
ONE_SHOT = 32
MAX_ROWS = 128
# buckets that use it: against the launch without it -4.6 us at 48 rows, -2.8 at 54, about +1 at 64 and +1.2 at 102. Past 56 rows
# in_proj CTAs have a seam row to make before they can read weights ahead, and x's LDS reads double
USE_ROWS = 54


def n_lds(m):
    """Operands of a wave (8 KB a CTA) that wait in LDS, what a CTA's 160 KB leave beside x: the registers do not hold
    all 56 (4 VGPRs each)."""
    return 4 if m <= ONE_SHOT else 13 if m <= 96 else 15


def _ck(m):
    """K a streamed step: half of it past 96 rows, whose x and sums leave fewer registers and less LDS."""
    return 128 if m <= 96 else 64


def _xd(m):
    """Streamed steps in flight: one fewer where the sixth 16-row unit's sums take their registers."""
    return 4 if m > 96 else 2 if m > 80 else 3


def _stream(m):
    """(K a step, x rows a round of threads loads of it, x rows in all, i32 words an LDS row takes)."""
    ck = _ck(m)
    per = THREADS // (ck // 8)
    return ck, per, (m + per - 1) // per * per, ck // 2 + 4


def x_stride(kt):
    """i32 words an LDS x row takes: 16 rows of one ds_read_b128 start on 16 distinct 4-bank groups."""
    return kt // 2 + 4


def _units(bm, kt):
    """16 B units of the one-shot x in LDS, its padding too, in whole waves (``_x_direct``)."""
    return (bm * (x_stride(kt) // 4) + 63) // 64 * 64


def lds_words(m, bm, kt, direct=False):
    if m <= ONE_SHOT:
        x = _units(bm, kt) * 4 if direct else bm * x_stride(kt)
    else:
        _, _, rows, st = _stream(m)
        x = 2 * rows * st
    return x, n_lds(m) * WAVES * 256


def load_w(tid, w, n, k, n0, k0, kt, wl, nl):
    """The wave's operands of columns n0 + 16 wave .. of the tiled [n, k] weight, K k0 .. k0 + kt: ``nl`` into LDS
    ``wl``, the others returned."""
    lane, wave = tid % 64, tid // 64
    rg = fx.min(n0 // 16 + wave, n // 16 - 1)
    base = (rg * (k // KM) + k0 // KM) * 256 + lane * 4  # one address: the operands are 1 KB apart
    r = rsrc(w)

    def ld(i):
        return fx.Vector(
            bo.buffer_load(
                r,
                base,
                vec_width=4,
                dtype=T.i32,
                cache_modifier=CM_NT,
                soffset_bytes=i * 1024,
            )
        )

    # (at most eight in registers at a time: they are stored before the others are issued)
    for i0 in range(0, nl, 8):
        first = [ld(i) for i in range(i0, min(i0 + 8, nl))]
        rocdl.sched_barrier(0)
        for i, v in enumerate(first):
            fx.ptr_store(v, wl + ((i0 + i) * WAVES + wave) * 256 + lane * 4)
        rocdl.sched_barrier(0)
    return [ld(i) for i in range(nl, kt // KM)]


def _operand(tid, i, ops, wl):
    nl = 56 - len(ops)
    if i >= nl:
        return ops[i - nl]
    return fx.Vector(
        fx.ptr_load(
            wl + (i * WAVES + tid // 64) * 256 + (tid % 64) * 4,
            result_type=fx.Vector.make_type(4, fx.Int32),
        )
    )


def mma_stream(tid, x, ldx, m, bm, bn, k0, kt, ops, xl, wl, cl, lin):
    """``mma`` for one row tile of more than ``ONE_SHOT`` rows: 16-row units wholly past row m are not made."""
    ck, per, rows, st = _stream(m)
    assert bn == 16 * WAVES and m <= bm and kt % ck == 0
    lane, wave = tid % 64, tid // 64
    units, steps, xd = (m + 15) // 16, kt // ck, _xd(m)
    xr = rsrc(x, m * ldx * 2)  # rows past m read 0
    row, p = tid // (ck // 8), tid % (ck // 8)
    src = (row * ldx + k0 + p * 8) // 2  # one address: the thread's rows are ``per`` apart, the steps 2 ``ck`` B

    def load(j):
        return [
            fx.Vector(
                bo.buffer_load(
                    xr,
                    src,
                    vec_width=4,
                    dtype=T.i32,
                    cache_modifier=CM_SYS,
                    soffset_bytes=i * per * ldx * 2 + j * ck * 2,
                )
            )
            for i in range(rows // per)
        ]

    def store(j, v):
        dst = xl + row * st + p * 4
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
            a = _operand(tid, j * (ck // KM) + q, ops, wl).bitcast(fx.BFloat16)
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
    _shuffle(
        tid, lane, wave, [[a] for a in acc], cl, bm, bn, bm, 16, 0, wave, 0, lin
    )


@flyc.jit
def _x_direct(tid, xr, ldx, m0, bm, k0, kt, xl):
    """The tile's x from memory straight into LDS (OPT_X_DIRECT), every load out at once: no registers to wait for. A
    wave's load fills 1 KB of LDS in lane order, so the rows' padding is filled too, with copies nothing reads."""
    unit, row = kt // 8, x_stride(kt) // 4
    n = bm * row
    # opaque: the lane math otherwise moves ahead of the wait for x, into registers the weights fill
    tid = fresh(tid)
    for i in range_constexpr((n + THREADS - 1) // THREADS):
        first = tid // 64 * 64 + THREADS * i
        if first < n:
            e = fx.min(tid + THREADS * i, n - 1)
            at = ((m0 + e // row) * ldx + k0 + fx.min(e % row, unit - 1) * 8) * 2
            dst = xl + uniform(first) * 4
            rocdl.raw_ptr_buffer_load_lds(
                xr, dst.llvm_ptr, 16, at, fx.Int32(0), 0, CM_SYS
            )
    wait_vmem()


def mma(tid, x, ldx, m, m0, bm, bn, k0, kt, ops, xl, wl, cl, lin, direct=False):
    """The task once its x rows have landed: ``ops`` = ``load_w``'s; the finished tile goes to ``lin`` as ``mma_tile``'s."""
    assert bn == 16 * WAVES and bm % 16 == 0 and bm <= ONE_SHOT
    lane, wave = tid % 64, tid // 64
    st = x_stride(kt)
    xr = rsrc(x, m * ldx * 2)  # rows past m read 0
    # a thread reads one row at a time, a 16 B piece every 512 B: the pieces share one address
    assert kt == 256 * XR and THREADS == 16 * 32
    row, l32 = tid // 32, tid % 32
    src = ((m0 + row) * ldx + k0 + l32 * 8) // 2
    dst = xl + row * st + l32 * 4
    if const_expr(direct):
        _x_direct(tid, xr, ldx, m0, bm, k0, kt, xl)
    for t in range_constexpr(0 if direct else bm // 16):
        got = [
            fx.Vector(
                bo.buffer_load(
                    xr,
                    src,
                    vec_width=4,
                    dtype=T.i32,
                    cache_modifier=CM_SYS,
                    soffset_bytes=t * 16 * ldx * 2 + i * 512,
                )
            )
            for i in range(XR)
        ]
        rocdl.sched_barrier(0)
        for i in range_constexpr(XR):
            fx.ptr_store(got[i], dst + (t * 16 * st + i * 128))
        rocdl.sched_barrier(0)
    gpu.barrier()
    acc = [fx.Vector.filled(4, 0.0, fx.Float32) for _ in range(bm // 16)]
    vec = fx.Vector.make_type(4, fx.Int32)
    for i in range_constexpr(kt // KM):
        a = _operand(tid, i, ops, wl)
        for t in range_constexpr(bm // 16):
            at = (t * 16 + lane % 16) * st + i * (KM // 2) + (lane // 16) * 4
            xb = fx.Vector(fx.ptr_load(xl + at, result_type=vec))
            acc[t] = mfma_bf16(a.bitcast(fx.BFloat16), xb.bitcast(fx.BFloat16), acc[t])
    _shuffle(
        tid, lane, wave, [[a] for a in acc], cl, bm, bn, bm, 16, 0, wave, m0, lin
    )
