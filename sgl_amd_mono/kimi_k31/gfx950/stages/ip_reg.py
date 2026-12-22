# SPDX-License-Identifier: Apache-2.0
"""in_proj of the wide launch with its weights waiting in registers (buckets of up to 32 rows).

A task is ``tile_mma``'s on a 1 x 8 wave grid: 128 columns (a wave 16 of them) x one K slice of the rows' one tile, the
same MFMAs in the same K order, so the same partial sums bit for bit. What differs is where the operands wait:

W   Kimi-K3's tiled copy (``wfmt.tile_bf16``): what a wave-wide 16 B a lane load reads is one MFMA's operand, 1 KB in one
    piece. A task's operands are read before its x is there, while the CTA would only wait: the first ``NL`` of them
    into LDS, the others into registers. Row-major rows would give each load 16 pieces of 64 B, half the bandwidth.
x   the whole tile into LDS at once when it lands (one load latency), not a K step at a time behind a barrier each.
"""

import flydsl.expr as fx
from aiter.ops.flydsl.kernels import buffer_ops as bo
from flydsl.expr import gpu, range_constexpr, rocdl
from flydsl.expr.typing import T

from sgl_amd_mono.common.ops import CM_NT, mfma_bf16, rsrc
from sgl_amd_mono.common.plan import THREADS, WAVES
from sgl_amd_mono.kimi_k31.gfx950.stages.tile_mma import _shuffle

KM = 32  # K an MFMA sums
NL = 4  # operands of a wave that wait in LDS (the registers do not hold them all: 4 VGPRs each)
XR = 7  # 16 B x pieces a thread has in flight: a row of the K slice is 32 threads x 7
MAX_ROWS = 32  # the x tile and the LDS operands fit in a CTA's 160 KB


def x_stride(kt):
    """i32 words an LDS x row takes: 16 rows of one ds_read_b128 start on 16 distinct 4-bank groups."""
    return kt // 2 + 4


def lds_words(bm, kt):
    return bm * x_stride(kt), NL * WAVES * 256


def load_w(tid, w, n, k, n0, k0, kt, wl):
    """The wave's operands of columns n0 + 16 wave .. of the tiled [n, k] weight, K k0 .. k0 + kt: ``NL`` into LDS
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

    first = [ld(i) for i in range(NL)]
    rocdl.sched_barrier(0)
    for i in range_constexpr(NL):
        fx.ptr_store(first[i], wl + (i * WAVES + wave) * 256 + lane * 4)
    rocdl.sched_barrier(0)
    return [ld(i) for i in range(NL, kt // KM)]


def mma(tid, x, ldx, m, m0, bm, bn, k0, kt, ops, xl, wl, cl, lin):
    """The task once its x rows have landed: ``ops`` = ``load_w``'s; the finished tile goes to ``lin`` as ``mma_tile``'s."""
    assert bn == 16 * WAVES and bm % 16 == 0 and bm <= MAX_ROWS
    lane, wave = tid % 64, tid // 64
    st = x_stride(kt)
    xr = rsrc(x, m * ldx * 2)  # rows past m read 0
    # a thread reads one row at a time, a 16 B piece every 512 B: the pieces share one address
    assert kt == 256 * XR and THREADS == 16 * 32
    row, l32 = tid // 32, tid % 32
    src = ((m0 + row) * ldx + k0 + l32 * 8) // 2
    dst = xl + row * st + l32 * 4
    for t in range_constexpr(bm // 16):
        got = [
            fx.Vector(
                bo.buffer_load(
                    xr,
                    src,
                    vec_width=4,
                    dtype=T.i32,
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
        if i < NL:
            a = fx.Vector(
                fx.ptr_load(wl + (i * WAVES + wave) * 256 + lane * 4, result_type=vec)
            )
        else:
            a = ops[i - NL]
        for t in range_constexpr(bm // 16):
            at = (t * 16 + lane % 16) * st + i * (KM // 2) + (lane // 16) * 4
            xb = fx.Vector(fx.ptr_load(xl + at, result_type=vec))
            acc[t] = mfma_bf16(a.bitcast(fx.BFloat16), xb.bitcast(fx.BFloat16), acc[t])
    _shuffle(
        tid, lane, wave, [[a] for a in acc], cl, bm, bn, bm, 16, 0, wave, m0, lin
    )
