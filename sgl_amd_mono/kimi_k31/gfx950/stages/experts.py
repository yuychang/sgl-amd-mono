# SPDX-License-Identifier: Apache-2.0
"""The routed experts' two tiles: gate/up with SiTU to an MXFP8 intermediate, and down with the weighted sum.

Rows come sorted by expert in blocks of ``BM`` (``moe_front.sort_layout`` "aux16"): a block has one expert, and
rows past an expert's last are padding that no output takes. A tile is one block times a range of output columns:

``gate_up_tile``  x [BM, LAT] bf16, quantized in LDS to FP8 with an e8m0 scale per 32 columns, times W13 (MXFP4)
                  -> gate and up, SiTU -> FP8 [BM, 64 columns of the intermediate] and its scales, written through.
``down_tile``     the block's intermediate times W2 (MXFP4), each row times its routing weight -> bf16 atomic adds
                  into its token's row of the output, which something zeroed before.

Between them a block's ready counter: every gate/up tile adds one once its stores are out, a down tile polls it
(``wait_ready``) before its first load of the intermediate. The two tiles know nothing of the grid, so any launch
whose workgroups have ``TILE_THREADS`` threads can run them as stages.

Weights and scales are read in the layout SGLang loads them in (AITER's ``shuffle_weight`` / ``shuffle_scale``).
"""

import math

import flydsl.compiler as flyc
import flydsl.expr as fx
from flydsl._mlir.dialects import llvm
from flydsl.expr import const_expr, gpu
from flydsl.expr import math as fmath
from flydsl.expr import range_constexpr, rocdl
from flydsl.expr.typing import (
    BFloat16,
    Float4E2M1FN,
    Float8E4M3FN,
    Float32,
    Int32,
    T,
    Vector,
    as_ir_value,
)

from sgl_amd_mono.common import buffer_ops as bo
from sgl_amd_mono.common.ops import CM_DEV, CM_NT, clock

E, LAT, INTER = 896, 3584, 384  # experts; latent columns; a rank's intermediate columns
BM = 16  # rows of a block
TILE_THREADS = 256
NXCD = 8

BN1, BK1 = 128, 256  # gate/up tile: weight rows (64 gate, 64 up), columns of a K step
N1 = 2 * INTER // BN1  # gate/up tiles a block
STEPS1, DEPTH1 = LAT // BK1, 2  # K steps; weight tiles in flight
SLOTS1 = DEPTH1 + 1  # x tiles in LDS
X_BYTES = SLOTS1 * BM * BK1
ACC_COLS = BN1 + 4  # an accumulator row in LDS, padded against bank conflicts
LDS1 = max(X_BYTES + STEPS1 * 256, BM * ACC_COLS * 4)

WS_WORDS = 2 * INTER // 32 * 896  # an expert's e8m0 words: 896 for 32 weight rows

BN2, BK2 = 256, 128  # down tile: output columns, intermediate columns of a K step
N2 = LAT // BN2  # down tiles a block
STEPS2 = INTER // BK2
LDS2 = max(STEPS2 * BM * BK2, BM * BN2 * 2)

SITU_BETA, SITU_LINEAR_BETA = 4.0, 25.0
FP8_MAX = 448.0
LOG2E = 1.4426950408889634

# sc0 | sc1: the intermediate goes through to memory, for down tiles on other XCDs. They load it past their own
# L1 and L2 (CM_DEV): a 128 B line has two gate/up tiles as writers, so a cached copy may hold only one's half.
WRITE_THROUGH = 0x11

READY_PERIOD = 1 << 16
READY_STRIDE = 32  # int32s between two blocks' counters: one 128 B line each
# A down tile waits only for gate/up tiles of its own launch on its own GPU, well under a millisecond.
WAIT_TICKS = 5 * 100_000_000
WAIT_CHECK_POLLS = 64  # polls between two looks at the clock; a power of two


def _udiv(x, d):
    return Int32(fx.Uint32(x) // fx.Uint32(d))


def _umod(x, d):
    return Int32(fx.Uint32(x) % fx.Uint32(d))


def _raw(v):
    return as_ir_value(v)


def _global(addr, elem_ty, align=4):
    return fx.inttoptr(
        fx.PointerType.get(elem_ty, fx.AddressSpace.Global, align), fx.Int64(addr)
    )


def _shared(base, elem_ty, align=4, byte_offset=None):
    ptr_ty = fx.PointerType.get(elem_ty, fx.AddressSpace.Shared, align)
    if byte_offset is not None:
        byte_ty = fx.PointerType.get(T.i8, fx.AddressSpace.Shared, align)
        return fx.recast_iter(
            ptr_ty, fx.add_offset(fx.inttoptr(byte_ty, Int32(base)), byte_offset)
        )
    return fx.inttoptr(ptr_ty, Int32(base))


def _shared_vec(base, byte_offset, width, elem, align):
    ptr = _shared(base, elem.ir_type, align, byte_offset)
    return Vector(fx.ptr_load(ptr, result_type=Vector.make_type(width, elem)))


def _rsrc(addr, nbytes):
    return bo.create_buffer_resource_from_addr(fx.Int64(addr), num_records_bytes=nbytes)


def _row1(n):
    return fx.make_layout(n, 1)


def _i32_buffer(ptr, nbytes, width):
    """The i32s at ``ptr`` as a bounded buffer in pieces of ``width`` words."""
    n = fx.Int64(nbytes)
    view = fx.Tensor(fx.make_view(ptr, _row1(n // 4)))
    return fx.logical_divide(
        fx.rocdl.make_buffer_tensor(view, max_size=False, num_records_bytes=n),
        _row1(width),
    )


def _elem_buffer(ptr):
    """An unbounded buffer over ``ptr``, indexed by element."""
    view = fx.Tensor(fx.make_view(ptr, fx.make_layout((1, 1), (1, 1))))
    return fx.rocdl.make_buffer_tensor(view, max_size=True)


def _copy_reg(atom, src, width, elem, **kw):
    r = fx.make_rmem_tensor(_row1(width), elem)
    fx.copy(atom, src, r, **kw)
    return r


def _load1(atom, buf, index, elem):
    r = fx.make_rmem_tensor(1, elem)
    fx.copy(atom, buf[None, index], r)
    return r.load()[0]


def _store1(tiles, index, value, elem):
    atom = fx.make_copy_atom(fx.UniversalCopy(elem.width), elem)
    r = fx.make_rmem_tensor(_row1(1), elem)
    r.store(Vector.from_elements([value], elem))
    fx.copy(atom, r, fx.slice(tiles, (None, index)))


def _mma_atoms():
    """The scaled 16 x 16 x 128 MFMA (FP8 a, FP4 b) for every scale byte pair."""
    return {
        (a, b): fx.make_mma_atom(
            fx.rocdl.cdna4.MFMA_Scale(
                16, 16, 128, Float8E4M3FN, Float4E2M1FN, opsel_a=a, opsel_b=b
            )
        )
        for a in range(4)
        for b in range(4)
    }


def _umax(a, b):
    return (fx.Uint32(a) > fx.Uint32(b)).select(a, b)


def _dpp(v, ctrl):
    v = Int32(v).ir_value()
    return Int32(fx.rocdl.update_dpp(Int32.ir_type, v, v, ctrl, 0xF, 0xF, True))


def _e8m0(amax):
    """The scale code of a block with largest magnitude ``amax``: the least power of two it fits FP8 with."""
    w = (amax * Float32(1.0 / FP8_MAX)).bitcast(Int32)
    code = (w + Int32(0x7FFFFF)).shrui(Int32(23)) & Int32(0xFF)
    return (fx.Uint32(code) < 254).select(code, Int32(254))


def _situ(gates, ups):
    """beta tanh(g / beta) sigmoid(g) * linear_beta tanh(u / linear_beta), over one reciprocal a pair. exp2(-|g|)
    keeps the denominator in [1, 8], so a very negative gate's result is not flushed before the scaling."""
    scale = Float32(SITU_BETA * SITU_LINEAR_BETA)
    k_gate = Float32(-2.0 * LOG2E / SITU_BETA)
    k_up = Float32(-2.0 * LOG2E / SITU_LINEAR_BETA)
    k_sig, zero, one = Float32(-LOG2E), Float32(0.0), Float32(1.0)
    sign = Int32(-0x80000000)
    mags = [fmath.absf(g) for g in gates]
    tg = [fx.exp2(a * k_gate, fastmath="afn") for a in mags]
    tu = [fx.exp2(fmath.absf(u) * k_up, fastmath="afn") for u in ups]
    sg = [fx.exp2(a * k_sig, fastmath="afn") for a in mags]
    rcp = [
        Float32(fx.rocdl.rcp(T.f32, _raw((one + a) * (one + b) * (one + c))))
        for a, b, c in zip(tg, tu, sg)
    ]
    out = []
    for g, u, a, b, c, r in zip(gates, ups, tg, tu, sg, rcp):
        num = (g >= zero).select(one, c)
        mag = (scale * num) * (one - a) * (one - b) * r
        flip = (g.bitcast(Int32) ^ u.bitcast(Int32)) & sign
        out.append((mag.bitcast(Int32) ^ flip).bitcast(Float32))
    return out


# ---- which tile a launch slot takes


def xcd_share(tiles):
    """(tiles // NXCD, tiles % NXCD)."""
    return _udiv(tiles, NXCD), _umod(tiles, NXCD)


def gate_up_slot(slot, blocks, share, group):
    """The gate/up tile (block x N1 + column tile) of launch slot ``slot`` < blocks x N1. The hardware deals slots
    to the XCDs in turn: an XCD gets a contiguous run of tiles, ``group`` blocks at a time, column tile by column tile.
    ``share``: ``xcd_share`` of the blocks x N1 tiles.
    """
    q, r = share
    xcd = _umod(slot, NXCD)
    unit = xcd * q + (xcd < r).select(xcd, r) + _udiv(slot, NXCD)
    n = Int32(group * N1)
    g = unit // n
    first = g * Int32(group)
    left = blocks - first
    size = (left < Int32(group)).select(left, Int32(group))
    i = unit % n
    block, ncol = first + (i % size), i // size
    return block * Int32(N1) + ncol


def down_slot(slot, blocks):
    """(block, column tile) of down slot ``slot`` < blocks x N2, in the same XCD order as the gate/up tiles: the blocks
    an XCD finishes first are the ones its down tiles wait for, their rows still in its L2.
    """
    xcd = _umod(slot, NXCD)
    q, r = xcd_share(blocks * Int32(N2))
    unit = xcd * q + (xcd < r).select(xcd, r) + _udiv(slot, NXCD)
    block = _udiv(unit, N2)
    return block, unit - block * Int32(N2)


# ---- ready counters: int32 a block, READY_STRIDE apart. A launch adds READY_PERIOD to each active block's (N1 gate/up
# tiles, then a top-up from the N2 down tiles), so the low bits are 0 again at the next launch and nothing resets
# them. Two launches on one buffer must not overlap.


def ready_at(ready, block):
    return ready + fx.Int64(block) * fx.Int64(READY_STRIDE * 4)


def _count(addr, n):
    ptr = _global(addr, T.i32)
    fx.atomic_add(ptr, Int32(n), syncscope=fx.rocdl.SyncScope.AgentOneAs)


def _polled(addr):
    v = fx.generic_load(
        _global(addr, T.i32),
        volatile=True,
        memory_order=fx.AtomicOrdering.Monotonic,
        syncscope=fx.rocdl.SyncScope.AgentOneAs,
    )
    return Int32(v) & Int32(READY_PERIOD - 1)


@flyc.jit
def wait_ready(addr):
    """Every lane polls until the block's N1 gate/up tiles are in; past ``WAIT_TICKS`` the launch traps."""
    start = clock()
    polls = Int32(0)
    cur = _polled(addr)
    while cur < Int32(N1):
        rocdl.s_sleep(1)
        polls = polls + Int32(1)
        if (polls & Int32(WAIT_CHECK_POLLS - 1)) == Int32(0):
            if clock() - start > fx.Int64(WAIT_TICKS):
                llvm.InlineAsmOp(None, [], "s_trap 2", "", has_side_effects=True)
        cur = _polled(addr)
    return cur


@flyc.jit
def gate_up_done(tid, ready, tile):
    """After a gate/up tile: its stores out, then its block's counter."""
    rocdl.s_waitcnt(vmcnt=0, lgkmcnt=0)
    gpu.barrier()
    if tid == Int32(0):
        block = tile // Int32(N1)
        _count(ready_at(ready, block), Int32(1))


def top_up(ncol):
    """What down tile ``ncol`` of a block adds to its counter: together with the gate/up tiles READY_PERIOD."""
    return (ncol == Int32(0)).select(Int32(READY_PERIOD - N1 - (N2 - 1)), Int32(1))


@flyc.jit
def down_done(tid, addr, n):
    """After a down tile: ``top_up``, once no wave of the tile polls any more."""
    gpu.barrier()
    if tid == Int32(0):
        _count(addr, n)


# ---- gate/up


def _expand_scale(resource, offset):
    encoded = bo.buffer_load(
        resource, offset, vec_width=1, dtype=T.i16, cache_modifier=CM_NT
    )
    packed = Int32(fx.Uint16(encoded))
    spread = packed | (packed << Int32(12))
    return (spread & Int32(0x0F0F0F0F)) | Int32(0x70707070)


@flyc.jit
def gate_up_tile(
    lds,
    x,
    x_stride,
    rows,
    w13,
    w13_scale,
    eids,
    row_of,
    out,
    out_scale,
    blocks,
    tile,
    lane,
    wave,
    ahead,
    packed_scales,
):
    """Gate/up tile ``tile`` (``gate_up_slot``) of a launch with ``rows`` token rows and ``blocks`` blocks.

    ``lds``: ``LDS1`` bytes. ``x`` bf16 [rows, LAT], ``x_stride`` bytes a row; ``row_of`` int32: a sorted row's token
    row, ``rows`` for padding (reads past x's bound: zeros). ``out`` FP8 [sorted rows, INTER], ``out_scale`` its e8m0
    codes, both written through. ``ahead``: x a K step ahead of its quantization (one more tile in registers).
    """
    # wave // 4 is 0 (a tile has four waves); the arithmetic stays as in AITER's tile, whose machine code this keeps
    wave_n, wave_k = wave % Int32(4), wave // Int32(4)
    x_base = wave_k * Int32(X_BYTES)
    ncol = tile % Int32(N1)
    block = tile // Int32(N1)
    e = rocdl.readfirstlane(T.i32, _raw(_global(eids, T.i32)[block]))
    row0 = block * Int32(BM)
    quad16, lane16 = lane // Int32(16), lane % Int32(16)
    one, four = _row1(1), _row1(4)

    w_tiles = _i32_buffer(_global(w13, T.i32), E * 2 * INTER * LAT // 2, 4)
    e_row = e * Int32(2 * INTER)
    w_atom = fx.make_copy_atom(fx.rocdl.BufferCopy128b(CM_NT), Int32)
    ws_tiles = _i32_buffer(_global(w13_scale, T.i32), E * WS_WORDS * 4, 1)
    ws_atom = fx.make_copy_atom(fx.rocdl.BufferCopy32b(), Int32)
    x = _global(x, T.i32)
    x_bytes = fx.Int64((rows - Int32(1)) * x_stride + Int32(LAT * 2))
    x_tiles = _i32_buffer(x, x_bytes, 4)
    x_atom = fx.make_copy_atom(fx.rocdl.BufferCopy128b(), Int32)
    row_in = wave_n * Int32(4) + quad16
    at = row0 + row_in
    token = _global(row_of, T.i32)[at]

    w_base = []
    for j in range_constexpr(2):
        col = ncol * Int32(BN1) + wave_n * Int32(32) + Int32(j * 16)
        v = (e_row + col) * Int32(LAT // 2)
        w_base.append(rocdl.readfirstlane(T.i32, v))
    pair = ncol * Int32(4) + wave_n * Int32(2) // Int32(2)
    base = (e * Int32(WS_WORDS) + pair * Int32(896)) * Int32(4)
    ws_base = rocdl.readfirstlane(T.i32, base)
    ws_base_hi = ws_base + Int32(4096)
    if const_expr(packed_scales):
        compact_gate = _rsrc(w13_scale, E * WS_WORDS * 2)

    atoms = _mma_atoms()
    acc = [fx.make_rmem_tensor(four, Float32) for _ in range(2)]
    for j in range_constexpr(2):
        acc[j].store(fx.full(4, 0.0, Float32))
    w = [[[None, None] for _ in range(2)] for _ in range(DEPTH1)]
    ws = [None] * DEPTH1

    x_lds = fx.make_view(fx.recast_iter(Int32, lds), _row1(X_BYTES // 4))
    x_lds4, x_lds1 = fx.logical_divide(x_lds, four), fx.logical_divide(x_lds, one)
    lds_atom4 = fx.make_copy_atom(fx.UniversalCopy128b(), Int32)
    lds_atom1 = fx.make_copy_atom(fx.UniversalCopy32b(), Int32)
    s_lds = fx.make_view(
        fx.recast_iter(Int32, fx.add_offset(lds, X_BYTES)), _row1(STEPS1 * 64)
    )
    s_lds1 = fx.logical_divide(s_lds, one)

    def x_from_lds(slot):
        mask = (lane16 & Int32(14)) << Int32(3)
        a = []
        for k in range_constexpr(2):
            at = Int32(k * 128)
            lo_col = (quad16 * Int32(16) + at) ^ mask
            hi_col = (quad16 * Int32(16) + at + Int32(64)) ^ mask
            off = x_base + Int32(slot * BM * BK1) + (lane16 + Int32(0)) * Int32(BK1)
            lo, hi = (
                Vector(
                    fx.memref_load_vec(
                        _copy_reg(
                            lds_atom4,
                            fx.slice(x_lds4, (None, (off + c) // Int32(16))),
                            4,
                            Int32,
                        )
                    )
                )
                for c in (lo_col, hi_col)
            )
            t = fx.make_rmem_tensor(_row1(8), Int32)
            t.store(lo.shuffle(hi, list(range(8))))
            a.append(t)
        return a

    def x_scale_from_lds(step):
        i = Int32(0) + Int32(step * 64) + quad16 * Int32(16) + lane16
        r = _copy_reg(lds_atom1, fx.slice(s_lds1, (None, i)), 1, Int32)
        return _raw(r.load()[0])

    lib = lane & Int32(3)
    group = (lane >> Int32(2)) & Int32(3)

    def x_load(half, step):
        """16 B of the wave's rows: half ``half`` of K step ``step``."""
        v = token * x_stride + group * Int32(64) + lib * Int32(16)
        s = rocdl.readfirstlane(T.i32, Int32(step * 512 + half * 256))
        src = fx.slice(x_tiles, (None, v // Int32(16)))
        return _copy_reg(x_atom, src, 4, Int32, soffset=s // Int32(4)).load()

    def x_quant(halves, slot, codes):
        """Halves [(half, words)] -> FP8 in LDS slot ``slot``; their scale codes into ``codes``, a byte each."""

        def as_u16(v):
            return Vector.from_elements([v], Int32).bitcast(fx.Uint16)

        def pkmax(a, b):
            return fx.max(as_u16(a), as_u16(b)).bitcast(Int32)[0]

        def amax(h):
            m = [h[j] & Int32(0x7FFF7FFF) for j in range_constexpr(4)]
            m01 = pkmax(m[0], m[1])
            m23 = pkmax(m[2], m[3])
            mm = pkmax(m01, m23)
            lo = mm & Int32(0xFFFF)
            return _umax(lo, mm.shrui(Int32(16)) & Int32(0xFFFF))

        def bf2(word):
            return _raw(Vector.from_elements([word], Int32).bitcast(BFloat16))

        words = [[h[j] for j in range_constexpr(4)] for _, h in halves]
        a = [amax(h) for h in words]
        for ctrl in (0xB1, 0x4E):  # over the four lanes of the 32 columns
            s = [_dpp(v, ctrl) for v in a]
            a = [_umax(v, t) for v, t in zip(a, s)]
        code = [_e8m0(((Int32(v) & 0xFFFF) << 16).bitcast(Float32)) for v in a]
        for (half, _), h, c in zip(halves, words, code):
            q = _raw((c << Int32(23)).bitcast(Float32))
            r = Int32(0) + row_in
            mask = (r & Int32(14)) << Int32(3)
            row = x_base + Int32(slot * BM * BK1) + r * Int32(BK1)
            col = Int32(half * 128) + group * Int32(32) + (lib >> Int32(1)) * Int32(16)
            off = row + (col ^ mask) + (lib & Int32(1)) * Int32(8)
            ty, zero = Vector.make_type(2, fx.Int16), fx.full(2, 0, fx.Int16)
            packed = []
            for i in (0, 2):
                p = rocdl.cvt_scalef32_pk_fp8_bf16(ty, zero, bf2(h[i]), q, 0)
                packed.append(
                    rocdl.cvt_scalef32_pk_fp8_bf16(ty, p, bf2(h[i + 1]), q, 1)
                )
            for i in range_constexpr(2):
                at = (off if i == 0 else off + Int32(4)) // Int32(4)
                _store1(x_lds1, at, Vector(packed[i]).bitcast(Int32)[0], Int32)
            codes = codes | (c << Int32(half * 2 * 8))
        return codes

    def x_scale_to_lds(step, codes):
        off = Int32(step * 256) + (group * Int32(16) + row_in) * Int32(4)
        _store1(s_lds1, off // Int32(4), codes, Int32)

    def w_load(slot, step, j):
        v = quad16 * Int32(256) + lane16 * Int32(16) + Int32(step * 2048)
        for half in range_constexpr(2):
            src = fx.slice(w_tiles, (None, (v + Int32(half * 1024)) // Int32(16)))
            w[slot][j][half] = _copy_reg(
                w_atom, src, 4, Int32, soffset=w_base[j] // Int32(4)
            )

    def w_scale_load(slot, step):
        if const_expr(packed_scales):
            offset = e * Int32(WS_WORDS) + pair * Int32(896) + Int32(step * 64) + lane
            ws[slot] = _expand_scale(compact_gate, offset)
        else:
            v = (quad16 * Int32(16) + lane16) * Int32(4)
            hi = step // 16
            src = fx.slice(
                ws_tiles, (None, (v + Int32((step - hi * 16) * 256)) // Int32(4))
            )
            s = ws_base if hi == 0 else ws_base_hi
            ws[slot] = _copy_reg(ws_atom, src, 1, Int32, soffset=s // Int32(4)).load()[0]

    def mma(slot, a, a_scale, j):
        for k in range_constexpr(2):
            fx.gemm(
                atoms[(2 * k, 2 * k + j)],
                acc[j],
                a[k],
                w[slot][j][k],
                acc[j],
                scale_a=a_scale,
                scale_b=ws[slot],
            )

    nxt = None
    if const_expr(ahead):
        nxt = (x_load(0, 0), x_load(1, 0))
    for s in range_constexpr(DEPTH1):
        codes = Int32(0)
        if const_expr(ahead):
            h0, h1 = nxt
            nxt = (x_load(0, s + 1), x_load(1, s + 1))
        else:
            h0 = x_load(0, s)
        codes = x_quant([(0, h0)], s, codes)
        w_load(s, s, 0)
        w_load(s, s, 1)
        if const_expr(not ahead):
            h1 = x_load(1, s)
        codes = x_quant([(1, h1)], s, codes)
        x_scale_to_lds(s, codes)
        w_scale_load(s, s)

    for i in range_constexpr(STEPS1 - DEPTH1):
        step, slot = DEPTH1 + i, i % DEPTH1
        if const_expr(ahead):
            h0, h1 = nxt
            if const_expr(i + 1 < STEPS1 - DEPTH1):
                nxt = (x_load(0, step + 1), x_load(1, step + 1))
        gpu.barrier()
        a = x_from_lds(i % SLOTS1)
        a_scale = x_scale_from_lds(i)
        if const_expr(not ahead):
            h0, h1 = x_load(0, step), x_load(1, step)
            rocdl.sched_barrier(0)
        for j in range_constexpr(2):
            rocdl.sched_barrier(0)
            rocdl.s_setprio(1)
            mma(slot, a, a_scale, j)
            rocdl.s_setprio(0)
            rocdl.sched_barrier(0)
            w_load(slot, step, j)
            rocdl.sched_barrier(0)
        w_scale_load(slot, step)
        codes = x_quant([(0, h0), (1, h1)], step % SLOTS1, Int32(0))
        x_scale_to_lds(step, codes)

    for i in range_constexpr(DEPTH1):
        step = STEPS1 - DEPTH1 + i
        gpu.barrier()
        a = x_from_lds(step % SLOTS1)
        a_scale = x_scale_from_lds(step)
        for j in range_constexpr(2):
            mma(step % DEPTH1, a, a_scale, j)
    gpu.barrier()

    # the accumulators through LDS: gate and up of one output column onto one lane
    acc_atom = fx.make_copy_atom(fx.UniversalCopy32b(), Float32)
    acc_lds = fx.logical_divide(
        fx.make_view(fx.recast_iter(Float32, lds), _row1(BM * ACC_COLS)), one
    )

    t = wave_n * Int32(64) + lane
    row, nlane = t // Int32(16), t % Int32(16)
    grp, kk = nlane // Int32(4), nlane % Int32(4)
    row4 = quad16 * Int32(4)
    for j in range_constexpr(2):
        col = wave_n * Int32(16) + Int32(0) + lane16
        col = Int32(64) + col if j == 1 else col
        v = Vector(fx.memref_load_vec(acc[j]))
        for i in range_constexpr(4):
            r4 = row4 + Int32(i)
            at = wave_k * Int32(BM * ACC_COLS) + _acc_at(r4, col)
            r = fx.make_rmem_tensor(one, Float32)
            r.store(Vector.from_elements([v[i]], Float32))
            fx.copy(acc_atom, r, fx.slice(acc_lds, (None, at)))
    gpu.barrier()

    if wave_k == Int32(0):
        if grp < Int32(2):  # 64 output columns: half the lanes
            rows_out = out + fx.Int64(row0) * fx.Int64(INTER)
            code = _inter_out(acc_atom, acc_lds, rows_out, row, grp, kk, ncol)
            _inter_scale_out(out_scale, code, block, row, grp, kk, ncol)


def _acc_at(row, col):
    return Int32(fx.Int64(row) * ACC_COLS + fx.Int64(col))


def _inter_out(acc_atom, acc_lds, out, row, grp, kk, ncol):
    """SiTU and the FP8 quantization of eight columns a lane; returns the scale code of the lane's 32 columns."""
    out = _rsrc(out, BM * INTER)

    def acc_load(col):
        r = _copy_reg(
            acc_atom, fx.slice(acc_lds, (None, _acc_at(row, col))), 1, Float32
        )
        return r.load()[0]

    gates, ups = [None] * 8, [None] * 8
    for i in range_constexpr(8):
        col = Int32(8) * kk + Int32(i)
        gate = grp * Int32(32) + col
        up = Int32(64) + gate
        gates[i], ups[i] = acc_load(gate), acc_load(up)
    v = [r.to(BFloat16).to(Float32) for r in _situ(gates, ups)]
    top = fmath.absf(v[0])
    for i in range_constexpr(1, 8):
        top = top.maximumf(fmath.absf(v[i]))
    m = top.bitcast(Int32)
    for ctrl in (0xB1, 0x4E):
        m = _umax(m, _dpp(m, ctrl))
    code = _e8m0(m.bitcast(Float32))
    q = _raw((code << Int32(23)).bitcast(Float32))
    ty, zero = Vector.make_type(2, fx.Int16), fx.full(2, 0, fx.Int16)
    words = []
    for i in (0, 4):
        p = zero
        for h in range_constexpr(2):
            a, b = _raw(v[i + 2 * h]), _raw(v[i + 2 * h + 1])
            p = rocdl.cvt_scalef32_pk_fp8_f32(ty, p, a, b, q, h)
        words.append(p)
    words = [Vector(p).bitcast(Int32)[0] for p in words]
    at = row * Int32(INTER)
    col = ncol * Int32(64) + grp * Int32(32) + kk * Int32(8)
    bo.buffer_store(
        Vector.from_elements(words, Int32),
        out,
        at + col,
        cache_modifier=WRITE_THROUGH,
        offset_is_bytes=True,
    )
    return code


@flyc.jit
def _inter_scale_out(out, code, block, row, grp, kk, ncol):
    """A 32-column group's scale code, from the group's first lane: byte pairs [block, 256 columns, 64 columns, row, 2]."""
    if kk == Int32(0):
        piece = ncol >> Int32(2)
        quarter = (ncol * Int32(2) + grp) & Int32(3)
        half = (ncol >> Int32(1)) & Int32(1)
        i = Int32(
            fx.Int64(block) * 128
            + fx.Int64(piece) * 64
            + fx.Int64(quarter) * 16
            + fx.Int64(row)
        )
        two = code | (code << Int32(8))
        bo.buffer_store(
            Vector.from_elements([two], fx.Int16)[0],
            _rsrc(out, 1 << 30),
            (i * Int32(2) + half) * Int32(2),
            cache_modifier=WRITE_THROUGH,
            offset_is_bytes=True,
        )


# ---- down


@flyc.jit
def down_tile(
    lds,
    inter,
    inter_scale,
    w2,
    w2_scale,
    eids,
    ids,
    weights,
    out,
    block,
    ncol,
    lane,
    wave,
    rows,
    max_blocks,
    k,
    n,
    active,
    small,
    packed_scales,
):
    """Down tile (``block``, ``ncol``) of ``down_slot``, its block's gate/up tiles in (``wait_ready``).

    ``lds``: address of ``LDS2`` bytes, 16-aligned. ``ids`` int32, ``weights`` f32: a sorted row's (slot << 24) |
    token row and its routing weight. ``out`` bf16 [rows, LAT]. ``k`` and ``n``: INTER and LAT as launch arguments.
    """
    if const_expr(small):
        k, n = Int32(INTER), Int32(LAT)
    inter_bytes = fx.Int64(max_blocks) * fx.Int64(BM) * fx.Int64(_udiv(k, 1))
    row0 = block * Int32(BM)
    for step in range_constexpr(STEPS2):
        _inter_to_lds(lds, inter, inter_bytes, step, row0, lane, wave, _udiv(k, 1), active)
    rocdl.sched_barrier(0)

    k = Int32(k)
    chunk_words = _udiv(k + 255, Int32(256)) * Int32(
        64
    )  # a block's scales, 256 columns
    n = Int32(n)
    expert_words = _udiv(n, Int32(32)) * chunk_words
    w_words = _udiv(k, Int32(8))
    row0 = block * BM
    e = rocdl.readfirstlane(T.i32, _raw(_global(eids, T.i32)[block]))
    quad16, lane16 = lane // 16, lane % 16
    atoms = _mma_atoms()
    a = fx.make_rmem_tensor(8, Int32)

    def a_from_lds(slot):
        row = Int32(slot * (BM * BK2)) + (lane16 + 0) * BK2
        mask = (lane16 & 7) << 4
        col = quad16 * 16 + 0
        lo_col, hi_col = col ^ mask, (col + 64) ^ mask
        lo = _shared_vec(lds, row + lo_col, 2, fx.Int64, 16)
        hi = _shared_vec(lds, row + hi_col, 2, fx.Int64, 16)
        a.store(
            Vector.from_elements([lo[0], lo[1], hi[0], hi[1]], fx.Int64).bitcast(Int32)
        )

    s_atom = fx.make_copy_atom(fx.rocdl.BufferCopy32b(0), 32)
    as_atom = fx.make_copy_atom(fx.rocdl.BufferCopy32b(CM_DEV), 32)
    a_bytes = fx.Int64(max_blocks) * fx.Int64(Int32(1) * chunk_words * Int32(4))
    a_base = (block + Int32(0)) * chunk_words
    a_scales = _scale_view(inter_scale, a_base, a_bytes - fx.Int64(a_base) * 4)
    s_frag = a_scales[0, 0, 0, None]
    w_atom = fx.make_copy_atom(fx.rocdl.BufferCopy128b(CM_NT), 32)
    w_views = []
    for j in range_constexpr(4):
        col = ncol * BN2 + wave * 64 + j * 16
        w_views.append(_w2_view(w2, e * n + col, w_words))
    pair0 = ncol * 8 + wave * 2
    w_scales = [
        _scale_view(w2_scale, e * expert_words + (pair0 + i) * chunk_words)
        for i in range_constexpr(2)
    ]
    w_frag = w_views[0][0, 0, 0, 0, None]

    def w_load(dst, step):
        for j in range_constexpr(4):
            src = w_views[j][quad16, lane16, Int32(step), 0, None]
            fx.copy(w_atom, src, dst[j])

    if const_expr(packed_scales):
        compact_down = _rsrc(w2_scale, E * LAT * 8)

    def scales_load(chunk):
        at = _udiv(Int32(chunk * 2), Int32(2))
        for i in range_constexpr(2):
            if const_expr(packed_scales):
                offset = (
                    e * expert_words
                    + (pair0 + Int32(i)) * chunk_words
                    + at * Int32(64)
                    + lane
                )
                decoded = _expand_scale(compact_down, offset)
                ws[chunk][i].store(Vector.from_elements([decoded], Int32))
            else:
                fx.copy(s_atom, w_scales[i][quad16, lane16, at, None], ws[chunk][i])
        s = fx.make_fragment_like(s_frag)
        at = _udiv(Int32(chunk * 2), Int32(2))
        fx.copy(as_atom, a_scales[quad16, lane16, at, None], s)
        as_[chunk].store(Vector.from_elements([Vector(s.load())[0]], Int32))

    acc = [fx.make_rmem_tensor(4, Float32) for _ in range_constexpr(4)]
    for j in range_constexpr(4):
        acc[j].store(fx.full(4, 0.0, Float32))
    mlane = Int32(gpu.thread_id("x")) // 32
    ids = _global(ids, T.i32)
    weight = _elem_buffer(_global(weights, T.f32))
    out = _global(out, T.bf16)
    at_row = [row0 + r * 8 + mlane for r in range_constexpr(2)]
    cur, nxt = (
        [fx.make_fragment_like(w_frag) for _ in range_constexpr(4)] for _ in range(2)
    )
    # a scale word covers two K steps
    ws = [[fx.make_fragment_like(s_frag) for _ in range(2)] for _ in range(2)]
    as_ = [fx.make_fragment_like(s_frag) for _ in range(2)]

    w_load(cur, 0)
    scales_load(0)
    if const_expr(small):
        i32_atom = fx.make_copy_atom(fx.rocdl.BufferCopy32b(), Int32)
        ids, out = _elem_buffer(ids), _elem_buffer(out)
        packed = [
            _load1(i32_atom, ids, at_row[index], Int32)
            for index in range_constexpr(2)
        ]
    rocdl.sched_barrier(0)
    gpu.barrier()
    f32_atom = fx.make_copy_atom(fx.rocdl.BufferCopy32b(), Float32)
    if const_expr(small):
        early_weights = [
            _load1(f32_atom, weight, row0 + quad16 * 4 + index, Float32)
            for index in range(4)
        ]
    sums = _shared(lds, T.bf16, 2)

    def sum_to_lds(j):
        """Accumulator ``j``, its rows times their weights, as bf16 in LDS (over the intermediate, all read)."""
        row = Int32(0) + quad16 * 4
        if const_expr(small):
            wr = early_weights
        else:
            wr = [_load1(f32_atom, weight, row0 + row + i, Float32) for i in range(4)]
        col = wave * 64 + j * 16 + lane16
        v = Vector(acc[j].load())
        for i in range_constexpr(0, 4, 2):
            two = Vector.from_elements(
                [
                    Float32(v[i]) * Float32(wr[i]),
                    Float32(v[i + 1]) * Float32(wr[i + 1]),
                ],
                Float32,
            ).to(BFloat16)
            for h in range_constexpr(2):
                sums[(row + i + h) * BN2 + col] = two[h]

    for step in range_constexpr(STEPS2):
        chunk, last = step // 2, step == STEPS2 - 1
        if const_expr(not last):
            w_load(nxt, step + 1)
            if const_expr((step + 1) // 2 != chunk):
                scales_load((step + 1) // 2)
        a_from_lds(step)
        sa = Vector(as_[chunk].load())[0]
        if const_expr(last):
            rocdl.s_waitcnt(vmcnt=0, lgkmcnt=0)
            gpu.barrier()
        rocdl.sched_barrier(0)
        rocdl.s_setprio(1)
        shift = Int32(step) % Int32(2) * Int32(16)
        sa = sa.shrui(shift)
        sb = [
            Vector(ws[chunk][i].load())[0].shrui(Int32(step) % Int32(2) * Int32(16))
            for i in range_constexpr(2)
        ]
        for j in range_constexpr(4):
            fx.gemm(
                atoms[(0, j % 2)],
                acc[j],
                a,
                cur[j],
                acc[j],
                scale_a=sa,
                scale_b=sb[j // 2],
            )
            if const_expr(last and j > 0):
                sum_to_lds(j - 1)
        if const_expr(last):
            sum_to_lds(3)
        rocdl.s_setprio(0)
        rocdl.sched_barrier(0)
        cur, nxt = nxt, cur
    rocdl.s_waitcnt(lgkmcnt=0)
    gpu.barrier()

    col0 = Int32(gpu.thread_id("x")) % 32 * 2
    if const_expr(not small):
        i32_atom = fx.make_copy_atom(fx.rocdl.BufferCopy32b(), Int32)
        ids, out = _elem_buffer(ids), _elem_buffer(out)
        packed = [_load1(i32_atom, ids, at_row[r], Int32) for r in range_constexpr(2)]
    got = [
        [
            _shared_vec(
                lds,
                ((Int32(r * 8) + mlane) * BN2 + col0 + s * 64) * 2,
                2,
                BFloat16,
                4,
            )
            for s in range_constexpr(4)
        ]
        for r in range_constexpr(2)
    ]
    for r in range_constexpr(2):
        _add_row(out, packed[r] & Int32(0xFFFFFF), got[r], rows, n, ncol, col0)


@flyc.jit
def _add_row(out, token, got, rows, n, ncol, col0):
    if token < rows:  # padding rows name row ``rows`` or past it
        atom = fx.make_copy_atom(fx.rocdl.BufferAtomicPkAdd(BFloat16), BFloat16)
        at = token * n + ncol * BN2 + col0
        for s in range_constexpr(4):
            r = fx.make_rmem_tensor(2, BFloat16)
            r.store(got[s])
            fx.copy(atom, r, out[None, at + fx.Int64(s * 64)])


def _inter_to_lds(lds, inter, nbytes, step, row0, lane, wave, k_bytes, active):
    """K step ``step`` of the wave's 8 rows of the intermediate straight into LDS."""
    row_lane, first = lane // 8, (wave % Int32(2)) * 8
    col = (lane % 8) * 16
    row = first + 0 * 8
    mask = ((row + row_lane) & 7) << 4
    at_row = row0 + row + row_lane
    at = (col ^ mask) + at_row * k_bytes
    dst = Int32(step * (BM * BK2)) + row * BK2
    offset = (at + step * BK2).shrui(Int32(2)) << Int32(2)
    if active is not None:
        offset = active.select(offset, Int32(1 << 28))
    fx.rocdl.raw_ptr_buffer_load_lds(
        _rsrc(inter, nbytes),
        _shared(lds + dst, T.i32, 16).llvm_ptr,
        16,
        offset,
        Int32(0),
        0,
        aux=CM_DEV,
    )


def _w2_view(w2, row, words):
    """[quad, lane, K step, 0, 4 words] of 16 weight rows from ``row``, each ``words`` words."""
    base = rocdl.readfirstlane(T.i32, _raw(row) * Int32(words))
    at = _global(fx.Int64(w2) + fx.Int64(base) * 4, T.i32, 16)
    shape, stride = (4, 16, STEPS2, 1, 4), (64, 4, 256, 256, 1)
    view = fx.Tensor(fx.make_view(at, fx.make_layout(shape, stride)))
    return fx.rocdl.make_buffer_tensor(view, max_size=False)


def _scale_view(addr, word, nbytes=None):
    """[quad, lane, 256-column piece, 1] of e8m0 words from word ``word``, optionally bounded."""
    word = rocdl.readfirstlane(T.i32, _raw(word))
    at = _global(fx.Int64(addr) + fx.Int64(word) * 4, T.i32)
    view = fx.Tensor(fx.make_view(at, fx.make_layout((4, 16, 2, 1), (16, 1, 64, 1))))
    if nbytes is not None:
        return fx.rocdl.make_buffer_tensor(view, num_records_bytes=nbytes)
    return fx.rocdl.make_buffer_tensor(view, max_size=False)


# ---- host side


def max_blocks(rows, topk):
    """Blocks ``rows`` token rows can need: every pair, and under BM pad rows for each expert picked."""
    pairs = rows * topk
    return (pairs + min(pairs, E) * (BM - 1) + BM - 1) // BM


assert math.log2(READY_PERIOD) == 16 and LAT % BN2 == 0 and N1 + N2 < READY_PERIOD
