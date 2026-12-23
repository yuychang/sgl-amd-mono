# SPDX-License-Identifier: Apache-2.0
"""The DSA layer's sparse attention for one request's 8 verify rows on a given slot list, up to
o_proj's input, in one launch (DCP1, 12 local heads).

It replaces four launches a layer: ``triton_sparse_mla``'s split-K partials and their reduce,
``mla_v_absorb`` and ``mla_output_gate``. The 2048 slots of a row stay cut into the same 32 runs
of 64, and every value those launches round is rounded here to the same format:

    CTA row + 8 s     the 64 KV rows of split s (FP8 times their f32 group scales -> bf16, the
                      RoPE part bf16), scores in fp32, softmax in fp32 over the split: 32 keys
                      and then 32 against the maximum so far, as that kernel's tiles, p in bf16,
                      p V in fp32 -> the split's normalized partial in bf16, and its lse
    CTAs 0 .. 191     a (row, 64 columns, 4 heads) each: the 32 partials weighted by their lse,
                      in fp32 -> the merged output in bf16
    CTAs 192 .. 239   a (head, 32 output columns) each: times w_vc in fp32 -> bf16, times
                      bf16(sigmoid(gate)) -> the core, bf16 [8, 1536]

The sums run in another order than those launches', so the bits can differ from theirs; no
format does. Hand-offs are quads (three words, the tag), one 16-byte store each; every quad of
both regions is written and read in every launch.
"""

import struct

import flydsl.compiler as flyc
import flydsl.expr as fx
import msgspec
from aiter.ops.flydsl.kernels import buffer_ops as bo
from aiter.ops.flydsl.kernels.tensor_shim import _run_compiled
from flydsl.expr import math as fmath
from flydsl.expr import const_expr, range_constexpr, rocdl
from flydsl.expr.typing import Int32, Int64, T

from sgl_amd_mono.common import guard
from sgl_amd_mono.common.ops import (
    CM_DEV,
    CM_NT,
    bf16_pair,
    bf16_round,
    bf_hi,
    bf_lo,
    butterfly,
    hw_exp2,
    ld_i32,
    load_ptr64,
    mfma_bf16,
    rsrc,
    uniform,
    xshfl,
)
from sgl_amd_mono.common.plan import BLOCKS, THREADS, WAVES, kernel_sources, key_tuple
from sgl_amd_mono.common.sync import Agrees
from sgl_amd_mono.kimi_k3.gfx950.attention.index_split import (
    NO_POS,
    _gload4,
    _lds_barrier,
    _poll_quads,
    _put_quad,
)
from sgl_amd_mono.kimi_k3.gfx950.attention.kda import sigmoid
from sgl_amd_mono.kimi_k3.gfx950.stamps import stamp, stamp_begin, stamp_flush

SOURCES = kernel_sources(__name__)

ROWS, HEADS, TOPK, RANKS = 8, 12, 2048, 8
LAT, ROPE, VDIM = 512, 64, 128
QK = LAT + ROPE
KV_BYTES = 656  # 512 FP8, four f32 group scales, 64 bf16
SPLITS, KEYS = 32, TOPK // 32
NEG = -3.4028234663852886e38  # the split kernel's masked score
LOG2E = 1.4426950408889634
HALF = (16, 8, 4, 2, 1)  # the xor offsets of a reduction over 32 lanes
# LDS row strides, in words; the pad spreads an MFMA operand over the banks
QS = KS = QK // 2 + 4
XS = LAT // 2 + 4
MERGES = ROWS * WAVES * (HEADS // 4)
SPW = SPLITS // WAVES  # splits a wave of a merge task sums
UV_ROWS = 32  # w_vc output columns a CTA
UV_TASKS = HEADS * VDIM // UV_ROWS
PART_QUADS = MERGES * SPLITS * 16 * 3
X_QUADS = HEADS * ROWS * WAVES * 16
TL_POINTS = 10  # start, slots in, rows in LDS, scores, softmax, partial out, partials in, merged out, merged in, end

assert MERGES + UV_TASKS <= BLOCKS and ROWS * SPLITS == BLOCKS
assert KEYS == 64 and WAVES == 8 and THREADS == 512

_BUILDS: dict = {}
_STREAM = fx.Stream(None)


class SparseCoreBuild(msgspec.Struct, frozen=True):
    timeline: bool = False
    fault_site: int = 0
    fault_after: int = 0


def scratch_bytes() -> int:
    """The hand-off regions: the splits' partials, then the merged outputs."""
    return (PART_QUADS + X_QUADS) * 16


def part_quad(merge, split, col, q):
    """Quad ``q`` of the 4 heads by 4 columns ``col`` that split ``split`` hands merge task
    ``merge`` = (row, 64 columns, 4 heads). The 16 columns of a quad lie together, as one store
    writes them and one load reads them: whole cache lines on both sides."""
    return ((merge * SPLITS + split) * 3 + q) * 16 + col


def x_quad(head, row, cols, col):
    """The merged output's quad: columns 64 ``cols`` + 4 ``col`` .. + 3."""
    return ((head * ROWS + row) * WAVES + cols) * 16 + col


def _v4i(ptr):
    return fx.Vector(fx.ptr_load(ptr, result_type=fx.Vector.make_type(4, fx.Int32)))


def _v2i(ptr):
    return fx.Vector(fx.ptr_load(ptr, result_type=fx.Vector.make_type(2, fx.Int32)))


def _ints(words):
    return fx.Vector.from_elements([fx.Int32(w) for w in words], fx.Int32)


def _bits(x):
    return x.bitcast(fx.Int32)


def _f32(w):
    return fx.Int32(w).bitcast(fx.Float32)


def _mark(c, k):
    stamp(c["on"], c["tls"], c["tid"], c["mark0"] + k)


def _ld_f32(ptr):
    return _f32(fx.ptr_load(ptr))


def _fp8x4_scaled(word, scale):
    """Four E4M3 bytes times an f32, rounded to bf16: two words."""
    out = []
    for half in range_constexpr(2):
        pair = fx.Vector(
            rocdl.cvt_pk_f32_fp8(
                res=fx.Vector.make_type(2, fx.Float32), src=word, word_sel=bool(half)
            )
        )
        out.append(_bits(bf16_pair(pair[0] * scale, pair[1] * scale)))
    return out


# ---------------------------------------------------------------- the splits
def _slot_listed(c, key):
    """The KV slot of the split's key ``key``, -1 for none, from the list a launch before this
    one wrote."""
    return ld_i32(c["args"]["idx"], c["row"] * TOPK + c["split"] * KEYS + key)


@flyc.jit
def _slot_handed(c, key, tag):
    """The same from the position the row's head hands out in this launch (``index_split``),
    through the request's page table; the slots also go to ``args["slots_out"]``."""
    a, lane = c["args"], c["lane"]
    at = c["row"] * THREADS + c["split"] * (KEYS // 4) + key // 4
    w = _poll_quads(c["positions"], [at], tag, CM_DEV, wave_agrees=Agrees.OWN_ADDRESS)
    U = fx.Uint32
    four = [
        w[0],
        fx.Int32(U(w[0]) >> U(24)) | (w[1] << 8),
        fx.Int32(U(w[1]) >> U(16)) | (w[2] << 16),
        fx.Int32(U(w[2]) >> U(8)),
    ]
    pos, e = four[3], key % 4
    for i in range_constexpr(3):
        pos = (e == i).select(four[i], pos)
    pos = pos & NO_POS
    some = pos != NO_POS
    page = ld_i32(a["table"], some.select(pos >> 6, fx.Int32(0)))
    slot = some.select((page << 6) | (pos & 63), fx.Int32(-1))
    if lane % 8 == 0:
        bo.buffer_store(
            slot, rsrc(a["slots_out"]), c["row"] * TOPK + c["split"] * KEYS + key
        )
    return slot


@flyc.jit
def stage_gather(c, tag):
    """The split's 64 KV rows and the row's 12 queries -> LDS, bf16. A wave takes 8 rows, eight
    lanes a row: lane l of a row its 16-byte chunks l, l + 8, l + 16, l + 24 (one a scale group),
    the scales and RoPE chunk l."""
    a, tid, lane, wave = c["args"], c["tid"], c["lane"], c["wave"]
    key, l8 = wave * 8 + lane // 8, lane % 8
    if const_expr(c["positions"] is None):
        # ahead of the queries, which nothing waits for before the rows are here
        slot = _slot_listed(c, key)
    qe = [fx.min(tid + THREADS * i, HEADS * LAT // 8 - 1) for i in range(2)]
    re = fx.min(tid, HEADS * ROPE // 8 - 1)
    row = fx.Int64(c["row"])
    qv = [
        _gload4(
            a["qn"] + row * a["qn_row"] + fx.Int64(e // (LAT // 8)) * a["qn_head"]
            + fx.Int64((e % (LAT // 8)) * 16)
        )
        for e in qe
    ]  # fmt: skip
    rv = _gload4(
        a["qr"] + row * a["qr_row"] + fx.Int64(re // (ROPE // 8)) * a["qr_head"]
        + fx.Int64((re % (ROPE // 8)) * 16)
    )  # fmt: skip
    if const_expr(c["positions"] is not None):
        slot = _slot_handed(c, key, tag)
    live = slot >= 0
    base = a["kv"] + fx.Int64(live.select(slot, fx.Int32(0))) * KV_BYTES
    _mark(c, 1)
    fp8 = [_gload4(base + fx.Int64((l8 + 8 * j) * 16)) for j in range(4)]
    scales = _gload4(base + fx.Int64(LAT))
    rope = _gload4(base + fx.Int64(LAT + 16) + fx.Int64(l8 * 16))

    # threads past the end store the last 16 bytes again. Under an ``if`` the compiler moves
    # the load to the store, behind the KV rows' loads, which return first
    for i in range_constexpr(2):
        e = qe[i]
        fx.ptr_store(qv[i], c["q"] + (e // (LAT // 8) * QS + e % (LAT // 8) * 4))
    fx.ptr_store(
        rv, c["q"] + (re // (ROPE // 8) * QS + LAT // 2 + re % (ROPE // 8) * 4)
    )
    if l8 == 0:
        fx.ptr_store(live.select(fx.Int32(1), fx.Int32(0)), c["ok"] + key)
    zero = fx.Int32(0)
    at = c["kt"] + key * KS
    for j in range_constexpr(4):
        s = _f32(scales[j])
        words = []
        for q in range_constexpr(4):
            words += _fp8x4_scaled(fp8[j][q], s)
        words = [live.select(w, zero) for w in words]
        col = (l8 + 8 * j) * 8
        fx.ptr_store(_ints(words[:4]), at + col)
        fx.ptr_store(_ints(words[4:]), at + (col + 4))
    fx.ptr_store(
        _ints([live.select(rope[e], zero) for e in range(4)]),
        at + (LAT // 2 + l8 * 4),
    )
    _lds_barrier()


@flyc.jit
def stage_scores(c):
    """Keys x heads: wave w the 16 keys of tile w % 4 over K half w // 4."""
    lane, wave = c["lane"], c["wave"]
    g, l16 = lane // 16, lane % 16
    key, head = (wave % 4) * 16 + l16, fx.min(l16, HEADS - 1)
    acc = fx.Vector.filled(4, 0.0, fx.Float32)
    for st in range_constexpr(QK // 32 // 2):
        k = ((wave // 4) * (QK // 32 // 2) + st) * 16 + g * 4
        x = _v4i(c["kt"] + (key * KS + k)).bitcast(fx.BFloat16)
        y = _v4i(c["q"] + (head * QS + k)).bitcast(fx.BFloat16)
        acc = mfma_bf16(x, y, acc)
    fx.ptr_store(acc.bitcast(fx.Int32), c["red"] + (wave * 64 + lane) * 4)
    _lds_barrier()


@flyc.jit
def stage_softmax(c):
    """A head a wave (heads 8 .. 11 a second round), lane k key k: p in bf16, 1 / sum and lse."""
    lane, wave = c["lane"], c["wave"]
    tile, r16 = lane // 16, lane % 16
    live = fx.ptr_load(c["ok"] + lane) != 0
    for h0 in range_constexpr(0, HEADS, WAVES):
        head = wave + h0
        at = (r16 // 4 * 16 + fx.min(head, HEADS - 1)) * 4 + r16 % 4
        raw = _ld_f32(c["red"] + (tile * 256 + at)) + _ld_f32(
            c["red"] + ((tile + 4) * 256 + at)
        )
        score = live.select(raw * c["qk_scale"], fx.Float32(NEG))
        tops = butterfly(score, HALF, fx.max)
        other = xshfl(tops, 32)
        first = lane < 32
        m0 = first.select(tops, other)
        m = fx.max(tops, other)
        p = live.select(hw_exp2(score - first.select(m0, m)), fx.Float32(0.0))
        sums = butterfly(p, HALF)
        rest = xshfl(sums, 32)
        alpha = hw_exp2(m0 - m)  # the first 32 keys' part, once the maximum moved
        total = first.select(sums, rest) * alpha + first.select(rest, sums)
        pn = xshfl(p, 1)
        if head < HEADS:
            if lane % 2 == 0:
                fx.ptr_store(
                    _bits(bf16_pair(p, pn)), c["p"] + (head * (KEYS // 2) + lane // 2)
                )
            if lane == 0:
                some = total > 0.0
                inv = fx.Float32(1.0) / fx.max(total, fx.Float32(1.0e-30))
                lse = some.select(
                    fmath.log2(fx.max(total, fx.Float32(1.0e-30))) + m, fx.Float32(NEG)
                )
                fx.ptr_store(_bits(inv), c["stat"] + head)
                fx.ptr_store(_bits(lse), c["stat"] + (HEADS + head))
                fx.ptr_store(_bits(alpha), c["stat"] + (2 * HEADS + head))
    _lds_barrier()


@flyc.jit
def stage_values(c, tag):
    """p V: wave w columns 64 w .. + 63, four column tiles {4 c + n} (c a lane's column index),
    so 8 bytes of a KV row feed the four; then the normalized partial, three quads a lane."""
    lane, wave = c["lane"], c["wave"]
    g, l16 = lane // 16, lane % 16
    head = fx.min(l16, HEADS - 1)
    accs = [fx.Vector.filled(4, 0.0, fx.Float32) for _ in range(4)]
    for u in range_constexpr(KEYS // 32):
        p = _v4i(c["p"] + (head * (KEYS // 2) + u * 16 + g * 4)).bitcast(fx.BFloat16)
        rows = [
            _v2i(c["kt"] + ((u * 32 + g * 8 + i) * KS + wave * 32 + l16 * 2))
            for i in range(8)
        ]
        for n in range_constexpr(4):
            words = []
            for i in range_constexpr(4):
                lo, hi = rows[2 * i][n // 2], rows[2 * i + 1][n // 2]
                if n % 2 == 0:
                    words.append((lo & 0xFFFF) | (hi << 16))
                else:
                    words.append(
                        fx.Int32(fx.Uint32(lo) >> fx.Uint32(16)) | (hi & -65536)
                    )
            accs[n] = mfma_bf16(p, _ints(words).bitcast(fx.BFloat16), accs[n])
        if u == 0:
            alpha = [
                _ld_f32(c["stat"] + (2 * HEADS + fx.min(g, HEADS // 4 - 1) * 4 + e))
                for e in range(4)
            ]
            accs = [
                fx.Vector.from_elements(
                    [acc[e] * alpha[e] for e in range(4)], fx.Float32
                )
                for acc in accs
            ]
    if g < HEADS // 4:
        words = []
        for e in range_constexpr(4):
            inv = _ld_f32(c["stat"] + (g * 4 + e))
            v = [accs[n][e] * inv for n in range(4)]
            words += [_bits(bf16_pair(v[0], v[1])), _bits(bf16_pair(v[2], v[3]))]
        words.append(fx.ptr_load(c["stat"] + (HEADS + g * 4 + l16 % 4)))
        merge = (c["row"] * WAVES + wave) * (HEADS // 4) + g
        for q in range_constexpr(3):
            at = part_quad(merge, c["split"], l16, q)
            _put_quad(c["part"], at, words[3 * q : 3 * q + 3], tag, CM_DEV)
    # every wave's stores are out before any wave polls: waves that poll can keep the CTA's others
    # from ever issuing theirs, and the CTAs waiting for those would never answer
    _lds_barrier()


# ---------------------------------------------------------------- the merge
@flyc.jit
def stage_merge(c, tag):
    """CTA b: row b // 24, columns 64 (b % 24 // 3) .., heads 4 (b % 3) ... Wave w takes splits
    4 w .. + 3, lane l < 48 their quad l // 16 of columns l % 16: the weighted sum of the four,
    then of the eight waves."""
    tid, lane, wave, b = c["tid"], c["lane"], c["wave"], c["bid"]
    at = fx.min(lane, 47)
    q, col, s0 = at // 16, at % 16, wave * SPW
    w = _poll_quads(
        c["part"], [part_quad(b, s0 + i, col, q) for i in range(SPW)], tag, CM_DEV,
        wave_agrees=Agrees.OWN_ADDRESS,
    )
    _mark(c, 6)
    # the last quad's third word: the lse of head col % 4
    if (lane >= 32) & (lane < 36):
        for i in range_constexpr(SPW):
            fx.ptr_store(w[3 * i + 2], c["sc"] + (col * SPLITS + s0 + i))
    _lds_barrier()
    if wave < 2:
        mine = c["sc"] + ((wave * 2 + lane // 32) * SPLITS + lane % 32)
        lse = _ld_f32(mine)
        top = butterfly(lse, HALF, fx.max)
        mass = butterfly(hw_exp2(lse - top), HALF)
        scale = hw_exp2(lse - top - fmath.log2(fx.max(mass, fx.Float32(1.0e-30))))
        fx.ptr_store(_bits(scale), mine)
    _lds_barrier()
    # word j of quad q: head (3 q + j) // 2 of the four, column pair (3 q + j) % 2
    sums = [fx.Float32(0.0) for _ in range(6)]
    for j in range_constexpr(3):
        head = fx.min((3 * q + j) // 2, 3)
        for i in range_constexpr(SPW):
            sc = _ld_f32(c["sc"] + (head * SPLITS + s0 + i))
            sums[2 * j] = sums[2 * j] + bf_lo(w[3 * i + j]) * sc
            sums[2 * j + 1] = sums[2 * j + 1] + bf_hi(w[3 * i + j]) * sc
    # in the KV rows' place, which the attention is done with
    if lane < 48:
        for j in range_constexpr(3):
            fx.ptr_store(
                _ints([_bits(sums[2 * j]), _bits(sums[2 * j + 1])]),
                c["kt"] + ((wave * 48 + at) * 6 + 2 * j),
            )
    _lds_barrier()
    if tid < 64:
        e, col = tid // 16, tid % 16
        words = []
        for h in range_constexpr(2):
            k = 2 * e + h
            lo, hi = fx.Float32(0.0), fx.Float32(0.0)
            for v in range_constexpr(WAVES):
                part = _v2i(
                    c["kt"] + ((v * 48 + k // 3 * 16 + col) * 6 + k % 3 * 2)
                )
                lo, hi = lo + _f32(part[0]), hi + _f32(part[1])
            words.append(_bits(bf16_pair(lo, hi)))
        _put_quad(
            c["x"],
            x_quad((b % 3) * 4 + e, b // 24, b % 24 // 3, col),
            [*words, fx.Int32(0)],
            tag,
            CM_DEV,
        )
    _mark(c, 7)


# ---------------------------------------------------------------- w_vc and the gate
@flyc.jit
def stage_absorb(c, tag):
    """CTA 192 + t: head t // 4, output columns 32 (t % 4) .. + 31, every row. Wave w the 16
    columns of tile w // 4 over K chunk w % 4 (gemv.py's operands)."""
    a, tid, lane, wave = c["args"], c["tid"], c["lane"], c["wave"]
    t = c["bid"] - MERGES
    head, n0 = t // 4, (t % 4) * UV_ROWS
    g, l16 = lane // 16, lane % 16
    k = (wave % 4) * 128 + g * 8
    # issued before the wait: nothing here depends on it
    n = head * VDIM + n0 + (wave // 4) * 16 + l16
    ops = [
        fx.Vector(
            bo.buffer_load(
                rsrc(a["wv"]), (n * LAT + k + 32 * q) // 2, vec_width=4, dtype=T.i32,
                cache_modifier=CM_NT,
            )
        )
        for q in range(4)
    ]  # fmt: skip
    pairs = ROWS * UV_ROWS // 2
    pr = fx.min(tid, pairs - 1)
    r, m = pr // (UV_ROWS // 2), pr % (UV_ROWS // 2)
    out_word = (head * VDIM + n0) // 2 + m
    gate = ld_i32(a["gate"] + fx.Int64(r) * a["gate_row"], out_word)

    es = [tid + THREADS * i for i in range(2)]
    w = _poll_quads(c["x"], [x_quad(head, 0, 0, e) for e in es], tag, CM_DEV, wave_agrees=Agrees.OWN_ADDRESS)
    _mark(c, 8)
    for i in range_constexpr(2):
        # quad (row, 64 columns, 4 columns)
        row, quad = es[i] // (WAVES * 16), es[i] % (WAVES * 16)
        fx.ptr_store(_ints(w[3 * i : 3 * i + 2]), c["xl"] + (row * XS + quad * 2))
    _lds_barrier()
    token = fx.min(l16, ROWS - 1)
    acc = fx.Vector.filled(4, 0.0, fx.Float32)
    for q in range_constexpr(4):
        x = _v4i(c["xl"] + (token * XS + (k + 32 * q) // 2)).bitcast(fx.BFloat16)
        acc = mfma_bf16(ops[q].bitcast(fx.BFloat16), x, acc)
    fx.ptr_store(acc.bitcast(fx.Int32), c["red"] + (wave * 64 + lane) * 4)
    _lds_barrier()
    if tid < pairs:
        ys = []
        for e in range_constexpr(2):
            col = 2 * m + e
            at = (col % 16 // 4 * 16 + r) * 4 + col % 4
            tot = fx.Float32(0.0)
            for ch in range_constexpr(4):
                tot = tot + _ld_f32(c["red"] + ((col // 16 * 4 + ch) * 256 + at))
            gv = bf_hi(gate) if e else bf_lo(gate)
            ys.append(bf16_round(tot) * bf16_round(sigmoid(gv)))
        bo.buffer_store(
            _bits(bf16_pair(ys[0], ys[1])), rsrc(a["out"]), r * (HEADS * VDIM // 2) + out_word
        )  # fmt: skip


# ---------------------------------------------------------------- the launch
def context(
    lds, args, *, tid, bid, qk_scale, scratch, on, tls, positions=None, mark0=0
):
    """The stages' names for this thread. ``lds``: name -> i32 pointer. ``positions``: where
    the row's head hands the selected positions out (``_slot_handed``); ``mark0``: the first of the
    timeline's points that are this part's."""
    return {
        "tid": tid, "lane": tid % 64, "wave": tid // 64, "bid": bid, "row": bid % ROWS,
        "split": bid // ROWS, "on": on, "tls": tls, "mark0": mark0,
        "qk_scale": qk_scale.bitcast(fx.Float32), "part": scratch,
        "x": scratch + fx.Int64(PART_QUADS * 16), "positions": positions, **lds,
        "args": args,
    }  # fmt: skip


@flyc.jit
def run(c, tag):
    """Everything from the slots to the core."""
    bid = c["bid"]
    stage_gather(c, tag)
    _mark(c, 2)
    stage_scores(c)
    _mark(c, 3)
    stage_softmax(c)
    _mark(c, 4)
    stage_values(c, tag)
    _mark(c, 5)
    if bid < MERGES:
        stage_merge(c, tag)
    elif bid < MERGES + UV_TASKS:
        stage_absorb(c, tag)
    _mark(c, 9)


def build(key: SparseCoreBuild):
    if key in _BUILDS:
        return _BUILDS[key]
    from sgl_amd_mono.kimi_k3.gfx950.layer import flags_offset

    flags = flags_offset()

    @fx.struct
    class Smem:
        q: fx.Array[fx.Int32, HEADS * QS, 16]
        kt: fx.Array[fx.Int32, KEYS * KS, 16]
        red: fx.Array[fx.Int32, WAVES * 256, 16]
        p: fx.Array[fx.Int32, HEADS * KEYS // 2, 16]
        stat: fx.Array[fx.Int32, 3 * HEADS, 16]
        ok: fx.Array[fx.Int32, KEYS, 16]
        sc: fx.Array[fx.Int32, 4 * SPLITS, 16]
        xl: fx.Array[fx.Int32, ROWS * XS, 16]
        tls: fx.Array[fx.Int64, TL_POINTS if key.timeline else 1, 16]

    keyed = (*key_tuple(key, SOURCES), ("flags", flags))

    @flyc.kernel(
        name=f"k3_mono_sparse_core_t{int(key.timeline)}",
        known_block_size=[THREADS, 1, 1],
    )
    def sparse_core(
        qn: Int64, qn_row: Int64, qn_head: Int64, qr: Int64, qr_row: Int64, qr_head: Int64,
        kv: Int64, idx: Int64, wv: Int64, gate: Int64, gate_row: Int64, out: Int64,
        qk_scale: Int32, scratch: Int64, peers: Int64, rank: Int32, epoch: Int64,
        layer: Int32, tl: Int64,
    ):  # fmt: skip
        _ = keyed
        tid, bid = fx.thread_idx.x, fx.block_idx.x
        with guard.scope(
            guard.Guard(
                epoch, own=load_ptr64(peers, rank), peers=peers, rank=rank, npes=RANKS,
                flags_offset=flags, fault_site=key.fault_site or None,
                fault_after=key.fault_after,
            )
        ):  # fmt: skip
            lds = fx.SharedAllocator().allocate(Smem).peek()
            on, tls = key.timeline, lds.tls.ptr
            stamp_begin(on, tls, tid, TL_POINTS)
            tag = (uniform(ld_i32(epoch, 0)) << 11) | ((layer & 127) << 4) | 8
            c = context(
                {
                    "q": lds.q.ptr, "kt": lds.kt.ptr, "red": lds.red.ptr, "p": lds.p.ptr,
                    "stat": lds.stat.ptr, "ok": lds.ok.ptr, "sc": lds.sc.ptr, "xl": lds.xl.ptr,
                },
                {
                    "qn": qn, "qn_row": qn_row, "qn_head": qn_head, "qr": qr, "qr_row": qr_row,
                    "qr_head": qr_head, "kv": kv, "idx": idx, "wv": wv, "gate": gate,
                    "gate_row": gate_row, "out": out,
                },
                tid=tid, bid=bid, qk_scale=qk_scale, scratch=scratch, on=on, tls=tls,
            )  # fmt: skip
            run(c, tag)
            stamp_flush(on, tls, tl, tid, bid, TL_POINTS)

    @flyc.jit
    def launch(
        qn: Int64, qn_row: Int64, qn_head: Int64, qr: Int64, qr_row: Int64, qr_head: Int64,
        kv: Int64, idx: Int64, wv: Int64, gate: Int64, gate_row: Int64, out: Int64,
        qk_scale: Int32, scratch: Int64, peers: Int64, rank: Int32, epoch: Int64,
        layer: Int32, tl: Int64, stream: fx.Stream = _STREAM,
    ):  # fmt: skip
        _ = keyed
        sparse_core(
            qn, qn_row, qn_head, qr, qr_row, qr_head, kv, idx, wv, gate, gate_row, out,
            qk_scale, scratch, peers, rank, epoch, layer, tl,
        ).launch(grid=(BLOCKS,), block=(THREADS,), stream=stream)  # fmt: skip

    _BUILDS[key] = launch
    return launch


def scale_bits(sm_scale) -> int:
    """The scores' factor, softmax base 2, as an f32's bits."""
    return struct.unpack("<i", struct.pack("<f", float(sm_scale) * LOG2E))[0]


def check_operands(q_nope, q_rope, kv, w_vc, gate, out) -> None:
    import torch

    bf16 = torch.bfloat16
    for t, shape in (
        (q_nope, (ROWS, HEADS, LAT)), (q_rope, (ROWS, HEADS, ROPE)), (w_vc, (HEADS, LAT, VDIM)),
        (gate, (ROWS, HEADS * VDIM)), (out, (ROWS, HEADS * VDIM)),
    ):  # fmt: skip
        assert t.dtype == bf16 and tuple(t.shape) == shape, (t.dtype, tuple(t.shape), shape)
    for q in (q_nope, q_rope):
        assert q.stride(2) == 1 and all(
            (q.data_ptr() + 2 * o) % 16 == 0 for o in (0, q.stride(0), q.stride(1))
        ), (q.stride(), q.data_ptr() % 16)
    assert kv.shape[-1] == KV_BYTES and kv.stride(0) == KV_BYTES and kv.stride(-1) == 1
    assert kv.element_size() == 1 and kv.data_ptr() % 16 == 0
    assert w_vc.transpose(1, 2).is_contiguous() and w_vc.data_ptr() % 16 == 0
    assert out.is_contiguous() and gate.stride(1) == 1
    assert gate.data_ptr() % 4 == 0 and gate.stride(0) % 2 == 0


def sparse_core_launch(
    key: SparseCoreBuild, *, q_nope, q_rope, kv, slots, w_vc, gate, out, sm_scale, scratch,
    peers, rank, epoch, layer, tl=None,
):  # fmt: skip
    """q_nope [8, 12, 512] and q_rope [8, 12, 64] bf16 (any row and head stride), kv the pool's
    [slots, .., 656] FP8 rows, slots [8, 2048] int32 (-1: none), w_vc [12, 512, 128] bf16 with K
    unit-stride (SGLang's transpose), gate [8, 1536] bf16, out [8, 1536] bf16. ``scratch``:
    ``scratch_bytes()`` of this GPU's uncached memory, the launch's own."""
    import torch

    check_operands(q_nope, q_rope, kv, w_vc, gate, out)
    assert slots.dtype == torch.int32 and tuple(slots.shape) == (ROWS, TOPK)
    assert slots.is_contiguous()
    assert scratch.numel() * scratch.element_size() >= scratch_bytes()
    _run_compiled(
        build(key),
        q_nope.data_ptr(), 2 * q_nope.stride(0), 2 * q_nope.stride(1),
        q_rope.data_ptr(), 2 * q_rope.stride(0), 2 * q_rope.stride(1),
        kv.data_ptr(), slots.data_ptr(), w_vc.data_ptr(), gate.data_ptr(), 2 * gate.stride(0),
        out.data_ptr(), scale_bits(sm_scale), scratch.data_ptr(), peers.data_ptr(), rank,
        epoch.data_ptr(), layer, 0 if tl is None else tl.data_ptr(), torch.cuda.current_stream(),
    )  # fmt: skip
