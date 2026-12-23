# SPDX-License-Identifier: Apache-2.0
"""A DCP8 rank's sparse attention for up to 42 verify rows in one launch: every one of the 96 heads on the
KV rows this rank holds, merged to one partial a (row, head) and its lse.

It replaces ``sparse_mla_decode_gfx950``'s three launches (the query quantized to MXFP8, the attention, the
merge of its key splits), which run on ROWS x splits of the 256 CTAs. A CTA here has one row, ``16 tiles``
heads and a run of 64 keys a pass, and a row has ``runs`` runs; a rank's share is 2048 / 8 = 256 keys on
average, and one longer than the passes below takes more passes of the same CTAs:

    rows    heads a CTA    runs    CTAs        keys a pass
    1 .. 8       16         5      30 a row    320, one pass
    .. 16        32         5      15
    .. 24        48         5      10
    .. 42        48         3       6          192, two passes

    each CTA      its keys (FP8 times their f32 group scales -> bf16, the RoPE part bf16) and queries (bf16)
                  into LDS; scores in fp32; softmax in fp32 against the maximum so far, 32 keys at a time,
                  p in bf16; p V in fp32; the run's normalized partial in bf16 and its lse to PART
    then          (row, 16 heads, 64 columns) a wave: the ``runs`` partials weighted by their lse, in fp32,
                  -> ``out`` in bf16, and ``lse`` as a natural logarithm (-inf: no key)

A lane hands over, and takes in, 16 columns of one head and that head's lse: nothing crosses lanes at the
merge, and each store and load of PART is one run of whole cache lines. The waves that push PART do not
poll it (gfx9 counts a wave's loads and stores together: its next load would wait for its pushes'
acknowledgements), and every push is issued before a barrier that comes before the CTA's first poll.

A partial carries its launch's number. The launch counts for itself, a word a CTA, and always runs all
BLOCKS CTAs, those without a task too: so every width counts alike, and no caller has to advance anything
(SGLang's own forwards run between the monokernels'). The word is uncached, so its load goes behind the KV
rows' (a wave's loads come back in order), and a wave that polls nothing writes it back.

The numbers come round after 2**32 launches (weeks of decoding), and a width that is seldom run could then
meet a partial of its own with the number it waits for. So every REFRESH launches the waves that poll nothing
also write that launch's number over the slots its width does not use: no number in PART gets older.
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
    bf16_pair,
    bf_hi,
    bf_lo,
    butterfly,
    hw_exp2,
    ld_i32,
    mfma_bf16,
    rsrc,
    uniform,
    xshfl,
)
from sgl_amd_mono.common.plan import BLOCKS, THREADS, WAVES, kernel_sources, key_tuple
from sgl_amd_mono.common.sync import Agrees
from sgl_amd_mono.kimi_k3.gfx950.attention.index_split import (
    _gload4,
    _lds_barrier,
    _poll_quads,
    _put_quad,
)
from sgl_amd_mono.kimi_k3.gfx950.attention.sparse_core import (
    HALF,
    KS,
    KV_BYTES,
    LAT,
    NEG,
    QK,
    QS,
    ROPE,
    TOPK,
    _bits,
    _f32,
    _fp8x4_scaled,
    _ints,
    _v2i,
    _v4i,
)
from sgl_amd_mono.kimi_k3.gfx950.stamps import stamp, stamp_begin, stamp_flush

SOURCES = kernel_sources(__name__)

HEADS, TILES = 96, 6  # 16-head tiles, an MFMA's rows
MAX_ROWS = 42
KEYS = 64
UNITS = TILES * WAVES  # a row's merge tasks: (head tile, 64 columns)
LN2 = 0.6931471805599453
TINY = 1.0e-30
TL_POINTS = 8  # start, slots in, rows in LDS, scores, softmax, partial out, partials in, end

REFRESH = 1 << 24  # launches between two rewrites of all of PART: about two hours of one request's decoding

assert KEYS == 64 and WAVES == 8 and THREADS == 512 and LAT == WAVES * 64

_BUILDS: dict = {}
_STREAM = fx.Stream(None)


class SparsePartialBuild(msgspec.Struct, frozen=True):
    rows: int
    timeline: bool = False
    fault_site: int = 0
    fault_after: int = 0

    @property
    def tiles(self) -> int:
        """Head tiles a CTA has."""
        return min(-(-self.rows // 8), 3)

    @property
    def runs(self) -> int:
        """Key runs of a row, each with CTAs of its own."""
        return 5 if self.rows <= 24 else 3

    @property
    def ctas(self) -> int:
        """The CTAs with a task."""
        return self.rows * (TILES // self.tiles) * self.runs

    @property
    def pass_keys(self) -> int:
        return self.runs * KEYS

    @property
    def pollers(self) -> int:
        """The waves 0 .. that merge; the others hand the partials out."""
        return 5 if self.tiles == 3 and self.runs == 5 else 4

    @property
    def rounds(self) -> int:
        """Merge tasks a polling wave takes, one after another."""
        return -(-self.rows * UNITS // (self.ctas * self.pollers))


def supported(rows: int) -> bool:
    return 1 <= rows <= MAX_ROWS


def part_bytes(rows: int) -> int:
    """PART: three quads a (row, head tile, 64 columns, run, lane)."""
    return rows * UNITS * SparsePartialBuild(rows=rows).runs * 3 * 64 * 16


COUNTS = max(part_bytes(rows) for rows in range(1, MAX_ROWS + 1))  # the launch counters' byte offset


def scratch_bytes() -> int:
    """PART at its widest, then a counter a CTA. One buffer for every width, zero before the first launch."""
    return COUNTS + BLOCKS * 4


def refresh_rounds(key: SparsePartialBuild) -> int:
    """Quads a lane of the waves that poll nothing writes for ``refresh_quad`` to cover what is left."""
    left = COUNTS // 16 - part_bytes(key.rows) // 16
    return -(-left // (key.ctas * (WAVES - key.pollers) * 64))


def refresh_quad(lane_of_all, i, lanes, first):
    """Quad ``i`` that lane ``lane_of_all`` of all ``lanes`` refreshes: the width's first unused one and on; past
    the end of PART the last again."""
    return fx.min(first + lane_of_all + lanes * i, COUNTS // 16 - 1)


def part_quad(unit, run, q, lane, runs):
    """Quad ``q`` of ``lane``'s 16 columns of merge task ``unit`` = (row, head tile, 64 columns) from ``run``."""
    return ((unit * runs + run) * 3 + q) * 64 + lane


def lane_columns(lane):
    """(head of the tile, the first of the lane's two runs of 8 columns); the second is 32 further. Four
    neighbouring lanes' runs lie together, so each of the two 16-byte stores of ``out`` writes 64 B a head."""
    return lane // 4, lane % 4 * 8


def _mark(c, k):
    stamp(c["on"], c["tls"], c["tid"], k)


def _ld_f32(ptr):
    return _f32(fx.ptr_load(ptr))


def _launches(c):
    """The launches this CTA has run before this one."""
    return fx.Int32(bo.buffer_load(rsrc(c["counter"]), c["bid"], vec_width=1, dtype=T.i32, cache_modifier=CM_DEV))


# ---------------------------------------------------------------- a pass over the run's keys
@flyc.jit
def stage_gather(c, r):
    """Keys 64 (runs r + run) .. of the rank's share and the CTA's queries -> LDS, bf16; -> the share's keys
    and the CTA's launches so far.
    A wave takes 8 KV rows, eight lanes a row: lane l of a row its 16-byte chunks l, l + 8, l + 16, l + 24
    (one a scale group), the scales and RoPE chunk l."""
    a, tid, lane, wave, tiles = c["args"], c["tid"], c["lane"], c["wave"], c["tiles"]
    at, l8 = wave * 8 + lane // 8, lane % 8
    key = (r * c["runs"] + c["run"]) * KEYS + at
    # everything that waits for nothing, in one batch, the slots first: they lead to the KV rows, and a wave's
    # loads come back in the order it issued them (the scheduler puts the queries first without the barrier)
    slot = ld_i32(a["idx"], c["row"] * TOPK + fx.min(key, TOPK - 1))
    share = ld_i32(a["lens"], c["row"])
    rocdl.sched_barrier(0)
    heads = 16 * tiles
    ne, nr = heads * (LAT // 8), heads * (ROPE // 8)
    qe = [fx.min(tid + THREADS * i, ne - 1) for i in range(-(-ne // THREADS))]
    re = [fx.min(tid + THREADS * i, nr - 1) for i in range(-(-nr // THREADS))]
    h0, row = c["group"] * heads, fx.Int64(c["row"])
    qv = [
        _gload4(a["qn"] + row * a["qn_row"] + fx.Int64(h0 + e // (LAT // 8)) * a["qn_head"] + fx.Int64(e % (LAT // 8) * 16))
        for e in qe
    ]  # fmt: skip
    rv = [
        _gload4(a["qr"] + row * a["qr_row"] + fx.Int64(h0 + e // (ROPE // 8)) * a["qr_head"] + fx.Int64(e % (ROPE // 8) * 16))
        for e in re
    ]  # fmt: skip
    rocdl.sched_barrier(0)
    live = key < fx.min(share, fx.Int32(TOPK))
    base = a["kv"] + fx.Int64(live.select(slot, fx.Int32(0))) * KV_BYTES
    _mark(c, 1)
    fp8 = [_gload4(base + fx.Int64((l8 + 8 * j) * 16)) for j in range(4)]
    scales = _gload4(base + fx.Int64(LAT))
    rope = _gload4(base + fx.Int64(LAT + 16) + fx.Int64(l8 * 16))
    count = _launches(c)
    rocdl.sched_barrier(0)
    # a thread past the end stores the last 16 bytes again (under an ``if`` the compiler moves the load to it)
    for i in range_constexpr(len(qe)):
        e = qe[i]
        fx.ptr_store(qv[i], c["q"] + (e // (LAT // 8) * QS + e % (LAT // 8) * 4))
    for i in range_constexpr(len(re)):
        e = re[i]
        fx.ptr_store(rv[i], c["q"] + (e // (ROPE // 8) * QS + LAT // 2 + e % (ROPE // 8) * 4))
    if l8 == 0:
        fx.ptr_store(live.select(fx.Int32(1), fx.Int32(0)), c["ok"] + at)
    zero = fx.Int32(0)
    to = c["kt"] + at * KS
    for j in range_constexpr(4):
        s = _f32(scales[j])
        words = []
        for q in range_constexpr(4):
            words += _fp8x4_scaled(fp8[j][q], s)
        words = [live.select(w, zero) for w in words]
        col = (l8 + 8 * j) * 8
        fx.ptr_store(_ints(words[:4]), to + col)
        fx.ptr_store(_ints(words[4:]), to + (col + 4))
    fx.ptr_store(_ints([live.select(rope[e], zero) for e in range(4)]), to + (LAT // 2 + l8 * 4))
    _lds_barrier()
    return uniform(share), count


@flyc.jit
def stage_scores(c):
    """Keys x heads: wave w the 16 keys of tile w % 4 over K half w // 4, against every head tile."""
    lane, wave, tiles = c["lane"], c["wave"], c["tiles"]
    g, l16 = lane // 16, lane % 16
    key = (wave % 4) * 16 + l16
    accs = [fx.Vector.filled(4, 0.0, fx.Float32) for _ in range(tiles)]
    for st in range_constexpr(QK // 32 // 2):
        k = ((wave // 4) * (QK // 32 // 2) + st) * 16 + g * 4
        x = _v4i(c["kt"] + (key * KS + k)).bitcast(fx.BFloat16)
        for t in range_constexpr(tiles):
            y = _v4i(c["q"] + ((t * 16 + l16) * QS + k)).bitcast(fx.BFloat16)
            accs[t] = mfma_bf16(x, y, accs[t])
    for t in range_constexpr(tiles):
        fx.ptr_store(accs[t].bitcast(fx.Int32), c["red"] + (t * (WAVES * 64) + wave * 64 + lane) * 4)
    _lds_barrier()


@flyc.jit
def stage_softmax(c, r):
    """A head a wave, lane k key k: p in bf16 against the maximum so far, which moves after 32 keys and after
    64. LDS ``stat``: the heads' maxima, sums, and what the earlier passes' and the first 32 keys' parts are
    scaled by."""
    lane, wave, heads, stat = c["lane"], c["wave"], 16 * c["tiles"], c["stat"]
    tile, r16 = lane // 16, lane % 16
    live = fx.ptr_load(c["ok"] + lane) != 0
    for h0 in range_constexpr(0, heads, WAVES):
        head = wave + h0
        at = head // 16 * 2048 + (r16 // 4 * 16 + head % 16) * 4 + r16 % 4
        raw = _ld_f32(c["red"] + (tile * 256 + at)) + _ld_f32(c["red"] + ((tile + 4) * 256 + at))
        score = live.select(raw * c["qk_scale"], fx.Float32(NEG))
        again = r > 0
        was = again.select(_ld_f32(stat + head), fx.Float32(NEG))
        mass = again.select(_ld_f32(stat + (heads + head)), fx.Float32(0.0))
        tops = butterfly(score, HALF, fx.max)
        other = xshfl(tops, 32)
        first = lane < 32
        m0 = fx.max(was, first.select(tops, other))
        m = fx.max(m0, first.select(other, tops))
        p = live.select(hw_exp2(score - first.select(m0, m)), fx.Float32(0.0))
        sums = butterfly(p, HALF)
        rest = xshfl(sums, 32)
        a0, a1 = hw_exp2(was - m0), hw_exp2(m0 - m)
        mass = (mass * a0 + first.select(sums, rest)) * a1 + first.select(rest, sums)
        pn = xshfl(p, 1)
        if lane % 2 == 0:
            fx.ptr_store(_bits(bf16_pair(p, pn)), c["p"] + (head * (KEYS // 2) + lane // 2))
        if lane == 0:
            for j, v in enumerate((m, mass, a0, a1)):
                fx.ptr_store(_bits(v), stat + (j * heads + head))
    _lds_barrier()


@flyc.jit
def stage_values(c, accs):
    """``accs`` scaled, plus p V: wave w columns 64 w .. + 63, four column tiles {4 c + n} (c a lane's column
    index), so 8 bytes of a KV row feed the four; [head tile][n]."""
    lane, wave, tiles, heads = c["lane"], c["wave"], c["tiles"], 16 * c["tiles"]
    g, l16 = lane // 16, lane % 16
    accs = [[accs[t * 4 + n] for n in range(4)] for t in range(tiles)]
    for u in range_constexpr(KEYS // 32):
        rows = [_v2i(c["kt"] + ((u * 32 + g * 8 + i) * KS + wave * 32 + l16 * 2)) for i in range(8)]
        ops = []
        for n in range_constexpr(4):
            words = []
            for i in range_constexpr(4):
                lo, hi = rows[2 * i][n // 2], rows[2 * i + 1][n // 2]
                if n % 2 == 0:
                    words.append((lo & 0xFFFF) | (hi << 16))
                else:
                    words.append(fx.Int32(fx.Uint32(lo) >> fx.Uint32(16)) | (hi & -65536))
            ops.append(_ints(words).bitcast(fx.BFloat16))
        for t in range_constexpr(tiles):
            scale = [_ld_f32(c["stat"] + ((2 + u) * heads + t * 16 + g * 4 + e)) for e in range(4)]
            p = _v4i(c["p"] + ((t * 16 + l16) * (KEYS // 2) + u * 16 + g * 4)).bitcast(fx.BFloat16)
            for n in range_constexpr(4):
                acc = fx.Vector.from_elements([accs[t][n][e] * scale[e] for e in range(4)], fx.Float32)
                accs[t][n] = mfma_bf16(p, ops[n], acc)
    return [v for tile in accs for v in tile]


# ---------------------------------------------------------------- the hand-off
@flyc.jit
def stage_push(c, accs, tag):
    """The run's normalized partials: every wave's columns to LDS, in the queries' place, then waves
    ``pollers`` .. put them out, a lane 16 columns of one head and its lse."""
    lane, wave, tiles, stat = c["lane"], c["wave"], c["tiles"], c["stat"]
    heads, first, part, pt = 16 * tiles, c["pollers"], c["part"], c["q"]
    g, l16 = lane // 16, lane % 16
    for t in range_constexpr(tiles):
        for e in range_constexpr(4):
            head = t * 16 + g * 4 + e
            inv = fx.Float32(1.0) / fx.max(_ld_f32(stat + (heads + head)), fx.Float32(TINY))
            v = [accs[t * 4 + n][e] * inv for n in range(4)]
            fx.ptr_store(_ints([_bits(bf16_pair(v[0], v[1])), _bits(bf16_pair(v[2], v[3]))]), pt + (head * 256 + wave * 32 + l16 * 2))
    _lds_barrier()
    if wave >= first:
        n = WAVES * tiles // (WAVES - first)
        h16, col = lane_columns(lane)
        for i in range_constexpr(n):
            item = wave - first + (WAVES - first) * i
            t, w = item // WAVES, item % WAVES
            head = t * 16 + h16
            at = pt + (head * 256 + w * 32 + col // 2)
            v = [_v4i(at), _v4i(at + 16)]
            mass = _ld_f32(stat + (heads + head))
            lse = (mass > 0.0).select(fmath.log2(fx.max(mass, fx.Float32(TINY))) + _ld_f32(stat + head), fx.Float32(NEG))
            words = [v[0][e] for e in range(4)] + [v[1][e] for e in range(4)] + [_bits(lse)]
            unit = (c["row"] * TILES + c["group"] * tiles + t) * WAVES + w
            for q in range_constexpr(3):
                _put_quad(part, part_quad(unit, c["run"], q, lane, c["runs"]), words[3 * q : 3 * q + 3], tag, CM_DEV)
    # every push is issued before a wave polls: polling waves can keep the CTA's others from issuing theirs
    _lds_barrier()
    # every wave has had its tag since before the first barrier
    if c["tid"] == THREADS - 1:
        bo.buffer_store(tag, rsrc(c["counter"]), c["bid"], cache_modifier=CM_DEV)


@flyc.jit
def stage_refresh(c, tag):
    """Every REFRESH launches: the tag over the slots of PART past this width's own, which nobody polls now."""
    wave, pushers = c["wave"], WAVES - c["pollers"]
    if wave >= c["pollers"]:
        if (tag & (REFRESH - 1)) == 0:
            for i in range_constexpr(c["refresh_rounds"]):
                mine = (c["bid"] * pushers + wave - c["pollers"]) * 64 + c["lane"]
                at = refresh_quad(mine, i, c["ctas"] * pushers * 64, c["own_quads"])
                _put_quad(c["part"], at, [tag] * 3, tag, CM_DEV)


@flyc.jit
def stage_merge(c, tag):
    """Merge tasks bid + CTAs x (wave + pollers x round): each lane's 16 columns of its head, the runs' partials
    by their lse."""
    a, lane, wave, runs, pollers = c["args"], c["lane"], c["wave"], c["runs"], c["pollers"]
    ctas, tasks = c["ctas"], c["rows"] * UNITS
    for i in range_constexpr(c["rounds"]):
        unit = c["bid"] + ctas * (wave + pollers * i)
        if (wave < pollers) & (unit < tasks):
            ats = [part_quad(unit, s, q, lane, runs) for s in range(runs) for q in range(3)]
            w = _poll_quads(
                c["part"], ats, tag, CM_DEV, wave_agrees=Agrees.OWN_ADDRESS
            )
            _mark(c, 6)
            words = [w[9 * s : 9 * s + 9] for s in range(runs)]
            lse = [_f32(words[s][8]) for s in range(runs)]
            top = lse[0]
            for s in range_constexpr(1, runs):
                top = fx.max(top, lse[s])
            share = [hw_exp2(x - top) for x in lse]
            mass = share[0]
            for s in range_constexpr(1, runs):
                mass = mass + share[s]
            inv = fx.Float32(1.0) / mass
            out = []
            for j in range_constexpr(8):
                lo, hi = fx.Float32(0.0), fx.Float32(0.0)
                for s in range_constexpr(runs):
                    lo = fmath.fma(bf_lo(words[s][j]), share[s], lo)
                    hi = fmath.fma(bf_hi(words[s][j]), share[s], hi)
                out.append(_bits(bf16_pair(lo * inv, hi * inv)))
            h16, col = lane_columns(lane)
            row, head = unit // UNITS, unit % UNITS // WAVES * 16 + h16
            to = (row * (HEADS * LAT) + head * LAT + unit % WAVES * 64 + col) // 2
            for j in range_constexpr(2):
                bo.buffer_store(_ints(out[4 * j : 4 * j + 4]), rsrc(a["out"]), to + 16 * j)
            if (unit % WAVES == 0) & (lane % 4 == 0):
                some = top > fx.Float32(NEG)
                natural = (fmath.log2(mass) + top) * fx.Float32(LN2)
                bo.buffer_store(_bits(some.select(natural, fx.Float32(float("-inf")))), rsrc(a["lse"]), row * HEADS + head)


# ---------------------------------------------------------------- the launch
@flyc.jit
def run(c):
    """Everything from the slots to the merged partials."""
    accs = [fx.Vector.filled(4, 0.0, fx.Float32) for _ in range(4 * c["tiles"])]
    r, share, count = fx.Int32(0), fx.Int32(1), fx.Int32(0)
    while r * c["pass_keys"] < share:
        share, count = stage_gather(c, r)
        _mark(c, 2)
        stage_scores(c)
        _mark(c, 3)
        stage_softmax(c, r)
        _mark(c, 4)
        accs = stage_values(c, accs)
        r = r + 1
        # the next pass writes the keys' and scores' places
        _lds_barrier()
    tag = uniform(count) + 1  # not where it is loaded: the wait would be there
    stage_push(c, accs, tag)
    stage_refresh(c, tag)
    _mark(c, 5)
    stage_merge(c, tag)
    _mark(c, 7)


def build(key: SparsePartialBuild):
    if key in _BUILDS:
        return _BUILDS[key]
    assert supported(key.rows) and key.ctas <= BLOCKS and TILES % key.tiles == 0
    assert WAVES * key.tiles % (WAVES - key.pollers) == 0
    heads = 16 * key.tiles

    @fx.struct
    class Smem:
        q: fx.Array[fx.Int32, heads * QS, 16]  # then the partials, 256 words a head
        kt: fx.Array[fx.Int32, KEYS * KS, 16]
        red: fx.Array[fx.Int32, key.tiles * WAVES * 256, 16]
        p: fx.Array[fx.Int32, heads * KEYS // 2, 16]
        stat: fx.Array[fx.Int32, 4 * heads, 16]
        ok: fx.Array[fx.Int32, KEYS, 16]
        tls: fx.Array[fx.Int64, TL_POINTS if key.timeline else 1, 16]

    keyed = key_tuple(key, SOURCES)

    @flyc.kernel(
        name=f"k3_mono_sparse_partial_r{key.rows}_t{int(key.timeline)}",
        known_block_size=[THREADS, 1, 1],
    )
    def sparse_partial(
        qn: Int64, qn_row: Int64, qn_head: Int64, qr: Int64, qr_row: Int64, qr_head: Int64, kv: Int64,
        idx: Int64, lens: Int64, out: Int64, lse: Int64, qk_scale: Int32, scratch: Int64, words: Int64,
        tl: Int64,
    ):  # fmt: skip
        _ = keyed
        tid, bid = fx.thread_idx.x, fx.block_idx.x
        with guard.scope(guard.Guard(words, fault_site=key.fault_site or None, fault_after=key.fault_after)):
            lds = fx.SharedAllocator().allocate(Smem).peek()
            on, tls = key.timeline, lds.tls.ptr
            stamp_begin(on, tls, tid, TL_POINTS)
            rest = bid // key.rows
            c = {
                "tid": tid, "lane": tid % 64, "wave": tid // 64, "bid": bid, "row": bid % key.rows,
                "run": rest % key.runs, "group": rest // key.runs, "runs": key.runs, "pass_keys": key.pass_keys,
                "rows": key.rows, "tiles": key.tiles, "ctas": key.ctas, "pollers": key.pollers, "rounds": key.rounds,
                "own_quads": part_bytes(key.rows) // 16, "refresh_rounds": refresh_rounds(key),
                "on": on, "tls": tls, "qk_scale": qk_scale.bitcast(fx.Float32),
                "part": scratch, "counter": scratch + fx.Int64(COUNTS), "q": lds.q.ptr, "kt": lds.kt.ptr, "red": lds.red.ptr, "p": lds.p.ptr,
                "stat": lds.stat.ptr, "ok": lds.ok.ptr,
                "args": {
                    "qn": qn, "qn_row": qn_row, "qn_head": qn_head, "qr": qr, "qr_row": qr_row, "qr_head": qr_head,
                    "kv": kv, "idx": idx, "lens": lens, "out": out, "lse": lse,
                },
            }  # fmt: skip
            if bid < key.ctas:
                run(c)
            elif tid == 0:
                bo.buffer_store(_launches(c) + 1, rsrc(c["counter"]), bid, cache_modifier=CM_DEV)
            stamp_flush(on, tls, tl, tid, bid, TL_POINTS)

    @flyc.jit
    def launch(
        qn: Int64, qn_row: Int64, qn_head: Int64, qr: Int64, qr_row: Int64, qr_head: Int64, kv: Int64,
        idx: Int64, lens: Int64, out: Int64, lse: Int64, qk_scale: Int32, scratch: Int64, words: Int64,
        tl: Int64, stream: fx.Stream = _STREAM,
    ):  # fmt: skip
        _ = keyed
        sparse_partial(
            qn, qn_row, qn_head, qr, qr_row, qr_head, kv, idx, lens, out, lse, qk_scale, scratch, words, tl,
        ).launch(grid=(BLOCKS,), block=(THREADS,), stream=stream)  # fmt: skip

    _BUILDS[key] = launch
    return launch


def scale_bits(sm_scale) -> int:
    """The scores' factor, softmax base 2, as an f32's bits."""
    return struct.unpack("<i", struct.pack("<f", float(sm_scale) / LN2))[0]


def check_operands(rows, q_nope, q_rope, kv, slots, lens, out, lse) -> None:
    import torch

    for q, d in ((q_nope, LAT), (q_rope, ROPE)):
        assert q.dtype == torch.bfloat16 and tuple(q.shape) == (rows, HEADS, d), (q.dtype, tuple(q.shape))
        assert q.stride(2) == 1 and all((q.data_ptr() + 2 * o) % 16 == 0 for o in (0, q.stride(0), q.stride(1)))
    assert kv.element_size() == 1 and kv.shape[-1] == KV_BYTES and kv.stride(0) == KV_BYTES
    assert kv.stride(-1) == 1 and kv.data_ptr() % 16 == 0
    assert slots.dtype == lens.dtype == torch.int32 and slots.is_contiguous() and lens.is_contiguous()
    assert slots.numel() == rows * TOPK and lens.numel() >= rows
    # ``dcp_vproj_a2a_hip``'s inputs as they are
    assert out.dtype == torch.bfloat16 and tuple(out.shape) == (rows, HEADS, LAT) and out.is_contiguous()
    assert lse.dtype == torch.float32 and tuple(lse.shape) == (rows, HEADS) and lse.is_contiguous()
    assert out.data_ptr() % 64 == 0


def sparse_partial_launch(
    key: SparsePartialBuild, *, q_nope, q_rope, kv, slots, lens, out, lse, sm_scale, scratch, words, tl=None,
) -> None:  # fmt: skip
    """q_nope [rows, 96, 512] and q_rope [rows, 96, 64] bf16 (any row and head stride), kv the rank's fp8_ds_mla
    rows [N, .., 656], slots [rows, 2048] of which row r reads its first lens[r] -> out [rows, 96, 512] bf16 and
    lse [rows, 96] fp32, natural. ``scratch``: ``scratch_bytes()`` of uncached memory, zero before the first
    launch and for these launches alone, which must run one after another; ``words``: the guard's."""
    import torch

    check_operands(key.rows, q_nope, q_rope, kv, slots, lens, out, lse)
    assert scratch.numel() >= scratch_bytes()
    assert (tl is not None) == key.timeline
    _run_compiled(
        build(key), q_nope.data_ptr(), 2 * q_nope.stride(0), 2 * q_nope.stride(1), q_rope.data_ptr(), 2 * q_rope.stride(0),
        2 * q_rope.stride(1), kv.data_ptr(), slots.data_ptr(), lens.data_ptr(), out.data_ptr(), lse.data_ptr(),
        scale_bits(sm_scale), scratch.data_ptr(), words.data_ptr(), 0 if tl is None else tl.data_ptr(),
        torch.cuda.current_stream(),
    )  # fmt: skip
