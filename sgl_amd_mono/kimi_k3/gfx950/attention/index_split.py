# SPDX-License-Identifier: Apache-2.0
"""The DSA indexer's scores and top-2048 of one request's verify rows, split over the 8 GPUs
(DCP1, where every rank holds the whole FP4 index), in one launch.

It replaces four launches a layer (aiter's FP4 row-group logits, then ``topk_select.cuh``'s
histogram, scatter and refine) that every rank ran on every key. ``index_plan`` has the leaves,
the bins and the bound on what is sent. A round:

    leaf CTAs     score their pages (page-64 e2m1 keys, the arithmetic of aiter's
                  ``pa_mqa_logits_fp4_rowgroup`` bit for bit) into LDS, bin the scores and push
                  each row's staircase to every rank; no score leaves the CTA otherwise
    a row's head  one CTA a row on every rank: the bin L from the staircases -> CUT
    leaf CTAs     push the row's keys in bins >= L, with their count, to every rank
    a row's head  the counts: past CAND keys, the next round's finer bins -> VERDICT; else done:
                  the exact top 2048 of the keys it got, as KV slots

Selected set: every key above the 2048th largest score and, of those equal to it, the ones at
the lowest positions (``topk_select.cuh`` takes them in arrival order, so its set differs from
run to run on such a tie). -0 equals +0. The list's order is a function of the scores alone, so
every rank writes the same bytes.

Hand-offs are quads (three words, the tag), one 16-byte store each. The exchange buffer needs no
second copy. A rank writes its staircase of round n + 1, or of the next launch, only after it
read all CUT and keys of round n; every rank's leaves sent those after their own head had read
every staircase of round n. The same holds for the keys, which follow a CUT that needed every
rank's staircase, sent after that rank's heads were done with the round before.
"""

import flydsl.compiler as flyc
import flydsl.expr as fx
import torch
from flydsl._mlir.dialects import llvm
from flydsl.expr import const_expr
from flydsl.expr import math as fmath
from flydsl.expr import range_constexpr, rocdl
from flydsl.expr.typing import Int32, Int64, T

from sgl_amd_mono.common import buffer_ops as bo
from sgl_amd_mono.common import guard
from sgl_amd_mono.common.launch import _run_compiled
from sgl_amd_mono.common.mx import FP4, mfma_scaled
from sgl_amd_mono.common.ops import (
    CM_DEV,
    CM_SYS,
    global_ptr,
    ld_i32,
    load_ptr64,
    peer_bases,
    permlane_swap,
    rsrc,
    uniform,
    wave_incl_scan,
)
from sgl_amd_mono.common.plan import BLOCKS, THREADS, WAVES, kernel_sources, key_tuple
from sgl_amd_mono.common.sync import Agrees, _spin
from sgl_amd_mono.kimi_k3.gfx950.attention import index_plan as ip
from sgl_amd_mono.kimi_k3.gfx950.attention.index_plan import (
    BINS,
    CAND,
    COUNT_BITS,
    HEADS,
    IDX_BITS,
    INLINE,
    INLINE_QUADS,
    PAGE,
    RANKS,
    ROW_GROUP,
    SLOTS,
    STAIR_QUADS,
    TOPK,
    IndexSplitBuild,
)
from sgl_amd_mono.kimi_k3.gfx950.stamps import stamp, stamp_begin, stamp_flush

SOURCES = kernel_sources(__name__)

ROW_THREADS = THREADS // ROW_GROUP
ROW_WAVES = WAVES // ROW_GROUP
PAGE_BYTES = PAGE * 64  # [4 K chunks][64 keys][16 B e2m1]
PAGE_SCALES = PAGE * 4  # [4 K chunks][16 columns][4 tiles] e8m0
DONE, AGAIN = 1, 2  # VERDICT's first word; AGAIN: mode << 8 | shift << 16 too
# LDS window words of a row
W_ACTIVE, W_MODE, W_LO, W_SHIFT = range(4)
# LDS result words of the scans
R_BIN, R_ABOVE, R_COUNT, R_LO, R_HI = 16, 17, 18, 24, 40
# start, scored, staircases out, CUT, keys out, keys in, selected, end; then CUT seen by a leaf,
# inline keys in, VERDICT out, VERDICT seen by a leaf
TL_POINTS = 12
NO_POS = (1 << 24) - 1  # a handed-out position that is none

U32 = fx.Uint32
_BUILDS: dict = {}
_STREAM = fx.Stream(None)


# ---------------------------------------------------------------- small pieces
def _vop(asm, *args):
    """One unpacked f32 op in asm: the SLP vectorizer would pair it into a packed op, which does
    not co-issue in an MFMA's shadow (as aiter's kernel)."""
    return fx.Float32(
        llvm.inline_asm(
            T.f32,
            [fx.Float32(x).ir_value() for x in args],
            asm,
            "=v" + ",v" * len(args),
            has_side_effects=False,
        )
    )


def _swap_add(off, x, y):
    a, b = permlane_swap(off, x.bitcast(Int32), y.bitcast(Int32))
    return _vop("v_add_f32 $0, $1, $2", a.bitcast(fx.Float32), b.bitcast(fx.Float32))


def _lds_barrier():
    """A barrier for LDS alone: ``gpu.barrier`` also waits for the global loads in flight."""
    fx.memory_fence(ordering=fx.AtomicOrdering.Release, syncscope="workgroup")
    rocdl.s_barrier()
    fx.memory_fence(ordering=fx.AtomicOrdering.Acquire, syncscope="workgroup")


def _v4(ptr):
    return fx.Vector(fx.ptr_load(ptr, result_type=fx.Vector.make_type(4, fx.Int32)))


def _gload4(addr):
    return fx.Vector(
        fx.ptr_load(
            fx.inttoptr(fx.PointerType.get(T.i32, fx.AddressSpace.Global, 16), addr),
            result_type=fx.Vector.make_type(4, fx.Int32),
        )
    )


def _gload1(addr):
    return fx.Int32(fx.generic_load(global_ptr(addr)))


def _add_lds(ptr, v):
    return fx.llvm.atomic_add(ptr, fx.Int32(v), syncscope="workgroup")


def _bit_length(v):
    return fx.Int32(32) - fx.Int32(fmath.ctlz(fx.Int32(v)))


def _order(x):
    """f32 -> an unsigned key that rises with it, -0 as +0."""
    b = x.bitcast(fx.Int32)
    b = (b == fx.Int32(-(1 << 31))).select(fx.Int32(0), b)
    return U32((b < 0).select(b ^ fx.Int32(-1), b ^ fx.Int32(-(1 << 31))))


@flyc.jit
def _scan(c, v, first, waves):
    """(exclusive prefix, total) of v in thread order over CTA waves first .. first + waves - 1."""
    lane, wave, red = c["lane"], c["wave"], c["red"]
    incl = wave_incl_scan(v, lane)
    _lds_barrier()
    if lane == 63:
        fx.ptr_store(incl, red + wave)
    _lds_barrier()
    before, tot = fx.Int32(0), fx.Int32(0)
    for w in range_constexpr(waves):
        n = fx.ptr_load(red + (first + w))
        before = before + (first + w < wave).select(n, 0)
        tot = tot + n
    return incl - v + before, tot


def _row_scan(c, v):
    return _scan(c, v, c["r"] * ROW_WAVES, ROW_WAVES)


def _put_quad(base, at, words, tag, cm):
    bo.buffer_store(
        fx.Vector.from_elements([fx.Int32(w) for w in words] + [tag], fx.Int32),
        rsrc(base),
        at * 4,
        cache_modifier=cm,
    )


def _push_quad(c, region, at, words, tag):
    """A quad to every rank's ``region``."""
    for p in range_constexpr(RANKS):
        _put_quad(c["bases"][p] + c["at"][region], at, words, tag, CM_SYS)


def _poll_quads(base, ats, tag, cm, wave_agrees=None):
    """The quads ``ats`` once each carries ``tag``: their three words, flat."""

    def load_all():
        words = []
        for at in ats:
            w = fx.Vector(
                bo.buffer_load(
                    rsrc(base), at * 4, vec_width=4, dtype=T.i32, cache_modifier=cm
                )
            )
            words += [w[e] for e in range(4)]
        return fx.Vector.from_elements(words, fx.Int32)

    def pending(v):
        bad = v[3] != tag
        for q in range_constexpr(1, len(ats)):
            bad = bad | (v[4 * q + 3] != tag)
        return bad

    v = _spin(load_all, pending, wave_agrees=wave_agrees)
    return [v[4 * q + e] for q in range(len(ats)) for e in range(3)]


def _zero_bins(ptr, i, n):
    """Thread ``i`` of ``n``'s share of a BINS-word histogram := 0."""
    zero = fx.Vector.filled(4, 0, fx.Int32)
    for q in range_constexpr(BINS // 4 // n):
        fx.ptr_store(zero, ptr + (i + q * n) * 4)


def _bins_down(ptr, i, n):
    """Thread ``i`` of ``n``'s BINS / n counts, its highest bin first, and that bin."""
    per = BINS // n
    top = fx.Int32(BINS - 1) - i * per
    vecs = [_v4(ptr + (top + 1 - per + 4 * v)) for v in range(per // 4)]
    return [vecs[(per - 1 - q) // 4][(per - 1 - q) % 4] for q in range(per)], top


# ---------------------------------------------------------------- scores
def _queries(c):
    """The CTA's rows: (e2m1 [mi], scale dword, half head weights [mi][4]) for this lane."""
    a, lane = c["args"], c["lane"]
    g, l = lane // 16, lane % 16
    rows = []
    for r in range_constexpr(ROW_GROUP):
        row = fx.Int64(c["s0"] + r)
        q = [
            _gload4(a["q"] + row * (HEADS * 64) + fx.Int64((mi * 16 + l) * 64 + g * 16))
            for mi in range(HEADS // 16)
        ]
        qs = _gload1(a["qs"] + row * 256 + fx.Int64(g * 64 + l * 4))
        w = [
            _gload4(
                a["w"] + row * (HEADS * 4) + fx.Int64((mi * 16 + g * 4) * 4)
            ).bitcast(fx.Float32)
            for mi in range(HEADS // 16)
        ]
        rows.append((q, qs, w))
    return rows


def _page_keys(c, phys):
    """This lane's 16 bytes of a page's four 16-key tiles, and the tiles' scale bytes."""
    a, lane = c["args"], c["lane"]
    g, l = lane // 16, lane % 16
    base = a["kv"] + fx.Int64(phys) * PAGE_BYTES + fx.Int64(g * (PAGE * 16) + l * 16)
    kv = [_gload4(base + fx.Int64(t * 256)) for t in range(4)]
    return kv, _gload1(
        a["ks"] + fx.Int64(phys) * PAGE_SCALES + fx.Int64(g * PAGE + l * 4)
    )


@flyc.jit
def _score_page(c, rows, i, kv, ks):
    """The leaf's page ``i``: lane k's score is key k's. Stored as an ordered key (0: past the
    row's end) and counted in the row's first bins."""
    lane = c["lane"]
    zero = fx.Vector.filled(4, 0.0, fx.Float32)
    per_tile = []
    for t in range_constexpr(4):
        rocdl.s_setprio(1)
        accs = [
            [
                mfma_scaled(q[mi], kv[t], zero, qs, ks, FP4, FP4, mi, t)
                for mi in range(HEADS // 16)
            ]
            for q, qs, _ in rows
        ]
        rocdl.s_setprio(0)
        sums = []
        for r in range_constexpr(ROW_GROUP):
            w, total = rows[r][2], None
            for mi in range_constexpr(HEADS // 16):
                for e in range_constexpr(4):
                    x = accs[r][mi][e]
                    rel = x + fmath.absf(x)
                    half = w[mi][e] * fx.Float32(0.5)
                    total = (
                        _vop("v_mul_f32 $0, $1, $2", rel, half)
                        if total is None
                        else _vop("v_fma_f32 $0, $1, $2, $3", rel, half, total)
                    )
            sums.append(total)
        per_tile.append(sums)
    pos = (ip.page_of(c["leaf"], i, c["leaves"]) << 6) + lane
    for r in range_constexpr(ROW_GROUP):
        p = [per_tile[t][r] for t in range(4)]
        lo = _swap_add(32, p[0], p[2])
        hi = _swap_add(32, p[1], p[3])
        u = _order(_swap_add(16, lo, hi))
        live = pos < c["ends"][r]
        fx.ptr_store(
            live.select(fx.Int32(u), fx.Int32(0)),
            c["sk"] + (r * c["leaf_keys"] + (i << 6) + lane),
        )
        if live:
            _add_lds(c["hist"] + (r * c["hist_words"] + fx.Int32(ip.bin_first(u))), 1)


@flyc.jit
def stage_score(c):
    """This CTA's pages of its rows' request, a page a wave at a time."""
    a, tid, wave = c["args"], c["tid"], c["wave"]
    r, rt = c["r"], c["rt"]
    _zero_bins(c["hist"] + r * c["hist_words"], rt, ROW_THREADS)
    if rt < 4:
        fx.ptr_store(
            (rt == W_ACTIVE).select(fx.Int32(1), fx.Int32(0)), c["win"] + (r * 4 + rt)
        )
    # issued together: the row ends decide which of the two pages are real
    last = c["table_pages"] - 1
    first = [
        ld_i32(
            a["table"],
            fx.min(ip.page_of(c["leaf"], wave + WAVES * j, c["leaves"]), last),
        )
        for j in range(2)
    ]
    rows = _queries(c)
    n = c["leaf_pages"]
    steps = uniform((n > wave).select((n - wave + WAVES - 1) // WAVES, 0))
    # a step past the end reads the page before it again, or page 0: its keys go unused
    p0 = (steps > 0).select(first[0], fx.Int32(0))
    p1 = (steps > 1).select(first[1], p0)
    kv0, ks0 = _page_keys(c, uniform(p0))
    kv1, ks1 = _page_keys(c, uniform(p1))
    _lds_barrier()
    if steps > 0:
        _score_page(c, rows, wave, kv0, ks0)
    if steps > 1:
        _score_page(c, rows, wave + WAVES, kv1, ks1)
    for j in range(fx.Int32(2), steps, fx.Int32(1)):
        i = wave + WAVES * fx.Int32(j)
        phys = ld_i32(a["table"], ip.page_of(c["leaf"], i, c["leaves"]))
        kv, ks = _page_keys(c, uniform(phys))
        _score_page(c, rows, i, kv, ks)
    _lds_barrier()


# ---------------------------------------------------------------- a round
def _window(c):
    """The row's (active, mode, lo, shift)."""
    w = [fx.ptr_load(c["win"] + (c["r"] * 4 + e)) for e in range(4)]
    return w[W_ACTIVE] != 0, U32(w[W_MODE]), U32(w[W_LO]), U32(w[W_SHIFT])


def _bin_of(c, u, idx, win):
    """The bin of the leaf's key ``idx``; -1 below the window or past the row's end."""
    _, mode, lo, shift = win
    pos = U32((ip.page_of(c["leaf"], idx >> 6, c["leaves"]) << 6) + (idx & 63))
    b = (mode == ip.M_KEY).select(ip.bin_key(u, lo, shift), ip.bin_pos(u, lo, pos))
    b = (mode == ip.M_FIRST).select(ip.bin_first(u), b)
    inside = (u != 0) & ((mode == ip.M_FIRST) | (u >= lo))
    return inside.select(fx.Int32(b), fx.Int32(-1))


def _fill_down(words, last):
    """Each zero word takes the next one's value, the last ``last``."""
    out = list(words)
    for i in range_constexpr(len(out)):
        j = len(out) - 1 - i
        last = (out[j] == 0).select(last, out[j])
        out[j] = last
    return out


def _pick(values, i):
    v = values[0]
    for k in range_constexpr(1, len(values)):
        v = (i == k).select(values[k], v)
    return v


@flyc.jit
def stage_stairs(c, tag):
    """Each active row's staircase from its bins, to every rank."""
    r, rt, lane = c["r"], c["rt"], c["lane"]
    st = c["stairs"] + r * (SLOTS + 4)
    if rt < SLOTS:
        fx.ptr_store(fx.Int32(0), st + rt)
    counts, top = _bins_down(c["hist"] + r * c["hist_words"], rt, ROW_THREADS)
    mine = counts[0]
    for q in range_constexpr(1, len(counts)):
        mine = mine + counts[q]
    run, total = _row_scan(c, mine)
    for q in range_constexpr(len(counts)):
        before = _bit_length(run)
        run = run + counts[q]
        after = _bit_length(run)
        if const_expr(c["one_store"]):
            # the slots before .. after - 1 all take this bin: stored in the last, read down
            # below. A store a slot under its own condition is 192 of them, which no wave skips
            if after != before:
                fx.ptr_store(((top - q) << COUNT_BITS) | run, st + (after - 1))
        else:
            if after != before:
                for j in range_constexpr(SLOTS):
                    if (before <= j) & (j < after):
                        fx.ptr_store(((top - q) << COUNT_BITS) | run, st + j)
    _lds_barrier()
    active = _window(c)[0]
    if active & (rt < STAIR_QUADS):
        # a power the leaf does not reach: all its keys, at the bottom bin
        if const_expr(c["one_store"]):
            slots = _fill_down([fx.ptr_load(st + j) for j in range(SLOTS)], total)
            words = [_pick(slots[e::3], rt) for e in range(3)]
        else:
            words = [fx.ptr_load(st + (rt * 3 + e)) for e in range(3)]
            words = [(w == 0).select(total, w) for w in words]
        at = ((c["s0"] + r) * c["leaves"] + c["leaf"]) * STAIR_QUADS + rt
        _push_quad(c, "stairs", at, words, tag)


@flyc.jit
def _scan_bins(c, want):
    """The CTA's hist: the highest bin at which the count from the top reaches ``want`` ->
    LDS (bin, count above it, count in it); zeros if none does."""
    tid, res = c["tid"], c["red"]
    counts, top = _bins_down(c["hist"], tid, THREADS)
    mine = counts[0]
    for q in range_constexpr(1, len(counts)):
        mine = mine + counts[q]
    if tid < 3:
        fx.ptr_store(fx.Int32(0), res + (R_BIN + tid))
    run, _ = _scan(c, mine, 0, WAVES)
    for q in range_constexpr(len(counts)):
        above = run
        run = run + counts[q]
        if (above < want) & (run >= want):
            fx.ptr_store(top - q, res + R_BIN)
            fx.ptr_store(above, res + R_ABOVE)
            fx.ptr_store(counts[q], res + R_COUNT)
    _lds_barrier()


@flyc.jit
def stage_cut(c, tag):
    """The head's row: every leaf's staircase as weights on its bins -> L -> CUT."""
    tid = c["tid"]
    _zero_bins(c["hist"], tid, THREADS)
    _lds_barrier()
    at = (c["head_row"] * c["leaves"] + tid) * STAIR_QUADS
    if tid < c["leaves"]:
        words = _poll_quads(
            c["own"] + c["at"]["stairs"],
            [at + q for q in range(STAIR_QUADS)],
            tag,
            CM_SYS,
            wave_agrees=Agrees.OWN_ADDRESS,
        )
        prev = fx.Int32(0)
        for j in range_constexpr(SLOTS):
            count = words[j] & ((1 << COUNT_BITS) - 1)
            if count > prev:
                _add_lds(c["hist"] + (words[j] >> COUNT_BITS), count - prev)
            prev = count
    _lds_barrier()
    _scan_bins(c, fx.Int32(TOPK))
    if tid == 0:
        cut = fx.ptr_load(c["red"] + R_BIN)
        zero = fx.Int32(0)
        _put_quad(
            c["own"] + c["at"]["cut"], c["head_row"], [cut, zero, zero], tag, CM_DEV
        )


@flyc.jit
def stage_send(c, tag):
    """Each active row's keys in bins >= L, compacted in LDS in the bins' place, to every rank:
    (count, key 0, its place), then two keys and their places a quad."""
    r, rt = c["r"], c["rt"]
    win = _window(c)
    active = win[0]
    s = c["s0"] + r
    cut = fx.Int32(0)
    if active:
        cut = _poll_quads(c["own"] + c["at"]["cut"], [s], tag, CM_DEV)[0]
    stamp(c["on"], c["tls"], c["tid"], 8)
    keys = c["sk"] + r * c["leaf_keys"]
    comp = c["hist"] + r * c["hist_words"]
    n = active.select(c["leaf_pages"] << 6, fx.Int32(0))
    mine = fx.Int32(0)
    for k in range(rt, n, fx.Int32(ROW_THREADS)):
        k = fx.Int32(k)
        hit = _bin_of(c, U32(fx.ptr_load(keys + k)), k, win) >= cut
        mine = mine + hit.select(fx.Int32(1), fx.Int32(0))
    off, total = _row_scan(c, mine)
    for k in range(rt, n, fx.Int32(ROW_THREADS)):
        k = fx.Int32(k)
        u = fx.ptr_load(keys + k)
        hit = _bin_of(c, U32(u), k, win) >= cut
        if hit:
            fx.ptr_store(u, comp + 2 * off)
            fx.ptr_store(k, comp + (2 * off + 1))
        off = off + hit.select(fx.Int32(1), fx.Int32(0))
    _lds_barrier()
    entry = s * c["leaves"] + c["leaf"]

    def pair(e):
        """Keys e and e + 1 (past the count: whatever the words hold)."""
        k0, k1 = fx.ptr_load(comp + (2 * e + 1)), fx.ptr_load(comp + (2 * e + 3))
        place = (k0 & ((1 << IDX_BITS) - 1)) | (k1 << IDX_BITS)
        return [fx.ptr_load(comp + 2 * e), fx.ptr_load(comp + (2 * e + 2)), place]

    if active:
        if rt < INLINE_QUADS:
            words = pair(fx.max(2 * rt - 1, fx.Int32(0)))
            head = [total, fx.ptr_load(comp), fx.ptr_load(comp + 1)]
            words = [(rt == 0).select(h, w) for h, w in zip(head, words)]
            _push_quad(c, "keys", ip.key_quad(entry, rt, c["entries"]), words, tag)
        more = fx.max(total - (INLINE - 1), fx.Int32(0)) >> 1
        for k in range(rt, more, fx.Int32(ROW_THREADS)):
            k = fx.Int32(k)
            at = ip.key_quad(entry, INLINE_QUADS + k, c["entries"])
            _push_quad(c, "keys", at, pair(INLINE + 2 * k), tag)


@flyc.jit
def _store_key(c, live, e, u, place, leaf):
    """Candidate e := (ordered key, leaf << IDX_BITS | place in the leaf)."""
    if live:
        fx.ptr_store(fx.Int32(u), c["ent"] + 2 * e)
        fx.ptr_store((leaf << IDX_BITS) | place, c["ent"] + (2 * e + 1))


@flyc.jit
def stage_head(c, tag):
    """The head's row: the leaves' counts -> VERDICT; at most CAND keys: the row's slots."""
    tid, leaves = c["tid"], c["leaves"]
    s, red = c["head_row"], c["red"]
    keys = c["own"] + c["at"]["keys"]
    mask = (1 << IDX_BITS) - 1
    words = _poll_quads(
        keys,
        [ip.key_quad(s * leaves + tid, q, c["entries"]) for q in range(INLINE_QUADS)],
        tag,
        CM_SYS,
        wave_agrees=Agrees.OWN_ADDRESS,
    )
    count = words[0]
    inline = fx.min(count, fx.Int32(INLINE))
    more = fx.max(count - (INLINE - 1), fx.Int32(0)) >> 1
    in_off, in_all = _scan(c, inline, 0, WAVES)
    stamp(c["on"], c["tls"], tid, 9)
    ex_off, ex_all = _scan(c, count - inline, 0, WAVES)
    q_off, q_all = _scan(c, more, 0, WAVES)
    n = in_all + ex_all
    fits = n <= CAND
    if tid == 0:
        w = [fx.ptr_load(c["win"] + (c["cta"] * 4 + e)) for e in range(4)]
        cut = U32(fx.ptr_load(red + R_BIN))  # stage_cut's
        mode, lo, shift = ip.next_window(
            U32(w[W_MODE]), U32(w[W_LO]), U32(w[W_SHIFT]), cut
        )
        again = fx.Int32(AGAIN) | (fx.Int32(mode) << 8) | (fx.Int32(shift) << 16)
        _put_quad(
            c["own"] + c["at"]["verdict"],
            s,
            [fits.select(fx.Int32(DONE), again), fx.Int32(lo), fx.Int32(0)],
            tag,
            CM_DEV,
        )
    stamp(c["on"], c["tls"], tid, 10)
    if fits:
        _store_key(c, count > 0, in_off, words[1], words[2] & mask, tid)
        for e in range_constexpr(1, INLINE):
            q = (e + 1) // 2
            half = (e + 1) % 2
            place = (words[3 * q + 2] >> (IDX_BITS * half)) & mask
            _store_key(c, count > e, in_off + e, words[3 * q + half], place, tid)
        fx.ptr_store(q_off, c["leaf_tab"] + tid)
        fx.ptr_store(in_all + ex_off, c["leaf_tab"] + (leaves + tid))
        fx.ptr_store(count, c["leaf_tab"] + (2 * leaves + tid))
        _lds_barrier()
        for x in range(tid, q_all, fx.Int32(THREADS)):
            x = fx.Int32(x)
            # the last leaf whose first quad is at or below x
            leaf = fx.Int32(0)
            for b in range_constexpr(9):
                t = leaf + (256 >> b)
                leaf = (fx.ptr_load(c["leaf_tab"] + t) <= x).select(t, leaf)
            k = x - fx.ptr_load(c["leaf_tab"] + leaf)
            e = fx.ptr_load(c["leaf_tab"] + (leaves + leaf)) + 2 * k
            left = fx.ptr_load(c["leaf_tab"] + (2 * leaves + leaf)) - INLINE - 2 * k
            at = ip.key_quad(s * leaves + leaf, INLINE_QUADS + k, c["entries"])
            got = _poll_quads(keys, [at], tag, CM_SYS, wave_agrees=Agrees.OWN_ADDRESS)
            _store_key(c, left > 0, e, got[0], got[2] & mask, leaf)
            _store_key(c, left > 1, e + 1, got[1], (got[2] >> IDX_BITS) & mask, leaf)
        _lds_barrier()
        stamp(c["on"], c["tls"], tid, 5)
        stage_final(c, n)
        stamp(c["on"], c["tls"], tid, 6)


def _place_pos(c, place):
    """A candidate's position in its row."""
    idx = place & ((1 << IDX_BITS) - 1)
    return (ip.page_of(place >> IDX_BITS, idx >> 6, c["leaves"]) << 6) + (idx & 63)


@flyc.jit
def _key_range(c, n):
    """(smallest, largest) candidate key of the CTA's n."""
    tid, lane, wave, red = c["tid"], c["lane"], c["wave"], c["red"]
    lo, hi = U32(0xFFFFFFFF), U32(0)
    for e in range(tid, n, fx.Int32(THREADS)):
        u = U32(fx.ptr_load(c["ent"] + 2 * fx.Int32(e)))
        lo, hi = fx.min(lo, u), fx.max(hi, u)
    lo = U32(fx.coop.warp_reduce(lo, fx.ReductionOp.MIN, width=64))
    hi = U32(fx.coop.warp_reduce(hi, fx.ReductionOp.MAX, width=64))
    if lane == 0:
        fx.ptr_store(fx.Int32(lo), red + (R_LO + wave))
        fx.ptr_store(fx.Int32(hi), red + (R_HI + wave))
    _lds_barrier()
    for w in range_constexpr(WAVES):
        lo = fx.min(lo, U32(fx.ptr_load(red + (R_LO + w))))
        hi = fx.max(hi, U32(fx.ptr_load(red + (R_HI + w))))
    return lo, hi


@flyc.jit
def _find_last(c, n):
    """(v, p): the TOPK first of the n > TOPK candidates, by key then position, are those with
    key > v, or key == v and position <= p. A radix search from the top varying bit: 12 bits a
    pass over the keys in the last pass's bin, then over the positions of the keys equal to v."""
    tid = c["tid"]
    lo, hi = _key_range(c, n)
    # a pass counts the z with (z - lo) >> top == 0
    top = fx.max(_bit_length(fx.Int32(hi - lo)), fx.Int32(12))
    need, by_pos, going = fx.Int32(TOPK), fx.Int32(0), fx.Int32(1)
    v, p = U32(0), fx.Int32(-1)
    while going != 0:
        shift = fx.max(top - 12, fx.Int32(0))
        _zero_bins(c["hist"], tid, THREADS)
        _lds_barrier()
        for e in range(tid, n, fx.Int32(THREADS)):
            e = fx.Int32(e)
            u = U32(fx.ptr_load(c["ent"] + 2 * e))
            pos = _place_pos(c, fx.ptr_load(c["ent"] + (2 * e + 1)))
            z = (by_pos != 0).select(U32(ip.POS_TOP) - U32(pos), u)
            mine = ((by_pos == 0) | (u == v)) & (z >= lo)
            # a shift by 32 is one by 0 on the hardware
            mine = mine & ((top >= 32) | (((z - lo) >> U32(top & 31)) == 0))
            if mine:
                _add_lds(c["hist"] + fx.Int32((z - lo) >> U32(shift)), 1)
        _lds_barrier()
        _scan_bins(c, need)
        b = fx.ptr_load(c["red"] + R_BIN)
        rem = need - fx.ptr_load(c["red"] + R_ABOVE)
        whole = fx.ptr_load(c["red"] + R_COUNT) == rem
        start = lo + (U32(b) << U32(shift))
        one = (shift == 0) & (by_pos == 0)
        # the bin whole: a cut below its first z; one key: on to positions; else into the bin
        key_done = whole & (by_pos == 0)
        pos_done = whole & (by_pos != 0)
        v = key_done.select(start - U32(1), (one & (by_pos == 0)).select(start, v))
        p = pos_done.select(fx.Int32(U32(ip.POS_TOP) - start), p)
        going = whole.select(fx.Int32(0), fx.Int32(1))
        lo = one.select(U32(0), start)
        top = one.select(fx.Int32(ip.POS_BITS), shift)
        by_pos = one.select(fx.Int32(1), by_pos)
        need = rem
        _lds_barrier()
    return v, p


@flyc.jit
def stage_final(c, n):
    """The row's slots from its n candidates: min(n, TOPK) of them, then -1."""
    a, tid, s = c["args"], c["tid"], c["head_row"]
    v, p = U32(0), fx.Int32(-1)
    if n > TOPK:
        v, p = _find_last(c, n)
    mine = fx.Int32(0)
    for e in range(tid, n, fx.Int32(THREADS)):
        e = fx.Int32(e)
        u = U32(fx.ptr_load(c["ent"] + 2 * e))
        pos = _place_pos(c, fx.ptr_load(c["ent"] + (2 * e + 1)))
        hit = (u > v) | ((u == v) & (pos <= p))
        mine = mine + hit.select(fx.Int32(1), fx.Int32(0))
    off, total = _scan(c, mine, 0, WAVES)
    # the positions gathered in the bins' place, then a page lookup each, all issued together
    for e in range(tid, n, fx.Int32(THREADS)):
        e = fx.Int32(e)
        u = U32(fx.ptr_load(c["ent"] + 2 * e))
        pos = _place_pos(c, fx.ptr_load(c["ent"] + (2 * e + 1)))
        hit = (u > v) | ((u == v) & (pos <= p))
        if hit & (off < TOPK):
            fx.ptr_store(pos, c["hist"] + off)
        off = off + hit.select(fx.Int32(1), fx.Int32(0))
    _lds_barrier()
    outs = [tid + THREADS * q for q in range(TOPK // THREADS)]
    if const_expr(c["positions"] is not None):
        # the attention of the same launch reads them: every thread's four as one quad
        w = [
            (o < total).select(fx.ptr_load(c["hist"] + o), fx.Int32(NO_POS))
            for o in outs
        ]
        words = [
            w[0] | (w[1] << 24),
            fx.Int32(U32(w[1]) >> U32(8)) | (w[2] << 16),
            fx.Int32(U32(w[2]) >> U32(16)) | (w[3] << 8),
        ]
        _put_quad(c["positions"], s * THREADS + tid, words, c["tag"], CM_DEV)
        return
    poss = [
        (o < total).select(fx.ptr_load(c["hist"] + o), fx.Int32(0)) for o in outs
    ]
    pages = [ld_i32(a["table"], pos >> 6) for pos in poss]
    for q in range_constexpr(len(outs)):
        slot = (pages[q] << 6) | (poss[q] & 63)
        bo.buffer_store(
            (outs[q] < total).select(slot, fx.Int32(-1)),
            rsrc(a["out"]),
            s * TOPK + outs[q],
        )


@flyc.jit
def stage_next(c, tag):
    """Each active row's verdict: done, or its next window and its keys' bins in it."""
    r, rt = c["r"], c["rt"]
    active = _window(c)[0]
    code, lo = fx.Int32(DONE), fx.Int32(0)
    if active:
        got = _poll_quads(
            c["own"] + c["at"]["verdict"], [c["s0"] + r], tag, CM_DEV
        )
        code, lo = got[0], got[1]
    stamp(c["on"], c["tls"], c["tid"], 11)
    again = (code & 0xFF) == AGAIN
    # the row's words may still be read above
    _lds_barrier()
    if rt == 0:
        w = c["win"] + r * 4
        fx.ptr_store(again.select(fx.Int32(1), fx.Int32(0)), w + W_ACTIVE)
        fx.ptr_store((code >> 8) & 0xFF, w + W_MODE)
        fx.ptr_store(lo, w + W_LO)
        fx.ptr_store(code >> 16, w + W_SHIFT)
    _zero_bins(c["hist"] + r * c["hist_words"], rt, ROW_THREADS)
    _lds_barrier()
    win = _window(c)
    n = again.select(c["leaf_pages"] << 6, fx.Int32(0))
    for k in range(rt, n, fx.Int32(ROW_THREADS)):
        k = fx.Int32(k)
        u = U32(fx.ptr_load(c["sk"] + (r * c["leaf_keys"] + k)))
        b = _bin_of(c, u, k, win)
        if b >= 0:
            _add_lds(c["hist"] + (r * c["hist_words"] + b), 1)
    going = fx.Int32(0)
    for q in range_constexpr(ROW_GROUP):
        going = going | fx.ptr_load(c["win"] + (q * 4 + W_ACTIVE))
    _lds_barrier()
    return going


@flyc.jit
def rounds(c, base_tag):
    """Rounds until every row of the CTA is done. The head serves row group row ``cta``."""
    on, tls, tid = c["on"], c["tls"], c["tid"]
    is_head = c["cta"] < ROW_GROUP
    level, going = fx.Int32(0), fx.Int32(1)
    while going != 0:
        tag = base_tag | level
        head_on = is_head & (
            fx.ptr_load(c["win"] + (fx.min(c["cta"], ROW_GROUP - 1) * 4 + W_ACTIVE)) != 0
        )
        stage_stairs(c, tag)
        stamp(on, tls, tid, 2)
        _lds_barrier()
        if head_on:
            stage_cut(c, tag)
            stamp(on, tls, tid, 3)
        _lds_barrier()
        stage_send(c, tag)
        stamp(on, tls, tid, 4)
        _lds_barrier()
        if head_on:
            stage_head(c, tag)
        _lds_barrier()
        going = stage_next(c, tag)
        level = level + 1


# ---------------------------------------------------------------- the launch
def context(
    key, lds, args, *, tid, bid, row_ends, cap, exchange, rank, epoch, layer, on, tls,
    positions=None,
):  # fmt: skip
    """The stages' names for this thread, and the launch's tag. ``lds``: name -> i32 pointer.
    ``positions``: where the heads hand the selected positions out as quads, a thread's four
    a quad, [row][thread]; None: they write the KV slots to ``args["out"]``."""
    leaves, ctas = key.leaves, key.ctas
    # a request's row groups on CTAs ``ctas`` apart: consecutive CTAs go to
    # different XCDs, so a page's readers share an L2
    group, cta = bid // ctas, bid % ctas
    s0 = group * ROW_GROUP
    leaf = cta * RANKS + rank
    ends = [
        uniform(fx.min(fx.max(ld_i32(row_ends, s0 + r), fx.Int32(0)), cap))
        for r in range(ROW_GROUP)
    ]
    longest = ends[0]
    for r in range_constexpr(1, ROW_GROUP):
        longest = fx.max(longest, ends[r])
    e = uniform(ld_i32(epoch, 0))
    tag = (e << 11) | ((layer & 127) << 4) | 8  # | the round
    c = {
        "tid": tid, "lane": tid % 64, "wave": tid // 64, "cta": cta, "s0": s0,
        "r": tid // ROW_THREADS, "rt": tid % ROW_THREADS, "head_row": s0 + cta,
        "leaf": leaf, "leaves": leaves, "leaf_keys": key.leaf_keys,
        "leaf_pages": uniform(ip.pages_on(leaf, (longest + PAGE - 1) >> 6, leaves)),
        "table_pages": cap >> 6, "entries": key.rows * leaves,
        "hist_words": ip.hist_words(key), "ends": ends, "on": on, "tls": tls,
        "own": load_ptr64(exchange, rank), "bases": peer_bases(exchange, RANKS),
        "at": {n: fx.Int64(o) for n, (o, _) in ip.region_layout(key).items()},
        "positions": positions, "tag": tag, "one_store": key.one_store, **lds, "args": args,
    }  # fmt: skip
    return c, tag


def build(key: IndexSplitBuild):
    if key in _BUILDS:
        return _BUILDS[key]
    from sgl_amd_mono.kimi_k3.gfx950.layer import flags_offset

    assert ip.supported(key.rows, key.pages), key
    leaves, hist_words = key.leaves, ip.hist_words(key)
    flags = flags_offset()

    @fx.struct
    class Smem:
        sk: fx.Array[fx.Int32, ROW_GROUP * key.leaf_keys, 16]
        hist: fx.Array[fx.Int32, ROW_GROUP * hist_words, 16]
        ent: fx.Array[fx.Int32, 2 * CAND, 16]
        leaf_tab: fx.Array[fx.Int32, 3 * leaves, 16]
        stairs: fx.Array[fx.Int32, ROW_GROUP * (SLOTS + 4), 16]
        win: fx.Array[fx.Int32, ROW_GROUP * 4, 16]
        red: fx.Array[fx.Int32, 48, 16]
        tls: fx.Array[fx.Int64, TL_POINTS if key.timeline else 1, 16]

    keyed = (*key_tuple(key, SOURCES), ("flags", flags))
    name = f"k3_mono_index_split_s{key.rows}_p{key.pages}_t{int(key.timeline)}"
    name += "_st" if key.one_store else ""

    @flyc.kernel(name=name, known_block_size=[THREADS, 1, 1])
    def index_split(
        q: Int64, qs: Int64, w: Int64, kv: Int64, ks: Int64, table: Int64, row_ends: Int64,
        cap: Int32, out: Int64, exchange: Int64, peers: Int64, rank: Int32, epoch: Int64,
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
            c, tag = context(
                key,
                {
                    "sk": lds.sk.ptr, "hist": lds.hist.ptr, "ent": lds.ent.ptr,
                    "leaf_tab": lds.leaf_tab.ptr, "stairs": lds.stairs.ptr,
                    "win": lds.win.ptr, "red": lds.red.ptr,
                },
                {"q": q, "qs": qs, "w": w, "kv": kv, "ks": ks, "table": table, "out": out},
                tid=tid, bid=bid, row_ends=row_ends, cap=cap, exchange=exchange, rank=rank,
                epoch=epoch, layer=layer, on=on, tls=tls,
            )  # fmt: skip
            stage_score(c)
            stamp(on, tls, tid, 1)
            rounds(c, tag)
            stamp(on, tls, tid, 7)
            stamp_flush(on, tls, tl, tid, bid, TL_POINTS)

    @flyc.jit
    def launch(
        q: Int64, qs: Int64, w: Int64, kv: Int64, ks: Int64, table: Int64, row_ends: Int64,
        cap: Int32, out: Int64, exchange: Int64, peers: Int64, rank: Int32, epoch: Int64,
        layer: Int32, tl: Int64, stream: fx.Stream = _STREAM,
    ):  # fmt: skip
        _ = keyed
        index_split(
            q, qs, w, kv, ks, table, row_ends, cap, out, exchange, peers, rank, epoch, layer, tl,
        ).launch(grid=(BLOCKS,), block=(THREADS,), stream=stream)  # fmt: skip

    _BUILDS[key] = launch
    return launch


def check_operands(
    key, query, scale, weights, payload, pscale, table, row_ends, out
) -> int:
    """The keys the table can name, once every operand is what the kernel reads."""
    rows = key.rows
    cap = min(table.shape[0], key.pages * key.leaves) * PAGE
    assert table.shape[0] <= key.pages * key.leaves, (table.shape, key)
    for t, dtype, shape in (
        (query, torch.uint8, (rows, HEADS, 64)),
        (scale, torch.uint8, (rows, 256)),
        (weights, torch.float32, (rows, HEADS)),
        (payload, torch.uint8, (payload.shape[0], PAGE_BYTES)),
        (pscale, torch.uint8, (payload.shape[0], PAGE_SCALES)),
        (table, torch.int32, (table.shape[0],)),
        (row_ends, torch.int32, (rows,)),
        (out, torch.int32, (rows, TOPK)),
    ):
        assert t.dtype == dtype and tuple(t.shape) == shape and t.is_contiguous(), (
            t.dtype, tuple(t.shape), shape, t.is_contiguous(),
        )  # fmt: skip
        assert t.data_ptr() % (16 if t.dtype != torch.int32 else 4) == 0
    return cap


def index_split_launch(
    key: IndexSplitBuild, *, query, scale, weights, payload, pscale, table, row_ends, out,
    exchange, peers, rank, epoch, layer, tl=None,
):  # fmt: skip
    """query [S, 32, 64] and scale [S, 256] uint8 (``Fp4IndexQuery``), weights [S, 32] f32,
    payload [pages, 4096] and pscale [pages, 256] uint8 (the pool's FP4 index), table [cols]
    int32 (the request's page table), row_ends [S] int32, out [S, 2048] int32. ``exchange`` and
    ``peers``: the address tables of the exchange buffer and of the guard flags' peer buffer.
    Rows past the table's keys stop at them."""
    cap = check_operands(
        key, query, scale, weights, payload, pscale, table, row_ends, out
    )
    _run_compiled(
        build(key),
        query.data_ptr(), scale.data_ptr(), weights.data_ptr(), payload.data_ptr(),
        pscale.data_ptr(), table.data_ptr(), row_ends.data_ptr(), cap, out.data_ptr(),
        exchange.data_ptr(), peers.data_ptr(), rank, epoch.data_ptr(), layer,
        0 if tl is None else tl.data_ptr(), torch.cuda.current_stream(),
    )  # fmt: skip
