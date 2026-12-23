# SPDX-License-Identifier: Apache-2.0
"""The 16-row DCP1 selector: share the score, cut and refinement with the 8-row launch.

Every leaf holds up to 4160 keys. Compact just indices into the old bins, and read
scores back in sk. A row has 256 leaves so only half the head CTA does the leaf
scan. Keep every wave participating in the barriers and the extra-quad gather.
"""

import flydsl.compiler as flyc
import flydsl.expr as fx
import torch
from flydsl.expr import range_constexpr

from sgl_amd_mono.common.ops import (
    CM_DEV, CM_SYS, ld_i32, load_ptr64, peer_bases, uniform,
)
from sgl_amd_mono.common.plan import THREADS, WAVES
from sgl_amd_mono.common.sync import Agrees
from sgl_amd_mono.kimi_k3.gfx950.attention import index_plan as ip
from sgl_amd_mono.kimi_k3.gfx950.attention.index_split import (
    AGAIN, CAND, DONE, HEADS, INLINE, INLINE_QUADS, NO_POS, PAGE, PAGE_BYTES, PAGE_SCALES,
    RANKS, ROW_GROUP, ROW_THREADS, R_ABOVE, R_BIN, R_COUNT, R_HI, R_LO, TOPK, U32, W_ACTIVE, W_LO,
    W_MODE, W_SHIFT, _add_lds, _bin_of, _bit_length, _lds_barrier, _poll_quads, _push_quad, _put_quad,
    _row_scan, _scan, _scan_bins, _window, _zero_bins, stage_cut, stage_next, stage_stairs,
)
from sgl_amd_mono.kimi_k3.gfx950.attention.index_plan import POS_BITS, POS_TOP
from sgl_amd_mono.kimi_k3.gfx950.stamps import stamp
from sgl_amd_mono.kimi_k31.gfx950.dsa16.index_plan import IDX_BITS, hist_words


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
            fx.ptr_store(k, comp + off)
        off = off + hit.select(fx.Int32(1), fx.Int32(0))
    _lds_barrier()
    entry = s * c["leaves"] + c["leaf"]

    def pair(e):
        """Re-read the selected scores in sk. Never index by a stale place past total."""
        k0 = (e < total).select(fx.ptr_load(comp + e), fx.Int32(0))
        k1 = (e + 1 < total).select(fx.ptr_load(comp + (e + 1)), fx.Int32(0))
        return [fx.ptr_load(keys + k0), fx.ptr_load(keys + k1), k0 | (k1 << IDX_BITS)]

    if active:
        if rt < INLINE_QUADS:
            words = pair(fx.max(2 * rt - 1, fx.Int32(0)))
            head = [total, words[0], words[2] & ((1 << IDX_BITS) - 1)]
            words = [(rt == 0).select(h, w) for h, w in zip(head, words)]
            _push_quad(c, "keys", ip.key_quad(entry, rt, c["entries"]), words, tag)
        more = fx.max(total - (INLINE - 1), fx.Int32(0)) >> 1
        for k in range(rt, more, fx.Int32(ROW_THREADS)):
            k = fx.Int32(k)
            at = ip.key_quad(entry, INLINE_QUADS + k, c["entries"])
            _push_quad(c, "keys", at, pair(INLINE + 2 * k), tag)
        # Only the overflow quads can sit unused for a whole 28-bit generation
        # cycle. Every half cycle, in round zero, have their sole writer invalidate
        # all those it didn't send. No live reader can ask for them this round.
        if (tag & 0x7FFFFFFF) == 8:
            for k in range(rt + more, fx.Int32(c["extra"]), fx.Int32(ROW_THREADS)):
                at = ip.key_quad(entry, INLINE_QUADS + fx.Int32(k), c["entries"])
                _push_quad(c, "keys", at, [fx.Int32(0)] * 3, fx.Int32(0))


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
        [ip.key_quad(s * leaves + tid % leaves, q, c["entries"]) for q in range(INLINE_QUADS)],
        tag,
        CM_SYS,
        wave_agrees=Agrees.OWN_ADDRESS,
    )
    count = (tid < leaves).select(words[0], fx.Int32(0))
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
        if tid < leaves:
            fx.ptr_store(q_off, c["leaf_tab"] + tid)
            fx.ptr_store(in_all + ex_off, c["leaf_tab"] + (leaves + tid))
            fx.ptr_store(count, c["leaf_tab"] + (2 * leaves + tid))
        _lds_barrier()
        for x in range(tid, q_all, fx.Int32(THREADS)):
            x = fx.Int32(x)
            # the last leaf whose first quad is at or below x
            leaf = fx.Int32(0)
            for b in range_constexpr(c["leaf_bits"]):
                t = leaf + ((leaves // 2) >> b)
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
            z = (by_pos != 0).select(U32(POS_TOP) - U32(pos), u)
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
        p = pos_done.select(fx.Int32(U32(POS_TOP) - start), p)
        going = whole.select(fx.Int32(0), fx.Int32(1))
        lo = one.select(U32(0), start)
        top = one.select(fx.Int32(POS_BITS), shift)
        by_pos = one.select(fx.Int32(1), by_pos)
        need = rem
        _lds_barrier()
    return v, p


@flyc.jit
def stage_final(c, n):
    """The row's slots from its n candidates: min(n, TOPK) of them, then -1."""
    tid, s = c["tid"], c["head_row"]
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
    # HIP accepts an unordered list. Store one quad per thread, padding short rows with -1.
    w = [
        (o < total).select(fx.ptr_load(c["hist"] + o), fx.Int32(NO_POS))
        for o in outs
    ]
    a = c["args"]
    pages = [ld_i32(a["table"], (p != NO_POS).select(p >> 6, fx.Int32(0))) for p in w]
    slots = [
        (p != NO_POS).select((page << 6) | (p & 63), fx.Int32(-1))
        for p, page in zip(w, pages)
    ]
    _put_quad(a["out"], s * THREADS + tid, slots[:3], slots[3], CM_DEV)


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
    key, lds, args, *, tid, bid, row_ends, cap, exchange, rank, stride, on, tls,
):  # fmt: skip
    """Select this row group's request table using its original stride in pages."""
    leaves, ctas = key.leaves, key.ctas
    # a request's row groups on CTAs ``ctas`` apart: consecutive CTAs go to
    # different XCDs, so a page's readers share an L2
    group, cta = bid // ctas, bid % ctas
    s0 = group * ROW_GROUP
    args = {**args, "table": args["table"] + fx.Int64(s0 // 8) * fx.Int64(stride) * 4}
    leaf = cta * RANKS + rank
    ends = [
        uniform(fx.min(fx.max(ld_i32(row_ends, s0 + r), fx.Int32(0)), cap))
        for r in range(ROW_GROUP)
    ]
    longest = ends[0]
    for r in range_constexpr(1, ROW_GROUP):
        longest = fx.max(longest, ends[r])
    c = {
        "tid": tid, "lane": tid % 64, "wave": tid // 64, "cta": cta, "s0": s0,
        "r": tid // ROW_THREADS, "rt": tid % ROW_THREADS, "head_row": s0 + cta,
        "leaf": leaf, "leaves": leaves, "leaf_bits": leaves.bit_length() - 1, "leaf_keys": key.leaf_keys,
        "leaf_pages": uniform(ip.pages_on(leaf, (longest + PAGE - 1) >> 6, leaves)),
        "table_pages": cap >> 6, "entries": key.rows * leaves,
        "hist_words": hist_words(key), "ends": ends, "on": on, "tls": tls,
        "extra": key.entry_quads - INLINE_QUADS,
        "own": load_ptr64(exchange, rank), "bases": peer_bases(exchange, RANKS),
        "at": {n: fx.Int64(o) for n, (o, _) in ip.region_layout(key).items()},
        **lds, "args": args,
    }  # fmt: skip
    return c


def check_operands(
    key, query, scale, weights, payload, pscale, table, row_ends, out
) -> int:
    """The keys the table can name, once every operand is what the kernel reads."""
    rows = key.rows
    cap = table.shape[-1] * PAGE
    assert cap <= key.pages * key.leaves * PAGE, (table.shape, key)
    table_shape = (2, table.shape[-1])
    for t, dtype, shape in (
        (query, torch.uint8, (rows, HEADS, 64)),
        (scale, torch.uint8, (rows, 256)),
        (weights, torch.float32, (rows, HEADS)),
        (payload, torch.uint8, (payload.shape[0], PAGE_BYTES)),
        (pscale, torch.uint8, (payload.shape[0], PAGE_SCALES)),
        (table, torch.int32, table_shape),
        (row_ends, torch.int32, (rows,)),
        (out, torch.int32, (rows, TOPK)),
    ):
        assert t.dtype == dtype and tuple(t.shape) == shape and (t.stride(1) == 1 if t is table else t.is_contiguous()), (
            t.dtype, tuple(t.shape), shape, t.is_contiguous(),
        )  # fmt: skip
        assert t.data_ptr() % (16 if t.dtype != torch.int32 else 4) == 0
    return cap
