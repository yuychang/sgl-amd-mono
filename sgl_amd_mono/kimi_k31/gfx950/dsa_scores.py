# SPDX-License-Identifier: Apache-2.0
# Adapted from ROCm/aiter (https://github.com/ROCm/aiter) at 637e41b71, MIT License,
# Copyright (C) 2024-2026, Advanced Micro Devices, Inc.:
# aiter/ops/flydsl/kernels/mqa_logits/pa_mqa_logits_fp4_rowgroup.py
"""The index scores of a DSA layer's decode step: every query row against the keys of its request, both FP4.

    query    [rows, 32 heads, 64 B] E2M1, scales [rows, 4 (K chunk), 16 (head % 16), 4 (head // 16, padded)] E8M0
    keys     pages of 64: [pages, 4 (K chunk), 64 (key), 16 B] E2M1, scales [pages, 4 (K chunk), 64] E8M0, key s of a
             page at s % 16 * 4 + s // 16, so a dword holds the four key tiles' bytes of a column
    weights  [rows, 32] f32
    scores   [rows, width] f32: sum over the heads of weight * relu(query . key); a row's columns past its bound
             are left as they were

A workgroup scores one tile of a request's rows (``Plan.tile_rows``) against a run of its keys. Each of its waves takes
``wave_rows`` of those rows and walks every ``stride``-th step of 64 keys, one page. Lane (g, l), g = lane // 16, feeds
MFMA column l of key tile nt with key 16 nt + l. Two permlane32 swaps and a permlane16 swap then leave group g holding
tile g's sum, key 16 g + l.

The grid depends on the batch's shape only, so a captured graph keeps it. Each workgroup reads the requests' lengths
and works out its own share: a long request gets more workgroups than a short one.
"""

import functools

import flydsl.compiler as flyc
import flydsl.expr as fx
import msgspec
import torch
from flydsl._mlir.dialects import llvm
from flydsl.expr import gpu, range_constexpr, rocdl
from flydsl.expr.typing import Float4E2M1FN, Int32, T, as_ir_value

from sgl_amd_mono.common.launch import _run_compiled
from sgl_amd_mono.common.ops import (
    global_load,
    permlane_swap,
    uniform,
    update_dpp_i32,
)
from sgl_amd_mono.common.plan import BLOCKS, kernel_sources, key_tuple

SOURCES = kernel_sources(__name__)

HEADS, HEAD_BYTES, QUERY_SCALE_BYTES = 32, 64, 256
PAGE = 64  # keys a page holds and a wave scores per step
PAGE_BYTES, PAGE_SCALES = 64 * PAGE, 4 * PAGE
TILES = 4  # of 16 keys, in a step
M_TILES = HEADS // 16
WAVE = 64
SIMDS = 4 * BLOCKS
# a row's operands in LDS, dwords a lane each: the query of both head tiles, their scales, the weights of both
ROW_ITEMS = (4, 4, 1, 4, 4)
# steps of keys in flight a wave: DEEP on walks of enough steps, where the reads past a walk's end are a small share
DEEP, SHALLOW = 3, 2
DEEP_WALK, DEEP_WALK_LIGHT = 64, 8
MIN_WALK = 2  # fewest steps a wave of a busy workgroup walks
# steps a wave's even share may exceed the length-balanced one by and still be kept
EVEN_SLACK = 2
QUOTA_TRIES = (
    3  # quotas tried between the smallest conceivable and one that surely fits
)
# an f32 past every row's bound; times 4 it stays below 2**31, or the store would wrap into the row
DROPPED = 1 << 28
TILE_ROWS = (1, 2, 3, 4, 6, 8)


class Plan(msgspec.Struct, frozen=True):
    """A launch for a batch's shape.

    tile_rows   rows of a request a workgroup scores
    wave_rows   rows a wave scores off each key it loads
    waves       a workgroup's; 1 where a wave holds the whole tile in few registers
    workgroups  the grid
    """

    tile_rows: int
    wave_rows: int
    waves: int
    workgroups: int


@functools.lru_cache(maxsize=1024)
def plan(requests, tokens, width):
    """The launch for ``requests`` of ``tokens`` rows each and up to ``width`` keys, or None past ``TILE_ROWS``."""
    tile_rows = next((t for t in TILE_ROWS if t >= tokens), None)
    if tile_rows is None:
        return None
    steps = max(1, -(-width // PAGE))
    # six rows a wave pay off only where a wave at one a SIMD would walk 16 steps or more
    most = 6 if requests * steps >= SIMDS * 16 else 3
    wave_rows = max(r for r in range(1, most + 1) if tile_rows % r == 0)
    alone = wave_rows == tile_rows and _light(wave_rows)
    waves = 1 if alone else 8
    # one wave a SIMD, or two
    grid = SIMDS if alone else 2 * SIMDS // waves
    streams = waves // (tile_rows // wave_rows)
    grid = min(grid, requests * max(1, steps // (streams * MIN_WALK)))
    return Plan(tile_rows, wave_rows, waves, max(requests, grid))


def _light(wave_rows):
    """Few enough rows that a wave waits on memory more than on its MFMAs."""
    return wave_rows * HEADS <= 128


def _swap_add(off, x, y):
    x, y = permlane_swap(off, x.bitcast(Int32), y.bitcast(Int32))
    return x.bitcast(fx.Float32) + y.bitcast(fx.Float32)


def _vop(asm, *args):
    """One unpacked f32 op in asm: the SLP vectorizer would pair it into a packed op, which does not co-issue in an
    MFMA's shadow."""
    return fx.Float32(
        llvm.inline_asm(
            T.f32,
            [fx.Float32(a).ir_value() for a in args],
            asm,
            "=v" + ",v" * len(args),
            has_side_effects=False,
        )
    )


def _relu(x):
    """Not x + |x| against half the weight: LLVM pairs those adds, and a packed add has no abs modifier. Not asm: only
    a compiled op gets the wait states after an MFMA."""
    return fx.Float32(fx.Float32(x).maximumf(fx.Float32(0.0)))


def _words(addr, width=1):
    """A buffer of i32 at ``addr``, in rows of ``width``."""
    ptr = fx.inttoptr(
        fx.PointerType.get(T.i32, fx.AddressSpace.Global, 4), fx.Int64(addr)
    )
    layout = (
        fx.make_layout((1 << 30,), (1,))
        if width == 1
        else fx.make_layout((1 << 28, width), (width, 1))
    )
    return fx.rocdl.make_buffer_tensor(fx.make_view(ptr, layout))


def _load4(words, i):
    """Words i .. i + 3 of a ``_words(addr, 4)``; ``i`` a multiple of 4."""
    row = fx.logical_divide(
        fx.slice(words, (i // Int32(4), None)), fx.make_layout(4, 1)
    )
    reg = fx.memref_alloca(
        fx.MemRefType.get(T.i32, fx.LayoutType.get(4, 1), fx.AddressSpace.Register),
        fx.make_layout(4, 1),
    )
    fx.copy(
        fx.make_copy_atom(fx.rocdl.BufferCopy128b(), 4),
        fx.slice(row, (None, Int32(0))),
        reg,
    )
    return fx.memref_load_vec(reg).ir_value()


def _read_all(*args):
    """An opaque 0 that needs every kernel argument: LLVM loads one where it is first used, a scalar round trip each."""
    vals = [as_ir_value(a) for a in args]
    return Int32(
        llvm.inline_asm(
            T.i32, vals, "s_mov_b32 $0, 0", "=s" + ",s" * len(vals),
            has_side_effects=True,
        )
    )  # fmt: skip


def _lds_barrier():
    """A barrier for an LDS hand-off only: ``gpu.barrier`` would also wait on the reads issued ahead of it."""
    fx.memory_fence(ordering=fx.AtomicOrdering.Release, syncscope="workgroup")
    rocdl.s_barrier()
    fx.memory_fence(ordering=fx.AtomicOrdering.Acquire, syncscope="workgroup")


def _readlane(v, lane):
    return Int32(rocdl.readlane(T.i32, Int32(v), Int32(lane)))


def _lane_xor(v, off):
    if off == 8:
        y = update_dpp_i32(v, v, 0x118, 0xF, 0xC)
        return Int32(update_dpp_i32(y, v, 0x108, 0xF, 0x3))
    if off == 4:
        y = update_dpp_i32(v, v, 0x114, 0xF, 0xA)
        return Int32(update_dpp_i32(y, v, 0x104, 0xF, 0x5))
    return Int32(update_dpp_i32(v, v, {2: 0x4E, 1: 0xB1}[off]))


def _wave_sum(v):
    v = Int32(v)
    for off in (32, 16):
        a, b = permlane_swap(off, v, v)
        v = a + b
    for off in (8, 4, 2, 1):
        v = v + _lane_xor(v, off)
    return v


def _wave_max(v):
    v = Int32(v)
    for off in (32, 16):
        v = fx.max(*permlane_swap(off, v, v))
    for off in (8, 4, 2, 1):
        v = fx.max(_lane_xor(v, off), v)
    return v


def _wave_running_sum(v):
    """Row shifts by 1, 2, 4 and 8, then each 16-lane row's total broadcast to the rows after it."""
    v, zero = Int32(v), Int32(0)
    for k in (1, 2, 4, 8):
        v = v + Int32(update_dpp_i32(zero, v, 0x110 + k))
    v = v + Int32(update_dpp_i32(zero, v, 0x142, 0xA))
    return v + Int32(update_dpp_i32(zero, v, 0x143, 0xC))


def _ceil_div(n, d, d_rcp):
    """ceil(n / d) for 0 <= n, 0 < d and n + d < 2**24, given the f32 1 / d: the f32 quotient is off by at most one."""
    m = Int32(n) + d - Int32(1)
    q = (m.to(fx.Float32) * d_rcp).to(Int32)
    q = (q * d > m).select(q - Int32(1), q)
    return ((q + Int32(1)) * d <= m).select(q + Int32(1), q)


def _add(a, b):
    return a + b


@functools.cache
def build(tile_rows, wave_rows, waves, columns, stride):
    """The launcher for ``Plan``'s first three fields over block tables of ``columns`` pages a request, ``stride``
    words apart."""
    keyed = key_tuple(locals(), SOURCES)
    row_groups = tile_rows // wave_rows
    streams = waves // row_groups  # waves that share a row group's keys
    deep_walk = DEEP_WALK_LIGHT if _light(wave_rows) else DEEP_WALK
    items = ROW_ITEMS * wave_rows
    group_words = sum(items) * WAVE

    @flyc.kernel(
        name=f"k31_dsa_scores_r{tile_rows}_w{wave_rows}x{waves}_c{columns}_s{stride}"
    )
    def scores_kernel(
        out: fx.Int64,
        unused: fx.Int64,  # keeps the argument offsets, and so the machine code, of the kernel this was ported from
        query: fx.Int64,
        query_scale: fx.Int64,
        keys: fx.Int64,
        key_scale: fx.Int64,
        tables: fx.Int64,
        weights: fx.Int64,
        ends: fx.Int64,  # [rows] each row's bound; a request's length is its last row's
        starts: fx.Int64,  # [requests + 1] first row of each request
        out_stride: Int32,
        weight_scale: fx.Float32,
        last_page: Int32,
        batch: Int32,
        grid: Int32,  # workgroups, at least one a request
        max_steps: Int32,
    ):
        _ = keyed
        zero = _read_all(
            out, query, query_scale, keys, key_scale, tables, weights, ends, starts,
            out_stride, weight_scale, last_page, batch, grid, max_steps,
        )  # fmt: skip
        tid = gpu.thread_idx.x
        smem = fx.SharedAllocator() if waves > 1 else None
        slot = Int32(gpu.block_idx.x) + zero
        wave = uniform(tid >> 6)
        stream = wave // row_groups
        lane = tid % WAVE
        l = lane & 15
        g = (lane >> 4) & 3

        # ---- the workgroup's share: a request, a tile of its rows, and which of its steps

        def fold(chunk0, f, over_wave, combine):
            """``over_wave`` of ``f(steps, tiles)`` over every request."""
            acc = Int32(f(chunk0[2], chunk0[3]))
            for c in range(Int32(1), chunks):
                chunk = chunk_of(c)
                acc = Int32(combine(acc, f(chunk[2], chunk[3])))
            return uniform(over_wave(acc))

        def balanced_share(slot, chunk0, total):
            """(request, tile, first step, end, step multiplier, quota) by length: the smallest quota tried of steps a
            workgroup whose workgroups, ceil(steps / quota) a tile, fit the grid. The slot's request is where its
            index falls in the running sum of those."""
            tiles = fold(chunk0, lambda n, t: t, _wave_sum, _add)
            spare = fx.max(grid - tiles, Int32(1))
            low = fx.max((total + grid - Int32(1)) // grid, Int32(1))
            high = fx.max((total + spare - Int32(1)) // spare, low)  # surely fits
            per = high
            for t in range_constexpr(QUOTA_TRIES - 2, -1, -1):
                quota = low + ((high - low) * t + Int32(QUOTA_TRIES - 2)) // (
                    QUOTA_TRIES - 1
                )
                rcp = fx.Float32(1.0) / quota.to(fx.Float32)
                need = fold(
                    chunk0, lambda n, t: t * _ceil_div(n, quota, rcp), _wave_sum, _add
                )
                per = (need <= grid).select(quota, per)
            per = fx.max(per, Int32(MIN_WALK * streams))
            per_rcp = fx.Float32(1.0) / per.to(fx.Float32)

            def find(request, steps, tiles, base, *found):
                """One chunk's part of the running sum from ``base``."""
                parts = _ceil_div(steps, per, per_rcp)
                takes = tiles * parts
                incl = base + _wave_running_sum(takes)
                first = incl - takes
                hit = fx.Int64(rocdl.ballot(T.i64, (first <= slot) & (slot < incl)))
                here = hit != 0
                at = here.select(Int32(fx.cttz(hit)), Int32(0))
                base = uniform(_readlane(incl, WAVE - 1))
                mine = [
                    here.select(uniform(_readlane(v() if callable(v) else v, at)), old)
                    for v, old in zip(
                        (request, lambda: slot - first, steps, parts), found
                    )
                ]
                return base, *mine, here.select(Int32(1), found[4])

            base, request, j, steps, parts, found = find(
                chunk0[0], chunk0[2], chunk0[3], *([Int32(0)] * 6)
            )
            for c in range(Int32(1), chunks):
                request_c, _, steps_c, tiles_c = chunk_of(c)
                base, request, j, steps, parts, found = find(
                    request_c, steps_c, tiles_c, base, request, j, steps, parts, found
                )
            parts = fx.max(parts, Int32(1))
            tile = j // parts
            first = (j - tile * parts) * Int32(streams)
            # a slot past every request's share does nothing
            end = (found != Int32(0)).select(steps, first)
            return request, tile, first, end, parts, per

        ends_words = _words(ends)
        starts_words = _words(starts)
        chunks = (batch + Int32(WAVE - 1)) // Int32(WAVE)  # of requests, one a lane

        def shape_of(request):
            """(rows, length)"""
            first = Int32(starts_words[request])
            end = Int32(starts_words[request + Int32(1)])
            last = Int32(ends_words[fx.max(end - 1, Int32(0))])
            return end - first, (end > first).select(last, Int32(0))

        def chunk_of(c):
            """This lane's request of chunk c: (request, length, steps, tiles), zeros past the batch."""
            request = c * Int32(WAVE) + lane
            inside = request < batch
            rows, n = shape_of(inside.select(request, Int32(0)))
            n = (inside & (n > Int32(0))).select(n, Int32(0))
            tiles = (n > Int32(0)).select(
                (rows + Int32(tile_rows - 1)) // Int32(tile_rows), Int32(0)
            )
            return request, n, (n + Int32(PAGE - 1)) // PAGE, tiles

        def length_of(request, chunk0):
            n = uniform(_readlane(chunk0[1], request % Int32(WAVE)))
            if request >= Int32(WAVE):
                n = uniform(fx.max(shape_of(request)[1], Int32(0)))
            return n

        tables_words = _words(tables)

        def page_at(step, request):
            """The table's entry for a step. Keys past a row's bound are scored and dropped, so their page only has to
            be addressable: the column is clamped here, the entry where it is used."""
            column = fx.min(step, Int32(columns - 1))
            return tables_words[request * Int32(stride) + column]

        query_words = _words(query, 4)
        scale_words = _words(query_scale)
        weight_words = _words(weights, 4)
        row0_in_tile = (wave % row_groups) * wave_rows

        def rows_of(request, tile):
            """(first row of a tile, the request's rows from it on)"""
            first = Int32(starts_words[request])
            base = tile * Int32(tile_rows)
            return (
                first + base,
                Int32(starts_words[request + Int32(1)]) - first - base,
            )

        def row_at(first, count, n):
            """Row n of a tile; one past the request reads row 0 and gets bound 0."""
            return (n < count).select(first + n, Int32(0))

        def read_rows(request, tile):
            """``ROW_ITEMS`` of each of this wave's rows."""
            raw = []
            first, count = rows_of(request, tile)
            for r in range_constexpr(wave_rows):
                row = row_at(first, count, row0_in_tile + r)
                for mi in range_constexpr(M_TILES):
                    head = row * Int32(HEADS) + Int32(mi * 16) + l
                    raw.append(
                        _load4(query_words, head * Int32(HEAD_BYTES // 4) + g * 4)
                    )
                raw.append(Int32(scale_words[(row * 4 + g) * 16 + l]))
                for mi in range_constexpr(M_TILES):
                    head = row * Int32(HEADS) + Int32(mi * 16) + g * 4
                    raw.append(_load4(weight_words, head))
            return raw

        def read_ends(request, tile):
            first, count = rows_of(request, tile)
            return [
                Int32(ends_words[row_at(first, count, row0_in_tile + r)])
                for r in range(wave_rows)
            ]

        def first_pages(request, start, step):
            return [
                page_at(start + stream + Int32(k) * step, request)
                for k in range(SHALLOW)
            ]

        def choose(slot, chunk0, request):
            """(request, tile, first step, end, deep, step multiplier): the even split, whose reads went out with the
            lengths, while no request has two tiles and its walk is hardly longer than the balanced one."""
            total = fold(chunk0, lambda n, t: n * t, _wave_sum, _add)
            longest = fold(chunk0, lambda n, t: n, _wave_max, fx.max)
            most_tiles = fold(chunk0, lambda n, t: t, _wave_max, fx.max)
            share = (total + grid - Int32(1)) // grid
            balanced_walk = (share + Int32(streams - 1)) // Int32(streams)
            end = (length_of(request, chunk0) + Int32(PAGE - 1)) // PAGE
            tile, first, mult = Int32(0), part * Int32(streams), parts
            per_wave = parts * Int32(streams)
            walk = (longest + per_wave - Int32(1)) // per_wave
            end = ((part < parts) & (end > first)).select(end, first)
            per = share
            if (walk > balanced_walk + Int32(EVEN_SLACK)) | (most_tiles > Int32(1)):
                request, tile, first, end, mult, per = balanced_share(
                    slot, chunk0, total
                )
                walk = (per + Int32(streams - 1)) // Int32(streams)
            deep = (walk >= Int32(deep_walk)).select(Int32(1), Int32(0))
            return request, tile, first, end, deep, mult

        # The even split needs no lengths: request b's part-th step of each parts * streams. Its pages and rows are
        # read now; every request's first part comes first, as most later ones of short requests are empty.
        parts = grid // batch
        b = slot % batch
        part = slot // batch
        start = part * Int32(streams)
        if fx.const_expr(waves == 1):
            chunk0 = chunk_of(Int32(0))
        pages = first_pages(b, start, parts * Int32(streams))
        guessed_pages = pages
        rows_raw = read_rows(b, Int32(0)) if streams == 1 else []
        ends_raw = read_ends(b, Int32(0))
        guessed_rows = rows_raw + ends_raw
        if fx.const_expr(waves == 1):
            b_c, tile, start_c, end, deep, mult = choose(slot, chunk0, b)
        else:
            # one wave works it out for the workgroup
            share_lds = fx.recast_iter(Int32, smem.allocate(32).peek().ptr)
            rows_lds = fx.recast_iter(
                Int32, smem.allocate(row_groups * group_words * 4).peek().ptr
            )
            copy4 = fx.make_copy_atom(fx.UniversalCopy128b(), Int32)
            copy1 = fx.make_copy_atom(fx.UniversalCopy32b(), Int32)
            group_at = (wave % row_groups) * Int32(group_words)

            def item_at(i):
                width = items[i]
                at = group_at + Int32(sum(items[:i]) * WAVE) + lane * width
                return fx.make_view(
                    fx.add_offset(rows_lds, at), fx.make_layout(width, 1)
                ), width

            def stage_rows(raw):
                for i, item in enumerate(raw):
                    view, width = item_at(i)
                    reg = fx.make_rmem_tensor(width, Int32)
                    reg.store(
                        fx.Vector(item)
                        if width == 4
                        else fx.Vector.from_elements([item], dtype=Int32)
                    )
                    fx.copy(copy4 if width == 4 else copy1, reg, view)

            share_views = [
                fx.make_view(
                    fx.add_offset(share_lds, Int32(4 * h)), fx.make_layout(4, 1)
                )
                for h in range(2)
            ]
            if wave == Int32(0):
                chunk0_w = chunk_of(Int32(0))
                if fx.const_expr(row_groups == 1):
                    guess = read_rows(b, Int32(0))
                b_w, tile_w, start_w, end_w, deep_w, mult_w = choose(slot, chunk0_w, b)
                if fx.const_expr(row_groups == 1):
                    # staged ahead of the branch, or LLVM merges both reads into one issued after the choice
                    stage_rows(guess)
                    if (b_w != b) | (tile_w != Int32(0)):
                        stage_rows(read_rows(b_w, tile_w))
                for h, vals in enumerate(
                    ([b_w, start_w, end_w, deep_w], [tile_w, mult_w, tile_w, tile_w])
                ):
                    reg_w = fx.make_rmem_tensor(4, Int32)
                    reg_w.store(fx.Vector.from_elements(vals, dtype=Int32))
                    fx.copy(copy4, reg_w, share_views[h])
            _lds_barrier()
            share = []
            for h in range_constexpr(2):
                reg_s = fx.make_rmem_tensor(4, Int32)
                fx.copy(copy4, share_views[h], reg_s)
                share.append(reg_s.load())
            b_c, start_c = uniform(share[0][0]), uniform(share[0][1])
            end, deep = uniform(share[0][2]), uniform(share[0][3])
            tile, mult = uniform(share[1][0]), uniform(share[1][1])
        if (b_c != b) | (start_c != start) | (mult != parts):
            pages = first_pages(b_c, start_c, mult * Int32(streams))
        if (b_c != b) | (tile != Int32(0)):
            if fx.const_expr(streams == 1):
                rows_raw = read_rows(b_c, tile)
            ends_raw = read_ends(b_c, tile)
        b, start = b_c, start_c
        is_deep = deep != Int32(0)
        # a workgroup without a share reads nothing more
        if end > start:
            tile_first, tile_count = rows_of(b, tile)
            row0 = tile_first + row0_in_tile
            # the first wave of a row group reads its rows for the others (one group: staged above)
            if fx.const_expr(streams > 1 and row_groups > 1):
                if stream == Int32(0):
                    stage_rows(read_rows(b, tile))
            mfma = fx.make_mma_atom(
                fx.rocdl.cdna4.MFMA_Scale(
                    16, 16, 128, Float4E2M1FN, Float4E2M1FN, opsel_a=0, opsel_b=0
                )
            )
            key_at = g * Int32(16 * PAGE) + l * 16
            key_scale_at = g * Int32(PAGE) + l * 4
            step_stride = mult * Int32(streams)

            def step_of(k):
                return start + stream + k * step_stride

            def load_keys(entry):
                """A step's four key tiles, then their scales."""
                # wave-uniform, or the 64-bit base is computed a lane at a time
                page = uniform(fx.min(fx.max(Int32(entry), Int32(0)), last_page))
                keys_page = keys + fx.Int64(page) * PAGE_BYTES
                scale_page = key_scale + fx.Int64(page) * PAGE_SCALES
                # the scales first: the MFMAs that wait on the keys wait on them too
                scale = global_load(scale_page + fx.Int64(key_scale_at))
                tiles = [
                    global_load(
                        keys_page + fx.Int64(key_at + Int32(nt * 256)),
                        4,
                        wave_rows == tile_rows,
                    ).ir_value()
                    for nt in range(TILES)
                ]
                return [*tiles, scale]

            def walk(depth):
                """Score the share with ``depth`` steps of keys in flight. Each buffer is refilled as soon as its step's
                MFMAs have read it, with the keys ``depth`` steps on; pages run one trip further ahead."""
                size = TILES + 1  # of a buffer
                init, later_pages = [], []
                # keys and pages interleaved as in the loop, so the entry's waits are no longer than a trip's
                for first in range_constexpr(depth):
                    page = (
                        pages[first]
                        if first < SHALLOW
                        else page_at(step_of(Int32(first)), b)
                    )
                    init += load_keys(page)
                    later_pages.append(page_at(step_of(Int32(depth + first)), b))
                    if fx.const_expr(wave_rows > 1):
                        rocdl.sched_barrier(0)
                init += later_pages
                if fx.const_expr(streams > 1):
                    if fx.const_expr(row_groups > 1):
                        _lds_barrier()
                    staged = []
                    for i in range_constexpr(len(items)):
                        view, width = item_at(i)
                        reg = fx.make_rmem_tensor(width, Int32)
                        fx.copy(copy4 if width == 4 else copy1, view, reg)
                        vec = fx.Vector(reg.load())
                        staged.append(vec.ir_value() if width == 4 else vec[0])
                else:
                    staged = rows_raw

                query_tiles, query_scales, head_weights = [], [], []
                for r in range_constexpr(wave_rows):
                    raw = staged[r * len(ROW_ITEMS) : (r + 1) * len(ROW_ITEMS)]
                    tiles_r = []
                    for mi in range_constexpr(M_TILES):
                        frag = fx.make_rmem_tensor(4, Int32)
                        frag.store(fx.Vector(raw[mi]))
                        tiles_r.append(frag)
                    query_tiles.append(tiles_r)
                    scales = Int32(raw[M_TILES])
                    query_scales.append(
                        [scales >> Int32(8 * mi) for mi in range(M_TILES)]
                    )
                    weights_r = []
                    for mi in range_constexpr(M_TILES):
                        w4 = fx.Vector(raw[M_TILES + 1 + mi]).bitcast(fx.Float32)
                        weights_r.append([w4[e] * weight_scale for e in range(4)])
                    head_weights.append(weights_r)

                # the walk's length waits on the rows' bounds, nothing above does
                bounds = []
                for r in range_constexpr(wave_rows):
                    bound = (row0_in_tile + r < tile_count).select(
                        uniform(ends_raw[r]), Int32(0)
                    )
                    bounds.append(fx.max(bound, Int32(0)))
                steps = (fx.max(*bounds) + Int32(PAGE - 1)) // PAGE
                left = fx.min(end, steps) - start - stream
                count = (left > Int32(0)).select(
                    (left + step_stride - Int32(1)) // step_stride, Int32(0)
                )

                out_atom = fx.make_copy_atom(fx.rocdl.BufferCopy32b(0), 1)

                def put(row_out, key, value):
                    reg = fx.make_rmem_tensor(1, fx.Float32)
                    reg.store(fx.Vector.from_elements([value], dtype=fx.Float32))
                    fx.copy(out_atom, reg, fx.slice(row_out, (key, None)))

                # each row's output ends at its bound: a store past it is dropped
                outs = []
                for r in range_constexpr(wave_rows):
                    row_out = out + fx.Int64(row0 + r) * fx.Int64(out_stride) * 4
                    outs.append(
                        fx.rocdl.make_buffer_tensor(
                            fx.make_view(
                                fx.inttoptr(
                                    fx.PointerType.get(
                                        T.f32, fx.AddressSpace.Global, 4
                                    ),
                                    row_out,
                                ),
                                fx.make_layout((bounds[r], 1), (1, 1)),
                            ),
                            max_size=False,
                            num_records_bytes=bounds[r] * Int32(4),
                        )
                    )
                zero4 = fx.full(4, 0.0, fx.Float32)

                def dots(buffer, nt):
                    """Every row's heads against key tile nt: [rows][head tile]."""
                    key_tile = fx.make_rmem_tensor(4, Int32)
                    key_tile.store(fx.Vector(buffer[nt]))
                    scale = (Int32(buffer[TILES]) >> Int32(8 * nt)) & 0xFF
                    accs = []
                    # so the SIMD's other wave does not cut into the burst
                    rocdl.s_setprio(1)
                    for r in range_constexpr(wave_rows):
                        accs_r = []
                        for mi in range_constexpr(M_TILES):
                            acc = fx.make_rmem_tensor(4, fx.Float32)
                            acc.store(zero4)
                            fx.gemm(
                                mfma,
                                acc,
                                query_tiles[r][mi],
                                key_tile,
                                acc,
                                scale_a=query_scales[r][mi],
                                scale_b=scale,
                            )
                            accs_r.append(acc)
                        accs.append(accs_r)
                    rocdl.s_setprio(0)
                    return accs

                def head_sums(accs):
                    """Each row's weighted sum over this lane's heads, one fma chain."""
                    sums = []
                    for r in range_constexpr(wave_rows):
                        total = None
                        for mi in range_constexpr(M_TILES):
                            dot = fx.Vector(accs[r][mi].load())
                            for e in range_constexpr(4):
                                x, w = _relu(dot[e]), head_weights[r][mi][e]
                                total = (
                                    _vop("v_mul_f32 $0, $1, $2", x, w)
                                    if total is None
                                    else _vop("v_fma_f32 $0, $1, $2, $3", x, w, total)
                                )
                        sums.append(total)
                    return sums

                def score(buffer, step, refill):
                    per_tile = []
                    for nt in range_constexpr(TILES):
                        accs = dots(buffer, nt)
                        if nt == TILES - 1:
                            rocdl.sched_barrier(0)
                            refill()
                            rocdl.sched_barrier(0)
                        per_tile.append(head_sums(accs))
                    key = step * Int32(PAGE) + g * 16 + l
                    for r in range_constexpr(wave_rows):
                        t0, t1, t2, t3 = (sums[r] for sums in per_tile)
                        low = _swap_add(32, t0, t2)
                        high = _swap_add(32, t1, t3)
                        put(outs[r], key, _swap_add(16, low, high))

                trips = count // depth
                for j, state in range(0, fx.Int64(trips), 1, init=init):
                    k0 = Int32(j) * depth
                    buffers = [state[i * size : (i + 1) * size] for i in range(depth)]
                    pages_in = [state[depth * size + i] for i in range(depth)]
                    refilled, pages_out = [], []
                    for i in range_constexpr(depth):
                        k = k0 + Int32(i)

                        def refill(
                            i=i, k=k, pages_in=pages_in, bufs=refilled, pages=pages_out
                        ):
                            # keys first: their page is then dead, and the next page's load can take its register
                            bufs.extend(load_keys(pages_in[i]))
                            pages.append(page_at(step_of(k + Int32(2 * depth)), b))

                        score(buffers[i], step_of(k), refill)
                    carried = yield refilled + pages_out

                # the last count % depth steps, off the buffers the loop left
                tail = count - trips * depth
                for i in range_constexpr(depth - 1):
                    if Int32(i) < tail:
                        score(
                            carried[i * size : (i + 1) * size],
                            step_of(trips * depth + i),
                            lambda: None,
                        )

                # A use after the loop keeps every read above ahead of its trip count, which waits on the bounds: LLVM
                # would sink the reads past that test. The store is dropped.
                pin = Int32(0)
                for page in guessed_pages:
                    pin = pin ^ Int32(page)
                for v in guessed_rows:
                    pin = pin ^ (
                        fx.Vector(v)[0]
                        if hasattr(v, "type") and "vector" in str(v.type)
                        else Int32(v)
                    )
                for i in range_constexpr(depth):
                    for e in range_constexpr(TILES):
                        pin = pin ^ fx.Vector(carried[i * size + e])[0]
                    pin = pin ^ Int32(carried[i * size + TILES])
                    pin = pin ^ Int32(carried[depth * size + i])
                for r in range_constexpr(wave_rows):
                    for mi in range_constexpr(M_TILES):
                        pin = pin ^ fx.Vector(query_tiles[r][mi].load())[0]
                        pin = pin ^ Int32(query_scales[r][mi])
                    for mi in range_constexpr(M_TILES):
                        pin = pin ^ fx.Float32(head_weights[r][mi][0]).bitcast(Int32)
                put(outs[0], Int32(DROPPED), pin.bitcast(fx.Float32))

            if is_deep:
                walk(DEEP)
            else:
                walk(SHALLOW)

    @flyc.jit
    def launch_scores(
        out: fx.Int64,
        unused: fx.Int64,
        query: fx.Int64,
        query_scale: fx.Int64,
        keys: fx.Int64,
        key_scale: fx.Int64,
        tables: fx.Int64,
        weights: fx.Int64,
        ends: fx.Int64,
        starts: fx.Int64,
        out_stride: fx.Int32,
        weight_scale: fx.Float32,
        last_page: fx.Int32,
        batch: fx.Int32,
        grid: fx.Int32,
        max_steps: fx.Int32,
        stream: fx.Stream,
    ):
        scores_kernel(
            out, unused, query, query_scale, keys, key_scale, tables, weights, ends, starts,
            out_stride, weight_scale, last_page, batch, grid, max_steps,
        ).launch(
            grid=(fx.Int64(grid), 1, 1), block=(waves * WAVE, 1, 1), stream=stream
        )  # fmt: skip

    return launch_scores


class Scores:
    """The launches for steps of ``tokens`` rows a request, up to ``requests`` requests, over block tables of ``columns``
    pages. A launch is built for a table's width, so a step with another one is left to SGLang."""

    nbytes = 0  # no memory of its own

    def __init__(self, tokens, requests, columns, device) -> None:
        self.columns, self.device = columns, device
        plans = {plan(n, tokens, columns * PAGE) for n in range(1, requests + 1)}
        if None in plans:
            raise ValueError(
                f"{tokens} rows a request, the launch takes {TILE_ROWS[-1]}"
            )
        self.launchers = {
            (p.tile_rows, p.wave_rows, p.waves): build(
                p.tile_rows, p.wave_rows, p.waves, columns, columns
            )
            for p in plans
        }

    def __call__(
        self, *, query, query_scale, weights, keys, key_scale, tables, starts, ends
    ):
        """[rows, columns * 64] f32 scores. ``tables``: [requests, columns], each request's pages; ``starts``: [requests + 1]
        its first row, the same number of rows each; ``ends``: [rows] the keys a row sees. All int32."""
        rows, requests = query.shape[0], tables.shape[0]
        ints = (tables, starts, ends)
        if (
            not requests
            or rows % requests
            or tables.shape[1] != self.columns
            or query.shape[1:] != (HEADS, HEAD_BYTES)
            or query_scale.numel() != rows * QUERY_SCALE_BYTES
            or weights.shape != (rows, HEADS)
            or weights.dtype != torch.float32
            or keys.shape[1:] != (PAGE_BYTES,)
            or key_scale.shape[1:] != (PAGE_SCALES,)
            or any(t.dtype != torch.int32 for t in ints)
            or not all(
                t.is_contiguous()
                for t in (query, query_scale, weights, keys, key_scale, *ints)
            )
        ):
            return None
        p = plan(requests, rows // requests, self.columns * PAGE)
        launcher = p and self.launchers.get((p.tile_rows, p.wave_rows, p.waves))
        if launcher is None:
            return None
        out = torch.empty(
            (rows, self.columns * PAGE), dtype=torch.float32, device=query.device
        )
        self._launch(
            launcher, p.workgroups, out, query, query_scale, keys, key_scale, tables, weights, ends, starts
        )  # fmt: skip
        return out

    def _launch(self, launcher, grid, *tensors) -> None:
        out, query, query_scale, keys, key_scale, tables, weights, ends, starts = (
            t.data_ptr() for t in tensors
        )
        width, pages, requests = self.columns * PAGE, tensors[3], tensors[5]
        _run_compiled(
            launcher, out, 0, query, query_scale, keys, key_scale, tables, weights, ends, starts,
            width, 1.0, pages.shape[0] - 1, requests.shape[0], grid, self.columns,
            torch.cuda.current_stream(),
        )  # fmt: skip

    def warm_up(self) -> None:
        """Compile every launch, outside any graph capture: one request without keys."""

        def zeros(*shape, dtype=torch.int32):
            return torch.zeros(shape, dtype=dtype, device=self.device)

        for (tile_rows, _, _), launcher in self.launchers.items():
            self._launch(
                launcher,
                SIMDS,
                zeros(tile_rows, 1),
                zeros(tile_rows, HEADS, HEAD_BYTES, dtype=torch.uint8),
                zeros(tile_rows, QUERY_SCALE_BYTES, dtype=torch.uint8),
                zeros(1, PAGE_BYTES, dtype=torch.uint8),
                zeros(1, PAGE_SCALES, dtype=torch.uint8),
                zeros(1, self.columns),
                zeros(tile_rows, HEADS),
                zeros(tile_rows),
                zeros(2),
            )
