# SPDX-License-Identifier: Apache-2.0
# Adapted from aiter (https://github.com/ROCm/aiter) at 89db5a654, MIT License,
# Copyright (C) 2026, Advanced Micro Devices, Inc.:
# aiter/ops/flydsl/kernels/gemm_a16w16_gfx950.py, gemm_a16w16_gfx950_utils.py
"""C [M, N] = A [M, K] @ B [N, K]^T in bf16: one workgroup a block of C, split along K where one block is too few.

A and B go straight to LDS by 16-byte DMA, ``stages`` K tiles deep, ahead of the MFMAs. A tile runs at any M, N and K
that fit its block (``Tile.fits``). With ``split_k`` > 1 the parts of K add into C with packed bf16 atomics, so the
order of that sum, and the last bit, may differ from run to run.
"""

import functools

import flydsl.compiler as flyc
import flydsl.expr as fx
import msgspec
from flydsl._mlir import ir
from flydsl._mlir.dialects import fly, llvm
from flydsl.compiler.protocol import extract_to_ir_values
from flydsl.expr import const_expr, gpu, range_constexpr, rocdl
from flydsl.expr.typing import T

from sgl_amd_mono.common.ops import clock
from sgl_amd_mono.common.plan import kernel_sources

SOURCES = kernel_sources(__name__)

BF16 = 2  # bytes
DMA_BYTES = 16
DMA_VEC = DMA_BYTES // BF16
WAVE = 64
MMA_M, MMA_N, MMA_K = 16, 16, 32
# a split launch's words: one int64 ticket counter and one int32 signal a block of C
MAX_SPLIT_BLOCKS = 2048
# a part whose block is not zeroed after 5 s of the 100 MHz clock traps; it looks at the clock every 64 polls
WAIT_TICKS = 5 * 100_000_000
CHECK_POLLS = 64


class Tile(msgspec.Struct, frozen=True):
    """A block of C, the K tile, the K tiles held in LDS, the parts of K and the waves along M, N and K."""

    m: int
    n: int
    k: int
    stages: int
    split_k: int
    waves: tuple[int, int, int]
    b_non_temporal: bool = False

    @property
    def threads(self) -> int:
        return self.waves[0] * self.waves[1] * self.waves[2] * WAVE

    @property
    def name(self) -> str:
        w = "x".join(map(str, self.waves))
        nt = "_bnt" if self.b_non_temporal else ""
        split = "_split" if self.split_k > 1 else ""
        return f"k31_gemm_{self.m}x{self.n}x{self.k}x{self.stages}_w{w}{split}{nt}"

    @property
    def one_piece(self) -> bool:
        """K adds in fp32 from end to end. Parts of K, or of a workgroup's K waves, are rounded to bf16 first."""
        return self.split_k == self.waves[2] == 1

    def part_k(self, k: int) -> int:
        """K of every part but a shorter last one."""
        return _up(-(-k // self.split_k), DMA_VEC)

    def fits(self, m: int, n: int, k: int) -> bool:
        """Whether every part of K is whole K tiles, at least ``stages`` - 1 of them."""
        store = 4 if self.split_k > 1 else 8
        if n % store or k % DMA_VEC or m <= 0:
            return False
        if self.split_k > 1 and -(-m // self.m) * -(-n // self.n) > MAX_SPLIT_BLOCKS:
            return False
        part, least = self.part_k(k), (self.stages - 1) * self.k
        if part % self.k:
            return k % self.k == 0 and k // self.k // self.split_k >= self.stages - 1
        last = k - (self.split_k - 1) * part
        return last % self.k == 0 and part >= least and last >= max(least, self.k)


def _up(x, q):
    return (x + q - 1) // q * q


def _address(tensor, index, bytes_each):
    raw = extract_to_ir_values(tensor)[0]
    aligned = fly.extract_aligned_pointer_as_index(ir.Type.parse("!llvm.ptr<1>"), raw)
    base = fx.Int64(llvm.PtrToIntOp(T.i64, aligned).result)
    return base + fx.Int64(index) * bytes_each


def _sync_ptr(tensor, index, dtype):
    size = dtype.width // 8
    ptr = fx.PointerType.get(dtype.ir_type, fx.AddressSpace.Global, size)
    return fx.inttoptr(ptr, _address(tensor, index, size))


@functools.cache
def build(tile: Tile, wait_ticks: int = WAIT_TICKS, sources=SOURCES):
    """The launcher of one tile, for any M, N and K it fits. A split launch traps after ``wait_ticks`` of waiting."""
    bm, bn, bk, stages = tile.m, tile.n, tile.k, tile.stages
    mw, nw, kw = tile.waves
    threads, split = tile.threads, tile.split_k > 1
    dma_cols = bk // DMA_VEC
    a_loads = bm * bk // (threads * DMA_VEC)
    b_loads = bn * bk // (threads * DMA_VEC)
    store = 4 if split else 16 // BF16
    k_steps = bk // (kw * MMA_K)
    assert mw * nw * kw <= 16 and stages >= 2 and bn % store == 0
    assert a_loads * threads * DMA_VEC == bm * bk
    assert b_loads * threads * DMA_VEC == bn * bk
    assert k_steps * kw * MMA_K == bk and bm % (mw * MMA_M) == bn % (nw * MMA_N) == 0
    assert (stages - 2) * (a_loads + b_loads) < 63  # vmcnt
    assert max(stages * (bm + bn) * bk, kw * bm * bn) * BF16 <= 163840  # LDS

    def lds_layout(rows):
        return fx.make_composed_layout(
            fx.static(fx.SwizzleType.get(3, 3, 3)),
            fx.make_ordered_layout((rows, bk), (1, 0)),
        )

    def load_tile(
        lds, src, rows, first, bound, stride, k0, k_tile, tid, wave_offset, nt
    ):
        """One K tile of A or B, from row ``first`` on, into LDS; rows past ``bound`` read row 0."""
        layout, vec = lds_layout(rows), fx.make_layout(DMA_VEC, 1)
        lds = lds + fx.Int32(wave_offset) // fx.Int32(BF16)
        loads = rows * bk // (threads * DMA_VEC)
        for i in range_constexpr(loads):
            at = threads * i + tid
            row, col = at // dma_cols, at % dma_cols * DMA_VEC
            swizzled = fx.get_scalar(fx.crd2idx((row, col), layout)) % bk
            col = k0 + k_tile * bk + swizzled
            row = first + row
            offset = (row < bound).select(row, 0) * stride + col
            rocdl.sched_barrier(0)
            if const_expr(nt):
                rocdl.raw_ptr_buffer_load_async_lds(
                    fx.rocdl.get_buffer_rsrc(src),
                    fx.to_llvm_ptr(lds),
                    fx.Int32(DMA_BYTES).ir_value(),
                    fx.Int32(offset * BF16).ir_value(),
                    fx.Int32(0).ir_value(),
                    fx.Int32(0).ir_value(),
                    aux=ir.IntegerAttr.get(ir.IntegerType.get_signless(32), 2),
                )
            else:
                fx.copy_atom_call(
                    fx.make_copy_atom(fx.rocdl.cdna4.BufferLoadAsyncLDS128b(), 128),
                    fx.make_view(src + offset, vec),
                    fx.make_view(lds, vec),
                )
            rocdl.sched_barrier(0)
            if i < loads - 1:
                lds = lds + threads * DMA_VEC

    @flyc.kernel(name=tile.name, known_block_size=[threads, 1, 1])
    def gemm_kernel(
        out: fx.Tensor,
        a: fx.Tensor,
        b: fx.Tensor,
        unused: fx.Tensor,  # keeps the argument offsets, and so the machine code, of aiter's kernel
        tickets: fx.Tensor,
        signals: fx.Tensor,
        m: fx.Int32,
        n: fx.Int32,
        k: fx.Int32,
        split_k: fx.Int32,
        part_k: fx.Int32,
        a_stride: fx.Int32,
        b_stride: fx.Int32,
        mma: fx.TiledMma,
    ):
        tid = fx.thread_idx.x
        k_threads = mw * nw * WAVE
        k_tid, k_wave = tid % k_threads, tid // k_threads
        n_blocks = (n + bn - 1) // bn
        block_m, block_n = fx.block_idx.x // n_blocks, fx.block_idx.x % n_blocks
        part = fx.block_idx.y
        k0 = part * part_k
        k1 = k0 + part_k
        k1 = (k1 < k).select(k1, k)
        tiles = (k1 - k0) // bk
        if part_k % bk != 0:
            # whole K tiles a part, the first parts one more
            each, extra = k // bk // split_k, k // bk % split_k
            before = (part < extra).select(part, extra)
            k0 = (part * each + before) * bk
            tiles = each + (part < extra).select(fx.Int32(1), fx.Int32(0))
        row0, col0 = block_m * bm, block_n * bn

        @fx.struct
        class Operands:
            a: fx.Array[fx.BFloat16, stages * bm * bk, 16]
            b: fx.Array[fx.BFloat16, stages * bn * bk, 16]

        @fx.union
        class Lds:
            ab: Operands
            c: fx.Array[fx.BFloat16, kw * bm * bn, 16]

        lds = fx.SharedAllocator().allocate(Lds)
        lds_a, lds_b = lds.ab.a.peek().ptr, lds.ab.b.peek().ptr
        lds_c = lds.c.peek().ptr
        a_buf = fx.rocdl.make_buffer_tensor(a, max_size=True)
        b_buf = fx.rocdl.make_buffer_tensor(b, max_size=True)
        out_buf = fx.rocdl.make_buffer_tensor(out, max_size=True)

        wave_offset = rocdl.readfirstlane(
            fx.Int64.ir_type, fx.Int64(tid // WAVE * WAVE * DMA_BYTES)
        )
        read = fx.make_copy_atom(fx.UniversalCopy128b(), fx.BFloat16)
        tiled = fx.make_copy_atom(fx.rocdl.BufferCopy128b(), fx.BFloat16)
        block_c = fx.flat_divide(out_buf, (bm, bn))[None, None, block_m, block_n]
        thr = mma.thr_slice(k_tid)
        copy_a = fx.make_tiled_copy_A(tiled, mma).get_slice(k_tid)
        copy_b = fx.make_tiled_copy_B(tiled, mma).get_slice(k_tid)
        layout_a, layout_b = lds_layout(bm), lds_layout(bn)
        frag_a = thr.make_fragment_A(fx.make_view(lds_a, layout_a))
        frag_b = thr.make_fragment_B(fx.make_view(lds_b, layout_b))
        acc = thr.make_fragment_C(block_c)
        # the same registers in the layout the LDS reads fill
        fill_a, fill_b = copy_a.retile(frag_a), copy_b.retile(frag_b)
        acc_row = thr.partition_C(fx.make_view(0, fx.make_layout((bm, bn), (1, 0))))
        acc_col = thr.partition_C(fx.make_view(0, fx.make_layout((bm, bn), (0, 1))))
        acc.fill(0.0)

        def load(k_tile, stage):
            load_tile(
                lds_b + stage * bn * bk,
                fx.get_iter(b_buf),
                bn,
                col0,
                n,
                b_stride,
                k0,
                k_tile,
                tid,
                wave_offset,
                tile.b_non_temporal,
            )
            load_tile(
                lds_a + stage * bm * bk,
                fx.get_iter(a_buf),
                bm,
                row0,
                m,
                a_stride,
                k0,
                k_tile,
                tid,
                wave_offset,
                False,
            )

        def multiply(stage):
            from_a = copy_a.partition_S(fx.make_view(lds_a + stage * bm * bk, layout_a))
            from_b = copy_b.partition_S(fx.make_view(lds_b + stage * bn * bk, layout_b))
            for wave in range_constexpr(kw):
                if k_wave == wave:
                    for step in range_constexpr(k_steps):
                        at = wave * k_steps + step
                        fx.copy(read, from_b[None, None, at], fill_b[None, None, at])
                        fx.copy(read, from_a[None, None, at], fill_a[None, None, at])
                        fx.gemm(
                            mma,
                            acc,
                            frag_a[None, None, at],
                            frag_b[None, None, at],
                            acc,
                            traversal_order=fx.GemmTraversalOrder.KNM,
                        )

        for stage in range_constexpr(stages - 1):
            load(stage, stage)
            rocdl.asyncmark()
        if const_expr(split):
            _zero_block(out, part, tid, row0, col0, m, n, bm, bn, threads)
            launch_tag = _take_ticket(tickets, tid, split_k)
            _publish(signals, part, tid, launch_tag)
        rocdl.sched_barrier(0)

        full = tiles - (stages - 1)
        for k_tile in range(0, full, 1):
            stage = k_tile % stages
            free = (stage + stages - 1) % stages
            rocdl.wait_asyncmark(stages - 2)
            rocdl.s_barrier()
            load(k_tile + (stages - 1), free)
            rocdl.asyncmark()
            multiply(stage)
            rocdl.sched_barrier(0)
        stage = full % stages
        for left in range_constexpr(stages - 1):
            rocdl.wait_asyncmark(stages - 2 - left)
            rocdl.s_barrier()
            multiply(stage)
            stage = (stage + 1) % stages

        rounded = fx.make_fragment_like(acc, fx.BFloat16)
        rounded.store(acc.load().to(fx.BFloat16))
        gpu.barrier()
        block_lds = fx.make_view(
            lds_c + k_wave * bm * bn, fx.make_layout((bm, bn), (bn, 1))
        )
        for i in range_constexpr(fx.size(rounded.shape).unpack()):
            block_lds[fx.get_scalar(acc_row[i]), fx.get_scalar(acc_col[i])] = rounded[i]
        if const_expr(split):
            _wait_zeroed(signals, tid, launch_tag, wait_ticks)
        else:
            gpu.barrier()

        def sum_of_waves(at, width):
            vec = fx.Vector.make_type(width, fx.BFloat16)
            total = fx.ptr_load(lds_c + at, result_type=vec)
            for wave in range_constexpr(1, kw):
                total = total + fx.ptr_load(
                    lds_c + wave * (bm * bn) + at, result_type=vec
                )
            return total

        stores = (bm * bn // store + threads - 1) // threads
        if const_expr(split):
            # a wave's lanes add consecutive pairs, whole cache lines at a time
            add = fx.make_copy_atom(
                fx.rocdl.BufferAtomicPkAdd(fx.BFloat16), fx.BFloat16
            )
            pair = fx.make_layout(2, 1)
            wave, lane = tid // WAVE, tid % WAVE
            for i in range_constexpr(stores):
                first = (threads * i + wave * WAVE) * store
                for j in range_constexpr(store // 2):
                    at = first + (j * WAVE + lane) * 2
                    if at < bm * bn:
                        block_row, block_col = at // bn, at % bn
                        row, col = row0 + block_row, col0 + block_col
                        if (row < m) and (col < n):
                            value = fx.make_rmem_tensor(pair, fx.BFloat16)
                            value.store(sum_of_waves(at, 2))
                            where = fx.get_iter(out_buf) + (row * n + col)
                            fx.copy_atom_call(add, value, fx.make_view(where, pair))
        else:
            across = bn // store
            for i in range_constexpr(stores):
                at = threads * i + tid
                if at < bm * bn // store:
                    block_row, block_col = at // across, at % across * store
                    row, col = row0 + block_row, col0 + block_col
                    if (row < m) and (col < n):
                        value = sum_of_waves(block_row * bn + block_col, store)
                        # a contiguous output can exceed 2^31 elements
                        offset = fx.Int64(row) * n + col
                        fx.ptr_store(value, fx.get_iter(out) + offset)

    def launch(
        out: fx.Tensor,
        a: fx.Tensor,
        b: fx.Tensor,
        tickets: fx.Tensor,
        signals: fx.Tensor,
        split_k: fx.Int32,
        stream: fx.Stream = fx.Stream(None),  # noqa: B008
    ):
        _ = sources
        m, n = (fx.Int32(fx.get_scalar(x)) for x in (a.shape[0], b.shape[1]))
        k = fx.Int32(fx.get_scalar(a.shape[1]))
        a_stride = fx.Int32(fx.get_scalar(a.stride[0]))
        b_stride = fx.Int32(fx.get_scalar(b.stride[1]))
        group = MMA_K // 4
        mma = fx.make_tiled_mma(
            fx.make_mma_atom(fx.rocdl.MFMA(MMA_M, MMA_N, MMA_K, fx.BFloat16)),
            fx.make_layout((mw, nw, 1), (nw, 1, 0)),
            fx.make_tile(None, None, fx.make_layout((group, 4), (1, group))),
        )
        part_k = (k + split_k - 1) // split_k
        part_k = (part_k + DMA_VEC - 1) // DMA_VEC * DMA_VEC
        blocks = ((m + bm - 1) // bm) * ((n + bn - 1) // bn)
        gemm_kernel(
            out,
            a,
            b,
            a,
            tickets,
            signals,
            m,
            n,
            k,
            split_k,
            part_k,
            a_stride,
            b_stride,
            mma,
        ).launch(grid=(blocks, split_k, 1), block=(threads, 1, 1), stream=stream)

    launch.__name__ = f"launch_{tile.name}"
    launch = flyc.jit(launch)
    launch.compile_hints["llvm_options"] = {
        "amdgpu-kernarg-preload": True,
        "amdgpu-kernarg-preload-count": 32,
        "slp-vectorize-once-used": False,
    }
    return launch


# ---- a split launch: part 0 zeroes the block of C, the parts wait for it, then all add


@flyc.jit
def _zero_block(out, part, tid, row0, col0, m, n, bm, bn, threads):
    if part == 0:
        zero = fx.full(4, 0.0, fx.BFloat16)
        for i in range_constexpr(bm * bn // threads // 4):
            at = threads * i + tid
            block_row, block_col = at // (bn // 4), at % (bn // 4) * 4
            row, col = row0 + block_row, col0 + block_col
            if row < m and col < n:
                ptr = fx.PointerType.get(fx.Int8.ir_type, fx.AddressSpace.Global, 1)
                where = fx.inttoptr(ptr, _address(out, row * n + col, BF16))
                llvm.InlineAsmOp(
                    None,
                    [fx.to_llvm_ptr(where), zero],
                    "global_store_dwordx2 $0, $1, off sc0 sc1",
                    "v,v",
                    has_side_effects=True,
                )


@flyc.jit
def _take_ticket(tickets, tid, split_k):
    """The launch's index, from a counter that every launch on these words moves by ``split_k``: no reset. Only thread
    0 holds it."""
    tag = fx.Int32(0)
    if tid == 0:
        ticket = fx.atomic_add(
            _sync_ptr(tickets, fx.block_idx.x, fx.Int64), fx.Int64(1), syncscope="agent"
        )
        tag = (ticket // split_k.to(fx.Int64) + 1).to(fx.Int32)
    return tag


@flyc.jit
def _publish(signals, part, tid, tag):
    if part == 0:
        rocdl.s_waitcnt(vmcnt=0)
        gpu.barrier()
        if tid == 0:
            fx.generic_store(
                _sync_ptr(signals, fx.block_idx.x, fx.Int32),
                tag,
                memory_order=fx.AtomicOrdering.Monotonic,
                syncscope="agent",
            )


@flyc.jit
def _wait_zeroed(signals, tid, tag, wait_ticks):
    if tid == 0:
        seen = tag + 1
        polls = fx.Int32(0)
        start = fx.Int64(0)
        while seen != tag:
            seen = fx.generic_load(
                _sync_ptr(signals, fx.block_idx.x, fx.Int32),
                memory_order=fx.AtomicOrdering.Monotonic,
                syncscope="agent",
            )
            polls = polls + 1
            if polls % CHECK_POLLS == 0:
                now = clock()
                start = (polls == CHECK_POLLS).select(now, start)
                if now - start > fx.Int64(wait_ticks):
                    llvm.InlineAsmOp(None, [], "s_trap 2", "", has_side_effects=True)
    rocdl.sched_barrier(0)
    gpu.barrier()
