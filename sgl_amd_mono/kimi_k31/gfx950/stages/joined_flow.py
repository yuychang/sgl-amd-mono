"""Packed 64-K pages in CTA storage for the wide KDA layer."""

import flydsl.expr as fx
from flydsl._mlir.dialects import llvm
from flydsl.expr import gpu, range_constexpr, rocdl
from flydsl.expr.typing import T

from sgl_amd_mono.common import buffer_ops
from sgl_amd_mono.common.ops import CM_DEV, CM_NT, CM_SYS, mfma_bf16, rsrc, uniform
from sgl_amd_mono.common.plan import THREADS, WAVES
from sgl_amd_mono.kimi_k31.gfx950.stages.tile_mma import _shuffle

PAGE = 64
BLOCK = THREADS * 4
PAGES = 19
CAPACITY = PAGES * BLOCK
ENABLE = 1 << 41


def front_layout(rows):
    """Canonical TP8 [shared | router | latent] offsets; the kernel adds rank's slice."""
    if tuple(rows) not in {(1536+112*rank, 2432+448*rank, 0) for rank in range(8)}:
        raise ValueError(f"Unexpected merged front offsets: {rows}")
    return 1536, 2432, 0


def enqueue(dst, offset, descriptor, advance, hint):
    llvm.inline_asm(
        None,
        [llvm.ptrtoint(T.i32, dst.llvm_ptr), fx.Int32(offset).ir_value(), descriptor, fx.Int32(advance).ir_value()],
        's_mov_b32 m0, $0\ns_nop 0\n'
        f'buffer_load_dwordx4 $1, $2, $3 offen {hint} lds',
        's,v,s,s,~{m0},~{memory}',
        has_side_effects=True,
    )


def issue(tid, source, stride, start, base, pages, cache, limit=None, mapping=None):
    first = uniform(tid // 64) * 256
    descriptor = buffer_ops._ptr8_to_v4i32(source)
    hint = {CM_SYS: 'sc0 sc1', CM_DEV: 'sc1', CM_NT: 'nt'}[cache]
    row = tid // 8
    piece = (tid % 8) ^ ((row // 2) % 8)
    offsets = []
    for part in range(pages):
        index = base + row + part * 64
        if limit is not None:
            index = fx.min(index, limit - 1)
        if mapping is not None:
            index = mapping(index)
        offsets.append((index * stride + start + piece * 8) * 2)

    def load(storage, step):
        for part, offset in enumerate(offsets):
            dst = storage + first + part * BLOCK
            enqueue(dst, offset, descriptor, step * PAGE * 2, hint)

    return load


def output_base(rows):
    return (PAGES - (6 if rows <= 64 else 12)) * BLOCK


def prime(storage, tid, weight, stride, columns, task, parts, rows):
    col = ((task // parts) % (columns // 64)) * 64
    start = (task % parts) * (stride // parts)
    load = issue(tid, rsrc(weight), stride, start, col, 1, CM_NT, columns)
    base = CAPACITY - 7 * BLOCK if stride == 3584 else output_base(rows)
    gpu.barrier()
    for step in range_constexpr((CAPACITY - base) // BLOCK):
        load(storage + base + step * BLOCK, step)
    rocdl.sched_barrier(0)
    gpu.barrier()


def ip_prefix(rows):
    return 7 if rows <= 64 else 5


def prime_ip(storage, tid, weight, width, columns, task, rows):
    load = issue(tid, rsrc(weight), width, task % 4 * (width // 4), task // 4 * 128, 2, CM_NT, columns)
    count = ip_prefix(rows)
    gpu.barrier()
    for index in range_constexpr(count):
        load(storage + (PAGES - (count - index)*2) * BLOCK, index)
    rocdl.sched_barrier(0)
    gpu.barrier()


def begin(storage, tid, weight, width, columns, col0, start, length, height, span,
          depth, mapping=None, fmt=0, limit=None, base=None, *, window):
    wblocks = (span + 63) // 64
    steps = length // PAGE
    assert fmt == 0 and length % PAGE == 0
    resource = rsrc(weight)
    if width == 3584:
        prefix = 7
    elif width == 1536:
        prefix = 6 if length == 768 else 12
    elif columns in (3808,6288):
        prefix = ip_prefix(height)
    else:
        prefix = steps if wblocks==1 and height<=64 else (6 if wblocks == 1 else 3)
        load = issue(tid, resource, width, start, col0, wblocks, CM_NT, columns, mapping)
        gpu.barrier()
        for step in range_constexpr(prefix):
            load(storage + (PAGES - (prefix-step)*wblocks)*BLOCK, step)
    offsets = []
    for block in range(wblocks):
        row = fx.min(col0 + block * 64 + tid // 8, columns - 1)
        if mapping is not None:
            row = mapping(row)
        piece = (tid % 8) ^ ((tid // 16) % 8)
        offsets.append((row * width + start + piece * 8) // 2)
    def read(step):
        return [fx.Vector(buffer_ops.buffer_load(resource, offset, vec_width=4, dtype=T.i32,
                        cache_modifier=CM_NT, soffset_bytes=step*128)) for offset in offsets]
    held = [read(step) for step in range(prefix, min(prefix + window, steps))]
    rocdl.sched_barrier(0)
    gpu.barrier()
    return prefix, held, read, window


def operand(storage, row, lane, half):
    piece = (half * 4 + lane // 16) ^ ((row // 2) % 8)
    vec = fx.Vector.make_type(4, fx.Int32)
    address = storage + row * 32 + piece * 4
    return fx.Vector(fx.ptr_load(address, result_type=vec)).bitcast(fx.BFloat16)


def activation(tid, storage, blocks, budget, source, stride, rows, row0, start, scope, steps):
    slots = budget // blocks
    ahead = min(steps, slots - 1)
    assert ahead>=3
    load = issue(tid, rsrc(source, rows * stride * 2), stride, start, row0, blocks, scope)

    def submit(step):
        base = storage + (step % slots) * blocks * BLOCK
        load(base, step)
        rocdl.sched_barrier(0)

    rocdl.s_waitcnt(vmcnt=0)
    for step in range_constexpr(ahead):
        submit(step)

    def next_page(step):
        base = storage + (step % slots) * blocks * BLOCK
        pending = min(ahead - 1, steps - 1 - step)
        rocdl.s_waitcnt(vmcnt=pending * blocks)
        gpu.barrier()
        if step + ahead < steps:
            submit(step + ahead)
        return base

    return next_page


def matrix(tid, source, stride, rows, row0, weight, width, columns, col0, start, length,
           height, span, vertical, horizontal, storage, ignored, emit, depth, lin, cl,
           xcm=0, wrow=None, wfmt=0, w_scale=None, wn_lim=None, wn0=None,
           wpre=None, pad_skip=False):
    prefix, held, read, window = wpre
    xblocks, wblocks = (height + 63) // 64, (span + 63) // 64
    steps = length // PAGE
    lanes = PAGES-prefix*wblocks
    assert prefix>=2 and vertical*horizontal==WAVES
    lane, wave = tid % 64, tid // 64
    wy, wx = wave // horizontal, wave % horizontal
    tm, tn = height // vertical, span // horizontal
    assert tm%16==tn%16==0
    page = activation(tid,storage,xblocks,lanes,source,stride,rows,row0,start,xcm or CM_SYS,steps)
    accum = [[fx.Vector.filled(4, 0.0, fx.Float32) for _ in range(tn // 16)] for _ in range(tm // 16)]
    for step in range_constexpr(steps):
        base = storage + (lanes + (step%prefix)*wblocks)*BLOCK
        if step>=prefix:
            for block,value in enumerate(held.pop(0)):
                fx.ptr_store(value,base+block*BLOCK+tid*4)
            if step + window < steps:
                held.append(read(step + window))
        left_page = page(step)
        for half in range_constexpr(2):
            right = [operand(base, wx * tn + col * 16 + lane % 16, lane, half) for col in range(tn // 16)]
            for row in range_constexpr(tm // 16):
                left = operand(left_page, wy * tm + row * 16 + lane % 16, lane, half)
                for col in range_constexpr(tn // 16):
                    accum[row][col] = mfma_bf16(right[col], left, accum[row][col])
        rocdl.sched_barrier(0)
    if lin is not None:
        _shuffle(tid, lane, wave, accum, cl, height, span, tm, tn, wy, wx, row0, lin)
    else:
        for row in range_constexpr(tm // 16):
            for col in range_constexpr(tn // 16):
                emit(row0 + wy * tm + row * 16 + lane % 16, wx * tn + col * 16 + 4 * (lane // 16), accum[row][col], None)
