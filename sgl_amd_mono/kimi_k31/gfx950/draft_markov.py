# SPDX-License-Identifier: Apache-2.0
"""Kimi-K3.1's DSpark Markov block, all its steps in one launch on 8 GPUs.

For each of the block's steps SGLang launches five kernels: W1's rows of the previous tokens, a
GEMM with this rank's part of W2, the sampler, an all-gather of the candidates and the pick:

    logit = bf16(base[step] + bf16(W2 W1[prev]))      kept: the accept reads them
    prev  = argmax of logit / T - log(-log1p(-u))     (T = 0: of logit), the lowest id of equals

Here every CTA holds the W2 rows of 80 tokens in registers from the start, and a step is

    all CTAs      W1[prev] -> LDS, their 80 logits a row, the noise, the best of the 80
    a row's head  one CTA a row: the best of the rank's 256 candidates, to every rank
    all CTAs      the best of the 8 ranks' = the next prev

The noise is SGLang's: Philox4x32-10 of (token / 4, row, step, block counter), word token % 4. The
rounding points are SGLang's too; the GEMM's sum runs in another order.

Hand-offs are quads (three words, the tag), a 16-byte store each. A step has regions of its own, so
nothing is overwritten before it is read: a rank sends step s of the next block only after every
rank's CTAs read step s of this one, which their candidates of step s + 1, or for the last step
those of the next block, needed.
"""

import flydsl.compiler as flyc
import flydsl.expr as fx
import msgspec
from flydsl.expr import gpu
from flydsl.expr import math as fmath
from flydsl.expr import range_constexpr
from flydsl.expr.typing import Int32, Int64, T

from sgl_amd_mono.common import buffer_ops as bo
from sgl_amd_mono.common import guard
from sgl_amd_mono.common.launch import _run_compiled
from sgl_amd_mono.common.ops import (
    CM_DEV,
    CM_NT,
    CM_SYS,
    bf16_pair,
    bf16_round,
    bf_hi,
    bf_lo,
    ld_i32,
    load_ptr64,
    mfma_bf16,
    peer_bases,
    rsrc,
    uniform,
)
from sgl_amd_mono.common.plan import BLOCKS, THREADS, WAVES, kernel_sources, key_tuple
from sgl_amd_mono.common.sync import Agrees, _spin
from sgl_amd_mono.kimi_k3.gfx950.stamps import stamp, stamp_begin, stamp_flush

SOURCES = kernel_sources(__name__)

TP, RANK = 8, 512
WIDTH = 20480  # a rank's tokens
MINE = WIDTH // BLOCKS  # 80: a CTA's, five 16-row MFMA tiles
QUADS = MINE // 4  # token quads: a Philox call, an MFMA lane's four rows
CHUNKS = RANK // 128
TASKS = MINE // 16 * CHUNKS  # 20 (16 rows, K 128) MFMA tasks, 4 KB of W2 each
PER = -(-TASKS // WAVES)  # tasks a wave
XROW = RANK + 8  # bf16 a padded W1 row in LDS
MAX_ROWS, MAX_STEPS = 48, 8  # LDS and one head a row; the tag's step field
HEAD_STRIDE = BLOCKS // MAX_ROWS
NONE = 0x7FFFFFFF
STEP_POINTS = 5  # x in LDS, logits, candidate out, head's pick out, next tokens

U32 = fx.Uint32
_BUILDS: dict = {}
_STREAM = fx.Stream(None)


class MarkovBuild(msgspec.Struct, frozen=True):
    rows: int  # requests
    steps: int = 7
    timeline: bool = False
    fault_site: int = 0
    fault_after: int = 0

    @property
    def points(self) -> int:
        """start, weights in, then STEP_POINTS a step, end."""
        return 3 + STEP_POINTS * self.steps


def local_bytes() -> int:
    """This GPU's uncached hand-off buffer: a candidate quad a (step, row, CTA)."""
    return MAX_STEPS * MAX_ROWS * BLOCKS * 16


def flags_offset() -> int:
    return MAX_STEPS * MAX_ROWS * TP * 16


def exchange_bytes() -> int:
    """A rank's part of the exchange: every rank's pick a (step, row), then the guard's flags."""
    return flags_offset() + guard.FLAG_BYTES


# ---------------------------------------------------------------- small pieces
def _g4(addr):
    return fx.Vector(
        fx.ptr_load(
            fx.inttoptr(fx.PointerType.get(T.i32, fx.AddressSpace.Global, 16), addr),
            result_type=fx.Vector.make_type(4, fx.Int32),
        )
    )


def _lv(ptr, n, ty=fx.Int32):
    return fx.Vector(fx.ptr_load(ptr, result_type=fx.Vector.make_type(n, ty)))


def _put_quad(base, at, words, tag, cm):
    bo.buffer_store(
        fx.Vector.from_elements([fx.Int32(w) for w in words] + [tag], fx.Int32),
        rsrc(base),
        at * 4,
        cache_modifier=cm,
    )


def _poll_quad(base, at, tag, cm):
    """Quad ``at`` once it carries ``tag``."""

    def load():
        return fx.Vector(
            bo.buffer_load(rsrc(base), at * 4, vec_width=4, dtype=T.i32, cache_modifier=cm)
        )

    return _spin(load, lambda v: v[3] != tag, wave_agrees=Agrees.OWN_ADDRESS)


def _philox(k0, k1, c0, c1, c2, c3):
    """``tl.philox`` with 10 rounds: four words."""
    lo, hi = k0, k1
    for _ in range(10):
        a = fx.Uint64(c0) * fx.Uint64(0xD2511F53)
        b = fx.Uint64(c2) * fx.Uint64(0xCD9E8D57)
        c0, c1, c2, c3 = (
            U32(b >> fx.Uint64(32)) ^ c1 ^ lo,
            U32(b),
            U32(a >> fx.Uint64(32)) ^ c3 ^ hi,
            U32(a),
        )
        lo, hi = lo + U32(0x9E3779B9), hi + U32(0xBB67AE85)
    return c0, c1, c2, c3


def _gumbel(word):
    """-log(-log1p(-u)), u = (word + 1/2) 2^-32 as SGLang rounds it."""
    u = (word.to(fx.Float32) + fx.Float32(0.5)) * fx.Float32(2.0**-32)
    return -fmath.log(-fmath.log1p(-u))


def _better(v, i, bv, bi):
    """(v, i) if it beats (bv, bi): the larger value, the lower id of equals; NONE never wins."""
    win = (v > bv) | ((v == bv) & (i < bi))
    return win.select(v, bv), win.select(i, bi)


# ---------------------------------------------------------------- the stages of a step
def _weights(c, w2):
    """This wave's operands of the CTA's W2 rows, ``wfmt.tile_bf16`` tiles: [task][q]."""
    r = rsrc(w2)
    first = c["bid"] * (MINE // 16)
    out = []
    for i in range(PER):
        t = fx.min(c["wave"] + WAVES * i, TASKS - 1)
        tile = ((first + t // CHUNKS) * CHUNKS + t % CHUNKS) * 4
        out.append(
            [
                fx.Vector(
                    bo.buffer_load(
                        r, (tile + q) * 256 + c["lane"] * 4, vec_width=4, dtype=T.i32,
                        cache_modifier=CM_NT,
                    )
                )
                for q in range(4)
            ]
        )  # fmt: skip
    return out


@flyc.jit
def _rows_in(c):
    """W1's rows of the previous tokens -> LDS."""
    s, tid = c["S"], c["tid"]
    n = s * RANK // 8
    es = [fx.min(tid + THREADS * i, n - 1) for i in range((n + THREADS - 1) // THREADS)]
    prev = [fx.ptr_load(c["prev"] + e // (RANK // 8)) for e in es]
    vs = [
        _g4(c["w1"] + fx.Int64(p) * (RANK * 2) + fx.Int64(e % (RANK // 8) * 16))
        for p, e in zip(prev, es)
    ]
    for i in range_constexpr(len(es)):
        # threads past the end store the last 16 bytes again
        e = es[i]
        fx.ptr_store(vs[i], c["xl"] + (e // (RANK // 8) * XROW // 2 + e % (RANK // 8) * 4))
    gpu.barrier()


@flyc.jit
def _logits(c, ops):
    """The CTA's MFMA tasks -> LDS, 16 W2 rows x 16 requests each; the operands stay in their
    registers for every 16 requests."""
    lane, wave = c["lane"], c["wave"]
    for sixteen in range_constexpr(_sixteens(c["S"])):
        t = fx.min(sixteen * 16 + lane % 16, c["S"] - 1)
        for i in range_constexpr(PER):
            task = wave + WAVES * i
            at = fx.min(task, TASKS - 1)
            acc = fx.Vector.filled(4, 0.0, fx.Float32)
            for q in range_constexpr(4):
                k = at % CHUNKS * 128 + lane // 16 * 8 + 32 * q
                x = _lv(c["xl"] + (t * XROW + k) // 2, 4)
                acc = mfma_bf16(ops[i][q].bitcast(fx.BFloat16), x.bitcast(fx.BFloat16), acc)
            if task < TASKS:
                fx.ptr_store(acc, c["red"] + ((sixteen * TASKS + at) * 64 + lane) * 4)
    gpu.barrier()


def _sixteens(rows):
    return -(-rows // 16)


def _quads(c):
    """This thread's (row, token quad) items of the CTA's QUADS a row."""
    n = QUADS * c["S"]
    return [fx.min(c["tid"] + THREADS * i, n - 1) for i in range(-(-n // THREADS))]


@flyc.jit
def _pick_quad(c, step, e, live, base):
    """Item ``e``: four logits, kept, and the best of the four tokens -> LDS, by its own thread
    alone: one request has 20 items, and 512 threads storing them again took 1 us a step."""
    bid = c["bid"]
    row, j = e // QUADS, e % QUADS
    group = j // 4
    dot = None
    for ch in range_constexpr(CHUNKS):
        at = ((row // 16 * TASKS + group * CHUNKS + ch) * 64 + j % 4 * 16 + row % 16) * 4
        part = _lv(c["red"] + at, 4, fx.Float32)
        dot = part if dot is None else dot + part
    b = [bf_lo(base[0]), bf_hi(base[0]), bf_lo(base[1]), bf_hi(base[1])]
    v = [bf16_round(b[i] + bf16_round(dot[i])) for i in range(4)]
    temp = fx.ptr_load(c["temps"] + row)
    first = c["vocab"] + bid * MINE + j * 4
    words = _philox(c["key"][0], c["key"][1], U32(first >> 2), U32(row), U32(step), c["offset"])
    hot = temp != 0.0
    per = hot.select(temp, fx.Float32(1.0))
    bv, bi = fx.Float32(float("-inf")), fx.Int32(NONE)
    for i in range_constexpr(4):
        noisy = v[i] / per + _gumbel(words[i])
        bv, bi = _better(hot.select(noisy, v[i]), first + i, bv, bi)
    if live:
        pair = fx.Vector.from_elements([bf16_pair(v[0], v[1]), bf16_pair(v[2], v[3])], fx.Float32)
        bo.buffer_store(pair, rsrc(c["logits"]), _word(c, row, step, j))
        fx.ptr_store(
            fx.Vector.from_elements([bv.bitcast(fx.Int32), bi], fx.Int32), c["best"] + e * 2
        )


@flyc.jit
def _pick(c, step, base):
    """The CTA's logits and each row's best token of the CTA's 80 -> its candidate."""
    s, tid, bid = c["S"], c["tid"], c["bid"]
    es = _quads(c)
    for i in range_constexpr(len(es)):
        _pick_quad(c, step, es[i], tid + THREADS * i < QUADS * s, base[i])
    gpu.barrier()
    stamp(c["on"], c["tls"], tid, c["mark"] + 1)
    if tid < s:
        bv, bi = fx.Float32(float("-inf")), fx.Int32(NONE)
        for q in range_constexpr(QUADS):
            w = _lv(c["best"] + (tid * QUADS + q) * 2, 2)
            bv, bi = _better(w[0].bitcast(fx.Float32), w[1], bv, bi)
        at = (step * MAX_ROWS + tid) * BLOCKS + bid
        _put_quad(c["local"], at, [bv.bitcast(fx.Int32), bi, fx.Int32(0)], c["tag"], CM_DEV)
    gpu.barrier()


def _word(c, row, step, j):
    """The dword of token quad ``j``'s logits: [rows, steps, WIDTH] bf16."""
    return ((row * c["steps"] + step) * WIDTH + c["bid"] * MINE + j * 4) // 2


@flyc.jit
def _best_of(c, n, group):
    """LDS ``best``'s pairs 0 .. n - 1: each run of ``group`` -> its best, in the run's place."""
    tid = c["tid"]
    if tid < n // group:
        bv, bi = fx.Float32(float("-inf")), fx.Int32(NONE)
        for q in range_constexpr(group):
            w = _lv(c["best"] + (tid * group + q) * 2, 2)
            bv, bi = _better(w[0].bitcast(fx.Float32), w[1], bv, bi)
        fx.ptr_store(
            fx.Vector.from_elements([bv.bitcast(fx.Int32), bi], fx.Int32), c["pick"] + tid * 2
        )
    gpu.barrier()


@flyc.jit
def _head(c, step):
    """The head's row: the rank's 256 candidates -> their best, to every rank."""
    tid, row = c["tid"], c["bid"] // HEAD_STRIDE
    at = fx.min(tid, BLOCKS - 1)
    w = _poll_quad(c["local"], (step * MAX_ROWS + row) * BLOCKS + at, c["tag"], CM_DEV)
    if tid < BLOCKS:
        fx.ptr_store(fx.Vector.from_elements([w[0], w[1]], fx.Int32), c["best"] + tid * 2)
    gpu.barrier()
    _best_of(c, BLOCKS, 16)
    if tid < 16:
        fx.ptr_store(_lv(c["pick"] + tid * 2, 2), c["best"] + tid * 2)
    gpu.barrier()
    _best_of(c, 16, 16)
    if tid == 0:
        won = _lv(c["pick"], 2)
        for p in range_constexpr(TP):
            _put_quad(
                c["bases"][p], (step * MAX_ROWS + row) * TP + c["rank"],
                [won[0], won[1], fx.Int32(0)], c["tag"], CM_SYS,
            )  # fmt: skip
    gpu.barrier()


@flyc.jit
def _next(c, step):
    """Every rank's pick of each row -> the row's token."""
    s, tid = c["S"], c["tid"]
    e = fx.min(tid, TP * s - 1)
    w = _poll_quad(c["own"], step * MAX_ROWS * TP + e, c["tag"], CM_SYS)
    if tid < TP * s:
        fx.ptr_store(fx.Vector.from_elements([w[0], w[1]], fx.Int32), c["best"] + tid * 2)
    gpu.barrier()
    _best_of(c, TP * s, TP)
    if tid < s:
        token = fx.ptr_load(c["pick"] + (tid * 2 + 1))
        fx.ptr_store(token, c["prev"] + tid)
        if c["bid"] == 0:
            bo.buffer_store(
                fx.Vector.from_elements([token, fx.Int32(0)], fx.Int32),
                rsrc(c["out"]),
                (tid * c["steps"] + step) * 2,
            )
    gpu.barrier()


@flyc.jit
def _step(c, ops, base, step, base_tag):
    tid, bid, on, tls = c["tid"], c["bid"], c["on"], c["tls"]
    mark = 2 + STEP_POINTS * step
    c = dict(c, tag=base_tag | step, mark=mark)
    # issued ahead of the step's first wait
    b = [
        fx.Vector(
            bo.buffer_load(
                rsrc(base), _word(c, e // QUADS, step, e % QUADS), vec_width=2, dtype=T.i32
            )
        )
        for e in _quads(c)
    ]
    _rows_in(c)
    stamp(on, tls, tid, mark)
    _logits(c, ops)
    _pick(c, step, b)
    stamp(on, tls, tid, mark + 2)
    if (bid % HEAD_STRIDE == 0) & (bid // HEAD_STRIDE < c["S"]):
        _head(c, step)
        stamp(on, tls, tid, mark + 3)
    _next(c, step)
    stamp(on, tls, tid, mark + 4)


# ---------------------------------------------------------------- the launch
def build(key: MarkovBuild):
    if key in _BUILDS:
        return _BUILDS[key]
    s, steps = key.rows, key.steps
    assert 1 <= s <= MAX_ROWS and 1 <= steps <= MAX_STEPS

    @fx.struct
    class Smem:
        xl: fx.Array[fx.Int32, s * XROW // 2, 16]
        red: fx.Array[fx.Float32, _sixteens(s) * TASKS * 256, 16]
        best: fx.Array[fx.Int32, 2 * max(BLOCKS, QUADS * s), 16]
        pick: fx.Array[fx.Int32, 2 * MAX_ROWS, 16]
        prev: fx.Array[fx.Int32, MAX_ROWS, 16]
        temps: fx.Array[fx.Float32, MAX_ROWS, 16]
        tls: fx.Array[fx.Int64, key.points if key.timeline else 1, 16]

    keyed = key_tuple(key, SOURCES)

    @flyc.kernel(
        name=f"k31_mono_draft_markov_s{s}_n{steps}_t{int(key.timeline)}",
        known_block_size=[THREADS, 1, 1],
    )
    def markov(
        w1: Int64, w2: Int64, base: Int64, logits: Int64, anchor: Int64, anchor_row: Int32,
        temps: Int64, offset: Int64, out: Int64, key_lo: Int32, key_hi: Int32, vocab: Int32, local: Int64,
        exchange: Int64, rank: Int32, epoch: Int64, tl: Int64,
    ):  # fmt: skip
        _ = keyed
        tid, bid = fx.thread_idx.x, fx.block_idx.x
        own = load_ptr64(exchange, rank)
        with guard.scope(
            guard.Guard(
                epoch, own=own, peers=exchange, rank=rank, npes=TP, flags_offset=flags_offset(),
                fault_site=key.fault_site or None, fault_after=key.fault_after,
            )
        ):  # fmt: skip
            lds = fx.SharedAllocator().allocate(Smem).peek()
            on, tls = key.timeline, lds.tls.ptr
            stamp_begin(on, tls, tid, key.points)
            c = {
                "S": s, "steps": steps, "tid": tid, "bid": bid, "lane": tid % 64,
                "wave": tid // 64, "rank": rank, "w1": w1, "logits": logits, "out": out,
                "vocab": vocab, "key": (U32(key_lo), U32(key_hi)), "local": local, "own": own,
                "bases": peer_bases(exchange, TP), "xl": lds.xl.ptr, "red": lds.red.ptr,
                "best": lds.best.ptr, "pick": lds.pick.ptr, "prev": lds.prev.ptr,
                "temps": lds.temps.ptr, "on": on, "tls": tls,
            }  # fmt: skip
            c["offset"] = U32(uniform(ld_i32(offset, 0)))
            base_tag = (uniform(ld_i32(epoch, 0)) << 4) | 8
            ops = _weights(c, w2)
            row = fx.min(tid, s - 1)
            first, temp = ld_i32(anchor, row * anchor_row * 2), ld_i32(temps, row).bitcast(fx.Float32)
            if tid < s:
                fx.ptr_store(first, c["prev"] + tid)
                fx.ptr_store(temp, c["temps"] + tid)
            gpu.barrier()
            stamp(on, tls, tid, 1)
            for step in range(steps):
                _step(c, ops, base, fx.Int32(step), base_tag)
            stamp(on, tls, tid, key.points - 1)
            stamp_flush(on, tls, tl, tid, bid, key.points)

    @flyc.jit
    def launch(
        w1: Int64, w2: Int64, base: Int64, logits: Int64, anchor: Int64, anchor_row: Int32,
        temps: Int64, offset: Int64, out: Int64, key_lo: Int32, key_hi: Int32, vocab: Int32, local: Int64,
        exchange: Int64, rank: Int32, epoch: Int64, tl: Int64, stream: fx.Stream = _STREAM,
    ):  # fmt: skip
        _ = keyed
        markov(
            w1, w2, base, logits, anchor, anchor_row, temps, offset, out, key_lo, key_hi, vocab, local,
            exchange, rank, epoch, tl,
        ).launch(grid=(BLOCKS,), block=(THREADS,), stream=stream)  # fmt: skip

    _BUILDS[key] = launch
    return launch


def _i32(v: int) -> int:
    v &= 0xFFFFFFFF
    return v - (1 << 32) if v >= 1 << 31 else v


def markov_launch(
    key: MarkovBuild, *, w1, w2_tiled, base, logits, anchor, temps, noise_key, offset, out,
    vocab_start, local, exchange, rank, epoch, tl=None,
):  # fmt: skip
    """w1 [vocab, 512] and w2_tiled [20480, 512] (``wfmt.tile_bf16``) bf16; base and logits
    [rows, steps, 20480] bf16; anchor [rows] (any stride) and out [rows, steps] int64; temps [rows] f32 (0:
    argmax); offset int64 [1]. ``local``: ``local_bytes()`` of this GPU's uncached memory;
    ``exchange``: the address table of ``exchange_bytes()`` a rank."""
    import torch

    bf16, rows = torch.bfloat16, key.rows
    for t, dtype, shape in (
        (w1, bf16, (None, RANK)), (w2_tiled, bf16, (WIDTH, RANK)),
        (base, bf16, (rows, key.steps, WIDTH)), (logits, bf16, (rows, key.steps, WIDTH)),
        (anchor, torch.int64, (rows,)), (temps, torch.float32, (rows,)),
        (out, torch.int64, (rows, key.steps)), (offset, torch.int64, (1,)),
    ):  # fmt: skip
        assert t.dtype == dtype and t.dim() == len(shape), (t.dtype, t.shape)
        assert t.is_contiguous() or t is anchor, t.stride()
        assert all(w is None or n == w for n, w in zip(t.shape, shape)), (tuple(t.shape), shape)
    assert w1.data_ptr() % 16 == 0 and w2_tiled.data_ptr() % 16 == 0
    assert vocab_start % 4 == 0 and local.numel() * local.element_size() >= local_bytes()
    _run_compiled(
        build(key),
        w1.data_ptr(), w2_tiled.data_ptr(), base.data_ptr(), logits.data_ptr(),
        anchor.data_ptr(), anchor.stride(0), temps.data_ptr(), offset.data_ptr(), out.data_ptr(),
        _i32(noise_key), _i32(noise_key >> 32), vocab_start, local.data_ptr(),
        exchange.data_ptr(), rank, epoch.data_ptr(), 0 if tl is None else tl.data_ptr(),
        torch.cuda.current_stream(),
    )  # fmt: skip
