# SPDX-License-Identifier: Apache-2.0
"""A Kimi-K3.1 draft layer's Q, K and V after the projection, in one Triton launch.

It norms and rotates Q and K as SGLang's ``table_qk_norm_rope_`` does, and also casts K and V to
FP8 and stores them in the KV cache: SGLang takes four launches. The statements are its kernel's,
in its order, so that every output keeps its bits; only the rotation's products are rounded
explicitly, which its own build does and a build with the stores would not.
"""

from __future__ import annotations

import torch
import triton
import triton.language as tl

HEADS_Q, HEADS_K, HEAD_DIM = 12, 2, 64  # of one of 8 ranks
COLUMNS = (HEADS_Q + 2 * HEADS_K) * HEAD_DIM


@triton.jit
def _fp8_e4m3fn_bits(x):
    """FP32 -> E4M3FN bits as torch casts: to nearest, ties to even, NaN past the range."""
    bits = x.to(tl.int32, bitcast=True)
    mag = bits & 0x7FFFFFFF
    # adding 2^14 leaves a subnormal's rounded bits at the bottom of the sum
    small = (mag.to(tl.float32, bitcast=True) + 16384.0).to(
        tl.int32, bitcast=True
    ) - 0x46800000
    rest = (mag - 0x3C000000 + 0x7FFFF + ((mag >> 20) & 1)) >> 20
    code = tl.where(mag < 0x3C800000, small, rest)
    code = tl.where(mag >= 0x43F00000, 0x7F, code)
    return (code | ((bits >> 24) & 0x80)).to(tl.uint8)


@triton.jit
def _rounded_product(a, b):
    """a * b rounded to FP32, never fused with a sum after it."""
    return tl.inline_asm_elementwise(
        "v_mul_f32 $0, $1, $2", "=v,v,v", [a, b], dtype=tl.float32, is_pure=True, pack=1
    )


@triton.jit
def _norm_rope_store(
    qkv,
    q_weight,
    k_weight,
    cos_sin,
    positions,
    positions_stride,  # unused: it keeps the argument layout, and with it the machine code
    qkv_stride,
    q_size,
    k_cache,
    v_cache,
    q_out,
    NHQ: tl.constexpr,
    NH: tl.constexpr,
    D: tl.constexpr,
    EPS: tl.constexpr,
    rows,
    rows_stride,
    k_cache_stride,
    v_cache_stride,
):
    # One program a (token, head): Q's and K's heads, then V's.
    t = tl.program_id(0).to(tl.int64)
    heads = tl.program_id(1) + tl.arange(0, 1)
    NHK: tl.constexpr = NH - NHQ
    hv = tl.program_id(1) - NH
    if hv >= 0:
        d = tl.arange(0, D)
        v = tl.load(qkv + t * qkv_stride + q_size + (NHK + hv) * D + d)
        row = tl.load(rows + t * rows_stride).to(tl.int64)
        v_row = v_cache + row * v_cache_stride + hv * D
        tl.store(v_row + d, _fp8_e4m3fn_bits(v.to(tl.float32)), mask=row != 0)
        return

    HALF: tl.constexpr = D // 2
    half_ar = tl.arange(0, HALF)[None, :]
    d_ar = tl.arange(0, D)[None, :]
    pos = tl.load(positions + t).to(tl.int64)
    cos = tl.load(cos_sin + pos * D + half_ar)
    sin = tl.load(cos_sin + pos * D + HALF + half_ar)

    is_q = (heads < NHQ)[:, None]
    col0 = tl.where(heads < NHQ, heads * D, q_size + (heads - NHQ) * D).to(tl.int64)
    at = (qkv + t * qkv_stride + col0)[:, None]
    mask = (heads < NH)[:, None]
    x = tl.load(at + d_ar, mask=mask, other=0).to(tl.float32)
    ms = tl.sum(x * x, 1) / D
    inv = (1.0 / tl.sqrt(ms + EPS))[:, None]
    w1 = tl.where(
        is_q, tl.load(q_weight + half_ar), tl.load(k_weight + half_ar)
    ).to(tl.float32)
    w2 = tl.where(
        is_q, tl.load(q_weight + HALF + half_ar), tl.load(k_weight + HALF + half_ar)
    ).to(tl.float32)
    x1 = tl.load(at + half_ar, mask=mask, other=0).to(tl.float32) * inv * w1
    x2 = tl.load(at + HALF + half_ar, mask=mask, other=0).to(tl.float32) * inv * w2
    x1 = x1.to(tl.bfloat16).to(tl.float32)
    x2 = x2.to(tl.bfloat16).to(tl.float32)
    o1 = _rounded_product(x1, cos) - _rounded_product(x2, sin)
    o2 = _rounded_product(x2, cos) + _rounded_product(x1, sin)

    # K stays in qkv too, where the attention reads the block's own rows.
    at = tl.where(is_q, (q_out + (t * NHQ + heads) * D)[:, None], at)
    tl.store(at + half_ar, o1.to(tl.bfloat16), mask=mask)
    tl.store(at + HALF + half_ar, o2.to(tl.bfloat16), mask=mask)
    # Q has row 0, SGLang's reserved one, which nothing is stored to.
    row = tl.where(is_q, 0, tl.load(rows + t * rows_stride).to(tl.int64))
    cached = k_cache + row * k_cache_stride + (heads[:, None] - NHQ) * D
    k1 = _fp8_e4m3fn_bits(o1.to(tl.bfloat16).to(tl.float32))
    k2 = _fp8_e4m3fn_bits(o2.to(tl.bfloat16).to(tl.float32))
    tl.store(cached + half_ar, k1, mask=row != 0)
    tl.store(cached + HALF + half_ar, k2, mask=row != 0)


def norm_rope_store(
    qkv: torch.Tensor,
    positions: torch.Tensor,
    q_weight: torch.Tensor,
    k_weight: torch.Tensor,
    cos_sin: torch.Tensor,
    *,
    eps: float,
    q_out: torch.Tensor,
    k_cache: torch.Tensor,
    v_cache: torch.Tensor,
    rows: torch.Tensor,
) -> None:
    """Q of ``qkv`` [tokens, COLUMNS] normed and rotated into ``q_out``, K in place; that K, and V
    as it is, to row ``rows[token]`` of the FP8 caches [slots, HEADS_K, HEAD_DIM]. Row 0 is not written."""
    tokens = qkv.shape[0]
    assert qkv.dtype == q_out.dtype == torch.bfloat16 and qkv.shape[1] == COLUMNS
    assert q_out.shape == (tokens, HEADS_Q * HEAD_DIM) and q_out.is_contiguous()
    assert cos_sin.dtype == torch.float32 and rows.ndim == 1 and rows.shape[0] >= tokens
    for cache in (k_cache, v_cache):
        assert cache.dtype == torch.float8_e4m3fn
        assert cache.shape[1:] == (HEADS_K, HEAD_DIM)
        assert cache.stride()[1:] == (HEAD_DIM, 1)
    _norm_rope_store[(tokens, HEADS_Q + 2 * HEADS_K)](
        qkv,
        q_weight,
        k_weight,
        cos_sin,
        positions,
        positions.stride(0),
        qkv.stride(0),
        HEADS_Q * HEAD_DIM,
        k_cache.view(torch.uint8),
        v_cache.view(torch.uint8),
        q_out,
        NHQ=HEADS_Q,
        NH=HEADS_Q + HEADS_K,
        D=HEAD_DIM,
        EPS=eps,
        rows=rows,
        rows_stride=rows.stride(0),
        k_cache_stride=k_cache.stride(0),
        v_cache_stride=v_cache.stride(0),
        num_warps=4,
    )
