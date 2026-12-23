# SPDX-License-Identifier: Apache-2.0
"""The Kimi-K3.1 draft's one QKV launch against SGLang's four, bit for bit, on gfx950.

Run this whenever this repository moves to a newer SGLang. ``draft_qkv.py`` is a copy of the
arithmetic in SGLang's ``table_qk_norm_rope_`` and does not follow a change there: the draft would
then compute other bits with SGLANG_AMD_MONO_K31_DRAFT_KV_STORE=1 than without it, and only this
test shows it.
"""

import pytest
import torch

from sgl_amd_mono.kimi_k31.gfx950 import draft_qkv as dq

pytestmark = pytest.mark.skipif(
    not torch.cuda.is_available()
    or not torch.version.hip
    or not torch.cuda.get_device_properties(0).gcnArchName.startswith("gfx950"),
    reason="requires a gfx950 GPU",
)
BF, FP8, SLOTS, EPS = torch.bfloat16, torch.float8_e4m3fn, 512, 1e-6


def _bits(x):
    return x.contiguous().view(torch.int16)


@pytest.mark.parametrize("word", (0x5A, 0xA7))
@pytest.mark.parametrize("values", ("normal", "every"))
@pytest.mark.parametrize("tokens", (1, 7, 40, 336))
def test_q_k_v_and_both_caches_keep_their_bits(tokens, values, word):
    from sglang.kernels.ops.attention.table_qk_norm_rope import table_qk_norm_rope_

    dev, (hq, hk, d) = torch.device("cuda"), (dq.HEADS_Q, dq.HEADS_K, dq.HEAD_DIM)
    g = torch.Generator(device=dev).manual_seed(tokens)
    x = torch.randn(tokens, dq.COLUMNS, device=dev, generator=g).to(BF)
    if values == "every":  # V walks through the bf16 values, NaN and infinities too
        every = torch.arange(65536, device=dev, dtype=torch.int32).to(torch.int16).view(BF)
        at = torch.arange(tokens * hk * d, device=dev) * 97 % 65536
        x[:, (hq + hk) * d :] = every[at].view(tokens, -1)
    freq = 1.0 / (1_000_000 ** (torch.arange(0, d, 2, device=dev).double() / d))
    angle = torch.arange(9000, device=dev).double()[:, None] * freq
    table = torch.cat([angle.cos(), angle.sin()], 1).float().contiguous()
    qw, kw = ((1 + 0.2 * torch.randn(d, device=dev, generator=g)).to(BF) for _ in "qk")
    pos = torch.randint(0, 9000, (tokens,), device=dev, generator=g)
    rows = torch.randperm(SLOTS - 1, device=dev, generator=g)[:tokens] + 1
    if tokens > 1:
        rows[tokens // 2] = 0  # the reserved row: not written

    filled = lambda *shape: torch.full(shape, word, dtype=torch.uint8, device=dev)  # noqa: E731
    q, k, v = (filled(tokens, h * d * 2).view(BF) for h in (hq, hk, hk))
    table_qk_norm_rope_(
        x.clone(), pos, qw, kw, table, hq, hk, d, EPS, kv_out=(k, v), q_out=q
    )  # fmt: skip
    want, live = filled(2, SLOTS, hk, d), rows != 0
    for cache, part in zip(want, (k, v)):
        cache[rows[live]] = part.to(FP8).view(torch.uint8).view(tokens, hk, d)[live]

    got, q_one = filled(2, SLOTS, hk, d), filled(tokens, hq * d * 2).view(BF)
    dq.norm_rope_store(
        x, pos, qw, kw, table, eps=EPS, q_out=q_one,
        k_cache=got[0].view(FP8), v_cache=got[1].view(FP8), rows=rows,
    )  # fmt: skip
    assert torch.equal(_bits(q_one), _bits(q))
    assert torch.equal(_bits(x[:, hq * d :]), _bits(torch.cat([k, v], 1)))
    assert torch.equal(got, want)
