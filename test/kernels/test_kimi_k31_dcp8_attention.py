# SPDX-License-Identifier: Apache-2.0
"""The DCP8 attentions with a row's heads apart on one gfx950 GPU: the bytes of SGLang's two launches, eagerly and in a
replayed graph.

The outputs are full of a pattern ahead of every launch, so a store it leaves out shows."""

import pytest
import torch

BF = torch.bfloat16
POOL, TOPK, SCALE = 1 << 17, 2048, 192**-0.5
# 6, 3 and 2 blocks a row, the last row count of each, and the most rows there are; SGLang splits a row's keys
# under 32 rows, which sums in another order
ROWS = (32, 42, 43, 48, 85, 86, 108, 128)
# no key, one, and both sides of every tile and of the kernels' paths: ``roles.hip`` has another past 768 keys
EDGES = (
    *(0, 1, 31, 32, 33, 63, 64, 65, 96, 97, 128, 129, 160, 161, 192),
    *(255, 256, 257, 288, 289, 320, 321, 767, 768, 769, 1023, 2048),
)
PATTERN = 0xA5

pytestmark = pytest.mark.skipif(
    not torch.cuda.is_available()
    or not torch.version.hip
    or not torch.cuda.get_device_properties(0).gcnArchName.startswith("gfx950"),
    reason="needs a gfx950 GPU",
)


def _bytes(t: torch.Tensor) -> torch.Tensor:
    return t.contiguous().view(torch.uint8)


def _kv(gen) -> torch.Tensor:
    """[POOL, 656] rows as SGLang stores them: 512 FP8 codes, 4 fp32 scales, 64 bf16 RoPE channels."""
    kv = torch.randint(0, 256, (POOL, 656), dtype=torch.uint8, device="cuda", generator=gen)
    kv[:, :512] &= 0xBF  # finite codes
    scales = torch.tensor([0.0625, 0.125, 0.125, 0.0625], device="cuda")
    kv[:, 512:528] = scales.view(torch.uint8)
    rope = torch.randn(POOL, 64, device="cuda", generator=gen) * 0.1
    kv[:, 528:] = rope.to(BF).view(torch.uint8)
    return kv


def _query(rows: int, gen, wide: bool) -> torch.Tensor:
    """[rows, 96, 512] bf16, heads first in memory as past 24 rows; ``wide``: any number up to 2^60, whose scores are
    finite, zeros and the smallest among them."""
    shape = (96, rows, 512)
    if wide:
        q = torch.randint(0, 0x5D80, shape, dtype=torch.int32, device="cuda", generator=gen)
        q |= torch.randint(0, 2, shape, dtype=torch.int32, device="cuda", generator=gen) << 15
        return q.to(torch.int16).view(BF).transpose(0, 1)
    sharp = torch.tensor([1.0, 8.0, 32.0], device="cuda").repeat(32)[:, None, None]
    return (torch.randn(shape, device="cuda", generator=gen) * sharp).to(BF).transpose(0, 1)


@pytest.mark.parametrize("launch_of", ("HeadsApart", "Roles"))
@pytest.mark.parametrize("rows", ROWS)
def test_the_bytes_of_sglangs_two_launches(rows, launch_of):
    from sglang.kernels.ops.attention.dsa.sparse_mla_decode_gfx950 import (
        sparse_mla_decode_gfx950,
    )

    from sgl_amd_mono.kimi_k31.gfx950.dcp8_attention import host

    gen = torch.Generator("cuda").manual_seed(rows)
    kv = _kv(gen).view(torch.float8_e4m3fn)[:, None]
    apart = getattr(host, launch_of)((rows,), torch.device("cuda"))
    q_nope = _query(rows, gen, False).clone()  # keeps the strides
    q_rope = torch.zeros(rows, 96, 192, dtype=BF, device="cuda")
    slots = torch.zeros(rows, TOPK, dtype=torch.int32, device="cuda")
    lens = torch.zeros(rows, dtype=torch.int32, device="cuda")

    def fill(seed: int) -> None:
        q_nope.copy_(_query(rows, gen, seed == 1))
        q_rope.normal_(generator=gen)
        slots.random_(0, POOL, generator=gen)
        edges = torch.tensor([EDGES[(5 * seed + r) % len(EDGES)] for r in range(rows)])
        lens.copy_(edges if seed < 2 else torch.randint(200, 320, (rows,)))

    def launch():
        got = apart.attend(
            q_nope=q_nope, q_rope=q_rope[..., 128:], kv=kv, slots=slots, lens=lens, sm_scale=SCALE
        )  # fmt: skip
        assert got is not None
        return got

    def reference():
        return sparse_mla_decode_gfx950(q_nope, q_rope[..., 128:], kv, slots[:, None], SCALE, lens)

    def differing(got) -> int:
        want = reference()
        return sum(int((_bytes(a) != _bytes(b.view_as(a))).sum()) for a, b in zip(got, want, strict=True))

    fill(0)
    assert differing(launch()) == 0
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        outs = launch()
    for seed in (0, 1, 2, 3):
        fill(seed)
        for out in outs:
            out.view(torch.uint8).fill_(PATTERN)
        assert differing(outs), "the control passed"
        graph.replay()
        assert differing(outs) == 0, seed
