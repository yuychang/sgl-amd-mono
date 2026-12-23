# SPDX-License-Identifier: Apache-2.0
"""The DSA index-score launch on a gfx950 GPU: the bytes of SGLang's scorer, eagerly and in a replayed graph.

Both write into outputs full of a pattern, so a score left out, or one written past a row's bound, shows."""

import pytest
import torch

PATTERN = -7.25
# tokens and requests of the served steps, pages a request; 2048 pages take the launch of six rows a wave
CASES = [
    (tokens, requests, columns)
    for tokens, most in ((5, 16), (6, 24), (8, 8))
    for requests in (1, 2, 3, 4, 6, 8, 11, 12, 16, 20, 24)
    if requests <= most
    for columns in (65, 2048)
]

pytestmark = pytest.mark.skipif(
    not torch.cuda.is_available()
    or not torch.version.hip
    or not torch.cuda.get_device_properties(0).gcnArchName.startswith("gfx950"),
    reason="needs a gfx950 GPU",
)


def _bits(t):
    return t.contiguous().view(torch.uint8)


def _filled(*size, dtype=None, **kw):
    """``torch.empty`` full of a pattern, for every way it is called; integers stay as they are."""
    size = size[0] if not isinstance(size[0], int) else size
    kind = dtype or torch.get_default_dtype()
    if not kind.is_floating_point:
        return torch.zeros(size, dtype=dtype, **kw)
    return torch.full(size, PATTERN, dtype=dtype, **kw)


@pytest.mark.parametrize("tokens, requests, columns", CASES)
def test_the_scores_have_the_bytes_of_sglangs(tokens, requests, columns, monkeypatch):
    from sglang.kernels.ops.attention.dsa import fp4_index_hip

    from sgl_amd_mono.kimi_k31.gfx950 import dsa_scores

    device, rows, width = torch.device("cuda", 0), tokens * requests, columns * 64
    gen = torch.Generator(device=device)
    pages = 4 * columns

    def u8(low, high, *shape):
        return torch.randint(low, high, shape, dtype=torch.uint8, device=device, generator=gen)  # fmt: skip

    def draw(seed):
        """Random E2M1 nibbles, exponents near one, and lengths from nothing to the whole table."""
        gen.manual_seed(seed)
        ends = torch.randint(1, width + 1, (requests,), device=device, generator=gen)
        ends[seed % requests] = width
        if requests > 2:
            ends[(seed + 1) % requests], ends[(seed + 2) % requests] = 0, tokens
        # a verify step's rows see one more key each
        ends = (ends[:, None] - torch.arange(tokens - 1, -1, -1, device=device)).clamp_min(0)  # fmt: skip
        return dict(
            query=u8(0, 256, rows, 32, 64),
            query_scale=u8(121, 129, rows, 1, 4, 16, 4),
            weights=torch.randn(rows, 32, device=device, generator=gen),
            keys=u8(0, 256, pages, 4096),
            key_scale=u8(121, 129, pages, 256),
            tables=torch.randint(0, pages, (requests, columns), dtype=torch.int32, device=device, generator=gen),
            starts=torch.arange(0, rows + 1, tokens, dtype=torch.int32, device=device),
            ends=ends.reshape(-1).to(torch.int32),
        )  # fmt: skip

    step = draw(0)
    monkeypatch.setattr(torch, "empty", _filled)

    def reference():
        s = step
        query = fp4_index_hip.Fp4IndexQuery(s["query"], s["query_scale"])
        return fp4_index_hip.fp4_paged_mqa_logits(
            query, s["weights"], s["keys"], s["key_scale"], s["tables"], s["starts"], s["ends"], width
        )  # fmt: skip

    scores = dsa_scores.Scores(tokens, requests, columns, device)
    scores.warm_up()
    seen = torch.arange(width, device=device) < step["ends"][:, None]
    want, got = reference(), scores(**step)
    assert torch.equal(_bits(got), _bits(want))
    assert (got[~seen] == PATTERN).all() and (got[seen] != PATTERN).any()

    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        replayed = scores(**step)
    for seed in (1, 2):
        for name, fresh in draw(seed).items():
            step[name].copy_(fresh)
        want = reference()
        assert not torch.equal(_bits(replayed), _bits(want))
        replayed.fill_(PATTERN)  # a row that got shorter keeps what the last replay wrote past its end
        graph.replay()
        torch.cuda.synchronize()
        assert torch.equal(_bits(replayed), _bits(want)), seed
