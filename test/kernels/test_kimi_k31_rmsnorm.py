# SPDX-License-Identifier: Apache-2.0
"""The RMSNorm launch on a gfx950 GPU: the bytes of SGLang's norm (aiter's kernel), eagerly and in a replayed graph."""

import pytest
import torch

BF = torch.bfloat16
PATTERN = -7.25
ROWS = (1, 6, 8, 48, 66, 144, 384, 4096)
# how the rows are made: a hidden state, one with a few huge channels, squares near fp32's ends, rows of zeros
KINDS = ("normal", "outliers", "tiny", "huge", "zeros")

pytestmark = pytest.mark.skipif(
    not torch.cuda.is_available()
    or not torch.version.hip
    or not torch.cuda.get_device_properties(0).gcnArchName.startswith("gfx950"),
    reason="needs a gfx950 GPU",
)


def _filled(*size, dtype=None, **kw):
    """``torch.empty`` full of a pattern, for every way it is called; integers stay as they are."""
    size = size[0] if not isinstance(size[0], int) else size
    kind = dtype or torch.get_default_dtype()
    if not kind.is_floating_point:
        return torch.zeros(size, dtype=dtype, **kw)
    return torch.full(size, PATTERN, dtype=dtype, **kw)


def _rows(kind, m, n, gen):
    x = torch.randn(m, n, device="cuda", generator=gen)
    x = x * torch.rand(m, 1, device="cuda", generator=gen).mul(20).exp2()
    if kind == "outliers":
        x[:, torch.randint(n, (5,), device="cuda", generator=gen)] *= 300
    elif kind in ("tiny", "huge"):
        x = torch.randn(m, n, device="cuda", generator=gen) * (1e-21 if kind == "tiny" else 1e17)  # fmt: skip
    elif kind == "zeros":
        x[::2] = 0
    return x.to(BF)


def _bits(t):
    return t.contiguous().view(torch.uint8)


@pytest.mark.parametrize("n", (3584, 7168))
def test_the_norm_has_the_bytes_of_aiters(n, monkeypatch):
    from sglang.srt.layers.layernorm import RMSNorm

    from sgl_amd_mono.kimi_k31.gfx950 import rmsnorm

    monkeypatch.setattr(torch, "empty", _filled)
    monkeypatch.setattr(
        torch, "empty_like", lambda t, **kw: torch.full_like(t, PATTERN)
    )
    gen = torch.Generator(device="cuda").manual_seed(n)
    aiters, ours = RMSNorm(n, eps=1e-5), RMSNorm(n, eps=1e-5)
    weight = torch.randn(n, device="cuda", generator=gen).to(BF)
    weight[::97] = -0.0
    for norm in (aiters, ours):
        norm.weight = torch.nn.Parameter(weight, requires_grad=False)
    assert rmsnorm.install(torch.nn.ModuleList([ours])) == 1
    assert ours._forward_method == ours.forward_aiter, (
        "not the route of a server with aiter"
    )
    for m in ROWS:
        for kind in KINDS:
            x = _rows(kind, m, n, gen)
            want, got = aiters(x), ours(x)
            differ = int((_bits(want) != _bits(got)).sum())
            assert differ == 0, (n, m, kind, differ)
            assert kind != "normal" or not (got == PATTERN).all(-1).any()
        # rows of a wider buffer: aiter's norm gets a dense copy of them
        wide = torch.randn(m, n + 512, device="cuda", generator=gen).to(BF)
        x = wide[:, 512:]
        assert torch.equal(_bits(aiters(x)), _bits(ours(x)))

        x = _rows("normal", m, n, gen)
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            replayed = ours(x)
        x.copy_(_rows("outliers", m, n, gen))
        want = aiters(x)
        assert not torch.equal(_bits(replayed), _bits(want))
        graph.replay()
        torch.cuda.synchronize()
        assert torch.equal(_bits(replayed), _bits(want)), (n, m)


def speed() -> None:
    """us a launch, replayed graphs of 50, aiter's twice; no verdict. python test_kimi_k31_rmsnorm.py"""
    import random
    import statistics

    from sglang.srt.layers.layernorm import RMSNorm

    from sgl_amd_mono.kimi_k31.gfx950 import rmsnorm

    n_launch, arms = 50, {}
    for n in (7168, 3584):
        norms = {a: RMSNorm(n, eps=1e-5) for a in ("aiter", "again", "ours")}
        for norm in norms.values():
            norm.weight = torch.nn.Parameter(torch.ones(n, device="cuda", dtype=BF), requires_grad=False)  # fmt: skip
        rmsnorm.install(torch.nn.ModuleList([norms["ours"]]))
        for m in (8, 48, 144, 4096):
            x = torch.randn(m, n, device="cuda").to(BF)
            for arm, norm in norms.items():
                norm(x)
                graph = torch.cuda.CUDAGraph()
                with torch.cuda.graph(graph):
                    for _ in range(n_launch):
                        norm(x)
                arms[arm] = graph
            times = {a: [] for a in arms}
            start, end = (torch.cuda.Event(enable_timing=True) for _ in range(2))
            for r in range(31):
                order = list(arms)
                random.Random(r).shuffle(order)
                for arm in order:
                    start.record()
                    arms[arm].replay()
                    end.record()
                    end.synchronize()
                    if r:
                        times[arm].append(start.elapsed_time(end) * 1e3 / n_launch)
            print(f"SPEED {n} columns {m:5d} rows: " + "  ".join(f"{a} {statistics.median(t):.2f}" for a, t in times.items()), flush=True)  # fmt: skip


if __name__ == "__main__":
    speed()
