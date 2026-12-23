# SPDX-License-Identifier: Apache-2.0
"""The stand-alone GEMMs of a K3.1 decode step (``gfx950.gemm``) against the GEMM SGLang runs without the plugin.

K in one piece adds in a fixed order: the bytes are compared. K in parts adds with atomics in any order, so the error
against FP64 is, next to that of SGLang's launch.

    python3 -m pytest -q test/kernels/test_kimi_k31_gemm.py
"""

import pytest
import torch

pytestmark = pytest.mark.skipif(
    not torch.cuda.is_available()
    or not torch.version.hip
    or not torch.cuda.get_device_properties(0).gcnArchName.startswith("gfx950"),
    reason="needs a gfx950 GPU",
)

BF = torch.bfloat16
ROWS = (6, 8, 18, 24, 36, 40, 48, 60, 64, 72, 96, 108)


@pytest.fixture(scope="module")
def gemms():
    from sgl_amd_mono.kimi_k31.gfx950.gemm import Gemms

    return Gemms(torch.device("cuda"))


def _shapes():
    from sgl_amd_mono.kimi_k31.gfx950.gemm import BANDS, TILES

    return [*TILES, *BANDS]


def _operands(n, k, m, seed=0):
    g = torch.Generator("cuda").manual_seed(seed)
    w = torch.randn(n, k, device="cuda", generator=g) * k**-0.5
    return torch.randn(m, k, device="cuda", generator=g).to(BF), w.to(BF)


def _reference(x, w):
    """aiter's tile as SGLang launches it; the wide q_b goes through aiter's table, whose kernel starts K elsewhere."""
    from sglang.srt.layers.quantization import unquant_hip

    from sgl_amd_mono.kimi_k31.gfx950.gemm import BANDS

    if tuple(w.shape) in BANDS:
        return unquant_hip.a16w16_tgemm(x, w)
    out = x.new_empty(x.shape[0], w.shape[0])
    assert unquant_hip.a16w16_into(x, w, out)
    return out


def _error(y, exact):
    return float((y.double() - exact).norm() / exact.norm())


@pytest.mark.parametrize("shape", _shapes(), ids=str)
def test_against_sglangs_gemm(gemms, shape):
    n, k = shape
    gemms.add([shape], ROWS)
    served = [m for m in ROWS if (n, k, m) in gemms.launches]
    assert served
    for m in served:
        x, w = _operands(n, k, m)
        want, got = _reference(x, w), gemms(x, w)
        tile = gemms.launches[n, k, m][1]
        if tile is None or tile.split_k == 1:
            assert torch.equal(got.view(torch.int16), want.view(torch.int16)), m
        else:
            exact = x.double() @ w.double().T
            assert _error(got, exact) <= 1.02 * _error(want, exact), m
        x[-1, 0] += 1
        assert not torch.equal(gemms(x, w)[-1], got[-1]), "the check sees nothing"


def test_split_launches_of_one_graph_do_not_mix_their_rounds(gemms):
    n, k = 1024, 7168
    rows = (5, 40, 90)
    gemms.add([(n, k)], rows)
    pairs = [(_operands(n, k, m, s)) for s in range(3) for m in rows] * 2
    outs = [torch.empty(x.shape[0], n, dtype=BF, device="cuda") for x, _ in pairs]
    for (x, w), out in zip(pairs, outs):
        gemms(x, w, out)
    limits = [
        1.05 * _error(_reference(x, w), x.double() @ w.double().T) for x, w in pairs
    ]
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        for (x, w), out in zip(pairs, outs):
            gemms(x, w, out)
    for _ in range(200):
        for out in outs:
            out.fill_(float("nan"))
        graph.replay()
        for (x, w), out, limit in zip(pairs, outs, limits):
            assert _error(out, x.double() @ w.double().T) <= limit
