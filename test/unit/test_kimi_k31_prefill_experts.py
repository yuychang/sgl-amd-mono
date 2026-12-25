from types import SimpleNamespace
from unittest.mock import Mock

import pytest
import torch

from sgl_amd_mono.kimi_k31.gfx950 import prefill_experts


@pytest.fixture
def route(monkeypatch):
    monkeypatch.setattr(prefill_experts.ctypes, "CDLL", Mock())
    return prefill_experts.RoutedPrefill(SimpleNamespace(rank_in_group=0), "cpu", False, True)


@pytest.mark.parametrize("tokens", [0, 1024, 2048, 4095, 16385])
def test_uncovered_keeps_stock(route, tokens):
    assert route(None, None, range(tokens), None, None, None, None, capturing=False) is None


def test_disabled_and_capture(route):
    assert route(None, None, range(4096), None, None, None, None, capturing=True) is None
    route.experts = False
    assert route(None, None, range(8192), None, None, None, None, capturing=False) is None


def arguments(route, tokens):
    def tensor(*shape, dtype=torch.uint8):
        return torch.empty(shape, dtype=dtype, device="meta")

    experts = SimpleNamespace(
        moe_runner_config=SimpleNamespace(gemm1_alpha=4., gemm1_clamp_limit=25.),
        w13_weight=tensor(896, 768, 1792),
        w13_weight_scale=tensor(896 * 768, 112),
        w2_weight=tensor(896, 3584, 192),
        w2_weight_scale=tensor(896 * 3584, 16),
    )
    return (
        SimpleNamespace(moe=SimpleNamespace(experts=experts)),
        (tensor(tokens, 3584), tensor(tokens, 112)),
        tensor(tokens, 16, dtype=torch.int32),
        tensor(tokens, 16, dtype=torch.float32),
        tensor((tokens + 7) // 8, 7168, dtype=torch.bfloat16),
        route.group,
        None,
    )


@pytest.mark.parametrize("tokens", [4096, 4097, 8192, 12288, 16384])
def test_shard_layout(route, tokens, monkeypatch):
    from sglang.kernels.ops.moe import k3_a8w4_gfx950 as ops

    route.owner = True
    route.deliver = Mock()
    route.gate = Mock(return_value=(None, None, None, None, None, 64))
    monkeypatch.setattr(ops, "_down", Mock(return_value=(None, None)))
    args = arguments(route, tokens)
    output = route(*args, capturing=False)
    assert output.shape == ((tokens + 7) // 8, 3584) and output.dtype == torch.bfloat16
    route.deliver.assert_called_once()
    assert ops._down.call_args.kwargs["shuffled_scale"]
    args[0].moe.experts.moe_runner_config.gemm1_alpha = 3.0
    with pytest.raises(RuntimeError, match="activation"):
        route(*args, capturing=False)


def test_graph_keeps_original_gate(route, monkeypatch):
    from sglang.kernels.ops.moe import k3_a8w4_gfx950 as ops

    route.owner = True
    route.deliver = Mock()
    route.gate = Mock(side_effect=AssertionError("unexpected eager gate"))
    monkeypatch.setattr(ops, "_sort_routes", Mock(return_value=(None, None, None)))
    monkeypatch.setattr(ops, "_gateup", Mock(return_value=(None, None)))
    monkeypatch.setattr(ops, "_down", Mock(return_value=(None, None)))
    assert route(*arguments(route, 4096), capturing=True).shape == (512, 3584)
    route.deliver.assert_called_once()
    assert not ops._down.call_args.kwargs["shuffled_scale"]
