from itertools import permutations
from unittest.mock import Mock

import pytest
import torch

from sgl_amd_mono.kimi_k31.gfx950.prefill_order import decode_groups, witness
from sgl_amd_mono.kimi_k31.gfx950.prefill_experts import RoutedPrefill


@pytest.fixture
def probes():
    return torch.stack([witness(rank, "cpu") for rank in range(8)])


def test_chain(probes):
    orders = torch.tensor(list(permutations(range(8))))
    total = probes[orders[:, 0]]
    for index in range(1, 8):
        total = total + probes[orders[:, index]]
    codes, valid = decode_groups(total)
    assert valid.item()
    inferred = (codes[:, None] >> torch.arange(0, 24, 3)) & 7
    assert torch.equal(orders[:, :2].sort(1).values, inferred[:, :2])
    assert torch.equal(orders[:, 2:], inferred[:, 2:])


def test_single_round_and_unrecognized_order(probes):
    code, valid = decode_groups(probes.float().sum(0).bfloat16())
    assert valid.item() and code.item() == -1
    pairs = probes[:4] + probes[4:]
    _, valid = decode_groups((pairs[0] + pairs[2]) + (pairs[1] + pairs[3]))
    assert not valid.item()


def test_missing_order_keeps_native_collective(monkeypatch):
    import ctypes

    from sgl_amd_mono.kimi_k31.gfx950 import prefill_experts

    monkeypatch.setattr(ctypes, "CDLL", Mock())
    monkeypatch.setattr(prefill_experts, "_build", Mock())
    dispatch = RoutedPrefill(Mock(rank_in_group=2), "cpu", False, True)
    dispatch.owner = True
    dispatch.orders = {512: object()}
    assert dispatch(None, None, range(4097), None, range(513), None, None, capturing=False) is None
