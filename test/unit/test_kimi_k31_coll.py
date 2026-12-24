# SPDX-License-Identifier: Apache-2.0
"""The host side of the decode step's collectives on CPU: what each launch gets, and what is left to SGLang."""

from types import SimpleNamespace

import pytest
import torch
import torch.distributed as dist

from sgl_amd_mono.common import peer
from sgl_amd_mono.kimi_k31.gfx950 import coll

BF = torch.bfloat16


@pytest.fixture
def built(monkeypatch):
    """A ``Collectives`` for 36 rows whose launches are recorded, and the order in which it was built."""
    order, ran = [], []

    class Memory:
        def __init__(self, nbytes, group, rank, npes, device, *, cached=False):
            assert not cached and npes == 8
            self.bytes = torch.zeros(nbytes, dtype=torch.uint8)
            self.addresses = torch.arange(8)

    launches = SimpleNamespace(
        **{n: (lambda *a, n=n: ran.append((n, a))) for n in ("sum", "gather")}
    )
    monkeypatch.setattr(peer, "PeerBuffer", Memory)
    monkeypatch.setattr(coll, "ops", lambda: order.append("build") or launches)
    monkeypatch.setattr(torch.cuda, "synchronize", lambda *a: order.append("filled"))
    monkeypatch.setattr(dist, "barrier", lambda group: order.append("met"))
    it = coll.Collectives(None, 3, "cpu", deadline_s=2.0, rows=36)
    return SimpleNamespace(it=it, ran=ran, order=order)


def test_no_rank_starts_before_every_inbox_is_unset(built):
    assert built.order[-2:] == ["filled", "met"]
    for inbox in (built.it.sums, built.it.gathers):
        assert (inbox.memory.bytes == 255).all()


def test_the_memory_holds_the_widest_step(built):
    it = built.it
    for cols in (3584, 7168, 10752):
        assert it.all_reduce(torch.zeros(36, cols, dtype=BF)).shape == (36, cols)
    for cols in (896, 20480):
        assert it.all_gather(torch.zeros(36, cols, dtype=BF)).shape == (36, 8 * cols)
    assert [name for name, _ in built.ran] == ["sum"] * 3 + ["gather"] * 2
    for name, inbox, packs in (
        ("sum", it.sums, 36 * 10752 // 64),
        ("gather", it.gathers, 36 * 20480 // 8),
    ):
        # a round counter for each wave of positions, in whole waves
        assert inbox.positions >= packs and inbox.positions % 64 == 0
        assert inbox.rounds.numel() * 64 == inbox.positions
        # one stride for every width, or the buffers of two widths overlap
        assert {a[4] for n, a in built.ran if n == name} == {inbox.positions}
    assert all(args[-1] == 200_000_000 and args[-2] == 3 for _, args in built.ran)


def test_every_group_over_the_ranks_shares_one_inbox(built):
    """Two inboxes would need twice the memory, and SGLang's TP and attention-TP groups are asked in one order."""
    made = [
        SimpleNamespace(world_size=8, cpu_group=None, rank_in_group=3) for _ in "ab"
    ]
    with pytest.raises(RuntimeError, match="plugin_collectives"):
        coll.install(made, "cpu", deadline_s=2.0, rows=36)
    for group in made:
        group.plugin_collectives = None
    it = coll.install(made, "cpu", deadline_s=2.0, rows=36)
    assert all(group.plugin_collectives is it for group in made)
    made[0].world_size = 4
    with pytest.raises(RuntimeError, match="8 GPUs"):
        coll.install(made, "cpu", deadline_s=2.0, rows=36)


def test_other_messages_are_sglangs(built):
    it, wide = built.it, torch.zeros(4, 7176, dtype=BF)
    for x in (
        torch.zeros(37, 7168, dtype=BF),
        torch.zeros(4, 7168),
        torch.zeros(7168, dtype=BF),
        torch.zeros(1, 40, dtype=BF),
        wide[:, :7168],
        wide.view(-1)[4:].view(1, -1)[:, :7168],
    ):
        assert it.all_reduce(x) is None
    for x in (
        torch.zeros(37, 896, dtype=BF),
        torch.zeros(4, 900, dtype=BF),
        wide[:, :896],
    ):
        assert it.all_gather(x) is None
    assert not built.ran
