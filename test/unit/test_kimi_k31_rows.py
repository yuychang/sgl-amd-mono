# SPDX-License-Identifier: Apache-2.0
"""o_proj on row shards on CPU: the constants host and kernel share, the batches it takes, what it makes of them."""

import re
from types import SimpleNamespace

import pytest
import torch

from sgl_amd_mono.kimi_k31.gfx950 import rows
from sgl_amd_mono.kimi_k31.gfx950.rows import host

BF = torch.bfloat16
RANK = 3


def _constant(name: str) -> str:
    return re.search(
        rf"constexpr int {name} = ([^;]+);", rows.sources()["exchange.hip"]
    )[1]


def test_the_host_and_the_kernel_agree_on_the_layout():
    assert int(_constant("kWorld")) == rows.WORLD
    assert int(_constant("kColumns")) == host.COLUMNS
    assert int(_constant("kMaxTokens")) == host.MAX_TOKENS


def test_only_batches_past_the_prefill_graphs_are_taken():
    takes = [n for n in (1, 4096, 4097, 12226, 16384, 16385) if host.RowsOProj.takes(n)]
    assert takes == [4097, 12226, 16384]


def test_every_rank_owns_rows_of_every_batch_taken(monkeypatch):
    own = lambda n: min(host.shard(n, r)[1] for r in range(rows.WORLD))  # noqa: E731
    assert min(own(n) for n in range(host.GRAPH_TOKENS + 1, host.MAX_TOKENS + 1)) == 506
    monkeypatch.setattr(host, "GRAPH_TOKENS", 0)
    taken = [n for n in range(1, 200) if host.RowsOProj.takes(n)]
    assert taken == [n for n in range(1, 200) if own(n)]
    assert 8 in taken and 9 not in taken and 49 not in taken and 57 in taken


@pytest.mark.parametrize("tokens", (4097, 12226, 12288))
def test_the_shards_are_sglangs(tokens):
    from sglang.srt.layers.layer_boundary.residual.attn_bank_hip import row_shard

    for rank in range(rows.WORLD):
        assert host.shard(tokens, rank)[1] == row_shard(tokens, rows.WORLD, rank)[1]
    assert sum(host.shard(tokens, r)[1] for r in range(rows.WORLD)) == tokens


@pytest.fixture
def small(monkeypatch):
    """Narrow heads and a library that hands out every rank's heads of the rows asked for, made from ``heads``."""
    monkeypatch.setattr(host, "COLUMNS", 4)
    monkeypatch.setattr(host, "HIDDEN", 8)
    launched = []

    def exchange(core, out, peers, epoch, rank, copy_blocks, read_blocks, deadline_s):
        launched.append((core.shape[0], epoch, deadline_s))
        size, valid = host.shard(core.shape[0], rank)
        own = heads[:, rank * size : rank * size + valid]
        out.copy_(own.transpose(0, 1).reshape(valid, -1))

    ops = SimpleNamespace(exchange=exchange, peer_bytes=lambda: 64)
    monkeypatch.setattr(rows, "ops", lambda: ops)
    memory = SimpleNamespace(addresses=torch.arange(8), bytes=torch.zeros(64))
    monkeypatch.setattr(host, "PeerBuffer", lambda *a: memory)
    heads = torch.randn(rows.WORLD, 40, 4).to(BF)
    return SimpleNamespace(heads=heads, launched=launched)


def test_an_exchange_that_leaves_a_rank_without_rows_is_refused(small):
    exchange = host.Exchange(None, RANK, torch.device("cpu"), 30.0)
    with pytest.raises(ValueError, match="without any"):
        exchange(small.heads[RANK, :27])  # shards of 4: rank 7 would start at row 28
    assert exchange.epoch == 0 and not small.launched


def test_the_rows_are_the_whole_products(small):
    whole = torch.randn(8, 32).to(BF)
    exchange = host.Exchange(None, RANK, torch.device("cpu"), 30.0)
    out = host.RowsOProj(exchange, whole).o_proj(small.heads[RANK, :31])
    assert out.shape == (4, 8)  # 31 rows are eight shards of 4, this rank's all tokens
    x = small.heads[:, 12:16].transpose(0, 1).reshape(4, 32)
    assert torch.equal(out, torch.nn.functional.linear(x, whole))
    host.RowsOProj(exchange, whole).o_proj(small.heads[RANK, :40])
    assert small.launched == [(31, 1, 30.0), (40, 2, 30.0)]


def test_the_product_leaves_the_padding_alone():
    x, whole = torch.randn(3, 32).to(BF), torch.randn(8, 32).to(BF)
    out = torch.zeros(4, 8, dtype=BF)
    host.whole_product(x, whole, out[:3])
    assert torch.equal(out[:3], torch.mm(x, whole.t())) and not out[3].any()


def test_the_weight_is_put_together_by_columns(small):
    parts = torch.randn(rows.WORLD, 8, 4).to(BF)

    class Group:
        def all_gather_into_tensor(self, out, own):
            assert torch.equal(own, parts[RANK])
            out.copy_(parts.reshape(-1, 4))

    whole = host.whole_weight(parts[RANK], Group())
    assert whole.is_contiguous() and torch.equal(whole, torch.cat(list(parts), dim=1))


def _layer(weight=None, bias=None):
    o_proj = SimpleNamespace(
        weight=torch.empty(host.HIDDEN, host.COLUMNS, dtype=BF, device="meta")
        if weight is None
        else weight,
        bias=bias,
    )
    return SimpleNamespace(self_attn=SimpleNamespace(o_proj=o_proj))


def test_a_layout_it_is_not_made_for_is_refused():
    ask = lambda layers, tp=8: host.refusal(layers, tp_size=tp, attn_tp_size=tp)  # noqa: E731
    assert ask([_layer()]) is None  # and SGLang asks for the hook
    assert "TP 4" in ask([_layer()], 4)
    assert "no layer" in ask([])
    fp8 = torch.empty(host.HIDDEN, host.COLUMNS, dtype=torch.float8_e4m3fn, device="meta")  # fmt: skip
    assert "bf16" in ask([_layer(), _layer(weight=fp8)])
    assert "bf16" in ask([_layer(bias=torch.zeros(1))])


def test_the_dsa_layers_come_first(monkeypatch):
    from sgl_amd_mono.kimi_k3.gfx950 import k1

    monkeypatch.setattr(k1, "_is_kda_layer", lambda x: x.kda)

    def make(kda, on=True):
        return SimpleNamespace(kda=kda, _row_shards=True if on else None)

    layers = [make(True, on=False), make(True), make(True), make(False), make(True)]
    assert host.choose(layers, 2) == [layers[3], layers[1]]
    assert host.choose(layers, 92) == [layers[3], layers[1], layers[2], layers[4]]
    assert host.choose(layers, 0) == []
