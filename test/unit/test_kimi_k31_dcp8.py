# SPDX-License-Identifier: Apache-2.0
"""The DCP8 launches on CPU: the constants host and kernels share, which steps the host side takes, and where
SGLang finds it."""

import re
import sys
from types import SimpleNamespace

import pytest
import torch

from sgl_amd_mono.kimi_k31.gfx950 import dcp8
from sgl_amd_mono.kimi_k31.gfx950.dcp8 import host

BF = torch.bfloat16


class _Ops:
    """The built library: records every launch's arguments."""

    def __init__(self):
        self.launched = []

    def topk_data_bytes(self):
        return 64

    topk_flag_bytes = topk_data_bytes

    def tail_inbox_bytes(self, rows):
        return rows

    def topk(self, *args):
        self.launched.append(("topk", args))

    def tail(self, *args):
        self.launched.append(("tail", args))

    def front_fits(self):
        return True

    def front_query(self, *args):
        self.launched.append(("query", args))

    def front_select(self, *args):
        self.launched.append(("select", args))


@pytest.fixture
def ops(monkeypatch):
    ops, made = _Ops(), []

    def buffer(nbytes, group, rank, npes, device, cached=False):
        made.append((nbytes, cached))
        addresses = torch.arange(npes) + 1000 * len(made)
        return SimpleNamespace(bytes=torch.zeros(nbytes), addresses=addresses)

    monkeypatch.setattr(host, "PeerBuffer", buffer)
    monkeypatch.setattr(dcp8, "ops", lambda: ops)
    ops.made = made
    return ops


def _constant(source: str, name: str) -> str:
    return re.search(rf"constexpr int {name} = ([^;]+);", source)[1]


def test_the_host_and_the_kernels_agree_on_the_layouts():
    src = dcp8.sources()
    assert set(src) == {"device.h", "select.h", "topk.h", "topk.hip", "front.hip", "tail.hip"}  # fmt: skip
    assert int(_constant(src["device.h"], "kWorld")) == dcp8.WORLD
    assert int(_constant(src["select.h"], "kTopK")) == host.TOPK
    assert int(_constant(src["topk.h"], "kMaxRows")) == host.TOPK_ROWS
    threads = int(_constant(src["select.h"], "kThreads"))
    assert int(_constant(src["topk.h"], "kLocalPer")) * threads == host.CHUNK
    assert host.CHUNK // host.TOPK == host.MAX_CHUNKS
    tail = {n: int(_constant(src["tail.hip"], n)) for n in ("kHeads", "kIn", "kDim", "kHalves", "kMaxRows", "kMaxWideRows", "kMaxSplitKRows")}  # fmt: skip
    assert (tail["kHeads"], tail["kIn"], tail["kDim"]) == (host.HEADS, host.LATENT, host.HEAD_DIM)  # fmt: skip
    assert tail["kHeads"] * tail["kHalves"] == host.TAIL_BLOCKS
    assert (tail["kMaxRows"], tail["kMaxWideRows"]) == host.INBOX_ROWS
    assert host.SPLIT_K_ROWS <= tail["kMaxSplitKRows"]
    front = {n: _constant(src["front.hip"], n) for n in ("kHeads", "kDimK", "kDimQb", "kDimWq", "kNope", "kAbsorbed", "kMaxFrontRows")}  # fmt: skip
    assert (front["kDimQb"], front["kDimWq"]) == ("kHeads * 192", "32 * 128")
    assert [int(front[n]) for n in ("kHeads", "kDimK", "kNope", "kAbsorbed")] == [host.HEADS, host.Q_LORA, host.NOPE, host.LATENT]  # fmt: skip
    assert max(host.FRONT_ROWS) <= int(front["kMaxFrontRows"])


def test_a_row_is_split_into_chunks_only_past_what_one_block_holds():
    c = host.CHUNK
    assert [host.max_chunks(w) for w in (1, 2 * c, 2 * c + 1, 5 * c, 9 * c)] == [1, 1, 3, 5, 8]  # fmt: skip


# ---------------------------------------------------------------- tail
def _tail_step(rows, **changed):
    step = dict(
        partials=torch.zeros(rows, 96, 512, dtype=BF),
        lse=torch.zeros(rows, 96),
        w_vc_tiled=torch.zeros(1),
        base_e=True,
        gate=torch.zeros(rows, 1536, dtype=BF),
    )
    return {**step, **changed}


def _tail(max_rows):
    return host.Tail(None, 3, torch.device("cpu"), max_rows)


def test_the_second_inbox_is_made_only_for_steps_past_the_first(ops):
    assert [b.rows for b in _tail(96).inboxes] == [96]
    assert ops.made == [(96, False)]
    tail = _tail(288)
    assert [b.rows for b in tail.inboxes] == [96, 144] and tail.nbytes == 240
    assert _tail(96)(**_tail_step(97)) is None and tail(**_tail_step(145)) is None
    assert not ops.launched


def test_a_step_runs_on_its_inbox_in_its_order_of_operations(ops):
    tail = _tail(144)
    for rows, box, split_k in ((1, 0, 4), (24, 0, 4), (25, 0, 1), (96, 0, 1), (97, 1, 1), (144, 1, 1)):  # fmt: skip
        out = tail(**_tail_step(rows))
        assert out.shape == (rows, 12, 128) and out.dtype == BF
        args = ops.launched[-1][1]
        assert args[5] is tail.inboxes[box].addresses and args[6] is tail.inboxes[box].epochs  # fmt: skip
        assert args[7:] == (3, True, split_k)


def test_a_step_of_another_layout_is_sglangs(ops):
    tail = _tail(96)
    for changed in (
        dict(w_vc_tiled=None),
        dict(partials=torch.zeros(8, 12, 512, dtype=BF)),
        dict(partials=torch.zeros(8, 96, 512)),
        dict(lse=torch.zeros(8, 96, dtype=BF)),
        dict(gate=torch.zeros(8, 1535, dtype=BF)),
        dict(gate=torch.zeros(8, 1536)),
    ):
        assert tail(**_tail_step(8, **changed)) is None
    assert not ops.launched


def test_a_gate_the_kernel_cannot_read_in_place_is_copied(ops):
    tail, wide = _tail(96), torch.randn(8, 3808 + 4).to(BF)
    tail(**_tail_step(8, gate=wide[:, :1536]))  # rows 3812 elements apart
    tail(**_tail_step(8, gate=None))
    kept = torch.randn(8, 3808).to(BF)[:, 2272:]
    tail(**_tail_step(8, gate=kept))
    copied, none, used = (args[4] for _, args in ops.launched)
    assert none is None and used is kept
    assert copied.is_contiguous() and torch.equal(copied, wide[:, :1536])


# ---------------------------------------------------------------- top-k
def _topk_step(rows, width=4096, **changed):
    lens = torch.zeros(rows, dtype=torch.int32)
    step = dict(
        logits=torch.zeros(rows, width), local_lens=lens.long(), global_lens=lens,
        page_table=torch.zeros(rows, 4, dtype=torch.int32), topk=2048, page_size=64, out_len=lens.clone(),
    )  # fmt: skip
    return {**step, **changed}


def test_the_topk_takes_every_row_count_and_context(ops):
    topk = host.TopK(None, 5, torch.device("cpu"))
    # the data the kernel writes back itself is cached, the flags are not
    assert ops.made == [(64, True), (64, False)]
    for rows, width, chunks in ((1, 64, 1), (384, 40000, 3)):
        out = topk(**_topk_step(rows, width))
        assert out.shape == (rows, 2048) and out.dtype == torch.int32
        args = ops.launched[-1][1]
        assert args[2].shape == (rows, chunks, 2048) and args[1].dtype == torch.int32
        assert (*args[10:12], args[13], args[14]) == (*topk.addresses, 512, 5)
    for changed in (dict(topk=1024), dict(out_len=torch.zeros(8)), dict(page_table=torch.zeros(8, 4))):  # fmt: skip
        assert topk(**_topk_step(8, **changed)) is None
    assert topk(**_topk_step(385)) is None and len(ops.launched) == 2


# ---------------------------------------------------------------- front
W_KC = torch.zeros(1, dtype=BF).expand(96, 32, 4, 4, 16, 8)


@pytest.fixture
def front(ops, monkeypatch):
    monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", lambda: False)
    return host.Front(host.TopK(None, 5, torch.device("cpu")))


def _query(front, rows, weight, **changed):
    step = dict(q=torch.zeros(rows, 1536, dtype=BF), weight=weight, w_kc_tiled=W_KC)
    return front.query(**{**step, **changed})


def test_the_topk_after_a_query_fills_its_other_outputs(front, ops):
    weight = torch.zeros(22528, 1536, dtype=BF)
    projected = _query(front, 16, weight)
    assert projected.shape == (16, 22528)
    slots = front.select(**_topk_step(16, 300))
    (_, asked), (name, args) = ops.launched
    assert name == "select" and args[8] is slots and args[13:15] == (512, 5)
    x, tiled, filled, w_kc, absorbed = args[15:]
    assert (x, tiled, filled) == asked and filled is projected and w_kc is W_KC
    assert front.absorbed() is absorbed and absorbed.shape == (16, 96, 512)
    # handed over once; without a query the select is the top-k alone
    assert front.absorbed() is None
    front.select(**_topk_step(16, 300))
    assert ops.launched[-1][0] == "topk" and front.absorbed() is None
    # one tiled copy a weight
    _query(front, 8, weight)
    assert ops.launched[-1][1][1] is tiled and front.nbytes == 2 * weight.numel()


def test_joint_reuses_the_merged_query_and_returns_absorbed_heads_once(ops, monkeypatch):
    def joint(*args):
        ops.launched.append(("joint", args))

    def project(query, weight):
        return query.new_empty((query.shape[0], weight.shape[0]))

    monkeypatch.setattr(dcp8, "joint_ops", lambda: SimpleNamespace(joint_select=joint))
    monkeypatch.setitem(
        sys.modules,
        "sglang.srt.layers.quantization.unquant_hip",
        SimpleNamespace(a16w16_linear=project),
    )
    front = host.Front(host.TopK(None, 5, torch.device("cpu")), joint=True)
    weight = torch.empty(22528, 1536, dtype=BF)
    for rows in (42, 47, 49, 114):
        assert _query(front, rows, weight) is None
    for rows in range(48, 109, 6):
        projected = _query(front, rows, weight)
        assert projected.shape == (rows, 22528)
        slots = front.select(**_topk_step(rows, 300))
        name, args = ops.launched.pop()
        assert name == "joint" and args[8] is slots
        assert args[15] is projected and args[16] is W_KC
        assert front.absorbed() is args[17]
        assert args[17].shape == (rows, 96, 512) and front.absorbed() is None
    assert not front.nbytes and not ops.launched


def test_the_tiles_hold_the_operands_of_the_kernels_mfmas():
    """Lane (r16, k4) of operand o reads columns' row 16 g + r16, K 32 o + 8 k4 + 0 .. 7."""
    w = torch.arange(32 * 1536).view(32, 1536)
    tiles = host.tile_weight(w).view(2, 48, 64, 8)
    for g, o, k4, r16 in ((0, 0, 0, 0), (1, 47, 3, 15), (0, 5, 2, 9)):
        k = 32 * o + 8 * k4
        assert torch.equal(tiles[g, o, 16 * k4 + r16], w[16 * g + r16, k : k + 8])


def test_a_query_nothing_filled_is_never_read(front):
    weight = torch.zeros(22528, 1536, dtype=BF)
    for then in (
        front.absorbed,
        lambda: _query(front, 8, weight),
        lambda: front.select(**_topk_step(16)),
        lambda: front.select(**_topk_step(8, topk=1024)),
    ):
        front._open = None
        assert _query(front, 8, weight) is not None
        with pytest.raises(RuntimeError, match="not written yet"):
            then()


def test_a_query_of_another_layout_is_sglangs(front, ops, monkeypatch):
    weight = torch.zeros(22528, 1536, dtype=BF)
    for rows in set(range(1, 97)) - host.FRONT_ROWS:
        assert _query(front, rows, weight) is None
    assert _query(front, 8, weight, w_kc_tiled=None) is None
    assert _query(front, 8, weight.float()) is None
    assert _query(front, 8, weight, q=torch.zeros(8, 1544, dtype=BF)[:, :1536]) is None
    # a graph would tile the weight at every replay
    monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", lambda: True)
    assert _query(front, 8, weight) is None
    monkeypatch.setattr(ops, "front_fits", lambda: False)
    assert _query(front, 8, weight) is None
    assert not ops.launched and front.absorbed() is None


# ---------------------------------------------------------------- the hook
def _attention():
    return SimpleNamespace(
        indexer=SimpleNamespace(), attn_mqa_for_dcp_decode=SimpleNamespace()
    )


def test_one_object_serves_the_steps_of_a_layer():
    calls = []
    launches = host.DsaLaunches(tail=lambda **kw: calls.append(kw) or "heads")
    layers = [_attention(), _attention()]
    layers[1].indexer = None
    launches.install(layers)
    modules = [
        m for a in layers for m in (a, a.indexer, a.attn_mqa_for_dcp_decode) if m
    ]
    assert all(vars(m)[host.HOOK] is launches for m in modules)
    assert launches.scores(query=torch.zeros(8, 32, 64)) is None
    assert launches.topk(local_lens=torch.zeros(8)) is None
    assert launches.query(q=torch.zeros(8, 1536)) is None
    assert launches.absorbed() is None
    assert launches.attention(q_nope=torch.zeros(8, 96, 512)) is None
    assert (
        launches.tail(partials=torch.zeros(8, 96, 512)) == "heads" and len(calls) == 1
    )


def test_the_front_brings_the_topk(front):
    launches = host.DsaLaunches(front=front)
    weight = torch.zeros(22528, 1536, dtype=BF)
    q = torch.zeros(8, 1536, dtype=BF)
    assert launches.query(q=q, weight=weight, w_kc_tiled=W_KC) is not None
    assert launches.topk(**_topk_step(8)).shape == (8, 2048)
    assert launches.absorbed().shape == (8, 96, 512)


def test_the_attention_is_asked_on_the_module_a_dcp_decode_step_calls():
    """Under DCP the verify step calls ``attn_mqa_for_dcp_decode``; on ``attn_mqa`` the hook would never run."""
    import inspect

    from sglang.srt.models.deepseek_common.attention_forward_methods import (
        forward_mla_rocm,
    )

    attn = _attention()
    launches = host.DsaLaunches(attention=lambda **step: step["sm_scale"])
    launches.install([attn])
    asked = vars(attn.attn_mqa_for_dcp_decode)[host.HOOK]
    assert asked.attention(q_nope=torch.zeros(8, 96, 512), sm_scale=0.5) == 0.5
    assert "self.attn_mqa_for_dcp_decode(" in inspect.getsource(forward_mla_rocm)


def test_the_first_step_of_a_width_says_which_side_runs_it(caplog):
    caplog.set_level("INFO")
    launches = host.DsaLaunches(tail=lambda partials: None if len(partials) > 96 else 1)
    for rows in (8, 8, 97, 97):
        launches.tail(partials=torch.zeros(rows, 1))
    assert [r.getMessage() for r in caplog.records] == [
        "monokernel: one launch runs the DSA tail of 8 rows under DCP",
        "monokernel: SGLang runs the DSA tail of 97 rows under DCP",
    ]


def test_the_refusals(monkeypatch):
    good = dict(dcp_size=8, dcp_comm_backend="a2a")
    monkeypatch.setattr(host.inspect, "getsource", lambda m: f'x.get("{host.HOOK}")')
    monkeypatch.setattr("importlib.import_module", lambda name: name)
    assert host.refusal(["topk"], [object()], **good) is None
    assert "no DSA layer" in host.refusal(["topk"], [], **good)
    assert "DCP size 4" in host.refusal(["topk"], [object()], **{**good, "dcp_size": 4})
    assert "nccl" in host.refusal(
        ["topk"], [object()], **{**good, "dcp_comm_backend": "nccl"}
    )
    assert "scores the index itself" in host.refusal(["scores"], [object()], **good)
    monkeypatch.setattr(
        host.inspect, "getsource", lambda m: f'x.get("{host.HOOK}").scores('
    )
    assert host.refusal(["scores"], [object()], **good) is None
    monkeypatch.setattr(host.inspect, "getsource", lambda m: "")
    assert "takes no plugin launches" in host.refusal(["topk"], [object()], **good)
