# SPDX-License-Identifier: Apache-2.0
"""A DSA layer's attention on row shards, on CPU: every rank's rows together are the attention of every row, whatever
SGLang's kernels compute, and what it stores is what SGLang stores."""

from types import SimpleNamespace

import pytest
import torch
import torch.nn.functional as F

from sgl_amd_mono.kimi_k31.gfx950 import rows
from sgl_amd_mono.kimi_k31.gfx950.rows import dsa, host

BF = torch.bfloat16
TOKENS, CONTEXT, TOPK = 27, 40, 5
SMALL = dict(HEADS=4, Q_LATENT=6, KV_LATENT=8, NOPE=4, ROPE=2, VALUE=4, INDEX_KEY=4, KERNEL_HEADS=2)  # fmt: skip


def _attend(q_nope, q_rope, kv, indices, sm_scale, d_v, topk_length, max_topk_length):
    """SGLang's sparse attention on plain floats: [1, rows, heads, d_v]."""
    assert q_nope.shape[1] == dsa.KERNEL_HEADS and topk_length is None
    assert max_topk_length == TOPK and indices.shape[1:] == (1, TOPK)
    keys = kv[indices.squeeze(1).long()]
    score = torch.einsum("rhk,rjk->rhj", torch.cat([q_nope, q_rope], -1), keys)
    return torch.einsum(
        "rhj,rjk->rhk", (score * sm_scale).softmax(-1), keys[..., :d_v]
    )[None]


class _World:
    """A layer's weights and caches, and SGLang's calls as plain math on them."""

    def __init__(self):
        g = torch.Generator().manual_seed(1)
        r = lambda *shape: torch.randn(*shape, generator=g)  # noqa: E731
        s = SimpleNamespace(**SMALL)
        self.x, self.latent = r(TOKENS, 8), r(s.Q_LATENT + s.KV_LATENT + s.ROPE, 8)
        self.qb = r(s.HEADS * (s.NOPE + s.ROPE), s.Q_LATENT)
        self.kc, self.vc = r(s.HEADS, 4, 8), r(s.HEADS, 8, 4)
        self.wq, self.wk, self.wh = r(4, s.Q_LATENT), r(4, 8), r(1, 8)
        self.gate, self.o = r(16, 8), r(8, 16)
        self.old = r(CONTEXT - TOKENS, s.KV_LATENT + s.ROPE)
        self.stored, self.metadata = {}, SimpleNamespace(max_seq_len_k=CONTEXT)
        self.metadata.shard_q_bounds = None

    def front(self, x):
        q, k, kr = F.linear(x, self.latent).split([6, 8, 2], -1)
        return q * 2, k * 3, kr

    def keys(self, q, x):
        """This row's keys: any function of the row's query, head weights and place."""
        score = (F.linear(q, self.wq) * F.linear(x, self.wh)).sum(1, keepdim=True)
        return (torch.arange(CONTEXT) * (score * 9).round()).cos().topk(TOPK).indices

    def every_row(self):
        """The layer on every row and head at once."""
        q, k, kr = self.front(self.x)
        a = F.linear(q, self.qb).view(TOKENS, 4, 6)
        q_nope = torch.einsum("rhd,hdk->rhk", a[..., :4], self.kc)
        kv = torch.cat([self.old, torch.cat([k, kr], -1)])
        two = lambda t: t.reshape(-1, 2, t.shape[-1])  # noqa: E731
        top = self.keys(q, self.x).repeat_interleave(2, 0)[:, None]
        o = _attend(two(q_nope), two(a[..., 4:]), kv, top, 0.5, 8, None, TOPK)
        core = torch.einsum("rhk,hkv->rhv", o.view(TOKENS, 4, 8), self.vc).flatten(1)
        return F.linear(core * F.linear(self.x, self.gate).sigmoid(), self.o)


@pytest.fixture
def world(monkeypatch):
    from sglang.kernels.ops.attention.dsa import fp4_index_hip, triton_sparse_mla
    from sglang.kernels.ops.elementwise import mla_output_gate
    from sglang.srt.layers.attention.dsa import dsa_indexer_hip
    from sglang.srt.layers.quantization import unquant_hip
    from sglang.srt.mem_cache import memory_pool
    from sglang.srt.model_executor import forward_context
    from sglang.srt.models import kimi_k3
    from sglang.srt.models.deepseek_common.attention_forward_methods import (
        forward_mla_rocm,
    )

    for name, value in SMALL.items():
        monkeypatch.setattr(dsa, name, value)
    monkeypatch.setattr(host, "HIDDEN", 8)
    w = _World()
    put = lambda owner, name, f: monkeypatch.setattr(owner, name, f, raising=False)  # noqa: E731
    put(forward_mla_rocm, "fused_qk_rmsnorm_bf16", lambda q, a, e, k, b, f: (q * 2, k * 3))  # fmt: skip
    put(unquant_hip, "a16w16_linear", F.linear)
    put(kimi_k3, "_k3_bf16_gemm", lambda x, w, out: out.copy_(F.linear(x, w)))
    put(mla_output_gate, "kimi_k3_mla_output_gate", lambda x, g: x * g.sigmoid())
    put(triton_sparse_mla, "triton_sparse_mla_fwd", _attend)
    put(memory_pool, "KVWriteLoc", SimpleNamespace(for_layer=lambda b, layer: b.loc))
    query = fp4_index_hip.Fp4IndexQuery
    put(dsa_indexer_hip, "fp4_prefill_q", lambda i, q, x: (query(q[:, None], q), F.linear(x, w.wh)[:, None]))  # fmt: skip

    def store(layer, loc, k_nope, k_rope):
        assert k_nope.shape == (TOKENS, 1, 8) and k_rope.shape == (TOKENS, 1, 2)
        w.stored["kv"] = (loc, torch.cat([k_nope, k_rope], -1)[:, 0].clone())

    layers = SimpleNamespace(
        layer=lambda i: SimpleNamespace(store_mla=store),
        read=lambda i: SimpleNamespace(key=lambda: "the cache"),
    )
    w.backend = SimpleNamespace(
        kv_layers=layers,
        forward_metadata=w.metadata,
        dcp_gather_kv_cache=lambda c, b, m: torch.cat([w.old, w.stored["kv"][1]]),
        get_indexer_metadata=lambda i, b: SimpleNamespace(attn_metadata=w.metadata),
    )
    put(forward_context, "get_attn_backend", lambda: w.backend)
    return w


def _attention(w, rank):
    size, valid = host.shard(TOKENS, rank)
    first = rank * size

    def gather(every, own):
        q, k, kr = w.front(w.x)
        new = F.pad(torch.cat([k, kr, F.linear(w.x, w.wk)], -1), (0, 0, 0, 5))
        assert torch.allclose(own[:valid], new[first : first + valid])
        every.copy_(new)
        every[first : first + size] = own

    def search(batch, layer, q, weights, metadata, topk_result):
        lo, hi = metadata.attn_metadata.shard_q_bounds[rank : rank + 2]
        assert (lo, hi) == (first, first + valid) and len(q.payload) == TOKENS
        score = (q[lo:hi].payload[:, 0] * weights[lo:hi, 0]).sum(1, keepdim=True)
        found = (torch.arange(CONTEXT) * (score * 9).round()).cos().topk(TOPK).indices
        topk_result.fill_(-7)[lo:hi] = found.int()
        return topk_result

    indexer = SimpleNamespace(
        index_topk=TOPK,
        _get_q_k_bf16=lambda q, x, p, dual, b: (F.linear(q, w.wq), F.linear(x, w.wk), None),  # fmt: skip
        _store_index_k_cache=lambda **k: w.stored.update(index=k["key"].clone()),
        _get_topk_ragged=search,
    )
    norm = SimpleNamespace(weight=None, variance_epsilon=None)
    attn = SimpleNamespace(
        indexer=indexer,
        layer_id=6,
        prepare_qkv_latent=lambda x, b: F.linear(x, w.latent),
        q_a_layernorm=norm,
        kv_a_layernorm=norm,
        q_b_proj_qrep_weight=w.qb,
        w_kc_qrep=w.kc,
        w_vc_qrep=w.vc,
        attn_mqa=SimpleNamespace(layer_id=6, scaling=0.5, v_head_dim=8),
    )
    group = SimpleNamespace(all_gather_into_tensor=gather)
    return dsa.RowsAttention(attn, group, rank, w.gate, w.o), slice(first, first + valid)  # fmt: skip


@pytest.mark.parametrize("rank", (0, 3, 6))
def test_a_ranks_rows_are_those_of_the_whole_layer(world, rank):
    attention, mine = _attention(world, rank)
    out = attention.attend(world.x[mine], TOKENS, SimpleNamespace(loc="there"))
    assert out.shape == (4, 8)  # 27 rows are eight shards of 4; rank 6's last holds 3
    valid = mine.stop - mine.start
    assert torch.allclose(out[:valid], world.every_row()[mine], atol=1e-5)
    _, k, kr = world.front(world.x)
    loc, kv = world.stored["kv"]
    assert loc == "there" and torch.allclose(kv, torch.cat([k, kr], -1))
    assert torch.allclose(world.stored["index"], F.linear(world.x, world.wk))
    assert world.metadata.shard_q_bounds is None


@pytest.mark.parametrize("budget_rows", (100, 2))
def test_sglangs_own_search_stays_within_the_ranks_rows(world, monkeypatch, budget_rows):  # fmt: skip
    """SGLang's ``_get_topk_ragged`` itself, over the scores of a rank's rows, all at once and two at a time."""
    from sglang.kernels.ops.attention.dsa import fp4_index_hip
    from sglang.srt.layers.attention.dsa import dsa_indexer as si
    from sglang.srt.layers.attention.dsa import dsa_indexer_hip as hip

    rank, scored = 3, []
    attention, mine = _attention(world, rank)
    own = si.Indexer.__new__(si.Indexer)
    torch.nn.Module.__init__(own)
    for name, value in dict(
        index_topk=TOPK,
        fp4_index_k=True,
        linear_gate=None,
        sampled_prefill_topk=None,
        dsa_enable_prefill_cp=False,
        logits_with_pp_recv=False,
        _get_mqa_logits_budget_bytes=lambda index: budget_rows * CONTEXT * 4,
        _mask_init_and_local_tokens=lambda logits, lengths, ks: logits,
    ).items():
        object.__setattr__(own, name, value)

    def scores(indexer, q, weights, keys, ks, ke, metadata, ks_cpu):
        scored.extend(ks.tolist())
        found = (q.payload[:, 0] * weights).sum(1, keepdim=True)
        return (torch.arange(CONTEXT) * (found * 9).round()).cos()

    keys = SimpleNamespace(num_keys=CONTEXT)
    put = lambda owner, name, f: monkeypatch.setattr(owner, name, f, raising=False)  # noqa: E731
    put(si, "dsa_indexer_hip", hip)
    put(hip, "fp4_dcp_gather_index_k", lambda *a: keys)
    put(hip, "ragged_mqa_logits", scores)
    put(si, "mqa_logits_should_chunk", lambda num_rows, num_cols, get_budget_bytes, rocm: (budget_rows < 9, get_budget_bytes()))  # fmt: skip
    for flag in ("_is_hip", "_is_gfx95_supported", "_use_aiter_gfx95", "_use_aiter_preshuffle"):  # fmt: skip
        put(si, flag, True)
    pool = SimpleNamespace(index_page_size=64)
    put(si, "get_token_to_kv_pool", lambda: pool)
    tp = SimpleNamespace(rank_in_group=rank)
    put(si, "get_parallel", lambda: SimpleNamespace(attn_tp_group=tp))
    put(fp4_index_hip.Fp4IndexQuery, "device", SimpleNamespace(index=0))
    row = torch.arange(TOKENS)
    world.metadata.topk_indices_offset = row
    metadata = SimpleNamespace(
        attn_metadata=world.metadata,
        dcp_size=1,
        force_unfused_topk=False,
        get_logical_page_table=lambda: torch.zeros(1, 1),
        get_indexer_kvcache_range=lambda: (row, row),
        get_indexer_kvcache_start_cpu=lambda: row,
        get_indexer_seq_len_cpu=lambda: torch.tensor([CONTEXT]),
        get_seqlens_expanded=lambda: row,
        get_token_to_batch_idx=lambda: row,
        topk_transform=lambda logits, k, **kw: logits.topk(k).indices.int(),
    )
    world.backend.get_indexer_metadata = lambda i, b: metadata
    attention.attn.indexer._get_topk_ragged = own._get_topk_ragged
    mode = SimpleNamespace(
        is_extend_without_speculative=lambda: True,
        is_context_parallel_extend=lambda: False,
    )
    batch = SimpleNamespace(
        loc="there",
        forward_mode=mode,
        seq_lens_cpu=torch.tensor([CONTEXT]),
        extend_seq_lens_cpu=[TOKENS],
        attn_cp_metadata=None,
    )
    out = attention.attend(world.x[mine], TOKENS, batch)
    assert torch.allclose(out, world.every_row()[mine], atol=1e-5)
    assert scored == list(range(mine.start, mine.stop))


def test_rows_of_another_count_are_refused(world):
    attention, _ = _attention(world, 0)
    with pytest.raises(AssertionError):
        attention.attend(world.x[:3], TOKENS, SimpleNamespace(loc="there"))


def test_the_gate_is_put_together_by_rows():
    parts = torch.randn(rows.WORLD, 2, 3)
    group = SimpleNamespace(
        all_gather_into_tensor=lambda out, own: out.copy_(parts.view(-1, 3))
    )
    assert torch.equal(dsa.whole_gate(parts[4], group), torch.cat(list(parts)))


def _layer(**changes):
    meta = lambda *shape: torch.empty(*shape, dtype=BF, device="meta")  # noqa: E731
    attn = dict(
        q_b_proj=SimpleNamespace(weight=meta(12 * 192, 1536)),
        w_kc=meta(12, 128, 512),
        w_vc=meta(12, 512, 128),
        g_proj=SimpleNamespace(weight=meta(1536, 7168), bias=None),
        skip_topk=False,
        next_skip_topk=False,
        rotary_emb=None,
        indexer=SimpleNamespace(fp4_index_k=True, skip_rope=True),
    )
    return SimpleNamespace(self_attn=SimpleNamespace(**(attn | changes)))


def test_a_layer_it_is_not_made_for_is_refused(monkeypatch):
    from sglang.srt import runtime_context

    parallel = SimpleNamespace(attn_dcp_size=8, dcp_replicate_q_proj=True)
    monkeypatch.setattr(runtime_context, "get_parallel", lambda: parallel)
    assert dsa.refusal([_layer()]) is None
    assert "w_kc is" in dsa.refusal([_layer(), _layer(w_kc=torch.empty(2, 2))])
    assert "top-k" in dsa.refusal([_layer(next_skip_topk=True)])
    assert "RoPE" in dsa.refusal([_layer(rotary_emb=object())])
    fp8 = SimpleNamespace(fp4_index_k=False, skip_rope=True)
    assert "FP4" in dsa.refusal([_layer(indexer=fp8)])
    parallel.dcp_replicate_q_proj = False
    assert "dcp-replicate-q-proj" in dsa.refusal([_layer()])
    parallel.attn_dcp_size = 1
    assert "DCP 1" in dsa.refusal([_layer()])
