# SPDX-License-Identifier: Apache-2.0
"""A DSA layer's attention on row shards, on CPU: every rank's rows together are the attention of every row, whatever
SGLang's kernels compute, and what it stores is what SGLang stores."""

import ast
import functools
import inspect
import textwrap
from types import SimpleNamespace

import pytest
import torch
import torch.nn.functional as F

from sgl_amd_mono.kimi_k31.gfx950 import rows
from sgl_amd_mono.kimi_k31.gfx950.rows import dsa, host

BF = torch.bfloat16
TOKENS, CONTEXT, TOPK = 27, 40, 5
SMALL = dict(HEADS=4, Q_LATENT=6, KV_LATENT=8, NOPE=4, ROPE=2, VALUE=4, INDEX_KEY=4, KERNEL_HEADS=2)  # fmt: skip


@functools.cache
def attributes(cls) -> frozenset:
    """What an object of ``cls`` has: the names in its classes' bodies and what their methods set on ``self``."""
    names = set(dir(cls))
    for base in cls.__mro__:  # an enum's dir() leaves its methods out
        names |= set(vars(base)) | set(vars(base).get("__annotations__", ()))
        try:
            tree = ast.parse(textwrap.dedent(inspect.getsource(base)))
        except (OSError, TypeError, SyntaxError):
            continue
        for node in ast.walk(tree):
            if (
                isinstance(node, ast.Attribute)
                and isinstance(node.ctx, ast.Store)
                and isinstance(node.value, ast.Name)
                and node.value.id == "self"
            ):
                names.add(node.attr)
    if cls.__name__ == "ParallelContext":  # it hands out the published settings
        from sglang.srt.arg_groups.fields.parallel import Parallel

        names |= attributes(Parallel)
    return frozenset(names)


def stand_in(cls, **values):
    """An object of SGLang's own class with only ``values``, each of which the class must have."""
    unknown = set(values) - attributes(cls)
    assert not unknown, f"{cls.__name__} has no {sorted(unknown)}"
    made = object.__new__(cls)
    for name, value in values.items():
        object.__setattr__(made, name, value)
    return made


def classes() -> SimpleNamespace:
    from sglang.srt.distributed.parallel_state import GroupCoordinator
    from sglang.srt.layers.attention.dsa.dsa_indexer import Indexer
    from sglang.srt.layers.attention.dsa.dsa_indexer_metadata import DSAIndexerMetadata
    from sglang.srt.layers.attention.dsa_backend import (
        DeepseekSparseAttnBackend,
        DSAMetadata,
    )
    from sglang.srt.layers.attention.hybrid_linear_attn_backend import (
        HybridLinearAttnBackend,
    )
    from sglang.srt.layers.radix_attention import RadixAttention
    from sglang.srt.mem_cache.kv.router import KVLayer, KVLayerRouter
    from sglang.srt.mem_cache.memory_pool import HybridLinearKVPool
    from sglang.srt.model_executor.forward_batch_info import ForwardBatch, ForwardMode
    from sglang.srt.models.kimi_k3 import KimiK3DecoderLayer, KimiK3MLAAttention
    from sglang.srt.runtime_context import ParallelContext

    return SimpleNamespace(**locals())


def unknown_attributes(source: str, loops=None, calls=None) -> tuple[list, int]:
    """(what ``source`` reads from SGLang's objects that their classes do not have, how many reads were checked). It
    follows names from the parameters below through plain assignments, attributes and calls. ``loops``, ``calls``: more
    names and functions, for another file."""
    c = classes()
    by_name = dict(
        batch=c.ForwardBatch,
        indexer=c.Indexer,
        attn=c.KimiK3MLAAttention,
        layer=c.KimiK3DecoderLayer,
        group=c.GroupCoordinator,
        self=dsa.RowsAttention,
    ) | (loops or {})
    by_attribute = {
        (dsa.RowsAttention, "attn"): c.KimiK3MLAAttention,
        (dsa.RowsAttention, "group"): c.GroupCoordinator,
        (c.KimiK3DecoderLayer, "self_attn"): c.KimiK3MLAAttention,
        (c.KimiK3MLAAttention, "indexer"): c.Indexer,
        (c.KimiK3MLAAttention, "attn_mqa"): c.RadixAttention,
        (c.ForwardBatch, "forward_mode"): c.ForwardMode,
        (c.DeepseekSparseAttnBackend, "forward_metadata"): c.DSAMetadata,
        (c.DeepseekSparseAttnBackend, "kv_layers"): c.KVLayerRouter,
        (c.HybridLinearAttnBackend, "kv_layers"): c.KVLayerRouter,
        (c.DSAIndexerMetadata, "attn_metadata"): c.DSAMetadata,
    }
    by_call = {
        "dsa_backend": c.DeepseekSparseAttnBackend,
        "get_attn_backend": c.HybridLinearAttnBackend,
        "get_indexer_metadata": c.DSAIndexerMetadata,
        "read": c.KVLayer,
        "get_parallel": c.ParallelContext,
        "get_token_to_kv_pool": c.HybridLinearKVPool,
    } | (calls or {})
    wrong, checked = [], 0

    def kind(node, names):
        if isinstance(node, ast.Name):
            return names.get(node.id)
        if isinstance(node, ast.Attribute):
            return by_attribute.get((kind(node.value, names), node.attr))
        if isinstance(node, ast.Call):
            f = node.func
            name = f.attr if isinstance(f, ast.Attribute) else getattr(f, "id", None)
            of = kind(f.value, names) if isinstance(f, ast.Attribute) else None
            if name == "layer" and of is c.KVLayerRouter:
                return c.KVLayer
            if name == "resolve" and of is c.HybridLinearAttnBackend:
                return c.DeepseekSparseAttnBackend
            return by_call.get(name)
        return None

    def assign(target, value, names):
        if isinstance(target, ast.Tuple) and isinstance(value, ast.Tuple):
            for t, v in zip(target.elts, value.elts):
                assign(t, v, names)
        elif isinstance(target, ast.Name) and kind(value, names):
            names[target.id] = kind(value, names)

    for function in ast.walk(ast.parse(source)):
        if not isinstance(function, (ast.FunctionDef, ast.Lambda)):
            continue
        names = dict(by_name)
        nodes = sorted(
            (n for n in ast.walk(function) if hasattr(n, "lineno")),
            key=lambda n: (n.lineno, n.col_offset),
        )
        for node in nodes:
            if isinstance(node, ast.Assign):
                assign(node.targets[0], node.value, names)
        for node in nodes:
            owner = isinstance(node, ast.Attribute) and kind(node.value, names)
            if owner:
                checked += 1
                if node.attr not in attributes(owner):
                    wrong.append(f"line {node.lineno}: {owner.__name__}.{node.attr}")
    return sorted(set(wrong)), checked


def test_every_attribute_it_reads_is_on_the_real_class():
    wrong, checked = unknown_attributes(inspect.getsource(dsa))
    assert not wrong and checked > 50, (wrong, checked)
    # the fault of the first served run: the model's backend is the hybrid one
    old = "def f(batch):\n    backend = get_attn_backend()\n    return backend.dsa_prefill_impl\n"
    assert unknown_attributes(old)[0] == ["line 3: HybridLinearAttnBackend.dsa_prefill_impl"]  # fmt: skip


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
        self.stored = {}
        self.metadata = stand_in(
            classes().DSAMetadata,
            max_seq_len_k=CONTEXT,
            shard_q_bounds=None,
            dcp_gathered_prefill=False,
        )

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
    put(mla_output_gate, "kimi_k3_mla_output_gate", lambda x, g: x * g.sigmoid())
    put(triton_sparse_mla, "triton_sparse_mla_fwd", _attend)
    put(memory_pool, "KVWriteLoc", SimpleNamespace(for_layer=lambda b, layer: b.out_cache_loc))
    query = fp4_index_hip.Fp4IndexQuery
    put(dsa_indexer_hip, "fp4_prefill_q", lambda i, q, x: (query(q[:, None], q), F.linear(x, w.wh)[:, None]))  # fmt: skip

    def store(layer, loc, k_nope, k_rope):
        assert k_nope.shape == (TOKENS, 1, 8) and k_rope.shape == (TOKENS, 1, 2)
        w.stored["kv"] = (loc, torch.cat([k_nope, k_rope], -1)[:, 0].clone())

    c = classes()
    w.layers = SimpleNamespace(
        layer=lambda i: SimpleNamespace(store_mla=store),
        read=lambda i: SimpleNamespace(key=lambda: "the cache"),
    )
    w.backend = stand_in(
        c.DeepseekSparseAttnBackend,
        token_to_kv_pool=SimpleNamespace(layer_router=w.layers),
        forward_metadata=w.metadata,
        dcp_gather_kv_cache=lambda c, b, m: torch.cat([w.old, w.stored["kv"][1]]),
        get_indexer_metadata=lambda i, b: stand_in(
            c.DSAIndexerMetadata, attn_metadata=w.metadata
        ),
    )
    # what the served model hands out: the DSA backend inside the one that also holds the linear attention's
    hybrid = stand_in(c.HybridLinearAttnBackend, full_attn_backend=w.backend)
    put(forward_context, "get_attn_backend", lambda: hybrid)
    return w


def _batch(**values):
    """An extend batch of SGLang's own class."""
    from sglang.srt.model_executor.forward_batch_info import ForwardBatch, ForwardMode

    return stand_in(ForwardBatch, forward_mode=ForwardMode.EXTEND, **values)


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
        fused_qkv_a_proj_with_mqa=SimpleNamespace(weight=w.latent),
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
    out = attention.attend(world.x[mine], TOKENS, _batch(out_cache_loc="there"))
    assert out.shape == (4, 8)  # 27 rows are eight shards of 4; rank 6's last holds 3
    valid = mine.stop - mine.start
    assert torch.allclose(out[:valid], world.every_row()[mine], atol=1e-5)
    _, k, kr = world.front(world.x)
    loc, kv = world.stored["kv"]
    assert loc == "there" and torch.allclose(kv, torch.cat([k, kr], -1))
    assert torch.allclose(world.stored["index"], F.linear(world.x, world.wk))
    assert world.metadata.shard_q_bounds is None


@pytest.mark.parametrize("rows_a_rank, tuned", ((4, []), (3, ["front", "q_b", "gate"])))
def test_few_rows_take_no_tuned_tile(world, monkeypatch, rows_a_rank, tuned):
    """The first projection and the gate; the whole Q weight's tiles add once at any row count."""
    from sglang.srt.layers.quantization import unquant_hip

    monkeypatch.setattr(dsa, "HIPBLASLT_ROWS", rows_a_rank)
    asked = []
    attention, mine = _attention(world, 3)
    front = attention.attn.prepare_qkv_latent

    def first(x, batch):
        asked.append("front")
        return front(x, batch)

    def tile(x, weight):
        asked.append("gate" if weight is attention.gate else "q_b")
        return F.linear(x, weight)

    attention.attn.prepare_qkv_latent = first
    monkeypatch.setattr(unquant_hip, "a16w16_linear", tile)
    out = attention.attend(world.x[mine], TOKENS, _batch(out_cache_loc="there"))
    assert torch.allclose(out, world.every_row()[mine], atol=1e-5)
    assert asked == (tuned or ["q_b"])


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
    object.__setattr__(world.metadata, "topk_indices_offset", row)
    metadata = stand_in(
        classes().DSAIndexerMetadata,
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
    batch = _batch(
        out_cache_loc="there",
        seq_lens_cpu=torch.tensor([CONTEXT]),
        extend_seq_lens_cpu=[TOKENS],
    )
    out = attention.attend(world.x[mine], TOKENS, batch)
    assert torch.allclose(out, world.every_row()[mine], atol=1e-5)
    assert scored == list(range(mine.start, mine.stop))


def test_rows_of_another_count_are_refused(world):
    attention, _ = _attention(world, 0)
    with pytest.raises(AssertionError):
        attention.attend(world.x[:3], TOKENS, _batch(out_cache_loc="there"))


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
        fused_qkv_a_proj_with_mqa=SimpleNamespace(weight=meta(2112, 7168), bias=None),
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
