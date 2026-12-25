# SPDX-License-Identifier: Apache-2.0
"""The whole attention of a DSA layer on row shards (gfx950, TP8, DCP8).

SGLang's prefill gathers the attention's input onto every rank, and each rank runs its own 12 heads over every row. A
rank then reads the 2,048 keys of all rows, and all eight read the same ones. Here a rank runs all 96 heads over its own
eighth of the rows: every key is read once, and neither the input nor the output crosses the links.

The ranks exchange the new KV and index rows instead (704 bf16 columns a row), because decode context parallelism keeps
token p on rank p mod 8. What is stored, and what is gathered from the caches, are SGLang's own calls and bytes.

New on each rank are the whole output gate and o_proj, 352 MB a layer; the whole Q and V weights are there already
(``--dcp-replicate-q-proj``). Optional paired sparse attention shares KV but preserves the per-16-head arithmetic.
"""

from __future__ import annotations

import functools
import inspect
import logging
import os
from pathlib import Path
from typing import Optional

import torch

from sgl_amd_mono.kimi_k31.gfx950 import rows
from sgl_amd_mono.kimi_k31.gfx950.rows import host

logger = logging.getLogger(__name__)
OPTIONS = frozenset(filter(None, os.environ.get("SGLANG_AMD_MONO_K31_PREFILL_ATTN", "").split(",")))

# Up to these rows AITER's tuned tiles for the first projection and the gate round two partial sums to bf16 before they
# add them. SGLang's own path runs both on every row of the batch, where hipBLASLt adds once.
HIPBLASLT_ROWS = 1024

SGLANG_READS = {
    "srt/models/kimi_k3_amd/moe.py": ("_hip_moe_side_stream",),
    "srt/models/deepseek_common/attention_forward_methods/forward_mla_rocm.py": (
        "fused_qk_rmsnorm_bf16",
    ),
    "srt/models/deepseek_v2.py": (
        "prepare_qkv_latent",
        "q_b_proj",
        "q_b_proj_qrep_weight",
        "w_kc",
        "w_vc",
        "w_kc_qrep",
        "w_vc_qrep",
    ),
    "srt/layers/attention/dsa/dsa_indexer.py": (
        "_get_q_k_bf16",
        "_get_topk_ragged",
        "_indexer_tp_split",
        "_use_aiter_preshuffle",
        "_should_skip_logits_computation",
        "_store_index_k_cache",
        "shard_q_bounds",
    ),
    "srt/layers/attention/dsa/dsa_indexer_hip.py": (
        "fp4_prefill_q",
        "fp4_dcp_gather_index_k",
        "fp4_dcp_gather_index_k(raw_rows)",
        "tp_split_topk_rows",
        "tp_split_gather_topk",
    ),
    "srt/layers/attention/dsa/dsa_topk_backend.py": ("TopkTransformMethod", "is_sgl_kernel",),
    "srt/layers/attention/dsa/dsa_indexer_metadata.py": (
        "get_indexer_kvcache_range", "get_indexer_seq_len_cpu", "get_logical_page_table", "get_page_table_1",
    ),
    "srt/layers/attention/dsa_backend.py": (
        "dcp_gather_kv_cache",
        "dcp_gathered_prefill",
        "dsa_prefill_impl",
        "get_indexer_metadata",
        "shard_q_bounds",
    ),
    "srt/layers/cp/utils.py": ("is_cp_active",),
    "srt/layers/quantization/unquant_hip.py": ("a16w16_linear",),
    "srt/mem_cache/memory_pool.py": ("KVWriteLoc",),
    "srt/model_executor/forward_context.py": ("get_attn_backend",),
    "srt/runtime_context.py": ("get_parallel",),
    "srt/arg_groups/fields/parallel.py": ("dcp_replicate_q_proj",),
    "srt/state_capturer/indexer_topk.py": ("get_global_indexer_capturer",),
    "kernels/ops/attention/dsa/fp4_index_hip.py": ("Fp4IndexQuery",),
    "kernels/ops/attention/dsa/triton_sparse_mla.py": ("triton_sparse_mla_fwd",),
    "kernels/ops/elementwise/mla_output_gate.py": ("kimi_k3_mla_output_gate",),
}

# Where SGLang hands the rows over. Not in SGLANG_READS: an SGLang without it is refused at build.
HOOKED = "sglang.srt.models.kimi_k3"
HEADS, Q_LATENT, KV_LATENT = 96, 1536, 512
NOPE, ROPE, VALUE, INDEX_KEY = 128, 64, 128, 128
# The heads SGLang's gfx950 sparse attention takes at once: a row of 96 is six rows of 16.
KERNEL_HEADS = 16


@functools.cache
def pair_ops():
    from sgl_amd_mono.common.hip_ext import load

    path = Path(__file__).with_name("pair.hip")
    return load("sgl_amd_mono_k31_pair", {path.name: path.read_text()}, rows.ARCH)


def paired_sparse(q_nope, q_rope, kv, top, scale):
    output = torch.empty_like(q_nope)
    pair_ops().pair(q_nope, q_rope, kv, top, output, scale)
    return output


def refusal(layers) -> Optional[str]:
    """Why these DSA layers cannot run on row shards, or None; the same on every rank. ``host.refusal`` comes first."""
    from importlib import import_module

    from sglang.srt.runtime_context import get_parallel

    if "attend_on_rows" not in inspect.getsource(import_module(HOOKED)):
        return "this SGLang hands no attention input on row shards"
    p = get_parallel()
    if p.attn_dcp_size != rows.WORLD:
        return f"DCP {p.attn_dcp_size}, it is laid out for {rows.WORLD}"
    if not p.dcp_replicate_q_proj:
        return "no whole Q and V weights: start the server with --dcp-replicate-q-proj"
    heads = HEADS // rows.WORLD
    for layer in layers:
        attn = layer.self_attn
        # SGLang puts the whole Q and V weights together later, from these
        want = (
            ("q_b_proj", attn.q_b_proj.weight, (heads * (NOPE + ROPE), Q_LATENT)),
            ("w_kc", attn.w_kc, (heads, NOPE, KV_LATENT)),
            ("w_vc", attn.w_vc, (heads, KV_LATENT, VALUE)),
            ("g_proj", attn.g_proj.weight, (host.COLUMNS, host.HIDDEN)),
            (
                "fused_qkv_a_proj_with_mqa",
                attn.fused_qkv_a_proj_with_mqa.weight,
                (Q_LATENT + KV_LATENT + ROPE, host.HIDDEN),
            ),
        )
        for name, weight, shape in want:
            if weight.dtype != torch.bfloat16 or tuple(weight.shape) != shape:
                return f"{name} is {weight.dtype} {tuple(weight.shape)}, not bf16 {shape}"
        if attn.g_proj.bias is not None:
            return "an output gate with a bias"
        if attn.fused_qkv_a_proj_with_mqa.bias is not None:
            return "a first projection with a bias"
        if attn.skip_topk or attn.next_skip_topk:
            return "layers that share one top-k"
        if attn.indexer is None or not attn.indexer.fp4_index_k:
            return "a layer without an FP4 index"
        if attn.rotary_emb is not None or not attn.indexer.skip_rope:
            return "a layer that applies RoPE"
    return None


def dsa_backend(batch):
    """SGLang's DSA attention backend for this batch. The model's own backend also holds the linear attention's, and
    lacks what only this one has."""
    from sglang.srt.model_executor.forward_context import get_attn_backend

    return get_attn_backend().resolve(batch.forward_mode)


def takes_batch(batch, indexer) -> bool:
    """Whether a batch of a taken size runs here: a prefill without speculative rows that searches its index and
    attends with SGLang's Triton kernel over the caches of every rank. The same on every rank."""
    from sglang.srt.layers.cp.utils import is_cp_active
    from sglang.srt.state_capturer.indexer_topk import get_global_indexer_capturer

    if not batch.forward_mode.is_extend_without_speculative():
        return False
    backend = dsa_backend(batch)
    return (
        batch.seq_lens.numel() > 0
        and backend.dsa_prefill_impl == "triton"
        and backend.dsa_shards_index_k
        and backend.use_fused_topk
        and not backend.use_mha
        and not backend.forward_metadata.dcp_gathered_prefill
        and backend.hisparse_coordinator is None
        and not is_cp_active(batch)
        and not indexer._should_skip_logits_computation(batch)
        and get_global_indexer_capturer() is None
    )


def spread(own: torch.Tensor, first: int, tokens: int) -> torch.Tensor:
    """``own`` rows in their place among all ``tokens`` rows; the others are not written and must not be read."""
    every = own.new_empty((tokens, *own.shape[1:]))
    every[first : first + own.shape[0]] = own
    return every


def sixteen_heads(t: torch.Tensor) -> torch.Tensor:
    """[rows, 96, width] as [6 rows, 16, width]."""
    return t.reshape(-1, KERNEL_HEADS, t.shape[-1])


class RowsAttention:
    """One DSA layer's attention on row shards, which SGLang asks for each prefill batch."""

    def __init__(self, attn, group, rank: int, gate, o_proj, search_stream=None) -> None:
        self.attn, self.group, self.rank = attn, group, rank
        self.gate, self.o_proj_weight = gate, o_proj
        self.search_stream = search_stream

    takes = staticmethod(host.RowsOProj.takes)

    def takes_batch(self, batch) -> bool:
        return takes_batch(batch, self.attn.indexer)

    def attend(self, x: torch.Tensor, tokens: int, batch) -> torch.Tensor:
        """This rank's [rows of a shard, 7168] of the complete output, from its rows ``x`` of the normed input. What
        is past the last token is not written."""
        from sglang.kernels.ops.elementwise.mla_output_gate import (
            kimi_k3_mla_output_gate,
        )
        from sglang.srt.layers.quantization.unquant_hip import a16w16_linear

        attn = self.attn
        size, valid = host.shard(tokens, self.rank)
        assert x.shape[0] == valid, (x.shape[0], valid)
        assert attn.w_vc_qrep is not None, "SGLang made no whole Q and V weights"
        q, k_nope, k_rope = self._latents(x, batch)
        query, key, _ = attn.indexer._get_q_k_bf16(q, x, None, False, batch)
        filtered = "filter" in OPTIONS and self._filter_usable(
            dsa_backend(batch).get_indexer_metadata(attn.layer_id, batch)
        )
        if not filtered:
            heads = a16w16_linear(q, attn.q_b_proj_qrep_weight).view(-1, HEADS, NOPE + ROPE)
        new = self._every_row(torch.cat([k_nope, k_rope, key], dim=-1), size, tokens)
        k_nope, k_rope, key = new.split([KV_LATENT, ROPE, INDEX_KEY], dim=-1)
        attn.indexer._store_index_k_cache(
            forward_batch=batch, layer_id=attn.layer_id, key=key
        )
        if filtered:
            from sgl_amd_mono.kimi_k31.gfx950.rows.filtered import prefill_filter_topk_fp4

            search = self._filter_inputs(query, x, tokens, batch)
            top = x.new_empty((valid, attn.indexer.index_topk), dtype=torch.int32)
            side = self.search_stream if "overlap" in OPTIONS else None
            if side is not None:
                side.wait_stream(torch.cuda.current_stream())
            with torch.cuda.stream(side):
                prefill_filter_topk_fp4(**search, out=top)
            kv = self._cache(k_nope, k_rope, batch)
            heads = a16w16_linear(q, attn.q_b_proj_qrep_weight).view(-1, HEADS, NOPE + ROPE)
        else:
            top = self._search(query, x, tokens, batch)
        q_nope = q.new_empty(valid, HEADS, KV_LATENT)
        torch.bmm(
            heads[..., :NOPE].transpose(0, 1),
            attn.w_kc_qrep,
            out=q_nope.transpose(0, 1),
        )
        if not filtered:
            kv = self._cache(k_nope, k_rope, batch)
        elif side is not None:
            torch.cuda.current_stream().wait_stream(side)
        latent = self._sparse(q_nope, heads[..., NOPE:], kv, top, batch)
        core = q.new_empty(valid, HEADS, VALUE)
        torch.bmm(latent.transpose(0, 1), attn.w_vc_qrep, out=core.transpose(0, 1))
        gemm = torch.nn.functional.linear if valid <= HIPBLASLT_ROWS else a16w16_linear
        core = kimi_k3_mla_output_gate(core.flatten(1, 2), gemm(x, self.gate))
        out = x.new_empty((size, host.HIDDEN))
        host.whole_product(core, self.o_proj_weight, out[:valid])
        return out

    def _latents(self, x: torch.Tensor, batch):
        """The normed Q latent, the normed KV latent and its RoPE part."""
        from sglang.srt.models.deepseek_common.attention_forward_methods.forward_mla_rocm import (
            fused_qk_rmsnorm_bf16,
        )

        attn = self.attn
        if x.shape[0] <= HIPBLASLT_ROWS:
            weight = attn.fused_qkv_a_proj_with_mqa.weight
            latent = torch.nn.functional.linear(x, weight)
        else:
            latent = attn.prepare_qkv_latent(x, batch)
        q, kv = latent.split([Q_LATENT, KV_LATENT + ROPE], dim=-1)
        q_norm, kv_norm = attn.q_a_layernorm, attn.kv_a_layernorm
        q, k_nope = fused_qk_rmsnorm_bf16(
            q,
            q_norm.weight,
            q_norm.variance_epsilon,
            kv[..., :KV_LATENT],
            kv_norm.weight,
            kv_norm.variance_epsilon,
        )
        return q, k_nope, kv[..., KV_LATENT:]

    def _every_row(self, own: torch.Tensor, size: int, tokens: int) -> torch.Tensor:
        """Every rank's rows, in token order."""
        if own.shape[0] < size:
            own = torch.nn.functional.pad(own, (0, 0, 0, size - own.shape[0]))
        every = own.new_empty((rows.WORLD * size, own.shape[1]))
        self.group.all_gather_into_tensor(every, own.contiguous())
        return every[:tokens]

    def _filter_usable(self, meta) -> bool:
        from sglang.srt.layers.attention.dsa.dsa_topk_backend import TopkTransformMethod

        indexer = self.attn.indexer
        return (
            meta.topk_backend.is_sgl_kernel()
            and not meta.force_unfused_topk
            and meta.topk_transform_method == TopkTransformMethod.RAGGED
            and meta.attn_metadata.topk_indices_offset is not None
            and indexer.index_topk == 2048
            and indexer.n_heads == 32
            and indexer.head_dim == 128
            and indexer.num_init_tokens == indexer.num_local_tokens == 0
            and indexer.linear_gate is None
            and indexer.sampled_prefill_topk is None
            and 32768 <= int(meta.get_indexer_seq_len_cpu().sum()) < 1 << 24
        )

    def filter_short(self, batch, meta, table, packed, weights, output) -> bool:
        """The eager indexer inside a prefill graph still hands all rows to head-sharded attention."""
        if "short" not in OPTIONS or not 1024 <= packed.shape[0] <= host.GRAPH_TOKENS:
            return False
        if (
            torch.cuda.is_current_stream_capturing()
            or batch.attn_cp_metadata is not None
            or meta.attn_metadata.shard_q_bounds is not None
            or meta.dcp_size != 1
            or not self._filter_usable(meta)
        ):
            return False
        from sglang.srt.layers.attention.dsa.dsa_indexer_hip import (
            tp_split_gather_topk,
            tp_split_topk_rows,
        )

        from sgl_amd_mono.kimi_k31.gfx950.rows.filtered import prefill_filter_topk_fp4

        count = meta.get_indexer_kvcache_range()[0].shape[0]
        split = self.attn.indexer._indexer_tp_split(batch, count)
        if split is None or not split.gather:
            return False
        mine = slice(split.row_lo, split.row_hi)
        valid = split.row_hi - split.row_lo
        staging, local = tp_split_topk_rows(split, valid, self.attn.indexer.index_topk, output.device)
        args = self._filter_args(meta, table, packed[mine], weights[mine], mine)
        if valid:
            prefill_filter_topk_fp4(**args, out=local)
        tp_split_gather_topk(split, staging, output[:count])
        return True

    def _filter_inputs(self, query, x, tokens, batch):
        """All inputs stay live on the caller's stream through the join, including gathered keys."""
        from sglang.srt.layers.attention.dsa.dsa_indexer import _use_aiter_preshuffle
        from sglang.srt.layers.attention.dsa.dsa_indexer_hip import fp4_prefill_q

        indexer, layer_id = self.attn.indexer, self.attn.layer_id
        meta = dsa_backend(batch).get_indexer_metadata(layer_id, batch)
        size, valid = host.shard(tokens, self.rank)
        first = size * self.rank
        mine = slice(first, first + valid)
        packed, weights = fp4_prefill_q(indexer, query, x)
        table = meta.get_logical_page_table() if _use_aiter_preshuffle else meta.get_page_table_1()
        return self._filter_args(meta, table, packed, weights.squeeze(-1), mine)

    def _filter_args(self, meta, table, packed, weights, mine):
        from sglang.srt.layers.attention.dsa.dsa_indexer_hip import fp4_dcp_gather_index_k

        indexer, layer_id = self.attn.indexer, self.attn.layer_id
        starts, ends = meta.get_indexer_kvcache_range()
        keys = fp4_dcp_gather_index_k(
            layer_id, meta, table, meta.get_indexer_seq_len_cpu(), raw_rows=True
        )
        return dict(
            query=packed,
            weights=weights,
            weight_scale=indexer.softmax_scale,
            kv_rows=keys,
            ks=starts[mine],
            ke=ends[mine],
            topk=indexer.index_topk,
            offsets=meta.attn_metadata.topk_indices_offset[mine],
        )

    def _search(self, query, x: torch.Tensor, tokens: int, batch) -> torch.Tensor:
        """This rank's rows' keys. SGLang's search takes every row and leaves alone those outside ``shard_q_bounds``."""
        from sglang.kernels.ops.attention.dsa.fp4_index_hip import Fp4IndexQuery
        from sglang.srt.layers.attention.dsa.dsa_indexer_hip import fp4_prefill_q

        indexer, layer_id = self.attn.indexer, self.attn.layer_id
        size, valid = host.shard(tokens, self.rank)
        first = self.rank * size
        q, weights = fp4_prefill_q(indexer, query, x)
        metadata = dsa_backend(batch).get_indexer_metadata(layer_id, batch)
        shared = metadata.attn_metadata
        bounds = [min(r * size, tokens) for r in range(rows.WORLD + 1)]
        # The batch's own object, not a copy: it carries the plans every layer reuses. It is frozen.
        object.__setattr__(shared, "shard_q_bounds", bounds)
        try:
            top = indexer._get_topk_ragged(
                batch,
                layer_id,
                Fp4IndexQuery(
                    spread(q.payload, first, tokens), spread(q.scale, first, tokens)
                ),
                spread(weights, first, tokens),
                metadata,
                topk_result=torch.empty(
                    (tokens, indexer.index_topk), dtype=torch.int32, device=x.device
                ),
            )
        finally:
            object.__setattr__(shared, "shard_q_bounds", None)
        return top[first : first + valid]

    def _cache(self, k_nope, k_rope, batch) -> torch.Tensor:
        """Stores this rank's share of the new rows; returns the batch's KV rows of every rank."""
        from sglang.srt.mem_cache.memory_pool import KVWriteLoc

        backend, layer = dsa_backend(batch), self.attn.attn_mqa
        backend.kv_layers.layer(layer.layer_id).store_mla(
            layer,
            KVWriteLoc.for_layer(batch, layer),
            k_nope.unsqueeze(1),
            k_rope.unsqueeze(1),
        )
        cache = backend.kv_layers.read(layer.layer_id).key()
        return backend.dcp_gather_kv_cache(cache, batch, backend.forward_metadata)

    def _sparse(self, q_nope, q_rope, kv, top, batch) -> torch.Tensor:
        """[rows, 96, 512]: 16 heads per softmax group, optionally two groups per CTA."""
        from sglang.kernels.ops.attention.dsa.triton_sparse_mla import (
            triton_sparse_mla_fwd,
        )

        n, groups, layer = q_nope.shape[0], HEADS // KERNEL_HEADS, self.attn.attn_mqa
        longest = dsa_backend(batch).forward_metadata.max_seq_len_k
        if (
            "pair" in OPTIONS
            and top.shape == (n, 2048)
            and top.dtype == torch.int32
            and top.is_contiguous()
            and longest >= 2048
            and kv.numel() < 1 << 31
            and kv.element_size() == 1
            and kv.is_contiguous()
            and kv.shape[-1] == 656
            and q_rope.stride() == (HEADS * (NOPE + ROPE), NOPE + ROPE, 1)
        ):
            return paired_sparse(q_nope, q_rope, kv, top, layer.scaling)
        out = triton_sparse_mla_fwd(
            q_nope=sixteen_heads(q_nope),
            q_rope=sixteen_heads(q_rope),
            kv=kv,
            indices=top[:, None].expand(n, groups, -1).reshape(n * groups, 1, -1),
            sm_scale=layer.scaling,
            d_v=layer.v_head_dim,
            topk_length=None,
            max_topk_length=min(longest, top.shape[-1]),
        )
        return out.squeeze(0).view(n, HEADS, KV_LATENT)


def whole_gate(weight: torch.Tensor, group) -> torch.Tensor:
    """[12288, 7168] of every rank's [1536, 7168] rows. ``group``: SGLang's TP group."""
    every = weight.new_empty((rows.WORLD * weight.shape[0], weight.shape[1]))
    group.all_gather_into_tensor(every, weight.contiguous())
    return every


def install(layers, group, device: torch.device) -> None:
    """Every layer's attention on row shards. Collective over SGLang's TP group, before the KV cache takes memory."""
    if OPTIONS - {"filter", "overlap", "short", "pair"} or ("overlap" in OPTIONS and "filter" not in OPTIONS):
        raise ValueError(f"unsupported K31 prefill attention options: {sorted(OPTIONS)}")
    if "pair" in OPTIONS:
        pair_ops()
    if OPTIONS & {"filter", "short"}:
        from sgl_amd_mono.kimi_k31.gfx950.rows import filtered

        filtered.build()
    side = None
    if "overlap" in OPTIONS:
        from sglang.srt.models.kimi_k3_amd.moe import _hip_moe_side_stream

        side = _hip_moe_side_stream(device)
    before = torch.cuda.memory_allocated(device)
    for layer in layers:
        attn = layer.self_attn
        layer.__dict__[host.HOOK] = RowsAttention(
            attn,
            group,
            group.rank_in_group,
            whole_gate(attn.g_proj.weight.data, group),
            host.whole_weight(attn.o_proj.weight.data, group),
            side,
        )
        if "short" in OPTIONS:
            attn.indexer.__dict__["_mono_fp4_prefill"] = layer.__dict__[host.HOOK].filter_short
    torch.cuda.empty_cache()
    logger.info(
        "monokernel: the attention of a prefill batch of %d to %d tokens runs on row shards: %d DSA layers, whole "
        "gates and o_proj, %.2f GiB more device memory",
        host.GRAPH_TOKENS + 1,
        host.MAX_TOKENS,
        len(layers),
        (torch.cuda.memory_allocated(device) - before) / 2**30,
    )
