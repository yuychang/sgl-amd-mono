# SPDX-License-Identifier: Apache-2.0
"""Host side of o_proj on row shards (gfx950, TP8).

SGLang leaves a prefill batch past 4,096 tokens on row shards after the attention: every rank computes o_proj's partial
sum of all rows, 7,168 columns wide, and a reduce-scatter leaves each rank its own rows. Here the ranks exchange the
heads' outputs instead, 1,536 columns each, and a rank computes the complete o_proj of its own rows only. The work is
the same and a link carries 1/4.7 of the bytes.

The sum over the heads is one GEMM's, rounded to bf16 once, where today eight rounded partials are added. Every rank
holds the whole weight of every layer, so the KV cache loses that memory.
"""

from __future__ import annotations

import inspect
import logging
from typing import Optional

import torch

from sgl_amd_mono.common.peer import PeerBuffer
from sgl_amd_mono.kimi_k31.gfx950 import rows

logger = logging.getLogger(__name__)

# The attribute SGLang looks up on a decoder layer. Not in SGLANG_READS: an SGLang without it is refused at build.
HOOK = "_mono_rows"
HOOKED = "sglang.srt.models.kimi_k3_amd.moe"
SGLANG_READS = {
    "srt/models/kimi_k3.py": ("forward_pre_o_proj",),
    "srt/distributed/parallel_state.py": ("all_to_all_single",),
    "srt/models/kimi_k3_amd/moe.py": ("ffn_row_shards_hip", "_row_shards"),
}

# exchange.hip's kColumns and kMaxTokens
COLUMNS, MAX_TOKENS = 1536, 16384
HIDDEN = 7168
# the largest batch of SGLang's prefill graphs; a captured launch would replay one epoch
GRAPH_TOKENS = 4096
COPY_BLOCKS = READ_BLOCKS = 128


def choose(layers, count: int) -> list:
    """Up to ``count`` of the layers that leave their attention output on row shards and are not already on them
    (``dsa.py``), the DSA layers first: their reduce-scatter takes longer (504 us beside a KDA layer's 476 at 12,288
    tokens)."""
    from sgl_amd_mono.kimi_k3.gfx950 import k1

    mine = [
        x
        for x in layers
        if x.__dict__.get("_row_shards") is not None and HOOK not in x.__dict__
    ]
    return sorted(mine, key=k1._is_kda_layer)[:count]


def refusal(layers, *, tp_size: int, attn_tp_size: int) -> Optional[str]:
    """Why these decoder layers cannot run o_proj on row shards, or None; the same on every rank."""
    from importlib import import_module

    if f'"{HOOK}"' not in inspect.getsource(import_module(HOOKED)):
        return f"{HOOKED} takes no completed rows"
    if (tp_size, attn_tp_size) != (rows.WORLD, rows.WORLD):
        return f"TP {tp_size} and attention TP {attn_tp_size}, it is laid out for {rows.WORLD}"
    if not layers:
        return "no layer leaves its attention output on row shards"
    for layer in layers:
        o_proj = layer.self_attn.o_proj
        weight = getattr(o_proj, "weight", None)
        if (
            weight is None
            or weight.dtype != torch.bfloat16
            or tuple(weight.shape) != (HIDDEN, COLUMNS)
            or o_proj.bias is not None
        ):
            return f"an o_proj that is not a bf16 [{HIDDEN}, {COLUMNS}] weight alone"
    return None


def shard(tokens: int, rank: int) -> tuple[int, int]:
    """(rows of a shard, those of ``rank`` that are tokens), as SGLang's ``row_shard``."""
    size = -(-tokens // rows.WORLD)
    return size, max(0, min(size, tokens - rank * size))


class Exchange:
    """The launch and the memory the ranks read from each other. Building it is collective."""

    def __init__(
        self, group, rank: int, device: torch.device, deadline_s: float
    ) -> None:
        self.rank, self.deadline_s = rank, deadline_s
        self.memory = PeerBuffer(
            rows.ops().peer_bytes(), group, rank, rows.WORLD, device
        )
        self.peers = self.memory.addresses.cpu()
        # every rank runs the same batches in the same order
        self.epoch = 0

    def __call__(self, core: torch.Tensor) -> torch.Tensor:
        """[tokens, 1536] of this rank's heads -> [this rank's rows, 12288] of every rank's."""
        tokens = core.shape[0]
        out = core.new_empty((shard(tokens, self.rank)[1], rows.WORLD * COLUMNS))
        self.epoch += 1
        rows.ops().exchange(
            core.contiguous(),
            out,
            self.peers,
            self.epoch,
            self.rank,
            COPY_BLOCKS,
            READ_BLOCKS,
            self.deadline_s,
        )
        return out


class RowsOProj:
    """One layer's o_proj on row shards, which SGLang asks for each prefill batch."""

    def __init__(self, exchange: Exchange, weight: torch.Tensor) -> None:
        self.exchange, self.weight = exchange, weight

    def graph_o_proj(self, core: torch.Tensor, group) -> torch.Tensor:
        tokens = core.shape[0]
        assert group.world_size == rows.WORLD and tokens % rows.WORLD == 0
        assert core.shape == (tokens, COLUMNS) and core.dtype == torch.bfloat16
        local_rows = tokens // rows.WORLD
        source = core.contiguous().view(-1)
        received = torch.empty_like(source)
        group.all_to_all_single(received, source)
        heads = received.view(rows.WORLD, local_rows, COLUMNS).transpose(0, 1)
        output = core.new_empty(local_rows, HIDDEN)
        whole_product(heads.reshape(local_rows, -1), self.weight, output)
        return output

    @staticmethod
    def takes(tokens: int) -> bool:
        """The same on every rank: a rank that took the other route would leave its peers waiting."""
        return GRAPH_TOKENS < tokens <= MAX_TOKENS

    def o_proj(self, core: torch.Tensor) -> torch.Tensor:
        """This rank's [rows of a shard, 7168] of the complete output; what is past the last token is not written."""
        size, valid = shard(core.shape[0], self.exchange.rank)
        out = core.new_empty((size, HIDDEN))
        heads = self.exchange(core)
        if valid > 0:
            whole_product(heads, self.weight, out[:valid])
        return out


def whole_product(heads: torch.Tensor, weight: torch.Tensor, out: torch.Tensor) -> None:
    """``heads @ weight.T`` into ``out`` through hipBLASLt: every element one sum, rounded to bf16 once. AITER's tuned
    tiles round two or four partial sums first at up to 1,024 rows, which is further from the exact sum than the eight
    partials of SGLang's own path, and with more rows they are slower (13 to 45 us)."""
    torch.mm(heads, weight.t(), out=out)


def whole_weight(weight: torch.Tensor, group) -> torch.Tensor:
    """[7168, 12288] of every rank's [7168, 1536] columns. ``group``: SGLang's TP group."""
    parts = weight.new_empty((rows.WORLD * HIDDEN, COLUMNS))
    group.all_gather_into_tensor(parts, weight.contiguous())
    return parts.view(rows.WORLD, HIDDEN, COLUMNS).transpose(0, 1).reshape(HIDDEN, -1)


def install(layers, group, device: torch.device, deadline_s: float) -> None:
    """Every layer's o_proj on row shards. Collective over SGLang's TP group, before the KV cache takes its memory."""
    exchange = Exchange(group.cpu_group, group.rank_in_group, device, deadline_s)
    before = torch.cuda.memory_allocated(device)
    for layer in layers:
        weight = whole_weight(layer.self_attn.o_proj.weight.data, group)
        layer.__dict__[HOOK] = RowsOProj(exchange, weight)
    torch.cuda.empty_cache()
    logger.info(
        "monokernel: o_proj of a prefill batch of %d to %d tokens runs on row shards: %d layers' whole weights, "
        "%.2f GiB more device memory, and %.1f MiB the other ranks read",
        GRAPH_TOKENS + 1,
        MAX_TOKENS,
        len(layers),
        (torch.cuda.memory_allocated(device) - before) / 2**30,
        exchange.memory.bytes.numel() / 2**20,
    )
