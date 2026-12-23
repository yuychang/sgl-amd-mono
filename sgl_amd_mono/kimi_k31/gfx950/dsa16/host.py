# SPDX-License-Identifier: Apache-2.0
"""Two-request DCP1 index select. The caller keeps SGLang's whole attention path."""

import logging

import torch

from sgl_amd_mono.common.peer import PeerBuffer
from sgl_amd_mono.common.plan import BLOCKS
from sgl_amd_mono.common.precompile import compile_only
from sgl_amd_mono.kimi_k3.gfx950 import layer as k2
from sgl_amd_mono.kimi_k3.gfx950.attention import (
    dsa_core_host,
    index_plan as ip,
    index_split_host,
)
from sgl_amd_mono.kimi_k31.gfx950.dsa16 import index_plan, selector

logger = logging.getLogger(__name__)
ROWS = 16


def build(wide):
    """Decide once across TP ranks. Keep the validated FP4/DCP1 setup only."""
    layers = [p.layer for p in wide.dsa_layers.values() if p.pre_w is not None]
    why = dsa_core_host.refusal(layers)
    if why is None:
        # SGLang's fp4_topk_lanes allocates four spare pages beyond the actual
        # page table. The hook checks the unmodified table again at capture.
        width = index_split_host.table_width(layers) - 4 * ip.PAGE
        key = index_plan.pair_plan(ROWS, width)
        if key is None:
            why = f"configured table width {width} outside 1..{index_plan.PAIR_WIDTH}"
    why = index_split_host.agreed(why, wide.group)
    if why is not None:
        logger.info("monokernel: keeping SGLang's two-request index select: %s", why)
        return None
    return Index16(wide, key)


class Index16:
    """One rank's private exchange and CTA counters, independent of B1 and wide KDA."""

    def __init__(self, wide, key):
        group, rank, dev = wide.group, wide.rank, wide.device
        self.rank, self.epoch, self.key = rank, wide.epoch, key
        self.peer = PeerBuffer(k2.peer_alloc_bytes(), group, rank, ip.RANKS, dev)
        k2.init_peer(self.peer.bytes)
        self.exchange = PeerBuffer(ip.exchange_bytes(key), group, rank, ip.RANKS, dev)
        self.counts = torch.zeros(BLOCKS, dtype=torch.int32, device=dev)
        compile_only(selector.build(key))

    def launch(self, **operands):
        selector.index_launch(
            self.key,
            exchange=self.exchange.addresses,
            peers=self.peer.addresses,
            rank=self.rank,
            epoch=self.epoch,
            counts=self.counts,
            **operands,
        )

    def topk(self, *, query, weights, buffers, request_tables, row_ends, out=None):
        """None delegates the entire select to SGLang. Never truncate live lengths."""
        if (
            query.payload.shape[0] != ROWS
            or request_tables.ndim != 2
            or request_tables.shape[0] != 2
            or request_tables.stride(1) != 1
            or not 0 < request_tables.shape[1] * ip.PAGE <= index_plan.PAIR_WIDTH
        ):
            return None
        if out is None:
            out = torch.empty((ROWS, ip.TOPK), dtype=torch.int32, device=weights.device)
        self.launch(
            query=query.payload,
            scale=query.scale.view(ROWS, 256),
            weights=weights,
            payload=buffers[0],
            pscale=buffers[1],
            table=request_tables,
            row_ends=row_ends,
            slots=out,
        )
        return out
