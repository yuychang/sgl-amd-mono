# SPDX-License-Identifier: Apache-2.0
"""The split index select's host side (the kernel: ``index_split``): the exchange buffer, the
build and what SGLang's FP4 indexer calls in place of its own scorer and top-k."""

import inspect
import logging
from typing import Optional

import torch
import torch.distributed as dist

from sgl_amd_mono.common.peer import PeerBuffer
from sgl_amd_mono.kimi_k3.gfx950.attention import index_plan as ip
from sgl_amd_mono.kimi_k3.gfx950.attention import index_split

logger = logging.getLogger(__name__)

# ``dsa_indexer_hip._fp4_topk_dcp1`` calls this attribute of the indexer when a forward sets it.
# Not in SGLANG_READS: an SGLang without it is refused at build (``refusal``), not an error.
HOOK = "_mono_topk"
SGLANG_READS = {
    "srt/layers/attention/dsa/dsa_indexer_hip.py": (
        "_fp4_topk",
        "fp4_topk_lanes",
        "max_cols",
    ),
    "srt/layers/attention/dsa/dsa_indexer.py": (
        "n_heads",
        "num_init_tokens",
        "num_local_tokens",
    ),
}


def table_width(layers) -> Optional[int]:
    """Keys of the widest page table the layers' FP4 top-k takes, or None where SGLang's own
    selector does not run (its gate covers the ISA, DCP1, the fused transform and top 2048)."""
    widths = set()
    for layer in layers:
        lanes = layer.self_attn.indexer._fp4_topk
        widths.add(None if lanes is None else lanes.max_cols)
    return widths.pop() if len(widths) == 1 else None


def agreed_refusal(layers, rows: int, group) -> Optional[str]:
    """The first rank's ``refusal``, or None where no rank has one. A rank alone can lack
    SGLang's selector (its JIT build failed there); the others must not wait for it."""
    return agreed(refusal(layers, rows), group)


def agreed(why: Optional[str], group) -> Optional[str]:
    """The first rank's reason, or None where no rank has one."""
    whys = [None] * dist.get_world_size(group)
    dist.all_gather_object(whys, why, group=group)
    return next((why for why in whys if why is not None), None)


def refusal(layers, rows: int) -> Optional[str]:
    """Why this rank cannot serve these DSA layers at this width, or None."""
    from sglang.srt.layers.attention.dsa.dsa_indexer_hip import fp4_topk_lanes

    if f'"{HOOK}"' not in inspect.getsource(inspect.getmodule(fp4_topk_lanes)):
        return "this SGLang's FP4 indexer takes no plugin top-k"
    if not layers:
        return "no DSA layer has the projection front"
    width = table_width(layers)
    if width is None:
        return "SGLang's gfx950 FP4 top-k is off"
    if not ip.supported(rows, ip.leaf_pages(width)):
        return f"{rows} rows over {width} keys is not a built shape"
    for layer in layers:
        indexer = layer.self_attn.indexer
        if (
            indexer.n_heads != ip.HEADS
            or indexer.num_init_tokens
            or indexer.num_local_tokens
        ):
            return "the indexer's heads or its init / local tokens"
    return None


class IndexSplit:
    """One rank's split select at one width. Built once, outside any graph capture: the
    exchange buffer's handshake is collective and the warm-up launch compiles."""

    def __init__(
        self, runner, rows: int, width: int, group, one_store: bool = False
    ) -> None:
        self.runner, self.rows = runner, rows
        self.key = ip.IndexSplitBuild(
            rows=rows,
            pages=ip.leaf_pages(width),
            one_store=one_store,
            fault_site=runner.fault_site,
            fault_after=runner.fault_after,
        )
        self.exchange = PeerBuffer(
            ip.exchange_bytes(self.key), group, runner.rank, ip.RANKS, runner.device
        )
        self._warmup(width)
        logger.info(
            "monokernel: the DSA index select of %d verify rows runs split over %d GPUs "
            "(up to %d keys, %.0f MiB of exchange buffer)",
            rows,
            ip.RANKS,
            width,
            ip.exchange_bytes(self.key) / 2**20,
        )

    def _warmup(self, width: int) -> None:
        """One launch on throwaway inputs, every rank's: all keys on page 0."""
        dev, rows = self.runner.device, self.rows

        def zeros(*shape, dtype=torch.uint8):
            return torch.zeros(shape, dtype=dtype, device=dev)

        self._launch(
            layer=0,
            query=zeros(rows, ip.HEADS, 64),
            scale=zeros(rows, 256),
            weights=zeros(rows, ip.HEADS, dtype=torch.float32),
            payload=zeros(1, index_split.PAGE_BYTES),
            pscale=zeros(1, index_split.PAGE_SCALES),
            table=zeros(-(-width // ip.PAGE), dtype=torch.int32),
            row_ends=torch.full((rows,), 4 * ip.TOPK, dtype=torch.int32, device=dev),
            out=zeros(rows, ip.TOPK, dtype=torch.int32),
        )

    def _launch(self, *, layer: int, **tensors) -> None:
        index_split.index_split_launch(
            self.key,
            exchange=self.exchange.addresses,
            peers=self.runner.peer.addresses,
            rank=self.runner.rank,
            epoch=self.runner.epoch,
            layer=layer,
            **tensors,
        )

    def topk_of(self, layer: int):
        """Layer ``layer``'s top-k for SGLang's indexer: the rows' [rows, 2048] KV slots."""

        def topk(*, query, weights, buffers, request_tables, row_ends, out=None):
            # the step was routed for every rank at once: a shape past the build is an error
            assert query.payload.shape[0] == self.rows and request_tables.shape[0] == 1, (
                tuple(query.payload.shape),
                tuple(request_tables.shape),
            )
            if out is None:
                out = torch.empty(
                    (self.rows, ip.TOPK), dtype=torch.int32, device=weights.device
                )
            payload, pscale = buffers
            self._launch(
                layer=layer,
                query=query.payload,
                scale=query.scale.view(self.rows, 256),
                weights=weights,
                payload=payload,
                pscale=pscale,
                table=request_tables[0],
                row_ends=row_ends,
                out=out,
            )
            return out

        return topk
