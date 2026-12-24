# SPDX-License-Identifier: Apache-2.0
"""The joined DSA launch's host side (the kernel: ``dsa_core``): the index select and the attention
of a layer as one launch, behind the two hooks SGLang has for them (``index_split_host``,
``sparse_core_host``).

The launch runs at the second hook, not the first. It attends to this step's own KV rows, and
SGLang's DSA backend has stored them for certain only once it calls the attention. The first hook
keeps its operands and hands back the slot list the launch will fill, so nothing may read that
list in between (``refusal``), and a select whose attention never came is an error (``settled``).
"""

import logging
from typing import Optional

import torch

from sgl_amd_mono.common.peer import PeerBuffer
from sgl_amd_mono.kimi_k3.gfx950.attention import dsa_core as dc
from sgl_amd_mono.kimi_k3.gfx950.attention import index_plan as ip
from sgl_amd_mono.kimi_k3.gfx950.attention import (
    index_split_host,
    sparse_core_host,
)
from sgl_amd_mono.kimi_k3.gfx950.attention import sparse_core as sc
from sgl_amd_mono.kimi_k3.gfx950.attention.index_split import PAGE_BYTES, PAGE_SCALES

logger = logging.getLogger(__name__)

SGLANG_READS = {
    "srt/environ.py": ("envs", "SGLANG_DSA_TOPK_BROADCAST"),
    "srt/models/deepseek_v2.py": ("attn_mqa", "kv_cache_dtype", "w_vc"),
    "srt/layers/radix_attention.py": ("scaling",),
    "srt/state_capturer/indexer_topk.py": ("get_global_indexer_capturer",),
}


def refusal(layers) -> Optional[str]:
    """Why this rank cannot run the joined launch for these layers, or None."""
    from sglang.srt.environ import envs
    from sglang.srt.state_capturer.indexer_topk import get_global_indexer_capturer

    why = index_split_host.refusal(layers, sc.ROWS) or sparse_core_host.refusal(layers)
    if why is not None:
        return why
    if layers[0].self_attn.kv_cache_dtype != "fp8_e4m3":
        return "the KV cache is not FP8"
    if envs.SGLANG_DSA_TOPK_BROADCAST.get():
        return "SGLANG_DSA_TOPK_BROADCAST reads the slots before the launch"
    if get_global_indexer_capturer() is not None:
        return "the indexer's recorder reads the slots before the launch"
    return None


class DsaCore:
    """One rank's joined launch. Built once, outside any graph capture: the exchange buffer's
    handshake is collective and the warm-up launch compiles."""

    def __init__(self, runner, width: int, group, one_store: bool = False) -> None:
        self.runner = runner
        self.key = dc.DsaCoreBuild(
            pages=ip.leaf_pages(width),
            one_store=one_store,
            fault_site=runner.fault_site,
            fault_after=runner.fault_after,
        )
        self.exchange = PeerBuffer(
            ip.exchange_bytes(self.key.index), group, runner.rank, ip.RANKS, runner.device
        )
        self.scratch = PeerBuffer(
            dc.scratch_bytes(), group, runner.rank, 1, runner.device
        )
        self._warmup(width)
        logger.info(
            "monokernel: the DSA index select and attention of %d verify rows run as one launch "
            "over %d GPUs (up to %d keys, %.0f MiB of buffers)",
            sc.ROWS,
            ip.RANKS,
            width,
            (ip.exchange_bytes(self.key.index) + dc.scratch_bytes()) / 2**20,
        )

    def _warmup(self, width: int) -> None:
        """One launch on zeros, every rank's: all keys on page 0, all slots on KV rows 0 .. 63."""
        bf16, rows = torch.bfloat16, sc.ROWS

        def zeros(*shape, dtype=torch.uint8):
            return torch.zeros(shape, dtype=dtype, device=self.runner.device)

        self._launch(
            layer=0,
            query=zeros(rows, ip.HEADS, 64),
            scale=zeros(rows, 256),
            weights=zeros(rows, ip.HEADS, dtype=torch.float32),
            payload=zeros(1, PAGE_BYTES),
            pscale=zeros(1, PAGE_SCALES),
            table=zeros(-(-width // ip.PAGE), dtype=torch.int32),
            row_ends=zeros(rows, dtype=torch.int32) + 4 * ip.TOPK,
            slots=zeros(rows, ip.TOPK, dtype=torch.int32),
            q_nope=zeros(rows, sc.HEADS, sc.LAT, dtype=bf16),
            q_rope=zeros(rows, sc.HEADS, sc.ROPE, dtype=bf16),
            kv=zeros(ip.PAGE, sc.KV_BYTES),
            w_vc=zeros(sc.HEADS, sc.VDIM, sc.LAT, dtype=bf16).transpose(1, 2),
            gate=zeros(rows, sc.HEADS * sc.VDIM, dtype=bf16),
            out=zeros(rows, sc.HEADS * sc.VDIM, dtype=bf16),
            sm_scale=1.0,
        )

    def _launch(self, *, layer: int, **tensors) -> None:
        dc.dsa_core_launch(
            self.key,
            exchange=self.exchange.addresses,
            scratch=self.scratch.bytes,
            peers=self.runner.peer.addresses,
            rank=self.runner.rank,
            epoch=self.runner.epoch,
            layer=layer,
            **tensors,
        )

    def hooks_of(self, layer: int, attn, gate: torch.Tensor):
        """Layer ``layer``'s (top-k for SGLang's indexer, attention for its backend, the check
        to make once the layer's attention is through). ``gate`` is the front's g_proj."""
        held: dict = {}

        def topk(*, query, weights, buffers, request_tables, row_ends, out=None):
            # the step was routed for every rank at once: a shape past the build is an error
            assert query.payload.shape[0] == sc.ROWS and request_tables.shape[0] == 1, (
                tuple(query.payload.shape),
                tuple(request_tables.shape),
            )
            assert not held, f"layer {layer} selected twice in one forward"
            if out is None:
                out = torch.empty(
                    (sc.ROWS, ip.TOPK), dtype=torch.int32, device=weights.device
                )
            payload, pscale = buffers
            held.update(
                query=query.payload,
                scale=query.scale.view(sc.ROWS, 256),
                weights=weights,
                payload=payload,
                pscale=pscale,
                table=request_tables[0],
                row_ends=row_ends,
                slots=out,
            )
            return out

        def attend(*, q_nope, q_rope, kv, slots) -> Optional[torch.Tensor]:
            if not held:
                return None  # SGLang's own selector took this step
            operands = dict(held)
            held.clear()
            mine = operands["slots"]
            assert slots.data_ptr() == mine.data_ptr() and slots.shape == mine.shape, (
                f"layer {layer}: the attention got another slot list than the select returned; "
                "a copy of it was made before the launch filled it"
            )
            out = torch.empty(
                (sc.ROWS, sc.HEADS * sc.VDIM), dtype=torch.bfloat16, device=q_nope.device
            )
            self._launch(
                layer=layer,
                **operands,
                q_nope=q_nope,
                q_rope=q_rope,
                kv=kv,
                w_vc=attn.w_vc,
                gate=gate,
                out=out,
                sm_scale=attn.attn_mqa.scaling,
            )
            return out

        def settled() -> None:
            assert not held, (
                f"layer {layer}: selected, but its attention never reached the launch"
            )

        return topk, attend, settled
