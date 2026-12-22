# SPDX-License-Identifier: Apache-2.0
"""The one-launch sparse attention's host side (the kernel: ``sparse_core``): what it takes, its
build, and what SGLang's DSA backend calls in place of its split-K, V absorb and output gate."""

import inspect
import logging
from typing import Optional

import torch

from sgl_amd_mono.common.peer import PeerBuffer
from sgl_amd_mono.kimi_k3.gfx950.attention import sparse_core as sc

logger = logging.getLogger(__name__)

# ``DeepseekSparseAttnBackend.forward_extend`` calls this attribute of the layer's attention when
# a forward sets it. Not in SGLANG_READS: an SGLang without it is refused at build (``refusal``).
HOOK = "_mono_sparse"
SGLANG_READS = {
    "srt/layers/attention/dsa_backend.py": ("DeepseekSparseAttnBackend",),
    "srt/models/deepseek_v2.py": (
        "attn_mqa",
        "kv_lora_rank",
        "num_local_heads",
        "qk_rope_head_dim",
        "v_head_dim",
        "w_scale",
        "w_vc",
    ),
    "srt/models/kimi_k3.py": ("use_output_gate",),
    "srt/layers/radix_attention.py": ("scaling",),
}


def refusal(layers) -> Optional[str]:
    """Why these DSA layers cannot run it, or None. Every rank answers alike: it reads the
    source and the shapes only. The launch waits on no peer either."""
    from sglang.srt.layers.attention.dsa_backend import DeepseekSparseAttnBackend

    if f'"{HOOK}"' not in inspect.getsource(inspect.getmodule(DeepseekSparseAttnBackend)):
        return "this SGLang's DSA backend takes no plugin attention"
    if not layers:
        return "no DSA layer has the projection front"
    for layer in layers:
        attn = layer.self_attn
        shape = (attn.num_local_heads, attn.kv_lora_rank, attn.qk_rope_head_dim, attn.v_head_dim)
        if shape != (sc.HEADS, sc.LAT, sc.ROPE, sc.VDIM):
            return f"heads, latent, RoPE and value widths {shape}"
        if not attn.use_output_gate or attn.o_proj.weight.dtype != torch.bfloat16:
            return "no output gate, or an o_proj that takes a quantized input"
        w = attn.w_vc
        if (
            w.dtype != torch.bfloat16
            or tuple(w.shape) != (sc.HEADS, sc.LAT, sc.VDIM)
            or not w.transpose(1, 2).is_contiguous()
            or attn.w_scale != 1.0
        ):
            return "w_vc is not the unscaled bf16 weight with K unit-stride"
    return None


class SparseCore:
    """One rank's launch. Built once, outside any graph capture: the warm-up compiles."""

    def __init__(self, runner, group) -> None:
        self.runner = runner
        self.key = sc.SparseCoreBuild(
            fault_site=runner.fault_site, fault_after=runner.fault_after
        )
        self.scratch = PeerBuffer(
            sc.scratch_bytes(), group, runner.rank, 1, runner.device
        )
        self._warmup()
        logger.info(
            "monokernel: the DSA sparse attention of %d verify rows runs to o_proj's input in "
            "one launch (%.1f MiB of hand-off buffer)",
            sc.ROWS,
            sc.scratch_bytes() / 2**20,
        )

    def _warmup(self) -> None:
        """One launch on zeros: every slot is KV row 0."""

        def zeros(*shape, dtype=torch.bfloat16):
            return torch.zeros(shape, dtype=dtype, device=self.runner.device)

        self._launch(
            layer=0,
            q_nope=zeros(sc.ROWS, sc.HEADS, sc.LAT),
            q_rope=zeros(sc.ROWS, sc.HEADS, sc.ROPE),
            kv=zeros(1, sc.KV_BYTES, dtype=torch.uint8),
            slots=zeros(sc.ROWS, sc.TOPK, dtype=torch.int32),
            w_vc=zeros(sc.HEADS, sc.VDIM, sc.LAT).transpose(1, 2),
            gate=zeros(sc.ROWS, sc.HEADS * sc.VDIM),
            out=zeros(sc.ROWS, sc.HEADS * sc.VDIM),
            sm_scale=1.0,
        )

    def _launch(self, *, layer: int, **tensors) -> None:
        sc.sparse_core_launch(
            self.key,
            scratch=self.scratch.bytes,
            peers=self.runner.peer.addresses,
            rank=self.runner.rank,
            epoch=self.runner.epoch,
            layer=layer,
            **tensors,
        )

    def attention_of(self, layer: int, attn, gate: torch.Tensor):
        """Layer ``layer``'s attention for SGLang's backend; ``gate`` is the front's g_proj."""

        def attend(*, q_nope, q_rope, kv, slots) -> Optional[torch.Tensor]:
            if (
                q_nope.shape[0] != sc.ROWS
                or tuple(slots.shape) != (sc.ROWS, sc.TOPK)
                or kv.shape[-1] != sc.KV_BYTES
                or kv.element_size() != 1
            ):
                return None
            out = torch.empty(
                (sc.ROWS, sc.HEADS * sc.VDIM), dtype=torch.bfloat16, device=q_nope.device
            )
            self._launch(
                layer=layer,
                q_nope=q_nope,
                q_rope=q_rope,
                kv=kv,
                slots=slots,
                w_vc=attn.w_vc,
                gate=gate,
                out=out,
                sm_scale=attn.attn_mqa.scaling,
            )
            return out

        return attend
