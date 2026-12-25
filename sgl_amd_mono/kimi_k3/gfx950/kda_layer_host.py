# SPDX-License-Identifier: Apache-2.0
"""The merged KDA layer launch's host side (the kernel: ``kda_layer``): its operands,
which are K1's (``k1``) and K2's (``spec._k2_launch``), and the bank bookkeeping."""

from typing import Any, Optional

import torch

from sgl_amd_mono.kimi_k3.gfx950 import k1, kda_layer
from sgl_amd_mono.kimi_k3.gfx950 import layer as k2
from sgl_amd_mono.kimi_k3.gfx950.attention import kda
from sgl_amd_mono.kimi_k3.gfx950.stages.dims import HIDDEN
from sgl_amd_mono.kimi_k3.gfx950.stages.moe import UP_N


def key_of(k1_layer: Optional[k1.K1Layer], k2_key: Any, x_direct: bool = False):
    """The merged build of a layer's K1 and K2 builds, or None where it has none."""
    if k1_layer is None or not kda_layer.supported(k1_layer.key, k2_key):
        return None
    return kda_layer.KdaLayerBuild(
        k1=k1_layer.key, k2=k2_key, x_direct=x_direct,
        # K2's options name the MLP's seam; the attention's stays, and with it K1's bits
        mlp_seam_only=bool(k2_key.opt & k2.OPT_QUARTERS),
    )  # fmt: skip


def k2_weights(runner, packed) -> dict:
    """The weights a layer's K2 reads in place."""
    module = packed.module
    moe, experts = module.mlp, module.mlp.experts
    return dict(
        w_o=packed.w_o,
        ares_nw=module.mlp_res_norm.weight,
        ares_qk=module.mlp_res_proj.weight.view(HIDDEN),
        in_nw=module.post_attention_layernorm.weight,
        w_gate=moe.gate.weight,
        bias=moe.gate.e_score_correction_bias,
        w_ld=moe.routed_expert_down_proj.weight,
        w_sgu=moe.shared_experts.gate_up_proj.weight,
        w_sd=moe.shared_experts.down_proj.weight,
        w13=experts.w13_weight,
        w13s=experts.w13_weight_scale,
        w2=experts.w2_weight,
        w2s=experts.w2_weight_scale,
        ln_w=moe.routed_expert_norm.weight,
        w_up=moe.routed_expert_up_proj.weight.narrow(0, runner.rank * UP_N, UP_N),
    )


def _run(runner, packed, prefix_in, blocks, out, state: dict) -> None:
    kda_layer.kda_layer_launch(
        packed.fused,
        k1_args={**k1._weight_args(packed.k1), **state},
        k2_args=dict(
            k2_weights(runner, packed),
            prefix=runner.prefix[: out.shape[0]],
            prefix_in=prefix_in,
            blocks=blocks,
            out=out,
        ),
        layer=packed.i,
        **runner.launch_args(packed.key),
    )


def blank_state(runner, packed) -> dict:
    """A layer's state, zeroed, for a launch whose results nobody reads."""
    rows, dev = packed.fused.k1.qlen, runner.device
    f32, bf16 = torch.float32, torch.bfloat16

    def zeros(*shape, dtype):
        return torch.zeros(*shape, dtype=dtype, device=dev)

    ring = tuple(
        zeros(1, kda.NH, rows, *tail, dtype=dt)
        for tail, dt in (((kda.HD,), bf16), ((kda.HD,), bf16), ((kda.HD,), f32), ((), f32))
    )
    return dict(
        rstate=zeros(1, kda.NH, kda.HD, kda.HD, dtype=kda.state_dtype(packed.fused.k1)),
        st_idx=zeros(1, rows, dtype=torch.int32),
        num_acc=torch.ones(1, dtype=torch.int32, device=dev),
        ring=ring,
    )


def warmup(runner, packed, prefix_in, blocks, out) -> None:
    """One launch on the layer's weights and throwaway activations and state."""
    _run(runner, packed, prefix_in, blocks, out, blank_state(runner, packed))


def layer_state(packed, state: dict) -> dict:
    """This layer's part of ``k1.prepare``'s state."""
    i = packed.k1.mamba_idx
    return dict(
        rstate=state["committed_ssm"][i],
        st_idx=state["st_idx_i32"],
        num_acc=state["num_acc"],
        ring=tuple(t[i] for t in state["ring"]),
    )


def launch(runner, packed, stream, attn_res, state) -> torch.Tensor:
    """The layer from its residual stream to its output. ``state``: ``k1.prepare``'s,
    on a step ``k1.covered`` took."""
    out = torch.empty_like(stream)
    _run(runner, packed, stream, attn_res.block_residual, out, layer_state(packed, state))
    if packed.fused.k1.write_idx >= 0:
        attn_res._count_write(None)  # K1's half wrote the bank row
    assert attn_res.num_valid_blocks == packed.fused.k2.nblocks
    return out
