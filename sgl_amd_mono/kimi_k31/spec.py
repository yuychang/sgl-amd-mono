# SPDX-License-Identifier: Apache-2.0
"""Kimi-K3.1 on gfx950: the monokernel spec (RFC #43949).

A routed step is a speculative verify step (DSpark or DFLASH) of L draft tokens a
request (L = 5, 6 or 8). One request's step runs Kimi-K3's launches: K1 on the KDA
layers, the MLA projection front on the DSA layers and the layer launch (o_proj to
the MoE output) on every MoE layer. A step of 2 to 60 requests (the default bucket
ladder; a bucket override narrows it) runs
``wide.Wide.backbone``: one persistent launch a KDA layer, SGLang's routed experts
between launches, and SGLang's own path for layer 0, DSA attention and each run's
exit. Eligible DSA post-attention stages use fused launches.

The DSA layers keep SGLang's attention up to o_proj, so the indexer, the sparse MLA
and the decode context parallel (DCP) combine stay on SGLang's path. Under DCP the
attention hands o_proj the same TP-local 12-head core as without it.
"""

from __future__ import annotations

import os

import msgspec

try:
    from sglang.kernels.plugin_kernels.amd.spec import Feature, Numerics
except ModuleNotFoundError:  # SGLang before sgl-project/sglang#45389
    from sglang.srt.monokernels.spec import Feature, Numerics

from sgl_amd_mono.kimi_k3 import spec as k3
from sgl_amd_mono.kimi_k31 import wide
from sgl_amd_mono.kimi_k31.gfx950 import gemm, rmsnorm
from sgl_amd_mono.kimi_k31.own import OWN
from sgl_amd_mono.kimi_k31.expert_layout import expert_layout

# SGLANG_AMD_MONO_K31_DCP8=front,scores,topk,attention,tail: at DCP8, these launches in place of SGLang's own and
# AITER's: gfx950/dcp8 and, for the attention, kimi_k3/gfx950/attention/sparse_partial.py. Off until served.
DCP8 = tuple(filter(None, os.environ.get("SGLANG_AMD_MONO_K31_DCP8", "").split(",")))
# SGLANG_AMD_MONO_K31_PREFILL_ROWS=N: o_proj of prefill batches past 4,096 tokens on row shards (gfx950/rows) in up to
# N layers, each for 176 MB more a GPU. 0, off, until served.
PREFILL_ROWS = int(os.environ.get("SGLANG_AMD_MONO_K31_PREFILL_ROWS", "0"))
# SGLANG_AMD_MONO_K31_PREFILL_DSA_ROWS=1: the whole attention of every DSA layer on row shards in the same batches
# (gfx950/rows/dsa.py), for 352 MB more a layer and GPU. PREFILL_ROWS then counts KDA layers. 0, off, until served.
PREFILL_DSA_ROWS = os.environ.get("SGLANG_AMD_MONO_K31_PREFILL_DSA_ROWS", "0") == "1"
PREFILL_OWNER_MODE = os.environ.get("SGLANG_AMD_MONO_K31_PREFILL_OWNER", "0")
PREFILL_OWNER = PREFILL_OWNER_MODE in ("1", "2")
PREFILL_EXPERTS = os.environ.get("SGLANG_AMD_MONO_K31_PREFILL_EXPERTS", "0") == "1"

SGLANG_READS = {
    "kernels/plugin_kernels/amd/spec.py|srt/monokernels/spec.py": (
        "Feature",
        "Numerics",
        "KV_OFFLOAD",
    ),
    "srt/environ.py": ("envs", "SGLANG_OPT_MAMBA_HOST_ONLY_CHECKPOINT"),
    "srt/models/kimi_k3.py": ("KimiK31ForConditionalGeneration",),
    "srt/runtime_context.py": ("get_parallel", '"attn_dcp_size"'),
    "srt/distributed/parallel_state.py": ('"dcp_group"', "cpu_group", "rank_in_group"),
    "srt/models/deepseek_common/attention_forward_methods/forward_mla_rocm.py": (
        "dcp_comm_backend",
    ),
    "srt/models/kimi_k3_amd/moe.py": (
        "use_ll_comm(model)",
        "use_ll_comm(comm)",
        "use_ll_comm",
        "use_prefill_experts",
    ),
    "kernels/ops/communication/k3_ll_comm_hip.py": (
        "LLComm",
        "MAX_ROWS",
        "SCRATCH_BYTES",
        "WORLD_SIZE",
        "scratch",
        "rank",
        "epochs",
        "owner",
    ),
    "srt/mem_cache/allocation_sizing.py": (
        "get_req_to_token_row_width",
        "get_req_to_token_row_width(context_len)",
    ),
    "srt/configs/model_config.py": ("hf_text_config", "context_len"),
}


NUMERICS = Numerics(
    k3.NUMERICS.kind,
    {
        **k3.NUMERICS.bounds,
        # Measured with the (since removed) entry check on the real model (DFLASH,
        # DCP8, rows 12 .. 288): a run's first launch's prefix after the MoE tail vs
        # SGLang's whole MoE on the same input, median 3.6e-3; and a run's exit stream
        # vs the gathered-prefix tail, median 3.2e-3. bf16 rounding in another order.
        "layer.mid.rel": 0.006,
        "run.stream.rel": 0.006,
        **({"prefill.local.max_abs": 0.0} if PREFILL_EXPERTS else {}),
        **({"prefill.owner.rel": 0.006} if PREFILL_OWNER_MODE == "1" else {}),
        **({"prefill.owner.max_abs": 0.0} if PREFILL_OWNER_MODE == "2" else {}),
    },
)


def _config_disable_reasons(cfg, hf_config) -> list[str]:
    from sglang.srt.environ import envs

    # Kimi-K3's checks also take the DCP sizes and exchange, attention CP, the wide draft
    # lengths and the KV offload paths other than HiCache
    reasons = k3._config_disable_reasons(cfg=cfg, hf_config=hf_config)
    if envs.SGLANG_OPT_MAMBA_HOST_ONLY_CHECKPOINT.get():
        # SGLang then rings ReplaySSM state by request row; the launches index it by slot
        # (K3.1 always runs the ReplaySSM ring, Kimi-K3's check only when it is on and
        # wide: this reason replaces that one, so the refusal is said once).
        reasons = [r for r in reasons if r != k3.HOST_ONLY_RING_REASON]
        reasons.append(
            "SGLANG_OPT_MAMBA_HOST_ONLY_CHECKPOINT: the launches index the ReplaySSM ring "
            "by mamba slot"
        )
    if not getattr(k3._text_config(hf_config), "dsa_config", None):
        reasons.append("no dsa_config: a Kimi-K3 checkpoint, served by kimi_k3")
    if not k3.WIDE:
        reasons.append(
            "SGLANG_AMD_MONO_K3_WIDE=0: kimi_k31 requires the wide launch for verify steps"
        )
    tokens = getattr(cfg, "speculative_num_draft_tokens", None)
    if tokens not in wide.SUPPORTED_L:
        if isinstance(tokens, int):
            dup = k3._unsupported_draft_tokens_reason(tokens)
            reasons = [r for r in reasons if r != dup]
        reasons.append(
            f"--speculative-num-draft-tokens {tokens} is not one of {list(wide.SUPPORTED_L)}"
        )
    return reasons


def _model_disable_reasons(model, hf_config, copies: dict) -> list[str]:
    reasons = k3._model_disable_reasons(model, hf_config, copies)
    layers = k3._backbone(model).layers
    covered = [i for i, layer in enumerate(layers) if wide._is_covered(layer)]
    own: list[str] = []
    if not covered:
        own.append("no KDA layer with a latent MoE")
    from sgl_amd_mono.kimi_k3.gfx950 import k1 as k1_mod

    k3_checked = k3.WIDE and k3._wide_will_run()
    if not k3_checked:
        for i in covered:
            attn = layers[i].self_attn
            try:
                k1_mod._validate_in_proj_operands(attn)
            except ValueError as e:
                own.append(f"layer {i}: {e}")
            if own and i > covered[0]:
                break
    return reasons + own


def _build(model, hf_config, ctx):
    built = k3._build(model, hf_config, ctx, use_wide=True)
    if PREFILL_OWNER or PREFILL_EXPERTS:
        from sglang.srt.models.kimi_k3_amd.moe import use_prefill_experts
        from sglang.srt.runtime_context import get_parallel

        from sgl_amd_mono.kimi_k31.gfx950.prefill_experts import RoutedPrefill

        parallel = get_parallel()
        if parallel.tp_size != 8 or parallel.attn_dcp_size != 8:
            raise RuntimeError("K31 prefill experts require TP8 DCP8")
        dispatch = RoutedPrefill(parallel.tp_group, built.runner.device, PREFILL_OWNER, PREFILL_EXPERTS)
        if PREFILL_OWNER_MODE == "2":
            dispatch.match_native_order(built.runner.device)
        use_prefill_experts(k3._backbone(model), dispatch)
    if PREFILL_DSA_ROWS:
        _install_prefill_dsa_rows(model, built.runner.device)
    if PREFILL_ROWS:
        _install_prefill_rows(model, built.runner.device, ctx.deadline_s)
    if "gather" in OWN:
        _own_gather(model, built.runner.device)
    if "norm" in OWN:
        rmsnorm.install(model)
    if "gemm" in OWN:
        gemm.install(gemm.TARGET_SHAPES, ctx.widths, built.runner.device)
    if DCP8:
        context = k3._text_config(hf_config).context_len
        _install_dcp8(model, built.runner, ctx.widths, context)
    return built


def _own_gather(model, device) -> None:
    """Collective over the TP group. SGLang's read keeps the memory with the communicator it is given."""
    from sglang.srt.models.kimi_k3_amd.moe import use_ll_comm
    from sglang.srt.runtime_context import get_parallel

    parallel = get_parallel()
    comm = gather_comm(parallel.tp_group.cpu_group, parallel.tp_rank, device)
    use_ll_comm(k3._backbone(model), comm)


def gather_comm(cpu_group, rank: int, device):
    import torch
    from sglang.kernels.ops.communication.k3_ll_comm_hip import (
        MAX_ROWS,
        SCRATCH_BYTES,
        WORLD_SIZE,
        LLComm,
    )

    from sgl_amd_mono.common.peer import PeerBuffer

    memory = PeerBuffer(SCRATCH_BYTES, cpu_group, rank, WORLD_SIZE, device)
    return LLComm(
        scratch=memory.addresses.cpu(),
        rank=rank,
        epochs=torch.zeros(MAX_ROWS, dtype=torch.int32, device=device),
        owner=memory,
    )


def _install_dcp8(model, runner, widths, context: int) -> None:
    """The DCP8 launches on every DSA layer, whichever backbone runs the step. They were asked for by name, so a
    setup they do not serve fails the start."""
    from sglang.srt.mem_cache.allocation_sizing import get_req_to_token_row_width
    from sglang.srt.runtime_context import get_parallel

    from sgl_amd_mono.kimi_k3.gfx950 import k1 as k1_mod
    from sgl_amd_mono.kimi_k3.gfx950.attention import sparse_partial_host
    from sgl_amd_mono.kimi_k31.gfx950 import dcp8, dsa_scores
    from sgl_amd_mono.kimi_k31.gfx950.dcp8 import host
    from sgl_amd_mono.kimi_k31.gfx950.dcp8_attention import host as dcp8_attention_host

    parallel = get_parallel()
    attentions = [
        layer.self_attn
        for layer in k3._backbone(model).layers
        if not k1_mod._is_kda_layer(layer)
    ]
    unknown = set(DCP8) - {"front", "scores", "topk", "attention", "tail", "joint"}
    why = f"no launch {sorted(unknown)}" if unknown else None
    why = why or host.refusal(
        DCP8,
        attentions,
        dcp_size=parallel.attn_dcp_size,
        dcp_comm_backend=parallel.dcp_comm_backend,
    )
    if why is not None:
        raise RuntimeError(f"SGLANG_AMD_MONO_K31_DCP8: {why}")
    attention = None
    if "attention" in DCP8:
        served = sparse_partial_host.served_widths(widths, wide.tokens())
        attention = dcp8_attention_host.install(
            widths,
            wide.tokens(),
            runner.device,
            sparse_partial_host.SparsePartial(runner, served).attend,
        )
    group = parallel.dcp_group
    # a captured graph's block table covers the whole request row, a column a page of every rank
    span = dsa_scores.PAGE * dcp8.WORLD
    host.build(
        DCP8,
        group.cpu_group,
        group.rank_in_group,
        runner.device,
        max(widths),
        attention=attention,
        tokens=wide.tokens(),
        columns=-(-get_req_to_token_row_width(context) // span),
    ).install(attentions)


def _install_prefill_rows(model, device, deadline_s) -> None:
    """It was asked for by name, so a setup it does not serve fails the start."""
    from sglang.srt.runtime_context import get_parallel

    from sgl_amd_mono.kimi_k31.gfx950.rows import host

    p = get_parallel()
    layers = host.choose(k3._backbone(model).layers, PREFILL_ROWS)
    why = host.refusal(layers, tp_size=p.tp_size, attn_tp_size=p.attn_tp_size)
    if why is not None:
        raise RuntimeError(f"SGLANG_AMD_MONO_K31_PREFILL_ROWS: {why}")
    host.install(layers, p.tp_group, device, deadline_s)


def _install_prefill_dsa_rows(model, device) -> None:
    """As ``_install_prefill_rows``: it fails the start rather than run without."""
    from sglang.srt.runtime_context import get_parallel

    from sgl_amd_mono.kimi_k3.gfx950 import k1
    from sgl_amd_mono.kimi_k31.gfx950.rows import dsa, host

    p = get_parallel()
    every = k3._backbone(model).layers
    layers = [x for x in host.choose(every, len(every)) if not k1._is_kda_layer(x)]
    why = host.refusal(layers, tp_size=p.tp_size, attn_tp_size=p.attn_tp_size)
    why = why or dsa.refusal(layers)
    if why is not None:
        raise RuntimeError(f"SGLANG_AMD_MONO_K31_PREFILL_DSA_ROWS: {why}")
    dsa.install(layers, p.tp_group, device)


SPEC = msgspec.structs.replace(
    k3.SPEC,
    name="kimi_k31_hip",
    devices={
        "gfx950": msgspec.structs.replace(
            k3.SPEC.devices["gfx950"],
            widths=tuple(range(1, k3.MAX_ROWS + 1)) + wide.wide_widths(use_env=False),
        )
    },
    # DCP shards the DSA layers' KV, which run on SGLang's path.
    # HiCache moves KDA states between steps; a launch reads the device state pool by slot.
    features=k3.SPEC.features | {Feature.CONTEXT_PARALLEL, Feature.KV_OFFLOAD},
    requires=msgspec.structs.replace(
        k3.SPEC.requires,
        attention_backends=frozenset({"dsa"}),
        server_args={
            **k3.SPEC.requires.server_args,
            # DSpark's and DFLASH's target steps are uniform verify steps of L rows a request
            "speculative_algorithm": frozenset({"DSPARK", "DFLASH"}),
            # K1 and the wide KDA stage read and write the ReplaySSM ring
            "enable_linear_replayssm_spec": frozenset({True}),
        },
        hf_config={"model_type": "kimi_k31"},
    ),
    numerics=NUMERICS,
    model_disable_reasons=_model_disable_reasons,
    build=_build,
    config_disable_reasons=_config_disable_reasons,
    # an SGLang without the field lays the experts out with aiter: the same bytes
    **(
        {"expert_layout": expert_layout}
        if "expert_layout" in k3.SPEC.__struct_fields__
        else {}
    ),
)
