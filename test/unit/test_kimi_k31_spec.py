# SPDX-License-Identifier: Apache-2.0
"""The Kimi-K3.1 spec routes one request's verify steps to Kimi-K3's launches and
wider ones to the wide launch."""

from types import SimpleNamespace

import pytest
import torch

import sgl_amd_mono
from sgl_amd_mono.kimi_k3 import MAX_ROWS
from sgl_amd_mono.kimi_k31 import spec as k31
from sgl_amd_mono.kimi_k31 import wide


def test_registered_under_the_k31_architecture():
    assert (
        sgl_amd_mono.SPECS[("KimiK31ForConditionalGeneration", None)]
        == "sgl_amd_mono.kimi_k31.spec:SPEC"
    )


def test_the_narrow_and_wide_widths_meet_without_a_gap():
    # _Built routes rows up to NARROW to Kimi-K3's launches, which are built up to
    # MAX_ROWS; a width between the two would route to a launch never built
    assert wide.NARROW == MAX_ROWS
    widths = k31.SPEC.widths("gfx950")
    assert tuple(range(1, MAX_ROWS + 1)) == widths[:MAX_ROWS]
    assert all(w > wide.NARROW for w in widths[MAX_ROWS:])


def test_every_wide_width_has_a_bucket_at_each_draft_length():
    # the binding serves a width at every L it is a multiple of: an 8-token width
    # that reads as more 6-token requests than the largest bucket holds raised at
    # the launch
    top = max(wide.REQ_BUCKETS)
    for w in wide.wide_widths():
        for L in wide.SUPPORTED_L:
            if w % L == 0:
                assert w // L <= top, (w, L)


def test_an_override_keeps_its_cut_at_every_draft_length(monkeypatch):
    """A shared wide graph key must clear the override's lower cutoff at every draft length."""
    monkeypatch.setenv(name="SGLANG_AMD_MONO_K31_WIDE_BUCKETS", value="128,256,384")
    lo = max(r for r in wide.REQ_BUCKETS if r < 16)
    widths = wide.wide_widths()
    for w in widths:
        for L in wide.SUPPORTED_L:
            if w % L == 0:
                assert lo < w // L <= 48, (w, L)
    assert 96 not in widths and 120 in widths


def test_kv_offload_is_accepted_for_hicache_only(monkeypatch):
    monkeypatch.setattr(
        target=k31.k3, name="_config_disable_reasons", value=lambda cfg, hf_config: []
    )
    monkeypatch.delenv(name="SGLANG_OPT_MAMBA_HOST_ONLY_CHECKPOINT", raising=False)
    hf_config = SimpleNamespace(dsa_config={"index_topk": 2048})
    off = dict(
        enable_lmcache=False,
        enable_flexkv=False,
        disaggregation_decode_enable_offload_kvcache=False,
    )
    cfg = dict(
        enable_hierarchical_cache=True,
        dcp_size=8,
        attn_cp_size=1,
        enable_prefill_cp=False,
        speculative_num_draft_tokens=6,
        **off,
    )
    assert k31.Feature.KV_OFFLOAD in k31.SPEC.features
    assert (
        k31.SPEC.config_disable_reasons(cfg=SimpleNamespace(**cfg), hf_config=hf_config)
        == []
    )
    for flag in off:
        reasons = k31.SPEC.config_disable_reasons(
            cfg=SimpleNamespace(
                **{**cfg, "enable_hierarchical_cache": False, flag: True}
            ),
            hf_config=hf_config,
        )
        assert len(reasons) == 1 and "HiCache" in reasons[0], (flag, reasons)
    # host-only checkpoints ring ReplaySSM state by request row, not by mamba slot
    monkeypatch.setenv(name="SGLANG_OPT_MAMBA_HOST_ONLY_CHECKPOINT", value="1")
    reasons = k31.SPEC.config_disable_reasons(
        cfg=SimpleNamespace(**cfg), hf_config=hf_config
    )
    assert len(reasons) == 1 and "mamba slot" in reasons[0], reasons


def test_the_launches_name_their_server_args():
    server_args = k31.SPEC.requires.server_args
    assert server_args["enable_linear_replayssm_spec"] == frozenset({True})
    assert server_args["speculative_algorithm"] == frozenset({"DSPARK", "DFLASH"})


def _reasons(monkeypatch, *, in_proj=torch.bfloat16, o_proj=torch.bfloat16):
    """kimi_k31's checks on one covered KDA layer, Kimi-K3's own checks taken as
    passing (test_kimi_k3_spec pins those: they accept a Quark FP8 o_proj).
    ``in_proj=None`` is a layer whose KDA in_proj is not merged."""
    monkeypatch.setattr(k31.k3, "_model_disable_reasons", lambda *a: [])
    monkeypatch.setattr(wide, "_is_covered", lambda layer: True)

    def lin(dtype):
        return SimpleNamespace(weight=torch.zeros(8, 8, dtype=dtype))

    attn = SimpleNamespace(
        _qkvgbfa_layer=None if in_proj is None else lin(in_proj), o_proj=lin(o_proj)
    )
    layers = [SimpleNamespace(self_attn=attn)]
    return k31._model_disable_reasons(
        SimpleNamespace(model=SimpleNamespace(layers=layers)), None, {}
    )


def test_a_bf16_kda_layer_passes(monkeypatch):
    assert _reasons(monkeypatch) == []


@pytest.mark.parametrize(
    "dtypes",
    [
        {"o_proj": torch.float8_e4m3fn},
        {"in_proj": torch.float8_e4m3fn},
        {"in_proj": torch.float32},
    ],
    ids=["fp8-o_proj", "fp8-in_proj", "fp32-in_proj"],
)
def test_a_kda_weight_the_wide_launch_cannot_read_is_refused(monkeypatch, dtypes):
    # Kimi-K3's checks accept a Quark FP8 o_proj (K1 and the layer launch read it),
    # but the wide launch reads the in_proj and o_proj weights as bf16: an FP8 one
    # would be read as if it were bf16.
    reasons = _reasons(monkeypatch, **dtypes)
    assert any("not bf16" in r for r in reasons), reasons


def test_an_unmerged_in_proj_is_reported_once(monkeypatch):
    # an unmerged layer has no merged weight to read; it is refused for that alone
    reasons = _reasons(monkeypatch, in_proj=None, o_proj=torch.float8_e4m3fn)
    assert reasons == ["layers [0]: the KDA in_proj is not merged"], reasons


def test_wide_capture_stream_and_variant():
    assert wide._capture_stream(SimpleNamespace()) == "attn_res"
    assert (
        wide._capture_stream(SimpleNamespace(dspark_aux_hidden_stream="attn_res"))
        == "attn_res"
    )
    assert (
        wide._capture_stream(SimpleNamespace(dspark_aux_hidden_stream="prefix"))
        == "prefix"
    )
    with pytest.raises(ValueError, match="unsupported dspark_aux_hidden_stream"):
        wide._capture_stream(SimpleNamespace(dspark_aux_hidden_stream="unknown"))

    pk = SimpleNamespace(i=76, nvb=7, write=False, t1=True)
    w = object.__new__(wide.Wide)
    assert w._variant(pk, 48, 6, {75}, "prefix")["capture"] == "prefix"
    assert w._variant(pk, 48, 6, {75}, "attn_res")["capture"] == "attn_res"
    assert w._variant(pk, 48, 6, {79}, "prefix")["capture"] is False
