# SPDX-License-Identifier: Apache-2.0
"""The RMSNorm launch on CPU: which norms it takes over, which inputs, and what it hands the kernel."""

import inspect
from types import SimpleNamespace

import pytest
import torch
from sglang.srt.layers import layernorm
from sglang.srt.layers.layernorm import RMSNorm

from sgl_amd_mono.common import plan
from sgl_amd_mono.kimi_k31.gfx950 import rmsnorm

BF = torch.bfloat16
PACKAGE = "sgl_amd_mono.kimi_k31"


@pytest.fixture
def launched(monkeypatch):
    calls = []
    ops = SimpleNamespace(rms_norm=lambda *a: calls.append(a))
    monkeypatch.setattr(rmsnorm, "ops", lambda: ops)
    monkeypatch.setattr(rmsnorm, "refusal", lambda: None)
    return calls


class _Gemma(RMSNorm):
    pass


def _norm(width, dtype=BF, cls=RMSNorm):
    norm = cls(width, eps=1e-5)
    norm.weight = torch.nn.Parameter(torch.ones(width, dtype=dtype), requires_grad=False)  # fmt: skip
    return norm


def test_only_plain_bf16_norms_of_the_two_widths_are_taken(launched):
    model = torch.nn.ModuleList(
        [_norm(7168), _norm(3584), _norm(128), _norm(7168, torch.float32), _norm(7168, cls=_Gemma)]
    )  # fmt: skip
    assert rmsnorm.install(model) == 2
    assert [rmsnorm.HOOK in m.__dict__ for m in model] == [True, True, False, False, False]  # fmt: skip


def test_the_kernel_reads_strided_rows_and_the_weight_in_place(launched):
    norm, x = _norm(3584), torch.zeros(6, 7168, dtype=BF)[:, 3584:]
    out = rmsnorm.rms_norm(norm, x)
    assert out.shape == (6, 3584) and out.dtype == BF and out.is_contiguous()
    (got, given, w, eps), = launched  # fmt: skip
    assert got is out and given is x and w is norm.weight and eps == 1e-5
    # a reload rewrites the weight in the module: the launch must see that one
    norm.weight = torch.nn.Parameter(torch.zeros(3584, dtype=BF), requires_grad=False)
    rmsnorm.rms_norm(norm, x)
    assert launched[-1][2] is norm.weight


def test_other_inputs_are_sglangs(launched):
    norm = _norm(7168)
    for x in (
        torch.zeros(2, 7168),
        torch.zeros(7168, dtype=BF),
        torch.zeros(1, 2, 7168, dtype=BF),
        torch.zeros(2, 7172, dtype=BF)[:, :7168],
        torch.zeros(2, 7176, dtype=BF)[:, 4:7172],
        torch.zeros(7168, 2, dtype=BF).T,
        torch.zeros(2, 3584, dtype=BF),
    ):
        assert rmsnorm.rms_norm(norm, x) is None
    assert not launched


def test_sglang_asks_ahead_of_its_own_kernel(launched, monkeypatch):
    if '"_mono_rms_norm"' not in inspect.getsource(RMSNorm.forward_hip):
        pytest.skip("an SGLang without the hook; install refuses it")
    monkeypatch.setattr(layernorm, "_has_vllm_rms_norm", True)
    monkeypatch.setattr(layernorm, "is_batch_invariant_mode_enabled", lambda: False)
    ran = []
    monkeypatch.setattr(layernorm, "rms_norm", lambda *a: ran.append(a), raising=False)
    norm, x = _norm(7168), torch.zeros(2, 7168, dtype=BF)
    norm.forward_hip(x)
    assert len(ran) == 1 and not launched
    rmsnorm.install(torch.nn.ModuleList([norm]))
    out = norm.forward_hip(x)
    assert len(ran) == 1 and launched[0][0] is out
    norm.forward_hip(x.float())
    assert len(ran) == 2 and len(launched) == 1


def test_the_switch_is_in_no_kernels_cache_key():
    """A kernel's key covers every module it imports: with the switch among them, turning a norm on would build every
    launch again."""
    names, todo = set(), [f"{PACKAGE}.gfx950.{n}" for n in ("layer", "dsa_post", "experts", "draft_post_mlp", "dsa_scores")]  # fmt: skip
    while todo:
        name = todo.pop()
        if name not in names and (found := plan._module_code(name)) is not None:
            names.add(name)
            todo += found[1]
    assert f"{PACKAGE}.opt" in names and f"{PACKAGE}.own" not in names
