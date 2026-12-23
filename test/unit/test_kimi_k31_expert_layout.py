# SPDX-License-Identifier: Apache-2.0
"""``kimi_k31.expert_layout``: the experts' bytes in memory, against aiter's preshuffle where aiter is installed and
against the definition the kernels read by; and that K3.1's spec hands it to an SGLang that asks for it."""

import pytest
import torch

from sgl_amd_mono.kimi_k31 import spec, wide
from sgl_amd_mono.kimi_k31.expert_layout import expert_layout
from sgl_amd_mono.kimi_k31.opt import OPT_EXPERTS

# a rank's stages at TP 8: (rows, K, gate_up); 896 experts each
STAGES = [(768, 3584, True), (3584, 384, False)]


def _planes(shape):
    """The four bytes of every element's own index, a tensor each: equal layouts of all four are equal permutations."""
    index = torch.arange(torch.Size(shape).numel()).view(shape)
    return [((index >> s) & 0xFF).to(torch.uint8) for s in (0, 8, 16, 24)]


def _raw(experts, rows, k):
    return list(
        zip(_planes((experts, rows, k // 2)), _planes((experts, rows, k // 32)))
    )


@pytest.mark.parametrize("experts", [1, 3])
@pytest.mark.parametrize("rows, k, gate_up", STAGES)
def test_the_bytes_are_aiters(experts, rows, k, gate_up):
    shuffle = pytest.importorskip("aiter.ops.shuffle")
    told_apart = False
    for weight, scale in _raw(experts, rows, k):
        got = expert_layout(weight, scale, gate_up)
        want = (
            shuffle.shuffle_weight_a16w4(weight, 16, gate_up),
            shuffle.shuffle_scale_a16w4(scale.view(-1, k // 32), experts, gate_up),
        )
        for g, w in zip(got, want):
            assert g.shape == w.shape and g.dtype == w.dtype and torch.equal(g, w)
        other = expert_layout(weight, scale, not gate_up)
        told_apart |= not torch.equal(got[0], other[0])
    assert told_apart, "the planes cannot tell a gate/up stage from a down stage"


@pytest.mark.parametrize("rows, k, gate_up", STAGES)
def test_a_wave_finds_its_operands(rows, k, gate_up):
    """Row tile ``t`` (16 rows, gate and up in turn) and K step ``s`` (128 values) are 1 KB in one piece: a lane's 16
    bytes are 32 values of one row. A scale word holds 4 K blocks of 32 of one row."""
    weight = torch.arange(2 * rows * k // 2, dtype=torch.int32).view(2, rows, k // 2)
    got = expert_layout_of(weight, gate_up)
    half = rows // 2
    for t, s, quad, row in ((0, 0, 0, 0), (1, 2, 3, 15), (5, k // 128 - 1, 1, 7)):
        at = (t * (k // 128) + s) * 1024 + quad * 256 + row * 16
        src = t // 2 * 16 + row + t % 2 * half if gate_up else t * 16 + row
        want = weight[1, src, s * 64 + quad * 16 : s * 64 + quad * 16 + 16]
        assert torch.equal(got[1].flatten()[at : at + 16], want), (t, s, quad, row)


def expert_layout_of(weight, gate_up):
    from sgl_amd_mono.kimi_k31.expert_layout import _weight

    return _weight(weight, gate_up)


def test_a_short_scale_row_is_filled_with_ones():
    weight = torch.zeros(1, 32, 192, dtype=torch.uint8)
    scale = torch.zeros(1, 32, 12, dtype=torch.uint8)
    got = expert_layout(weight, scale, False)[1]
    assert got.shape == (32, 16) and int((got == 0x7F).sum()) == 32 * 4
    assert int((got == 0).sum()) == 32 * 12


@pytest.mark.parametrize(
    "weight, scale",
    [
        (torch.zeros(1, 32, 192), torch.zeros(1, 32, 12, dtype=torch.uint8)),
        (torch.zeros(1, 40, 192, dtype=torch.uint8), torch.zeros(1, 40, 12).byte()),
    ],
)
def test_experts_that_do_not_fit_are_refused(weight, scale):
    with pytest.raises((TypeError, ValueError)):
        expert_layout(weight, scale, False)


def test_the_spec_gives_the_layout_to_an_sglang_that_has_the_field():
    has = "expert_layout" in spec.SPEC.__struct_fields__
    assert getattr(spec.SPEC, "expert_layout", None) is (expert_layout if has else None)


def test_our_own_experts_need_no_sort_support_in_aiter(monkeypatch):
    """The launch makes the sort ``gfx950.experts`` reads whatever aiter is installed; at the widths it does not serve,
    and without it, aiter still decides."""
    from sgl_amd_mono.kimi_k31 import presort

    for name in ("LAUNCH_SORT", "LAUNCH_TOPK"):
        monkeypatch.setenv(f"SGLANG_AMD_MONO_K31_WIDE_{name}", "1")
    monkeypatch.setattr(presort, "sort_kind", lambda: "sgl")
    monkeypatch.setenv("SGLANG_AMD_MONO_K31_WIDE_OPT", str(OPT_EXPERTS))
    assert [wide._launch_sort(b) for b in (12, 16, 32)] == ["sgl", "aux16", "aux16"]
    monkeypatch.setenv("SGLANG_AMD_MONO_K31_WIDE_OPT", "0")
    assert [wide._launch_sort(b) for b in (12, 16, 32)] == ["sgl", "sgl", "sgl"]
