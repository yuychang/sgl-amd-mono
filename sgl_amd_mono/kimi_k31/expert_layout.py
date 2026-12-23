# SPDX-License-Identifier: Apache-2.0
"""Kimi-K3.1's routed experts in memory, as the one-launch MoE (``gfx950.experts``) reads them.

SGLang lays the experts out once, at load, and its prefill reads the same copy through its own kernels and aiter's: this is
the layout of aiter's ``shuffle_weight_a16w4`` and ``shuffle_scale_a16w4``, byte for byte (unit tested)."""

import torch

ONE = 0x7F  # 1.0 as an e8m0 scale


def _weight(w, gate_up):
    """MXFP4 bytes [E, rows, K / 2] in 16-row tiles, a tile 1 KB a K step of 128: what a wave loads is its operand."""
    e, n, k = w.shape
    if gate_up:  # the rows are gate, then up; their tiles take turns
        tiles = w.view(e, 2, n // 32, 16, k // 64, 4, 16).permute(0, 2, 1, 4, 5, 3, 6)
    else:
        tiles = w.view(e, n // 16, 16, k // 64, 4, 16).permute(0, 1, 3, 4, 2, 5)
    return tiles.reshape(e, n, k)


def _scale(s, gate_up):
    """e8m0 scales [E, rows, K / 32]: for 32 rows (gate_up: 16 gate and 16 up) and a K step of 256, four 64 B loads.
    A K that ends inside a step is filled with 1.0."""
    s = torch.nn.functional.pad(s, (0, -s.shape[-1] % 8), value=ONE)
    e, n, k = s.shape
    if gate_up:
        words = s.view(e, 2, n // 32, 16, k // 8, 2, 4).permute(0, 2, 4, 6, 3, 5, 1)
    else:
        words = s.view(e, n // 32, 2, 16, k // 8, 2, 4).permute(0, 1, 4, 6, 3, 5, 2)
    return words.reshape(e * n, k)


def expert_layout(weight, scale, gate_up):
    """``MonoSpec.expert_layout``: a stage's experts as loaded, ``weight`` uint8 [E, rows, K / 2] and ``scale`` uint8
    [E, rows, K / 32], as (weight [E, rows, K / 2], scale [E * rows, K / 32 up to a multiple of 8]). ``gate_up``: the stage
    is gate/up (its rows gate, then up), else down."""
    if weight.dtype != torch.uint8 or scale.dtype != torch.uint8:
        raise TypeError(f"MXFP4 experts are uint8, not {weight.dtype}, {scale.dtype}")
    if weight.shape[1] % 32 or weight.shape[2] % 64:
        raise ValueError(f"experts of {tuple(weight.shape)} do not tile")
    return _weight(weight, gate_up), _scale(scale, gate_up)
