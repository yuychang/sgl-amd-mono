# SPDX-License-Identifier: Apache-2.0
"""Kimi-K3.1's routed experts in one launch: the grid, the counters and the launch arguments."""

from types import SimpleNamespace

import pytest
import torch

from sgl_amd_mono.kimi_k31 import wide
from sgl_amd_mono.kimi_k31.gfx950 import experts
from sgl_amd_mono.kimi_k31.gfx950.stages import experts as ex
from sgl_amd_mono.kimi_k31.gfx950.stages import moe_front as mf

ROWS = range(experts.MIN_ROWS, experts.MAX_ROWS + 1)


def test_grid_holds_every_tile_of_the_sort() -> None:
    """The launch has a slot for every tile of the largest sort, and a down slot's XCD is its index % 8."""
    for rows in ROWS:
        blocks = ex.max_blocks(rows, experts.TOPK)
        assert blocks == mf.sort_layout(rows, "aux16")["nblk"], rows
        slots1, workgroups = experts.grid(rows, experts.TOPK)
        assert slots1 >= blocks * ex.N1 and slots1 % ex.NXCD == 0, rows
        assert workgroups - slots1 == blocks * ex.N2, rows


def test_a_launch_leaves_the_ready_counters_at_zero() -> None:
    """A block's gate/up tiles and its down tiles' top-ups add READY_PERIOD, and no top-up can release a poll early."""
    down = [ex.READY_PERIOD - ex.N1 - (ex.N2 - 1)] + [1] * (ex.N2 - 1)
    assert ex.N1 + sum(down) == ex.READY_PERIOD
    assert all(ex.N1 + sum(down) - d >= ex.N1 for d in down)


def test_tile_order_by_rows() -> None:
    got = {rows: experts.tile_order(rows) for rows in ROWS}
    assert got[12] == got[16] == got[65] == got[128] == got[257] == (4, True)
    assert got[17] == got[32] == (4, False) and got[33] == got[64] == (2, False)
    assert got[129] == got[256] == (0, True)
    assert set(got.values()) == {(4, True), (4, False), (2, False), (0, True)}


def _moe(**cfg):
    def t(*shape):
        x = torch.empty(shape, dtype=torch.uint8, device="meta")
        x.is_shuffled = True
        return x

    config = dict(activation="situ", gemm1_alpha=4.0, gemm1_clamp_limit=25.0)
    return SimpleNamespace(
        experts=SimpleNamespace(
            w13_weight=t(ex.E, 2 * ex.INTER, ex.LAT // 2),
            w13_weight_scale=t(ex.E, 2 * ex.INTER, ex.LAT // 32),
            w2_weight=t(ex.E, ex.LAT, ex.INTER // 2),
            w2_weight_scale=t(ex.E, ex.LAT, 16),
            moe_runner_config=SimpleNamespace(**{**config, **cfg}),
        )
    )


def test_weights_that_do_not_fit_are_refused() -> None:
    assert len(experts.weights(_moe())) == 4
    with pytest.raises(ValueError, match="situ"):
        experts.weights(_moe(gemm1_clamp_limit=7.0))
    moe = _moe()
    moe.experts.w2_weight = moe.experts.w2_weight[:, :, :-1]
    with pytest.raises(ValueError, match="w2"):
        experts.weights(moe)


def test_launch_arguments() -> None:
    """Every pointer the launch reads or writes, at the bounds its tiles use."""
    rows = 24
    ly = mf.sort_layout(rows, "aux16")
    sort = wide._sort_views(torch.zeros(ly["nbytes"], dtype=torch.uint8), rows, "aux16")
    lat, out = (torch.zeros(rows, ex.LAT, dtype=torch.bfloat16) for _ in range(2))
    w = tuple(torch.zeros(1, dtype=torch.uint8) for _ in range(4))
    bufs = experts.alloc(rows, "cpu")
    a = experts.launch_args(lat, sort, w, out, bufs)
    slots1, workgroups = experts.grid(rows, experts.TOPK)
    assert a[0] == a[2] == lat.data_ptr() and a[1] == 2 * ex.LAT
    assert a[14] == out.data_ptr() and a[15] == bufs.ready.data_ptr()
    assert a[16:] == (rows, ly["nblk"], ex.INTER, ex.LAT, slots1, workgroups)
    assert bufs.inter.numel() == ly["maxp"] * ex.INTER
    assert bufs.ready.numel() == ly["nblk"] * ex.READY_STRIDE
