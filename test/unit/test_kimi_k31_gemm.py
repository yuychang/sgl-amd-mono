# SPDX-License-Identifier: Apache-2.0
"""The stand-alone GEMMs on CPU: the tile of every row count, which operands they take, and what a launch gets."""

from types import SimpleNamespace

import pytest
import torch
from sglang.srt.layers.quantization import unquant_hip

from sgl_amd_mono.kimi_k31.gfx950 import gemm
from sgl_amd_mono.kimi_k31.gfx950.gemm import Gemms, tile_for

BF = torch.bfloat16
QKV = (1024, 7168)


@pytest.fixture
def gemms(monkeypatch):
    """A ``Gemms`` that compiles nothing and records what it launches."""
    ran = []
    monkeypatch.setattr(gemm, "compile_only", lambda launch, args: None)
    monkeypatch.setattr(gemm.tile_mod, "build", lambda tile: tile)
    monkeypatch.setattr(gemm.band_mod, "build", lambda band, m, n, k: (band, m))
    monkeypatch.setattr(gemm, "_run_compiled", lambda *a: ran.append(a))
    monkeypatch.setattr(torch.cuda, "current_stream", lambda *a: None)
    return SimpleNamespace(it=Gemms("cpu"), ran=ran)


def test_every_tile_fits_every_row_count_that_picks_it():
    for (n, k), entries in gemm.TILES.items():
        for m in range(5, max(entries) + 1):
            tile = tile_for(n, k, m)
            assert tile is not None and tile.fits(m, n, k), (n, k, m)
        assert tile_for(n, k, max(entries) + 1) is None


def test_rows_take_their_own_entry_then_sixteens_then_powers_of_two():
    entries = gemm.TILES[QKV]
    assert tile_for(*QKV, 40) is entries[40]
    assert tile_for(*QKV, 35) is entries[48]
    assert tile_for(*QKV, 5) is entries[8]
    gate_up = gemm.TILES[8448, 7168]
    assert 80 not in gate_up and tile_for(8448, 7168, 78) is gate_up[128]


def test_k_stays_in_one_piece_where_aiter_runs_triton():
    for k, rows in ((1536, range(5, 65)), (4224, range(17, 33))):
        assert all(tile_for(7168, k, m).one_piece for m in rows), k


def test_a_tile_needs_whole_k_tiles_in_every_part():
    tile = gemm.Tile(16, 32, 128, 8, 7, (1, 2, 1))
    assert tile.fits(16, 1024, 7168)
    assert not tile.fits(16, 1024, 3584)  # 4 tiles of K a part, fewer than the ring
    assert not tile.fits(16, 1024, 7168 + 64)
    assert not tile.fits(16, 1022, 7168)


def test_the_front_keeps_the_rows_of_the_fused_front(gemms):
    assert gemms.it.add([(22528, 1536), (3808, 7168)], (30, 32, 36, 96, 102)) == 5
    assert (
        22528,
        1536,
        102,
    ) not in gemms.it.launches  # hipBLASLt's, as in aiter's table


def test_strided_rows_and_a_given_output_are_used_in_place(gemms):
    gemms.it.add([(1536, 128)], (6,))
    x, w = torch.zeros(6, 6288, dtype=BF)[:, 160:288], torch.zeros(1536, 128, dtype=BF)
    out = torch.zeros(6, 1536, dtype=BF)
    assert gemms.it(x, w, out) is out
    y = gemms.it(x, w)
    assert y.shape == (6, 1536) and y.dtype == BF and y.is_contiguous()
    assert len(gemms.ran) == 2


def test_other_operands_are_sglangs(gemms):
    gemms.it.add([(1536, 128)], (6,))
    w = torch.zeros(1536, 128, dtype=BF)
    for x in (
        torch.zeros(6, 128),
        torch.zeros(7, 128, dtype=BF),
        torch.zeros(1, 6, 128, dtype=BF),
        torch.zeros(6, 132, dtype=BF)[:, :128],
        torch.zeros(6, 136, dtype=BF)[:, 4:132],
        torch.zeros(128, 6, dtype=BF).T,
    ):
        assert gemms.it(x, w) is None
    x = torch.zeros(6, 128, dtype=BF)
    assert gemms.it(x, w, torch.zeros(6, 1536)) is None
    assert gemms.it(x, w, torch.zeros(1536, 6, dtype=BF).T) is None
    assert not gemms.ran


def test_a_shape_says_once_that_it_runs_here(gemms, caplog):
    caplog.set_level("INFO", logger=gemm.__name__)
    gemms.it.add([QKV], (5, 40))
    w = torch.zeros(QKV, dtype=BF)
    for m in (5, 5, 40, 6):
        gemms.it(torch.zeros(m, QKV[1], dtype=BF), w)
    assert [r.args[0] for r in caplog.records] == [(*QKV, 5), (*QKV, 40)]


def test_split_launches_count_in_words_of_their_weight_and_split(gemms):
    gemms.it.add([QKV], (5, 40))
    a, b = (torch.zeros(QKV, dtype=BF) for _ in range(2))
    for m, w in ((5, a), (5, b), (40, a), (5, a)):
        assert gemms.it(torch.zeros(m, QKV[1], dtype=BF), w) is not None
    words = [args[4].data_ptr() for args in gemms.ran]
    assert len(set(words)) == 3 and words[0] == words[3]
    assert [args[6] for args in gemms.ran] == [7, 7, 8, 7]


def test_sglang_asks_the_plugin_first(monkeypatch):
    if gemm.refusal() is not None:
        pytest.skip("an SGLang without the hook; install refuses it")
    x, w = torch.zeros(6, 128, dtype=BF), torch.zeros(1536, 128, dtype=BF)
    answer = torch.zeros(6, 1536, dtype=BF)
    asked = []

    def plugin(x, weight, out=None):
        asked.append(out)
        return answer if out is None else out

    monkeypatch.setattr(unquant_hip, "_plugin_gemm", None)
    monkeypatch.setattr(unquant_hip, "_use_aiter", True)
    monkeypatch.setattr(unquant_hip, "_is_gfx95", True)
    unquant_hip.set_plugin_gemm(plugin)
    assert unquant_hip.a16w16_tgemm(x, w) is answer
    out = torch.zeros(6, 1536, dtype=BF)
    assert unquant_hip.a16w16_into(x, w, out) and asked == [None, out]
