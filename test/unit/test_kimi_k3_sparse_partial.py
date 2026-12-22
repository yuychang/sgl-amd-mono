# SPDX-License-Identifier: Apache-2.0
"""The one-launch DCP8 sparse attention on CPU: who has which heads and keys, and where the partials lie."""

import pytest

pytest.importorskip("flydsl")

from sgl_amd_mono.common.plan import BLOCKS, WAVES  # noqa: E402
from sgl_amd_mono.kimi_k3.gfx950.attention import sparse_partial as sp  # noqa: E402

ROWS = (1, 6, 8, 9, 12, 16, 17, 24, 25, 30, 32, 36, 40, 42)


@pytest.mark.parametrize("rows", ROWS)
def test_each_row_head_and_run_has_one_cta(rows):
    key = sp.SparsePartialBuild(rows=rows)
    seen = set()
    for bid in range(key.ctas):
        rest = bid // rows
        run, group = rest % key.runs, rest // key.runs
        seen |= {(bid % rows, group * 16 * key.tiles + h, run) for h in range(16 * key.tiles)}
    assert key.ctas <= BLOCKS and len(seen) == key.ctas * 16 * key.tiles == rows * sp.HEADS * key.runs


@pytest.mark.parametrize("rows", ROWS)
def test_the_pushes_and_the_merge_tasks_meet(rows):
    key = sp.SparsePartialBuild(rows=rows)
    pushers = WAVES - key.pollers
    n = WAVES * key.tiles // pushers
    items = [w - key.pollers + pushers * i for w in range(key.pollers, WAVES) for i in range(n)]
    assert sorted(items) == list(range(WAVES * key.tiles))
    pushed = []
    for bid in range(key.ctas):
        row, rest = bid % rows, bid // rows
        run, group = rest % key.runs, rest // key.runs
        for item in items:
            unit = (row * sp.TILES + group * key.tiles + item // WAVES) * WAVES + item % WAVES
            pushed += [sp.part_quad(unit, run, q, lane, key.runs) for q in range(3) for lane in range(64)]
    taken = []
    for bid in range(key.ctas):
        for wave in range(key.pollers * key.rounds):
            unit = bid + key.ctas * wave
            if unit < rows * sp.UNITS:
                taken += [sp.part_quad(unit, s, q, lane, key.runs) for s in range(key.runs) for q in range(3) for lane in range(64)]
    assert sorted(pushed) == sorted(taken) == list(range(sp.part_bytes(rows) // 16))


def test_a_wave_writes_64_columns_of_16_heads_in_whole_64_byte_pieces():
    cols = {(sp.lane_columns(lane)[0], sp.lane_columns(lane)[1] + 32 * j + e) for lane in range(64) for j in range(2) for e in range(8)}
    assert cols == {(h, c) for h in range(16) for c in range(64)}
    for j in range(2):
        for h in range(16):
            at = sorted(sp.lane_columns(lane)[1] + 32 * j for lane in range(4 * h, 4 * h + 4))
            assert at == [32 * j + 8 * i for i in range(4)]


@pytest.mark.parametrize("tiles", [1, 2, 3])
def test_the_lds_fits_a_workgroup(tiles):
    heads = 16 * tiles
    words = heads * sp.QS + sp.KEYS * sp.KS + tiles * WAVES * 256 + heads * sp.KEYS // 2 + 4 * heads + sp.KEYS + 2 * sp.TL_POINTS
    assert words * 4 <= 160 * 1024 and heads * 256 <= heads * sp.QS


def test_every_width_shares_one_buffer_and_the_counters_lie_behind_it():
    assert all(sp.part_bytes(rows) <= sp.COUNTS for rows in range(1, sp.MAX_ROWS + 1))
    assert sp.scratch_bytes() == sp.COUNTS + 4 * BLOCKS and not sp.supported(sp.MAX_ROWS + 1)


@pytest.mark.parametrize("rows", ROWS)
def test_a_share_takes_the_passes_the_docstring_says(rows):
    key = sp.SparsePartialBuild(rows=rows)
    assert -(-300 // key.pass_keys) == (1 if rows <= 24 else 2)
