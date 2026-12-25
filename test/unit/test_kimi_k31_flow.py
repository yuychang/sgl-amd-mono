import pytest

from sgl_amd_mono.kimi_k31 import opt, wide
from sgl_amd_mono.kimi_k31.gfx950.stages import flow, kda_wide


def test_opt_in():
    assert not flow.ENABLE & (opt.WIDE_OPT | opt.OFF_OPT)


def test_shared_offsets():
    for rank in range(8):
        offsets = 1536 + rank * 112, 2432 + rank * 448, 0
        assert flow.front_layout(offsets) == (1536, 2432, 0)
        with pytest.raises(ValueError):
            flow.front_layout((offsets[0], offsets[1] + 1, 0))


@pytest.mark.parametrize('rows', range(48, 97, 6))
def test_resident_bounds(rows):
    assert flow.output_base(rows) >= kda_wide.lds_floats(6) + 6 * 128
    if rows <= 60:
        assert flow.output_base(rows) >= kda_wide.ahead_floats(6, 2)
    assert flow.CAPACITY * 4 <= 152 * 1024
    up, inp, out, front, down = [
        tuple(map(int, dims.split(':')))
        for dims in wide.cfg_rows(rows, 6, 258016821119 | flow.ENABLE)
    ]
    assert up[1::3] == (64, 8)
    assert inp[1::3] == (128, 4)
    assert out[1::3] == (64, 2 if rows <= 64 else 1)
    assert front[1] in (96, 128) and down[1] == 64
    left = flow.PAGES - 2 * flow.ip_prefix(rows)
    assert left >= 4 * ((inp[0] + 63) // 64)
