import pytest

from sgl_amd_mono.kimi_k31.gfx950 import ahead, owner_layer


@pytest.mark.parametrize("rows", range(6, 109, 6))
def test_specialization_support(monkeypatch, rows):
    monkeypatch.setattr(ahead, "ENABLED", True)
    for word in (258016821119, 2457040076671, 33243365654399):
        receives = word == 33243365654399 and rows in (12, 18, 24, 30, 36, 42, 48, 54, 60, 66, 72, 96)
        assert owner_layer.enabled(rows, 6, word, True, False) == receives
        assert not owner_layer.enabled(rows, 6, word, False, False)
        assert not owner_layer.enabled(rows, 6, word, True, True)
        assert not owner_layer.enabled(rows, 8, word, True, False)
        assert ahead.enabled(rows, 6, word) == (word != 258016821119 and rows == 96)
        assert not ahead.enabled(rows, 8, word)


@pytest.mark.parametrize("rows", ahead.WIDTHS)
def test_load_spans(rows):
    ranks, strides, offsets = ahead.schedule(rows)
    assert len(ranks) == len(strides) == len(offsets) == 768
    for index in (*range(112, 256), *range(256 + max(128, 2 * rows), 512), *range(608, 768)):
        assert 0 <= ranks[index] < 896
        assert strides[index] in (1376256, 688128)
        length = (56 if index < 256 else 28) * 8192
        assert 0 <= offsets[index] <= strides[index] - length
