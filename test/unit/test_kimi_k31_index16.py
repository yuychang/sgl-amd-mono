# SPDX-License-Identifier: Apache-2.0
"""Bounds and shape decisions of the two-request selector."""

import pytest

from sgl_amd_mono.kimi_k3.gfx950.attention import index_plan as ip
from sgl_amd_mono.kimi_k31.gfx950.dsa16 import index_plan as pair


@pytest.mark.parametrize(
    "rows,width",
    [(8, 1048576), (24, 4096), (16, 0), (16, 1048833), (16, 2097152)],
)
def test_fallback(rows, width):
    assert pair.pair_plan(rows, width) is None


@pytest.mark.parametrize("width", [64, 524288, 524352, 1048704, 1048832])
def test_fixed_plan_covers_every_page(width):
    key = pair.pair_plan(16, width)
    assert key == ip.IndexSplitBuild(rows=16, pages=65)
    assert key.leaves == 256 and key.ctas == 32
    pages = width // ip.PAGE
    order = []
    for leaf in range(key.leaves):
        count = ip.pages_on(leaf, pages, key.leaves)
        assert count <= key.pages
        order.extend(ip.page_of(leaf, i, key.leaves) for i in range(count))
    assert sorted(order) == list(range(pages))


def test_last_leaf_and_exchange_limits():
    key = pair.pair_plan(16, pair.PAIR_WIDTH)
    assert pair.supported(key.rows, key.pages)
    assert key.leaf_keys == 4160 < 1 << min(ip.COUNT_BITS, pair.IDX_BITS)
    assert pair.hist_words(key) >= key.leaf_keys + 4
    assert pair.lds_words(key) * 4 <= 152 * 1024
    assert key.leaves * key.leaf_keys < ip.POS_TOP
    assert ip.exchange_bytes(key) < 1 << 31
    assert not pair.supported(8, 65)
    assert not pair.supported(16, 0)
    assert not pair.supported(16, 128)
    # The staircase needs to bound reaching top-k, not the entire 4160-key leaf.
    assert 1 << (ip.SLOTS - 1) >= ip.TOPK
