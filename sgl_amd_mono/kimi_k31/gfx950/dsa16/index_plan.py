# SPDX-License-Identifier: Apache-2.0
"""The two-request specialization: twice as many pages per leaf, one word per candidate."""

from sgl_amd_mono.kimi_k3.gfx950.attention.index_plan import (
    BINS,
    CAND,
    ROW_GROUP,
    SLOTS,
    IndexSplitBuild,
    leaf_pages,
)

IDX_BITS = 13  # 65 pages (4160 positions) per leaf
PAIR_WIDTH = (1 << 20) + 256


def supported(rows: int, pages: int) -> bool:
    if rows != 16 or not 1 <= pages:
        return False
    key = IndexSplitBuild(rows=rows, pages=pages)
    return key.leaf_keys < 1 << IDX_BITS and lds_words(key) * 4 <= 152 * 1024


def pair_plan(rows: int, width: int):
    """Graph admission by the full configured width, never by live device row ends."""
    if rows != 16 or not 0 < width <= PAIR_WIDTH:
        return None
    return IndexSplitBuild(rows=rows, pages=leaf_pages(PAIR_WIDTH, rows))


def hist_words(key: IndexSplitBuild) -> int:
    """A row's bins, then the indices of its keys to send (the scores stay in sk)."""
    return max(BINS, key.leaf_keys + 4)


def lds_words(key: IndexSplitBuild) -> int:
    return (
        ROW_GROUP * (key.leaf_keys + hist_words(key))
        + 2 * CAND
        + 3 * key.leaves
        + ROW_GROUP * (SLOTS + 4)
        + 64
    )
