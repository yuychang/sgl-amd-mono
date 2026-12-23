# SPDX-License-Identifier: Apache-2.0
"""The split index select's plan (``index_split.py``): who scores which page, the score bins,
the messages and their sizes. Plain Python; the bin functions also take traced values.

A row's keys are cut into LEAVES leaves, a (rank, CTA) each, page p on leaf p % LEAVES. A leaf
counts its keys in BINS bins that rise with the score and sends every rank a staircase: for each
j < SLOTS the highest bin at which its count from the top reaches 2^j, with that count. For a
bin L, k(L) = the sum over the leaves of the largest staircase count at or above L is a lower
bound of the row's keys in bins >= L, and those keys number under 2 k(L): a leaf holds none, or
under twice its staircase count. L is the highest bin with k(L) >= TOPK, so the keys the leaves
then send, all in bins >= L, contain the top TOPK and number at most

    2 (TOPK - 1) + the keys in bin L.

Past CAND keys the row takes another round on finer bins of bin L alone, and on positions once
the bin is one score, which bounds its last term by a bin of 2^POS_SHIFT positions."""

import msgspec

from sgl_amd_mono.common.plan import BLOCKS, THREADS, WAVES, sel

RANKS = 8
PAGE = 64  # keys an index page
HEADS = 32
TOPK = 2048
ROW_GROUP = 2  # query rows a CTA scores
BINS = 4096
SLOTS = 12  # 2^SLOTS > a leaf's keys
COUNT_BITS = 13  # a staircase word: bin << COUNT_BITS | count
CAND = 10240  # keys a row's last step holds in LDS
INLINE = 7  # keys in a leaf's first INLINE_QUADS quads, next to their count
INLINE_QUADS = 4
STAIR_QUADS = SLOTS // 3
IDX_BITS = 12  # a key's place in its leaf: local page * PAGE + slot
POS_BITS = 21
POS_TOP = (1 << POS_BITS) - 1
POS_SHIFT = POS_BITS - 12
HALF = 1 << 31

# mode 0 bins an ordered key by sign, 31 exponents from 2^-15 and 6 mantissa bits; the scores
# outside share the end bins
B0_SHIFT = 17
B0_FIRST = 112 << 6
B0_COUNT = 31 << 6
KEY_SHIFT = 11  # a finer round cuts a bin in up to 2^11 (interior: 17 bits -> 64 apart)
M_FIRST, M_KEY, M_POS = 0, 1, 2
MAX_LEVELS = 8  # the tag's level field; a row takes at most 5 (test_kimi_k3_index_split.py)

assert WAVES % ROW_GROUP == 0 and SLOTS % 3 == 0 and BINS % THREADS == 0
assert INLINE_QUADS == 4  # key_quad
assert BINS <= 1 << (32 - COUNT_BITS - 1)


class IndexSplitBuild(msgspec.Struct, frozen=True):
    """``pages``: the most pages a leaf holds, from the served context (``leaf_pages``)."""

    rows: int = 8
    pages: int = 33
    timeline: bool = False
    fault_site: int = 0
    fault_after: int = 0
    one_store: bool = False  # a leaf's staircase with one store a bin, its slots filled down when read

    @property
    def groups(self) -> int:
        return self.rows // ROW_GROUP

    @property
    def ctas(self) -> int:
        """CTAs a row group has on a rank."""
        return BLOCKS // self.groups

    @property
    def leaves(self) -> int:
        return self.ctas * RANKS

    @property
    def leaf_keys(self) -> int:
        return self.pages * PAGE

    @property
    def entry_quads(self) -> int:
        """Quads of a leaf's keys: the inline ones, then two keys a quad; whole blocks."""
        quads = INLINE_QUADS + (self.leaf_keys - INLINE + 1) // 2
        return -(-quads // INLINE_QUADS) * INLINE_QUADS


def supported(rows: int, pages: int) -> bool:
    if rows != 8 or not 1 <= pages:
        return False
    key = IndexSplitBuild(rows=rows, pages=pages)
    return key.leaf_keys < 1 << IDX_BITS and lds_words(key) * 4 <= 152 * 1024


def leaf_pages(width: int, rows: int = 8) -> int:
    """Pages of a ``width``-key table on the leaf with the most."""
    leaves = IndexSplitBuild(rows=rows).leaves
    return -(-(-(-width // PAGE)) // leaves)


def hist_words(key: IndexSplitBuild) -> int:
    """A row's LDS words: its bins, then in their place its keys to send (two words each)."""
    return max(BINS, 2 * key.leaf_keys + 2)


def lds_words(key: IndexSplitBuild) -> int:
    return (
        ROW_GROUP * (key.leaf_keys + hist_words(key))
        + 2 * CAND
        + 3 * key.leaves
        + ROW_GROUP * (SLOTS + 4)
        + 64
    )


def region_layout(key: IndexSplitBuild) -> dict:
    """name -> (byte offset, bytes) in a rank's exchange buffer. ``stairs`` and ``keys`` are
    written by every rank, ``cut`` and ``verdict`` by this one. One copy: a rank sends round n
    only after every rank's round n - 1 was read (see ``index_split``)."""
    per_leaf = key.rows * key.leaves
    out, off = {}, 0
    for name, quads in (
        ("stairs", per_leaf * STAIR_QUADS),
        ("cut", key.rows),
        ("verdict", key.rows),
        ("keys", per_leaf * key.entry_quads),
    ):
        out[name] = (off, quads * 16)
        off += -(-quads * 16 // 256) * 256
    return out


def exchange_bytes(key: IndexSplitBuild) -> int:
    return max(o + n for o, n in region_layout(key).values())


def key_quad(entry, q, entries):
    """Where the ``keys`` region holds quad ``q`` of ``entry`` = row * leaves + leaf, one of
    ``entries``: every entry's inline quads first, then every entry's next INLINE_QUADS, ..

    An entry's quads in one run would put the inline ones, all most leaves send, 17 KB apart over
    the whole region: on MI355X the last of them then arrived 5.9 us after it was sent, not 2.1."""
    return ((q >> 2) * entries + entry) * INLINE_QUADS + (q & 3)


# ---------------------------------------------------------------- pages
def page_of(leaf, i, leaves):
    """The row's page that is leaf ``leaf``'s i-th."""
    return i * leaves + leaf


def pages_on(leaf, pages, leaves):
    """How many of a row's first ``pages`` pages leaf ``leaf`` holds."""
    return sel(pages > leaf, (pages - leaf + leaves - 1) // leaves, 0)


# ---------------------------------------------------------------- bins (u: ordered uint32 keys)
def bin_first(u):
    U = type(u)
    up = u >= U(HALF)
    mag = sel(up, u - U(HALF), U(HALF - 1) - u) >> U(B0_SHIFT)
    b = sel(mag > U(B0_FIRST), mag - U(B0_FIRST), U(0))
    b = sel(b < U(B0_COUNT - 1), b, U(B0_COUNT - 1))
    return sel(up, U(BINS // 2) + b, U(BINS // 2 - 1) - b)


def bin_key(u, lo, shift):
    """Of a key u >= lo."""
    U = type(u)
    z = (u - lo) >> shift
    return sel(z < U(BINS - 1), z, U(BINS - 1))


def bin_pos(u, lo, pos):
    """Of a key u >= lo: every score above lo in the top bin, then lo's keys, first positions
    highest."""
    U = type(u)
    z = (U(POS_TOP) - pos) >> U(POS_SHIFT)
    return sel(u > lo, U(BINS - 1), z)


def first_window(b):
    """(lowest key, shift) of the finer round on mode 0's bin ``b``."""
    U = type(b)
    up = b >= U(BINS // 2)
    m = sel(up, b - U(BINS // 2), U(BINS // 2 - 1) - b)
    low_end, high_end = m == U(0), m == U(B0_COUNT - 1)
    mag_lo = sel(low_end, U(0), (m + U(B0_FIRST)) << U(B0_SHIFT))
    mag_hi = sel(high_end, U(HALF - 1), ((m + U(B0_FIRST + 1)) << U(B0_SHIFT)) - U(1))
    lo = sel(up, U(HALF) + mag_lo, U(HALF - 1) - mag_hi)
    # the end bins span under 2^30 keys
    shift = sel(low_end | high_end, U(30 - KEY_SHIFT), U(B0_SHIFT - KEY_SHIFT))
    return lo, shift


def next_window(mode, lo, shift, b):
    """(mode, lo, shift) of the round after one whose bin L = ``b`` held too many keys."""
    U = type(lo)
    f_lo, f_shift = first_window(b)
    k_shift = sel(shift > U(KEY_SHIFT), shift - U(KEY_SHIFT), U(0))
    first = mode == U(M_FIRST)
    one_key = (mode == U(M_KEY)) & (shift == U(0))
    return (
        sel(one_key, U(M_POS), U(M_KEY)),
        sel(first, f_lo, lo + (b << shift)),
        sel(first, f_shift, k_shift),
    )
