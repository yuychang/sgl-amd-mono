# SPDX-License-Identifier: Apache-2.0
"""The split index select's plan: its leaves, its bins and the bound on what a round sends,
which is what makes the top 2048 exact and lets a row's candidates fit one CTA."""

from types import SimpleNamespace

import numpy as np
import pytest

from sgl_amd_mono.kimi_k3.gfx950.attention import index_plan as ip

SERVED_WIDTH = 1048576 + 8 * 64  # K3.1's context, with the page table's slack
KEY = ip.IndexSplitBuild(pages=ip.leaf_pages(SERVED_WIDTH))


@pytest.mark.parametrize("pages", [1, 511, 512, 513, 5077, 16392])
def test_every_page_has_one_leaf_and_each_leaf_holds_its_count(pages):
    seen = [
        ip.page_of(leaf, i, KEY.leaves)
        for leaf in range(KEY.leaves)
        for i in range(ip.pages_on(leaf, pages, KEY.leaves))
    ]
    assert sorted(seen) == list(range(pages))
    assert (
        max(ip.pages_on(leaf, pages, KEY.leaves) for leaf in range(KEY.leaves))
        <= KEY.pages
    )


def test_the_served_shape_fits_the_words_that_carry_it():
    assert KEY.leaves == 512 and ip.supported(KEY.rows, KEY.pages)
    assert ip.lds_words(KEY) * 4 <= 160 * 1024
    # a leaf's count in a staircase word, a place in 12 bits, a position under POS_TOP
    assert KEY.leaf_keys < min(1 << ip.COUNT_BITS, 1 << ip.SLOTS, 1 << ip.IDX_BITS)
    assert KEY.pages * KEY.leaves * ip.PAGE <= ip.POS_TOP
    # the widest offset of a 32-bit buffer load
    assert ip.exchange_bytes(KEY) < 1 << 31
    spans = sorted(ip.region_layout(KEY).values())
    assert all(o + n <= p for (o, n), (p, _) in zip(spans, spans[1:]))


def test_every_key_quad_has_its_own_place_and_the_inline_ones_lie_together():
    entries = KEY.rows * KEY.leaves
    e, q = np.meshgrid(np.arange(entries), np.arange(KEY.entry_quads), indexing="ij")
    at = ip.key_quad(e, q, entries)
    assert np.array_equal(np.sort(at, axis=None), np.arange(at.size))
    assert at.size * 16 == ip.region_layout(KEY)["keys"][1]
    assert at[:, : ip.INLINE_QUADS].max() == entries * ip.INLINE_QUADS - 1


@pytest.mark.parametrize("rows, pages", [(4, 33), (16, 33), (8, 0), (8, 64)])
def test_other_shapes_are_refused(rows, pages):
    assert not ip.supported(rows, pages)


def _first_bins(u):
    up = u >= ip.HALF
    mag = np.where(up, u - ip.HALF, ip.HALF - 1 - u) >> ip.B0_SHIFT
    b = np.clip(mag - ip.B0_FIRST, 0, ip.B0_COUNT - 1)
    return np.where(up, ip.BINS // 2 + b, ip.BINS // 2 - 1 - b)


def test_first_bins_rise_with_the_key_and_their_windows_hold_them():
    rng = np.random.default_rng(0)
    u = np.sort(rng.integers(0, 1 << 32, 20000))
    b = _first_bins(u)
    assert (np.diff(b) >= 0).all() and b.min() >= 0 and b.max() < ip.BINS
    for k in range(0, len(u), 97):
        assert ip.bin_first(int(u[k])) == b[k]
        lo, shift = ip.first_window(int(b[k]))
        # the next round's bins cover bin b[k] from its lowest key, below the shared top bin
        assert lo <= u[k] and (int(u[k]) - lo) >> shift < 1 << ip.KEY_SHIFT
        assert lo == 0 or ip.bin_first(lo - 1) < b[k] == ip.bin_first(lo)


def _bins(u, pos, win):
    mode, lo, shift = win
    if mode == ip.M_FIRST:
        return _first_bins(u)
    z = u - lo
    b = np.minimum(z >> shift, ip.BINS - 1)
    if mode == ip.M_POS:
        b = np.where(z > 0, ip.BINS - 1, (ip.POS_TOP - pos) >> ip.POS_SHIFT)
    return np.where(z < 0, -1, b)


def _staircase(b):
    down = np.bincount(b[b >= 0], minlength=ip.BINS)[::-1].cumsum()
    at = np.searchsorted(down, 1 << np.arange(ip.SLOTS))
    reached = at < ip.BINS
    return (
        np.where(reached, ip.BINS - 1 - at, 0),
        np.where(reached, down[np.minimum(at, ip.BINS - 1)], down[-1]),
    )


def _round(b, leaf):
    """(bin L, the keys in bins >= L), as the heads and leaves find them."""
    weight = np.zeros(ip.BINS, dtype=np.int64)
    for q in range(KEY.leaves):
        bins, counts = _staircase(b[leaf == q])
        np.add.at(weight, bins, np.diff(counts, prepend=0))
    at = np.searchsorted(weight[::-1].cumsum(), ip.TOPK)
    cut = ip.BINS - 1 - at if at < ip.BINS else 0
    return cut, np.nonzero(b >= cut)[0]


def _scores(kind, n):
    rng = np.random.default_rng(n)
    page = np.arange(n) // ip.PAGE
    return {
        "normal": lambda: 10 * rng.standard_normal(n),
        "one bin": lambda: 1 + rng.integers(0, 40, n) * 2.0**-23,
        "few values": lambda: rng.integers(0, 3, n),
        "zeros": lambda: np.zeros(n),
        "tiny": lambda: rng.random(n) * 1e-7,
        "negative": lambda: -np.exp(3 * rng.standard_normal(n)),
        "one leaf": lambda: rng.random(n) + 50 * (page % KEY.leaves == 7),
    }[kind]().astype(np.float32)


@pytest.mark.parametrize("n", [2049, 90_000])
@pytest.mark.parametrize(
    "kind",
    ["normal", "one bin", "few values", "zeros", "tiny", "negative", "one leaf"],
)
def test_a_round_sends_the_top_keys_and_at_most_its_bound(kind, n):
    x = _scores(kind, n)
    bits = x.view(np.uint32).astype(np.int64)
    u = np.where(bits >= ip.HALF, (1 << 32) - 1 - bits, bits + ip.HALF)
    pos = np.arange(n)
    leaf = pos // ip.PAGE % KEY.leaves
    top = np.lexsort((pos, -u))[: ip.TOPK]
    win = (ip.M_FIRST, 0, 0)
    for _ in range(ip.MAX_LEVELS):
        b = _bins(u, pos, win)
        cut, sent = _round(b, leaf)
        assert len(np.setdiff1d(top, sent)) == 0
        assert len(sent) <= 2 * (ip.TOPK - 1) + np.count_nonzero(b == cut)
        if len(sent) <= ip.CAND:
            return
        win = ip.next_window(*win, int(cut))
    pytest.fail(f"{kind}: {ip.MAX_LEVELS} rounds")


def _layer(lanes, **kw):
    indexer = dict(
        _fp4_topk=lanes, n_heads=ip.HEADS, num_init_tokens=0, num_local_tokens=0
    )
    return SimpleNamespace(
        self_attn=SimpleNamespace(indexer=SimpleNamespace(**{**indexer, **kw}))
    )


def _refusal(monkeypatch, layers, rows=8, source='"_mono_topk"'):
    from sgl_amd_mono.kimi_k3.gfx950.attention import index_split_host as host

    monkeypatch.setattr(host.inspect, "getsource", lambda _: source)
    return host.refusal(layers, rows)


def test_the_split_select_is_refused_where_sglang_would_not_run_its_own(monkeypatch):
    lanes = SimpleNamespace(max_cols=SERVED_WIDTH)
    assert _refusal(monkeypatch, [_layer(lanes)] * 24) is None
    # an SGLang without the hook would leave the attribute unread and run its own top-k
    assert "takes no plugin" in _refusal(monkeypatch, [_layer(lanes)], source="")
    assert "is off" in _refusal(monkeypatch, [_layer(None)])
    assert "is off" in _refusal(monkeypatch, [_layer(lanes), _layer(None)])
    assert "no DSA layer" in _refusal(monkeypatch, [])
    assert "not a built shape" in _refusal(monkeypatch, [_layer(lanes)], rows=16)
    assert "tokens" in _refusal(monkeypatch, [_layer(lanes, num_local_tokens=4)])


def test_one_ranks_refusal_is_every_ranks(monkeypatch):
    from sgl_amd_mono.kimi_k3.gfx950.attention import index_split_host as host

    def gather(out, mine, group):
        out[:] = [mine] * 5 + ["no selector on rank 5"] + [mine] * 2

    monkeypatch.setattr(host, "refusal", lambda *_: None)
    monkeypatch.setattr(host.dist, "get_world_size", lambda _: 8)
    monkeypatch.setattr(host.dist, "all_gather_object", gather)
    assert host.agreed_refusal([], 8, None) == "no selector on rank 5"
