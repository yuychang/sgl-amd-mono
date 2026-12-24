# SPDX-License-Identifier: Apache-2.0
"""Kimi-K3.1 wide launches: the option word a server runs."""

from types import SimpleNamespace

import torch

from sgl_amd_mono.kimi_k31 import opt, wide


def test_default_option_word_is_every_bit(monkeypatch) -> None:
    """A server runs every option bit but ``OFF_OPT``'s unless ``SGLANG_AMD_MONO_K31_WIDE_OPT`` gives another word
    (0: none)."""
    bits = [
        v
        for k, v in vars(opt).items()
        if k.startswith("OPT_") and k != "OPT_SMALL_ROWS"
    ]
    assert all(v > 0 and v & (v - 1) == 0 for v in bits) and len(set(bits)) == len(bits)
    assert sum(bits) == opt.WIDE_OPT | opt.OFF_OPT and not opt.WIDE_OPT & opt.OFF_OPT
    monkeypatch.delenv(name="SGLANG_AMD_MONO_K31_WIDE_OPT", raising=False)
    assert wide._layer_opt() == opt.WIDE_OPT
    monkeypatch.setenv(name="SGLANG_AMD_MONO_K31_WIDE_OPT", value="0")
    assert wide._layer_opt() == 0


def test_default_option_word_tiles_meet_the_tile_constraints() -> None:
    """The default word's tile configs differ from option word 0's only in stages the tile-config bits name, and
    cover the bucket at every row count."""
    top = max(wide.SUPPORTED_L) * wide.REQ_BUCKETS[-1]
    for b in range(wide.NARROW + 1, top + 1):
        for c0, c1 in zip(wide._row_cfgs(b), wide._row_cfgs(b, opt.WIDE_OPT)):
            bm0, bn0, _, _, ks0 = (int(v) for v in c0.split(":"))
            bm1, bn1, wm, wn, ks1 = (int(v) for v in c1.split(":"))
            assert ks1 == ks0 and wm * wn == 8, (b, c0, c1)
            assert -(-b // bm1) == -(-b // bm0), (b, c0, c1)
            assert bm1 % (16 * wm) == 0 and bn1 % (16 * wn) == 0, (b, c1)


def _inp(b, L):
    from sgl_amd_mono.kimi_k31.gfx950.chain import Gemm

    return Gemm(*(int(v) for v in wide.cfg_rows(b, L)[1].split(":")))


def test_tiled_in_proj_only_where_its_operands_fit() -> None:
    """OPT_IP_REG reads the tiled copy in buckets of up to ``USE_ROWS`` rows with a bf16 in_proj, and nowhere without
    the bit; x and the operands that wait in LDS leave room for the CTA's other 3 KB."""
    from sgl_amd_mono.kimi_k3.gfx950.stages import wfmt
    from sgl_amd_mono.kimi_k31.gfx950 import layer as lay
    from sgl_amd_mono.kimi_k31.gfx950.stages import ip_reg

    assert ip_reg.USE_ROWS <= ip_reg.MAX_ROWS
    for L in wide.SUPPORTED_L:
        for b in wide.buckets(L):
            inp = _inp(b, L)
            on = lay.in_proj_tiled(b, L, inp, wfmt.BF16, opt.OPT_IP_REG)
            # no bucket with more heads than CTAs: its build takes OPT_HEADS_EARLY's row-major half tiles
            assert on == (b <= ip_reg.USE_ROWS and b // L * 12 <= 256), (b, L)
            if on:
                kt = 7168 // inp.ks
                assert inp.bm >= b and kt == 256 * ip_reg.XR and kt % 128 == 0
                assert 4 * sum(ip_reg.lds_words(b, inp.bm, kt)) <= (160 - 3) << 10, b
            assert not lay.in_proj_tiled(b, L, inp, wfmt.BF16, opt.WIDE_OPT)
            assert not lay.in_proj_tiled(b, L, inp, wfmt.FP8, opt.OPT_IP_REG)


def test_head_split_gives_every_part_a_cta() -> None:
    from sgl_amd_mono.common.plan import BLOCKS
    from sgl_amd_mono.kimi_k31.gfx950 import layer as lay

    both = opt.OPT_HEAD_SPLIT2 | opt.OPT_HEAD_SPLIT4
    for L in wide.SUPPORTED_L:
        for b in wide.buckets(L):
            r = b // L
            assert lay.head_split(b, L, opt.WIDE_OPT) == 1
            s = lay.head_split(b, L, both)
            assert r * 12 * s <= BLOCKS or s == 1
            assert s == (4 if r <= 5 else 2 if r <= 10 else 1), (r, L)


def test_wide_hands_each_bucket_its_in_proj(monkeypatch) -> None:
    """A bucket whose build reads tiles gets the tiled copy, the others SGLang's weight; K1's copy is taken over."""
    from sgl_amd_mono.kimi_k3.gfx950.stages import wfmt

    monkeypatch.setenv(
        name="SGLANG_AMD_MONO_K31_WIDE_OPT", value=str(opt.WIDE_OPT | opt.OPT_IP_REG)
    )
    row_major, tiles = torch.zeros(1), torch.ones(1)
    pk = SimpleNamespace(w=dict(w_ip=row_major), w_ip_tiled=tiles, ip_fmt=wfmt.BF16)
    w = object.__new__(wide.Wide)
    w.L = 8
    assert w._in_proj(pk, 16) is tiles and w._in_proj(pk, 48) is tiles
    assert w._in_proj(pk, 56) is row_major and w._in_proj(pk, 192) is row_major
    monkeypatch.delenv(name="SGLANG_AMD_MONO_K31_WIDE_OPT")
    assert w._in_proj(pk, 16) is row_major

    n, k = 32, 128
    weight = torch.randn(n, k).to(torch.bfloat16)
    own = (wfmt.BF16_TILED, wfmt.tile_bf16(weight), None, None, None)
    attn = SimpleNamespace(_sgl_amd_mono_k1_tiled=own)
    assert wide._tiled_in_proj(attn, weight) is own[1]


def test_block_write_launch_gathers_its_bank_row(monkeypatch) -> None:
    """OPT_BANK_ROW: a block-write launch makes the prefix capture, unless DSpark already asks for one there."""
    w = object.__new__(wide.Wide)
    pk = SimpleNamespace(i=12, nvb=1, write=True, t1=True)

    def capture(pk, captures, stream="prefix"):
        return w._variant(pk, captures=captures, capture_stream=stream)["capture"]

    monkeypatch.setenv(
        name="SGLANG_AMD_MONO_K31_WIDE_OPT", value=str(opt.WIDE_OPT | opt.OPT_BANK_ROW)
    )
    assert capture(pk, set()) == "prefix" and capture(pk, {11}) == "prefix"
    assert capture(pk, {11}, "attn_res") == "attn_res"
    assert capture(SimpleNamespace(**{**vars(pk), "write": False}), set()) is False
    monkeypatch.delenv(name="SGLANG_AMD_MONO_K31_WIDE_OPT")
    assert capture(pk, set()) is False


def test_front_weights_wait_in_registers_only_where_the_front_has_its_own_ctas() -> None:
    """OPT_FRONT_REG's stage takes tasks of 28 MFMAs a wave on tiles of whole 16-column waves, in the buckets whose
    front runs on CTAs without a row of the seam; its x leaves room for the CTA's other 3 KB in each of them."""
    from sgl_amd_mono.kimi_k31.gfx950.chain import Gemm
    from sgl_amd_mono.kimi_k31.gfx950.stages import front_reg
    from sgl_amd_mono.kimi_k31.gfx950.stages import moe_front as mf

    word = opt.WIDE_OPT | opt.OPT_FRONT_REG
    on, off = set(), set()
    for L in (6, 8):
        for b in wide.buckets(L):
            gf, gs = (Gemm(*map(int, c.split(":"))) for c in wide.cfg_rows(b, L, word)[3:])
            n_s = -(-b // gs.bm) * -(-7168 // gs.bn)
            router = mf.tail_mode(word, b, "aux16", gf, mf.NF, n_s) == 3
            rbn = mf.ROUTER_TILE[gf.bm][0] if router else gf.bn
            tm, kt = -(-b // gf.bm), 7168 // gf.ks
            n_f = tm * mf.front_tiles(gf.bn, rbn if router else None)["tnf"] * gf.ks
            if front_reg.applies(b, tm, n_f, kt, (gf.bn, rbn)):
                on.add(b)
                assert front_reg.lds_words(b, gf.bm, kt) * 4 <= 163840 - 3072, (b, L)
            else:
                off.add(b)
    assert {12, 16, 18, 24, 30, 32, 36, 48, 54, 66, 96} <= on and max(on) <= 96
    assert {60, 64, 102, 126} <= off
