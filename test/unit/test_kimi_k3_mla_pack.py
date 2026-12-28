# SPDX-License-Identifier: Apache-2.0
"""The MLA front's ``pack`` option on CPU: which CTA takes which group, and what its pointer table refuses.
The bytes it writes are compared with SGLang's own launch on a GPU."""

import dataclasses
from collections import Counter

import pytest
import torch

from sgl_amd_mono.kimi_k3.gfx950.attention import index_plan as ip
from sgl_amd_mono.kimi_k3.gfx950.attention import mla_pre as mp
from sgl_amd_mono.kimi_k3.gfx950.attention.dsa_core import DsaCoreBuild

S = 8
KEY = mp.MlaPreBuild(tokens=S, nblocks=4, qn=True, tiled=True)


def test_off_by_default_and_a_build_of_its_own():
    packed = dataclasses.replace(KEY, pack=True)
    assert not KEY.pack and packed != KEY
    assert "krdy" in mp.scratch_layout(packed) and "krdy" not in mp.scratch_layout(KEY)
    plain = DsaCoreBuild(pages=33)
    assert not plain.one_store and not plain.index.one_store
    assert DsaCoreBuild(pages=33, one_store=True).index == ip.IndexSplitBuild(
        rows=plain.index.rows, pages=33, one_store=True
    )


def test_every_group_is_taken_once():
    """``build``'s schedule under ``pack``, by CTA role."""
    q_b, pairs = Counter(), Counter()
    q_b.update(range(mp.NCTA1 - mp.G_Q))  # the stage-1 CTAs past the q groups', one each
    pairs.update(range(mp.G_Q))  # the q groups' CTAs
    for j in range(mp.NA - mp.S1_EXTRA):  # the seam CTAs without a stage-1 group
        if j < mp.PK_THREES:
            q_b.update(mp.H_SEAM0 + mp.H_SEAM * j + i for i in range(3))
        else:
            q_b[mp.H_SEAM0 + mp.H_SEAM * mp.PK_THREES + j - mp.PK_THREES] += 1
            pairs[mp.G_Q + j - mp.PK_THREES] += 1
    late = range(mp.H_N_G0, mp.H_N_G0 + mp.PK_LATE)
    pairs.update(mp.G_Q + mp.PK_SEAM + g - mp.H_N_G0 for g in late)
    assert q_b == Counter(range(mp.S2_IQ0)) and pairs == Counter(range(mp.PK_PAIRS))
    # the two CTAs that wait for whole rows, and wk's and weights_proj's, have no second group
    assert mp.PK_KEY_G0 not in late and mp.NCTA1 - 1 not in late
    assert late[-1] < mp.NCTA1 - mp.PK_SWAP


def _operands():
    u8 = lambda *shape: torch.zeros(*shape, dtype=torch.uint8)
    return dict(
        query=(u8(S, 32, 64), u8(S, 256), torch.zeros(S, 32)),
        k_norm=(torch.ones(128), torch.zeros(128)),
        loc=torch.arange(1, S + 1),
        k_pages=(u8(4, 4096), u8(4, 256)),
        kv=u8(256, mp.KV_ROW),
    )


def test_the_table_holds_the_operands_in_order():
    ops = _operands()
    table = mp.pack_table(dataclasses.replace(KEY, pack=True), **ops)
    want = (*ops["query"], *ops["k_norm"], ops["loc"], *ops["k_pages"], ops["kv"])
    assert table.tolist() == [t.data_ptr() for t in want] and len(want) == len(mp.PACK_ARGS)


@pytest.mark.parametrize(
    ("name", "bad"),
    (
        ("loc", torch.arange(1, S + 1, dtype=torch.int32)),
        ("loc", torch.arange(1, 2 * S + 1)[::2]),
        ("kv", torch.zeros(256, mp.KV_ROW + 16, dtype=torch.uint8)),
        ("k_norm", (torch.ones(128, dtype=torch.bfloat16), torch.zeros(128))),
        ("k_pages", (torch.zeros(4, 4096, dtype=torch.uint8), torch.zeros(3, 256, dtype=torch.uint8))),
    ),
)  # fmt: skip
def test_the_table_refuses_what_the_kernel_cannot_read(name, bad):
    with pytest.raises(AssertionError):
        mp.pack_table(dataclasses.replace(KEY, pack=True), **{**_operands(), name: bad})
