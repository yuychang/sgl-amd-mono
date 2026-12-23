# SPDX-License-Identifier: Apache-2.0
"""The resident KDA run's host side: its operand table and what it refuses."""

import msgspec
import pytest
import torch

from sgl_amd_mono.kimi_k3.gfx950 import kda_layer as one
from sgl_amd_mono.kimi_k3.gfx950 import kda_run as kr
from sgl_amd_mono.kimi_k3.gfx950 import layer as k2
from sgl_amd_mono.kimi_k3.gfx950.attention import kda
from sgl_amd_mono.kimi_k3.gfx950.stages.dims import HD, HIDDEN, NH, PROJ

BF = torch.bfloat16


def key(layers=2, write=False, **kw):
    a = kda.KdaPreBuild(
        tokens=8, qlen=8, nblocks=3, delta=False, state_len=11, ring=True, wfmt=kda.W_BF16_TILED,
        write_idx=3 if write else -1,
    )  # fmt: skip
    b = k2.K2Build(tokens=8, nblocks=3 + write, reset=write, guint=True, opt=k2.K2_OPT)
    return kr.KdaRunBuild(k1=a, k2=b, layers=layers, **kw)


def fake_layer():
    """Operands of the right shapes; the weights' contents are never read here."""
    k1 = {n: torch.zeros(4) for n in ("ares_nw", "ares_qk", "in_nw", "w_fb", "conv_w", "a_log", "dt_bias", "on_w")}
    k1 |= dict(
        w_in=torch.zeros(kda.NPROJ, HIDDEN, dtype=BF), w_in_scale=None, w_in_fab=None,
        conv_state=torch.zeros(1, 3 * PROJ, 11, dtype=BF), rstate=torch.zeros(1, NH, HD, HD),
        st_idx=torch.zeros(1, 8, dtype=torch.int32), num_acc=torch.ones(1, dtype=torch.int32),
        ring=tuple(torch.zeros(1, NH, 16, *t, dtype=d) for t, d in (((HD,), BF), ((HD,), BF), ((HD,), torch.float32), ((), torch.float32))),
    )  # fmt: skip
    b = {n: torch.zeros(4) for n in kr.K2_PTRS if n not in ("prefix_in", "prefix", "out", "w_o")}
    return k1, b | {"w_o": torch.zeros(HIDDEN, PROJ, dtype=BF)}


def test_fields_have_one_place_each():
    assert len(set(kr.FIELDS)) == len(kr.FIELDS) and kr.ROW == 8 * len(kr.FIELDS)


@pytest.mark.parametrize("n", [2, 3])
def test_table_chains_the_stream(n):
    layers = [fake_layer() for _ in range(n)]
    stream, out = torch.zeros(8, HIDDEN, dtype=BF), torch.zeros(8, HIDDEN, dtype=BF)
    pair = [torch.zeros(8, HIDDEN, dtype=BF) for _ in range(2)]
    blocks = torch.zeros(8, 8, HIDDEN, dtype=BF)
    t = kr.run_table(key(n), layers, stream=stream, prefixes=pair, blocks=blocks, out=out)
    at = lambda i, name: int(t[i, kr.FIELDS.index(name)])  # noqa: E731
    for i in range(n):
        # K1 and K2 of a layer read one stream; a later layer's is completed where the last one left its prefix
        came = stream if i == 0 else pair[(i - 1) % 2]
        assert at(i, "k_prefix") == at(i, "prefix_in") == came.data_ptr()
        assert at(i, "prefix") == pair[i % 2].data_ptr() != at(i, "prefix_in")
        assert at(i, "w_in") == layers[i][0]["w_in"].data_ptr() and at(i, "w_o") == layers[i][1]["w_o"].data_ptr()
        assert at(i, "ring_g") == layers[i][0]["ring"][2].data_ptr() and at(i, "w_ins") == 0
        assert (at(i, "blk_sm"), at(i, "blk_sr")) == (blocks.stride(0), blocks.stride(1))


def test_refuses_what_it_cannot_run():
    assert kr.supported(key()) and kr.supported(key(3, hold=True))
    assert not kr.supported(key(1)) and not kr.supported(key(write=True)) and not kr.supported(key(seam="rows"))
    no_reduce = msgspec.structs.replace(key(), k2=msgspec.structs.replace(key().k2, reduce=False))
    assert not kr.supported(no_reduce)


def test_a_seam_names_its_duties():
    for seam in kr.SEAMS.values():
        assert 0 < seam.flags <= seam.ctas and all(callable(getattr(seam, f)) for f in ("attention", "attention_deferred", "mlp"))
    assert kr.SEAMS["columns"] is k2.seam_of(k2.K2_OPT) and kr.SEAMS["quarters"] is k2.seam_of(k2.K2_OPT | k2.OPT_QUARTERS)


@pytest.mark.parametrize("seam", kr.SEAMS.values())
def test_early_in_proj_covers_every_row_group_off_the_seam(seam):
    held = [2 * (b - seam.ctas) + j for b in range(seam.ctas, kr.BLOCKS) for j in range(2) if 2 * (b - seam.ctas) < kda.GEMV_TASKS]
    assert sorted(g for g in held if g < kda.GEMV_TASKS) == list(range(kda.GEMV_TASKS))
    assert kr.supported(key(ahead=6)) and not kr.supported(key(ahead=kda.PER_WAVE + 1))


# ---------------------------------------------------------------- a run that starts with a DSA layer's K2
def headed(writes=False, **kw):
    k = key(4)
    k2_key = msgspec.structs.replace(k.k2, opt=k.k2.opt | k2.OPT_QUARTERS)
    return msgspec.structs.replace(k, **(dict(k2=k2_key, head=True, writes=writes, x_direct=True, loads_done=True) | kw))


def test_headed_runs_keep_the_seams_c1_ships():
    assert kr.supported(headed()) and kr.supported(headed(writes=True))
    assert not kr.supported(headed(k2=key(4).k2))  # K2's seam has four CTAs a row
    assert not kr.supported(headed(seam="quarters")) and not kr.supported(headed(ahead=6)) and not kr.supported(headed(hold=True))
    assert not kr.supported(msgspec.structs.replace(key(4), writes=True))  # a bank write only behind a DSA layer
    shallow = kda.KdaPreBuild(tokens=8, qlen=8, nblocks=1, delta=False, state_len=11, ring=True, wfmt=kda.W_BF16_TILED)
    assert not kr.supported(headed(writes=True, k1=shallow, k2=msgspec.structs.replace(headed().k2, nblocks=1)))


def test_headed_table_holds_nothing_of_a_step():
    layers = [(None, fake_layer()[1]), *(fake_layer() for _ in range(3))]
    pair = [torch.zeros(8, HIDDEN, dtype=BF) for _ in range(2)]
    blocks = torch.zeros(8, 8, HIDDEN, dtype=BF)
    rows = kr.table_rows(headed(), layers, prefixes=pair, blocks=blocks)
    at = lambda i, name: rows[i][kr.FIELDS.index(name)]  # noqa: E731
    assert all(at(i, "blocks") == at(i, "out") == at(i, "st_idx") == 0 for i in range(4))
    assert at(0, "k_prefix") == at(0, "prefix_in") == at(0, "w_in") == at(0, "ring_k") == 0
    for i in range(4):
        assert at(i, "prefix") == pair[i % 2].data_ptr() and at(i, "w_o") == layers[i][1]["w_o"].data_ptr()
        assert (at(i, "blk_sm"), at(i, "blk_sr")) == (blocks.stride(0), blocks.stride(1))
    for i in range(1, 4):
        assert at(i, "k_prefix") == pair[(i - 1) % 2].data_ptr() and at(i, "st_stride") == 8
        assert at(i, "num_acc") == layers[i][0]["num_acc"].data_ptr()


def test_the_kernel_takes_its_arguments_in_the_readers_order():
    from sgl_amd_mono.common.ops import KernArgs

    offs = KernArgs([(n, 8) for n in ("epoch", "scratch", "peers", "table", "tl", *kr.GIVEN)] + [("rank", 4), ("layer", 4)]).offs
    source = __import__("inspect").getsource(kr.build)
    names = source[source.index("def kda_run(") :].split(")", 1)[0].replace("\n", " ").split("(", 1)[1]
    assert [a.split(":")[0].strip() for a in names.split(",") if ":" in a] == list(offs)
