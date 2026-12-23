# SPDX-License-Identifier: Apache-2.0
"""The four-CTAs-a-row AttnRes seam on CPU: where its scalars and partials lie, who runs o_proj beside
it, and which builds take it."""

import msgspec
import pytest

pytest.importorskip("flydsl")

from sgl_amd_mono.common.plan import BLOCKS, THREADS  # noqa: E402
from sgl_amd_mono.common.sync import sent_ix  # noqa: E402
from sgl_amd_mono.kimi_k3 import MAX_BLOCKS, MAX_ROWS  # noqa: E402
from sgl_amd_mono.kimi_k3.gfx950 import kda_layer as kl  # noqa: E402
from sgl_amd_mono.kimi_k3.gfx950 import kda_run as kr  # noqa: E402
from sgl_amd_mono.kimi_k3.gfx950 import layer as k2  # noqa: E402
from sgl_amd_mono.kimi_k3.gfx950.attention import kda  # noqa: E402
from sgl_amd_mono.kimi_k3.gfx950.stages import oproj  # noqa: E402
from sgl_amd_mono.kimi_k3.gfx950.stages import quarter_seam as qs  # noqa: E402
from sgl_amd_mono.kimi_k3.gfx950.stages.dims import HIDDEN, NA  # noqa: E402

QUARTERS, ROWS_TOO = k2.K2_OPT | k2.OPT_QUARTERS, k2.K2_OPT | k2.OPT_SEAMS


def keys(opt, nblocks=3, write=False, rows=8):
    a = kda.KdaPreBuild(
        tokens=rows, qlen=rows, nblocks=nblocks, delta=False, state_len=rows + kda.CONV_W - 1, ring=True,
        write_idx=nblocks if write else -1,
    )  # fmt: skip
    return a, k2.K2Build(tokens=rows, nblocks=nblocks + write, reset=write, opt=opt, guint=True)


@pytest.mark.parametrize("nb", range(MAX_BLOCKS + 1))
def test_each_scalar_has_a_place_and_the_snapshots_come_first(nb):
    early, n = qs.scalars(nb)
    bank = [qs.gram_at(nb, r, s) for s in range(nb) for r in range(s + 1)] + [qs.dot_at(nb, s) for s in range(nb)]
    prefix = [qs.gram_at(nb, r, nb) for r in range(nb + 1)] + [qs.dot_at(nb, nb)]
    assert sorted(bank) == list(range(early)) and sorted(prefix) == list(range(early, n))
    # wave 7 puts a round, waves 0 .. 3 poll the four CTAs' and the region is the one ``seam`` has
    assert n <= 64 and qs.PARTS * n <= THREADS // 2
    pairs = k2.scratch_layout(k2.K2Build(tokens=MAX_ROWS, nblocks=max(nb, 1)))["part"][1] // 8
    assert MAX_ROWS * qs.PARTS * n <= pairs


@pytest.mark.parametrize("rows", [1, 6, 8])
@pytest.mark.parametrize("whole_rows", [False, True])
def test_the_partials_are_read_and_rearmed_once_each(rows, whole_rows):
    c = {"S": rows, "ar_rows": whole_rows}
    words = qs.TP * rows * HIDDEN // 2
    pushed = {oproj.ar_ix(c, p, col, t) for p in range(qs.TP) for t in range(rows) for col in range(0, HIDDEN, 2)}
    assert pushed == set(range(words))
    taken, armed = [], []
    for t in range(rows):
        for q in range(qs.PARTS):
            for src in range(qs.TP):
                taken += [oproj.ar_ix(c, src, q * qs.Q_COLS + 4 * i, t) + j for i in range(qs.Q_THREADS) for j in range(2)]
                armed += [oproj.ar_ix(c, src, q * qs.Q_COLS + 8 * i, t) + j for i in range(qs.Q_COLS // 8) for j in range(4)]
    assert sorted(taken) == sorted(armed) == list(range(words))
    if not whole_rows:
        assert oproj.ar_ix(c, 3, 130, rows - 1) == sent_ix(3, 130, rows - 1, rows, HIDDEN)


def test_o_proj_runs_whole_on_the_ctas_the_seam_leaves():
    n = BLOCKS - qs.CTAS
    tasks = [gi + n * j for gi in range(n) for j in range(k2.O_ROUNDS)]
    assert sorted(tasks) == list(range(oproj.OTASKS))
    # the router's and the latent's CTAs, and every stage that runs on a seam CTA after it, keep their place
    assert k2.H0 + MAX_ROWS <= qs.CTAS <= NA <= k2.E0


@pytest.mark.parametrize("write", [False, True])
@pytest.mark.parametrize("opt", [QUARTERS, ROWS_TOO, QUARTERS | k2.OPT_ROUTE8 | k2.OPT_TABLE_FIRST])
def test_the_merged_launch_takes_it_from_k2s_options(write, opt):
    a, b = keys(opt, write=write)
    assert kl.supported(a, b) and k2.seam_of(b.opt) is qs.QuarterSeam
    stock = msgspec.structs.replace(b, opt=k2.K2_OPT)
    assert kl.supported(a, stock) and k2.seam_of(stock.opt) is not qs.QuarterSeam


def test_whole_row_partials_need_this_seam():
    a, b = keys(k2.K2_OPT | k2.OPT_AR_ROWS)
    assert not kl.supported(a, b)
    with pytest.raises(AssertionError):
        k2.build(b)
    assert not k2.K2_OPT & k2.OPT_SEAMS


def test_a_resident_run_and_k2s_options_agree_on_the_seam():
    def run(opt, seam, **kw):
        a, b = keys(opt)
        return kr.supported(kr.KdaRunBuild(k1=a, k2=b, seam=seam, **kw))

    assert run(QUARTERS, "quarters", ahead=6) and run(k2.K2_OPT, "quarters") and run(k2.K2_OPT, "columns", hold=True)
    assert not run(QUARTERS, "columns") and not run(QUARTERS, "quarters", hold=True)
