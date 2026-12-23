# SPDX-License-Identifier: Apache-2.0
"""The merged KDA layer launch (``kimi_k3/gfx950/kda_layer.py``) on CPU: its o_proj
placement, its CORE hand-off, its scratch, which builds it takes and which layers the
forward gives it."""

import dataclasses
import sys
from types import SimpleNamespace

import msgspec
import pytest

pytest.importorskip("flydsl")

from sgl_amd_mono.kimi_k3 import MAX_BLOCKS, MAX_ROWS  # noqa: E402
from sgl_amd_mono.kimi_k3.gfx950 import kda_layer as kl  # noqa: E402
from sgl_amd_mono.kimi_k3.gfx950 import layer as k2  # noqa: E402
from sgl_amd_mono.kimi_k3.gfx950.attention import kda  # noqa: E402
from sgl_amd_mono.kimi_k3.gfx950.stages import moe, oproj  # noqa: E402


def _keys(nblocks=3, write=False, rows=8):
    k1 = kda.KdaPreBuild(
        tokens=rows, qlen=rows, nblocks=nblocks, delta=False,
        state_len=rows + kda.CONV_W - 1, ring=True, write_idx=nblocks if write else -1,
    )  # fmt: skip
    return k1, k2.K2Build(
        tokens=rows, nblocks=nblocks + write, reset=write, opt=k2.K2_OPT, guint=True
    )


def test_every_o_proj_task_runs_once_and_the_critical_ctas_take_the_fewest():
    tasks = {
        bid: [
            t
            for j in range(kl.O_ROUNDS)
            if (t := kl.oproj_first(bid) + kl.O_N * j) < oproj.OTASKS
        ]
        for bid in range(kl.O0, kl.O1)
    }
    assert sorted(t for ts in tasks.values() for t in ts) == list(range(oproj.OTASKS))
    assert {len(ts) for ts in tasks.values()} == {2, 3}
    routers_and_latents = range(k2.E0, kl.E_END)
    assert all(b in routers_and_latents for b, ts in tasks.items() if len(ts) == 2)


def test_core_is_written_once_and_the_gate_word_is_each_tasks_last():
    # what kda._norm_put_core puts: a pair a (token, two adjacent channels)
    writes = {
        (t, task, e): kl.core_elem(t, task, e) // 2
        for t in range(MAX_ROWS)
        for task in range(kl.KDA_TASKS)
        for e in range(0, kda.VCH, 2)
    }
    pairs = MAX_ROWS * kda.PROJ // 2
    assert sorted(writes.values()) == list(range(pairs))
    gate = {kl.core_elem(MAX_ROWS - 1, t, kda.VCH - 2) // 2 for t in range(kl.KDA_TASKS)}
    assert len(gate) == kl.KDA_TASKS and gate <= set(writes.values())
    _, nbytes = kl.scratch_layout()["core"]
    assert nbytes == pairs * 8


def test_the_k1_halfs_scratch_meets_no_other_launchs():
    lay = kl.scratch_layout()
    spans = sorted((o, o + n) for o, n in lay.values())
    assert spans[0][0] >= k2.scratch_alloc_bytes()
    assert all(a[1] <= b[0] for a, b in zip(spans, spans[1:]))
    assert spans[-1][1] <= kl.scratch_alloc_bytes()
    for rows in range(1, MAX_ROWS + 1):
        for nb in range(1, MAX_BLOCKS + 1):
            own = kda.scratch_layout(_keys(nblocks=nb, rows=rows)[0])
            assert all(own[n][1] <= lay[n][1] for n in own), (rows, nb)


def test_the_lds_fits_a_workgroup():
    s = MAX_ROWS
    xrow = kda.HIDDEN + kda.LDS_PAD
    stage = s * xrow * 2 + 2 * kda.GACC * 4
    route = (s * 2 * moe.TOPK + moe.E + moe.MAX_U * 9 + kl.WAVES) * 4
    assert kl.WAVES * 64 * 4 * 4 + route + stage + kl.TL_POINTS * 8 <= 160 * 1024


@pytest.mark.parametrize("write", [False, True])
@pytest.mark.parametrize("extra", [0, k2.OPT_ROUTE8, k2.OPT_TABLE_FIRST])
def test_it_takes_the_served_builds(write, extra):
    k1, kk = _keys(write=write)
    assert kl.supported(k1, msgspec.structs.replace(kk, opt=k2.K2_OPT | extra))


def test_the_routing_options_are_off_and_apart_from_the_served_bits():
    both = k2.OPT_ROUTE8 | k2.OPT_TABLE_FIRST
    assert k2.OPT_ROUTE8 != k2.OPT_TABLE_FIRST and not k2.K2_OPT & both


@pytest.mark.parametrize(
    "k1_change, k2_change",
    [
        (dict(ring=False), {}),
        (dict(init_committed=True), {}),
        (dict(qlen=4), {}),
        ({}, dict(nblocks=4)),
        ({}, dict(reset=True)),
        ({}, dict(opt=0)),
        ({}, dict(ofmt=oproj.O_FP8)),
        ({}, dict(reduce=False)),
    ],
)
def test_it_refuses_a_build_it_does_not_reproduce(k1_change, k2_change):
    k1, kk = _keys()
    k1 = dataclasses.replace(k1, **k1_change)
    assert not kl.supported(k1, msgspec.structs.replace(kk, **k2_change))


@pytest.mark.parametrize(
    "fused, check, covered, taken",
    [
        (True, False, True, True),
        (False, False, True, False),  # a layer with no merged build
        (True, True, True, False),  # the check mode scores K1's own output
        (True, False, False, False),  # K1 declines the step
    ],
)
def test_the_forward_gives_a_layer_to_one_path(
    monkeypatch, fused, check, covered, taken
):
    from sgl_amd_mono.kimi_k3 import spec as k3
    from sgl_amd_mono.kimi_k3.gfx950 import k1, kda_layer_host

    monkeypatch.setitem(
        sys.modules,
        "sglang.srt.layers.layer_boundary.residual.batch",
        SimpleNamespace(fold=None, set_written=lambda out, batch: (out, "written")),
    )
    monkeypatch.setattr(k1, "covered", lambda *a: covered)
    monkeypatch.setattr(kda_layer_host, "launch", lambda *a: "merged")
    monkeypatch.setattr(k3, "_launch", lambda *a: "separate")
    model = k3._Built.__new__(k3._Built)
    model.backbone = SimpleNamespace(
        layers=[None, None], attn_bank=SimpleNamespace(current=None)
    )
    model.runner, model._check = None, check
    model._plan = SimpleNamespace(key=SimpleNamespace(rows=8))
    model._k1_state, model._k1_engaged = {}, []
    model._core = lambda *a: "core"
    packed = SimpleNamespace(k1=object(), mla=None, fused=object() if fused else None)
    model._by_width = {8: {1: packed}}
    out = model._layer(1, "stream", None, None)
    assert out == ("merged" if taken else "separate", "written")
    # finish() hands the conv window back for these layers; _core adds its own
    assert model._k1_engaged == ([1] if taken else [])


def test_the_direct_x_load_is_a_build_of_its_own_and_off_by_default():
    from sgl_amd_mono.kimi_k3 import spec
    from sgl_amd_mono.kimi_k3.gfx950 import kda_layer_host as host

    k1, kk = _keys()
    stock, direct = host.key_of(SimpleNamespace(key=k1), kk), host.key_of(SimpleNamespace(key=k1), kk, True)
    assert not spec.KDA_X_DIRECT and not stock.x_direct and direct.x_direct
    assert msgspec.structs.replace(direct, x_direct=False) == stock
    assert host.key_of(None, kk, True) is None


@pytest.mark.parametrize("on, rows, write, seam", [(True, 8, False, True), (True, 8, True, False), (True, 6, False, False), (False, 8, False, False)])
def test_the_mlp_seam_switch_takes_the_8_row_layers_that_write_no_bank_row(monkeypatch, on, rows, write, seam):
    from sgl_amd_mono.kimi_k3 import spec
    from sgl_amd_mono.kimi_k3.gfx950 import kda_layer_host as host

    monkeypatch.setattr(spec, "MLP_SEAM", on)
    monkeypatch.setattr(spec, "K2_OPT", str(k2.K2_OPT | k2.OPT_ROUTE8 | k2.OPT_TABLE_FIRST))
    opt = spec._k2_opt(SimpleNamespace(is_block_write_layer=write), rows)
    assert bool(opt & k2.OPT_QUARTERS) == seam and opt & ~k2.OPT_QUARTERS == int(spec.K2_OPT)
    k1, kk = _keys(write=write, rows=rows)
    fused = host.key_of(SimpleNamespace(key=k1), msgspec.structs.replace(kk, opt=opt), True)
    assert fused is not None and fused.mlp_seam_only == seam and fused.x_direct


def test_the_mlp_seam_is_off_by_default():
    from sgl_amd_mono.kimi_k3 import spec

    assert not spec.MLP_SEAM and not k2.K2_OPT & k2.OPT_SEAMS
