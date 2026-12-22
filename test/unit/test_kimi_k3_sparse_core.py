# SPDX-License-Identifier: Apache-2.0
"""The one-launch sparse attention's hand-off regions and CTA roles (kimi_k3/gfx950/attention/sparse_core.py)."""

from types import SimpleNamespace

import numpy as np
import pytest
import torch
from sgl_amd_mono.common.plan import BLOCKS, THREADS, WAVES
from sgl_amd_mono.kimi_k3.gfx950.attention import sparse_core as sc


def test_every_partial_quad_is_written_once_and_read_once():
    """stage_values' lanes against stage_merge's threads: an unwritten or unread quad would
    leave a wait unanswered or a stale tag behind."""
    cta, wave, g, l16, q = np.meshgrid(
        *map(np.arange, (BLOCKS, WAVES, sc.HEADS // 4, 16, 3)), indexing="ij"
    )
    merge = (cta % sc.ROWS * WAVES + wave) * (sc.HEADS // 4) + g
    wrote = sc.part_quad(merge, cta // sc.ROWS, l16, q)
    cta, wave, i, lane = np.meshgrid(
        *map(np.arange, (sc.MERGES, WAVES, sc.SPW, 48)), indexing="ij"
    )
    read = sc.part_quad(cta, wave * sc.SPW + i, lane % 16, lane // 16)
    # one load moves a run of 48 quads: whole cache lines
    assert (np.diff(read, axis=-1) == 1).all()
    for at in (wrote, read):
        assert np.array_equal(np.sort(at, axis=None), np.arange(sc.PART_QUADS))


def test_every_merged_quad_is_written_once_and_read_once():
    cta, tid = np.meshgrid(np.arange(sc.MERGES), np.arange(64), indexing="ij")
    wrote = sc.x_quad(cta % 3 * 4 + tid // 16, cta // 24, cta % 24 // 3, tid % 16)
    assert np.array_equal(np.sort(wrote, axis=None), np.arange(sc.X_QUADS))
    task, e = np.meshgrid(np.arange(sc.UV_TASKS), np.arange(1024), indexing="ij")
    read = sc.x_quad(task // 4, 0, 0, e)
    assert read.max() < sc.X_QUADS
    # the four tasks of a head read the same quads, all of that head's
    for t in range(4):
        assert np.array_equal(np.sort(read[t::4], axis=None), np.arange(sc.X_QUADS))


def test_the_absorb_tasks_run_on_ctas_that_do_not_merge():
    assert sc.MERGES + sc.UV_TASKS <= BLOCKS
    assert sc.UV_TASKS * sc.UV_ROWS == sc.HEADS * sc.VDIM
    assert sc.scratch_bytes() == (sc.PART_QUADS + sc.X_QUADS) * 16


def _layer(**changed):
    w = torch.zeros(sc.HEADS, sc.VDIM, sc.LAT, dtype=torch.bfloat16).transpose(1, 2)
    attn = dict(
        num_local_heads=sc.HEADS, kv_lora_rank=sc.LAT, qk_rope_head_dim=sc.ROPE, v_head_dim=sc.VDIM,
        use_output_gate=True, w_vc=w, w_scale=1.0,
        o_proj=SimpleNamespace(weight=torch.zeros(1, dtype=torch.bfloat16)),
    )  # fmt: skip
    return SimpleNamespace(self_attn=SimpleNamespace(**{**attn, **changed}))


def test_only_the_weights_the_kernel_multiplies_are_taken(monkeypatch):
    """w_vc in the other memory order, or scaled, has the right shape and dtype: the launch
    would read it and return wrong numbers, not an error."""
    from sgl_amd_mono.kimi_k3.gfx950.attention import sparse_core_host as host

    monkeypatch.setattr(host.inspect, "getsource", lambda module: f'"{host.HOOK}"')
    ok = _layer()
    assert host.refusal([ok]) is None
    assert "K unit-stride" in host.refusal(
        [ok, _layer(w_vc=ok.self_attn.w_vc.contiguous())]
    )
    assert "K unit-stride" in host.refusal([_layer(w_scale=0.5)])
    fp8 = SimpleNamespace(weight=torch.zeros(1, dtype=torch.uint8))
    assert "o_proj" in host.refusal([_layer(o_proj=fp8)])
    monkeypatch.setattr(host.inspect, "getsource", lambda module: "")
    assert "no plugin attention" in host.refusal([ok])


def test_other_shapes_go_back_to_sglang():
    from sgl_amd_mono.kimi_k3.gfx950.attention import sparse_core_host as host

    core = object.__new__(host.SparseCore)  # no build: a launch would raise
    attend = core.attention_of(3, None, None)
    q = torch.zeros(sc.ROWS, sc.HEADS, sc.LAT)
    slots = torch.zeros(sc.ROWS, sc.TOPK, dtype=torch.int32)
    fp8 = torch.zeros(4, 1, sc.KV_BYTES, dtype=torch.uint8)
    for got in (
        attend(q_nope=q[:1], q_rope=None, kv=fp8, slots=slots[:1]),
        attend(q_nope=q, q_rope=None, kv=fp8, slots=slots[:, :512]),
        attend(q_nope=q, q_rope=None, kv=torch.zeros(4, 1, 576).bfloat16(), slots=slots),
    ):
        assert got is None


def test_the_joined_launch_reads_every_position_quad_once():
    """dsa_core: a head thread's quad against the attention CTA, wave and lane that take it."""
    row, tid = np.meshgrid(np.arange(sc.ROWS), np.arange(THREADS), indexing="ij")
    wrote = row * THREADS + tid
    cta, key = np.meshgrid(np.arange(BLOCKS), np.arange(sc.KEYS), indexing="ij")
    read = cta % sc.ROWS * THREADS + cta // sc.ROWS * (sc.KEYS // 4) + key // 4
    # four keys a quad
    assert np.array_equal(np.sort(read[:, ::4], axis=None), np.sort(wrote, axis=None))


def test_the_joined_launchs_attention_fits_in_the_selects_lds():
    from sgl_amd_mono.kimi_k3.gfx950.attention import dsa_core as dc

    dc.build(dc.DsaCoreBuild())  # its asserts: the attention's words inside the select's


def _joined():
    """DsaCore's hooks for one layer, its launches recorded in place of run."""
    from sgl_amd_mono.kimi_k3.gfx950.attention import dsa_core_host as host

    core, ran = object.__new__(host.DsaCore), []
    core._launch = lambda **operands: ran.append(operands)
    attn = SimpleNamespace(w_vc=None, attn_mqa=SimpleNamespace(scaling=0.1))
    hooks = core.hooks_of(3, attn, None)
    query = SimpleNamespace(
        payload=torch.zeros(sc.ROWS, 32, 64), scale=torch.zeros(sc.ROWS, 1, 4, 16, 4)
    )
    index = dict(
        query=query, weights=torch.zeros(sc.ROWS, 32), buffers=(None, None),
        request_tables=torch.zeros(1, 4), row_ends=None,
    )  # fmt: skip
    q = dict(q_nope=torch.zeros(sc.ROWS, sc.HEADS, sc.LAT), q_rope=None, kv=None)
    return hooks, ran, index, q


def test_the_joined_launch_waits_for_the_attention_hook():
    """It reads KV rows SGLang stores between the two hooks: launched at the first, a query
    that selects this step's own tokens would attend to what the rows held before."""
    (topk, attend, settled), ran, index, q = _joined()
    slots = topk(**index)
    assert not ran
    attend(**q, slots=slots)
    assert len(ran) == 1 and ran[0]["slots"] is slots
    settled()


def test_a_slot_list_read_too_early_or_never_filled_is_an_error():
    (topk, attend, settled), ran, index, q = _joined()
    slots = topk(**index)
    with pytest.raises(AssertionError, match="never reached"):
        settled()
    with pytest.raises(AssertionError, match="another slot list"):
        attend(**q, slots=slots.clone())
    assert not ran


def test_without_a_select_of_its_own_the_attention_is_sglangs():
    (_, attend, settled), ran, _, q = _joined()
    assert attend(**q, slots=torch.zeros(sc.ROWS, sc.TOPK)) is None and not ran
    settled()
