# SPDX-License-Identifier: Apache-2.0
"""The one-launch DCP8 sparse attention on CPU: who has which heads and keys, where the partials lie, and
which steps its host side takes."""

import inspect
from types import SimpleNamespace

import pytest

pytest.importorskip("flydsl")

import torch  # noqa: E402

from sgl_amd_mono.common.plan import BLOCKS, WAVES  # noqa: E402
from sgl_amd_mono.kimi_k3.gfx950.attention import sparse_partial as sp  # noqa: E402

ROWS = (1, 6, 8, 9, 12, 16, 17, 24, 25, 30, 32, 36, 40, 42)


@pytest.mark.parametrize("rows", ROWS)
def test_each_row_head_and_run_has_one_cta(rows):
    key = sp.SparsePartialBuild(rows=rows)
    seen = set()
    for bid in range(key.ctas):
        rest = bid // rows
        run, group = rest % key.runs, rest // key.runs
        seen |= {(bid % rows, group * 16 * key.tiles + h, run) for h in range(16 * key.tiles)}
    assert key.ctas <= BLOCKS and len(seen) == key.ctas * 16 * key.tiles == rows * sp.HEADS * key.runs


@pytest.mark.parametrize("rows", ROWS)
def test_the_pushes_and_the_merge_tasks_meet(rows):
    key = sp.SparsePartialBuild(rows=rows)
    pushers = WAVES - key.pollers
    n = WAVES * key.tiles // pushers
    items = [w - key.pollers + pushers * i for w in range(key.pollers, WAVES) for i in range(n)]
    assert sorted(items) == list(range(WAVES * key.tiles))
    pushed = []
    for bid in range(key.ctas):
        row, rest = bid % rows, bid // rows
        run, group = rest % key.runs, rest // key.runs
        for item in items:
            unit = (row * sp.TILES + group * key.tiles + item // WAVES) * WAVES + item % WAVES
            pushed += [sp.part_quad(unit, run, q, lane, key.runs) for q in range(3) for lane in range(64)]
    taken = []
    for bid in range(key.ctas):
        for wave in range(key.pollers * key.rounds):
            unit = bid + key.ctas * wave
            if unit < rows * sp.UNITS:
                taken += [sp.part_quad(unit, s, q, lane, key.runs) for s in range(key.runs) for q in range(3) for lane in range(64)]
    assert sorted(pushed) == sorted(taken) == list(range(sp.part_bytes(rows) // 16))


def test_a_wave_writes_64_columns_of_16_heads_in_whole_64_byte_pieces():
    cols = {(sp.lane_columns(lane)[0], sp.lane_columns(lane)[1] + 32 * j + e) for lane in range(64) for j in range(2) for e in range(8)}
    assert cols == {(h, c) for h in range(16) for c in range(64)}
    for j in range(2):
        for h in range(16):
            at = sorted(sp.lane_columns(lane)[1] + 32 * j for lane in range(4 * h, 4 * h + 4))
            assert at == [32 * j + 8 * i for i in range(4)]


@pytest.mark.parametrize("tiles", [1, 2, 3])
def test_the_lds_fits_a_workgroup(tiles):
    heads = 16 * tiles
    words = heads * sp.QS + sp.KEYS * sp.KS + tiles * WAVES * 256 + heads * sp.KEYS // 2 + 4 * heads + sp.KEYS + 2 * sp.TL_POINTS
    assert words * 4 <= 160 * 1024 and heads * 256 <= heads * sp.QS


def test_every_width_shares_one_buffer_and_the_counters_lie_behind_it():
    assert all(sp.part_bytes(rows) <= sp.COUNTS for rows in range(1, sp.MAX_ROWS + 1))
    assert sp.scratch_bytes() == sp.COUNTS + 4 * BLOCKS and not sp.supported(sp.MAX_ROWS + 1)


@pytest.mark.parametrize("rows", ROWS)
def test_a_refresh_rewrites_what_the_width_does_not_use_and_nothing_else(rows, monkeypatch):
    """A slot left out keeps its old number until the numbers come round; one of the width's own is being polled."""
    monkeypatch.setattr(sp.fx, "min", min)
    key, own, end = sp.SparsePartialBuild(rows=rows), sp.part_bytes(rows) // 16, sp.COUNTS // 16
    lanes = key.ctas * (WAVES - key.pollers) * 64
    wrote = {sp.refresh_quad(mine, i, lanes, own) for mine in range(lanes) for i in range(sp.refresh_rounds(key))}
    assert wrote == set(range(own, end)) and (rows < sp.MAX_ROWS or not wrote)


@pytest.mark.parametrize("rows", ROWS)
def test_a_share_takes_the_passes_the_docstring_says(rows):
    key = sp.SparsePartialBuild(rows=rows)
    assert -(-300 // key.pass_keys) == (1 if rows <= 24 else 2)


# ---------------------------------------------------------------- the host side
@pytest.fixture
def host(monkeypatch):
    from sgl_amd_mono.kimi_k3.gfx950.attention import sparse_partial_host as host

    memory = SimpleNamespace(bytes=torch.ones(16, dtype=torch.uint8))
    monkeypatch.setattr(host, "PeerBuffer", lambda *a, **kw: memory)
    monkeypatch.setattr(host.sp, "sparse_partial_launch", lambda key, **kw: launched.append((key.rows, kw)))
    launched, host.memory = [], memory
    host.launched = launched
    return host


RUNNER = SimpleNamespace(rank=0, device=torch.device("cpu"), fault_site=0, fault_after=0, epoch="the guard's words")


def step(rows, **changed):
    given = dict(
        q_nope=torch.zeros(rows, sp.HEADS, sp.LAT, dtype=torch.bfloat16), q_rope=torch.zeros(rows, sp.HEADS, sp.ROPE, dtype=torch.bfloat16),
        kv=torch.zeros(4, 1, sp.KV_BYTES, dtype=torch.uint8), slots=torch.zeros(rows, sp.TOPK, dtype=torch.int32),
        lens=torch.zeros(rows, dtype=torch.int32), sm_scale=1.0,
    )  # fmt: skip
    return {**given, **changed}


def test_only_widths_built_at_load_are_taken(host):
    """A build inside a graph capture aborts the process, and 48 rows and up are SGLang's."""
    widths = host.served_widths((1, 2, 6, 7, 8, 16, 24, 32, 40, 48, 64), 8)
    assert widths == (8, 16, 24, 32, 40) and host.served_widths((6, 8, 36, 42, 48), 6) == (6, 36, 42)
    part = host.SparsePartial(RUNNER, widths)
    assert [rows for rows, _ in host.launched] == list(widths) and not host.memory.bytes.any()
    host.launched.clear()
    assert all(part.attend(**step(rows)) is None for rows in (6, 12, 42, 48, 64)) and not host.launched
    o, lse = part.attend(**step(16))
    assert (o.shape, o.dtype, lse.shape, lse.dtype) == ((16, 96, 512), torch.bfloat16, (16, 96), torch.float32)
    assert [rows for rows, _ in host.launched] == [16]


def test_another_kv_or_slot_layout_goes_back_to_sglang_and_says_so(host, caplog):
    part = host.SparsePartial(RUNNER, (8,))
    host.launched.clear()
    for changed in (
        dict(kv=torch.zeros(4, 1, 576, dtype=torch.bfloat16)), dict(slots=torch.zeros(8, 512, dtype=torch.int32)),
        dict(q_nope=torch.zeros(8, 12, sp.LAT, dtype=torch.bfloat16)),
    ):  # fmt: skip
        assert part.attend(**step(8, **changed)) is None
    assert not host.launched and caplog.text.count("SGLang's sparse attention runs at 8 rows") == 1


def test_the_hook_is_on_the_module_that_a_dcp_decode_step_calls(host):
    """Under DCP the verify step calls ``attn_mqa_for_dcp_decode``; on ``attn_mqa`` the hook would never run."""
    from sglang.srt.models.deepseek_common.attention_forward_methods import forward_mla_rocm

    attn = SimpleNamespace(attn_mqa=SimpleNamespace(), attn_mqa_for_dcp_decode=SimpleNamespace())
    part = host.SparsePartial(RUNNER, (8,))
    part.install([attn])
    assert vars(attn.attn_mqa_for_dcp_decode) == {host.HOOK: part.attend} and not vars(attn.attn_mqa)
    assert "self.attn_mqa_for_dcp_decode(" in inspect.getsource(forward_mla_rocm)


def test_the_refusals(host, monkeypatch):
    assert host.refusal([object()], 8) is None
    assert "DCP size 4" in host.refusal([object()], 4) and "no DSA layer" in host.refusal([], 8)
    monkeypatch.setattr(host.inspect, "getsource", lambda f: "")
    assert "takes no plugin attention" in host.refusal([object()], 8)
