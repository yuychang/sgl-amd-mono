# SPDX-License-Identifier: Apache-2.0
"""The DSA index-score launch on CPU: its grid, which steps it takes, and what it hands the kernel."""

import ast
import importlib.util
import inspect
from pathlib import Path

import pytest
import torch

from sgl_amd_mono.kimi_k31.gfx950 import dsa_scores as ds

COLUMNS = 257


@pytest.fixture
def launched(monkeypatch):
    calls = []
    monkeypatch.setattr(ds, "build", lambda *key: key)
    monkeypatch.setattr(
        ds, "_run_compiled", lambda launch, *a: calls.append((launch, a))
    )
    monkeypatch.setattr(torch.cuda, "current_stream", lambda: "stream")
    return calls


def _scores(tokens, requests=16, columns=COLUMNS):
    return ds.Scores(tokens, requests, columns, torch.device("cpu"))


def _step(requests, tokens, **changed):
    rows, u8, i32 = requests * tokens, torch.uint8, torch.int32
    step = dict(
        query=torch.zeros(rows, 32, 64, dtype=u8),
        query_scale=torch.zeros(rows, 1, 4, 16, 4, dtype=u8),
        weights=torch.zeros(rows, 32),
        keys=torch.zeros(5, 4096, dtype=u8),
        key_scale=torch.zeros(5, 256, dtype=u8),
        tables=torch.zeros(requests, COLUMNS, dtype=i32),
        starts=torch.arange(0, rows + 1, tokens, dtype=i32),
        ends=torch.zeros(rows, dtype=i32),
    )
    return {**step, **changed}


@pytest.mark.parametrize(
    "requests, tokens, width, want",
    [  # what aiter's make_fp4_mqa_plan picks on 256 compute units
        (1, 8, 16448, (8, 2, 8, 64)),
        (2, 8, 16448, (8, 2, 8, 128)),
        (8, 6, 16448, (6, 3, 8, 256)),
        (11, 6, 131072, (6, 6, 8, 256)),
        (1, 5, 1048576, (6, 6, 8, 256)),
        (64, 1, 16448, (1, 1, 1, 1024)),
        (300, 8, 64, (8, 2, 8, 300)),
    ],
)
def test_the_grid_is_the_one_the_kernel_was_tuned_with(requests, tokens, width, want):
    p = ds.plan(requests, tokens, width)
    assert (p.tile_rows, p.wave_rows, p.waves, p.workgroups) == want


def test_every_request_gets_a_workgroup_and_every_row_a_wave():
    for tokens in range(1, 9):
        for requests in (1, 2, 7, 48, 300):
            for width in (64, 4096, 70000, 1 << 20):
                p = ds.plan(requests, tokens, width)
                assert p.workgroups >= requests and p.tile_rows >= tokens
                assert p.waves % (p.tile_rows // p.wave_rows) == 0
                assert p.tile_rows % p.wave_rows == 0
    assert ds.plan(1, 9, 4096) is None
    with pytest.raises(ValueError, match="9 rows a request"):
        _scores(9)


def test_a_launch_is_built_for_every_batch_of_a_table(launched):
    assert set(_scores(8).launchers) == {(8, 2, 8)}
    # six rows a wave from the batch on where the walks are long
    assert set(_scores(6, 16, 2048).launchers) == {(6, 3, 8), (6, 6, 8)}
    assert set(_scores(6, 7, 2048).launchers) == {(6, 3, 8)}
    scores = _scores(6, 16, 2048)
    scores.warm_up()
    assert [launch for launch, _ in launched] == list(scores.launchers.values())


def test_the_kernel_gets_its_operands_in_its_order(launched):
    scores, step = _scores(6), _step(3, 6)
    out = scores(**step)
    assert out.shape == (18, COLUMNS * 64) and out.dtype == torch.float32
    (launch, args), p = launched[-1], ds.plan(3, 6, COLUMNS * 64)
    assert launch == (p.tile_rows, p.wave_rows, p.waves, COLUMNS, COLUMNS)
    order = ("query", "query_scale", "keys", "key_scale", "tables", "weights", "ends", "starts")  # fmt: skip
    assert args == (
        out.data_ptr(), 0, *(step[n].data_ptr() for n in order),
        COLUMNS * 64, 1.0, 4, 3, p.workgroups, COLUMNS, "stream",
    )  # fmt: skip


def test_a_step_of_another_layout_is_sglangs(launched):
    scores = _scores(6)
    for changed in (
        dict(tables=torch.zeros(3, COLUMNS + 1, dtype=torch.int32)),
        dict(tables=torch.zeros(3, COLUMNS)),
        dict(tables=torch.zeros(6, COLUMNS, dtype=torch.int32)[::2]),
        dict(tables=torch.zeros(4, COLUMNS, dtype=torch.int32)),
        dict(weights=torch.zeros(18, 32, dtype=torch.bfloat16)),
        dict(query=torch.zeros(18, 64, 64, dtype=torch.uint8)),
        dict(keys=torch.zeros(5, 8192, dtype=torch.uint8)[:, :4096]),
        dict(ends=torch.zeros(18, dtype=torch.int64)),
    ):
        assert scores(**_step(3, 6, **changed)) is None
    assert scores(**_step(2, 8)) is None and not launched


def test_sglang_calls_it_by_its_parameters():
    module = "sglang.srt.layers.attention.dsa.dsa_indexer_hip"
    source = Path(importlib.util.find_spec(module).origin)
    calls = [
        node
        for node in ast.walk(ast.parse(source.read_text()))
        if isinstance(node, ast.Call)
        and isinstance(node.func, ast.Attribute)
        and node.func.attr == "scores"
    ]
    if not calls:
        pytest.skip(
            "an SGLang that scores the index itself; the spec refuses the launch"
        )
    (call,) = calls
    taken = inspect.signature(ds.Scores.__call__).parameters
    assert {k.arg for k in call.keywords} == set(taken) - {"self"} and not call.args
