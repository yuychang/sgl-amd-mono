# SPDX-License-Identifier: Apache-2.0
"""The one-launch Markov block without a GPU: its hand-off layout, what it refuses, its walker."""

from types import SimpleNamespace

import numpy as np
import pytest
import torch
from sgl_amd_mono.common.plan import BLOCKS, THREADS
from sgl_amd_mono.kimi_k31 import draft_markov_host as host
from sgl_amd_mono.kimi_k31.gfx950 import draft_markov as dm


def test_no_two_hand_offs_share_a_quad():
    """A shared quad would be overwritten before its reader saw it, or leave a wait unanswered."""
    step, row, cta = np.meshgrid(
        np.arange(dm.MAX_STEPS), np.arange(dm.MAX_ROWS), np.arange(BLOCKS), indexing="ij"
    )
    at = (step * dm.MAX_ROWS + row) * BLOCKS + cta
    assert np.array_equal(np.sort(at, axis=None), np.arange(dm.local_bytes() // 16))
    at = (step[..., : dm.TP] * dm.MAX_ROWS + row[..., : dm.TP]) * dm.TP + cta[..., : dm.TP]
    assert np.array_equal(np.sort(at, axis=None), np.arange(dm.flags_offset() // 16))


@pytest.mark.parametrize("rows", (1, 16, 17, 25, 26, dm.MAX_ROWS))
def test_threads_cover_a_steps_work(rows):
    heads = {row * dm.HEAD_STRIDE for row in range(rows)}
    assert len(heads) == rows and max(heads) < BLOCKS  # one CTA a row
    assert dm.TP * rows <= THREADS  # _next: a thread a rank's pick
    quads = dm.QUADS * rows
    seen = {min(t + THREADS * i, quads - 1) for t in range(THREADS) for i in range(-(-quads // THREADS))}
    assert seen == set(range(quads))
    assert dm._sixteens(rows) * 16 >= rows


def _model(**changes):
    from sglang.srt.models.dspark import VanillaMarkov

    with torch.device("meta"):
        head = VanillaMarkov(vocab_size=dm.WIDTH * dm.TP, markov_rank=dm.RANK).to(torch.bfloat16)
    head._w2_rows = slice(dm.WIDTH, 2 * dm.WIDTH)
    head.vocab_shard = SimpleNamespace(start=dm.WIDTH, width=dm.WIDTH)
    for name, value in changes.items():
        setattr(head, name, value)
    return SimpleNamespace(markov_head=head)


SETUP = dict(gamma=7, greedy_draft=False, sharded_accept=True, estimator=False)


def test_the_served_setup_is_taken():
    assert host.refusal(_model(), 1, **SETUP) is None


@pytest.mark.parametrize(
    "head, setup, rank",
    (
        (dict(step_softcap=30.0), {}, 1),
        (dict(step_vocab_limit=100), {}, 1),
        (dict(vocab_shard=None), {}, 1),
        ({}, dict(greedy_draft=True), 1),
        ({}, dict(sharded_accept=False), 1),
        ({}, dict(estimator=True), 1),
        ({}, dict(gamma=dm.MAX_STEPS + 1), 1),
        ({}, {}, 2),  # another rank's shard
    ),
)
def test_another_setup_keeps_sglangs_steps(head, setup, rank):
    assert host.refusal(_model(**head), rank, **{**SETUP, **setup})


def test_a_walk_launches_once_and_advances_the_noise(monkeypatch):
    walk, ran = object.__new__(host.MarkovWalk), []
    monkeypatch.setattr(host.dm, "markov_launch", lambda key, **kw: ran.append((key, kw)))
    monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", lambda: False)
    noise = SimpleNamespace(key=5, offset=torch.zeros(1, dtype=torch.int64))
    peer = SimpleNamespace(bytes=None, addresses=None)
    walk.__dict__.update(
        builds=[dm.MarkovBuild(rows=r, steps=7) for r in (1, 2, 3)], max_bs=3, noise=noise, rank=2,
        w1=None, w2=None, local=peer, exchange=peer, epoch=torch.zeros(8, dtype=torch.int32),
        uncaptured={3}, captured=set(),
    )  # fmt: skip
    ids = torch.arange(21).view(3, 7)
    out = torch.zeros(21, dtype=torch.int64)
    got = walk.walk(
        base_logits=torch.zeros(3, 7, 4), anchor=ids[:, 0], temps=None, tokens_out=out,
        corrected_out=None,
    )  # fmt: skip
    ((key, kw),) = ran
    assert key.rows == 3 and got.shape == (3, 7) and got.data_ptr() == out.data_ptr()
    assert kw["anchor"].stride(0) == 7 and kw["vocab_start"] == 2 * dm.WIDTH
    assert noise.offset.item() == 1 and walk.epoch[0].item() == 1
    assert walk.supports(3) and not walk.supports(4)


def test_the_captured_batch_sizes_are_reported_once(caplog, monkeypatch):
    walk = object.__new__(host.MarkovWalk)
    walk.uncaptured, walk.captured = {1, 2, 4}, set()
    capturing = False
    monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", lambda: capturing)
    with caplog.at_level("INFO", logger=host.logger.name):
        walk._report_capture(1)  # a warm-up run is no captured graph
        capturing = True
        for bs in (4, 2, 2, 60):
            walk._report_capture(bs)
        assert not caplog.records
        for bs in (1, 1):
            walk._report_capture(bs)
    (record,) = caplog.records
    assert record.getMessage().endswith("the Markov block is one launch at batch sizes [1, 2, 4]")
