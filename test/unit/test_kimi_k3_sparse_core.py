# SPDX-License-Identifier: Apache-2.0
"""The one-launch sparse attention's hand-off regions and CTA roles (kimi_k3/gfx950/attention/sparse_core.py)."""

import numpy as np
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
    cta, tid, q = np.meshgrid(
        *map(np.arange, (sc.MERGES, THREADS, 3)), indexing="ij"
    )
    read = sc.part_quad(cta, tid % 64 % 32, tid // 32, q)
    for at in (wrote, read):
        assert np.array_equal(np.sort(at, axis=None), np.arange(sc.PART_QUADS))


def test_every_merged_quad_is_written_once_and_read_once():
    cta, tid = np.meshgrid(np.arange(sc.MERGES), np.arange(THREADS), indexing="ij")
    lane = tid % 64
    head, puts = cta % 3 * 4 + lane // 8 % 4, lane % 8 == 0
    wrote = sc.x_quad(head, cta // 24, cta % 24 // 3, tid // 32)[puts]
    # a merge CTA has two half waves of 32 lanes a wave: each puts its own four columns
    assert np.array_equal(np.sort(wrote), np.arange(sc.X_QUADS))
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
