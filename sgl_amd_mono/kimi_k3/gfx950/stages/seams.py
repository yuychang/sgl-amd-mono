# SPDX-License-Identifier: Apache-2.0
"""The residual seams a Kimi-K3 launch can run, one class a way of dividing them over CTAs.

``ColumnSeam`` says what a seam owes the launch; ``SEAMS`` names them. A launch reads from the class how
many CTAs it takes and how many XRDY flags to wait for."""

import flydsl.compiler as flyc
from flydsl.expr import gpu

from sgl_amd_mono.kimi_k3.gfx950.stages import oproj as k2a
from sgl_amd_mono.kimi_k3.gfx950.stages.dims import NA
from sgl_amd_mono.kimi_k3.gfx950.stages.quarter_seam import QuarterSeam
from sgl_amd_mono.kimi_k3.gfx950.stages.seam import (
    rearm_final,
    slice_loads,
    slice_loads_split,
    stage_gate,
    stage_mix,
    stage_reduce_final_half,
    stage_slice,
    stage_slice_blocks,
    stage_slice_prefix,
)
from sgl_amd_mono.kimi_k3.gfx950.stamps import stamp


@flyc.jit
def _column_attention(c, bid):
    """K1's seam on the columns 128 bid .., from a stream already in memory."""
    s, tid = c["S"], c["tid"]
    on, tls = c["on"], c["tls"]
    sld = slice_loads(c, bid)
    stage_slice(c, bid, sld)
    stamp(on, tls, tid, 1)
    if bid < s:
        stage_gate(c, bid)
    stamp(on, tls, tid, 2)
    stage_mix(c, bid, sld)
    stamp(on, tls, tid, 3)


@flyc.jit
def _column_attention_deferred(c, bid):
    """The same, the stream still in pieces: the last layer's updated prefix in memory and its FINAL
    partials in ``finals_own``. Their sum is stored back as the stream K2 reads."""
    s, tid = c["S"], c["tid"]
    on, tls = c["on"], c["tls"]
    sld = slice_loads_split(c, bid)
    stage_slice_blocks(c, bid, sld)
    gpu.barrier()
    stage_reduce_final_half(c, bid)
    gpu.barrier()
    stage_slice_prefix(c, bid, sld)
    stamp(on, tls, tid, 1)
    if bid < s:
        stage_gate(c, bid)
    stamp(on, tls, tid, 2)
    stage_mix(c, bid, sld)
    stamp(on, tls, tid, 3)
    rearm_final(c, bid)
    gpu.barrier()


@flyc.jit
def _column_mlp(c, bid):
    """K2's seam on the columns 128 bid ..: o_proj's all-reduce -> the updated prefix, x, its flags."""
    s, tid = c["S"], c["tid"]
    on, tls = c["tl_on"], c["tls"]
    stamp(on, tls, tid, 27)
    sld2 = slice_loads_split(c, bid)
    # the reduce is microseconds away: the block sources' partials go out first
    stage_slice_blocks(c, bid, sld2)
    gpu.barrier()
    k2a.stage_reduce_half(c, bid)
    gpu.barrier()
    stamp(on, tls, tid, 1)
    stage_slice_prefix(c, bid, sld2)
    stamp(on, tls, tid, 2)
    if bid < s:
        stage_gate(c, bid)
    stamp(on, tls, tid, 8)
    stage_mix(c, bid, sld2)
    k2a.rearm_ar(c, bid)
    gpu.barrier()
    stamp(on, tls, tid, 9)
    stamp(on, tls, tid, 13)


class ColumnSeam:
    """A residual seam, as the launches use it: the CTAs 0 .. ``ctas`` own it and nothing else about
    it shows. Each form leaves (a) the updated prefix stored, (b) the x rows in ``xbuf`` and, for the
    MLP, as tagged pairs in ``xt``, (c) one XRDY flag from each of its first ``flags`` CTAs once its
    x and prefix are drained, and (d) every store issued before the CTA's next poll. Here a CTA has 128
    columns of every row; ``QuarterSeam`` has the same four duties."""

    ctas = NA
    flags = NA
    attention = staticmethod(_column_attention)
    attention_deferred = staticmethod(_column_attention_deferred)
    mlp = staticmethod(_column_mlp)


SEAMS = {"columns": ColumnSeam, "quarters": QuarterSeam}
