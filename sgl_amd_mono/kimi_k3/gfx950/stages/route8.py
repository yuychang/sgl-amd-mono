# SPDX-License-Identifier: MIT AND Apache-2.0
# SPDX-FileCopyrightText: Copyright (c) 2026 LightSeek Foundation
# SPDX-FileCopyrightText: Copyright 2026 SGLang contributors
#
# Copyright (c) 2026 LightSeek Foundation
#
# Permission is hereby granted, free of charge, to any person obtaining a copy
# of this software and associated documentation files (the "Software"), to deal
# in the Software without restriction, including without limitation the rights
# to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
# copies of the Software, and to permit persons to whom the Software is
# furnished to do so, subject to the following conditions:
#
# The above copyright notice and this permission notice shall be included in
# all copies or substantial portions of the Software.
#
# THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
# IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
# FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
# AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
# LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
# OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
# SOFTWARE.


"""A token's top-16 experts selected by all eight waves of its CTA.

Ported from TokenSpeed (https://github.com/lightseekorg/tokenspeed, MIT) at
4800811ff4e6981fc7d15eadd129a68453c72bb4 (lightseekorg/tokenspeed#4385),
``ops/gfx950/kimi_k3/moe_tail/_stages/route.py`` (``route_candidates``), from Gluon
to FlyDSL. That file was itself modified from this package's ``stages/moe.py``, whose
ranking and renormalization this one calls.
"""

import flydsl.compiler as flyc
import flydsl.expr as fx
from flydsl.expr import gpu, range_constexpr

from sgl_amd_mono.common.ops import _xpartner, uniform, wave_umax
from sgl_amd_mono.common.plan import THREADS
from sgl_amd_mono.common.sync import Agrees
from sgl_amd_mono.kimi_k3.gfx950.stages import moe
from sgl_amd_mono.kimi_k3.gfx950.stages.moe import CAND0, R_PARTS, TOPK, TP, E
from sgl_amd_mono.kimi_k3.gfx950.stamps import mark, stamp

EN = E // TP  # the router rows a rank
GMAX = CAND0 + 128  # ``red`` words of the 32 groups' largest keys, past the 64 pairs
GROUPS = THREADS // 16

assert THREADS < E <= 2 * THREADS and GMAX + GROUPS <= 2048


@flyc.jit
def _from_parts(c, lane):
    """Wave 0 alone, past 64 candidates (ties): ``moe._route_extract2`` over every
    expert, from the logit parts in LDS. The same picks."""
    a, rlp, red = c["args"], c["rlp"], c["red"]
    keys, sigs = [], []
    for i in range_constexpr(E // 64):
        e = lane + 64 * i
        lg = fx.ptr_load(rlp + e)
        for q in range_constexpr(1, R_PARTS):
            lg = lg + fx.ptr_load(rlp + (q * E + e))
        key, sig = moe.route_key(lg, moe.bo_ld_f32(a["bias"], e))
        keys.append(key)
        sigs.append(sig)
    ev, _ = moe._route_extract2(lane, keys, sigs, red)
    return ev


@flyc.jit
def stage_route8(c, t):
    """``moe.stage_route`` (``route_v`` 2 under ``rlog_parts``) on eight waves: thread i
    takes experts i and i + 512, polls their four logit parts itself, and appends to a
    list in LDS each one whose key reaches the threshold, the 16th largest of the 32
    16-lane groups' largest keys: 16 keys at least reach it, so every top-16 expert is
    in the list. Wave 0 ranks the list. The same picks, order and weights, bit for bit:
    a list's order does not matter, its u64s are distinct."""
    s, tid, lane, wave = c["S"], c["tid"], c["lane"], c["wave"]
    red, rlp, count = c["red"], c["rlp"], c["scan"]
    own = c["peer"]["rlogp_own"]
    tl_on, tls = c["tl_on"], c["tls"]
    two = tid < E - THREADS
    # a thread without a second expert polls the last one's words and drops them
    es = [tid, fx.min(tid + THREADS, fx.Int32(E - 1))]
    # issued before the wait on the logits, so the fetch overlaps it
    bias = [moe.bo_ld_f32(c["args"]["bias"], e) for e in es]
    got = c["poll"](
        [
            (own, moe.rlogp_pair(e // EN, q, s, t, e % EN), 1)
            for e in es
            for q in range(R_PARTS)
        ],
        wave_agrees=Agrees.OWN_ADDRESS,
    )
    parts = [moe.f32_of(g[0]) for g in got]
    stamp(tl_on, tls, tid, 14)
    for q in range_constexpr(R_PARTS):
        fx.ptr_store(parts[q], rlp + (q * E + es[0]))
    if two:
        for q in range_constexpr(R_PARTS):
            fx.ptr_store(parts[R_PARTS + q], rlp + (q * E + es[1]))
    keys, sigs = [], []
    for n in range_constexpr(2):
        # the parts summed in part order
        lg = parts[n * R_PARTS]
        for q in range_constexpr(1, R_PARTS):
            lg = lg + parts[n * R_PARTS + q]
        key, sig = moe.route_key(lg, bias[n])
        keys.append(key)
        sigs.append(sig)
    keys[1] = two.select(keys[1], fx.Uint32(0))
    fx.ptr_store(sigs[0], red + es[0])
    if two:
        fx.ptr_store(sigs[1], red + es[1])
    if tid < GMAX - CAND0:
        fx.ptr_store(fx.Float32(0.0), red + (CAND0 + tid))
    if tid == 0:
        fx.ptr_store(fx.Int32(0), count)
    top = fx.max(keys[0], keys[1])
    for d in range_constexpr(4):
        top = fx.max(top, fx.Uint32(_xpartner(fx.Int32(top), 8 >> d, lane)))
    if tid % 16 == 0:
        fx.ptr_store(fx.Int32(top).bitcast(fx.Float32), red + (GMAX + tid // 16))
    gpu.barrier()
    tops = [
        fx.Vector(
            fx.ptr_load(
                red + (GMAX + 4 * g), result_type=fx.Vector.make_type(4, fx.Float32)
            )
        )
        for g in range(GROUPS // 4)
    ]
    mine = fx.ptr_load(red + (GMAX + lane % GROUPS)).bitcast(fx.Int32)
    ge = fx.Int32(0)
    for g in range_constexpr(GROUPS):
        other = fx.Uint32(tops[g // 4][g % 4].bitcast(fx.Int32))
        ge = ge + (other >= fx.Uint32(mine)).select(fx.Int32(1), fx.Int32(0))
    th = fx.Uint32(wave_umax((ge >= TOPK).select(mine, fx.Int32(0))))
    mark(c, 35)  # route: the threshold
    hits = [keys[0] >= th, two & (keys[1] >= th)]
    for n in range_constexpr(2):
        if hits[n]:
            at = fx.Int32(
                fx.llvm.atomic_add(count, fx.Int32(1), syncscope="workgroup")
            )
            if at < 64:
                fx.ptr_store(
                    (fx.Int32(1023) - es[n]).bitcast(fx.Float32), red + (CAND0 + 2 * at)
                )
                fx.ptr_store(
                    fx.Int32(keys[n]).bitcast(fx.Float32), red + (CAND0 + 2 * at + 1)
                )
    gpu.barrier()
    mark(c, 41)  # route: the candidates placed
    if wave == 0:
        total = uniform(fx.ptr_load(count))
        ev = moe.rank_list(lane, red, total, c)
        if total > 64:
            ev = _from_parts(c, lane)
        sv = fx.ptr_load(red + fx.min(fx.max(ev, 0), fx.Int32(E - 1))).bitcast(fx.Int32)
        stamp(tl_on, tls, tid, 19)  # selected and ranked
        moe.put_route(c, t, ev, sv)
    gpu.barrier()
