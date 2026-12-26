# SPDX-License-Identifier: Apache-2.0
"""KDA verify at wide rows: one task a (request, head), on the ReplaySSM ring.

The math, rounding and argument conventions of Kimi-K3's K1 KDA tasks
(sgl-project/sgl-amd-mono#13: conv + SiLU, f_b gate MFMA with the lower bound, q / k
l2norm, the gated delta-rule recurrence, gated RMSNorm), but K1 splits a head
into 8 tasks of 16 state rows and each recomputes the head's conv, gate and
l2norm, then exchanges partial norms. Here one CTA holds the whole head:

conv    thread < 384 owns channel (part, d) of the head: the carried window (the
        conv state, read only), the L new inputs (polled from the in_proj pairs),
        each token's window to SGLang's ``intermediate_conv_window``, ring k / v.
gates   f_a and beta polled once; wave w's MFMA gives gate rows 16 w .. for the
        L tokens (log-space gate to the ring, decay to LDS); q / k l2norm.
recur   thread -> 32 / KPT state rows x KPT K columns (a row's dot over 128 / KPT
        lanes): the 128 x 128 committed state in registers (ring: read only).
norm    wave j = token j: the head's 128 outputs, gated RMSNorm -> core_out.
"""

import flydsl.compiler as flyc
import flydsl.expr as fx
from flydsl.expr import const_expr, gpu, range_constexpr, rocdl
from flydsl.expr.typing import T

from sgl_amd_mono.common import buffer_ops as bo
from sgl_amd_mono.common.ops import (
    CM_DEV,
    bf2_f32,
    bf16_pair,
    butterfly,
    fresh,
    hw_exp2,
    hw_rsq,
    ld_i32,
    mfma_bf16,
    read_lane_i32,
    rsrc,
    uniform,
    wait_vmem,
)
from sgl_amd_mono.common.plan import BLOCKS, THREADS, WAVES, first_task
from sgl_amd_mono.common.sync import Agrees
from sgl_amd_mono.kimi_k3.gfx950.attention.kda import (
    BETA_0,
    CONV_W,
    FA_0,
    G2_0,
    NPROJ,
    ld_bf,
    ld_f32,
    sigmoid,
)
from sgl_amd_mono.kimi_k3.gfx950.stages.dims import HD, LOG2E, NH, PROJ
from sgl_amd_mono.kimi_k31.gfx950.stages.moe_front import _fine


def bf16r(v):
    return fx.Float32(fx.Float32(v).to(fx.BFloat16))


def f32_of(w):
    return w.bitcast(fx.Float32)


# ``pre_attn.kda_table``'s entries: i64 addresses, then i64 integers
KDA_PTRS = (
    "w_fb",
    "conv_w",
    "conv_st",
    "a_log",
    "dt_bias",
    "on_w",
    "rstate",
    "st_idx",
    "num_acc",
    "ring_k",
    "ring_v",
    "ring_g",
    "ring_b",
    "core_out",
    "conv_win",
    "win_row",
    "w_ip_scale",
    "w_ip_fab",
    "w_o_scale",
    "rstate0",
    "init_slot",
)
KDA_INTS = (
    "cs_seq",
    "cs_dim",
    "cs_tok",
    "rs_seq",
    "st_stride",
    "rk_seq",
    "rv_seq",
    "rg_seq",
    "rb_seq",
    "ring_len",
    "cw_seq",
    "cw_tok",
    "cw_q",
    "rs0_seq",
)

KPT = 16  # K columns a thread holds in the recurrence (4, 8 or 16)


def _split(kpt):
    """(lanes a state row, rows a thread) for ``kpt`` K columns a thread."""
    lpr = HD // kpt
    return lpr, HD * HD // (THREADS * kpt)


def lds_floats(L):
    """f32 words of LDS a task uses: fa, q|k, decay, v, o (L x 128 each, q|k 2x), beta."""
    return 6 * L * HD + 16


HEAD_WORDS = (
    16,
    HD * HD // THREADS,
)  # i32 words of f_b, f32 words of state: ``head_issue``'s vectors


class WaveArgs:
    """One 64-bit table entry per lane; each wave owns a complete table."""

    def __init__(self, words):
        self.words = words

    def __getitem__(self, name):
        if name in KDA_PTRS:
            lane = KDA_PTRS.index(name)
            high = fx.Int64(read_lane_i32(self.words[1], lane)) << 32
            return high | fx.Int64(fx.Uint32(read_lane_i32(self.words[0], lane)))
        return read_lane_i32(self.words[0], len(KDA_PTRS) + KDA_INTS.index(name))


def wave_header(tab, req, tid):
    assert N_TAB <= 64
    pair = fx.Vector(bo.buffer_load(rsrc(tab, 8 * N_TAB), 2 * (tid % 64), vec_width=2, dtype=T.i32))
    args = WaveArgs(pair)
    offset = req * args["st_stride"]
    accepted = uniform(ld_i32(args["num_acc"], req)) - 1
    start = uniform(ld_i32(args["st_idx"], offset))
    window = uniform(ld_i32(args["win_row"], req))
    state = uniform(ld_i32(args["st_idx"], offset + accepted))
    return fx.Vector.from_elements([pair[0], pair[1], accepted, start, window, state], fx.Int32)


def head_issue(a, req, h, tid, kpt=KPT, header=None):
    """``kda_head``'s two large inputs that need no hand-off (ring builds with an f32 state, which the
    launch only reads), as it loads them: the thread's f_b rows (16 i32) and its 32 / KPT x KPT words of the
    state, each as one vector. A CTA that runs another task before its head issues them ahead of that task,
    so the head does not start on 96 KB of loads."""
    lane, wave = tid % 64, tid // 64
    if header is not None:
        slot0 = uniform(header[5])
    else:
        acc_idx = uniform(ld_i32(a["num_acc"], req)) - 1
        slot0 = uniform(ld_i32(a["st_idx"], req * a["st_stride"] + acc_idx))
    fr = h * HD + wave * 16 + lane % 16
    fbw = (fr * HD + (lane // 16) * 32) // 2
    fb = []
    for q in range(4):
        v = fx.Vector(
            bo.buffer_load(rsrc(a["w_fb"]), fbw + 4 * q, vec_width=4, dtype=T.i32)
        )
        fb += [v[e] for e in range(4)]
    lpr, rpt = _split(kpt)
    grp = tid // lpr
    k0 = (tid % lpr) * kpt
    base0 = rsrc(a["rstate"] + fx.Int64(fx.max(slot0, 0)) * fx.Int64(a["rs_seq"]) * 4)
    st = []
    for i in range(rpt):
        for q in range(kpt // 4):
            idx = (h * HD + grp * rpt + i) * HD + k0 + 4 * q
            v = fx.Vector(bo.buffer_load(base0, idx, vec_width=4, dtype=T.f32))
            st += [v[e] for e in range(4)]
    return (
        fx.Vector.from_elements(fb, fx.Int32),
        fx.Vector.from_elements(st, fx.Float32),
    )


def load_projection(context, indices):
    if "ip_ready" not in context:
        return context["poll"]([(context["proj"], index, 1) for index in indices], wave_agrees=Agrees.OWN_ADDRESS)
    source = context["proj"].value
    stride = context["S"] * NPROJ
    pairs = [[ld_bf(source, index + split * stride, CM_DEV) for index in indices] for split in range(4)]
    values = pairs[0]
    for part in pairs[1:]:
        values = [bf16r(left + right) for left, right in zip(values, part)]
    return [[value.bitcast(fx.Int32)] for value in values]


@flyc.jit
def kda_head(c, req, h, lds, kpt=KPT, pre=None):
    """One (request, head) task; ``lds`` = ``lds_floats(L)`` f32 words. ``pre``: ``head_issue``'s two
    vectors of this (request, head), issued already."""
    L, tid = c["L"], c["tid"]
    state_bf16 = c["state_bf16"]
    ring = c["ring"]
    lane, wave = tid % 64, tid // 64
    a = c["args"]
    fa_l = lds
    qkl = lds + L * HD
    decay = lds + 3 * L * HD
    vloc = lds + 4 * L * HD
    ol = lds + 5 * L * HD
    beta = lds + 6 * L * HD
    parallel = c.get("gate_parallel", False)
    if const_expr(parallel):
        gate_scratch = beta + 16
    header = c.get("header")
    if const_expr(header is not None):
        acc_idx = uniform(header[2])
    else:
        acc_idx = uniform(ld_i32(a["num_acc"], req)) - 1
        st_idx, st_stride = a["st_idx"], a["st_stride"]
    if const_expr(ring):
        if const_expr(header is not None):
            slot_c = uniform(header[3])
            slot0 = uniform(header[5])
        else:
            slot_c = uniform(ld_i32(st_idx, req * st_stride))
            slot0 = uniform(ld_i32(st_idx, req * st_stride + acc_idx))
        ring_k = rsrc(
            a["ring_k"] + fx.Int64(fx.max(slot_c, 0)) * fx.Int64(a["rk_seq"]) * 2
        )
        ring_v = rsrc(
            a["ring_v"] + fx.Int64(fx.max(slot_c, 0)) * fx.Int64(a["rv_seq"]) * 2
        )
        ring_g = rsrc(
            a["ring_g"] + fx.Int64(fx.max(slot_c, 0)) * fx.Int64(a["rg_seq"]) * 4
        )
        ring_b = rsrc(
            a["ring_b"] + fx.Int64(fx.max(slot_c, 0)) * fx.Int64(a["rb_seq"]) * 4
        )
        ring_len = a["ring_len"]
    else:
        slot_c = uniform(ld_i32(a["init_slot"], req))
        slot0 = slot_c
        ring_k = ring_v = ring_g = ring_b = ring_len = None
    live0 = slot0 >= 0
    has_c = slot_c >= 0

    # inputs that need no hand-off, issued first: f_b rows, constants, the state
    fr = h * HD + wave * 16 + lane % 16
    fbw = (fr * HD + (lane // 16) * 32) // 2
    assert pre is None or (ring and not state_bf16)
    if const_expr(pre is None):
        fb = [
            fx.Vector(
                bo.buffer_load(rsrc(a["w_fb"]), fbw + 4 * q, vec_width=4, dtype=T.i32)
            )
            for q in range(4)
        ]
    else:
        pfb, pst = pre
        fb = [
            fx.Vector.from_elements([pfb[4 * q + e] for e in range(4)], fx.Int32)
            for q in range(4)
        ]
    aa = hw_exp2(ld_f32(a["a_log"], h) * fx.Float32(LOG2E))
    dt_bias = a["dt_bias"]
    dtb = [ld_f32(dt_bias, h * HD + wave * 16 + 4 * (lane // 16) + i) for i in range(4)]
    lpr, rpt = _split(kpt)
    offs = tuple(1 << b for b in reversed(range(lpr.bit_length() - 1)))
    grp = tid // lpr
    k0 = (tid % lpr) * kpt
    rs_ptr = a["rstate"] if ring else a["rstate0"]
    rs_seq = a["rs_seq"] if ring else a["rs0_seq"]
    eb = 2 if state_bf16 else 4
    base0 = rsrc(rs_ptr + fx.Int64(fx.max(slot0, 0)) * fx.Int64(rs_seq) * eb)
    st = []
    for i in range_constexpr(rpt):
        row = []
        for q in range_constexpr(kpt // 4):
            idx = (h * HD + grp * rpt + i) * HD + k0 + 4 * q
            if const_expr(state_bf16):
                v = fx.Vector(bo.buffer_load(base0, idx // 2, vec_width=2, dtype=T.i32))
                f0, f1 = bf2_f32(v[0])
                f2, f3 = bf2_f32(v[1])
                row += [live0.select(x, fx.Float32(0.0)) for x in (f0, f1, f2, f3)]
            else:
                if const_expr(pre is None):
                    v = fx.Vector(bo.buffer_load(base0, idx, vec_width=4, dtype=T.f32))
                else:
                    w0 = (i * (kpt // 4) + q) * 4
                    v = [pst[w0 + e] for e in range(4)]
                row += [live0.select(v[e], fx.Float32(0.0)) for e in range(4)]
        st.append(row)

    if const_expr("ip_ready" in c):
        if tid < 24:
            group = tid // 4
            tile = (group < 4).select(group * NH + h, group + 44)
            c["poll"]([(c["ip_ready"], tile * 16 + tid % 4, 1)], wave_agrees=Agrees.OWN_ADDRESS)
        gpu.barrier()
    # conv: channel (part, d); the conv state is read only, the verify windows go to SGLang's accept
    if tid < 3 * HD:
        part = tid // HD
        d = tid % HD
        chan = part * PROJ + h * HD + d
        cs = a["conv_st"] + fx.Int64(fx.max(slot_c, 0)) * fx.Int64(a["cs_seq"]) * 2
        co = chan * a["cs_dim"]
        cs_tok = a["cs_tok"]
        cw = fx.Vector(
            bo.buffer_load(rsrc(a["conv_w"]), chan * CONV_W, vec_width=4, dtype=T.f32)
        )
        win = [ld_bf(cs, co + (acc_idx + j) * cs_tok) for j in range(CONV_W - 1)]
        xs = load_projection(c, [(req * L + j) * NPROJ + chan for j in range(L)])
        xv = [f32_of(xs[j][0]) for j in range(L)]
        seq = win + xv
        w_row = uniform(header[4]) if const_expr(header is not None) else uniform(ld_i32(a["win_row"], req))
        if has_c & (w_row >= 0):
            # token j's window: the CONV_W - 1 inputs up to and including token j
            wb = rsrc(
                a["conv_win"] + fx.Int64(fx.max(w_row, 0)) * fx.Int64(a["cw_seq"]) * 2
            )
            cw_tok, cw_q = a["cw_tok"], a["cw_q"]
            for j in range_constexpr(L):
                for q in range_constexpr(CONV_W - 1):
                    bo.buffer_store(
                        fx.Float32(seq[j + 1 + q]).to(fx.BFloat16),
                        wb,
                        j * cw_tok + q * cw_q + chan,
                    )
        for j in range_constexpr(L):
            acc = fx.Float32(0.0)
            for q in range_constexpr(CONV_W):
                acc = acc + cw[q] * seq[j + q]
            o = bf16r(acc * sigmoid(acc))
            if const_expr(ring):
                at = (h * ring_len + j) * HD + d
                if has_c & (part == 1):
                    bo.buffer_store(fx.Float32(o).to(fx.BFloat16), ring_k, at)
                if has_c & (part == 2):
                    bo.buffer_store(fx.Float32(o).to(fx.BFloat16), ring_v, at)
            if part < 2:
                fx.ptr_store(o, qkl + ((2 * j + part) * HD + d))
            if part == 2:
                fx.ptr_store(o, vloc + (j * HD + d))

    # gates: f_a [L][128] and beta
    if const_expr(parallel):
        if tid >= 3 * HD:
            offset = tid - 3 * HD
            combined = load_projection(c,
                [
                    (req * L + token) * NPROJ + base + offset
                    for base in (FA_0, G2_0 + h * HD)
                    for token in range(L)
                ],
            )
            for token in range_constexpr(L):
                fx.ptr_store(f32_of(combined[token][0]), fa_l + token * HD + offset)
                fx.ptr_store(
                    sigmoid(f32_of(combined[L + token][0])),
                    gate_scratch + token * HD + offset,
                )
            if offset < L:
                beta_in = load_projection(c, [(req * L + offset) * NPROJ + BETA_0 + h])
                beta_val = sigmoid(f32_of(beta_in[0][0]))
                fx.ptr_store(beta_val, beta + offset)
                if has_c:
                    bo.buffer_store(beta_val, ring_b, h * ring_len + offset)
    else:
        n_fa = L * HD
        for i in range_constexpr((n_fa + THREADS - 1) // THREADS):
            e = fx.min(tid + THREADS * i, n_fa - 1)
            got = c["poll"]([(c["proj"], (req * L + e // HD) * NPROJ + FA_0 + e % HD, 1)], wave_agrees=Agrees.OWN_ADDRESS)
            if tid + THREADS * i < n_fa:
                fx.ptr_store(f32_of(got[0][0]), fa_l + e)
        if tid < L:
            b = sigmoid(
                f32_of(
                    c["poll"]([(c["proj"], (req * L + tid) * NPROJ + BETA_0 + h, 1)], wave_agrees=Agrees.OWN_ADDRESS)[0][0]
                )
            )
            fx.ptr_store(b, beta + tid)
            if const_expr(ring):
                if has_c:
                    bo.buffer_store(b, ring_b, h * ring_len + tid)
    gpu.barrier()
    _fine(c, "kd conv")
    t = fx.min(lane % 16, L - 1)
    gacc = fx.Vector.filled(4, 0.0, fx.Float32)
    for q in range_constexpr(4):
        kb = (lane // 16) * 32 + 8 * q
        xb = fx.Vector.from_elements(
            [fx.ptr_load(fa_l + (t * HD + kb + e)) for e in range(8)], fx.Float32
        ).to(fx.BFloat16)
        gacc = mfma_bf16(fb[q].bitcast(fx.BFloat16), xb, gacc)
    for i in range_constexpr(4):
        kk = wave * 16 + 4 * (lane // 16) + i
        g = bf16r(gacc[i]) + dtb[i]
        gate = fx.Float32(c["lb"]) * sigmoid(aa * g)
        if lane % 16 < L:
            fx.ptr_store(hw_exp2(gate * fx.Float32(LOG2E)), decay + (t * HD + kk))
            if const_expr(ring):
                if has_c:
                    bo.buffer_store(gate, ring_g, (h * ring_len + t) * HD + kk)
    # l2norm: q / k row r (2 L rows of 128) on wave r % 8
    for rr in range_constexpr((2 * L + WAVES - 1) // WAVES):
        row = fx.min(wave + WAVES * rr, 2 * L - 1)
        x0 = fx.ptr_load(qkl + (row * HD + lane))
        x1 = fx.ptr_load(qkl + (row * HD + 64 + lane))
        ss = butterfly(x0 * x0 + x1 * x1, (32, 16, 8, 4, 2, 1))
        sc = hw_rsq(ss + fx.Float32(1e-6))
        sc = (row % 2 == 0).select(sc * fx.Float32(HD**-0.5), sc)
        if wave + WAVES * rr < 2 * L:
            fx.ptr_store(x0 * sc, qkl + (row * HD + lane))
            fx.ptr_store(x1 * sc, qkl + (row * HD + 64 + lane))
    gpu.barrier()
    _fine(c, "kd gate")

    # recurrence: rows grp * rpt .., K columns k0 .. k0 + kpt
    def dot(x, y):
        acc = x[0] * y[0]
        for e in range_constexpr(1, kpt):
            acc = acc + x[e] * y[e]
        return acc

    def lds_vec(at):
        return [
            x
            for q in range(kpt // 4)
            for x in fx.Vector(
                fx.ptr_load(at + 4 * q, result_type=fx.Vector.make_type(4, fx.Float32))
            )
        ]

    for j in range_constexpr(L):
        qv = lds_vec(qkl + ((2 * j) * HD + k0))
        kv = lds_vec(qkl + ((2 * j + 1) * HD + k0))
        dk = lds_vec(decay + (j * HD + k0))
        bj = fx.ptr_load(beta + j)
        if const_expr(not ring):
            dst_slot = uniform(ld_i32(st_idx, req * st_stride + j))
            live_d = dst_slot >= 0
            base_d = rsrc(
                a["rstate"] + fx.Int64(fx.max(dst_slot, 0)) * fx.Int64(a["rs_seq"]) * eb
            )
        for i in range_constexpr(rpt):
            r = grp * rpt + i
            s_ = [st[i][e] * dk[e] for e in range(kpt)]
            p = butterfly(dot(s_, kv), offs)
            vn = (fx.ptr_load(vloc + (j * HD + r)) - p) * bj
            s_ = [s_[e] + vn * kv[e] for e in range(kpt)]
            o = butterfly(dot(s_, qv), offs)
            o = live0.select(bf16r(o), fx.Float32(0.0))
            st[i] = s_
            if const_expr(not ring):
                if live_d:
                    for q in range_constexpr(kpt // 4):
                        idx = (h * HD + r) * HD + k0 + 4 * q
                        if const_expr(state_bf16):
                            pair = fx.Vector.from_elements(
                                [
                                    bf16_pair(s_[4 * q], s_[4 * q + 1]).bitcast(
                                        fx.Int32
                                    ),
                                    bf16_pair(s_[4 * q + 2], s_[4 * q + 3]).bitcast(
                                        fx.Int32
                                    ),
                                ],
                                fx.Int32,
                            )
                            bo.buffer_store(pair, base_d, idx // 2)
                        else:
                            vec = fx.Vector.from_elements(
                                [s_[4 * q + e] for e in range(4)], fx.Float32
                            )
                            bo.buffer_store(vec, base_d, idx)
            if lane % lpr == 0:
                fx.ptr_store(o, ol + (j * HD + r))
    gpu.barrier()
    _fine(c, "kd rec")

    # gated RMSNorm: wave j = token j
    for jj in range_constexpr((L + WAVES - 1) // WAVES):
        j = fx.min(wave + WAVES * jj, L - 1)
        x0 = fx.ptr_load(ol + (j * HD + lane))
        x1 = fx.ptr_load(ol + (j * HD + 64 + lane))
        ss = butterfly(x0 * x0 + x1 * x1, (32, 16, 8, 4, 2, 1))
        rr_ = hw_rsq(ss * fx.Float32(1.0 / HD) + fx.Float32(c["onorm_eps"]))
        if const_expr(parallel):
            activations = [
                fx.ptr_load(gate_scratch + j * HD + lane + 64 * part)
                for part in range(2)
            ]
        else:
            g2 = c["poll"](
                [
                    (c["proj"], (req * L + j) * NPROJ + G2_0 + h * HD + lane + 64 * u, 1)
                    for u in range(2)
                ],
                wave_agrees=Agrees.OWN_ADDRESS,
            )
        if wave + WAVES * jj < L:
            on_w, core_out = a["on_w"], rsrc(a["core_out"])
            for u, x in ((0, x0), (1, x1)):
                e = lane + 64 * u
                y = x * rr_ * ld_bf(on_w, e) * (
                    activations[u] if parallel else sigmoid(f32_of(g2[u][0]))
                )
                bo.buffer_store(
                    y.to(fx.BFloat16),
                    core_out,
                    (req * L + j) * PROJ + h * HD + e,
                    cache_modifier=CM_DEV,
                )
    if const_expr("kdone" in c):
        # o_proj in the same launch reads this head's core_out (possibly on another XCD)
        rocdl.s_waitcnt(vmcnt=0)
        gpu.barrier()
        if tid == 0:
            c["put"](c["kdone"], req * NH + h, fx.Int32(1))
    gpu.barrier()


@flyc.jit
def kda_heads(c, lds, base=0, kpt=KPT, pre=None):
    """Every (request, head) task of the launch, task t on CTA (t + base) % BLOCKS. ``pre``: ``kda_head``'s,
    of the CTA's one task (at most BLOCKS tasks then)."""
    for task in range(first_task(c["bid"], base), (c["S"] // c["L"]) * NH, BLOCKS):
        kda_head(c, task // NH, task % NH, lds, kpt, pre)


# ---- a head on ``split`` CTAs (OPT_HEAD_SPLIT2 / 4), ring builds with an f32 state: a part owns HD / split state rows
# and runs their recurrence, which no other row enters; every part makes the head's q, k, gates and l2norm itself. Part 0
# makes the head's ring and window writes (a part its own v rows') and, once the other parts' outputs are in, the norm.


def split_rows(split):
    return HD // split


@flyc.jit
def _gates(c, h, lead, has_c, fa_l, qkl, decay, fb, aa, dtb, ring_g, ring_len):
    """A part's gate MFMAs (decay to LDS, the lead part's gates to the ring) and the q / k l2norms."""
    L, tid = c["L"], c["tid"]
    lane, wave = tid % 64, tid // 64
    t = fx.min(lane % 16, L - 1)
    gacc = fx.Vector.filled(4, 0.0, fx.Float32)
    for q in range_constexpr(4):
        kb = (lane // 16) * 32 + 8 * q
        xb = fx.Vector.from_elements(
            [fx.ptr_load(fa_l + (t * HD + kb + e)) for e in range(8)], fx.Float32
        ).to(fx.BFloat16)
        gacc = mfma_bf16(fb[q].bitcast(fx.BFloat16), xb, gacc)
    for i in range_constexpr(4):
        kk = wave * 16 + 4 * (lane // 16) + i
        g = bf16r(gacc[i]) + dtb[i]
        gate = fx.Float32(c["lb"]) * sigmoid(aa * g)
        if lane % 16 < L:
            fx.ptr_store(hw_exp2(gate * fx.Float32(LOG2E)), decay + (t * HD + kk))
            if has_c & lead:
                bo.buffer_store(gate, ring_g, (h * ring_len + t) * HD + kk)
    for rr in range_constexpr((2 * L + WAVES - 1) // WAVES):
        row = fx.min(wave + WAVES * rr, 2 * L - 1)
        x0 = fx.ptr_load(qkl + (row * HD + lane))
        x1 = fx.ptr_load(qkl + (row * HD + 64 + lane))
        ss = butterfly(x0 * x0 + x1 * x1, (32, 16, 8, 4, 2, 1))
        sc = hw_rsq(ss + fx.Float32(1e-6))
        sc = (row % 2 == 0).select(sc * fx.Float32(HD**-0.5), sc)
        if wave + WAVES * rr < 2 * L:
            fx.ptr_store(x0 * sc, qkl + (row * HD + lane))
            fx.ptr_store(x1 * sc, qkl + (row * HD + 64 + lane))


@flyc.jit
def _rows(c, req, h, lead, live0, works, r, k0, kpt, offs, lpr, qkl, decay, vloc, ol, beta, st):
    """The recurrence of a part's state rows; their outputs to the lead part's LDS or to ``kdo``."""
    L, tid = c["L"], c["tid"]
    lane = tid % 64

    def dot(x, y):
        acc = x[0] * y[0]
        for e in range_constexpr(1, kpt):
            acc = acc + x[e] * y[e]
        return acc

    def lds_vec(at):
        return [
            x
            for q in range(kpt // 4)
            for x in fx.Vector(
                fx.ptr_load(at + 4 * q, result_type=fx.Vector.make_type(4, fx.Float32))
            )
        ]

    if works:
        s_ = list(st)
        for j in range_constexpr(L):
            qv = lds_vec(qkl + ((2 * j) * HD + k0))
            kv = lds_vec(qkl + ((2 * j + 1) * HD + k0))
            dk = lds_vec(decay + (j * HD + k0))
            bj = fx.ptr_load(beta + j)
            s_ = [s_[e] * dk[e] for e in range(kpt)]
            p = butterfly(dot(s_, kv), offs)
            vn = (fx.ptr_load(vloc + (j * HD + r)) - p) * bj
            s_ = [s_[e] + vn * kv[e] for e in range(kpt)]
            o = butterfly(dot(s_, qv), offs)
            o = live0.select(bf16r(o), fx.Float32(0.0))
            if lane % lpr == 0:
                if lead:
                    fx.ptr_store(o, ol + (j * HD + r))
                else:
                    c["put"](c["kdo"], ((req * NH + h) * L + j) * HD + r, o)
    gpu.barrier()
    _fine(c, "kd rec")


@flyc.jit
def kda_part(c, req, h, part, split, lds):
    """Part ``part`` of a (request, head) task: ``kda_head``'s math and summation order on state rows
    part HD / split .. ."""
    kpt = KPT
    L, tid = c["L"], c["tid"]
    lane, wave = tid % 64, tid // 64
    a = c["args"]
    nrow, lead = split_rows(split), part == 0
    r0 = part * nrow
    fa_l = lds
    qkl = lds + L * HD
    decay = lds + 3 * L * HD
    vloc = lds + 4 * L * HD
    ol = lds + 5 * L * HD
    beta = lds + 6 * L * HD
    acc_idx = uniform(ld_i32(a["num_acc"], req)) - 1
    st_idx, st_stride = a["st_idx"], a["st_stride"]
    slot_c = uniform(ld_i32(st_idx, req * st_stride))
    slot0 = uniform(ld_i32(st_idx, req * st_stride + acc_idx))

    def ring(name, seq, size):
        return rsrc(a[name] + fx.Int64(fx.max(slot_c, 0)) * fx.Int64(a[seq]) * size)

    ring_k, ring_v = ring("ring_k", "rk_seq", 2), ring("ring_v", "rv_seq", 2)
    ring_g, ring_b = ring("ring_g", "rg_seq", 4), ring("ring_b", "rb_seq", 4)
    ring_len = a["ring_len"]
    live0, has_c = slot0 >= 0, slot_c >= 0

    # inputs that need no hand-off, issued first: f_b rows, constants, the part's state rows
    fr = h * HD + wave * 16 + lane % 16
    fbw = (fr * HD + (lane // 16) * 32) // 2
    fb = [
        fx.Vector(
            bo.buffer_load(rsrc(a["w_fb"]), fbw + 4 * q, vec_width=4, dtype=T.i32)
        )
        for q in range(4)
    ]
    aa = hw_exp2(ld_f32(a["a_log"], h) * fx.Float32(LOG2E))
    dt_bias = a["dt_bias"]
    dtb = [ld_f32(dt_bias, h * HD + wave * 16 + 4 * (lane // 16) + i) for i in range(4)]
    lpr = HD // kpt
    offs = tuple(1 << b for b in reversed(range(lpr.bit_length() - 1)))
    grp, k0 = tid // lpr, (tid % lpr) * kpt
    works = grp < nrow  # whole waves: nrow x lpr is a multiple of 64
    r = r0 + fx.min(grp, nrow - 1)
    base0 = rsrc(a["rstate"] + fx.Int64(fx.max(slot0, 0)) * fx.Int64(a["rs_seq"]) * 4)
    st = []
    for q in range_constexpr(kpt // 4):
        v = fx.Vector(
            bo.buffer_load(
                base0, (h * HD + r) * HD + k0 + 4 * q, vec_width=4, dtype=T.f32
            )
        )
        st += [live0.select(v[e], fx.Float32(0.0)) for e in range(4)]

    # conv: the head's q and k channels, and v's of the part's rows
    kind, d = tid // HD, tid % HD
    if (tid < 2 * HD) | ((kind == 2) & (d >= r0) & (d < r0 + nrow)):
        chan = kind * PROJ + h * HD + d
        cs = a["conv_st"] + fx.Int64(fx.max(slot_c, 0)) * fx.Int64(a["cs_seq"]) * 2
        co = chan * a["cs_dim"]
        cs_tok = a["cs_tok"]
        cw = fx.Vector(
            bo.buffer_load(rsrc(a["conv_w"]), chan * CONV_W, vec_width=4, dtype=T.f32)
        )
        win = [ld_bf(cs, co + (acc_idx + j) * cs_tok) for j in range(CONV_W - 1)]
        xs = c["poll"]([(c["proj"], (req * L + j) * NPROJ + chan, 1) for j in range(L)], wave_agrees=Agrees.OWN_ADDRESS)
        seq = win + [f32_of(xs[j][0]) for j in range(L)]
        mine = lead | (kind == 2)
        w_row = uniform(ld_i32(a["win_row"], req))
        if has_c & (w_row >= 0) & mine:
            wb = rsrc(
                a["conv_win"] + fx.Int64(fx.max(w_row, 0)) * fx.Int64(a["cw_seq"]) * 2
            )
            cw_tok, cw_q = a["cw_tok"], a["cw_q"]
            for j in range_constexpr(L):
                for q in range_constexpr(CONV_W - 1):
                    bo.buffer_store(
                        fx.Float32(seq[j + 1 + q]).to(fx.BFloat16),
                        wb,
                        j * cw_tok + q * cw_q + chan,
                    )
        for j in range_constexpr(L):
            acc = fx.Float32(0.0)
            for q in range_constexpr(CONV_W):
                acc = acc + cw[q] * seq[j + q]
            o = bf16r(acc * sigmoid(acc))
            at = (h * ring_len + j) * HD + d
            if has_c & mine & (kind == 1):
                bo.buffer_store(fx.Float32(o).to(fx.BFloat16), ring_k, at)
            if has_c & (kind == 2):
                bo.buffer_store(fx.Float32(o).to(fx.BFloat16), ring_v, at)
            if kind < 2:
                fx.ptr_store(o, qkl + ((2 * j + kind) * HD + d))
            if kind == 2:
                fx.ptr_store(o, vloc + (j * HD + d))

    # gates: f_a [L][128] and beta, then the gate MFMAs and the l2norms, as ``kda_head``
    n_fa = L * HD
    for i in range_constexpr((n_fa + THREADS - 1) // THREADS):
        e = fx.min(tid + THREADS * i, n_fa - 1)
        got = c["poll"]([(c["proj"], (req * L + e // HD) * NPROJ + FA_0 + e % HD, 1)], wave_agrees=Agrees.OWN_ADDRESS)
        if tid + THREADS * i < n_fa:
            fx.ptr_store(f32_of(got[0][0]), fa_l + e)
    if tid < L:
        b = sigmoid(
            f32_of(
                c["poll"]([(c["proj"], (req * L + tid) * NPROJ + BETA_0 + h, 1)], wave_agrees=Agrees.OWN_ADDRESS)[0][0]
            )
        )
        fx.ptr_store(b, beta + tid)
        if has_c & lead:
            bo.buffer_store(b, ring_b, h * ring_len + tid)
    gpu.barrier()
    _fine(c, "kd conv")
    _gates(c, h, lead, has_c, fa_l, qkl, decay, fb, aa, dtb, ring_g, ring_len)
    gpu.barrier()
    _fine(c, "kd gate")

    _rows(c, req, h, lead, live0, works, r, k0, kpt, offs, lpr, qkl, decay, vloc, ol, beta, st)
    if lead:
        # the other parts' rows, then ``kda_head``'s gated RMSNorm: wave j = token j
        n_in = L * (HD - nrow)
        for i in range_constexpr((n_in + THREADS - 1) // THREADS):
            e = fx.min(tid + THREADS * i, n_in - 1)
            j, rr = e // (HD - nrow), nrow + e % (HD - nrow)
            got = c["poll"]([(c["kdo"], ((req * NH + h) * L + j) * HD + rr, 1)], wave_agrees=Agrees.OWN_ADDRESS)
            if tid + THREADS * i < n_in:
                fx.ptr_store(f32_of(got[0][0]), ol + (j * HD + rr))
        gpu.barrier()
        for jj in range_constexpr((L + WAVES - 1) // WAVES):
            j = fx.min(wave + WAVES * jj, L - 1)
            x0 = fx.ptr_load(ol + (j * HD + lane))
            x1 = fx.ptr_load(ol + (j * HD + 64 + lane))
            ss = butterfly(x0 * x0 + x1 * x1, (32, 16, 8, 4, 2, 1))
            rr_ = hw_rsq(ss * fx.Float32(1.0 / HD) + fx.Float32(c["onorm_eps"]))
            g2 = c["poll"](
                [
                    (
                        c["proj"],
                        (req * L + j) * NPROJ + G2_0 + h * HD + lane + 64 * u,
                        1,
                    )
                    for u in range(2)
                ],
                wave_agrees=Agrees.OWN_ADDRESS,
            )
            if wave + WAVES * jj < L:
                on_w, core_out = a["on_w"], rsrc(a["core_out"])
                for u, x in ((0, x0), (1, x1)):
                    e = lane + 64 * u
                    y = x * rr_ * ld_bf(on_w, e) * sigmoid(f32_of(g2[u][0]))
                    bo.buffer_store(
                        y.to(fx.BFloat16),
                        core_out,
                        (req * L + j) * PROJ + h * HD + e,
                        cache_modifier=CM_DEV,
                    )
        rocdl.s_waitcnt(vmcnt=0)
        gpu.barrier()
        if tid == 0:
            c["put"](c["kdone"], req * NH + h, fx.Int32(1))
    gpu.barrier()


# ---- OPT_HEAD_AHEAD: a part's reads ahead of its wait for PROJ. The small ones wait beside in_proj's tile (``part_inputs``),
# the f_b and state rows go into the LDS in_proj's x leaves while its K slices merge (``part_weights``)
CIN = 320  # conv inputs a token: the head's q and k channels, then v's of the part's rows
N_TAB = len(KDA_PTRS) + len(KDA_INTS)
M_SC = 2 * N_TAB + 2  # +1 .. +4: slot_c, slot0, w_row, exp2(a_log)
M_DTB = M_SC + 8
M_ON = M_DTB + HD
M_CW = M_ON + HD
M_WIN = M_CW + 4 * CIN
META_WORDS = M_WIN + (CONV_W - 1) * CIN


def ahead_floats(L, split):
    """f32 words of LDS a part uses with its reads ahead: ``lds_floats``, conv inputs, g2, raw betas, f_b, state."""
    return lds_floats(L) + L * (CIN + HD) + 16 + HD * HD // 2 + split_rows(split) * HD


def _ahead_ptrs(L, lds):
    cin = lds + lds_floats(L)
    g2 = cin + L * CIN
    rb = g2 + L * HD
    fb = rb + 16
    return cin, g2, rb, fb, fb + HD * HD // 2


class _LdsArgs:
    """``pre_attn._KdaArgs`` from the copy ``part_inputs`` left in LDS."""

    def __init__(self, ml):
        self.ml = ml

    def __getitem__(self, k):
        if k in KDA_PTRS:
            at = self.ml + 2 * KDA_PTRS.index(k)
            hi = fx.Int64(uniform(fx.ptr_load(at + 1))) << 32
            return hi | fx.Int64(fx.Uint32(uniform(fx.ptr_load(at))))
        return uniform(fx.ptr_load(self.ml + 2 * (len(KDA_PTRS) + KDA_INTS.index(k))))


def _conv_of(tid, h, r0, nrow):
    """Conv thread ``tid`` < 2 HD + nrow: (its part q / k / v, channel in the head, channel)."""
    ct = fx.min(tid, 2 * HD + nrow - 1)
    kind = fx.min(ct // HD, 2)
    d = (ct < 2 * HD).select(ct % HD, r0 + ct - 2 * HD)
    return kind, d, kind * PROJ + h * HD + d


@flyc.jit
def part_inputs(L, tid, tab, req, h, part, split, ml):
    """The argument table and a part's small inputs -> LDS ``ml`` (``META_WORDS`` i32)."""
    nrow = split_rows(split)
    if tid < N_TAB:
        v = fx.Vector(bo.buffer_load(rsrc(tab), 2 * tid, vec_width=2, dtype=T.i32))
        fx.ptr_store(v, ml + 2 * tid)
    gpu.barrier()
    a = _LdsArgs(ml)
    at = req * a["st_stride"]
    n_acc, s_c = ld_i32(a["num_acc"], req), ld_i32(a["st_idx"], at)
    w_row = ld_i32(a["win_row"], req)
    chan = _conv_of(tid, h, part * nrow, nrow)[2]
    cw = fx.Vector(
        bo.buffer_load(rsrc(a["conv_w"]), chan * CONV_W, vec_width=4, dtype=T.i32)
    )
    e = fx.min(tid, HD - 1)
    dtb, on = ld_f32(a["dt_bias"], h * HD + e), ld_bf(a["on_w"], e)
    a_log = ld_f32(a["a_log"], h)
    acc_idx, slot_c = uniform(n_acc) - 1, uniform(s_c)
    slot0 = ld_i32(a["st_idx"], at + acc_idx)
    cs = a["conv_st"] + fx.Int64(fx.max(slot_c, 0)) * fx.Int64(a["cs_seq"]) * 2
    co, cs_tok = chan * a["cs_dim"], a["cs_tok"]
    win = [ld_bf(cs, co + (acc_idx + j) * cs_tok) for j in range(CONV_W - 1)]
    if tid == 0:
        aa = hw_exp2(a_log * fx.Float32(LOG2E))
        fx.ptr_store(slot_c, ml + (M_SC + 1))
        fx.ptr_store(slot0, ml + (M_SC + 2))
        fx.ptr_store(w_row, ml + (M_SC + 3))
        fx.ptr_store(aa.bitcast(fx.Int32), ml + (M_SC + 4))
    if tid < HD:
        fx.ptr_store(dtb.bitcast(fx.Int32), ml + (M_DTB + tid))
        fx.ptr_store(on.bitcast(fx.Int32), ml + (M_ON + tid))
    if tid < 2 * HD + nrow:
        fx.ptr_store(cw, ml + (M_CW + 4 * tid))
        for j in range_constexpr(CONV_W - 1):
            fx.ptr_store(win[j].bitcast(fx.Int32), ml + (M_WIN + j * CIN + tid))
    gpu.barrier()


@flyc.jit
def part_weights(L, tid, req, h, part, split, lds, ml, w0=0):
    """The head's f_b rows and the part's state rows from memory straight into LDS, by waves ``w0`` .. 7: no registers.
    ``kda_parts`` waits for them."""
    # opaque: the lane math otherwise moves ahead of the in_proj task, into registers its weights fill
    tid = fresh(tid)
    a, nrow, nw = _LdsArgs(ml), split_rows(split), WAVES - w0
    lane, wave = tid % 64, tid // 64
    fb_l, st_l = _ahead_ptrs(L, lds)[3:]
    slot0 = uniform(fx.ptr_load(ml + (M_SC + 2)))
    fb_r = rsrc(a["w_fb"] + fx.Int64(h * HD * HD * 2))
    st_r = rsrc(
        a["rstate"]
        + fx.Int64(fx.max(slot0, 0)) * fx.Int64(a["rs_seq"]) * 4
        + fx.Int64((h * HD + part * nrow) * HD * 4)
    )
    for r, dst, n in ((fb_r, fb_l, HD * HD * 2 // 1024), (st_r, st_l, nrow * HD * 4 // 1024)):
        for i in range_constexpr((n + nw - 1) // nw):
            j = i * nw + wave - w0  # the wave's 1 KB
            if j < n:
                rocdl.raw_ptr_buffer_load_lds(
                    r, (dst + uniform(j) * 256).llvm_ptr, 16, (j * 64 + lane) * 16, fx.Int32(0), 0, 0
                )


def _take_unit(L, u, req, h, r0, nrow):
    """PROJ pairs 2 u and 2 u + 1 of a part's inputs: (first PROJ index, f32 offset from the part's LDS, by section)."""
    n_fa, n_cv, n_b = L * HD // 2, L * (2 * HD + nrow) // 2, L
    ncv2 = (2 * HD + nrow) // 2
    ua = fx.min(u, n_fa - 1)
    ub = fx.min(fx.max(u - n_fa, 0), n_cv - 1)
    uc = fx.min(fx.max(u - n_fa - n_cv, 0), n_b - 1)
    ud = fx.max(u - n_fa - n_cv - n_b, 0)
    q2 = HD // 2
    j, m = ub // ncv2, ub % ncv2
    col = (m < HD).select((m // q2) * PROJ + h * HD + 2 * (m % q2), 2 * PROJ + h * HD + r0 + 2 * (m - HD))
    base = lds_floats(L)
    pa = ((req * L + ua // q2) * NPROJ + FA_0 + 2 * (ua % q2), 2 * ua)
    pb = ((req * L + j) * NPROJ + col, base + j * CIN + 2 * m)
    # (the pair the producer stores: past the last beta nothing comes)
    pc = ((req * L + uc) * NPROJ + BETA_0 + h - h % 2, base + L * (CIN + HD) + 2 * uc)
    pd = ((req * L + ud // q2) * NPROJ + G2_0 + h * HD + 2 * (ud % q2), base + L * CIN + 2 * ud)
    in_a, in_b, in_c = u < n_fa, u < n_fa + n_cv, u < n_fa + n_cv + n_b
    return [in_a.select(x, in_b.select(y, in_c.select(z, w))) for x, y, z, w in zip(pa, pb, pc, pd)]


@flyc.jit
def kda_part_ahead(c, req, h, part, split, lds, ml):
    """``kda_part`` with its reads ahead: the same math in the same order. PROJ in one round of polls, the other parts'
    outputs in another, and no address looked up between them."""
    kpt = KPT
    L, tid = c["L"], c["tid"]
    lane, wave = tid % 64, tid // 64
    a = _LdsArgs(ml)
    nrow, lead = split_rows(split), part == 0
    r0 = part * nrow
    fa_l, qkl, decay = lds, lds + L * HD, lds + 3 * L * HD
    vloc, ol, beta = lds + 4 * L * HD, lds + 5 * L * HD, lds + 6 * L * HD
    cin, g2_l, rb_l, fb_l, st_l = _ahead_ptrs(L, lds)
    slot_c = uniform(fx.ptr_load(ml + (M_SC + 1)))
    slot0 = uniform(fx.ptr_load(ml + (M_SC + 2)))
    w_row = uniform(fx.ptr_load(ml + (M_SC + 3)))
    live0, has_c = slot0 >= 0, slot_c >= 0

    def ring(name, seq, size):
        return rsrc(a[name] + fx.Int64(fx.max(slot_c, 0)) * fx.Int64(a[seq]) * size)

    def vec(at):
        return fx.Vector(
            fx.ptr_load(at, result_type=fx.Vector.make_type(4, fx.Float32))
        )

    # PROJ: f_a, the conv inputs, beta and (the lead part) g2, two pairs a load
    n_in = L * (HD // 2 + (2 * HD + nrow) // 2 + 1)
    n_u = lead.select(fx.Int32(n_in + L * HD // 2), fx.Int32(n_in))
    per = (n_in + L * HD // 2 + THREADS - 1) // THREADS
    units = [
        _take_unit(L, fx.min(tid + THREADS * i, n_u - 1), req, h, r0, nrow)
        for i in range(per)
    ]
    got = c["poll"]([(c["proj"], u[0], 2) for u in units], wave_agrees=Agrees.OWN_ADDRESS)
    for i in range_constexpr(per):
        if tid + THREADS * i < n_u:
            fx.ptr_store(f32_of(got[i][0]), lds + units[i][1])
            fx.ptr_store(f32_of(got[i][1]), lds + (units[i][1] + 1))
    gpu.barrier()

    # conv: the head's q and k channels, and v's of the part's rows
    kind, d, chan = _conv_of(tid, h, r0, nrow)
    if tid < 2 * HD + nrow:
        cw = fx.Vector(
            fx.ptr_load(ml + (M_CW + 4 * tid), result_type=fx.Vector.make_type(4, fx.Int32))
        )
        seq = [
            f32_of(fx.ptr_load(ml + (M_WIN + j * CIN + tid))) for j in range(CONV_W - 1)
        ] + [fx.ptr_load(cin + (j * CIN + tid)) for j in range(L)]
        mine = lead | (kind == 2)
        if has_c & (w_row >= 0) & mine:
            wb = rsrc(
                a["conv_win"] + fx.Int64(fx.max(w_row, 0)) * fx.Int64(a["cw_seq"]) * 2
            )
            cw_tok, cw_q = a["cw_tok"], a["cw_q"]
            for j in range_constexpr(L):
                for q in range_constexpr(CONV_W - 1):
                    bo.buffer_store(
                        fx.Float32(seq[j + 1 + q]).to(fx.BFloat16),
                        wb,
                        j * cw_tok + q * cw_q + chan,
                    )
        ring_len = a["ring_len"]
        ring_k, ring_v = ring("ring_k", "rk_seq", 2), ring("ring_v", "rv_seq", 2)
        for j in range_constexpr(L):
            acc = fx.Float32(0.0)
            for q in range_constexpr(CONV_W):
                acc = acc + f32_of(cw[q]) * seq[j + q]
            o = bf16r(acc * sigmoid(acc))
            at = (h * ring_len + j) * HD + d
            if has_c & mine & (kind == 1):
                bo.buffer_store(fx.Float32(o).to(fx.BFloat16), ring_k, at)
            if has_c & (kind == 2):
                bo.buffer_store(fx.Float32(o).to(fx.BFloat16), ring_v, at)
            if kind < 2:
                fx.ptr_store(o, qkl + ((2 * j + kind) * HD + d))
            if kind == 2:
                fx.ptr_store(o, vloc + (j * HD + d))
    if tid < L:
        b = sigmoid(fx.ptr_load(rb_l + (2 * tid + h % 2)))
        fx.ptr_store(b, beta + tid)
        if has_c & lead:
            bo.buffer_store(b, ring("ring_b", "rb_seq", 4), h * a["ring_len"] + tid)
    gpu.barrier()
    _fine(c, "kd conv")

    fbw = ((wave * 16 + lane % 16) * HD + (lane // 16) * 32) // 2
    fb = [vec(fb_l + (fbw + 4 * q)).bitcast(fx.Int32) for q in range(4)]
    kk0 = wave * 16 + 4 * (lane // 16)
    dtb = [f32_of(fx.ptr_load(ml + (M_DTB + kk0 + i))) for i in range(4)]
    aa = f32_of(fx.ptr_load(ml + (M_SC + 4)))
    _gates(c, h, lead, has_c, fa_l, qkl, decay, fb, aa, dtb, ring("ring_g", "rg_seq", 4), a["ring_len"])
    gpu.barrier()
    _fine(c, "kd gate")
    lpr = HD // kpt
    offs = tuple(1 << b for b in reversed(range(lpr.bit_length() - 1)))
    grp, k0 = tid // lpr, (tid % lpr) * kpt
    rl = fx.min(grp, nrow - 1)
    st = [
        live0.select(v[e], fx.Float32(0.0))
        for q in range(kpt // 4)
        for v in [vec(st_l + (rl * HD + k0 + 4 * q))]
        for e in range(4)
    ]
    _rows(c, req, h, lead, live0, grp < nrow, r0 + rl, k0, kpt, offs, lpr, qkl, decay, vloc, ol, beta, st)
    if lead:
        # the other parts' rows, two a load, then ``kda_head``'s gated RMSNorm: wave j = token j
        n2 = (HD - nrow) // 2
        uo = fx.min(tid, L * n2 - 1)
        to = (uo // n2) * HD + nrow + 2 * (uo % n2)
        others = c["poll"]([(c["kdo"], (req * NH + h) * L * HD + to, 2)], wave_agrees=Agrees.OWN_ADDRESS)
        if tid < L * n2:
            fx.ptr_store(f32_of(others[0][0]), ol + to)
            fx.ptr_store(f32_of(others[0][1]), ol + (to + 1))
        gpu.barrier()
        core_out = rsrc(a["core_out"])
        for jj in range_constexpr((L + WAVES - 1) // WAVES):
            j = fx.min(wave + WAVES * jj, L - 1)
            x0 = fx.ptr_load(ol + (j * HD + lane))
            x1 = fx.ptr_load(ol + (j * HD + 64 + lane))
            ss = butterfly(x0 * x0 + x1 * x1, (32, 16, 8, 4, 2, 1))
            rr_ = hw_rsq(ss * fx.Float32(1.0 / HD) + fx.Float32(c["onorm_eps"]))
            if wave + WAVES * jj < L:
                for u, x in ((0, x0), (1, x1)):
                    e = lane + 64 * u
                    on, g2 = f32_of(fx.ptr_load(ml + (M_ON + e))), fx.ptr_load(g2_l + (j * HD + e))
                    y = x * rr_ * on * sigmoid(g2)
                    bo.buffer_store(
                        y.to(fx.BFloat16),
                        core_out,
                        (req * L + j) * PROJ + h * HD + e,
                        cache_modifier=CM_DEV,
                    )
        rocdl.s_waitcnt(vmcnt=0)
        gpu.barrier()
        if tid == 0:
            c["put"](c["kdone"], req * NH + h, fx.Int32(1))
    gpu.barrier()


@flyc.jit
def kda_parts(c, lds, split, ml=None):
    """Every part of every head, at most one a CTA: the lead parts on CTAs 0 .., then part 1's, .."""
    n = (c["S"] // c["L"]) * NH
    t = c["bid"]
    # the CTA may have made an in_proj tile just now: its pairs are all issued before one of its waves polls for them
    # (a polling wave can keep the others of its CTA from issuing)
    if const_expr(ml is not None):
        wait_vmem()  # ``part_weights``
    gpu.barrier()
    if t < n * split:
        if const_expr(ml is not None):
            kda_part_ahead(c, (t % n) // NH, (t % n) % NH, t // n, split, lds, ml)
        else:
            kda_part(c, (t % n) // NH, (t % n) % NH, t // n, split, lds)


def part_of(t, n_req, split):
    """CTA ``t``'s (request, head, part) under ``kda_parts``."""
    n = n_req * NH
    return (t % n) // NH, (t % n) % NH, t // n
