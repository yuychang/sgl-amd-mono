# SPDX-License-Identifier: Apache-2.0
"""One latent value that the kernel and SGLang round to neighbouring FP4 values, both rightly.

The MoE rounds the latent (its input times the down projection) to bf16, then every
32 columns to MXFP4: a power-of-two scale and the values below. An exact latent halfway
between two bf16 values becomes either of them, by the order its products are summed in.
Where those two also round to different FP4 values, two correct orders end one FP4 step
apart. A step is large, and all 16 experts read the latent: that row's output then
differs from SGLang's by 0.009 to 0.013, not 0.003.

``matched`` accepts such a value only with the proof that it is one, at most one an
input. The check then judges the output by its unchanged bound against SGLang's MoE on
the kernel's value. Every other difference is a fault.
"""

import math

import torch

VALUES = (0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0)  # E2M1's magnitudes, by code
BLOCK = 32
NEAR = 1e-5  # how far from the bf16 midpoint, relative; measured: at most 3e-6
MOST = 1  # values an input; never more than one in 512 runs


def block_codes(lat):
    """The E8M0 code of every block of [rows, 32 n] bf16 latents: the smallest power of
    two >= amax / 6 (``common.mx.e8m0_roundup``, AITER's rule)."""
    amax = lat.float().abs().unflatten(-1, (-1, BLOCK)).amax(-1)
    sixth = torch.tensor(1.0 / 6.0, dtype=torch.float32, device=lat.device)
    bits = (amax * sixth).view(torch.int32)
    return (((bits + 0x7FFFFF) >> 23) & 0xFF).clamp_max(254)


def scales(codes):
    """Every column's scale from its block's code."""
    return torch.exp2(codes.float() - 127.0).repeat_interleave(BLOCK, dim=-1)


def rounded(lat, codes):
    """The values the latents have in FP4 over ``codes``: to nearest, ties to even."""
    scale = scales(codes)
    q = lat.float() / scale
    values = torch.tensor(VALUES, device=lat.device)
    d = (q.abs()[..., None] - values).abs()
    odd = torch.arange(len(VALUES), device=lat.device) % 2
    nearest = d == d.min(-1, keepdim=True).values
    code = torch.where(nearest, odd, 2).argmin(-1)
    return torch.copysign(values[code], q) * scale


def unpacked(words, codes):
    """The kernel's LATQ words (eight values each, the first the lowest) -> values."""
    nibble = (words[..., None] >> (4 * torch.arange(8, device=words.device))) & 0xF
    v = torch.tensor(VALUES, device=words.device)[nibble & 7]
    return torch.where(nibble >= 8, -v, v).flatten(-2) * scales(codes)


def kernel_latent(k2, rows, peer_bytes, epoch):
    """What the last K2 launch at ``epoch`` left in this rank's LATQ -> (values, codes)."""
    from sgl_amd_mono.kimi_k3.gfx950.stages import moe

    offset, size = k2.peer_layout(rows)["latq"]
    offset += epoch % 2 * (k2.peer_bytes(rows) // 2)
    pairs = peer_bytes[offset : offset + size].view(torch.int32)
    words = pairs.view(rows, moe.LQ_WORDS, 2)[..., 0].clone()
    codes = words[:, moe.LAT // 8 :]
    return unpacked(words[:, : moe.LAT // 8], codes), codes


def _fault(have, want, lat, exact, scale):
    """Why one differing value is not a legitimate midpoint, or None. ``have``, ``want``:
    the two FP4 values over ``scale``; ``lat``: SGLang's bf16 latent; ``exact``: fp64."""
    if min(have, want) < 0 < max(have, want):
        return "the signs differ"
    have, want, exact, lat = abs(have), abs(want), abs(exact), abs(lat)
    if abs(VALUES.index(have) - VALUES.index(want)) != 1:
        return f"{have:g} and {want:g} are not one FP4 step apart"
    if exact == 0.0:
        return "the exact value is zero"
    step = 2.0 ** (math.floor(math.log2(exact)) - 7)  # bf16's, eight bits of mantissa
    low = math.floor(exact / step) * step
    away = abs(exact - (low + step / 2)) / exact
    if away > NEAR:
        return f"the exact value is {away:.1e} from the bf16 midpoint, limit {NEAR:.0e}"
    both = torch.tensor([[low, low + step] + [0.0] * (BLOCK - 2)], dtype=torch.float32)
    code = torch.tensor([[round(math.log2(scale)) + 127]])
    ends = sorted((rounded(both, code)[0, :2] / scale).tolist())
    if ends != sorted((have, want)) or lat not in (low, low + step):
        return f"the bf16 neighbours round to {ends[0]:g} and {ends[1]:g}, not to these"
    return None


def matched(have, have_codes, lat, exact):
    """SGLang's bf16 latent ``lat`` with the kernel's value where the two legitimately
    differ -> (the latent for the reference, a line a matched value, the faults).

    ``have``, ``have_codes``: ``kernel_latent``'s. ``exact``: the fp64 latent. With a
    fault nothing is matched."""
    codes = block_codes(lat)
    faults = [
        f"row {r} block {b}: the scale is 2^{int(have_codes[r, b]) - 127}, "
        f"SGLang's 2^{int(codes[r, b]) - 127}"
        for r, b in (have_codes != codes).nonzero().tolist()
    ]
    if faults:
        return lat, [], faults
    want, scale = rounded(lat, codes), scales(codes)
    places, notes = (have != want).nonzero().tolist(), []
    if len(places) > MOST:
        return lat, [], [f"{len(places)} latent values differ, at most {MOST} may"]
    for r, c in places:
        s = float(scale[r, c])
        h, q = float(have[r, c]) / s, float(want[r, c]) / s
        why = _fault(h, q, float(lat[r, c]), float(exact[r, c]), s)
        place = f"row {r} column {c}: the kernel took {h:g}, SGLang {q:g} (x {s:g})"
        if why:
            faults.append(f"{place}: {why}")
        else:
            notes.append(f"{place}, exact {float(exact[r, c]) / s:.7f}")
    if faults or not places:
        return lat, [], faults
    # the block as the kernel has it: these values round to themselves, the others are
    # SGLang's own after its rounding
    lat = lat.clone()
    for r, c in places:
        block = slice(c // BLOCK * BLOCK, (c // BLOCK + 1) * BLOCK)
        lat[r, block] = have[r, block].to(lat.dtype)
    assert torch.equal(rounded(lat, block_codes(lat)), have)
    return lat, notes, []
