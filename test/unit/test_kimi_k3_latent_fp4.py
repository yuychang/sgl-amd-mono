# SPDX-License-Identifier: Apache-2.0
"""What ``check_k2`` accepts where the kernel and SGLang quantize a latent differently
(``test/kernels/kimi_k3/latent_fp4.py``): the FP4 midpoint with its proof, nothing else."""

import importlib.util
from pathlib import Path

import pytest
import torch

PATH = Path(__file__).resolve().parents[1] / "kernels/kimi_k3/latent_fp4.py"
SPEC = importlib.util.spec_from_file_location("latent_fp4", PATH)
fp4 = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(fp4)

ROWS, COLUMNS, BF = 8, 3584, torch.bfloat16
# (SGLang's latent, the exact one, the kernel's FP4 value, SGLang's), over the block's
# scale, as measured on 8x MI355X with check_k2's weights on 256 inputs
MEASURED = [
    (1.75, 1.7460939, 1.5, 2.0),
    (0.251953125, 0.2509765, 0.0, 0.5),
    (-0.74609375, -0.7480490, -1.0, -0.5),
    (-1.7421875, -1.7460940, -2.0, -1.5),
    (-1.2578125, -1.2539070, -1.0, -1.5),
]


def latents(seed=0, scale=0.37):
    """An input's latents: (bf16 as SGLang rounds them, exact)."""
    g = torch.Generator().manual_seed(seed)
    exact = torch.randn(ROWS, COLUMNS, generator=g, dtype=torch.float64) * scale
    return exact.to(torch.float32).to(BF), exact


def put(lat, exact, row, column, case):
    """``case`` at one place, over the scale its block has -> the kernel's value there."""
    s = float(fp4.scales(fp4.block_codes(lat))[row, column])
    lat[row, column], exact[row, column] = case[0] * s, case[1] * s
    return case[2] * s


def quantized(lat):
    codes = fp4.block_codes(lat)
    return fp4.rounded(lat, codes), codes


def small(lat, row, start=0):
    """A column whose value does not set its block's scale."""
    for c in range(start, COLUMNS):
        b = c // fp4.BLOCK * fp4.BLOCK
        if lat[row, c].abs() < lat[row, b : b + fp4.BLOCK].abs().max():
            return c


def test_the_same_values_need_nothing():
    lat, exact = latents()
    have, codes = quantized(lat)
    got, notes, faults = fp4.matched(have, codes, lat, exact)
    assert got is lat and not notes and not faults


@pytest.mark.parametrize("case", MEASURED)
def test_the_measured_midpoints_are_matched_and_named(case):
    lat, exact = latents()
    row, column = 3, small(lat, 3, 700)
    value = put(lat, exact, row, column, case)
    have, codes = quantized(lat)
    assert have[row, column] != value
    have[row, column] = value
    got, notes, faults = fp4.matched(have, codes, lat, exact)
    assert not faults and len(notes) == 1
    assert (
        f"row {row} column {column}: the kernel took {case[2]:g}, SGLang {case[3]:g}"
        in notes[0]
    )
    # the reference reads the kernel's values, and only that block was touched
    assert torch.equal(fp4.rounded(got, fp4.block_codes(got)), have)
    block = column // fp4.BLOCK
    rest = [b for b in range(COLUMNS // fp4.BLOCK) if b != block]
    parts = lambda t: t.unflatten(-1, (-1, fp4.BLOCK))  # noqa: E731
    assert torch.equal(parts(got)[row, rest], parts(lat)[row, rest])


@pytest.mark.parametrize("step", (1, -1))
def test_a_value_moved_away_from_the_midpoint_is_rejected(step):
    lat, exact = latents()
    have, codes = quantized(lat)
    s = fp4.scales(codes)
    # 2.0 to 3.0 or to 1.5, from a latent well inside its own value's range
    at = ((lat.float().abs() / s - 2.0).abs() < 0.1).nonzero()[5].tolist()
    level = fp4.VALUES[fp4.VALUES.index(2.0) + step]
    have[at[0], at[1]] = torch.sign(have[at[0], at[1]]) * level * s[at[0], at[1]]
    got, notes, faults = fp4.matched(have, codes, lat, exact)
    assert (
        got is lat
        and not notes
        and len(faults) == 1
        and "from the bf16 midpoint" in faults[0]
    )


def test_a_midpoint_of_bf16_alone_is_rejected():
    """Halfway between two bf16 values that round to the same FP4 value."""
    lat, exact = latents()
    row, column = 2, small(lat, 2, 900)
    value = put(lat, exact, row, column, (1.0, 1.00390625, 1.5, 1.0))
    have, codes = quantized(lat)
    have[row, column] = value
    _, notes, faults = fp4.matched(have, codes, lat, exact)
    assert not notes and len(faults) == 1 and "bf16 neighbours round to" in faults[0]


def test_the_exact_value_has_to_be_within_the_limit():
    lat, exact = latents()
    row, column = 1, small(lat, 1, 100)
    near, exact_at = MEASURED[0], 1.74609375
    for off, ok in ((0.5 * fp4.NEAR, True), (2 * fp4.NEAR, False)):
        value = put(lat, exact, row, column, (near[0], exact_at * (1 + off), *near[2:]))
        have, codes = quantized(lat)
        have[row, column] = value
        _, notes, faults = fp4.matched(have, codes, lat, exact)
        assert bool(notes) == ok and bool(faults) != ok


def test_two_differing_values_in_one_input_are_rejected():
    """Each of them alone would be legitimate."""
    lat, exact = latents()
    places = [(0, small(lat, 0, 64)), (5, small(lat, 5, 2000))]
    values = [put(lat, exact, *at, case) for at, case in zip(places, MEASURED)]
    have, codes = quantized(lat)
    for (r, c), v in zip(places, values):
        have[r, c] = v
    got, notes, faults = fp4.matched(have, codes, lat, exact)
    assert (
        got is lat and not notes and faults == ["2 latent values differ, at most 1 may"]
    )


@pytest.mark.parametrize(
    "kernel, why", [(3.0, "one FP4 step apart"), (-2.0, "the signs differ")]
)
def test_more_than_a_step_or_another_sign_is_rejected(kernel, why):
    lat, exact = latents()
    row, column = 4, small(lat, 4, 300)
    value = put(lat, exact, row, column, (1.7421875, 1.7460939, kernel, 1.5))
    have, codes = quantized(lat)
    have[row, column] = value
    _, notes, faults = fp4.matched(have, codes, lat, exact)
    assert not notes and len(faults) == 1 and why in faults[0]


def test_another_block_scale_is_rejected():
    lat, exact = latents()
    have, codes = quantized(lat)
    theirs = codes.clone()
    theirs[6, 40] += 1
    got, notes, faults = fp4.matched(fp4.rounded(lat, theirs), theirs, lat, exact)
    assert (
        got is lat
        and not notes
        and len(faults) == 1
        and "row 6 block 40: the scale" in faults[0]
    )


def test_the_kernels_words_are_read_as_it_packs_them():
    lat, _ = latents(3)
    have, codes = quantized(lat)
    q = have / fp4.scales(codes)
    code = (q.abs()[..., None] == torch.tensor(fp4.VALUES)).int().argmax(-1)
    nibble = code + 8 * torch.signbit(q)
    words = (nibble.unflatten(-1, (-1, 8)).long() << (4 * torch.arange(8))).sum(-1)
    words = torch.where(words >= 1 << 31, words - (1 << 32), words).to(torch.int32)
    assert torch.equal(fp4.unpacked(words, codes), have)
