# SPDX-License-Identifier: Apache-2.0
"""The DCP8 attentions with a row's heads apart, on CPU: which steps they take, on how many blocks, what stays as it was."""

import re
from pathlib import Path

import pytest
import torch

from sgl_amd_mono.kimi_k31.gfx950 import dcp8, dcp8_attention
from sgl_amd_mono.kimi_k31.gfx950.dcp8_attention import host

BF = torch.bfloat16


@pytest.fixture
def launched(monkeypatch):
    calls = []

    class Ops:
        def attend(self, *args):
            calls.append(args)
            args[5].fill_(1), args[6].fill_(2)

        def attend_roles(self, *args):
            calls.append((*args, "roles"))
            args[5].fill_(1), args[6].fill_(2)

    monkeypatch.setattr(dcp8_attention, "ops", Ops)
    return calls


def _step(rows, **changed):
    return dict(
        q_nope=torch.zeros(host.HEADS, rows, host.LATENT, dtype=BF).transpose(0, 1),
        q_rope=torch.zeros(rows, host.HEADS, 192, dtype=BF)[..., 128:],
        kv=torch.zeros(7, 1, host.KV_BYTES, dtype=torch.uint8).view(torch.float8_e4m3fn),
        slots=torch.zeros(rows, 2048, dtype=torch.int32),
        lens=torch.ones(rows, dtype=torch.int32),
        sm_scale=0.5,
    ) | changed


def test_no_width_is_served_unless_the_limits_are_set(monkeypatch):
    monkeypatch.delenv(host.ENV, raising=False)
    assert host.served_widths(range(1, 289), 6) == ()
    monkeypatch.setenv(host.ENV, "48-108")
    assert host.served_widths(range(1, 289), 6) == tuple(range(48, 109, 6))
    assert host.served_widths(range(1, 289), 8) == tuple(range(48, 109, 8))
    assert host.served_widths((30, 54), 6, "50-128") == (54,)
    for limits in ("0-8", "60-48", "48-129"):
        with pytest.raises(ValueError):
            host.served_widths((), 6, limits)


def test_a_rows_heads_go_on_as_many_blocks_as_there_are():
    got = {rows: host.groups_of(rows) for rows in (30, 42, 43, 48, 84, 85, 86, 108, 128)}
    assert got == {30: 6, 42: 6, 43: 3, 48: 3, 84: 3, 85: 3, 86: 2, 108: 2, 128: 2}
    for rows in range(1, host.MAX_ROWS + 1):
        groups = host.groups_of(rows)
        assert groups * rows <= host.BLOCKS and host.HEADS % (host.WAVE_HEADS * groups) == 0


def test_a_step_it_takes_and_those_it_leaves(launched):
    apart = host.HeadsApart((48, 54, 96), torch.device("cpu"))
    assert sorted(c[8] for c in launched) == [2, 3]  # the warm-up: a launch a group count
    launched.clear()
    step = _step(54)
    out, lse = apart.attend(**step)
    assert out.shape == (54, 96, 512) and out.dtype == BF and lse.shape == (54, 96) and lse.dtype == torch.float32
    (q_nope, q_rope, kv, slots, lens, o, l, scale, groups), = launched
    assert q_nope is step["q_nope"] and q_rope is step["q_rope"] and slots is step["slots"] and lens is step["lens"]
    assert kv.shape == (7, 656) and kv.dtype == torch.uint8 and o is out and l is lse and (scale, groups) == (0.5, 3)
    launched.clear()
    assert apart.attend(**_step(60)) is None
    assert apart.attend(**_step(54, q_nope=torch.zeros(54, 96, 512))) is None
    assert apart.attend(**_step(54, kv=torch.zeros(7, 1, 576, dtype=torch.uint8))) is None
    assert not launched


def test_the_present_kernel_still_gets_every_other_step(launched):
    asked = []

    def present(**step):
        asked.append(len(step["q_nope"]))
        return "present" if asked[-1] <= 24 else None

    attend = host.first_of(host.HeadsApart((48,), torch.device("cpu")).attend, present)
    assert attend(**_step(24)) == "present" and attend(**_step(42)) is None
    assert attend(**_step(48))[0].shape == (48, 96, 512) and asked == [24, 42]


def test_the_launches_asked_for_come_first_and_the_present_one_stays_behind(launched, monkeypatch):
    present, cpu, widths = (lambda **step: "present"), torch.device("cpu"), range(1, 109)
    for env in (host.ENV, host.ROLES_ENV):
        monkeypatch.delenv(env, raising=False)
    assert host.install(widths, 6, cpu, present) is present
    monkeypatch.setenv(host.ENV, "48-108")
    monkeypatch.setenv(host.ROLES_ENV, "36-72")
    attend = host.install(widths, 6, cpu, present)
    launched.clear()
    took = {}
    for rows in (30, 36, 42, 48, 72, 78, 108):
        out = attend(**_step(rows))
        took[rows] = out if out == "present" else launched[-1][-1]
    assert took == {30: "present", 36: "roles", 42: "roles", 48: "roles", 72: "roles", 78: 3, 108: 2}
    assert [c[8] for c in launched] == [6, 6, 3, 3, 3, 2]  # blocks a row
    # a pool past 32-bit offsets is SGLang's, whatever is asked for
    far = torch.empty(0x7FFFFFFF // host.KV_BYTES + 1, 1, host.KV_BYTES, dtype=torch.uint8, device="meta")
    assert attend(**_step(48, kv=far)) == "present"


def test_the_roles_have_every_head_tile_and_column_once():
    text = dcp8_attention.sources()["roles.hip"]
    parts = {1: 4, 2: 2, 3: 1}
    line = re.search(r"PARTS = (TILES == 1 \? 4 : TILES == 2 \? 2 : 1);", text)
    assert line, "the waves of a head tile's columns"
    for tiles, body in ((1, r"TILES == 1\) return (.*?);"), (2, r"TILES == 2\) return (.*?);"), (3, r"    return (w >= 3.*?);")):
        rule = re.search(body, text)[1].replace("&&", "and")
        # C's a ? b : c, from the right
        while m := re.search(r"([^:?]*)\?([^:?]*):([^:?]*)$", rule):
            rule = rule[: m.start()] + f" ({m[2].strip()} if {m[1].strip()} else {m[3].strip()}) "
        of = [eval(rule, {"w": w}) for w in range(8)]
        assert sorted(p for p in of if p >= 0) == list(range(tiles * parts[tiles])), (tiles, of)
        assert all(p < 0 for p in of[:tiles]), "a scores wave has no columns"


def test_a_library_of_its_own_with_aiters_headers():
    src = dcp8_attention.sources()
    own = {"attention.hip", "roles.hip", "mla.h"}
    assert set(src) == {"device.h", *own, *dcp8_attention.OPUS} and not own & set(dcp8.sources())
    text = src["mla.h"]
    for name, value in (("Q_TILE_SIZE_", host.WAVE_HEADS), ("NUM_WARPS_", 8)):
        assert int(re.search(rf"int {name} = (\d+)", text)[1]) == value
    assert int(re.search(r"kRowBytes = (\d+)", text)[1]) == host.KV_BYTES
    assert int(re.search(r"D_NOPE_SIZE = (\d+)", text)[1]) == host.LATENT
    assert int(re.search(r"D_ROPE_SIZE = (\d+)", text)[1]) == host.ROPE
    # every barrier of the pipelined loop is there for the waves without heads too: none is behind their switch
    assert not re.search(r"if constexpr \(ACTIVE\)[^\n]*s_barrier", text)
    includes = {i for t in src.values() for i in re.findall(r'#include "([^"]+)"', t)}
    have = {n for n in src} | {Path(n).name for n in src}
    assert includes <= have, includes - have
