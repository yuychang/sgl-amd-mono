# SPDX-License-Identifier: Apache-2.0
"""SGLANG_OPT_SPEC_SKIP_UNREAD_METADATA in K1's step setup: what it no longer launches was
either never read or the same numbers in another integer type."""

from types import SimpleNamespace

import pytest
import torch
from torch.utils._python_dispatch import TorchDispatchMode

from sgl_amd_mono.kimi_k3.gfx950 import k1

SWITCH = "SGLANG_OPT_SPEC_SKIP_UNREAD_METADATA"
LAYERS, POOL, SLOT, QLEN, WIN, CHANS = 2, 5, 3, 8, 3, 16


class _Launches(TorchDispatchMode):
    """The torch operations that would launch a kernel: they allocate or write."""

    def __init__(self):
        super().__init__()
        self.names = []

    def __torch_dispatch__(self, func, types, args=(), kwargs=None):
        out = func(*args, **(kwargs or {}))
        views = {t._cdata for a in args if isinstance(a, torch.Tensor) for t in [a.untyped_storage()]}  # fmt: skip
        if isinstance(out, torch.Tensor) and out.untyped_storage()._cdata not in views:
            self.names.append(func.__name__.split(".")[0])
        return out


class _Kernel:
    def __getitem__(self, grid):
        return lambda *args, **kwargs: self.calls.append((grid, args))

    def __init__(self):
        self.calls = []


def _prepare(monkeypatch, switch, ring=True, check="0"):
    from sglang.srt.model_executor import forward_context

    monkeypatch.setenv(SWITCH, switch)
    monkeypatch.setenv("SGLANG_AMD_MONO_CHECK", check)
    monkeypatch.setattr(k1, "_step_shapes_ok", lambda batch, st: True)
    monkeypatch.setattr(k1, "_stage_window", kernel := _Kernel())
    state = torch.zeros(LAYERS, POOL, 4)
    cache = SimpleNamespace(
        temporal=state,
        conv=[torch.arange(LAYERS * POOL * WIN * CHANS).view(LAYERS, POOL, WIN, CHANS).bfloat16()],  # fmt: skip
        intermediate_ssm=None if ring else torch.zeros(LAYERS, POOL, QLEN, 4),
        intermediate_conv_window=[torch.zeros(LAYERS, POOL, QLEN, WIN, CHANS)],
        **{f"replayssm_{n}": state if ring else None for n in ("rawk", "rawv", "g", "beta")},  # fmt: skip
    )
    pool = SimpleNamespace(mamba_cache=cache, replayssm_request_ring=False)
    backend = SimpleNamespace(
        req_to_token_pool=SimpleNamespace(mamba_pool=pool, size=POOL),
        forward_metadata=SimpleNamespace(
            mamba_cache_indices=torch.tensor([SLOT], dtype=torch.int32)
        ),
        verify_intermediate_state_indices=torch.arange(POOL, dtype=torch.int32),
    )
    monkeypatch.setattr(
        forward_context,
        "get_attn_backend",
        lambda: SimpleNamespace(linear_attn_backend=backend),
    )
    batch = SimpleNamespace(
        idx=torch.arange(LAYERS), layers=[None] * LAYERS, where=None, where_key=None,
        ramp=torch.arange(QLEN).view(1, QLEN), ones=torch.ones(1, dtype=torch.int32),
        conv=torch.zeros(LAYERS, CHANS, WIN + QLEN, dtype=torch.bfloat16),
    )  # fmt: skip
    step = SimpleNamespace(
        spec_info=SimpleNamespace(draft_token_num=QLEN),
        req_pool_indices=torch.tensor([2]),
    )
    with _Launches() as launches:
        st = k1.prepare(batch, step)
    return st, launches.names, kernel.calls


def test_the_launches_read_the_same_slot_and_row(monkeypatch):
    old, before, (old_call,) = _prepare(monkeypatch, "0")
    new, after, (new_call,) = _prepare(monkeypatch, "1")
    assert old_call[0] == new_call[0]
    for name in ("slot", "row", "slot_i32", "st_idx_i32", "st_idx", "num_acc"):
        assert old[name].tolist() == new[name].tolist(), name
        assert "i32" not in name or new[name].dtype == torch.int32, name
    # the mask, the slot and the row to int64, the slot back to int32
    assert len(before) - len(after) == 4 and "ge" in before and "ge" not in after
    assert new["st_idx_i32"].is_contiguous()


@pytest.mark.parametrize(("ring", "check"), [(False, "0"), (True, "1")])
def test_torch_indexing_keeps_its_int64(monkeypatch, ring, check):
    """Without the ring, and in the check mode, torch ops index with both."""
    st, _, _ = _prepare(monkeypatch, "1", ring=ring, check=check)
    assert st["slot"].dtype == st["row"].dtype == torch.int64


def test_sglang_evaluates_no_mask_it_does_not_read():
    """The installed SGLang takes a callable and leaves it alone, else a skipped mask would
    come back as a launch, or fail."""
    from sglang.srt.layers.attention.linear.utils import (
        select_verify_intermediate_state_indices,
    )

    def mask():
        raise AssertionError("evaluated")

    rows = torch.arange(POOL, dtype=torch.int32)
    got = select_verify_intermediate_state_indices(rows, torch.tensor([2]), mask, POOL)
    assert got is rows


@pytest.mark.parametrize(
    ("value", "on"),
    [("", False), ("0", False), ("false", False), ("1", True), ("True", True), ("on", True)],
)  # fmt: skip
def test_the_switch_is_read_as_sglang_reads_it(monkeypatch, value, on):
    monkeypatch.setenv(SWITCH, value)
    assert k1.skip_unread() is on
