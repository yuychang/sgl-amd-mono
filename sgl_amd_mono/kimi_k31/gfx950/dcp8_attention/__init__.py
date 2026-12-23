# SPDX-License-Identifier: Apache-2.0
"""The sparse attention of a DSA layer's decode step under DCP8 past 24 rows, in HIP C++: a row's heads on several compute
units (``attention.hip``), and there each head's work on several waves (``roles.hip``). Both write the bytes of SGLang's
launches (``host.py``). A library of its own: the other DCP8 launches keep their build."""

from __future__ import annotations

import functools
from pathlib import Path

from sgl_amd_mono.kimi_k31.gfx950 import dcp8

# aiter's header-only layouts and buffer loads, which the kernel is written in
OPUS = ("opus/dtypes.hpp", "opus/hip_minimal.hpp", "opus/opus.hpp")


def sources() -> dict[str, str]:
    import aiter

    include = Path(next(iter(aiter.__path__))).resolve().parent / "csrc" / "include"
    here = Path(__file__).resolve().parent
    return {
        **{n: (here / n).read_text() for n in ("attention.hip", "roles.hip", "mla.h")},
        "device.h": dcp8.sources()["device.h"],
        **{name: (include / name).read_text() for name in OPUS},
    }


@functools.cache
def ops():
    """``torch.ops`` of the launches, built at first use: never inside a graph capture."""
    from sgl_amd_mono.common.hip_ext import load

    return load("sgl_amd_mono_k31_dcp8_attention", sources(), dcp8.ARCH)
