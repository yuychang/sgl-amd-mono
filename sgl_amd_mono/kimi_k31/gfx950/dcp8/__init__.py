# SPDX-License-Identifier: Apache-2.0
"""The launches of a DSA layer's decode step under DCP8, in HIP C++: ``topk.hip`` selects the rank's share
of the global top 2048 from its logits, ``front.hip`` does so beside the query's projections, ``tail.hip``
projects, exchanges, combines and gates the attention's partials. Each writes into memory of the other
ranks (``host.py``)."""

from __future__ import annotations

import functools
from pathlib import Path

# the target of an MI355X with its features: without them the compiler emits other code
ARCH = "gfx950:sramecc+:xnack-"
WORLD = 8


def sources() -> dict[str, str]:
    here = Path(__file__).resolve().parent
    return {
        p.name: p.read_text()
        for p in sorted(here.iterdir())
        if p.suffix in (".hip", ".h") and p.name != "joint.hip"
    }


@functools.cache
def ops():
    """``torch.ops`` of the launches, built at first use: never inside a graph capture."""
    from sgl_amd_mono.common.hip_ext import load

    return load("sgl_amd_mono_k31_dcp8", sources(), ARCH)


@functools.cache
def joint_ops():
    from sgl_amd_mono.common.hip_ext import load

    files = {name: code for name, code in sources().items() if name.endswith(".h")}
    files["joint.hip"] = Path(__file__).with_name("joint.hip").read_text()
    return load("sgl_amd_mono_k31_joint", files, ARCH)
