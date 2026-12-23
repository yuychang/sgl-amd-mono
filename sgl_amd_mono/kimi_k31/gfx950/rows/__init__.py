# SPDX-License-Identifier: Apache-2.0
"""o_proj of a prefill batch on row shards: ``exchange.hip`` brings every rank's heads of this rank's rows here in
one launch, and one GEMM with the whole weight makes the complete rows (``host.py``)."""

from __future__ import annotations

import functools
from pathlib import Path

# the target of an MI355X with its features: without them the compiler emits other code
ARCH = "gfx950:sramecc+:xnack-"
WORLD = 8


def sources() -> dict[str, str]:
    path = Path(__file__).resolve().with_name("exchange.hip")
    return {path.name: path.read_text()}


@functools.cache
def ops():
    """``torch.ops`` of the launch, built at first use."""
    from sgl_amd_mono.common.hip_ext import load

    return load("sgl_amd_mono_k31_rows", sources(), ARCH)
