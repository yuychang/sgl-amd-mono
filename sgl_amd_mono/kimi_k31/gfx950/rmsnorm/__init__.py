# SPDX-License-Identifier: Apache-2.0
"""``rmsnorm.hip``: the plain bf16 RMSNorm of the hidden and the latent width, with the bits of aiter's."""

from __future__ import annotations

import functools
import inspect
import logging
from pathlib import Path
from typing import Optional

import torch

logger = logging.getLogger(__name__)

# the target of an MI355X with its features: without them the compiler emits other code
ARCH = "gfx950:sramecc+:xnack-"
# The attribute SGLang looks up on an RMSNorm. Not in SGLANG_READS: an SGLang without it is refused (``refusal``).
HOOK = "_mono_rms_norm"
WIDTHS = (3584, 7168)
# the widest decode step; at a prefill's 4096 rows this kernel takes 1.5 times aiter's
MAX_ROWS = 144
SGLANG_READS = {
    "srt/layers/layernorm.py": ("RMSNorm", "forward_aiter", "variance_epsilon"),
}


# (width, rows) already logged: a server says once a shape that its norms run here
_taken: set[tuple[int, int]] = set()


@functools.cache
def ops():
    """Built at first use: never inside a graph capture (``install``)."""
    from sgl_amd_mono.common.hip_ext import load

    source = Path(__file__).with_name("rmsnorm.hip")
    return load("sgl_amd_mono_k31_rmsnorm", {source.name: source.read_text()}, ARCH)


def _takes(norm) -> bool:
    w = norm.weight
    return w.dtype == torch.bfloat16 and w.dim() == 1 and w.shape[0] in WIDTHS


def rms_norm(norm, x: torch.Tensor) -> Optional[torch.Tensor]:
    """``norm`` of a decode step's [rows, width] bf16 ``x``, or None to leave it to SGLang."""
    w = norm.weight
    if (
        not _takes(norm)
        or x.dtype != torch.bfloat16
        or x.dim() != 2
        or x.shape[1] != w.shape[0]
        or x.shape[0] > MAX_ROWS
        or x.stride(1) != 1
        or x.stride(0) % 8
        or x.data_ptr() % 16
    ):
        return None
    out = torch.empty(x.shape, dtype=x.dtype, device=x.device)
    ops().rms_norm(out, x, w, norm.variance_epsilon)
    if (key := (x.shape[1], x.shape[0])) not in _taken:
        _taken.add(key)
        logger.info(
            "monokernel: one launch runs the RMSNorm of %d columns, %d rows", *key
        )
    return out


def refusal() -> Optional[str]:
    from sglang.srt.layers.layernorm import RMSNorm

    if f'"{HOOK}"' not in inspect.getsource(RMSNorm.forward_aiter):
        return "sglang.srt.layers.layernorm's RMSNorm takes no plugin launch"
    return None


def install(model) -> int:
    """Every RMSNorm of ``model`` this kernel takes runs on it from now on; how many. Outside any graph capture."""
    from sglang.srt.layers.layernorm import RMSNorm

    if (why := refusal()) is not None:
        raise RuntimeError(why)
    norms = [m for m in model.modules() if type(m) is RMSNorm and _takes(m)]
    if norms:
        ops()
    for norm in norms:
        norm.__dict__[HOOK] = functools.partial(rms_norm, norm)
    return len(norms)
