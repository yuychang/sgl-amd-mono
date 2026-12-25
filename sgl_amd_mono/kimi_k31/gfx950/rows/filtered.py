"""DSA prefill indexer top-k over MXFP4 index keys on gfx950 without the ``[rows, keys]``
logits matrix (filtered.h): prefill_filter_topk_hip's sample,
threshold, filter and exact select, scoring gathered 68-byte keys directly.
"""

from __future__ import annotations

from pathlib import Path
from typing import TYPE_CHECKING, Optional

import torch

from sglang.kernels.jit.utils import KERNEL_PATH, cache_once, load_jit, make_cpp_args
from sglang.kernels.ops.attention.dsa.prefill_filter_topk_hip import (
    _SCORE_CFLAGS,
    _SELECT_THREADS,
    _THRESHOLD_THREADS,
    _TILE,
    MAX_KEYS,
    SAMPLE_STRIDE,
    SIGMAS,
    SLAB,
    _splits,
)

if TYPE_CHECKING:
    from tvm_ffi.module import Module

    from sglang.kernels.ops.attention.dsa.fp4_index_hip import Fp4IndexQuery

SGLANG_READS = {
    "kernels/jit/utils/__init__.py": ("KERNEL_PATH", "cache_once", "load_jit", "make_cpp_args"),
    "kernels/ops/attention/dsa/prefill_filter_topk_hip.py": (
        "_SCORE_CFLAGS", "_SELECT_THREADS", "_THRESHOLD_THREADS", "_TILE", "MAX_KEYS",
        "SAMPLE_STRIDE", "SIGMAS", "SLAB", "_splits",
    ),
    "kernels/ops/attention/dsa/fp4_index_hip.py": ("Fp4IndexQuery",),
}
_SOURCE = str(Path(__file__).resolve().with_name("filtered.h"))
_INCLUDE = str(KERNEL_PATH / "csrc" / "dsa")
_ROWS_PER_WAVE = 4
# From sgl-project/sglang k3.1-amd-agentX; not re-tuned here.
_FILTER_TARGET_BLOCKS = 65536
_FILTER_MAX_SPLITS = 64
_FILTER_MIN_SPLIT_TILES = 32

__all__ = ["MAX_KEYS", "build", "prefill_filter_topk_fp4", "score_all_fp4"]


@cache_once
def _score_module() -> Module:
    args = make_cpp_args(_ROWS_PER_WAVE)
    return load_jit(
        "dsa_prefill_filter_topk_fp4_score_hip",
        *args,
        cuda_files=[_SOURCE],
        extra_include_paths=[_INCLUDE],
        cuda_wrappers=[
            ("sample", f"PrefillFilterTopkFp4Hip<{args}>::sample"),
            ("filter", f"PrefillFilterTopkFp4Hip<{args}>::filter"),
        ],
        extra_cuda_cflags=_SCORE_CFLAGS,
    )


@cache_once
def _select_module() -> Module:
    args = make_cpp_args(_THRESHOLD_THREADS, _SELECT_THREADS)
    return load_jit(
        "dsa_prefill_filter_topk_fp4_select_hip",
        *args,
        cuda_files=[_SOURCE],
        extra_include_paths=[_INCLUDE],
        cuda_wrappers=[
            ("threshold", f"PrefillFilterTopkFp4SelectHip<{args}>::threshold"),
            ("select", f"PrefillFilterTopkFp4SelectHip<{args}>::select"),
        ],
        # redoing a row rescores it: the same flags as the scoring module
        extra_cuda_cflags=_SCORE_CFLAGS,
    )


def build() -> None:
    """Compile the JIT modules prefill_filter_topk_fp4 uses."""
    _score_module()
    _select_module()


def _filter_splits(blocks: int, keys: int) -> int:
    want = -(-_FILTER_TARGET_BLOCKS // max(blocks, 1))
    limit = keys // (_FILTER_MIN_SPLIT_TILES * _TILE)
    return max(1, min(want, _FILTER_MAX_SPLITS, limit))


def score_all_fp4(
    query: Fp4IndexQuery,
    weights: torch.Tensor,
    weight_scale: float,
    kv_rows: torch.Tensor,
    ks: torch.Tensor,
    ke: torch.Tensor,
) -> torch.Tensor:
    """The fp32 scores the filter compares, [rows, keys padded to a tile]; NaN outside a
    row's window. For tests: serving never holds this matrix."""
    n_kv = kv_rows.shape[0]
    shape = (query.shape[0], -(-n_kv // _TILE) * _TILE)
    scores = torch.full(shape, float("nan"), device=kv_rows.device)
    _score_module().sample(
        query.payload, query.scale, kv_rows, weights, float(weight_scale), ks, ke,
        scores, 1, 3,
    )  # fmt: skip
    return scores


def prefill_filter_topk_fp4(
    query: Fp4IndexQuery,
    weights: torch.Tensor,
    weight_scale: float,
    kv_rows: torch.Tensor,
    ks: torch.Tensor,
    ke: torch.Tensor,
    topk: int,
    out: torch.Tensor,
    offsets: Optional[torch.Tensor] = None,
    *,
    sigmas: float = SIGMAS,
) -> None:
    """``out[r] = offsets[r] +`` the ``topk`` positions ``j - ks[r]`` of row ``r``'s largest
    scores over keys ``j`` in ``[ks[r], ke[r])``, equal scores by lowest position, in no
    particular order; a row of fewer than ``topk`` keys gets them all, then -1.

    query: MXFP4 of 32 heads x 128; weights: bf16 [rows, 32], scaled by weight_scale;
    kv_rows: uint8 [keys, 68], 64 bytes of e2m1 and 4 ue8m0 scales a key.
    """
    rows, n_kv, device = query.shape[0], kv_rows.shape[0], kv_rows.device
    score, select = _score_module(), _select_module()
    blocks = -(-rows // _ROWS_PER_WAVE)
    slots = -(-n_kv // SAMPLE_STRIDE)
    sample = torch.empty((rows, -(-slots // _TILE) * _TILE), device=device)
    thr = torch.empty((rows,), device=device)
    cand = torch.empty((rows, SLAB), dtype=torch.int64, device=device)
    cnt = torch.empty((rows,), dtype=torch.int32, device=device)
    inputs = (query.payload, query.scale, kv_rows, weights, float(weight_scale), ks, ke)
    score.sample(*inputs, sample, SAMPLE_STRIDE, _splits(blocks, slots))
    select.threshold(sample, ks, ke, thr, cnt, n_kv, SAMPLE_STRIDE, topk, sigmas)
    score.filter(*inputs, thr, cand, cnt, _filter_splits(blocks, n_kv))
    select.select(*inputs, cand, cnt, offsets, out)
