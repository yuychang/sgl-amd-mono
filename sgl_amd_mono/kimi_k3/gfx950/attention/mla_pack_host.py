# SPDX-License-Identifier: Apache-2.0
"""The host side of an MLA front that also does SGLang's FP4 index front (``mla_pre``, ``pack``): the buffers
of the packed query, and the table with a layer's targets in SGLang's pools.

SGLang names the targets (``mono_front_targets``) and takes the packed query in ``_mono_pre``. A CUDA graph
keeps the table's own address, so a table a graph uses is filled in the eager forwards before the capture and
never changed or freed. A step without one keeps the two launches."""

import dataclasses
from typing import Optional

import torch

from sgl_amd_mono.kimi_k3.gfx950.attention import mla_pre as mp

SPARE_TABLES = 4  # a layer's tables no graph uses: an eager step's token slots move


def pack_key(key: mp.MlaPreBuild, indexer) -> Optional[mp.MlaPreBuild]:
    """The front's build with the pack, or None where the kernel does not cover the indexer."""
    norm = indexer.k_norm
    shapes = [None if t is None else (tuple(t.shape), t.dtype) for t in (norm.weight, norm.bias)]
    if not (key.qn and key.tiled) or shapes != [((mp.IK,), torch.float32)] * 2:
        return None
    return dataclasses.replace(
        key, pack=True, k_eps=norm.variance_epsilon, q_scale=indexer.softmax_scale
    )


def query_buffers(rows: int, device) -> tuple:
    """A packed query as SGLang shapes it: payload, scale (its unused tiles stay zero), weights."""
    return (
        torch.zeros(rows, mp.IW, 64, dtype=torch.uint8, device=device),
        torch.zeros(rows, 1, 4, 16, 4, dtype=torch.uint8, device=device),
        torch.zeros(rows, mp.IW, 1, dtype=torch.float32, device=device),
    )


class MlaPack:
    """One rank's packed fronts at one launch width. The layers run in sequence, so they share the query."""

    def __init__(self, keys: dict, rows: int, device) -> None:
        self.keys = keys  # {DSA layer: its build}
        self.query = query_buffers(rows, device)
        self._tables: dict = {i: {} for i in keys}  # {layer: {its pointers: the device table}}
        self._captured: set = set()  # (layer, pointers) in a graph
        self.launched = 0  # in this step

    def table(self, i: int, targets: dict) -> Optional[torch.Tensor]:
        """Layer ``i``'s table for ``targets``, or None: a capture without one."""
        tables = self._tables[i]
        at = tuple((n, t.data_ptr(), tuple(t.shape)) for n, t in sorted(targets.items()))
        capturing = torch.cuda.is_current_stream_capturing()
        if at not in tables:
            if capturing:
                return None
            spare = [k for k in tables if (i, k) not in self._captured]
            for k in spare[: max(0, len(spare) - SPARE_TABLES + 1)]:
                del tables[k]
            tables[at] = self._fill(self.keys[i], targets)
        if capturing:
            self._captured.add((i, at))
        return tables[at]

    def _fill(self, key: mp.MlaPreBuild, t: dict) -> torch.Tensor:
        payload, scale, weights = self.query
        return mp.pack_table(
            key, query=(payload, scale.view(-1, 256), weights.view(-1, mp.IW)), k_norm=(t["k_nw"], t["k_nb"]),
            loc=t["loc"], k_pages=(t["k_payload"], t["k_scale"]), kv=t["kv"],
        )  # fmt: skip

    def throwaway(self, i: int) -> torch.Tensor:
        """A table for the warm-up launch: every token on slot 0, which the launch leaves alone."""
        rows, dev = self.query[0].shape[0], self.query[0].device
        z = lambda *s, dtype=torch.uint8: torch.zeros(s, dtype=dtype, device=dev)  # noqa: E731
        self._warm = dict(
            k_nw=z(mp.IK, dtype=torch.float32), k_nb=z(mp.IK, dtype=torch.float32), loc=z(rows, dtype=torch.int64),
            k_payload=z(1, 4096), k_scale=z(1, 256), kv=z(64, mp.KV_ROW),
        )  # fmt: skip
        return self._fill(self.keys[i], self._warm)
