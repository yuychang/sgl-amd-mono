# SPDX-License-Identifier: Apache-2.0
"""The small all-reduces and all-gathers of a K3.1 decode step between 8 GPUs, with the bits of aiter's (``coll.h``):
the sums of the embeddings, of layer 0 and of a KDA run's exit, the draft's fc gather and the logits gather."""

from __future__ import annotations

import functools
import logging
from pathlib import Path
from typing import Optional

import torch

logger = logging.getLogger(__name__)

# What SGLang's groups ask before their own communicators. Not in SGLANG_READS: an SGLang without it is refused.
HOOK = "plugin_collectives"
WORLD = 8
# the widest decode step, and what its messages hold a row: [latent | shared] of a KDA run's exit, a rank's logits
MAX_ROWS = 144
SUM_COLS = 10752
GATHER_COLS = 20480
WAVE, HALVES, ROUNDS = 64, 8, 3
CLOCK_HZ = 100_000_000


def sources() -> dict[str, str]:
    here = Path(__file__).resolve().parent
    shared = here.parent / "dcp8" / "device.h"
    return {p.name: p.read_text() for p in (shared, here / "coll.h", here / "coll.hip")}


@functools.cache
def ops():
    """``torch.ops`` of the launches, built at first use: never inside a graph capture."""
    from sgl_amd_mono.common.hip_ext import load
    from sgl_amd_mono.kimi_k31.gfx950.dcp8 import ARCH

    return load("sgl_amd_mono_k31_coll", sources(), ARCH)


def _positions(rows: int, cols: int, slices: int) -> int:
    """16-byte packs of a rank's share of ``rows`` rows, up to a whole wave."""
    return -(-rows * cols // (slices * HALVES * WAVE)) * WAVE


class Inbox:
    """A sentinel inbox on every rank, all ones, for messages of up to ``positions`` packs from each peer."""

    def __init__(self, positions: int, copies: int, group, rank: int, device) -> None:
        from sgl_amd_mono.common.peer import PeerBuffer

        self.positions = positions
        self.memory = PeerBuffer(
            copies * ROUNDS * WORLD * positions * 16, group, rank, WORLD, device
        )
        self.memory.bytes.fill_(255)
        self.addresses = self.memory.addresses.cpu()
        self.rounds = torch.zeros(positions // WAVE, dtype=torch.int32, device=device)


class Collectives:
    """The launches and their memory. Building it is collective over ``group``, a CPU group of the ranks. All its calls
    come in one order, the same on every rank, on one stream. A call returns None for what it does not take."""

    def __init__(
        self, group, rank: int, device, *, deadline_s: float, rows: int = MAX_ROWS
    ) -> None:
        import torch.distributed as dist

        self.rank, self.rows = rank, rows
        self.taken: set[tuple[str, int]] = set()
        self.ticks = int(deadline_s * CLOCK_HZ)
        self.sums = Inbox(_positions(rows, SUM_COLS, WORLD), 2, group, rank, device)
        # 142 MB a GPU at 144 rows: seven copies of a rank's logits, in three rounds
        self.gathers = Inbox(_positions(rows, GATHER_COLS, 1), 1, group, rank, device)
        ops()
        # a peer's first data must not meet an inbox that is still being filled with ones
        torch.cuda.synchronize(device)
        dist.barrier(group=group)

    @property
    def nbytes(self) -> int:
        return self.sums.memory.bytes.numel() + self.gathers.memory.bytes.numel()

    def all_reduce(self, x: torch.Tensor) -> Optional[torch.Tensor]:
        """The ranks' bf16 sum of ``x`` [rows, cols], the same bits on every rank."""
        packs = x.numel() // HALVES
        if not _takes(x) or packs % WORLD or packs // WORLD > self.sums.positions:
            return None
        if x.shape[0] > self.rows:
            return None
        y = torch.empty_like(x)
        ops().sum(
            x, y, self.sums.addresses, self.sums.rounds, self.sums.positions, self.rank, self.ticks
        )  # fmt: skip
        self._say("sum", x)
        return y

    def all_gather(self, x: torch.Tensor) -> Optional[torch.Tensor]:
        """[rows, WORLD * cols]: the ranks' ``x`` [rows, cols] side by side."""
        if not _takes(x) or x.shape[0] > self.rows or x.shape[1] % HALVES:
            return None
        if x.numel() // HALVES > self.gathers.positions:
            return None
        y = x.new_empty((x.shape[0], WORLD * x.shape[1]))
        ops().gather(
            x, y, self.gathers.addresses, self.gathers.rounds, self.gathers.positions, self.rank, self.ticks
        )  # fmt: skip
        self._say("gather", x)
        return y

    def _say(self, kind: str, x: torch.Tensor) -> None:
        if (key := (kind, x.shape[1])) not in self.taken:
            self.taken.add(key)
            logger.info("monokernel: one launch runs the %s of %d columns", *key)


def install(groups, device, *, deadline_s: float, rows: int) -> Collectives:
    """The sums and gathers of SGLang's ``groups`` that fit run here from now on. The groups are over the same ranks,
    and all their calls come on one stream."""
    group = groups[0]
    if group.world_size != WORLD:
        raise RuntimeError(
            f"the collectives are for {WORLD} GPUs, not {group.world_size}"
        )
    if not all(hasattr(g, HOOK) for g in groups):
        raise RuntimeError(f"this SGLang's groups have no {HOOK}")
    it = Collectives(
        group.cpu_group, group.rank_in_group, device, deadline_s=deadline_s, rows=rows
    )
    for g in groups:
        setattr(g, HOOK, it)
    logger.info("monokernel: the collectives hold %.0f MiB", it.nbytes / 2**20)
    return it


def _takes(x: torch.Tensor) -> bool:
    return (
        x.dim() == 2
        and x.numel() > 0
        and x.dtype == torch.bfloat16
        and x.is_contiguous()
        and x.data_ptr() % 16 == 0
    )
